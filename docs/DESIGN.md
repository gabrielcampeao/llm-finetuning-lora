# Design Decisions

Each section answers one "why" question about how the project is built. It gives
the choice, the alternatives considered and what was traded away. For the concepts
themselves, start with the [study guide](STUDY_GUIDE.md).

## 1. Why fine tuning, and not only prompting or RAG?

Fine tuning changes behavior: tone, output format, short labels, extracting an order
number. Facts that change often, such as prices or stock, belong in RAG, because
retraining for every price change makes no sense.

**Trade off.** Fine tuning needs curated examples and a training run, and it doesn't
keep knowledge fresh.

## 2. Why LoRA instead of full fine tuning?

Full fine tuning of a 7B model needs about 80 GB of GPU memory and writes a 14 GB file
per experiment. LoRA trains under 1 % of the weights, runs on one consumer GPU and
produces an adapter of a few megabytes. The base model stays frozen, which limits
forgetting, and the adapter can be merged in afterwards so it adds no delay.

**Alternatives considered.** Prefix tuning and prompt tuning are cheaper still but
usually weaker for text generation. Classic adapter layers add delay at inference
time, while LoRA can be merged away.

## 3. Why QLoRA as an option, and why fail fast without a GPU?

Storing the frozen model in 4 bit NF4 cuts its memory to about a quarter, with quality
close to 16 bit LoRA (Dettmers et al., 2023). The catch is that `bitsandbytes` needs
an NVIDIA GPU on Linux. So 4 bit is a config switch, and asking for it on unsupported
hardware stops right away with a plain message instead of a deep library error.

## 4. Why pick the precision automatically?

bf16 is the best training format, but only GPUs from the Ampere generation on support
it. The free Colab T4 does not. `detect_precision()` picks bf16 when the GPU really has it,
fp16 on older GPUs and fp32 on CPU. Hard coding bf16 would crash or slow down the GPU most
learners use (bugs 4 and 18 in [TESTING.md](TESTING.md)).

## 5. Why grade only the answer tokens?

The prompt is the same template every time. Grading it teaches the model to repeat
our headers, not to answer. Passing the data as `prompt` and `completion` with
`completion_only_loss=True` gives every prompt token the label `-100`, so the loss
ignores it. This was checked by decoding the tokenized examples by hand.

## 6. Why does TRL add the end token and not our code?

TRL appends EOS to every completion. Adding one ourselves would produce two, so the
model would learn a slightly wrong stopping pattern. One end token per example,
checked by counting the token in the labels.

## 7. Why cut generations at the next `###`?

Small or undertrained models often ignore the end token and keep writing new
template blocks. `clean_generation()` keeps only the text before the first new `###`
line. Production APIs do the same with stop sequences. It runs for both models in
the evaluation, so the comparison stays fair.

## 8. Why JSONL with `instruction`, `input`, `output`?

JSONL keeps one example per line. It streams easily, shows clean diffs in Git, and
every error can point to a line number. The Alpaca field names are widely used, so
public datasets plug in without conversion. The optional `input` field separates the
task ("Classify the sentiment") from the data (the message), which helps the model
learn the task in general.

**Alternative.** A chat format with a `messages` list and `apply_chat_template`. It
suits multi turn assistants better and is on the roadmap.

## 9. Why validate data before loading the model?

Loading a model takes minutes and gigabytes. A broken line in the data should fail in
milliseconds and name the line. So `train.py` reads and checks the data before it
even imports PyTorch, and `python -m finetune.data` checks a file on its own, which
CI also runs.

The loader also forgives what real users do by accident. It accepts the BOM that
Windows tools add, turns numeric answers into text, and explains a line that isn't
a JSON object instead of crashing.

## 10. Why warn about examples that are too long?

TRL silently cuts long examples and drops the ones whose answer gets cut away
entirely. Losing training data without a word is the worst kind of bug, so
`count_too_long()` counts them first and prints a warning.

## 11. Why YAML plus typed dataclasses for the config?

Each experiment is a file you can commit and rerun, not a long shell command.
Dataclasses reject unknown keys, so a typo like `learning_rat` fails at once instead
of quietly falling back to a default. Numeric fields are converted to their declared
type, which fixes a real YAML trap: `2e-4` without a dot is read as text.

## 12. Why upper bounds on library versions?

The first real test run crashed because transformers 5 and TRL 1 removed or renamed
three arguments. Lower bounds only (`>=`) let any future major release in. Now each
library has a tested range (`>=5.0,<6`), and moving to a new major version is a
deliberate change, not a surprise.

## 13. Why import PyTorch inside functions?

Config, data and metrics are plain Python. Keeping the heavy imports inside `main()`
lets the fast CI job test them with only `pytest`, `ruff` and `pyyaml`, in seconds,
without a 2 GB PyTorch download. A second CI job installs the full stack and runs
the end to end tests.

## 14. Why a tiny random model in the integration tests?

`hf-internal-testing/tiny-random-LlamaForCausalLM` is a few megabytes and has the same
layer names as a real Llama. It can't produce good answers, but it runs the exact same
code path as a real model (training, saving, loading, merging, generating) in
seconds on a CPU. Answer quality is measured separately with the SmolLM2 run.

## 15. Why exact match and token F1, with greedy decoding?

Exact match suits closed answers like labels and order numbers. Token F1 gives
partial credit to longer answers. Both are deterministic and need no extra library.
Greedy decoding removes randomness, so the gap between base and fine tuned comes from
training alone.

**Known limit.** Word overlap metrics miss paraphrases. ROUGE or an LLM judge are on
the roadmap.

## 16. Why TinyLlama in one config and SmolLM2 in the other?

`tinyllama-lora.yaml` (1.1B parameters, QLoRA) is the realistic GPU setup and fits in
8 GB. `smollm-cpu.yaml` (135M parameters, no quantization) trains in about a minute
on a laptop CPU. It's what produced the charts in this repository, so anyone can
reproduce them.

## 17. Why accept the chat `messages` format too?

The OpenAI fine tuning API and Amazon Bedrock (for Claude 3 Haiku) both take JSONL with
a `messages` list, and Bedrock also allows a top level `system` field. Accepting both
shapes means data prepared for either service can be trained here unchanged. Both
formats become the same internal record, so everything downstream stays simple. Multi
turn chats are rejected with a clear message rather than half supported. See
[INDUSTRY.md](INDUSTRY.md).

## 18. Why check duplicates, size and leakage before training?

Hosted services run the same kind of checks. OpenAI asks that training and validation
files never share data, and Bedrock rejects Claude datasets under 32 lines. A leaked
test example inflates the evaluation, duplicates make the model overweight a few
answers, and a tiny dataset rarely generalizes. The leakage check is a hard error
because it corrupts the results. Size and duplicates are warnings, because small
experiments are still useful.

## 19. Why early stopping with a threshold?

Early stopping saves compute and keeps the checkpoint with the lowest validation loss,
not just the last one. Bedrock offers it whenever a validation set is supplied. A
threshold is required for it to work in practice: a plateau that still improves by
0.0001 per epoch would otherwise never trigger it (bug 14 in [TESTING.md](TESTING.md)).

## 20. Why property based tests and mypy?

Example tests check the cases you thought of. Property tests check rules that must
hold for **every** input ("F1 is always between 0 and 1", "cleaned output never
contains the template marker"), and Hypothesis searches hundreds of random strings
for a counterexample. mypy catches type mistakes, such as passing a list where a
config object is expected, before any code runs.

## 21. Why DPO, and why stack it on the SFT adapter?

DPO reaches the goal of RLHF (learning from comparisons) without a separate reward
model or a reinforcement learning loop. That makes it stable and cheap enough to run
on a laptop, and it's the preference method the OpenAI API offers. It starts from
the SFT model because OpenAI recommends SFT first, and because DPO needs a reference
model that can already do the task. The SFT adapter is merged into the base and a
fresh LoRA is trained on top. With LoRA, the reference model is the same network
with the new adapter switched off, so no second copy of the weights is needed.
`stack.json` records which SFT adapter sits underneath, so inference rebuilds the
same stack.

## 22. Why three preference metrics?

The raw log probability sum is the obvious metric, but it is biased toward short
answers (bug 17). Per token scores reduce that bias. The implicit reward, the change
relative to the reference model, is what DPO actually optimizes and cancels length
completely. All three are reported so the bias stays visible instead of hidden.

## 23. Why a Colab notebook that CI can't run?

QLoRA needs an NVIDIA GPU, which neither the CI runners nor a typical laptop have.
The notebook gives anyone a free GPU path. Since it can't run in CI, a test checks
what can be checked: valid notebook JSON, every module it calls exists, and every
config it writes passes the real validation.

## 24. Why an interval and a paired test for every score?

A score of 3 out of 6 looks like 0.50, but the real accuracy could be anything from 0.19 to
0.81. Printing the interval next to the score keeps the reader from trusting a number that
six questions cannot support. The Wilson interval is used because it stays sensible for
small samples and for scores near 0 or 1.

To compare two models, looking at whether their intervals overlap is too strict: both
answered the same questions, and most questions are easy or hard for both. The McNemar test
looks only at the questions where the two disagree, so it finds smaller differences with the
same test set.

The first version of this project called a change "same" when it was smaller than two
standard errors. That turned "we could not tell" into "nothing changed". The verdict is now
`unclear`, and the range says how large the change could still be.

## 25. Why Banking77 as the public test?

* **One right answer.** The output is one of 77 fixed phrases, so exact match is a fair
  score and no judge model is needed.
* **Big enough.** 3,080 test questions give an interval of about 2 points to each side.
* **Close to the example.** It is customer support, like the sample data.
* **Small enough.** Messages have 12 words on average, so a small model trains on it
  without a large GPU.

The training file gets the same number of messages for each intent. 25 test messages also
appear in the original training file; those are dropped from training, and the test stays
complete so the score can be compared with other people's. The dataset version is pinned.

**Known limit.** Banking77 has been public since 2020, so a base model may have seen it.
That affects every recipe equally, so comparisons between them still hold.

## 26. How are fine tuning recipes compared?

A recipe can win for reasons that have nothing to do with the recipe. Each rule below
removes one of them.

* **Every recipe gets its own learning rate.** Full training needs a much smaller one than
  LoRA, and rsLoRA changes the size of the update. One shared rate would favor whichever
  recipe it happened to suit. The rate is chosen on validation messages from seed 0, among
  four values. The two in the middle are tried first and then the one beyond the better of
  them, which saves a quarter of the search and assumes that accuracy has one peak.
* **The test set is used once.** Only the chosen rate is tested, on seeds 1 to 5, which had
  no part in the choice.
* **Same number of weights.** Reaching more layers also adds weights. Attention at rank 42
  has about as many trained weights as all layers at rank 16, so the rows separate where the
  weights are from how many there are.
* **Two sources of luck.** Each seed draws other training messages and another start. The
  interval of a change adds the noise between seeds to the noise between questions.
* **Same speed settings for all.** Batches group messages of similar length and dropout is
  off, because with dropout each DoRA step costs much more. On a GTX 1050 Ti these two
  settings brought a DoRA step from 4.3 to 1.2 seconds.
* **A reference without a language model.** Word counts with a linear classifier train in
  seconds on a CPU. A recipe that loses to that is not worth a GPU on this task.

The intervals are not corrected for making six comparisons, so one of them landing just
beside zero is weak evidence.

**First result.** Rank 42 on the attention layers got 86.0% on average and rank 16 got 84.8%.
The gain is 1.2 points (0.2 to 2.1) for 2.6 times as many trained weights. The other five
recipes are in the script and have no published numbers yet.

## 27. What is deliberately left out?

* Multi GPU training (DeepSpeed, FSDP): not needed for adapters on models up to 8B.
* Experiment tracking servers: switching `report_to` to `wandb` or `mlflow` is one line.
* Serving: merge the adapter with `--merge` and serve it with vLLM, TGI or Ollama.
