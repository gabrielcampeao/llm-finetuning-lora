# Study Guide: Fine Tuning an LLM, Step by Step

This guide explains every idea the project uses, in the order you meet them when you
run it. No prior machine learning background is assumed. Each section ends with a
short "check yourself" question so you can test what stuck.

## 1. What a language model actually does

A large language model (LLM) does one thing: given some text, it predicts the next
token. A token is a piece of a word. "Refund" might be one token, "unbelievable"
might be three. The model writes a whole answer by predicting one token, adding it
to the text and predicting again, over and over.

Inside, the model is a huge set of numbers called **weights**, stored in matrices.
SmolLM2 has 135 million of them, Llama 3 8B has 8 billion. Training means nudging
those numbers so the predictions get better.

> **Check yourself.** If a model predicts one token at a time, why does a missing end
> token make it ramble on?

## 2. Why fine tune at all

A pretrained model has read a huge amount of text, so it knows language in general.
It does not know *your* store, *your* tone or *your* output format. You have three
ways to teach it:

| Approach | What changes | Good for |
|---|---|---|
| Prompting | Nothing in the model, you just write better instructions | Quick tests, a handful of rules |
| RAG (retrieval) | The text you send with each question | Facts that change: prices, stock, documents |
| **Fine tuning** | The weights themselves | Steady behavior: tone, format, a narrow task |

A handy way to remember it: **RAG gives the model new things to read, fine tuning
changes how it behaves.** Real products often use both.

> **Check yourself.** Your store's prices change every week. Fine tuning or RAG?

## 3. The problem with ordinary fine tuning

Full fine tuning updates every weight. For a 7 billion parameter model that means:

* around 80 GB of GPU memory just to hold the weights, gradients and optimizer state
* a new 14 GB file for every experiment
* a real risk of "catastrophic forgetting", where the model gets good at your task
  and worse at everything else

That is out of reach for most people, and it is where LoRA comes in.

## 4. LoRA in plain words

![LoRA diagram](images/lora_diagram.png)

LoRA (Low Rank Adaptation) leaves the original weight matrix `W` frozen. Next to it,
it adds two thin matrices, `A` and `B`, and trains only those. The model then uses

```
W' = W + (alpha / r) * B * A
```

The trick is in the shapes. If `W` is 4096 by 4096 (16.7 million numbers) and you pick
a rank `r = 16`, then `B` is 4096 by 16 and `A` is 16 by 4096. Together that's only
131 thousand numbers, about 0.8 % of `W`.

Why does such a small update work? Research found that the change a model needs for
a new task tends to be "low rank": it can be described with far fewer numbers than
the full matrix. LoRA bets on that, and the bet usually pays off.

What you get in practice:

* **Small files.** The trained result (the "adapter") is a few megabytes.
* **Swappable.** One base model can serve many adapters, one per customer or task.
* **Less forgetting.** The original weights never change.
* **No extra delay.** You can merge `B * A` into `W` after training (`--merge`).

In this project's real run, LoRA trained **1.84 million of 136 million weights
(1.35 %)**.

> **Check yourself.** What does raising `r` from 16 to 64 cost, and what might it buy?

## 5. QLoRA: making the frozen part smaller

LoRA shrinks what you *train*, but the frozen model still has to fit in memory.
QLoRA stores the frozen weights in **4 bits** instead of 16, which cuts that memory
to roughly a quarter. The LoRA matrices still train in 16 bits, so the quality stays
close to plain LoRA.

| Method | Weights trained | GPU memory for a 7B model | Output size |
|---|---|---|---|
| Full fine tuning | 100 % | 80 GB or more | about 14 GB |
| LoRA | about 0.5 % | 16 to 20 GB | about 30 MB |
| **QLoRA** | about 0.5 % | **6 to 10 GB** | about 30 MB |

The settings in `train.py`:

* `nf4` is a 4 bit format designed around how model weights are actually distributed
  (roughly a bell curve), so it loses less information than a plain 4 bit number.
* `double_quant` also compresses the small scaling numbers the quantization needs.
* `prepare_model_for_kbit_training` turns on memory saving tricks that make training
  on top of 4 bit weights stable.

QLoRA needs the `bitsandbytes` library, which in turn needs an NVIDIA GPU on Linux
or WSL2. That is why the example config for CPU sets `use_4bit: false`.

## 6. Which tokens are graded

![Loss masking](images/loss_masking.png)

During training, every example looks like this:

```text
### Instruction:
Classify the sentiment of the message.

### Input:
Loved it!

### Response:
Positive</s>
```

We only care that the model learns to produce `Positive`. Grading it on the question
part too would waste effort teaching it to repeat our template.

So each record is split into a `prompt` and a `completion`. TRL turns them into
tokens and gives every prompt token the label `-100`. PyTorch's loss function treats
`-100` as "skip this one", so only the answer is graded.

The `</s>` at the end is the **end of sequence** token. Learning it is how the model
learns *when to stop*. Without it, the model keeps going and invents new
"### Instruction" blocks. TRL adds this token for us, which is why the code must not
add a second one (I checked this by decoding the tokens by hand).

> **Check yourself.** What would happen if the prompt tokens were graded and every
> prompt started with the same 10 tokens?

## 7. The training loop and its knobs

The model sees the data in small groups called **batches**. For each batch it
predicts, measures how wrong it was (the **loss**), works out which direction to move
each trainable weight (the **gradient**), and takes a small step. One full pass over
the data is an **epoch**.

| Setting | Value here | What it means |
|---|---|---|
| `learning_rate` | 2e-4 | Step size. LoRA handles a bigger step than full fine tuning because so few weights move |
| warmup | 3 % of steps | Start with tiny steps so early, noisy gradients don't throw training off |
| scheduler | cosine | Shrink the step size smoothly toward zero by the end |
| `batch_size` x `gradient_accumulation_steps` | 4 x 4 | Add up 4 small batches before each step: it behaves like a batch of 16 but uses the memory of 4 |
| `lora.dropout` | 0.05 | Randomly switch off 5 % of the adapter during training so it can't just memorize |
| precision | bf16, fp16 or fp32 | Picked automatically: bf16 on newer GPUs, fp16 on older ones like the T4, fp32 on CPU |

## 8. Reading the loss curve

![Loss curve](images/loss_curve.png)

This chart comes from the real run in this repository. Two things to notice:

1. **The blue line is jumpy.** Each point is a single batch of 4 examples, so one hard
   batch pushes it up and an easy one pulls it down. Look at the trend, not the
   individual points.
2. **The orange line falls steadily and then flattens.** It is measured on examples
   the model never trains on. Falling means real learning. Flattening near epoch 6
   means more epochs would add little, and might start to hurt.

Training loss sits below validation loss. That's normal, since the model has seen
those exact examples. If the gap kept growing while validation loss started to
*rise*, that would be **overfitting**: memorizing instead of learning.

## 9. Measuring the result honestly

Loss tells you the model is learning. It doesn't tell you whether the answers are
good. For that, `evaluate.py` asks both models the same questions from
`data/support_test.jsonl`, a file **never used in training**, and scores the answers.

* **Exact match.** 1 if the answer equals the reference after ignoring case and
  punctuation, otherwise 0. Good for short answers like "Negative" or "77123".
* **Token F1.** Partial credit for overlapping words. Good for longer answers.

![Evaluation](images/eval_comparison.png)

The fine tuned model got 3 of 6 answers exactly right, against 1 of 6 for the base
model. Both use greedy decoding (always the most likely token), so any difference
comes from training and not from luck.

Be careful with small samples: 6 questions is enough to show the direction, not
enough to promise a number. A real project needs hundreds of test examples.

## 10. Why it is built the way it is

The full reasoning behind each choice is in [`DESIGN.md`](DESIGN.md), and every bug
found during testing is explained in [`TESTING.md`](TESTING.md). Both are worth reading
as case studies. To see how the same ideas look at OpenAI and Anthropic, read
[`INDUSTRY.md`](INDUSTRY.md). To learn why different models need different LoRA
layers, read [`MODELS.md`](MODELS.md), and for catastrophic forgetting read
[`HARNESSES.md`](HARNESSES.md). Most of the bugs are the kind that show up in real ML projects.

## Glossary

| Term | Meaning |
|---|---|
| Token | A piece of text the model reads and writes, often part of a word |
| Weight | One learned number inside the model |
| Loss | A single number for how wrong the predictions were. Lower is better |
| Gradient | The direction each weight should move to reduce the loss |
| Epoch | One complete pass through the training data |
| Adapter | The small file LoRA produces, applied on top of the base model |
| Rank (`r`) | How thin the LoRA matrices are. Controls adapter capacity |
| Quantization | Storing numbers with fewer bits to save memory |
| EOS | End of sequence token. Teaches the model when to stop |
| Overfitting | Memorizing the training data instead of learning the pattern |
| Held out set | Data kept away from training so you can measure honestly |

## Answers to the "check yourself" questions

1. Because stopping is itself a prediction. If the model never saw the end token
   during training, it never learned to predict it, so it keeps writing.
2. RAG. Prices change too often to retrain for each change.
3. Four times more adapter weights and memory. In exchange the adapter can capture
   more complex changes, which matters for harder tasks.
4. The model would learn those 10 tokens almost perfectly. That makes the loss look
   better than it really is and spends effort on something useless.
