# How OpenAI and Anthropic Approach Fine Tuning

This project is small, but most of its choices mirror what the two leading AI labs
publish about their own fine tuning products and research. This page walks through
what each company documents and maps it to the matching piece of this repository,
so you can see that the patterns here are industry practice, not just one person's
taste.

Every claim links to a primary source. Product details change often, so check the
live documentation before relying on exact limits.

## The big picture: three stages

Both labs describe turning a pretrained model into an assistant in roughly the same
stages.

| Stage | What happens | OpenAI | Anthropic | This project |
|---|---|---|---|---|
| 1. Supervised fine tuning (SFT) | Learn from example answers written or approved by people | First step of InstructGPT, and the default method of the fine tuning API | First phase of Constitutional AI, and the method behind Claude 3 Haiku fine tuning on Bedrock |  Everything here is SFT |
| 2. Preference learning | Learn which of two answers is better | Reward model plus PPO in InstructGPT; DPO in the API | RLHF, then RL from AI feedback (RLAIF) in Constitutional AI | DPO on top of the SFT adapter (`train_dpo.py`) |
| 3. Evaluation | Measure on data the model never trained on | Separate validation file; graders for RFT | Validation set with early stopping on Bedrock |  Held out test set, leakage check, metrics |

Stage 1 is the foundation in both labs' pipelines, and it's the stage this project
teaches.

## OpenAI

### Research: InstructGPT (2022)

OpenAI's InstructGPT paper ([Ouyang et al., 2022](https://arxiv.org/abs/2203.02155))
describes the recipe behind its instruction following models:

1. Fine tune GPT 3 on prompts paired with answers written by human labelers (SFT).
2. Train a reward model on human rankings of several answers to the same prompt.
3. Optimize the SFT model against that reward model with reinforcement learning (PPO).

Its most cited result: labelers preferred answers from the 1.3B parameter InstructGPT
model over answers from the 175B parameter GPT 3. **Good fine tuning data beat a model
more than 100 times larger.** The 135M model in this project shows the same pattern on
a tiny scale: the fine tuned model clearly beats the base model on held out questions.

### Product: the fine tuning API

OpenAI's platform offers three methods
([model optimization guide](https://developers.openai.com/api/docs/guides/model-optimization)):

* **Supervised fine tuning**: the default. Teaches structure, tone and format from
  example conversations
  ([guide](https://developers.openai.com/api/docs/guides/supervised-fine-tuning)).
* **Direct preference optimization (DPO)**: learns from a preferred and a rejected
  answer for each prompt
  ([guide](https://developers.openai.com/api/docs/guides/direct-preference-optimization)).
  OpenAI's cookbook recommends running SFT first and then DPO
  ([cookbook](https://developers.openai.com/cookbook/examples/fine_tuning_direct_preference_optimization_guide)).
* **Reinforcement fine tuning (RFT)**: the model is scored by a grader instead of
  copying fixed answers
  ([guide](https://platform.openai.com/docs/guides/reinforcement-fine-tuning)).

What the API asks of your data, and where this project does the same:

| OpenAI practice | Where it lives here |
|---|---|
| Training data is a JSONL file with a `messages` array | `data.py` accepts the same `messages` format (`data/support_chat_sample.jsonl`) |
| Optional separate validation file, and the same data should not appear in both files ([API reference](https://developers.openai.com/api/reference/resources/fine_tuning/subresources/jobs/methods/create)) | `quality.find_leakage()`. The CLI exits with an error on any overlap. It caught a real leak in this repo (bug 13) |
| Check the file before training: count examples, find format errors, estimate tokens | `python -m finetune.data`: validation with line numbers, a size and duplicate report |
| Hyperparameters: epochs, batch size, learning rate multiplier | `training:` section of the YAML config |
| SFT before preference tuning | `train.py` (SFT) then `train_dpo.py`, which starts from the SFT adapter |
| DPO data: a preferred and a rejected answer per prompt | `data/support_preferences.jsonl`. OpenAI's own DPO JSONL format is also accepted |

## Anthropic

### Research: RLHF and Constitutional AI (2022)

Anthropic published two papers that define its approach:

* **[Training a Helpful and Harmless Assistant with RLHF](https://arxiv.org/abs/2204.05862)**
  (Bai et al., 2022) applies reinforcement learning from human feedback to make a model
  both helpful and harmless, and studies how those two goals pull against each other.
* **[Constitutional AI](https://arxiv.org/abs/2212.08073)** (Bai et al., 2022) replaces
  most of the human harmlessness labels with a written list of principles. It has two
  phases:
  1. **Supervised phase.** The model answers a prompt, critiques its own answer
     against a principle, rewrites it, and is then fine tuned on the rewritten answers.
  2. **RL phase.** The model compares pairs of answers using the principles. Those AI
     preferences train a preference model, which is then used for reinforcement
     learning (RLAIF).

The supervised phase of Constitutional AI is exactly the kind of training this project
runs: prompt in, improved answer out, loss computed on the answer. The difference is
where the answers come from. Here they are written by hand, while Anthropic has the
model generate and revise them.

### Product: fine tuning Claude 3 Haiku in Amazon Bedrock

Anthropic offers fine tuning of Claude 3 Haiku through Amazon Bedrock. It entered
preview in July 2024 and became generally available on 1 November 2024
([Anthropic announcement](https://www.anthropic.com/news/fine-tune-claude-3-haiku),
[AWS announcement](https://aws.amazon.com/about-aws/whats-new/2024/11/fine-tuning-anthropics-claude-3-haiku-amazon-bedrock/)).
At the time of writing, Bedrock is the documented route for fine tuning Claude.

What AWS and Anthropic document, and where this project does the same:

| Bedrock practice for Claude 3 Haiku | Where it lives here |
|---|---|
| Training data is JSONL with an optional `system` field and a `messages` list ([AWS blog](https://aws.amazon.com/blogs/aws/fine-tuning-for-anthropics-claude-3-haiku-model-in-amazon-bedrock-is-now-generally-available/)) | `data.py` reads this exact shape, top level `system` included |
| Dataset must have **32 to 10,000** lines ([AWS blog](https://aws.amazon.com/blogs/aws/fine-tuning-for-anthropics-claude-3-haiku-model-in-amazon-bedrock-is-now-generally-available/)) | `quality.dataset_report()` warns below 32 (`--min-examples`). The sample dataset was grown to 32 to match |
| Start with 50 to 100 high quality examples ([AWS ML blog](https://aws.amazon.com/blogs/machine-learning/fine-tune-anthropics-claude-3-haiku-in-amazon-bedrock-to-boost-model-accuracy-and-quality/)) | Same advice in the study guide: quality first, then quantity |
| Each record must stay under a token limit | `train.count_too_long()` warns about examples over `max_seq_length` |
| Default 2 epochs, batch size 32, learning rate multiplier, and **early stopping** when a validation set is given ([AWS ML blog](https://aws.amazon.com/blogs/machine-learning/fine-tune-anthropics-claude-3-haiku-in-amazon-bedrock-to-boost-model-accuracy-and-quality/)) | `early_stopping_patience` and `early_stopping_threshold` in the config, with the best checkpoint kept |
| Training runs on a private copy of the model that only the customer can access ([AWS blog](https://aws.amazon.com/blogs/aws/fine-tuning-for-anthropics-claude-3-haiku-model-in-amazon-bedrock-is-now-generally-available/)) | LoRA's equivalent: the base model stays untouched and your changes live in your own adapter file |

## What this project deliberately does differently

* **Open weights instead of an API.** OpenAI and Bedrock train inside their own
  infrastructure, and you never see the weights. Here you hold everything, which is
  why LoRA and QLoRA matter: they make training affordable on your own hardware.
* **The prompt template is visible.** Hosted services apply their chat template for
  you. This project spells it out (`### Instruction:` and so on), so you can see what
  the model actually reads, and why the end token and loss masking matter.
* **DPO instead of a reward model.** Both labs described a separate reward model plus
  reinforcement learning in their 2022 papers. This project uses DPO, which reaches
  the same goal without the reward model and is also what the OpenAI API offers. It
  even reads OpenAI's DPO file format (`preferred_output` / `non_preferred_output`).

## Further reading

* Ouyang et al., [Training language models to follow instructions with human feedback](https://arxiv.org/abs/2203.02155) (2022)
* Bai et al., [Training a Helpful and Harmless Assistant with RLHF](https://arxiv.org/abs/2204.05862) (2022)
* Bai et al., [Constitutional AI: Harmlessness from AI Feedback](https://arxiv.org/abs/2212.08073) (2022)
* Rafailov et al., [Direct Preference Optimization](https://arxiv.org/abs/2305.18290) (2023)
* OpenAI, [Supervised fine tuning guide](https://developers.openai.com/api/docs/guides/supervised-fine-tuning)
* Anthropic, [Fine tune Claude 3 Haiku in Amazon Bedrock](https://www.anthropic.com/news/fine-tune-claude-3-haiku)
