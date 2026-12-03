<div align="center">

# 🧠 LLM Fine-Tuning com LoRA / QLoRA

**Pipeline enxuto e reproduzível para especializar Large Language Models em tarefas do seu domínio.**

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![Hugging Face](https://img.shields.io/badge/Hugging%20Face-Transformers-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black)
![PEFT](https://img.shields.io/badge/PEFT-LoRA%20%7C%20QLoRA-8A2BE2?style=for-the-badge)
![CUDA](https://img.shields.io/badge/CUDA-GPU-76B900?style=for-the-badge&logo=nvidia&logoColor=white)

![CI](https://github.com/gabrielcampeao/llm-finetuning-lora/actions/workflows/ci.yml/badge.svg)
![License](https://img.shields.io/badge/license-MIT-green)
![Ruff](https://img.shields.io/badge/code%20style-ruff-D7FF64?logo=ruff&logoColor=black)
![Status](https://img.shields.io/badge/status-ativo-success)

</div>

---

## 📑 Sumário

- [O que é Fine-Tuning?](#-o-que-é-fine-tuning)
- [LoRA e QLoRA](#-lora-e-qlora-por-que-usar)
- [Arquitetura do pipeline](#-arquitetura-do-pipeline)
- [Estrutura do projeto](#-estrutura-do-projeto)
- [Como executar](#-como-executar)
- [Exemplo prático: assistente de suporte](#-exemplo-prático-assistente-de-suporte)
- [Hiperparâmetros](#-hiperparâmetros-principais)
- [Testes e qualidade](#-testes-e-qualidade)
- [Roadmap](#-roadmap)

---

## 📘 O que é Fine-Tuning?

Um LLM pré-treinado (Llama, Mistral, TinyLlama...) aprendeu linguagem geral a partir de trilhões de tokens. **Fine-tuning** é continuar esse treino com um conjunto **pequeno e específico** de exemplos, para que o modelo:

| Objetivo | Exemplo |
|---|---|
| Aprender um **domínio** | jurídico, médico, suporte de e-commerce |
| Seguir um **formato** | respostas em JSON, tom formal, classificação |
| Adotar um **comportamento** | responder em PT-BR, ser conciso, citar políticas da empresa |

> **Fine-tuning × RAG:** RAG injeta *conhecimento* em tempo de consulta; fine-tuning muda o *comportamento/estilo* do modelo. Em produção, os dois costumam ser combinados.

O fine-tuning completo atualiza **todos** os bilhões de pesos — caro, lento e exige várias GPUs. Por isso usamos **PEFT** (*Parameter-Efficient Fine-Tuning*).

## ⚡ LoRA e QLoRA: por que usar

**LoRA (Low-Rank Adaptation)** congela os pesos originais `W` e treina apenas duas matrizes pequenas `A` e `B`:

```
W' = W + ΔW = W + (α / r) · B · A        onde  B ∈ ℝ^(d×r),  A ∈ ℝ^(r×k),  r ≪ d
```

- Treina **< 1 %** dos parâmetros.
- O resultado é um *adapter* de poucos MB, que pode ser trocado ou fundido ao modelo base.

**QLoRA** carrega o modelo base quantizado em **4 bits (NF4)** e treina LoRA por cima, reduzindo a memória em ~4×.

| Método | Parâmetros treinados | VRAM (modelo 7B) | Tamanho do artefato |
|---|---|---|---|
| Full fine-tuning | 100 % | ~80 GB+ | ~14 GB |
| LoRA (bf16) | ~0,5 % | ~16–20 GB | ~30 MB |
| **QLoRA (4-bit)** | ~0,5 % | **~6–10 GB** | ~30 MB |

## 🏗 Arquitetura do pipeline

```mermaid
flowchart LR
    A[📄 Dataset JSONL<br/>instruction / input / output] --> B[🧹 Validação e<br/>formatação do prompt]
    B --> C[🔤 Tokenização]
    D[🤖 Modelo base<br/>HF Hub] --> E{use_4bit?}
    E -- sim --> F[Quantização NF4<br/>bitsandbytes]
    E -- não --> G[bf16 / fp32]
    F --> H[➕ Injeção LoRA<br/>PEFT]
    G --> H
    C --> I[🏋 SFTTrainer<br/>TRL]
    H --> I
    I --> J[💾 Adapter LoRA]
    J --> K[🔮 Inferência<br/>ou merge]
```

## 📂 Estrutura do projeto

```
llm-finetuning-lora/
├── configs/
│   └── tinyllama-lora.yaml     # hiperparâmetros do experimento
├── data/
│   └── exemplo_suporte.jsonl   # dataset de exemplo (PT-BR)
├── src/finetune/
│   ├── config.py               # carga e validação do YAML
│   ├── data.py                 # leitura JSONL + template de prompt
│   ├── train.py                # treino SFT com LoRA/QLoRA
│   └── infer.py                # inferência com o adapter
├── tests/                      # testes unitários (sem GPU)
└── .github/workflows/ci.yml    # lint + testes no CI
```

## 🚀 Como executar

**Pré-requisitos:** Python 3.10+, GPU NVIDIA com CUDA (QLoRA requer Linux/WSL2). Para testar em CPU, use `use_4bit: false`.

```bash
git clone https://github.com/gabrielcampeao/llm-finetuning-lora.git
cd llm-finetuning-lora

python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
export PYTHONPATH=src

# 1) Treinar
python -m finetune.train --config configs/tinyllama-lora.yaml

# 2) Usar o modelo ajustado
python -m finetune.infer \
  --base TinyLlama/TinyLlama-1.1B-Chat-v1.0 \
  --adapter outputs/tinyllama-suporte-lora \
  --instruction "Posso cancelar um pedido?" \
  --input "Pedido #50001, status: em separação"
```

> 💡 Sem GPU local? Rode no **Google Colab** (T4 gratuita) clonando o repositório numa célula.

## 🛒 Exemplo prático: assistente de suporte

Cenário: uma loja quer um modelo que responda clientes **no tom e com as políticas da empresa**.

**1. Dados** — cada linha de `data/exemplo_suporte.jsonl`:

```json
{"instruction": "Posso cancelar um pedido?",
 "input": "Pedido #48213, status: em separação",
 "output": "Sim. Pedidos em separação podem ser cancelados em Meus Pedidos > Cancelar. O estorno ocorre em até 7 dias úteis."}
```

**2. Template** — o exemplo vira o texto que o modelo aprende a completar:

```text
### Instrução:
Posso cancelar um pedido?

### Contexto:
Pedido #48213, status: em separação

### Resposta:
Sim. Pedidos em separação podem ser cancelados em Meus Pedidos > Cancelar. ...</s>
```

**3. Resultado esperado** (ilustrativo):

| Pergunta | Modelo base | Após fine-tuning |
|---|---|---|
| "Quais formas de pagamento?" | Resposta genérica, em inglês ou sem relação com a loja | "Aceitamos Pix, cartão de crédito em até 12x e boleto bancário." |
| "Classifique: *produto veio errado de novo*" | Texto longo explicando sentimentos | "Negativo" |

> ⚠️ O dataset de exemplo tem 10 registros apenas para demonstrar o fluxo. Em um caso real, use **centenas a milhares** de exemplos revisados.

## 🎛 Hiperparâmetros principais

| Parâmetro | Valor | Efeito |
|---|---|---|
| `lora.r` | 16 | Rank das matrizes; maior = mais capacidade e memória |
| `lora.alpha` | 32 | Escala do ajuste (regra prática: `2 × r`) |
| `lora.target_modules` | `q,k,v,o_proj` | Camadas de atenção que recebem LoRA |
| `learning_rate` | 2e-4 | Típico para LoRA (bem maior que no full FT) |
| `gradient_accumulation_steps` | 4 | Batch efetivo = `batch_size × 4` |
| `use_4bit` | true | Ativa QLoRA |

## ✅ Testes e qualidade

```bash
pip install -r requirements-dev.txt
ruff check .
pytest -q
```

Os testes cobrem validação do dataset, template de prompt e configuração — rodam em segundos, sem GPU. O CI (GitHub Actions) executa lint e testes a cada push.

## 🗺 Roadmap

- [ ] Avaliação automática (ROUGE / LLM-as-judge)
- [ ] Rastreamento de experimentos (MLflow / W&B)
- [ ] Exportação para GGUF (llama.cpp / Ollama)
- [ ] Suporte a templates de chat nativos (`apply_chat_template`)

## 📚 Referências

- Hu et al., *LoRA: Low-Rank Adaptation of Large Language Models* (2021) — [arXiv:2106.09685](https://arxiv.org/abs/2106.09685)
- Dettmers et al., *QLoRA: Efficient Finetuning of Quantized LLMs* (2023) — [arXiv:2305.14314](https://arxiv.org/abs/2305.14314)
- [Hugging Face PEFT](https://github.com/huggingface/peft) · [TRL](https://github.com/huggingface/trl)

## 📄 Licença

Distribuído sob a licença MIT. Veja [`LICENSE`](LICENSE).

---

<div align="center">
Desenvolvido por <a href="https://github.com/gabrielcampeao">Gabriel Campeão</a>
</div>
