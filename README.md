<div align="center">

# Transformers in Action

Coursework repository reproducing the notebooks from *Transformers in Action* by Nicole Koenigstein (Manning Publications), with my own theoretical notes, math derivations, and chapter summaries.

[![Chapters](https://img.shields.io/badge/chapters-10%20of%2010-2ea44f)](#chapter-summaries)
[![Notebooks](https://img.shields.io/badge/notebooks-31-blue)](#notebook-index)
[![Python](https://img.shields.io/badge/Python-3-3776AB?logo=python&logoColor=white)](#running-the-notebooks)
[![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org)
[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-Transformers-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/docs/transformers)

[Identity](#identity) &nbsp;|&nbsp; [About this repo](#about-this-repo) &nbsp;|&nbsp; [Chapter summaries](#chapter-summaries) &nbsp;|&nbsp; [Notebook index](#notebook-index) &nbsp;|&nbsp; [Running the notebooks](#running-the-notebooks) &nbsp;|&nbsp; [Files](#files) &nbsp;|&nbsp; [References](#references)

</div>

---

## Identity

| Field | Detail |
|---|---|
| Name | Muhammad Aidil Fadhli Awalludin |
| NIM | 101032300087 |
| Class | TK-47-01 |

---

## About this repo

I put this repo together for a Deep Learning assignment based on *Transformers in Action* (Manning Publications). Each notebook starts with what you will learn in that section, walks through the math and tensor shapes behind the code, and ends with a short summary of the main takeaways.

Some of the book's original code broke under newer versions of PyTorch and Hugging Face, so I patched those cells locally and marked every change with `# fix:`. I ran the lightweight notebooks (`CH01`, `CH02`, `CH03` core blocks, `CH08`/`CH09` LoRA, and `CH10` LIME) on my own machine. Notebooks that need paid API keys, gated weights like LLaMA or Gemma, or more than 8 GB of VRAM keep the original code and Colab outputs alongside my written explanations.

---

## Chapter summaries

### Part 1: Foundations and Transformer Architecture

* [Chapter 1: The Need for Transformers](CH01/ch01_the_need_for_transformers.ipynb)
  The official book repo has no code for Chapter 1, so I wrote this notebook to cover the conceptual material. It walks through why Bag-of-Words and static embeddings (Word2Vec, GloVe) fall short on word order and context, why sequential $O(n)$ recurrence in RNNs and LSTMs hits vanishing gradients and slow training, how Bahdanau and Luong attention fixed the Seq2Seq context-vector bottleneck, and how self-attention reaches $O(1)$ path length. It also includes a plot comparing $O(n^2 d)$ self-attention against $O(n d^2)$ recurrence.

* [Chapter 2: A Deeper Look into Transformers](CH02/chapter_02_code_examples.ipynb)
  Builds the main Transformer pieces in PyTorch from scratch: an input-gradient comparison between an LSTM and self-attention, a GLU-based `EncoderLayer`, lower-triangular causal masking, $1/\sqrt{d_k}$ softmax scaling, position-wise feed-forward layers, sinusoidal positional encodings, heatmaps for additive, multiplicative, and self-attention, and a computational graph comparison.

* [Chapter 3: Model Families and Architecture Variants](CH03/ch_03_code_examples.ipynb)
  Implements a byte-level BPE tokenizer, flexible causal masks for prefill and cached decoding, a Pre-LN decoder block with `KVCache` (verified against a full forward pass within `2.38e-07`), a bidirectional encoder with a Masked Language Modeling head, and a `Qwen/Qwen3-Embedding-0.6B` similarity demo. Sections 1 to 5 ran locally; Section 6 timed out downloading the 1.2 GB model on my connection and is left ready for Colab.

### Part 2: Generation, Alignment, Multimodality, and Fine-Tuning

* [Chapter 4: Text Generation, Decoding, and Prompting](CH04/)
  Tests deterministic decoding (greedy search and beam search) against stochastic sampling (top-$k$, nucleus top-$p$, and temperature) on `Llama-3.2-1B-Instruct`. The other two notebooks enforce typed Chain-of-Thought outputs using `instructor` and `pydantic`, and solve the Game of 24 using Breadth-First Tree-of-Thought search.

* [Chapter 5: Post-Training Alignment with SFT, DPO, and ORPO](CH05/)
  Covers the alignment stages after pre-training: 4-bit QLoRA Supervised Fine-Tuning on `yahma/alpaca-cleaned` with `unsloth/mistral-7b-bnb-4bit`, Direct Preference Optimization on `HuggingFaceH4/ultrafeedback_binarized` without a separate reward model, single-stage Odds Ratio Preference Optimization on `Llama-3.2-3B-Instruct` without a frozen reference model, and test-time search with Tree-of-Thought prompting.

* [Chapter 6: Multimodal Transformers and RAG](CH06/)
  Applies Transformers to audio, images, video, and PDF documents. Two notebooks run `Qwen2.5-Omni-7B` on audio (after 16 kHz mono WAV extraction with `ffmpeg`) and video QA, one queries `llama-4-scout-17b-16e-instruct` with Base64-encoded images, and one builds a document RAG pipeline with `CLIP`, `Qdrant`, `Table Transformer`, `LlamaIndex`, and `GPT-4o`.

* [Chapter 7: Task-Specific Fine-Tuning and Evaluation](CH07/)
  Fine-tunes `gemma-3-270m-it` on `OPUS-100` for English-to-Spanish translation and on `allenai/prosocial-dialog` for prosocial replies (dropping validation perplexity by 97.0%, from `239.75` to `7.31`). A third notebook fine-tunes `ModernBERT-base` on `FinanceMTEB/financial_phrasebank` using training-only undersampling on the `Neutral` class and evaluates with macro-F1 and a confusion matrix.

### Part 3: Optimization, Scaling, Interpretability, and Responsible AI

* [Chapter 8: Optimization, GRPO Reasoning, and Hyperparameter Tuning](CH08/)
  Covers low-rank matrix decomposition with SVD to show how LoRA shrinks parameter counts, GRPO reinforcement learning on `Qwen3-4B-Base` with rule-based math rewards, 4-bit `bitsandbytes` quantization vs. FP32 memory usage on `tiiuae/falcon-7b`, and hyperparameter search with `Ray Data`, `Ray Train`, and `ASHA` in `Ray Tune`.

* [Chapter 9: Quantization and Sharded Inference](CH09/)
  Compares `tiiuae/falcon-7b` VRAM usage with and without 4-bit quantization, revisits low-rank decomposition, and splits checkpoints into 2 GB shards (`accelerator.save_model`) for multi-device loading via `load_checkpoint_and_dispatch` with `no_split_module_classes=['Block']`.

* [Chapter 10: Interpretability, Guardrails, Fairness, and Toxicity](CH10/)
  Explains DistilBERT SST-2 sentiment predictions word by word using LIME, attributes LLaMA-3-8B generations with `Captum` (`FeatureAblation`, `ShapleyValues`, and `LayerIntegratedGradients`), filters prompts and outputs with `llm-guard`, logs GPT-2 sampling runs to W&B while checking Statistical Parity Difference in `aif360`, and penalizes toxic logits at inference time using `roberta_toxicity_classifier`.

---

## Notebook index

| Ch | Notebook | Topics and models | Where to run |
|:-:|:---|:---|:---|
| 1 | [ch01_the_need_for_transformers.ipynb](CH01/ch01_the_need_for_transformers.ipynb) | RNN/LSTM bottlenecks, Bahdanau/Luong attention, self-attention complexity | Local CPU/GPU (tested) |
| 2 | [chapter_02_code_examples.ipynb](CH02/chapter_02_code_examples.ipynb) | LSTM vs. Self-Attention gradients, GLU EncoderLayer, masks, scaling, FFN, PE | Local CPU/GPU (tested) |
| 3 | [ch_03_code_examples.ipynb](CH03/ch_03_code_examples.ipynb) | Byte-level BPE, causal masks, `KVCache`, Encoder + MLM head, Qwen3 embeddings | Local CPU/GPU (tested) |
| 4 | [CH04_text_generation_coding_examples.ipynb](CH04/CH04_text_generation_coding_examples.ipynb) | Greedy, Beam Search, Top-$k$, Nucleus Top-$p$, Temperature (`Llama-3.2-1B-Instruct`) | Colab GPU + `HF_TOKEN` |
| 4 | [ch04_instructor_CoT.ipynb](CH04/ch04_instructor_CoT.ipynb) | Structured Chain-of-Thought with `instructor` and `pydantic` (`gpt-4`) | `OPENAI_API_KEY` |
| 4 | [ch_04_Tree_of_Thought_prompting.ipynb](CH04/ch_04_Tree_of_Thought_prompting.ipynb) | BFS Tree-of-Thought search on Game of 24 (`gpt-4`) | `OPENAI_API_KEY` |
| 5 | [ch_05_SFT.ipynb](CH05/ch_05_SFT.ipynb) | QLoRA Supervised Fine-Tuning (`unsloth/mistral-7b-bnb-4bit`, Alpaca) | Colab GPU (T4+) |
| 5 | [ch05_DPO.ipynb](CH05/ch05_DPO.ipynb) | Direct Preference Optimization (`unsloth/zephyr-sft-bnb-4bit`, UltraFeedback) | Colab GPU (T4+) |
| 5 | [ch_05_Train_Llama3_2_with_ORPO_and_LoRA.ipynb](CH05/ch_05_Train_Llama3_2_with_ORPO_and_LoRA.ipynb) | Single-stage ORPO alignment (`Llama-3.2-3B-Instruct`, `orpo-dpo-mix-40k`) | Colab GPU + `HF_TOKEN` |
| 5 | [ch_05_Tree_of_Thought_prompting.ipynb](CH05/ch_05_Tree_of_Thought_prompting.ipynb) | Inference-time Tree-of-Thought BFS reasoning (`gpt-4`) | `OPENAI_API_KEY` |
| 6 | [06_audio_classification.ipynb](CH06/06_audio_classification.ipynb) | Audio/speech inference (`Qwen2.5-Omni-7B`, `ffmpeg`) | Colab GPU (A100/L4) |
| 6 | [ch06_Qwen_RAG_Multimodal_Notebook.ipynb](CH06/ch06_Qwen_RAG_Multimodal_Notebook.ipynb) | Multimodal RAG (`CLIP`, `Qdrant`, `Table Transformer`, `LlamaIndex`, `GPT-4o`) | Colab GPU + `OPENAI_API_KEY` |
| 6 | [ch06_image_classification_llama_4.ipynb](CH06/ch06_image_classification_llama_4.ipynb) | Vision-language image QA (`llama-4-scout-17b-16e-instruct` API) | Novita API Key |
| 6 | [ch06_video_information_extracting.ipynb](CH06/ch06_video_information_extracting.ipynb) | Video-QA object counting and paper OCR (`Qwen2.5-Omni-7B`) | Colab GPU (A100/L4) |
| 7 | [ch_07_SFT_Gemma_3_270M_eng_es.ipynb](CH07/ch_07_SFT_Gemma_3_270M_eng_es.ipynb) | English-to-Spanish SFT (`gemma-3-270m-it`, `OPUS-100`) | GPU + `HF_TOKEN` |
| 7 | [ch_07_finetune_Gemma_270_it_prosocial.ipynb](CH07/ch_07_finetune_Gemma_270_it_prosocial.ipynb) | Prosocial alignment and perplexity eval (`gemma-3-270m-it`, `prosocial-dialog`) | GPU + `HF_TOKEN` |
| 7 | [ch_07_text_classification_financial_phrasebank.ipynb](CH07/ch_07_text_classification_financial_phrasebank.ipynb) | 3-class sentiment fine-tuning (`ModernBERT-base`, Financial PhraseBank) | Local / Colab GPU |
| 8 | [ch08_LoRA_simple_example.ipynb](CH08/ch08_LoRA_simple_example.ipynb) | SVD-based LoRA low-rank matrix approximation and error curve | Local CPU/GPU (tested) |
| 8 | [ch08_Qwen3_4B_lora.ipynb](CH08/ch08_Qwen3_4B_lora.ipynb) | Reasoning RL with GRPO and LoRA (`Qwen3-4B-Base`, `DAPO-Math-17k`) | Colab GPU (Unsloth) |
| 8 | [ch08_falcon_with_Quantization.ipynb](CH08/ch08_falcon_with_Quantization.ipynb) | 4-bit FP4 BitsAndBytes memory profiling (`tiiuae/falcon-7b`) | Colab GPU (T4+) |
| 8 | [ch08_falcon_without_quantization.ipynb](CH08/ch08_falcon_without_quantization.ipynb) | Full-precision baseline memory profiling (`tiiuae/falcon-7b`) | High-VRAM GPU (A100) |
| 8 | [ch08_ray_tune.ipynb](CH08/ch08_ray_tune.ipynb) | Distributed training and ASHA tuning (`Ray Data`, `Ray Train`, `Ray Tune`) | GPU + W&B |
| 9 | [ch09_LoRA_simple_example.ipynb](CH09/ch09_LoRA_simple_example.ipynb) | SVD-based LoRA rank reduction and parameter savings | Local CPU/GPU (tested) |
| 9 | [ch09_falcon_with_Quantization_.ipynb](CH09/ch09_falcon_with_Quantization_.ipynb) | 4-bit quantized Falcon-7B memory and load check | Colab GPU (T4+) |
| 9 | [ch09_falcon_without_quantization.ipynb](CH09/ch09_falcon_without_quantization.ipynb) | Unquantized Falcon-7B memory baseline | High-VRAM GPU (A100) |
| 9 | [ch09_sharded_falcon.ipynb](CH09/ch09_sharded_falcon.ipynb) | 2 GB checkpoint sharding and `load_checkpoint_and_dispatch` (`Accelerate`) | Colab / Multi-Device |
| 10 | [ch10_Lime_classification.ipynb](CH10/ch10_Lime_classification.ipynb) | Local word-level sentiment explanations (`DistilBERT` + `LIME`) | Local CPU/GPU (tested) |
| 10 | [ch10_Llama_with_captum.ipynb](CH10/ch10_Llama_with_captum.ipynb) | Token attribution with `Captum` (`FeatureAblation`, `ShapleyValues`, `IG`) | Colab GPU + `HF_TOKEN` |
| 10 | [ch10_safeguard_LLMs.ipynb](CH10/ch10_safeguard_LLMs.ipynb) | Input/output guardrails with `llm-guard` (`Meta-Llama-3-8B-Instruct`) | Colab GPU + `HF_TOKEN` |
| 10 | [ch10_sampling_methods_tables_wandb.ipynb](CH10/ch10_sampling_methods_tables_wandb.ipynb) | Decoding comparison (`gpt2`), `wandb.Table`, and AIF360 parity metrics | CPU/GPU + W&B |
| 10 | [ch10_toxic_text_token_penalization_disclaimer.ipynb](CH10/ch10_toxic_text_token_penalization_disclaimer.ipynb) | Logit-level token penalization and toxicity scoring (`Llama-2-13b-chat`) | Colab GPU + `HF_TOKEN` |

---

## Running the notebooks

For the notebooks that run locally (Chapters 1, 2, 3, 8/9 LoRA, and 10 LIME), set up a Python virtual environment and install the dependencies:

```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
source .venv/bin/activate

pip install -r requirements.txt
```

Notebooks marked **Colab GPU**, **`HF_TOKEN`**, or **`OPENAI_API_KEY`** use 7B to 17B models, gated Hugging Face checkpoints (LLaMA-2/3/4, Gemma-3), Linux-only `bitsandbytes` or `unsloth` kernels, or hosted APIs. Click the **Open in Colab** badge at the top of any notebook to run it on a cloud GPU.

---

## Files

```text
Transformers-in-Action/
├── CH01/                   # Chapter 1: Conceptual notes & complexity plot
├── CH02/                   # Chapter 2: Core Transformer building blocks in PyTorch
├── CH03/                   # Chapter 3: BPE, KV cache, Encoder/Decoder & Embeddings
├── CH04/                   # Chapter 4: Decoding strategies, CoT & Tree-of-Thought
├── CH05/                   # Chapter 5: SFT, DPO, ORPO & alignment
├── CH06/                   # Chapter 6: Audio, Image, Video & Multimodal RAG
├── CH07/                   # Chapter 7: Translation, Prosocial SFT & ModernBERT classification
├── CH08/                   # Chapter 8: LoRA, GRPO reasoning, Quantization & Ray Tune
├── CH09/                   # Chapter 9: Quantization & Sharded Checkpoint Dispatch
├── CH10/                   # Chapter 10: LIME, Captum, LLM Guard, Fairness & Toxicity
├── utils/                  # Shared helper modules (plotting, setup, metrics)
├── License.txt
├── requirements.txt
└── README.md
```

---

## References

- Book: Nicole Koenigstein, *Transformers in Action*, Manning Publications.
- Original code: [Nicolepcx/Transformers-in-Action](https://github.com/Nicolepcx/Transformers-in-Action).
- Student submission by Muhammad Aidil Fadhli Awalludin (NIM `101032300087`, Class `TK-47-01`).
