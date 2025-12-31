# TransPerfect Challenge – Machine Translation Pipeline

This repository contains scripts and instructions to fine-tune and evaluate **English → Dutch translation models** using **FLORES+** and a Software domain dataset. It includes both:

* **Encoder-Decoder (Seq2Seq) model setup**
* **Decoder-only (Causal LM) model setup** with LoRA fine-tuning

---

## Table of Contents

1. [Environment Setup](#environment-setup)
2. [Data Preprocessing](#data-preprocessing)
3. [Model Training](#model-training)

   * Encoder-Decoder
   * Decoder-Only with LoRA
4. [Evaluation](#evaluation)
5. [Results](#results)
6. [Decisions & Rationale](#decisions--rationale)
7. [References](#references)

---

## Environment Setup

1. Create a conda environment:

```bash
conda create -n AIagent python=3.10 -y
conda activate AIagent
```

2. Install required packages:

```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
pip install transformers datasets sacrebleu accelerate peft bitsandbytes pandas openpyxl tqdm
```

3. For decoder-only LoRA fine-tuning, a GPU with ≥6GB VRAM is recommended. Using **Colab Pro A100** is ideal for large models.

---

## Data Preprocessing

### FLORES+ Dataset

* Download **FLORES+ dev & devtest splits** for English (`eng_Latn`) and Dutch (`nld_Latn`) using Hugging Face.
* **Important:** FLORES+ is evaluation-only; do not use it for training.
* Convert to a format suitable for tokenization.

### Preprocessing Steps

#### Encoder-Decoder Model

* Load dataset (`opus_books` example for training).
* Use `AutoTokenizer` of the encoder-decoder model.
* For each example:

  * Input: Instruction + English text
  * Target: Dutch translation
* Tokenize with `max_length` and `padding="max_length"`.
* Result: Dictionary with `input_ids`, `attention_mask`, and `labels`.

#### Decoder-Only Model

* Decoder-only models require **full prompt** for causal LM training.
* Mask prompt tokens in `labels` with `-100` to compute loss only on target.
* Use `tokenizer.pad_token = tokenizer.eos_token` for proper padding.
* Save processed dataset using:

```python
dataset.save_to_disk("decoder_only_processed")
```

**Reasoning:**

* Masking prompt ensures the model only learns to predict the target, not the instruction.
* Padding with EOS token avoids causal LM errors during training.

---

## Model Training

### Encoder-Decoder Model

* Load pre-trained seq2seq model (`Helsinki-NLP/opus-mt-en-nl`).
* Fine-tune using Hugging Face `Trainer`.
* Training Arguments:

  * `per_device_train_batch_size = 4`
  * `num_train_epochs = 3`
  * `fp16=True` to save GPU memory
* Save model after training using:

```python
model.save_pretrained("encoder_decoder_finetuned")
```

**Reasoning:**

* Encoder-decoder architecture is ideal for translation tasks.
* Seq2seq allows the model to learn alignment between source and target sequences efficiently.

---

### Decoder-Only Model (LoRA Fine-Tuning)

* Load decoder-only base model (`microsoft/phi-2` or similar).
* Use **LoRA** to adapt the model efficiently:

  * Reduces trainable parameters
  * Reduces GPU memory usage
* LoRA Config:

  * `r=8`, `lora_alpha=32`, `lora_dropout=0.1`
  * Target modules: `q_proj`, `v_proj` (typical for causal LMs)
* Training with Hugging Face `Trainer`:

  * `gradient_accumulation_steps` to handle small batch size
  * `fp16=True` for VRAM efficiency
* Save model using:

```python
model.save_pretrained("lora_finetuned_model")
```

**Reasoning:**

* Decoder-only models require full prompt for generation.
* LoRA allows efficient fine-tuning on limited GPU resources.
* Using `fp16` and `4-bit` quantization reduces VRAM consumption.

---

## Evaluation

* Evaluate on **FLORES+ devtest** (General Domain) and **Software domain** dataset.
* Metrics: **chrF** and **BLEU**.

### Key Changes for Decoder-Only Model:

* Use `AutoModelForCausalLM` instead of `AutoModelForSeq2SeqLM`.
* Build a prompt for each sentence:

```text
### Instruction:
Translate the following English text to Dutch.

### English:
{source_text}

### Dutch:
```

* Strip prompt from generated output to get the translation.
* Use batching or tqdm for progress display.

---

## Results

| Model Type          | Dataset         | chrF  | BLEU  |
| ------------------- | --------------- | ----- | ----- |
| Encoder-Decoder     | FLORES+         | 25.01 | 56.89 |
| Encoder-Decoder     | Software Domain | 30.30 | 63.00 |
| Decoder-Only + LoRA | FLORES+         | 30.30 | 62.74 |
| Decoder-Only + LoRA | Software Domain | 50.52 | 78.04 |



## Decisions & Rationale

1. **Encoder-Decoder vs Decoder-Only**

   * Seq2seq is standard for translation tasks.
   * Decoder-only allows prompt-based training and LoRA adaptation.

2. **LoRA Fine-Tuning**

   * Only updates small subset of parameters
   * Reduces GPU memory requirement
   * Allows training large models on 6–12 GB GPUs

3. **Prompt Engineering**

   * For causal LMs, instructions + input are combined in the prompt
   * Loss is computed only on the target to prevent memorizing the prompt

4. **Tokenization & Padding**

   * `tokenizer.pad_token = tokenizer.eos_token` for decoder-only
   * Padding and truncation are necessary for batch training

5. **Evaluation**

   * FLORES+ ensures multilingual, real-world evaluation
   * Software domain tests domain adaptation

6. **Batching & Gradient Accumulation**

   * Helps fit large models into GPU memory
   * Gradient accumulation simulates larger batch size without exceeding VRAM

---

## References

* [Hugging Face Transformers](https://huggingface.co/docs/transformers/index)
* [FLORES+ Dataset](https://huggingface.co/datasets/openlanguagedata/flores_plus)
* [PEFT & LoRA](https://huggingface.co/docs/peft/index)
* [SacreBLEU](https://github.com/mjpost/sacrebleu)
