from datasets import load_dataset
from transformers import AutoTokenizer

MODEL_NAME = "microsoft/phi-2"
MAX_LENGTH = 512
DATASET_PATH = "decoder_only_processed"

# Load tokenizer
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
tokenizer.pad_token = tokenizer.eos_token  # required for decoder-only models

# Load small subset for fine-tuning
dataset = load_dataset("opus_books", "en-nl", split="train")
dataset = dataset.shuffle(seed=42).select(range(5000))

def preprocess(batch):
    prompts = []
    targets = []

    for ex in batch["translation"]:
        prompt = (
            "### Instruction:\n"
            "Translate the following English text to Dutch.\n\n"
            "### English:\n"
            f"{ex['en']}\n\n"
            "### Dutch:\n"
        )
        target = ex["nl"]
        prompts.append(prompt)
        targets.append(target)

    # Dynamic truncation: ensure prompt + target <= MAX_LENGTH
    input_texts = []
    label_texts = []

    for prompt, target in zip(prompts, targets):
        # Tokenize prompt to get its length
        prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
        # Truncate target if necessary
        available_len = MAX_LENGTH - len(prompt_ids)
        target_ids = tokenizer(target, add_special_tokens=False)["input_ids"][:available_len]
        # Combine for input
        full_ids = prompt_ids + target_ids
        full_text = tokenizer.decode(full_ids, skip_special_tokens=True)
        input_texts.append(full_text)

        # Mask prompt in labels
        label_ids = [-100] * len(prompt_ids) + target_ids
        label_texts.append(label_ids)

    # Batch tokenization (padding and attention mask)
    tokenized = tokenizer(
        input_texts,
        truncation=True,
        max_length=MAX_LENGTH,
        padding="max_length",
    )

    # Pad labels to MAX_LENGTH
    for i in range(len(label_texts)):
        pad_len = MAX_LENGTH - len(label_texts[i])
        label_texts[i] = label_texts[i] + [-100] * pad_len

    tokenized["labels"] = label_texts
    return tokenized

# Apply preprocessing in batched mode
dataset = dataset.map(
    preprocess,
    batched=True,
    remove_columns=dataset.column_names
)

# Save processed dataset
dataset.save_to_disk(DATASET_PATH)
print("✅ Decoder-only preprocessing complete")
