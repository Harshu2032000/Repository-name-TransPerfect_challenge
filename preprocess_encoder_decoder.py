from datasets import load_dataset
from transformers import AutoTokenizer

MODEL_NAME = "Helsinki-NLP/opus-mt-en-nl"
MAX_LENGTH = 128

# Load dataset
dataset = load_dataset("opus_books", "en-nl", split="train")

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

def preprocess(batch):
    # batch["translation"] is a list of dicts
    inputs = [ex["en"] for ex in batch["translation"]]
    targets = [ex["nl"] for ex in batch["translation"]]

    model_inputs = tokenizer(
        inputs,
        truncation=True,
        padding="max_length",
        max_length=MAX_LENGTH
    )

    labels = tokenizer(
        targets,
        truncation=True,
        padding="max_length",
        max_length=MAX_LENGTH
    )

    model_inputs["labels"] = labels["input_ids"]
    return model_inputs

tokenized_dataset = dataset.map(
    preprocess,
    batched=True,
    remove_columns=dataset.column_names
)

print(tokenized_dataset)
print(tokenized_dataset[0])
