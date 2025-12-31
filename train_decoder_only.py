import torch
from datasets import load_from_disk
from transformers import AutoTokenizer, AutoModelForCausalLM, Trainer, TrainingArguments
from peft import LoraConfig, get_peft_model

# Paths
MODEL_NAME = "microsoft/phi-2"  # decoder-only model
DATASET_PATH = "decoder_only_processed"
OUTPUT_DIR = "lora_finetuned_model"

# Hyperparameters
MAX_LENGTH = 256
BATCH_SIZE = 1  # reduce if GPU memory is limited
EPOCHS = 3
LR = 3e-5

# Load dataset
dataset = load_from_disk(DATASET_PATH)

# Load tokenizer
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
tokenizer.pad_token = tokenizer.eos_token

# Load base model
model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    device_map="auto",
    load_in_4bit=True,  # optional: reduces VRAM usage
)

# LoRA configuration
lora_config = LoraConfig(
    r=8,
    lora_alpha=32,
    target_modules=["q_proj", "v_proj"],  # typical for causal LMs
    lora_dropout=0.1,
    bias="none",
    task_type="CAUSAL_LM"
)

# Wrap model with LoRA
model = get_peft_model(model, lora_config)
print(f"Trainable params: {sum(p.numel() for p in model.parameters() if p.requires_grad)}")

# Training arguments
training_args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    per_device_train_batch_size=BATCH_SIZE,
    gradient_accumulation_steps=4,
    learning_rate=LR,
    num_train_epochs=EPOCHS,
    logging_steps=50,
    save_strategy="epoch",
    fp16=True,
    optim="paged_adamw_32bit",
    save_total_limit=2,
)

# Trainer
trainer = Trainer(
    model=model,
    train_dataset=dataset,
    tokenizer=tokenizer,
    args=training_args,
)

# Start fine-tuning
trainer.train()

# Save the LoRA-adapted model
model.save_pretrained(OUTPUT_DIR)
print(f"✅ LoRA fine-tuned model saved at {OUTPUT_DIR}")
