import torch
import pytorch_lightning as pl
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from torch.utils.data import DataLoader

MODEL_NAME = "Helsinki-NLP/opus-mt-en-nl"
MAX_LENGTH = 128
BATCH_SIZE = 16
LR = 3e-5
EPOCHS = 100

class MTLightningModule(pl.LightningModule):
    def __init__(self):
        super().__init__()
        self.model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)

    def forward(self, **batch):
        return self.model(**batch)

    def training_step(self, batch, batch_idx):
        outputs = self.model(**batch)
        loss = outputs.loss
        self.log("train_loss", loss, prog_bar=True)
        return loss

    def configure_optimizers(self):
        return torch.optim.AdamW(self.parameters(), lr=LR)

def get_dataloader():
    dataset = load_dataset("opus_books", "en-nl", split="train")
    dataset = dataset.shuffle(seed=42).select(range(5000))


    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    def preprocess(batch):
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

    dataset = dataset.map(
        preprocess,
        batched=True,
        remove_columns=dataset.column_names
    )

    dataset.set_format(type="torch")
    return DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

if __name__ == "__main__":
    model = MTLightningModule()
    train_loader = get_dataloader()

    trainer = pl.Trainer(
        accelerator="gpu" if torch.cuda.is_available() else "cpu",
        devices=1,
        max_epochs=EPOCHS,
        precision=16 if torch.cuda.is_available() else 32,
        log_every_n_steps=50
    )

    trainer.fit(model, train_loader)
    model.model.save_pretrained("results/opus_mt_finetuned")

