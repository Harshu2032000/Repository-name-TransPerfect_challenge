import torch
import pandas as pd
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM
from sacrebleu.metrics import CHRF, BLEU
from tqdm import tqdm

# ---------------- CONFIG ----------------
MODEL_PATH = "lora_finetuned_model"  # your LoRA-finetuned decoder-only model
EXCEL_PATH = r"D:\TransPerfect_challenge\data\Dataset_Challenge_1.xlsx"
MAX_LENGTH = 256
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
# ----------------------------------------

# Load tokenizer & model
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
tokenizer.pad_token = tokenizer.eos_token  # important for decoder-only models

model = AutoModelForCausalLM.from_pretrained(MODEL_PATH)
model.to(DEVICE)
model.eval()

chrf = CHRF()
bleu = BLEU()

def translate(sentences, desc):
    preds = []
    with torch.no_grad():
        for s in tqdm(sentences, desc=desc):
            # Build prompt (instruction + input)
            prompt = (
                "### Instruction:\n"
                "Translate the following English text to Dutch.\n\n"
                "### English:\n"
                f"{s}\n\n"
                "### Dutch:\n"
            )
            inputs = tokenizer(
                prompt,
                return_tensors="pt",
                truncation=True,
                max_length=MAX_LENGTH
            ).to(DEVICE)

            outputs = model.generate(
                **inputs,
                max_length=MAX_LENGTH,
                do_sample=False,  # deterministic
            )

            preds.append(tokenizer.decode(outputs[0], skip_special_tokens=True).replace(prompt, "").strip())

    return preds

# ================= FLORES+ (GENERAL DOMAIN) =================
print("\nEvaluating on FLORES+ devtest (General Domain)")

flores_en = load_dataset(
    "openlanguagedata/flores_plus",
    "eng_Latn",
    split="devtest"
)
flores_nl = load_dataset(
    "openlanguagedata/flores_plus",
    "nld_Latn",
    split="devtest"
)

# Align by ID
en_map = {ex["id"]: ex["text"] for ex in flores_en}
nl_map = {ex["id"]: ex["text"] for ex in flores_nl}
common_ids = sorted(set(en_map.keys()) & set(nl_map.keys()))

flores_src = [en_map[i] for i in common_ids]
flores_ref = [nl_map[i] for i in common_ids]

flores_preds = translate(flores_src, "Translating FLORES+")

print("FLORES+ Results:")
print(f"chrF: {chrf.corpus_score(flores_preds, [flores_ref]).score:.2f}")
print(f"BLEU: {bleu.corpus_score(flores_preds, [flores_ref]).score:.2f}")

# ================= SOFTWARE DOMAIN =================
print("\nEvaluating on Software Domain Dataset")

df = pd.read_excel(EXCEL_PATH)
soft_src = df["English Source"].tolist()
soft_ref = df["Reference Translation"].tolist()

soft_preds = translate(soft_src, "Translating Software Dataset")

print("Software Domain Results:")
print(f"chrF: {chrf.corpus_score(soft_preds, [soft_ref]).score:.2f}")
print(f"BLEU: {bleu.corpus_score(soft_preds, [soft_ref]).score:.2f}")
