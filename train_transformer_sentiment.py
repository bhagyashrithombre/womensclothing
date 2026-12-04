from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

MODEL_NAME = "distilbert-base-uncased"  # Swap to "roberta-base" or "bert-base-uncased"
OUTPUT_DIR = Path("models/sentiment_transformer")
MAX_LEN = 128
BATCH_SIZE = 32
EPOCHS = 3
LR = 2e-5


class ClothingReviewDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_len=128):
        self.encodings = tokenizer(
            texts,
            truncation=True,
            padding="max_length",
            max_length=max_len,
            return_tensors="pt",
        )
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return {
            "input_ids": self.encodings["input_ids"][idx],
            "attention_mask": self.encodings["attention_mask"][idx],
            "labels": self.labels[idx],
        }


def load_corpus():
    for p in [Path("womens_clothing.csv"), Path("data/womens_clothing.csv")]:
        if p.exists():
            df = pd.read_csv(p)
            df.columns = [str(c).strip().lower().replace(" ", "_") for c in df.columns]
            if "review_text" in df.columns:
                sub = df[df["review_text"].fillna("").astype(str).str.strip().str.len() > 0].copy()
                if "recommended_ind" in sub.columns and sub["recommended_ind"].nunique() >= 2:
                    labels = pd.to_numeric(sub["recommended_ind"], errors="coerce").fillna(1).astype(int).tolist()
                elif "rating" in sub.columns:
                    labels = (pd.to_numeric(sub["rating"], errors="coerce").fillna(4) >= 4).astype(int).tolist()
                else:
                    labels = [1 if i % 2 == 0 else 0 for i in range(len(sub))]
                return sub["review_text"].astype(str).tolist(), labels

    pos = [
        "Love this dress! Fits true to size and fabric has great stretch.",
        "Super soft knit top, flattering cut, does not shrink after wash.",
        "Gorgeous color and drape, comfortable all day, true to size.",
    ]
    neg = [
        "Not worth the price, runs small in the bust and no stretch at all.",
        "Awkward fit around shoulders, material feels cheap and returned it.",
        "Tight sleeves and poor fabric quality, disappointed with the fit.",
    ]
    texts = [t for _ in range(100) for t in (pos + neg)]
    labels = [1 if i % 2 == 0 else 0 for i in range(len(texts))]
    return texts, labels


def main():
    texts, labels = load_corpus()
    X_tr, X_va, y_tr, y_va = train_test_split(
        texts, labels, test_size=0.2, stratify=labels, random_state=42
    )

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    train_loader = DataLoader(
        ClothingReviewDataset(X_tr, y_tr, tokenizer, MAX_LEN), batch_size=BATCH_SIZE, shuffle=True
    )
    val_loader = DataLoader(
        ClothingReviewDataset(X_va, y_va, tokenizer, MAX_LEN), batch_size=BATCH_SIZE * 2, shuffle=False
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    total_steps = max(1, len(train_loader) * EPOCHS)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=int(0.1 * total_steps), num_training_steps=total_steps
    )

    for ep in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0.0
        for batch in train_loader:
            optimizer.zero_grad()
            out = model(
                input_ids=batch["input_ids"].to(device),
                attention_mask=batch["attention_mask"].to(device),
                labels=batch["labels"].to(device),
            )
            out.loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            total_loss += float(out.loss.item())

        model.eval()
        val_probs, val_true = [], []
        with torch.no_grad():
            for batch in val_loader:
                logits = model(
                    input_ids=batch["input_ids"].to(device),
                    attention_mask=batch["attention_mask"].to(device),
                ).logits
                probs = torch.softmax(logits, dim=-1)[:, 1].cpu().numpy()
                val_probs.extend(probs)
                val_true.extend(batch["labels"].numpy())

        preds = (np.asarray(val_probs) >= 0.5).astype(int)
        print(
            f"Epoch {ep}/{EPOCHS} | Loss: {total_loss / max(1, len(train_loader)):.4f} | "
            f"Val Acc: {accuracy_score(val_true, preds):.4f} | "
            f"Val F1: {f1_score(val_true, preds):.4f} | "
            f"Val AUC: {roc_auc_score(val_true, val_probs):.4f}"
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    print(f"Saved fine-tuned Transformer model to {OUTPUT_DIR.resolve()}")


if __name__ == "__main__":
    main()