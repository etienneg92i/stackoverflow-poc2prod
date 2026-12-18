"""Modèle 2 : fine-tuning de BERT pour la classification titre -> tag.

    python -m src.train_bert                    # -> models/girard_etienne_bert/ + bert_metrics.json
    python -m src.train_bert --out candidate    # candidat, sans toucher à models/
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.utils.class_weight import compute_class_weight
from torch.utils.data import DataLoader, TensorDataset
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          get_linear_schedule_with_warmup)

from src.data import MODELS_DIR, SEED, fingerprint, load_dataset, split
from src.evaluate import evaluate

MAX_LEN = 48  # les titres dépassent rarement ~30 tokens


def encode(tokenizer, texts, labels=None):
    enc = tokenizer(texts, padding="max_length", truncation=True,
                    max_length=MAX_LEN, return_tensors="pt")
    tensors = [enc["input_ids"], enc["attention_mask"]]
    if labels is not None:
        tensors.append(torch.tensor(labels))
    return TensorDataset(*tensors)


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    preds = []
    for input_ids, mask, *_ in loader:
        logits = model(input_ids=input_ids.to(device), attention_mask=mask.to(device)).logits
        preds.append(logits.argmax(-1).cpu().numpy())
    return np.concatenate(preds)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model-name", default="bert-base-uncased",
                   help="ex. distilbert-base-uncased pour aller ~2x plus vite sur CPU")
    p.add_argument("--epochs", type=int, default=6)
    p.add_argument("--out", type=Path, default=MODELS_DIR, help="dossier de sortie")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--no-class-weights", action="store_true",
                   help="désactive la pondération des classes dans la loss")
    args = p.parse_args()

    torch.manual_seed(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    train, test = split(load_dataset())
    X_train, y_train = train["title"].tolist(), train["tag"].tolist()
    X_test, y_test = test["title"].tolist(), test["tag"].tolist()
    labels = sorted(set(y_train))
    label2id = {l: i for i, l in enumerate(labels)}
    id2label = {i: l for l, i in label2id.items()}

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name, num_labels=len(labels), id2label=id2label, label2id=label2id,
    ).to(device)

    train_loader = DataLoader(encode(tokenizer, X_train, [label2id[y] for y in y_train]),
                              batch_size=args.batch_size, shuffle=True)
    test_loader = DataLoader(encode(tokenizer, X_test), batch_size=64)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    total = len(train_loader) * args.epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, int(0.1 * total), total)

    # Poids inversement proportionnels à la fréquence des tags (comme
    # class_weight="balanced" du modèle 1) pour ne pas ignorer les tags rares.
    weights = None
    if not args.no_class_weights:
        weights = torch.tensor(compute_class_weight(
            "balanced", classes=np.arange(len(labels)),
            y=[label2id[y] for y in y_train]), dtype=torch.float, device=device)
    loss_fn = torch.nn.CrossEntropyLoss(weight=weights)

    print(f"Device={device} | train={len(X_train)} test={len(X_test)} | {len(labels)} tags "
          f"| class_weights={weights is not None}", flush=True)
    for epoch in range(args.epochs):
        model.train()
        running = 0.0
        for step, (input_ids, mask, y) in enumerate(train_loader, 1):
            logits = model(input_ids=input_ids.to(device), attention_mask=mask.to(device)).logits
            loss = loss_fn(logits, y.to(device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            running += loss.item()
            if step % 20 == 0:
                print(f"  epoch {epoch + 1} step {step}/{len(train_loader)} "
                      f"loss={running / step:.4f}", flush=True)
        y_pred = [id2label[i] for i in predict(model, test_loader, device)]
        print(f"epoch {epoch + 1}/{args.epochs} loss={running / len(train_loader):.4f} "
              f"acc={accuracy_score(y_test, y_pred):.4f} "
              f"f1_macro={f1_score(y_test, y_pred, average='macro'):.4f}", flush=True)

    print(classification_report(y_test, y_pred, zero_division=0))
    # Même format que baseline_metrics.json : scores globaux et par source (`by_source`).
    metrics = evaluate(lambda _: y_pred, test)
    metrics.update({
        "model_name": args.model_name,
        "epochs": args.epochs,
        "class_weights": weights is not None,
        "data": {"n_train": len(train), "n_test": len(test),
                 "train_sources": sorted(train["source"].unique()),
                 "fingerprint": fingerprint()},
    })
    print({k: metrics[k] for k in ("accuracy", "f1_macro", "f1_weighted")})

    out_dir = args.out / "girard_etienne_bert"
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out_dir)
    tokenizer.save_pretrained(out_dir)
    (args.out / "bert_metrics.json").write_text(json.dumps(metrics, indent=2))
    print("Modèle sauvegardé dans", out_dir)


if __name__ == "__main__":
    main()
