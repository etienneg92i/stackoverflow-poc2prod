"""Exporte BERT en ONNX quantifié int8, pour le servir sans torch (RAM limitée, ex. Render).

    python -m src.export_onnx     # -> models/girard_etienne_bert_onnx/ et compare au BERT d'origine
    python -m src.export_onnx --models-dir candidate   # exporte le BERT candidat de candidate/

Demande torch, transformers et onnx (export) ; à l'exécution il suffit d'onnxruntime + tokenizers.
"""
import argparse
import json
import shutil
import tempfile
from pathlib import Path

import numpy as np

from src.paths import MODELS_DIR

SRC_DIR = MODELS_DIR / "girard_etienne_bert"
ONNX_DIR = MODELS_DIR / "girard_etienne_bert_onnx"
ONNX_FILE = "model.int8.onnx"


def export(src=SRC_DIR, out=ONNX_DIR):
    import torch
    from onnxruntime.quantization import QuantType, quantize_dynamic
    from transformers import AutoModelForSequenceClassification

    model = AutoModelForSequenceClassification.from_pretrained(src).eval()
    model.config.return_dict = False
    out.mkdir(parents=True, exist_ok=True)
    dummy = (torch.ones(2, 16, dtype=torch.long), torch.ones(2, 16, dtype=torch.long))
    axes = {0: "batch", 1: "seq"}
    with tempfile.TemporaryDirectory() as tmp:
        fp32 = Path(tmp) / "model.onnx"
        torch.onnx.export(
            model, dummy, str(fp32), dynamo=False, opset_version=17,
            input_names=["input_ids", "attention_mask"], output_names=["logits"],
            dynamic_axes={"input_ids": axes, "attention_mask": axes, "logits": {0: "batch"}},
        )
        # Quantification dynamique int8 des MatMul et des embeddings (Gather), sauf la sortie
        # des FFN (activations à fortes valeurs) : 195 Mo au lieu de 438, ~95 % de prédictions
        # identiques au modèle d'origine (tout quantifier : 110 Mo mais ~83 %). La
        # quantification par canal donne des résultats faux avec onnxruntime, on l'évite.
        import onnx
        ffn_out = [n.name for n in onnx.load(str(fp32), load_external_data=False).graph.node
                   if n.op_type == "MatMul" and "output/dense" in n.name
                   and "attention" not in n.name]
        quantize_dynamic(fp32, out / ONNX_FILE, weight_type=QuantType.QInt8,
                         op_types_to_quantize=["MatMul", "Gather"], nodes_to_exclude=ffn_out)
    shutil.copy(src / "tokenizer.json", out / "tokenizer.json")
    labels = [model.config.id2label[i] for i in range(model.config.num_labels)]
    (out / "labels.json").write_text(json.dumps(labels, indent=1))
    return out / ONNX_FILE


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--models-dir", type=Path, default=MODELS_DIR,
                   help="dossier qui contient girard_etienne_bert/ (sortie au même endroit)")
    args = p.parse_args()

    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    from src.data import fingerprint, load_dataset, split
    from src.predict import _bert_onnx_probas, load_onnx

    src_dir, onnx_dir = args.models_dir / SRC_DIR.name, args.models_dir / ONNX_DIR.name
    path = export(src_dir, onnx_dir)
    print(f"{path} : {path.stat().st_size / 1e6:.0f} Mo")

    _, test = split(load_dataset())
    titles, y_test = test["title"].tolist(), test["tag"].to_numpy()
    tok = AutoTokenizer.from_pretrained(src_dir)
    model = AutoModelForSequenceClassification.from_pretrained(src_dir).eval()
    ref = []
    with torch.no_grad():
        for i in range(0, len(titles), 32):
            enc = tok(titles[i:i + 32], return_tensors="pt", padding=True,
                      truncation=True, max_length=48)
            ref.append(torch.softmax(model(**enc).logits, -1).numpy())
    ref = np.vstack(ref)
    labels = np.array([model.config.id2label[i] for i in range(model.config.num_labels)])

    q, q_labels = _bert_onnx_probas(titles, load_onnx(onnx_dir, threads=0))
    assert list(q_labels) == list(labels)
    from src.evaluate import evaluate
    y_pred = labels[q.argmax(1)].tolist()
    metrics = evaluate(lambda _: y_pred, test)  # scores globaux et par source
    metrics.update({
        "model_name": "bert-base-uncased (ONNX, int8 dynamique)",
        "agreement_with_original": float((ref.argmax(1) == q.argmax(1)).mean()),
        "data": {"fingerprint": fingerprint()},
    })
    (args.models_dir / "bert_onnx_metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"accuracy BERT d'origine : {(labels[ref.argmax(1)] == y_test).mean():.4f}")
    print(f"accuracy ONNX int8      : {metrics['accuracy']:.4f}  (F1 macro {metrics['f1_macro']:.4f})")
    print(f"même tag prédit         : {metrics['agreement_with_original']:.2%}")
    print(f"écart max de probabilité: {np.abs(ref - q).max():.4f}")


if __name__ == "__main__":
    main()
