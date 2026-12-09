"""Fine-tune the general NLI checker on MedNLI to produce the clinical one.

RQ3 compares general-domain entailment against clinical entailment. Until now
both columns pointed at the same checkpoint, so the comparison did not exist.

The clinical model starts from the *same* base as the general one
(`microsoft/deberta-large-mnli`) rather than from a different public clinical
checkpoint. That keeps architecture, pretraining and label space fixed, so the
only thing separating the two columns is MedNLI adaptation. A different
checkpoint would confound clinical training with whatever else that model
differs by, and RQ3 would measure the wrong thing.

MedNLI is credentialed PhysioNet data. It is read from the local extraction,
trained on locally, and the resulting weights stay on this machine. Nothing is
uploaded, and `data/` is gitignored.

    python scripts/train_mednli.py --epochs 2
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

MEDNLI_DIR = (ROOT / "data" / "extracted" / "mednli" /
              "mednli-a-natural-language-inference-dataset-for-the-clinical-domain-1.0.0")
OUT_DIR = ROOT / "models" / "deberta-large-mednli"


def load_split(name: str) -> list[dict]:
    path = MEDNLI_DIR / f"mli_{name}_v1.jsonl"
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--base", default="microsoft/deberta-large-mnli")
    p.add_argument("--epochs", type=float, default=2.0)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--grad-accum", type=int, default=2)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--max-length", type=int, default=256)
    p.add_argument("--warmup-steps", type=int, default=100)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    import numpy as np
    import torch
    from datasets import Dataset
    from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                              DataCollatorWithPadding, Trainer, TrainingArguments)

    if not torch.cuda.is_available():
        raise SystemExit("no CUDA device; refusing to fine-tune on CPU")

    tok = AutoTokenizer.from_pretrained(args.base)
    model = AutoModelForSequenceClassification.from_pretrained(args.base)

    # Reuse the base model's own label mapping rather than inventing one, so the
    # fine-tuned model stays a drop-in replacement for the general checker and
    # `nli._label_index` keeps working unchanged.
    label2id = {k.lower(): int(v) for v, k in model.config.id2label.items()}
    print("label mapping:", model.config.id2label)

    def encode(rows: list[dict]):
        ds = Dataset.from_dict({
            "premise": [r["sentence1"] for r in rows],
            "hypothesis": [r["sentence2"] for r in rows],
            "labels": [label2id[r["gold_label"].lower()] for r in rows],
        })
        return ds.map(
            lambda b: tok(b["premise"], b["hypothesis"], truncation=True,
                          max_length=args.max_length),
            batched=True, remove_columns=["premise", "hypothesis"],
        )

    train = encode(load_split("train"))
    dev = encode(load_split("dev"))
    test_rows = load_split("test")
    test = encode(test_rows)
    print(f"train {len(train)}  dev {len(dev)}  test {len(test)}")

    def metrics(pred):
        preds = pred.predictions.argmax(-1)
        return {"accuracy": float((preds == pred.label_ids).mean())}

    targs = TrainingArguments(
        output_dir=str(ROOT / "runs" / "_mednli_train"),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        per_device_eval_batch_size=args.batch_size * 2,
        learning_rate=args.lr,
        # transformers 5.x dropped warmup_ratio; warmup_steps is the survivor.
        warmup_steps=args.warmup_steps,
        weight_decay=0.01,
        # Full precision. DeBERTa's attention fills masked positions with
        # finfo(float32).min, which overflows both fp16 and bf16 and aborts the
        # first forward pass. Gradient checkpointing pays for the memory this
        # costs by recomputing activations instead of storing them.
        fp16=False,
        bf16=False,
        gradient_checkpointing=True,
        logging_steps=100,
        eval_strategy="epoch",
        save_strategy="no",
        seed=args.seed,
        report_to=[],
    )

    trainer = Trainer(
        model=model, args=targs, train_dataset=train, eval_dataset=dev,
        compute_metrics=metrics,
        # Pads each batch to its own longest sequence. The default collator
        # assumes every example is already the same length and errors out.
        data_collator=DataCollatorWithPadding(tok),
    )

    before = trainer.evaluate(eval_dataset=test)["eval_accuracy"]
    print(f"\nbase model on MedNLI test (zero-shot): {before:.4f}")

    trainer.train()

    after = trainer.evaluate(eval_dataset=test)["eval_accuracy"]
    print(f"fine-tuned on MedNLI test: {after:.4f}  (was {before:.4f})")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(OUT_DIR)
    tok.save_pretrained(OUT_DIR)
    (OUT_DIR / "training_info.json").write_text(json.dumps({
        "base": args.base,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "grad_accum": args.grad_accum,
        "lr": args.lr,
        "max_length": args.max_length,
        "seed": args.seed,
        "mednli_test_accuracy_before": round(before, 4),
        "mednli_test_accuracy_after": round(after, 4),
        "label_map": model.config.id2label,
        "note": "trained locally on credentialed MedNLI; weights stay on this machine",
    }, indent=2, default=str), encoding="utf-8")
    print(f"\nsaved to {OUT_DIR}")


if __name__ == "__main__":
    main()
