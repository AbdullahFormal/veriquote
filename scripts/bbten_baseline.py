"""Supervised baseline: BB-TEN T classifier (Kefeli et al., Nat Commun 2024).

    python scripts/bbten_baseline.py <path to BB-TEN Demo/T14_test.csv>

BB-TEN was trained on a random 85% of TCGA reports, so it is only evaluated on
reports in BOTH its published held-out test set (Demo/T14_test.csv) and our
held-out T sample. It predicts coarse T1-T4 (labels 0-3), so the LLMs are scored
at the same coarse level here (substage ignored). Inference follows the authors'
test script: Clinical-BigBird tokenizer, truncation at 2,048 tokens.
"""
import json, os, re, sys
import numpy as np, pandas as pd, torch
from transformers import AutoTokenizer, BigBirdForSequenceClassification

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
test = pd.read_csv(sys.argv[1])
test["barcode"] = test.patient_filename.str.split(".").str[0]

RUNS = {"qwen3:8b": "20260930-161703-t-direct-qwen3_8b-think_off",
        "llama3.1:8b": "20261003-191036-t-direct-llama3.1_8b-think_off"}
recs = {m: pd.DataFrame([json.loads(l) for l in open(os.path.join(ROOT, "runs", r, "records.jsonl"), encoding="utf-8")])
        for m, r in RUNS.items()}
common = sorted(set(test.barcode) & set(recs["qwen3:8b"].barcode) & set(recs["llama3.1:8b"].barcode))
sub = test[test.barcode.isin(common)].drop_duplicates("barcode").set_index("barcode").loc[common]

tok = AutoTokenizer.from_pretrained("yikuan8/Clinical-BigBird")
model = BigBirdForSequenceClassification.from_pretrained("jkefeli/CancerStage_Classifier_T").eval()
preds = []
with torch.no_grad():
    for text in sub.text:
        enc = tok(text, truncation=True, max_length=2048, return_tensors="pt")
        preds.append(int(model(**enc).logits.argmax(-1)))
sub["bbten"] = preds


def coarse(v):
    m = re.search(r"t\s*([1-4])", str(v).lower())
    return int(m.group(1)) - 1 if m else -1


rows = [dict(system="BB-TEN (supervised)", n=len(sub), coarse_acc=float(np.mean(sub.bbten == sub.label)))]
for m, df in recs.items():
    d = df.set_index("barcode").loc[common]
    pred = d.predicted.map(coarse).values
    rows.append(dict(system=m, n=len(common), coarse_acc=float(np.mean(pred == sub.label.values))))
    # agreement of BB-TEN's label column with GDC gold, as a sanity check
    if m == "qwen3:8b":
        gold_c = d.gold.map(coarse).values
        print("BB-TEN label vs our GDC gold (coarse) agreement:", float(np.mean(gold_c == sub.label.values)))

# bootstrap CI on each accuracy and on the paired difference vs BB-TEN
rng = np.random.default_rng(0)
idx = rng.integers(0, len(common), (4000, len(common)))
truth = sub.label.values
bb_ok = (sub.bbten.values == truth).astype(float)
for r in rows:
    if r["system"].startswith("BB-TEN"):
        ok = bb_ok
    else:
        d = recs[r["system"]].set_index("barcode").loc[common]
        ok = (d.predicted.map(coarse).values == truth).astype(float)
        diff = (ok - bb_ok)[idx].mean(1)
        r["diff_vs_bbten"] = round(float((ok - bb_ok).mean()), 3)
        r["diff_ci"] = f"[{np.percentile(diff, 2.5):.3f}, {np.percentile(diff, 97.5):.3f}]"
    b = ok[idx].mean(1)
    r["ci"] = f"[{np.percentile(b, 2.5):.3f}, {np.percentile(b, 97.5):.3f}]"
    r["coarse_acc"] = round(r["coarse_acc"], 3)
out = pd.DataFrame(rows)
os.makedirs(os.path.join(ROOT, "results", "revision"), exist_ok=True)
out.to_csv(os.path.join(ROOT, "results", "revision", "bbten_baseline.csv"), index=False)
print(out.to_string(index=False))
