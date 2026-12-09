"""Draw a fresh, blind validation sample from the final audit.

    python scripts/sample_validation2.py

The first 100-case sample informed the extractor fixes, so agreement on it is
not an independent test. This draws 100 new errors, stratified over the audit's
classes, excluding every (barcode, field) in the first sample. The machine class
is written to a separate key file so the review packets can be built without it.
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
A = ROOT / "runs" / "_audit"
audit = pd.read_csv(A / "audit_v2.csv")
old = pd.read_csv(A / "audit_validation.csv")
used = set(zip(old.barcode, old.field))
pool = audit[[(b, f) not in used for b, f in zip(audit.barcode, audit.field)]]
pool = pool.drop_duplicates(["barcode", "field", "predicted"])

rng = np.random.default_rng(2026)
classes = sorted(pool.mechanical_class.unique())
per = {c: min(len(pool[pool.mechanical_class == c]), 100 // len(classes)) for c in classes}
short = 100 - sum(per.values())
for c in sorted(classes, key=lambda c: -len(pool[pool.mechanical_class == c])):
    if short == 0:
        break
    extra = min(short, len(pool[pool.mechanical_class == c]) - per[c])
    per[c] += extra
    short -= extra
picked = pd.concat([pool[pool.mechanical_class == c].sample(per[c], random_state=int(rng.integers(1e9)))
                    for c in classes]).sample(frac=1, random_state=7).reset_index(drop=True)
picked.insert(0, "n", range(1, len(picked) + 1))
cols = ["n", "barcode", "field", "model", "condition", "gold", "predicted", "evidence"]
picked[cols].to_csv(A / "validation2_sample.csv", index=False)           # blind: no class
picked[["n", "mechanical_class"]].to_csv(A / "validation2_key.csv", index=False)
print(picked.mechanical_class.value_counts().to_string(), "\n", len(picked), "cases")
