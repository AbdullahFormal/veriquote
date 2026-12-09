"""Can the checkers' scores be made into probabilities?

    python scripts/calibrate_checkers.py

For each checker and each of the 12 cells, fit a calibration map on training
institutions and measure expected calibration error (ECE, 10 bins) on held-out
institutions, before and after. Two maps: Platt scaling (logistic on the score)
and isotonic regression. Averaged over 8 institution splits. Writes
results/revision/calibration_fitted.csv.
"""
import os, sys

import numpy as np, pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src")); sys.path.insert(0, os.path.join(ROOT, "scripts"))
from tbv import splits  # noqa: E402
import revision_analysis as ra  # noqa: E402


def ece(p, y, bins=10):
    idx = np.clip(np.digitize(p, np.linspace(0, 1, bins + 1)[1:-1]), 0, bins - 1)
    return sum((idx == b).mean() * abs(p[idx == b].mean() - y[idx == b].mean())
               for b in range(bins) if (idx == b).any())


rows = []
for (m, f, c), df in sorted(ra.checker_runs().items()):
    y_all = (~df.is_error.values.astype(bool)).astype(float)          # 1 = correct
    for seed in range(8):
        a = splits.institution_split(df, fracs=(0.6, 0.0, 0.4), seed=seed)
        tr, te = (a == splits.TRAIN).values, (a == splits.TEST).values
        for k in ra.CHECKERS:
            s = df[k].fillna(0.5).values.astype(float)
            raw = ece(s[te], y_all[te])
            platt = LogisticRegression().fit(s[tr, None], y_all[tr]).predict_proba(s[te, None])[:, 1]
            iso = IsotonicRegression(out_of_bounds="clip").fit(s[tr], y_all[tr]).predict(s[te])
            rows.append(dict(model=m, field=f, cond=c, seed=seed, checker=k,
                             ece_raw=raw, ece_platt=ece(platt, y_all[te]), ece_iso=ece(iso, y_all[te])))
r = pd.DataFrame(rows)
r.to_csv(os.path.join(ROOT, "results", "revision", "calibration_fitted.csv"), index=False)
summ = r.groupby("checker")[["ece_raw", "ece_platt", "ece_iso"]].agg(["mean", "max"]).round(3)
print(summ.to_string())
by_field = r.groupby(["checker", "field"])[["ece_raw", "ece_platt", "ece_iso"]].mean().round(3)
print(by_field.to_string())
