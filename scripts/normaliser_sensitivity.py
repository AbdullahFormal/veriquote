"""How much do the scoring normalisers understate accuracy?

    python scripts/normaliser_sensitivity.py

The 100-case audit validation found correct answers scored wrong because the
grade and TNM normalisers missed surface forms ('3/3', '2 (of 4)', 'Il' for II,
'Moderate', 'pT3N0', 'T1b(m)'). This script re-scores every extraction with
extended normalisers and reports how many records flip, per cell. It does not
change src/tbv/scoring.py; the published numbers use the original scorer and
this file quantifies the bias.
"""
import glob, json, os, re, sys
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from tbv import scoring  # noqa: E402

# Two-tier 'high'/'low' grade is kept as its own category: equating 'High Grade'
# with G3 is a clinical judgement (high grade spans G3-G4), not a surface form.
WORD = {"well": "g1", "moderate": "g2", "moderately": "g2", "intermediate": "g2",
        "poor": "g3", "poorly": "g3", "high": "high", "low": "low", "undifferentiated": "g4",
        "unknown": "gx", "x": "gx", "i": "g1", "ii": "g2", "iii": "g3", "iv": "g4"}


def grade_v2(value):
    raw = value if isinstance(value, str) else ""
    v = scoring.normalize(value)
    if not v:
        return ""
    v = re.sub(r"\bl\b|\bll\b", lambda m: "i" * len(m.group()), v)          # OCR l -> I
    v = re.sub(r"\bil\b|\bli\b", "ii", v)
    v = re.sub(r"\b(?:fuhrman|nuclear|histologic|tumou?r|figo|who|edmondson|steiner)\b", " ", v)
    v = re.sub(r"\b(?:out )?of [234]\b", " ", v)                              # '2 of 4'
    if re.search(r"[1-4]\s*/\s*[34]\b", raw):                                 # '3/3' -> '3', not ranges
        v = re.sub(r"\b([1-4]) [34]\b", r"\1", v)
    v = re.sub(r"\b(?:grade|differentiated|differentiation|g)\b", " ", v)
    v = re.sub(r"\bunknown\b.*", "x", v)
    toks = v.split()
    if len(toks) == 1:
        t = toks[0]
        if re.fullmatch(r"g?[1-4x]", t):
            return "g" + t[-1]
        return WORD.get(t, scoring.normalize_grade(value))
    return scoring.normalize_grade(value)


def tnm_v2(value):
    v = scoring.normalize(value).replace(" ", "")
    m = re.match(r"^[cpyra]*(t(?:is|[0-4x])[a-d]?\d?)", v)
    return m.group(1) if m else scoring.normalize_tnm(value)


def match_v2(pred, gold, field):
    if field == "grade":
        p, g = grade_v2(pred), grade_v2(gold)
        return bool(p) and p == g
    if field == "t":
        p, g = tnm_v2(pred), tnm_v2(gold)
        return bool(p) and p == g
    return scoring.match(pred, gold, field)


rows, flips = [], []
for d in sorted(glob.glob(os.path.join(ROOT, "runs", "2026*think_off"))):
    if "checkers" in d or any(t in os.path.basename(d) for t in ("prad-", "tcga_multi-")):
        continue
    recs = [json.loads(l) for l in open(os.path.join(d, "records.jsonl"), encoding="utf-8")]
    if len(recs) < 400 or recs[0].get("chunk_target"):
        continue
    df = pd.DataFrame(recs)
    key = (df.model[0], df.field[0], df.condition[0])
    if any(r["model"] == key[0] and r["field"] == key[1] and r["condition"] == key[2] for r in rows):
        continue
    v2 = [match_v2(p, g, f) for p, g, f in zip(df.predicted, df.gold, df.field)]
    df["v2"] = v2
    gained = df[(~df.exact_match.astype(bool)) & df.v2]
    lost = df[df.exact_match.astype(bool) & ~df.v2]
    rows.append(dict(model=key[0], field=key[1], condition=key[2], n=len(df),
                     acc_v1=round(df.exact_match.mean(), 3), acc_v2=round(df.v2.mean(), 3),
                     gained=len(gained), lost=len(lost)))
    for _, r in gained.iterrows():
        flips.append(dict(model=key[0], field=key[1], condition=key[2], gold=r.gold, predicted=r.predicted))

out = os.path.join(ROOT, "results", "revision")
os.makedirs(out, exist_ok=True)
r = pd.DataFrame(rows).sort_values(["field", "model", "condition"])
r.to_csv(os.path.join(out, "normaliser_sensitivity.csv"), index=False)
f = pd.DataFrame(flips)
f.to_csv(os.path.join(out, "normaliser_flips.csv"), index=False)
print(r.to_string(index=False))
print("\ntotal flipped to correct:", int(r.gained.sum()), "of", int(r.n.sum()), "| lost:", int(r.lost.sum()))
print(f.groupby(["field", "predicted"]).size().sort_values(ascending=False).head(25).to_string())
