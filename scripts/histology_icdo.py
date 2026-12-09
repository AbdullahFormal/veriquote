"""Histology at ICD-O-3 morphology-code and morphology-group level (D11 / Q2).

    python scripts/histology_icdo.py

The registry stores ICD-O-3 terms with their morphology codes. A model answer
is mapped to the registry term it shares the most informative content words with
(plus a short, explicit synonym list for clinical prose that ICD-O spells
differently), and compared with the gold code at two levels:
  code  - same 4-digit morphology code (same cell type)
  group - same ICD-O-3 morphology group (the 3-digit ranges of the ICD-O-3
          morphology section, e.g. 844-849 cystic, mucinous and serous)
Everything here is a string rule that can be audited; no model is involved.
"""
import glob, json, os, re
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
labels = pd.read_csv(os.path.join(ROOT, "data", "processed", "tcga_labels.csv"))
lex = labels[["primary_diagnosis", "morphology"]].dropna().drop_duplicates()
lex = lex[lex.morphology.str.match(r"^\d{4}/\d$")]
TERM2CODE = dict(zip(lex.primary_diagnosis, lex.morphology.str[:4]))

# Clinical prose -> ICD-O-3 code, for forms the registry vocabulary never uses.
SYN = {
    "invasive ductal carcinoma": "8500", "infiltrating ductal carcinoma": "8500", "ductal carcinoma": "8500",
    "invasive lobular carcinoma": "8520", "lobular carcinoma": "8520",
    "urothelial carcinoma": "8120", "transitional cell carcinoma": "8120",
    "clear cell renal cell carcinoma": "8310", "renal cell carcinoma clear cell": "8310",
    "papillary renal cell carcinoma": "8260", "chromophobe renal cell carcinoma": "8317",
    "serous carcinoma": "8441", "high grade serous carcinoma": "8461", "serous adenocarcinoma": "8441",
    "papillary serous": "8460", "glioblastoma": "9440", "glioblastoma multiforme": "9440",
    "anaplastic astrocytoma": "9401", "oligodendroglioma": "9450", "anaplastic oligodendroglioma": "9451",
    "oligoastrocytoma": "9382", "mixed glioma": "9382", "hepatocellular carcinoma": "8170",
    "papillary thyroid carcinoma": "8260", "papillary carcinoma": "8260",
    "squamous cell carcinoma": "8070", "keratinizing squamous cell carcinoma": "8071",
    "adenocarcinoma": "8140", "signet ring cell carcinoma": "8490", "mucinous adenocarcinoma": "8480",
    "endometrioid adenocarcinoma": "8380", "endometrioid carcinoma": "8380",
    "pheochromocytoma": "8700", "paraganglioma": "8680", "mesothelioma": "9050",
    "epithelioid mesothelioma": "9052", "thymoma": "8580", "seminoma": "9061",
}
STOP = {"carcinoma", "nos", "malignant", "neoplasm", "tumor", "tumour", "type", "of", "the", "and",
        "with", "invasive", "infiltrating", "primary", "cell"}

# ICD-O-3 morphology groups (3-digit ranges of the morphology section).
GROUPS = [(800, 800), (801, 804), (805, 808), (809, 811), (812, 813), (814, 838), (839, 842),
          (843, 843), (844, 849), (850, 854), (855, 855), (856, 857), (858, 858), (859, 867),
          (868, 871), (872, 879), (880, 880), (881, 883), (884, 884), (885, 888), (889, 892),
          (893, 899), (900, 903), (904, 904), (905, 905), (906, 909), (910, 910), (911, 911),
          (912, 916), (917, 917), (918, 924), (925, 925), (926, 926), (927, 934), (935, 937),
          (938, 948), (949, 952), (953, 953), (954, 957), (958, 958), (959, 972), (973, 975),
          (976, 976), (980, 994), (995, 996), (997, 999)]


def group(code):
    if not isinstance(code, str) or not code:
        return None
    k = int(code[:3])
    return next((f"{a}-{b}" for a, b in GROUPS if a <= k <= b), None)


def words(t):
    return set(re.findall(r"[a-z]+", t.lower())) - STOP


def code_for(text):
    if not isinstance(text, str) or not text.strip() or text.lower().startswith("not stated"):
        return None
    t = re.sub(r"[^a-z ]", " ", text.lower())
    t = re.sub(r"\s+", " ", t).strip()
    for term in sorted(TERM2CODE, key=len, reverse=True):            # exact registry term
        if re.sub(r"[^a-z ]", " ", term.lower()).split() == t.split():
            return TERM2CODE[term]
    for syn in sorted(SYN, key=len, reverse=True):                    # longest synonym contained
        if syn in t:
            return SYN[syn]
    w = words(t)
    best, score = None, 0.0
    for term, code in TERM2CODE.items():                              # informative-word overlap
        tw = words(term)
        if tw and w:
            j = len(w & tw) / len(w | tw)
            if j > score:
                best, score = code, j
    return best if score >= 0.5 else None


rows = []
for d in sorted(glob.glob(os.path.join(ROOT, "runs", "2026*histology*think_off"))):
    if "checkers" in d or any(t in os.path.basename(d) for t in ("prad-", "tcga_multi-")):
        continue
    df = pd.DataFrame([json.loads(l) for l in open(os.path.join(d, "records.jsonl"), encoding="utf-8")])
    if len(df) < 400:
        continue
    gold_code = df.gold.map(TERM2CODE)
    pred_code = df.predicted.map(code_for)
    code_ok = (gold_code == pred_code) & pred_code.notna()
    grp_ok = gold_code.map(group).eq(pred_code.map(group)) & pred_code.notna()
    em = df.exact_match.astype(bool)
    rows.append(dict(model=df.model[0], condition=df.condition[0], n=len(df),
                     lenient=round(em.mean(), 3),
                     code=round((em | code_ok).mean(), 3),
                     group=round((em | code_ok | grp_ok).mean(), 3),
                     unmapped=int(pred_code.isna().sum())))
r = pd.DataFrame(rows).sort_values(["model", "condition"])
out = os.path.join(ROOT, "results", "revision")
os.makedirs(out, exist_ok=True)
r.to_csv(os.path.join(out, "histology_icdo.csv"), index=False)
print(r.to_string(index=False))

# How many audited 'registry contradicts text' histology errors does grouping resolve?
a = pd.read_csv(os.path.join(ROOT, "runs", "_audit", "audit.csv"))
h = a[(a.field == "histology") & (a.mechanical_class == "registry_contradicts_text")]
gc, pc = h.gold.map(TERM2CODE), h.predicted.map(code_for)
print(f"\nregistry_contradicts_text histology errors: {len(h)}; "
      f"same code: {int(((gc == pc) & pc.notna()).sum())}; "
      f"same group: {int((gc.map(group).eq(pc.map(group)) & pc.notna()).sum())}")
