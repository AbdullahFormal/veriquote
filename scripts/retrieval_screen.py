"""Label-free screen of retrievers: does the retrieved context still state the label?

    python scripts/retrieval_screen.py

No language model is run. For validation-split reports whose full text states
the registry value (audit extractor; for histology, the diagnosis words), we ask
whether the top-k chunks still state it. The full report is the ceiling (1.0 by
construction). A retriever that loses the statement caps the accuracy of the
retrieve-cite condition, whatever the model.

Compared: BM25 (the paper's retriever), dense bge-base, dense MedCPT, and the
two hybrids (BM25 + dense by reciprocal rank fusion), at k = 1..5.

Writes results/retrieval_screen.json. With DATASET=prad it screens every
prostatectomy report instead (T and grade group) and writes
results/retrieval_screen_prad.json.
"""
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from tbv import audit, chunking, data, dense, retrieval, splits  # noqa: E402
from tbv.chunking import chunk_text  # noqa: E402

N = int(os.environ.get("N", "600"))
KS = (1, 2, 3, 4, 5)
DATASET = os.environ.get("DATASET", "tcga")
FIELDS = ("t", "grade_group") if DATASET == "prad" else ("t", "grade", "histology")


def states(text, gold, field):
    if field == "histology":
        return audit.histology_terms_present(text, gold)
    return bool(audit.value_supported(text, gold, field))


def rankings(chunks, field):
    n = len(chunks)
    pos = {id(c): i for i, c in enumerate(chunks)}
    bm = [pos[id(h.chunk)] for h in retrieval.BM25Report(chunks).search(retrieval.FIELD_QUERIES[field], k=n)]
    out = {"bm25": bm}
    for enc in ("bge", "medcpt"):
        s = dense.DenseReport(chunks, enc).scores(dense.DENSE_QUERIES[field])
        d = sorted(range(n), key=lambda i: -s[i])
        out[enc] = d
        out[f"hybrid_{enc}"] = dense.rrf([bm, d], n)
    return out


def main():
    res = {"dataset": DATASET, "n_per_field": N, "ks": KS, "fields": {}}
    df = data.load_prad() if DATASET == "prad" else data.load()
    for field in FIELDS:
        if DATASET == "prad":
            c, col = df[df[field].notna() & (df[field] != "not stated")], field
        else:
            c = data.cohort(df, field)
            c = c[splits.institution_split(c, seed=0) == "val"]
            col = data.TASKS[field].label_col
        c = c.sample(frac=1, random_state=0)
        hits = {}
        n_used = 0
        n_chunks = []
        t0 = time.time()
        for r in c.itertuples():
            if n_used >= N:
                break
            gold = getattr(r, col)
            if not states(r.text, gold, field):
                continue
            chunks = chunking.split_report(r.text, target=700, limit=1400)
            if len(chunks) <= 1:
                continue  # retrieval is a no-op on one-chunk reports
            n_used += 1
            n_chunks.append(len(chunks))
            for name, order in rankings(chunks, field).items():
                for k in KS:
                    ctx = "\n\n".join(chunk_text(chunks[i]) for i in sorted(order[:k]))
                    hits.setdefault(name, {}).setdefault(k, []).append(states(ctx, gold, field))
        res["fields"][field] = {
            "n": n_used, "median_chunks": float(np.median(n_chunks)),
            "recall": {name: {k: round(float(np.mean(v)), 3) for k, v in d.items()} for name, d in hits.items()},
            "seconds": round(time.time() - t0, 1),
        }
        print(field, json.dumps(res["fields"][field]["recall"]), flush=True)
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    out = "retrieval_screen_prad.json" if DATASET == "prad" else "retrieval_screen.json"
    json.dump(res, open(os.path.join(ROOT, "results", out), "w"), indent=1)


if __name__ == "__main__":
    main()
