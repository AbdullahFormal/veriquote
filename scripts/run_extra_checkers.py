"""Add fact-checkers built for grounding to the 12 RQ3 checker cells.

    python scripts/run_extra_checkers.py [--only minicheck|alignscore]

RQ3 compares span match, two DeBERTa NLI models and an LLM judge. Reviewers
will ask about the checkers designed specifically for checking a claim against
a grounding document: MiniCheck (Tang et al., EMNLP 2024) and AlignScore (Zha
et al., ACL 2023). Both are scored here exactly like the NLI checkers -- the
claim is the same hypothesis sentence (`nli.hypothesis`) -- in two modes:

* quote: premise = the model's quoted evidence (what the NLI checkers see);
* report: premise = the full report, split into ~350-word chunks, score = max
  over chunks (the chunk-and-aggregate scheme both papers use for long inputs).

The report mode asks a question the paper had not: does a verifier need the
quote at all, or can it check the answer against the report directly?

Output: results/extra_checkers.parquet, one row per (run, barcode).
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from tbv.checkers import nli  # noqa: E402
import make_figures as mf  # noqa: E402

OUT = ROOT / "results" / "extra_checkers.parquet"
DEV = "cuda" if torch.cuda.is_available() else "cpu"
CHUNK_WORDS = 350


def chunks(text: str) -> list[str]:
    w = str(text).split()
    if not w:
        return [""]
    step = CHUNK_WORDS - 50  # 50-word overlap so a sentence split at a boundary survives
    return [" ".join(w[i:i + CHUNK_WORDS]) for i in range(0, max(1, len(w) - 50), step)]


def score_pairs(pairs, fn, bs=16):
    out = []
    for i in range(0, len(pairs), bs):
        out.extend(fn(pairs[i:i + bs]))
    return np.array(out, float)


def minicheck_fn(name):
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(name)
    m = AutoModelForSequenceClassification.from_pretrained(name).to(DEV).eval()
    if DEV == "cuda":
        m.half()

    @torch.no_grad()
    def f(batch):
        enc = tok([p for p, _ in batch], [h for _, h in batch], truncation="only_first",
                  max_length=512, padding=True, return_tensors="pt").to(DEV)
        return torch.softmax(m(**enc).logits.float(), -1)[:, 1].cpu().tolist()
    return f, m


def alignscore_fn():
    """AlignScore-large without its training package: RoBERTa-large plus the
    3-way (aligned / contradict / neutral) head, P(aligned) as the score."""
    from huggingface_hub import hf_hub_download
    from transformers import AutoConfig, AutoModel, AutoTokenizer
    ck = torch.load(hf_hub_download("yzha/AlignScore", "AlignScore-large.ckpt"),
                    map_location="cpu", weights_only=False)["state_dict"]
    tok = AutoTokenizer.from_pretrained("roberta-large")
    # architecture only; every weight comes from the AlignScore checkpoint
    base = AutoModel.from_config(AutoConfig.from_pretrained("roberta-large"), add_pooling_layer=True)
    bsd = {k[len("base_model."):]: v for k, v in ck.items() if k.startswith("base_model.")}
    missing, unexpected = base.load_state_dict(bsd, strict=False)
    assert not missing, missing[:5]
    head = torch.nn.Sequential(torch.nn.Dropout(0.0), torch.nn.Linear(1024, 3))
    head[1].weight.data = ck["tri_layer.weight"]
    head[1].bias.data = ck["tri_layer.bias"]
    base, head = base.to(DEV).eval(), head.to(DEV).eval()
    if DEV == "cuda":
        base.half(); head.half()

    @torch.no_grad()
    def f(batch):
        enc = tok([p for p, _ in batch], [h for _, h in batch], truncation="only_first",
                  max_length=512, padding=True, return_tensors="pt").to(DEV)
        pooled = base(**enc).pooler_output
        return torch.softmax(head(pooled).float(), -1)[:, 0].cpu().tolist()
    return f, (base, head)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="", help="comma list: mc_roberta,mc_deberta,alignscore")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()

    rep = pd.read_csv(ROOT / "data" / "raw" / "TCGA_Reports.csv")
    rep["barcode"] = rep.patient_filename.str.split(".").str[0]
    text = dict(zip(rep.barcode, rep.text))

    cr = mf.checker_runs()
    rows = []
    for (model, field, cond), df in cr.items():
        df = df.head(a.limit) if a.limit else df
        for _, r in df.iterrows():
            rows.append({"model": model, "field": field, "condition": cond, "barcode": r.barcode,
                         "hyp": nli.hypothesis(field, str(r.predicted)), "evidence": str(r.evidence or "")})
    d = pd.DataFrame(rows)
    old = pd.read_parquet(OUT) if OUT.exists() else None

    every = [("mc_roberta", lambda: minicheck_fn("lytang/MiniCheck-RoBERTa-Large")),
             ("mc_deberta", lambda: minicheck_fn("lytang/MiniCheck-DeBERTa-v3-Large")),
             ("alignscore", alignscore_fn)]
    want = set(a.only.split(",")) if a.only else {n for n, _ in every}
    checkers = [(n, f) for n, f in every if n in want]

    # report-mode pairs: one per chunk, mapped back by index
    doc_pairs, owner = [], []
    for i, r in d.iterrows():
        for c in chunks(text.get(r.barcode, "")):
            doc_pairs.append((c, r.hyp)); owner.append(i)
    owner = np.array(owner)

    for name, load in checkers:
        f, held = load()
        t0 = pd.Timestamp.now()
        d[f"{name}_quote"] = score_pairs(list(zip(d.evidence, d.hyp)), f)
        tq = (pd.Timestamp.now() - t0).total_seconds() / len(d)
        t0 = pd.Timestamp.now()
        s = score_pairs(doc_pairs, f)
        d[f"{name}_report"] = pd.Series(s).groupby(owner).max().reindex(range(len(d))).values
        tr = (pd.Timestamp.now() - t0).total_seconds() / len(d)
        d[f"{name}_quote_s"], d[f"{name}_report_s"] = tq, tr
        print(f"{name}: {tq*1000:.1f} ms/record (quote), {tr*1000:.1f} ms/record (report)", flush=True)
        del held, f
        torch.cuda.empty_cache()

    d = d.drop(columns=["hyp", "evidence"])
    if old is not None and len(old) == len(d):
        for c in old.columns:
            if c not in d.columns:
                d[c] = old[c].values
    OUT.parent.mkdir(exist_ok=True)
    if not a.limit:
        d.to_parquet(OUT, index=False)
    print(d.describe().T.round(3))


if __name__ == "__main__":
    main()
