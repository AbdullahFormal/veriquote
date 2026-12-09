"""Analyses added in the paper revision (no model calls).

    python scripts/revision_analysis.py

Writes results/revision/*.csv and paper/figures/fig_calibration.pdf, fig_cancer_type.pdf:
  - McNemar exact tests for paired accuracy (RQ2)
  - DeLong tests for paired AUROC differences (RQ3)
  - checker calibration: expected calibration error + reliability diagram (RQ3)
  - per-cancer-type accuracy and macro-F1 (RQ1)
  - qualitative examples per error class (RQ5)
"""
import glob, json, math, os
import numpy as np, pandas as pd
from scipy import stats
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from tbv import runlog  # noqa: E402
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "results", "revision")
FIG = os.path.join(ROOT, "paper", "figures")
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.size": 7, "font.family": "serif", "pdf.fonttype": 42,
                     "axes.spines.top": False, "axes.spines.right": False})
CHECKERS = ["span_score", "nli_general", "nli_medical", "judge_score"]
NAMES = {"span_score": "Span match", "nli_general": "General NLI", "nli_medical": "Clinical NLI", "judge_score": "LLM judge"}
COL = {"span_score": "#999999", "nli_general": "#0072B2", "nli_medical": "#009E73", "judge_score": "#D55E00"}


def load(d):
    return pd.DataFrame(runlog.load_records(os.path.basename(d)))


def extraction_runs():
    out = {}
    for d in sorted(glob.glob(os.path.join(ROOT, "runs", "2026*think_off"))):
        if "checkers" in d or runlog.is_secondary(d):
            continue
        df = load(d)
        if len(df) < 400 or df.get("chunk_target") is not None:
            continue
        key = (df.model[0], df.field[0], df.condition[0])
        out.setdefault(key, df)  # earliest full run per cell
    return out


def checker_runs(prefix="20261012"):
    out = {}
    for d in sorted(glob.glob(os.path.join(ROOT, "runs", prefix + "*checkers*"))):
        if runlog.is_secondary(d):
            continue
        df = load(d)
        out[(df.model[0], df.field[0], df.condition[0])] = df
    return out


# ---------------- McNemar ----------------
def mcnemar(a, b):
    """Exact two-sided McNemar on paired 0/1 outcomes."""
    n01 = int(((a == 1) & (b == 0)).sum())
    n10 = int(((a == 0) & (b == 1)).sum())
    n = n01 + n10
    p = 1.0 if n == 0 else min(1.0, 2 * stats.binom.cdf(min(n01, n10), n, 0.5))
    return n01, n10, p


def run_mcnemar(ex):
    rows = []
    for (m, f, c), df in ex.items():
        if c == "direct":
            continue
        base = ex[(m, f, "direct")].set_index("barcode").exact_match.astype(int)
        oth = df.set_index("barcode").exact_match.astype(int)
        idx = base.index.intersection(oth.index)
        n01, n10, p = mcnemar(base.loc[idx].values, oth.loc[idx].values)
        rows.append(dict(model=m, field=f, condition=c, n=len(idx), lost=n01, gained=n10,
                         diff=round((oth.loc[idx].mean() - base.loc[idx].mean()), 3), p=p))
    r = pd.DataFrame(rows).sort_values(["model", "field", "condition"])
    # Holm correction across the 12 comparisons
    order = np.argsort(r.p.values)
    holm = np.empty(len(r))
    running = 0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(r) - rank) * r.p.values[i]))
        holm[i] = running
    r["p_holm"] = holm
    r.to_csv(os.path.join(OUT, "mcnemar_rq2.csv"), index=False)
    return r


# ---------------- DeLong ----------------
def _midrank(x):
    j = np.argsort(x, kind="mergesort"); z = x[j]; n = len(x)
    t = np.zeros(n); i = 0
    while i < n:
        k = i
        while k < n and z[k] == z[i]:
            k += 1
        t[i:k] = 0.5 * (i + k - 1) + 1
        i = k
    out = np.empty(n); out[j] = t
    return out


def delong(pos_scores, neg_scores):
    """Fast DeLong (Sun & Xu 2014). pos/neg: arrays (k checkers x m), (k x n)."""
    k, m = pos_scores.shape; n = neg_scores.shape[1]
    tx = np.array([_midrank(r) for r in pos_scores])
    ty = np.array([_midrank(r) for r in neg_scores])
    tz = np.array([_midrank(np.r_[pos_scores[i], neg_scores[i]]) for i in range(k)])
    auc = tz[:, :m].sum(1) / m / n - (m + 1) / 2 / n
    v01 = (tz[:, :m] - tx) / n
    v10 = 1 - (tz[:, m:] - ty) / m
    s = np.cov(v01) / m + np.cov(v10) / n
    return auc, s


def run_delong(cr):
    comps = [("nli_medical", "nli_general"), ("judge_score", "nli_general"), ("judge_score", "nli_medical")]
    rows = []
    for (m, f, c), df in cr.items():
        err = df.is_error.values.astype(bool)
        # a wrong extraction should receive a LOW confidence -> use -score as the error score
        S = np.vstack([-df[k].fillna(0.5).values.astype(float) for k in CHECKERS])
        auc, cov = delong(S[:, err], S[:, ~err])
        for a, b in comps:
            i, j = CHECKERS.index(a), CHECKERS.index(b)
            d = auc[i] - auc[j]
            var = cov[i, i] + cov[j, j] - 2 * cov[i, j]
            z = d / math.sqrt(var) if var > 0 else 0.0
            rows.append(dict(model=m, field=f, condition=c, a=a, b=b, auc_a=round(auc[i], 3),
                             auc_b=round(auc[j], 3), diff=round(d, 3),
                             ci_lo=round(d - 1.96 * math.sqrt(max(var, 0)), 3),
                             ci_hi=round(d + 1.96 * math.sqrt(max(var, 0)), 3),
                             p=2 * (1 - stats.norm.cdf(abs(z)))))
    r = pd.DataFrame(rows).sort_values(["a", "b", "field", "model", "condition"])
    r.to_csv(os.path.join(OUT, "delong_rq3.csv"), index=False)
    return r


# ---------------- Calibration ----------------
def ece(score, correct, bins=10):
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(score, edges[1:-1]), 0, bins - 1)
    e = 0.0
    for b in range(bins):
        mask = idx == b
        if mask.any():
            e += mask.mean() * abs(score[mask].mean() - correct[mask].mean())
    return e


def run_calibration(cr):
    rows = []
    for (m, f, c), df in cr.items():
        correct = (~df.is_error.values.astype(bool)).astype(float)
        for k in CHECKERS:
            s = df[k].fillna(0.5).values.astype(float)
            rows.append(dict(model=m, field=f, condition=c, checker=k, ece=round(ece(s, correct), 3),
                             mean_score=round(s.mean(), 3), accuracy=round(correct.mean(), 3)))
    r = pd.DataFrame(rows)
    r.to_csv(os.path.join(OUT, "calibration_rq3.csv"), index=False)
    # reliability diagram: grade and T, qwen3, cite
    fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.0), sharey=True)
    for ax, f in zip(axes, ["t", "grade", "histology"]):
        df = cr[("qwen3:8b", f, "cite")]
        correct = (~df.is_error.values.astype(bool)).astype(float)
        for k in CHECKERS:
            s = df[k].fillna(0.5).values.astype(float)
            edges = np.linspace(0, 1, 11)
            idx = np.clip(np.digitize(s, edges[1:-1]), 0, 9)
            xs, ys = [], []
            for b in range(10):
                mk = idx == b
                if mk.sum() >= 10:
                    xs.append(s[mk].mean()); ys.append(correct[mk].mean())
            e = r[(r.model == "qwen3:8b") & (r.field == f) & (r.condition == "cite") & (r.checker == k)].ece.iloc[0]
            ax.plot(xs, ys, "o-", ms=2.5, lw=1, color=COL[k], label=f"{NAMES[k]} (ECE {e:.2f})")
        ax.plot([0, 1], [0, 1], "k:", lw=0.5)
        ax.set_title({"t": "T category", "grade": "Grade", "histology": "Histology"}[f] + " (qwen3, cite)", fontsize=7)
        ax.set_xlabel("Checker score (bin mean)")
        ax.legend(fontsize=5, frameon=False, loc="upper left")
    axes[0].set_ylabel("Share of extractions correct")
    fig.tight_layout(pad=0.3)
    fig.savefig(os.path.join(FIG, "fig_calibration.pdf"), bbox_inches="tight")
    if os.environ.get("FIG_PREVIEW"):
        fig.savefig(os.path.join(os.environ["FIG_PREVIEW"], "fig_calibration.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)
    return r


# ---------------- Per cancer type ----------------
def macro_f1(gold, pred):
    labels = sorted(set(gold))
    f1s = []
    for l in labels:
        tp = sum((g == l) and (p == l) for g, p in zip(gold, pred))
        fp = sum((g != l) and (p == l) for g, p in zip(gold, pred))
        fn = sum((g == l) and (p != l) for g, p in zip(gold, pred))
        f1s.append(0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return float(np.mean(f1s))


def run_cancer_type(ex):
    rows, f1rows = [], []
    for (m, f, c), df in ex.items():
        if c != "direct":
            continue
        # macro-F1 needs predictions mapped onto the gold vocabulary: correct -> gold label
        gold = df.gold.astype(str).tolist()
        pred = [g if em else f"__wrong__{p}" for g, p, em in zip(gold, df.predicted.astype(str), df.exact_match)]
        f1rows.append(dict(model=m, field=f, n=len(df), accuracy=round(df.exact_match.mean(), 3),
                           macro_f1=round(macro_f1(gold, pred), 3), n_classes=len(set(gold))))
        for proj, g in df.groupby("project_id"):
            rows.append(dict(model=m, field=f, project=proj.replace("TCGA-", ""), n=len(g),
                             accuracy=g.exact_match.mean()))
    f1 = pd.DataFrame(f1rows).sort_values(["field", "model"])
    f1.to_csv(os.path.join(OUT, "macro_f1_rq1.csv"), index=False)
    r = pd.DataFrame(rows)
    r.to_csv(os.path.join(OUT, "cancer_type_rq1.csv"), index=False)
    # figure: per-project accuracy, both models, projects with n>=15 in every model
    fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.4))
    for ax, f in zip(axes, ["t", "grade", "histology"]):
        s = r[r.field == f].pivot_table(index="project", columns="model", values="accuracy")
        nmin = r[r.field == f].pivot_table(index="project", columns="model", values="n").min(axis=1)
        s = s[nmin >= 15].sort_values("qwen3:8b")
        y = np.arange(len(s))
        ax.scatter(s["qwen3:8b"], y, s=10, color="#0072B2", label="qwen3")
        ax.scatter(s["llama3.1:8b"], y, s=10, marker="s", color="#E69F00", label="llama3.1")
        ax.set_yticks(y, s.index, fontsize=5.5)
        ax.set_xlim(0, 1)
        ax.set_title({"t": "T category", "grade": "Grade", "histology": "Histology"}[f] + " (direct)", fontsize=7)
        ax.set_xlabel("Accuracy (projects with n $\\geq$ 15)")
    axes[0].legend(fontsize=5.5, frameon=False, loc="lower right")
    fig.tight_layout(pad=0.3)
    fig.savefig(os.path.join(FIG, "fig_cancer_type.pdf"), bbox_inches="tight")
    if os.environ.get("FIG_PREVIEW"):
        fig.savefig(os.path.join(os.environ["FIG_PREVIEW"], "fig_cancer_type.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)
    return f1, r


# ---------------- Qualitative examples ----------------
def run_examples():
    a = pd.read_csv(os.path.join(ROOT, "runs", "_audit", "audit.csv"))
    a = a[a.evidence.fillna("").str.len().between(10, 110)]
    rows = []
    for cls in ["registry_contradicts_text", "derived_from_prose", "abstained_label_absent",
                "ambiguous_multiple", "model_missed", "model_wrong", "fabricated_evidence"]:
        g = a[a.mechanical_class == cls].sort_values(["field", "barcode"])
        for _, r in g.head(6).iterrows():
            rows.append(dict(cls=cls, barcode=r.barcode, field=r.field, model=r.model, gold=r.gold,
                             predicted=r.predicted, evidence=r.evidence, stated=r.stated_values))
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "examples_rq5_candidates.csv"), index=False)


if __name__ == "__main__":
    ex = extraction_runs()
    cr = checker_runs()
    print(run_mcnemar(ex).to_string())
    d = run_delong(cr)
    print(d[d.a == "nli_medical"].to_string())
    print(d[(d.a == "judge_score") & (d.b == "nli_general")].to_string())
    cal = run_calibration(cr)
    print(cal.pivot_table(index=["field", "model", "condition"], columns="checker", values="ece").round(2).to_string())
    f1, _ = run_cancer_type(ex)
    print(f1.to_string())
    run_examples()
    print("written to", OUT)
