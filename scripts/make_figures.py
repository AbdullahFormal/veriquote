"""Build every paper figure from the run files. Output: paper/figures/*.pdf"""
import glob, json, os
import numpy as np, pandas as pd
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from tbv import runlog  # noqa: E402
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import figstyle  # noqa: E402  (scripts/figstyle.py: IEEE Access sizes and subfigure labels)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "paper", "figures")
os.makedirs(OUT, exist_ok=True)
# Times New Roman, drawn at print width, no text below 8 pt (IEEE Access).
figstyle.apply()
C = {"span": "#999999", "nli_general": "#0072B2", "nli_medical": "#009E73",
     "judge_score": "#D55E00", "qwen3:8b": "#0072B2", "llama3.1:8b": "#E69F00"}
FIELDS = ["t", "grade", "histology"]
FNAME = {"t": "T category", "grade": "Grade", "histology": "Histology"}
MODELS = ["qwen3:8b", "llama3.1:8b"]
W1 = figstyle.COL_W   # column width, inches
W2 = figstyle.TEXT_W  # text width, inches


def runs(kind="extract"):
    for d in sorted(glob.glob(os.path.join(ROOT, "runs", "20*think_off"))):
        if runlog.is_secondary(d):
            continue
        is_chk = "checkers" in os.path.basename(d)
        if (kind == "checkers") == is_chk:
            yield d


def headline_runs():
    """The 18 validation extraction cells only. Later runs on the same cell
    names (test split, chunk-size ablation) must not replace them."""
    for d in runs():
        m = json.load(open(os.path.join(d, "manifest.json"), encoding="utf-8"))
        c = m.get("config", {})
        if (m.get("n_records") == 500 and c.get("split", "val") == "val"
                and c.get("chunk_target", 700) == 700):
            yield d


def load(d):
    return pd.DataFrame(runlog.load_records(os.path.basename(d)))


def save(fig, name, sub=None):
    """sub: subfigure labels for fig.axes, placed centered below each panel."""
    fig.tight_layout(pad=0.3)
    if sub:
        figstyle.sublabels(fig, fig.axes[:len(sub)], sub)
    fig.savefig(os.path.join(OUT, name + ".pdf"), bbox_inches="tight", pad_inches=0.02)
    if os.environ.get("FIG_PREVIEW"):  # optional PNG previews for checking layout
        fig.savefig(os.path.join(os.environ["FIG_PREVIEW"], name + ".png"), dpi=200,
                    bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def fig_verbatim():
    # F10: n=600 per field (FINDINGS.md F10)
    vals = [("T", 51.5), ("Grade", 50.8), ("N", 22.2), ("M", 12.7), ("Histology", 9.0), ("AJCC stage", 4.3)]
    fig, ax = plt.subplots(figsize=(W1, 1.5))
    names, v = zip(*vals)
    cols = ["#0072B2" if n in ("T", "Grade", "Histology") else "#BBBBBB" for n in names]
    ax.barh(names[::-1], v[::-1], color=cols[::-1])
    for i, x in enumerate(v[::-1]):
        ax.text(x + 1, i, f"{x:.1f}%", va="center")
    ax.set_xlabel("Reports containing the registry label verbatim (%)")
    ax.set_xlim(0, 62)
    save(fig, "fig_verbatim")


def fig_rq1():
    a = pd.read_csv(os.path.join(ROOT, "results", "rq1_rq2_audit.csv"))
    a = a[a.condition == "direct"]
    fig, ax = plt.subplots(figsize=(W1, 1.7))
    x = np.arange(len(FIELDS))
    for j, m in enumerate(MODELS):
        s = a[a.model == m].set_index("field").loc[FIELDS]
        off = (j - 0.5) * 0.38
        ax.bar(x + off, s.raw, 0.36, color=C[m], alpha=0.45, label=f"{m.split(':')[0]} raw")
        ax.bar(x + off, s.supported - s.raw, 0.36, bottom=s.raw, color=C[m],
               label=f"{m.split(':')[0]} label-supported")
        for xi, (r, sp) in enumerate(zip(s.raw, s.supported)):
            ax.text(xi + off, sp + 0.01, f"{sp:.2f}", ha="center", fontsize=8)
    ax.set_xticks(x, [FNAME[f] for f in FIELDS])
    ax.set_ylim(0.4, 1.02)
    ax.set_ylabel("Accuracy (direct)")
    ax.legend(ncol=2, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.28))
    save(fig, "fig_rq1")


def paired_ci(a, b, n=4000, seed=0):
    rng = np.random.default_rng(seed)
    d = b - a
    idx = rng.integers(0, len(d), (n, len(d)))
    bs = d[idx].mean(1)
    return d.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5)


def fig_rq2():
    acc = {}
    for d in headline_runs():
        df = load(d)
        key = (df.model[0], df.field[0], df.condition[0])
        assert key not in acc, f"two headline runs for {key}"
        acc[key] = df.set_index("barcode").exact_match.astype(float)
    fig, axes = plt.subplots(1, 2, figsize=(W1, 1.75), sharey=True)
    for ax, cond in zip(axes, ["cite", "retrieve_cite"]):
        for j, m in enumerate(MODELS):
            for i, f in enumerate(FIELDS):
                base, other = acc[(m, f, "direct")], acc[(m, f, cond)]
                common = base.index.intersection(other.index)
                mu, lo, hi = paired_ci(base.loc[common].values, other.loc[common].values)
                y = i + (j - 0.5) * 0.3
                ax.errorbar(mu, y, xerr=[[mu - lo], [hi - mu]], fmt="o", ms=3, color=C[m],
                            capsize=1.5, lw=0.8, label=m.split(":")[0] if i == 0 else None)
        ax.axvline(0, color="k", lw=0.5, ls=":")
        ax.set_xlim(-0.17, 0.05)
        ax.set_xticks([-0.15, -0.1, -0.05, 0])
        ax.set_xlabel("Accuracy difference")
    axes[0].set_yticks(range(3), [FNAME[f] for f in FIELDS])
    axes[0].invert_yaxis()
    axes[1].legend(frameon=False, loc="lower left", handletextpad=0.2, borderaxespad=0.2)
    save(fig, "fig_rq2", sub=["(a) cite $-$ direct", "(b) retrieve-cite $-$ direct"])


CHK = [("span_score", "Span match", "span"), ("nli_general", "General NLI", "nli_general"),
       ("nli_medical", "Clinical NLI", "nli_medical"), ("judge_score", "LLM judge", "judge_score")]


def roc(scores, is_err):
    # an error should get a LOW confidence: flag = score below threshold
    order = np.argsort(scores, kind="mergesort")
    s, e = scores[order], is_err[order]
    tpr, fpr = [0.0], [0.0]
    P, N = e.sum(), (~e).sum()
    tp = fp = 0
    i = 0
    while i < len(s):
        j = i
        while j < len(s) and s[j] == s[i]:
            tp += e[j]; fp += not e[j]; j += 1
        tpr.append(tp / P); fpr.append(fp / N); i = j
    return np.array(fpr), np.array(tpr)


def checker_runs():
    out = {}
    for d in runs("checkers"):
        if not os.path.basename(d).startswith("20261012"):
            continue
        df = load(d)
        out[(df.model[0], df.field[0], df.condition[0])] = df
    return out


def fig_rq3_roc(cr):
    fig, axes = plt.subplots(1, 3, figsize=(W2, 2.0), sharey=True)
    for ax, f in zip(axes, FIELDS):
        df = cr[("qwen3:8b", f, "cite")]
        err = df.is_error.values.astype(bool)
        for col, name, ck in CHK:
            sc = df[col].fillna(0.5).values.astype(float)
            fpr, tpr = roc(sc, err)
            ax.plot(fpr, tpr, color=C[ck], lw=1, label=f"{name} ({np.trapezoid(tpr, fpr):.3f})")
        ax.plot([0, 1], [0, 1], color="k", lw=0.4, ls=":")
        ax.axvline(0.10, color="k", lw=0.4, ls="--")
        ax.set_title(f"{FNAME[f]} (qwen3, cite)")
        ax.set_xlabel("False-alarm rate on correct extractions")
        ax.legend(frameon=False, loc="lower right")
    axes[0].set_ylabel("Share of errors flagged")
    save(fig, "fig_rq3_roc")


COST = {"span_score": 0.001, "nli_general": 0.039, "nli_medical": 0.020, "judge_score": 3.42}


EXTRA = [("mc_roberta_quote", "MiniCheck (quote)", "#CC79A7"), ("alignscore_report", "AlignScore (report)", "#8C564B")]


def fig_rq3_cost(cr):
    xp = os.path.join(ROOT, "results", "extra_checkers.parquet")
    extra = pd.read_parquet(xp) if os.path.exists(xp) else None
    fig, axes = plt.subplots(1, 3, figsize=(W2, 1.9), sharey=True)
    for ax, f in zip(axes, FIELDS):
        for col, name, ck in CHK:
            for m, mk in zip(MODELS, ["o", "s"]):
                for cond, fill in [("cite", True), ("retrieve_cite", False)]:
                    df = cr[(m, f, cond)]
                    err = df.is_error.values.astype(bool)
                    fpr, tpr = roc(df[col].fillna(0.5).values.astype(float), err)
                    ax.scatter(COST[col], np.trapezoid(tpr, fpr), marker=mk, s=14,
                               facecolors=C[ck] if fill else "none", edgecolors=C[ck], lw=0.8)
        # Grounding fact-checkers (scripts/run_extra_checkers.py), if scored.
        if extra is not None:
            for col, name, colour in EXTRA:
                for m, mk in zip(MODELS, ["o", "s"]):
                    for cond, fill in [("cite", True), ("retrieve_cite", False)]:
                        df = cr[(m, f, cond)]
                        e = extra[(extra.model == m) & (extra.field == f) & (extra.condition == cond)]
                        sc = df.barcode.map(e.drop_duplicates("barcode").set_index("barcode")[col])
                        fpr, tpr = roc(sc.fillna(0.5).values.astype(float), df.is_error.values.astype(bool))
                        ax.scatter(float(e[col + "_s"].mean()), np.trapezoid(tpr, fpr), marker=mk, s=14,
                                   facecolors=colour if fill else "none", edgecolors=colour, lw=0.8)
        ax.set_xscale("log")
        # Plain decimals: superscript exponents would print below 8 pt.
        ax.set_xticks([1e-3, 1e-2, 1e-1, 1], ["0.001", "0.01", "0.1", "1"])
        ax.minorticks_off()
        ax.axhline(0.5, color="k", lw=0.4, ls=":")
        ax.set_xlabel("Checker cost (s / report, log)")
    axes[0].set_ylabel("AUROC")
    h = [plt.Line2D([], [], marker="o", ls="", color=C[ck], label=n) for _, n, ck in CHK]
    if extra is not None:
        h += [plt.Line2D([], [], marker="o", ls="", color=colour, label=name) for _, name, colour in EXTRA]
    h += [plt.Line2D([], [], marker="o", ls="", mfc="k", mec="k", label="qwen3"),
          plt.Line2D([], [], marker="s", ls="", mfc="k", mec="k", label="llama3.1"),
          plt.Line2D([], [], marker="o", ls="", mfc="none", mec="k", label="retrieve-cite")]
    fig.legend(handles=h, ncol=5, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 0.98),
               columnspacing=1.2, handletextpad=0.3)
    save(fig, "fig_rq3_cost", sub=["(a) T category", "(b) Grade", "(c) Histology"])


def fig_rq4():
    fig, axes = plt.subplots(2, 3, figsize=(W2, 3.0), sharex=True)
    for r, (m, tag) in enumerate([("qwen3:8b", "qwen3_8b"), ("llama3.1:8b", "llama3.1_8b")]):
        s = pd.read_csv(os.path.join(ROOT, "results", f"stability-{tag}", "rq4_cascade_summary.csv"))
        for c, f in enumerate(FIELDS):
            ax = axes[r, c]
            g = s[s.field == f].sort_values("escalate")
            x = g.escalate * 100
            ax.plot(x, g.plain, "o--", color="#999999", ms=2.5, lw=0.9, label="cascade, plain cheap stage")
            ax.plot(x, g.tuned, "o-", color=C[m], ms=2.5, lw=1.1, label="cascade, tuned cheap stage")
            ax.axhline(g.full_ens.iloc[0], color="#D55E00", lw=0.9, ls=":", label="full ensemble (judge on all)")
            ax.set_title(f"{FNAME[f]}, {m.split(':')[0]}")
            if c == 0:
                ax.set_ylabel("Recall @ 10% FPR")
            if r == 1:
                ax.set_xlabel("Records escalated to judge (%)")
    axes[0, 0].legend(frameon=False, loc="lower right")
    save(fig, "fig_rq4")


CLASSES = [("model_wrong", "Model wrong", "#0072B2"), ("model_missed", "Model missed stated value", "#56B4E9"),
           ("derived_from_prose", "Derived from prose", "#009E73"), ("fabricated_evidence", "Quote not in report", "#CC79A7"),
           ("both_unsupported", "Both unsupported", "#BBBBBB"),
           ("registry_contradicts_text", "Registry contradicts text*", "#D55E00"),
           ("ambiguous_multiple", "Multiple values stated*", "#E69F00"),
           ("abstained_label_absent", "Abstained, label absent*", "#F0E442")]


def fig_rq5():
    s = json.load(open(os.path.join(ROOT, "runs", "_audit", "audit_v2_summary.json")))
    rows = [("All", s["overall"])] + [(FNAME[f], s["by_field"][f]) for f in FIELDS]
    fig, ax = plt.subplots(figsize=(W1, 2.3))
    for i, (name, d) in enumerate(rows):
        tot = sum(d.values()); left = 0
        for k, lab, col in CLASSES:
            v = 100 * d.get(k, 0) / tot
            ax.barh(i, v, left=left, color=col, edgecolor="white", lw=0.3, label=lab if i == 0 else None)
            if v >= 8:
                ax.text(left + v / 2, i, f"{v:.0f}", ha="center", va="center", fontsize=8)
            left += v
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("Share of wrong extractions (%)")
    leg = ax.legend(ncol=2, frameon=False, loc="upper center", bbox_to_anchor=(0.42, -0.3),
                    title="* registry out of step with the report", title_fontsize=8,
                    columnspacing=0.8, handlelength=1.2, handletextpad=0.4)
    leg._legend_box.align = "left"
    save(fig, "fig_rq5")


def fig_sweep():
    # span-threshold sweep over the audited errors (scripts/paper_numbers_v2.py)
    sw = json.load(open(os.path.join(ROOT, "results", "v2_paper_numbers.json")))["sweep"]
    th = [s["th"] for s in sw]
    oos = [s["registry"] for s in sw]
    fab = [s["fab"] for s in sw]
    fig, ax = plt.subplots(figsize=(W1, 1.5))
    ax.plot(th, oos, "o-", color="#D55E00", ms=3, lw=1, label="Registry out of step")
    ax.plot(th, fab, "s-", color="#CC79A7", ms=3, lw=1, label="Quote not in report")
    ax.axvline(0.85, color="k", lw=0.4, ls="--")
    # Shade only the exact-match point (1.00), which is not defensible on OCR text.
    ax.axvspan(0.975, 1.015, color="#EEEEEE", lw=0)
    ax.set_xlim(0.68, 1.015)
    ax.set_xlabel("Span-match similarity threshold")
    ax.set_ylabel("Share of errors (%)")
    ax.legend(frameon=False)
    save(fig, "fig_sweep")


FRONTIER = {"t": ("20260930-162905-t-cite-qwen3_8b-think_off", "20261003-192243-t-cite-llama3.1_8b-think_off"),
            "grade": ("20260930-171057-grade-cite-qwen3_8b-think_off", "20261003-204153-grade-cite-llama3.1_8b-think_off"),
            "histology": ("20260930-175209-histology-cite-qwen3_8b-think_off", "20261003-213613-histology-cite-llama3.1_8b-think_off")}


def fig_frontier():
    """Accuracy of two local 8B models and a frontier model on the same 200
    reports per field, split by whether the report supports the registry label."""
    lab = pd.read_csv(os.path.join(ROOT, "release", "label_audit", "label_audit.csv"))
    fig, axes = plt.subplots(1, 3, figsize=(W2, 1.9), sharey=True)
    names = [("qwen3 8B", "#0072B2"), ("llama3.1 8B", "#E69F00"), ("Opus 5.5", "#CC79A7")]
    for ax, f in zip(axes, FIELDS):
        o = runlog.load_records(f"frontier-{f}-cite-claude-opus-5-5")
        bcs = [r["barcode"] for r in o]
        st = lab[lab.field == f].set_index("barcode").status.reindex(bcs).values
        sup = np.isin(st, ["stated", "ambiguous", "term_present"])
        accs = []
        for rid in FRONTIER[f]:
            d = {r["barcode"]: r["exact_match"] for r in runlog.load_records(rid)}
            accs.append(np.array([d[b] for b in bcs], float))
        accs.append(np.array([r["exact_match"] for r in o], float))
        groups = [("All", np.ones(len(bcs), bool)), ("In report", sup), ("Not in report", ~sup)]
        x = np.arange(len(groups))
        for j, ((nm, col), a) in enumerate(zip(names, accs)):
            ax.bar(x + (j - 1) * 0.26, [a[g].mean() for _, g in groups], 0.25, color=col, label=nm)
        ax.set_xticks(x, [f"{g}\n(n={m.sum()})" for g, m in groups])
        ax.set_ylim(0, 1.05)
    axes[0].set_ylabel("Accuracy (cite)")
    # Above the low "Not in report" bars, clear of every bar.
    axes[2].legend(frameon=False, loc="center right", bbox_to_anchor=(1.03, 0.5),
                   handlelength=1.0, handletextpad=0.4, borderaxespad=0.2)
    save(fig, "fig_frontier", sub=["(a) T category", "(b) Grade", "(c) Histology"])


def fig_chunk():
    base = {"t": "20260930-161703-t-direct-qwen3_8b-think_off", "grade": "20260930-165853-grade-direct-qwen3_8b-think_off"}
    runs = {("t", 700): "20260930-164439-t-retrieve_cite-qwen3_8b-think_off",
            ("grade", 700): "20260930-172602-grade-retrieve_cite-qwen3_8b-think_off"}
    for d in glob.glob(os.path.join(ROOT, "runs", "20261125-1[34]*retrieve_cite-qwen3_8b-think_off")):
        m = json.load(open(os.path.join(d, "manifest.json")))["config"]
        runs[(m["field"], m["chunk_target"])] = os.path.basename(d)
    fig, ax = plt.subplots(figsize=(W1, 1.6))
    for f, col in [("t", "#0072B2"), ("grade", "#D55E00")]:
        b = {r["barcode"]: r["exact_match"] for r in runlog.load_records(base[f])}
        xs, ys, lo, hi = [], [], [], []
        for c in (350, 700, 1400):
            r = {x["barcode"]: x["exact_match"] for x in runlog.load_records(runs[(f, c)])}
            k = sorted(set(r) & set(b))
            mu, l, h = paired_ci(np.array([b[i] for i in k], float), np.array([r[i] for i in k], float))
            xs.append(c); ys.append(mu); lo.append(mu - l); hi.append(h - mu)
        ax.errorbar(xs, ys, yerr=[lo, hi], fmt="o-", ms=3, lw=1, capsize=2, color=col, label=FNAME[f])
    ax.axhline(0, color="k", lw=0.5, ls=":")
    ax.set_xscale("log"); ax.set_xticks([350, 700, 1400], ["350", "700", "1400"]); ax.minorticks_off()
    ax.set_xlabel("Retrieval chunk size (characters, top-3 chunks)")
    ax.set_ylabel("Accuracy vs. full report")
    ax.legend(frameon=False, loc="lower right")
    save(fig, "fig_chunk")


if __name__ == "__main__":
    fig_verbatim(); fig_rq1(); fig_rq2()
    cr = checker_runs()
    fig_rq3_roc(cr); fig_rq3_cost(cr); fig_rq4(); fig_rq5(); fig_sweep()
    fig_frontier(); fig_chunk()
    print("figures written to", OUT)
