"""End-to-end held-out evaluation of the verify-and-route procedure (Algorithm 1).

    python scripts/e2e_heldout.py

Every recipe is a complete decision procedure: abstentions are routed by rule,
answered records are scored, and a record is flagged when its score is at or
below a threshold. The threshold is fixed on the validation cells (the RQ3
cells, `cite`, same model and field) at 10% false-alarm rate and then applied
unchanged to extractions from the untouched test split. So the test figures
are what a deployment would get, including how far the false-alarm rate drifts
from its nominal budget.

Recipes and their measured cost (seconds per report, Table "cost"):
  rule            abstentions flagged, nothing else                 free
  clin+rule       clinical NLI                                      0.020
  gen+rule        general NLI                                       0.039
  alg1            value-in-quote + 1/2 general NLI (T, grade);      0.040
                  general NLI (histology)
  alg1+judge@b    alg1, judge re-ranks the uncertain share b        0.040 + b' * 3.42
                  (b' = b times the answered share)
  judge+rule      LLM judge on every answered record                3.42

The cascade follows Eq. (12): the band is the share b of answered records whose
cheap score is closest to the midpoint of the cheap score's range (0.75 for
alg1 on closed fields, 0.5 for NLI), and inside the band the judge reorders the
records over the cheap scores they jointly hold.

Writes results/e2e_heldout.json and paper/figures/fig_e2e_cost.pdf (recall at
exactly 10% FPR on the test split against cost).
"""
import json
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "src"), os.path.join(ROOT, "scripts")]
from tbv import audit, runlog, scoring  # noqa: E402
import revision_analysis as ra  # noqa: E402
import vq_heldout as vh  # noqa: E402

FPR = 0.10
BETAS = (0.10, 0.25, 0.50)
COST = {"gen": 0.039, "clin": 0.020, "vq": 0.0005, "judge": 3.42}
CLOSED = {"t", "grade"}


def cascade(cheap, judge, answered, beta, mid):
    """Eq. (12): judge re-ranks the uncertain share of answered records."""
    s = cheap.copy()
    idx = np.flatnonzero(answered)
    k = int(round(beta * len(idx)))
    if k < 2:
        return s
    band = idx[np.argsort(np.abs(cheap[idx] - mid), kind="stable")[:k]]
    values = np.sort(cheap[band])
    order = np.lexsort((cheap[band], judge[band]))   # by judge, ties by cheap score
    s[band[order]] = values
    return s


def recipes(df, field):
    ab = df.abstained.astype(bool).values
    ans = ~ab
    g = df.nli_general.fillna(.5).values.astype(float)
    cl = df.nli_medical.fillna(.5).values.astype(float)
    j = df.judge_score.fillna(.5).values.astype(float)
    if field in CLOSED:
        vq = np.array([False if a else bool(audit.value_supported(str(e), str(p), field))
                       for e, p, a in zip(df.evidence.fillna(""), df.predicted, ab)])
        a1, mid, c1 = vq.astype(float) + 0.5 * g, 0.75, COST["vq"] + COST["gen"]
    else:
        a1, mid, c1 = g, 0.5, COST["gen"]

    def routed(s):
        s = s.copy()
        s[ab] = -10.0
        return s
    share = float(ans.mean())
    out = {
        "rule": (np.where(ab, 0.0, 1.0), 0.0),
        "clin+rule": (routed(cl), COST["clin"]),
        "gen+rule": (routed(g), COST["gen"]),
        "alg1": (routed(a1), c1),
    }
    for b in BETAS:
        out[f"alg1+judge@{b:.2f}"] = (routed(cascade(a1, j, ans, b, mid)), c1 + b * share * COST["judge"])
    out["judge+rule"] = (routed(j), COST["judge"])
    return out


def bootstrap_recall(s, err, t, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    i_err = np.flatnonzero(err)
    vals = [(s[rng.choice(i_err, len(i_err))] <= t).mean() for _ in range(n)]
    return [round(float(np.percentile(vals, 2.5)), 3), round(float(np.percentile(vals, 97.5)), 3)]


def main():
    val = {(m, f): d for (m, f, c), d in ra.checker_runs().items() if c == "cite"}
    seen = set()
    for f in vh.SEEN_FILES:
        p = os.path.join(vh.A, f)
        if os.path.exists(p):
            seen |= set(pd.read_csv(p).barcode)
    res = {}
    for (model, field), rid in sorted(vh.test_checker_runs().items()):
        test = pd.DataFrame(runlog.load_records(rid))
        if "judge_score" not in test or test.judge_score.isna().all():
            print("skip (no judge):", model, field)
            continue
        test = test[~test.barcode.isin(seen)].reset_index(drop=True)
        vdf = val[(model, field)]
        err_t = test.is_error.values.astype(bool)
        err_v = vdf.is_error.values.astype(bool)
        R_t, R_v = recipes(test, field), recipes(vdf, field)
        cell = {"n": int(len(test)), "errors": int(err_t.sum()),
                "accuracy": round(float(1 - err_t.mean()), 3),
                "abstained": int(test.abstained.astype(bool).sum()),
                "val_run": str(vdf.run_id[0]) if "run_id" in vdf else None, "test_run": rid, "recipes": {}}
        for name, (s, cost) in R_t.items():
            t = scoring.errors_caught_at_fpr(R_v[name][0], err_v, fprs=(FPR,)).threshold_at_fpr[FPR]
            d = scoring.errors_caught_at_fpr(s, err_t, fprs=(FPR,))
            flag = s <= t
            acc_kept = float((~err_t[~flag]).mean()) if (~flag).any() else float("nan")
            cell["recipes"][name] = {
                "cost_s": round(cost, 4),
                "auroc": round(float(d.auroc), 3),
                "recall_oracle": round(float(d.recall_at_fpr[FPR]), 3),
                "val_threshold": float(t),
                "fpr_transfer": round(float(flag[~err_t].mean()), 3),
                "recall_transfer": round(float(flag[err_t].mean()), 3),
                "recall_transfer_ci": bootstrap_recall(s, err_t, t),
                "flagged_share": round(float(flag.mean()), 3),
                "accepted_accuracy": round(acc_kept, 3),
            }
        res[f"{model}|{field}"] = cell
        print(model, field, {k: (v["recall_transfer"], v["fpr_transfer"], v["accepted_accuracy"])
                             for k, v in cell["recipes"].items()})
    with open(os.path.join(ROOT, "results", "e2e_heldout.json"), "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=1)
    figure(res)


def figure(res):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import figstyle  # same style as scripts/make_figures.py: Times, at least 8 pt at print size
    figstyle.apply()
    fields = [f for f in ("t", "grade", "histology") if any(k.endswith("|" + f) for k in res)]
    title = {"t": "T category", "grade": "Grade", "histology": "Histology"}
    colour = {"qwen3:8b": "#0072B2", "llama3.1:8b": "#E69F00"}
    mark = {"rule": "s", "clin+rule": "^", "gen+rule": "v", "alg1": "*", "judge+rule": "D"}
    FREE = 3e-4
    fig, axes = plt.subplots(1, len(fields), figsize=(figstyle.TEXT_W, 2.2), sharey=False)
    axes = np.atleast_1d(axes)
    for ax, f in zip(axes, fields):
        for model in ("qwen3:8b", "llama3.1:8b"):
            key = f"{model}|{f}"
            if key not in res:
                continue
            r = res[key]["recipes"]
            casc = ["alg1"] + [k for k in r if k.startswith("alg1+judge")] + ["judge+rule"]
            xs = [max(r[k]["cost_s"], FREE) for k in casc]
            ax.plot(xs[:-1], [r[k]["recall_oracle"] for k in casc[:-1]], "-", color=colour[model], lw=1)
            for k, v in r.items():
                x = max(v["cost_s"], FREE)
                m = mark.get(k, "o")
                ax.plot(x, v["recall_oracle"], m, color=colour[model], ms=6 if m == "*" else 4,
                        mfc=colour[model] if k in ("alg1", "judge+rule") or k.startswith("alg1+") else "white")
        ax.set_xscale("log")
        ax.set_xlim(1.5e-4, 6)
        ax.set_xticks([FREE, 1e-2, 1e-1, 1, 3.42])
        ax.set_xticklabels(["free", "0.01", "0.1", "1", "3.4"])
        ax.set_xlabel("Cost (s / report, log)")
        ax.grid(alpha=.3, lw=.4)
    axes[0].set_ylabel("Recall at 10% FPR\n(unseen test split)")
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color=c, lw=1, label=m.split(":")[0]) for m, c in colour.items()]
    h += [Line2D([], [], color="k", ls="", marker=mark[k], mfc="white" if k not in ("alg1", "judge+rule") else "k",
                 label=lab, ms=4) for k, lab in [("rule", "rule only"), ("clin+rule", "clinical NLI"),
                                                ("gen+rule", "general NLI"), ("alg1", "Algorithm 1"),
                                                ("judge+rule", "judge on all")]]
    h += [Line2D([], [], color="k", ls="", marker="o", ms=4, label="Alg. 1 + judge on 10/25/50%")]
    fig.tight_layout(pad=0.3)
    fig.legend(handles=h, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 0.98),
               columnspacing=1.2, handletextpad=0.3)
    figstyle.sublabels(fig, list(axes), [f"({chr(97 + i)}) {title[f]}" for i, f in enumerate(fields)])
    out = os.path.join(ROOT, "paper", "figures", "fig_e2e_cost.pdf")
    fig.savefig(out, bbox_inches="tight", pad_inches=0.02)
    if os.environ.get("FIG_PREVIEW"):
        fig.savefig(os.path.join(os.environ["FIG_PREVIEW"], "fig_e2e_cost.png"), dpi=200,
                    bbox_inches="tight", pad_inches=0.02)
    print("wrote", out)


if __name__ == "__main__":
    if "--figure-only" in sys.argv:  # redraw from the saved results, no rescoring
        with open(os.path.join(ROOT, "results", "e2e_heldout.json"), encoding="utf-8") as fh:
            figure(json.load(fh))
    else:
        main()
