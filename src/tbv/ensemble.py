"""RQ4: combining the checkers, and tuning that combination.

Each checker emits one score per extraction. The ensemble is a weighted sum plus
a decision threshold, and the contribution is not the model but how it is tuned:
weights, threshold and the active feature subset are searched together, against
a fitness that reflects what a reviewer actually cares about.

The fitness is *errors caught at a fixed false-alarm rate*, not accuracy and not
AUROC. Accuracy is meaningless on an imbalanced detection problem, and AUROC
optimises a ranking nobody deploys -- somebody has to pick a threshold. Tuning
and reporting against the same quantity (D12) also removes a common way to
accidentally overstate a result.

The multi-objective form adds compute cost as a third axis, which is what makes
the cheap checkers worth having: an ensemble that consults the LLM judge only
when span matching and entailment disagree can approach judge-level detection at
a fraction of its cost. That trade-off curve is the finding, not a single point
on it.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .scoring import errors_caught_at_fpr

# Order is fixed: weight vectors are meaningless without it, and runs are
# compared across models and fields.
FEATURES = (
    "span_score",       # checker 1: does the quote exist
    "nli_general",      # checker 2: general-domain entailment
    "nli_medical",      # checker 3: clinical entailment
    "judge_score",      # checker 4: model-as-judge
    "evidence_len",     # cheap: very short quotes tend to under-support
    "retrieval_rank",   # cheap: evidence from a poorly ranked chunk is weaker
    "ocr_cer",          # cheap: a quote that matched only after heavy correction
)

# Seconds per extraction, used as the third NSGA-II objective and as the price
# of every cost comparison in RQ4. The cheap features are free because they are
# by-products of work already done.
#
# Re-derived 2026-10-13 from the logs rather than from the earlier estimates,
# which were wrong in the one place it mattered: the judge was set at 2.5 s
# against a measured median of 3.42 s over 5,996 calls, understating by 37% the
# single feature the whole cost argument turns on. The direction of that error
# flattered judge-heavy ensembles, so every conclusion drawn under it was
# conservative, but it still has to be right.
#
#   judge_score   median of judge_latency_s over all 5,996 judged records in
#                 the 12 scored cells (mean 3.73, so the median is the kinder
#                 figure to the judge and is used for that reason)
#   nli_general   nli_seconds_general / n_records, mean over the 12 cells.
#                 Includes the one-time model load amortised over the run, so
#                 it overstates marginal cost; left as measured rather than
#                 adjusted downward.
#   nli_medical   the same measurement with the GPU already warm, which is why
#                 it is half the general figure despite identical architecture.
DEFAULT_COSTS = {
    "span_score": 0.001,
    "nli_general": 0.039,
    "nli_medical": 0.020,
    "judge_score": 3.42,
    "evidence_len": 0.0,
    "retrieval_rank": 0.0,
    "ocr_cer": 0.0,
}


def build_matrix(records: list[dict], features: tuple[str, ...] = FEATURES) -> np.ndarray:
    """Assemble the feature matrix, with each column scaled to [0, 1] so a
    weight vector is comparable across features.

    Missing values become 0.5 rather than 0: an absent checker score is
    uninformative, and mapping it to the bottom of the range would make
    "not measured" indistinguishable from "confidently wrong".
    """
    cols = []
    for name in features:
        raw = np.array([r.get(name) for r in records], dtype=object)
        vals = np.array([np.nan if v is None else float(v) for v in raw], dtype=float)

        # NaN is preserved through every transform so the neutral fill below
        # applies uniformly. The one exception is evidence_len: a missing quote
        # genuinely has zero length, and that is informative rather than
        # unknown. Filling ocr_cer or retrieval_rank with a concrete value here
        # would be a real error -- an unlocated span would score as having
        # perfect OCR, and a non-retrieval condition as having the worst
        # possible rank.
        if name == "evidence_len":
            vals = np.log1p(np.nan_to_num(vals, nan=0.0))
        elif name == "retrieval_rank":
            # Lower rank is better; invert so every feature points the same way.
            with np.errstate(invalid="ignore"):
                vals = 1.0 / (1.0 + vals)
        elif name == "ocr_cer":
            vals = 1.0 - np.clip(vals, 0, 1)

        finite = vals[np.isfinite(vals)]
        if finite.size and np.ptp(finite) > 0:
            vals = (vals - finite.min()) / np.ptp(finite)
        vals[~np.isfinite(vals)] = 0.5
        cols.append(vals)
    return np.column_stack(cols)


@dataclass
class Ensemble:
    weights: np.ndarray
    active: np.ndarray                      # boolean feature mask
    features: tuple[str, ...] = FEATURES

    def score(self, X: np.ndarray) -> np.ndarray:
        w = self.weights * self.active
        total = w.sum()
        if total <= 0:
            return np.full(len(X), 0.5)
        return X @ (w / total)

    def cost(self, costs: dict[str, float] = None) -> float:
        costs = costs or DEFAULT_COSTS
        return float(sum(costs[f] for f, a in zip(self.features, self.active) if a))

    def as_dict(self) -> dict:
        return {
            "weights": {f: float(w) for f, w in zip(self.features, self.weights)},
            "active": [f for f, a in zip(self.features, self.active) if a],
            "cost_s": self.cost(),
        }


def _decode(genome: np.ndarray, n: int) -> Ensemble:
    """Genome layout: n weights in [0,1], then n activation gates in [0,1].

    A gate above 0.5 switches its feature on. Encoding selection as a continuous
    gate rather than a binary variable lets the same representation be used by
    differential evolution, a GA and NSGA-II without special-casing.
    """
    return Ensemble(weights=genome[:n], active=genome[n:2 * n] > 0.5)


def fitness(
    genome: np.ndarray,
    X: np.ndarray,
    is_error: np.ndarray,
    fpr: float = 0.10,
    allowed: np.ndarray = None,
) -> float:
    """Negated recall at the target false-alarm rate, for minimisers.

    `allowed` restricts which features the search may switch on. Used to tune a
    judge-free ensemble, so that tuning and the expense of the judge can be
    told apart instead of being bought together.
    """
    ens = _decode(genome, X.shape[1])
    if allowed is not None:
        ens = Ensemble(ens.weights, ens.active & allowed, ens.features)
    if not ens.active.any():
        return 0.0
    d = errors_caught_at_fpr(ens.score(X), is_error, fprs=(fpr,))
    r = d.recall_at_fpr[fpr]
    return -r if np.isfinite(r) else 0.0


@dataclass
class TuneResult:
    ensemble: Ensemble
    recall: float
    auroc: float
    cost_s: float
    algorithm: str
    n_evaluations: int
    history: list[float] = field(default_factory=list)


def tune_de(
    X: np.ndarray,
    is_error: np.ndarray,
    fpr: float = 0.10,
    seed: int = 0,
    maxiter: int = 60,
    popsize: int = 20,
    allowed: np.ndarray = None,
) -> TuneResult:
    """Differential evolution over weights and feature gates.

    `allowed` restricts the feature subset, so the same optimiser can tune a
    judge-free ensemble for the cheap stage of a cascade.
    """
    from scipy.optimize import differential_evolution

    n = X.shape[1]
    history: list[float] = []

    result = differential_evolution(
        fitness,
        bounds=[(0.0, 1.0)] * (2 * n),
        args=(X, is_error, fpr, allowed),
        seed=seed,
        maxiter=maxiter,
        popsize=popsize,
        polish=False,
        callback=lambda xk, convergence=None: history.append(
            -fitness(xk, X, is_error, fpr, allowed)
        ) or False,
    )

    ens = _decode(result.x, n)
    if allowed is not None:
        ens = Ensemble(ens.weights, ens.active & allowed, ens.features)
    d = errors_caught_at_fpr(ens.score(X), is_error, fprs=(fpr,))
    return TuneResult(
        ensemble=ens,
        recall=d.recall_at_fpr[fpr],
        auroc=d.auroc,
        cost_s=ens.cost(),
        algorithm="differential_evolution",
        n_evaluations=int(result.nfev),
        history=history,
    )


def tune_ga(
    X: np.ndarray,
    is_error: np.ndarray,
    fpr: float = 0.10,
    seed: int = 0,
    generations: int = 60,
    pop: int = 40,
) -> TuneResult:
    """A plain generational GA: tournament selection, blend crossover, Gaussian
    mutation, elitism of one. Kept simple and explicit because it is a baseline
    the DE and NSGA-II results are compared against."""
    rng = np.random.default_rng(seed)
    n = X.shape[1]
    population = rng.random((pop, 2 * n))
    scores = np.array([-fitness(g, X, is_error, fpr) for g in population])
    history, evaluations = [float(scores.max())], pop

    for _ in range(generations):
        parents = []
        for _ in range(pop):
            a, b = rng.integers(0, pop, 2)
            parents.append(population[a if scores[a] >= scores[b] else b])
        parents = np.array(parents)

        alpha = rng.random((pop, 2 * n))
        shuffled = parents[rng.permutation(pop)]
        children = alpha * parents + (1 - alpha) * shuffled
        mutate = rng.random(children.shape) < 0.15
        children = np.clip(children + mutate * rng.normal(0, 0.2, children.shape), 0, 1)

        children[0] = population[scores.argmax()]
        population = children
        scores = np.array([-fitness(g, X, is_error, fpr) for g in population])
        evaluations += pop
        history.append(float(scores.max()))

    best = _decode(population[scores.argmax()], n)
    d = errors_caught_at_fpr(best.score(X), is_error, fprs=(fpr,))
    return TuneResult(best, d.recall_at_fpr[fpr], d.auroc, best.cost(),
                      "genetic_algorithm", evaluations, history)


def tune_nsga2(
    X: np.ndarray,
    is_error: np.ndarray,
    fpr: float = 0.10,
    seed: int = 0,
    generations: int = 60,
    pop: int = 60,
    costs: dict[str, float] | None = None,
) -> list[TuneResult]:
    """Three-objective search returning the whole Pareto front.

    Objectives: maximise errors caught, minimise false alarms, minimise compute.
    The front is the result -- a single 'best' point would discard exactly the
    trade-off this research question exists to characterise.
    """
    from pymoo.algorithms.moo.nsga2 import NSGA2
    from pymoo.core.problem import ElementwiseProblem
    from pymoo.optimize import minimize

    n = X.shape[1]
    cost_table = costs or DEFAULT_COSTS

    class Problem(ElementwiseProblem):
        def __init__(self):
            super().__init__(n_var=2 * n, n_obj=3, xl=0.0, xu=1.0)

        def _evaluate(self, x, out, *args, **kwargs):
            ens = _decode(x, n)
            if not ens.active.any():
                out["F"] = [0.0, 1.0, 0.0]
                return
            s = ens.score(X)
            d = errors_caught_at_fpr(s, is_error, fprs=(fpr,))
            recall = d.recall_at_fpr[fpr]
            threshold = d.threshold_at_fpr[fpr]
            actual_fpr = float((s[~is_error] <= threshold).mean())
            out["F"] = [
                -(recall if np.isfinite(recall) else 0.0),
                actual_fpr,
                ens.cost(cost_table),
            ]

    res = minimize(
        Problem(),
        NSGA2(pop_size=pop),
        ("n_gen", generations),
        seed=seed,
        verbose=False,
    )

    front = []
    for x, f in zip(np.atleast_2d(res.X), np.atleast_2d(res.F)):
        ens = _decode(x, n)
        d = errors_caught_at_fpr(ens.score(X), is_error, fprs=(fpr,))
        front.append(TuneResult(ens, -float(f[0]), d.auroc, float(f[2]),
                                "nsga2", int(res.algorithm.evaluator.n_eval)))
    return sorted(front, key=lambda r: r.cost_s)


# --------------------------------------------------------------------------
# Baselines the tuned ensemble must beat (the proposal's comparison set)
# --------------------------------------------------------------------------

def baseline_best_single(X: np.ndarray, is_error: np.ndarray, fpr: float = 0.10) -> TuneResult:
    best, best_recall = None, -1.0
    for i in range(X.shape[1]):
        active = np.zeros(X.shape[1], bool)
        active[i] = True
        ens = Ensemble(np.ones(X.shape[1]), active)
        r = errors_caught_at_fpr(ens.score(X), is_error, fprs=(fpr,)).recall_at_fpr[fpr]
        if np.isfinite(r) and r > best_recall:
            best, best_recall = ens, r
    d = errors_caught_at_fpr(best.score(X), is_error, fprs=(fpr,))
    return TuneResult(best, best_recall, d.auroc, best.cost(), "best_single", X.shape[1])


def baseline_mean(X: np.ndarray, is_error: np.ndarray, fpr: float = 0.10) -> TuneResult:
    ens = Ensemble(np.ones(X.shape[1]), np.ones(X.shape[1], bool))
    d = errors_caught_at_fpr(ens.score(X), is_error, fprs=(fpr,))
    return TuneResult(ens, d.recall_at_fpr[fpr], d.auroc, ens.cost(), "mean", 1)


def baseline_logistic(X: np.ndarray, is_error: np.ndarray, fpr: float = 0.10,
                      seed: int = 0) -> TuneResult:
    from sklearn.linear_model import LogisticRegression

    model = LogisticRegression(max_iter=1000, random_state=seed).fit(X, ~is_error)
    w = np.clip(model.coef_[0], 0, None)
    ens = Ensemble(w, np.ones(X.shape[1], bool))
    d = errors_caught_at_fpr(ens.score(X), is_error, fprs=(fpr,))
    return TuneResult(ens, d.recall_at_fpr[fpr], d.auroc, ens.cost(), "logistic", 1)


# --------------------------------------------------------------------------
# The cascade baseline
# --------------------------------------------------------------------------
# Added after a literature check (Q5): the prevailing pattern for cheap
# verification is not a weighted ensemble at all but a *cascade* -- run the
# cheap checker on everything, escalate only the uncertain cases to the
# expensive one. FactEHR-style pipelines and several fact-checking systems are
# built this way, and it is the obvious objection to RQ4: why tune a parallel
# combination when a cascade gets most of the benefit for almost nothing?
#
# So the cascade is given a fair run rather than argued against. It is swept
# across escalation budgets to produce its own cost/recall curve, directly
# comparable to the NSGA-II front, because comparing a tuned ensemble against
# a single hand-set cascade would be a rigged fight.


def cheap_mask(features: tuple[str, ...] = FEATURES,
               costs: dict[str, float] = None,
               budget: float = 0.1) -> np.ndarray:
    """Features affordable on every record. Everything except the judge."""
    costs = costs or DEFAULT_COSTS
    return np.array([costs[f] <= budget for f in features])


def cascade_scores(
    X: np.ndarray,
    escalation: float = 0.25,
    features: tuple[str, ...] = FEATURES,
    cheap: "Ensemble" = None,
) -> np.ndarray:
    """Cheap checkers on everything; the judge on the least certain fraction.

    `escalation` is the share of extractions forwarded to the judge. Certainty
    is distance from the middle of the cheap score's range: a cheap score near
    0.5 is the checker declining to commit, which is exactly the case worth
    paying for.

    Separate from `baseline_cascade` because a cascade has no fitted weights --
    only a budget -- so it has to be applied directly to a test matrix.
    Routing it through `Ensemble.score` would silently evaluate the cheap stage
    alone and understate it.

    The judge **re-ranks within the uncertain band** rather than overwriting
    the score outright. Writing raw judge values into a vector of cheap scores
    looks like the obvious implementation and is not: the two are not
    calibrated to each other, so splicing them destroys the global ordering
    that recall-at-fixed-FPR is computed from, and the cascade then scores
    worse the *more* it escalates. That is an artefact of the splice, not a
    property of cascades. Mapping the judge's ranking into the band the cheap
    stage already assigned keeps one coherent ordering and gives the cascade
    the strongest fair form of the design: the cheap stage decides who is
    clearly right or clearly wrong, the judge arbitrates the middle.

    `cheap` optionally supplies a *tuned* first stage in place of the
    equal-weight default. This is what makes a matched-cost comparison possible
    at all. Feature cost here is all-or-nothing per feature, so a weighted
    ensemble is either judge-free at 0.04 s or judge-on-everything at 2.5 s,
    with nothing in between; the Pareto front simply has no point to compare
    against a cascade at 0.67 s. A cascade prices the judge per record instead,
    which is a genuine advantage of the design rather than an artefact. Putting
    a tuned ensemble in its cheap stage lets the two be compared at the same
    price, and isolates what tuning contributes from what the judge contributes.
    """
    judge_i = features.index("judge_score")
    mask = np.ones(X.shape[1], bool)
    mask[judge_i] = False

    if cheap is None:
        cheap = Ensemble(np.ones(X.shape[1]), mask, features)
    final = cheap.score(X)
    n_esc = int(round(escalation * len(X)))
    if n_esc == 0:
        return final

    uncertain = np.argsort(np.abs(final - 0.5))[:n_esc]
    lo, hi = final[uncertain].min(), final[uncertain].max()
    if hi <= lo:
        return final

    order = np.argsort(np.argsort(X[uncertain, judge_i]))
    denom = max(1, len(uncertain) - 1)
    final[uncertain] = lo + (hi - lo) * order / denom
    return final


def cascade_cost(
    escalation: float = 0.25,
    costs: dict[str, float] = None,
    features: tuple[str, ...] = FEATURES,
) -> float:
    """The cheap pass on everything plus the judge on the escalated share
    only, which is the whole point of the design."""
    costs = costs or DEFAULT_COSTS
    return (sum(costs[f] for f in features if f != "judge_score")
            + escalation * costs["judge_score"])


def baseline_cascade(
    X: np.ndarray,
    is_error: np.ndarray,
    fpr: float = 0.10,
    escalation: float = 0.25,
    costs: dict[str, float] = None,
    features: tuple[str, ...] = FEATURES,
) -> TuneResult:
    judge_i = features.index("judge_score")
    mask = np.ones(X.shape[1], bool)
    mask[judge_i] = False

    d = errors_caught_at_fpr(cascade_scores(X, escalation, features),
                             is_error, fprs=(fpr,))
    # The returned Ensemble is a stand-in: a cascade is not a weighted sum, so
    # its weights carry no meaning. Only `recall` and `cost_s` are comparable,
    # and test-set evaluation must go through `cascade_scores`.
    return TuneResult(Ensemble(np.ones(X.shape[1]), mask, features),
                      d.recall_at_fpr[fpr], d.auroc,
                      cascade_cost(escalation, costs, features),
                      f"cascade@{escalation:.2f}", 1)


def cascade_curve(
    X: np.ndarray,
    is_error: np.ndarray,
    fpr: float = 0.10,
    budgets: tuple[float, ...] = (0.0, 0.05, 0.10, 0.25, 0.50, 1.0),
    costs: dict[str, float] = None,
) -> list[TuneResult]:
    """The cascade's own cost/recall curve, for comparison against the front."""
    return [baseline_cascade(X, is_error, fpr, b, costs) for b in budgets]
