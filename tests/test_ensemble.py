import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tbv import ensemble, scoring


def synthetic(n=400, seed=0):
    """A detection problem with a known answer.

    `span_score` is informative, `nli_general` weakly so, and the rest are
    noise. A working tuner should concentrate weight on the first and switch
    off the pure-noise features.
    """
    rng = np.random.default_rng(seed)
    is_error = rng.random(n) < 0.3
    records = []
    for err in is_error:
        records.append({
            "span_score": rng.normal(0.35 if err else 0.85, 0.12),
            "nli_general": rng.normal(0.45 if err else 0.65, 0.25),
            "nli_medical": rng.random(),
            "judge_score": rng.random(),
            "evidence_len": rng.integers(10, 200),
            "retrieval_rank": rng.integers(0, 5),
            "ocr_cer": rng.random() * 0.2,
        })
    return ensemble.build_matrix(records), is_error


class TestFeatureMatrix:
    def test_shape_and_range(self):
        X, _ = synthetic(50)
        assert X.shape == (50, len(ensemble.FEATURES))
        assert X.min() >= 0.0 and X.max() <= 1.0

    def test_missing_values_become_neutral_not_zero(self):
        X = ensemble.build_matrix([
            {"span_score": None, "nli_general": None, "nli_medical": None,
             "judge_score": None, "evidence_len": None, "retrieval_rank": None,
             "ocr_cer": None}
        ])
        cols = {f: X[0, i] for i, f in enumerate(ensemble.FEATURES)}
        # An absent checker is uninformative; mapping it to 0 would be
        # indistinguishable from "confidently wrong".
        for f in ("span_score", "nli_general", "nli_medical", "judge_score"):
            assert cols[f] == 0.5
        # Crucially, a missing OCR rate must NOT read as "perfect OCR", and an
        # absent retrieval rank must not read as "worst rank".
        assert cols["ocr_cer"] == 0.5
        assert cols["retrieval_rank"] == 0.5
        # evidence_len is the exception: no quote genuinely has zero length.
        assert cols["evidence_len"] == 0.0

    def test_retrieval_rank_is_inverted(self):
        X = ensemble.build_matrix([
            {"retrieval_rank": 0}, {"retrieval_rank": 4}
        ], features=("retrieval_rank",))
        assert X[0, 0] > X[1, 0]


class TestEnsembleScoring:
    def test_inactive_features_are_ignored(self):
        X, _ = synthetic(20)
        active = np.zeros(X.shape[1], bool)
        active[0] = True
        e = ensemble.Ensemble(np.ones(X.shape[1]), active)
        assert np.allclose(e.score(X), X[:, 0])

    def test_empty_ensemble_is_neutral(self):
        X, _ = synthetic(20)
        e = ensemble.Ensemble(np.ones(X.shape[1]), np.zeros(X.shape[1], bool))
        assert np.allclose(e.score(X), 0.5)

    def test_cost_counts_only_active_features(self):
        active = np.zeros(len(ensemble.FEATURES), bool)
        active[list(ensemble.FEATURES).index("judge_score")] = True
        e = ensemble.Ensemble(np.ones(len(ensemble.FEATURES)), active)
        assert e.cost() == ensemble.DEFAULT_COSTS["judge_score"]
        assert ensemble.Ensemble(
            np.ones(len(ensemble.FEATURES)), np.zeros(len(ensemble.FEATURES), bool)
        ).cost() == 0.0


class TestBaselines:
    def test_best_single_finds_the_informative_feature(self):
        X, is_error = synthetic(600)
        r = ensemble.baseline_best_single(X, is_error)
        assert r.ensemble.active[list(ensemble.FEATURES).index("span_score")]
        assert r.recall > 0.3

    def test_mean_baseline_runs_and_uses_everything(self):
        X, is_error = synthetic(300)
        r = ensemble.baseline_mean(X, is_error)
        assert r.ensemble.active.all() and 0.0 <= r.recall <= 1.0

    def test_logistic_baseline_beats_chance(self):
        pytest.importorskip("sklearn")
        X, is_error = synthetic(600)
        r = ensemble.baseline_logistic(X, is_error)
        assert r.auroc > 0.6


class TestTuning:
    def test_de_beats_the_mean_baseline(self):
        pytest.importorskip("scipy")
        X, is_error = synthetic(600)
        tuned = ensemble.tune_de(X, is_error, maxiter=25, popsize=12)
        mean = ensemble.baseline_mean(X, is_error)
        # Half the features are pure noise, so an unweighted mean should lose.
        assert tuned.recall >= mean.recall
        assert tuned.n_evaluations > 0

    def test_ga_improves_over_its_own_first_generation(self):
        X, is_error = synthetic(500)
        r = ensemble.tune_ga(X, is_error, generations=25, pop=24)
        assert r.history[-1] >= r.history[0]
        assert r.algorithm == "genetic_algorithm"

    def test_nsga2_returns_a_front_spanning_cost(self):
        pytest.importorskip("pymoo")
        X, is_error = synthetic(400)
        front = ensemble.tune_nsga2(X, is_error, generations=12, pop=24)
        assert len(front) >= 2
        assert front == sorted(front, key=lambda r: r.cost_s)
        # The point of the front: cheaper options should exist alongside
        # expensive ones, not collapse to a single configuration.
        assert front[-1].cost_s > front[0].cost_s

    def test_fitness_rejects_an_empty_feature_set(self):
        X, is_error = synthetic(100)
        genome = np.zeros(2 * X.shape[1])
        assert ensemble.fitness(genome, X, is_error) == 0.0


class TestHonestEvaluation:
    def test_tuning_on_noise_does_not_produce_real_recall(self):
        """Guard against reporting a tuner that only memorised the split."""
        pytest.importorskip("scipy")
        rng = np.random.default_rng(1)
        X = rng.random((300, len(ensemble.FEATURES)))
        is_error = rng.random(300) < 0.3
        tuned = ensemble.tune_de(X, is_error, maxiter=15, popsize=10)
        held_out = rng.random((300, len(ensemble.FEATURES)))
        held_error = rng.random(300) < 0.3
        d = scoring.errors_caught_at_fpr(tuned.ensemble.score(held_out), held_error)
        assert d.recall_at_fpr[0.10] < 0.45


class TestDiscreteCheckerThresholds:
    """F14: a checker emitting few distinct values must not report a recall it
    did not earn. The old quantile threshold landed on a tied value and swept
    up everything sharing it, so the judge (four values) and span matching
    (almost all 1.0) both reported a fabricated 1.000."""

    def test_judge_style_four_valued_checker_reports_honest_fpr(self):
        from tbv import scoring
        import numpy as np
        rng = np.random.default_rng(0)
        # 80 correct, 20 errors, scores drawn from the judge's four levels.
        correct = rng.choice([1.0, 0.5, 0.15, 0.0], 80, p=[0.75, 0.15, 0.07, 0.03])
        errors = rng.choice([1.0, 0.5, 0.15, 0.0], 20, p=[0.30, 0.30, 0.25, 0.15])
        scores = np.concatenate([correct, errors])
        is_error = np.concatenate([np.zeros(80, bool), np.ones(20, bool)])

        d = scoring.errors_caught_at_fpr(scores, is_error, fprs=(0.05, 0.10))
        for fpr in (0.05, 0.10):
            # The whole point: never spend more false alarms than budgeted.
            assert d.achieved_fpr[fpr] <= fpr + 1e-9
            assert d.recall_at_fpr[fpr] <= 1.0

    def test_constant_checker_cannot_flag_anything(self):
        from tbv import scoring
        import numpy as np
        scores = np.full(100, 1.0)
        is_error = np.concatenate([np.zeros(70, bool), np.ones(30, bool)])
        d = scoring.errors_caught_at_fpr(scores, is_error, fprs=(0.10,))
        # A single threshold flags everything or nothing; within a 10% budget
        # it must be nothing.
        assert d.recall_at_fpr[0.10] == 0.0
        assert d.achieved_fpr[0.10] == 0.0

    def test_span_style_saturated_checker_is_not_credited(self):
        from tbv import scoring
        import numpy as np
        # 99% of quotes exist, as measured in F13: almost all scores are 1.0.
        scores = np.concatenate([np.full(79, 1.0), [0.4],
                                 np.full(18, 1.0), [0.3, 0.2]])
        is_error = np.concatenate([np.zeros(80, bool), np.ones(20, bool)])
        d = scoring.errors_caught_at_fpr(scores, is_error, fprs=(0.20,))
        assert d.achieved_fpr[0.20] <= 0.20
        # Only the genuinely low-scoring errors are catchable.
        assert d.recall_at_fpr[0.20] <= 0.15

    def test_continuous_checker_still_hits_its_budget(self):
        from tbv import scoring
        import numpy as np
        rng = np.random.default_rng(1)
        scores = np.concatenate([rng.normal(0.8, 0.1, 300), rng.normal(0.3, 0.1, 100)])
        is_error = np.concatenate([np.zeros(300, bool), np.ones(100, bool)])
        d = scoring.errors_caught_at_fpr(scores, is_error, fprs=(0.10,))
        assert d.achieved_fpr[0.10] <= 0.10
        # A well-separated continuous checker should get close to its budget
        # rather than being made needlessly conservative by the fix.
        assert d.achieved_fpr[0.10] > 0.05
        assert d.recall_at_fpr[0.10] > 0.7
