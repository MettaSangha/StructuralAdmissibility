"""Statistical inference for the H1-H3 experiment workstream.

This module implements the inference layer required by
``docs/EXPERIMENT_PROTOCOL.md`` section 5:

* incremental metrics for a candidate model against the same baseline on
  identical out-of-sample rows;
* moving-block bootstrap confidence intervals for the incremental metric
  (block length is supplied in **samples**; the analysis layer converts the
  protocol's daily blocks to the 24-hour evaluation grid: 5 daily samples =
  120 hours and 20 daily samples = 480 hours.  A 24-hour block would be a
  single daily observation and is therefore not used);
* a block permutation test that permutes target blocks while holding both
  prediction streams fixed, preserving within-block temporal dependence;
* Benjamini-Hochberg correction across the three pre-registered primary tests;
* approximate minimum detectable effects / power at the achieved sample size;
* degenerate-target and event-count guards.

Nothing here makes a predictive claim.  A confidence interval, a p-value, or a
low power calculation is evidence about a specific metric under a specific
null; it is not evidence of economic or trading value.

All functions are deterministic for a fixed ``seed`` and do not mutate their
inputs.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Mapping, Sequence
import numpy as np
from scipy.stats import norm, spearmanr
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    log_loss,
    r2_score,
    roc_auc_score,
)

__all__ = [
    "BootstrapResult",
    "PermutationResult",
    "PowerResult",
    "EventCounts",
    "IncrementalMetrics",
    "regression_metrics",
    "classification_metrics",
    "incremental_metrics",
    "moving_block_bootstrap_incremental",
    "block_permutation_incremental",
    "benjamini_hochberg",
    "power_mde",
    "event_counts",
    "degenerate_target",
    "block_indices",
    "primary_test_names",
]


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

REGRESSION_METRICS: tuple[str, ...] = ("r2", "mae", "rmse", "spearman")
CLASSIFICATION_METRICS: tuple[str, ...] = (
    "auc",
    "pr_auc",
    "log_loss",
    "brier",
    "accuracy_at_0.5",
)

# Direction in which a metric improves.  ``log_loss`` is the only loss where a
# *lower* value is better; deltas are sign-flipped so that ``delta`` always
# means "candidate minus baseline, positive = improvement".
_LOWER_IS_BETTER: frozenset[str] = frozenset({"log_loss"})


def _as_1d_float(name: str, values: np.ndarray | Sequence[float]) -> np.ndarray:
    arr = np.asarray(values, dtype=float).ravel()
    if arr.size == 0:
        raise ValueError(f"{name} must not be empty")
    if not np.isfinite(arr).all():
        raise ValueError(f"{name} contains non-finite values")
    return arr


def _check_pair(
    y_true: np.ndarray,
    pred_candidate: np.ndarray,
    pred_baseline: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    y = _as_1d_float("y_true", y_true)
    c = _as_1d_float("pred_candidate", pred_candidate)
    b = _as_1d_float("pred_baseline", pred_baseline)
    if not (y.size == c.size == b.size):
        raise ValueError("y_true, pred_candidate, and pred_baseline must have equal length")
    if y.size < 2:
        raise ValueError("at least two paired observations are required")
    return y, c, b


def regression_metrics(
    y_true: np.ndarray | Sequence[float],
    y_pred: np.ndarray | Sequence[float],
) -> dict[str, float]:
    """Out-of-sample regression metrics with explicit degenerate handling.

    ``r2`` and ``spearman`` are NaN when the target or prediction is constant
    or when there are too few observations; this is reported rather than
    silently replaced by zero.
    """

    y = _as_1d_float("y_true", y_true)
    p = _as_1d_float("y_pred", y_pred)
    if y.size != p.size:
        raise ValueError("y_true and y_pred must have the same length")
    err = p - y
    out: dict[str, float] = {
        "n": float(y.size),
        "mae": float(np.mean(np.abs(err))),
        "rmse": float(np.sqrt(np.mean(err**2))),
        "mean_error": float(np.mean(err)),
    }
    if np.unique(y).size > 1:
        out["r2"] = float(r2_score(y, p))
    else:
        out["r2"] = float("nan")
    if y.size > 2 and np.unique(y).size > 1 and np.unique(p).size > 1:
        out["spearman"] = float(spearmanr(y, p).statistic)
    else:
        out["spearman"] = float("nan")
    return out


def classification_metrics(
    y_true: np.ndarray | Sequence[int],
    y_score: np.ndarray | Sequence[float],
    *,
    eps: float = 1e-15,
) -> dict[str, float]:
    """Classification metrics with explicit degenerate handling.

    AUC, PR-AUC, and log loss are NaN when only one class is present.  Brier
    and accuracy remain defined.  Probabilities are clipped only for the log
    loss computation; the returned scores are unchanged.
    """

    y = np.asarray(y_true).ravel()
    if y.size == 0:
        raise ValueError("y_true must not be empty")
    if not np.isin(y, [0, 1]).all():
        raise ValueError("y_true must contain only 0/1 labels")
    y = y.astype(int)
    s = _as_1d_float("y_score", y_score)
    if s.size != y.size:
        raise ValueError("y_true and y_score must have the same length")

    out: dict[str, float] = {
        "n": float(y.size),
        "positive_rate": float(y.mean()),
        "accuracy_at_0.5": float(accuracy_score(y, (s >= 0.5).astype(int))),
        "brier": float(brier_score_loss(y, s)),
    }
    if np.unique(y).size < 2:
        out.update({"auc": float("nan"), "pr_auc": float("nan"), "log_loss": float("nan")})
        return out

    out["auc"] = float(roc_auc_score(y, s))
    out["pr_auc"] = float(average_precision_score(y, s))
    clipped = np.clip(s, eps, 1.0 - eps)
    out["log_loss"] = float(log_loss(y, np.column_stack([1.0 - clipped, clipped]), labels=[0, 1]))
    return out


def _metric_values(
    y: np.ndarray,
    pred: np.ndarray,
    *,
    kind: str,
) -> dict[str, float]:
    if kind == "regression":
        return regression_metrics(y, pred)
    if kind == "classification":
        return classification_metrics(y, pred)
    raise ValueError(f"unknown metric kind: {kind!r}")


def _delta(metric: str, candidate: float, baseline: float) -> float:
    """Incremental metric, signed so positive means the candidate is better."""

    if metric in _LOWER_IS_BETTER:
        return float(baseline - candidate)
    return float(candidate - baseline)


@dataclass(frozen=True)
class IncrementalMetrics:
    """Candidate-vs-baseline metrics on identical rows.

    ``candidate`` and ``baseline`` hold raw metric values.  ``delta`` holds
    improvements, signed so positive is better for every metric (log loss is
    flipped).  ``primary_delta`` is the delta of ``primary_metric``.
    """

    kind: str
    n: int
    candidate: dict[str, float]
    baseline: dict[str, float]
    delta: dict[str, float]
    primary_metric: str
    primary_delta: float

    def to_dict(self) -> dict[str, object]:
        return {
            "kind": self.kind,
            "n": self.n,
            "candidate": self.candidate,
            "baseline": self.baseline,
            "delta": self.delta,
            "primary_metric": self.primary_metric,
            "primary_delta": self.primary_delta,
        }


def incremental_metrics(
    y_true: np.ndarray | Sequence[float],
    pred_candidate: np.ndarray | Sequence[float],
    pred_baseline: np.ndarray | Sequence[float],
    *,
    kind: str = "regression",
    primary_metric: str | None = None,
) -> IncrementalMetrics:
    """Compute candidate, baseline, and incremental metrics on paired rows.

    Parameters
    ----------
    kind:
        ``"regression"`` (target ``log RV24``) or ``"classification"``
        (high-volatility flag).
    primary_metric:
        Metric used for ``primary_delta``.  Defaults to ``r2`` for regression
        and ``auc`` for classification, matching the protocol's primary
        metrics.
    """

    y, c, b = _check_pair(y_true, pred_candidate, pred_baseline)
    if kind not in {"regression", "classification"}:
        raise ValueError(f"unknown metric kind: {kind!r}")
    if primary_metric is None:
        primary_metric = "r2" if kind == "regression" else "auc"
    if primary_metric not in (
        REGRESSION_METRICS if kind == "regression" else CLASSIFICATION_METRICS
    ):
        raise ValueError(f"primary_metric {primary_metric!r} is not valid for {kind}")

    cand = _metric_values(y, c, kind=kind)
    base = _metric_values(y, b, kind=kind)
    delta = {m: _delta(m, cand[m], base[m]) for m in cand}
    return IncrementalMetrics(
        kind=kind,
        n=int(y.size),
        candidate=cand,
        baseline=base,
        delta=delta,
        primary_metric=primary_metric,
        primary_delta=_delta(primary_metric, cand[primary_metric], base[primary_metric]),
    )


# ---------------------------------------------------------------------------
# Block bootstrap
# ---------------------------------------------------------------------------


def block_indices(n: int, block_length: int, rng: np.random.Generator) -> np.ndarray:
    """Indices for one moving-block bootstrap sample of length ``n``.

    Blocks are drawn with replacement from all contiguous start positions and
    concatenated, then truncated to length ``n``.  ``block_length`` must be in
    ``[1, n]``.
    """

    n = int(n)
    block_length = int(block_length)
    if n < 1:
        raise ValueError("n must be positive")
    if block_length < 1:
        raise ValueError("block_length must be positive")
    if block_length > n:
        raise ValueError("block_length must not exceed n")
    n_blocks = int(np.ceil(n / block_length))
    starts = rng.integers(0, n - block_length + 1, size=n_blocks)
    pieces = [np.arange(s, s + block_length, dtype=int) for s in starts]
    return np.concatenate(pieces)[:n]


@dataclass(frozen=True)
class BootstrapResult:
    """Percentile moving-block bootstrap result for one incremental metric."""

    estimate: float
    ci_low: float
    ci_high: float
    standard_error: float
    n_boot: int
    alpha: float
    block_length: int
    n_obs: int
    metric: str
    fold_aware: bool

    def to_dict(self) -> dict[str, float | int | bool]:
        return {
            "estimate": self.estimate,
            "ci_low": self.ci_low,
            "ci_high": self.ci_high,
            "standard_error": self.standard_error,
            "n_boot": self.n_boot,
            "alpha": self.alpha,
            "block_length": self.block_length,
            "n_obs": self.n_obs,
            "metric": self.metric,
            "fold_aware": self.fold_aware,
        }


def _bootstrap_delta(
    y: np.ndarray,
    pred_candidate: np.ndarray,
    pred_baseline: np.ndarray,
    *,
    kind: str,
    primary_metric: str,
    idx: np.ndarray,
) -> float:
    inc = incremental_metrics(
        y[idx],
        pred_candidate[idx],
        pred_baseline[idx],
        kind=kind,
        primary_metric=primary_metric,
    )
    return float(inc.primary_delta)


def moving_block_bootstrap_incremental(
    y_true: np.ndarray | Sequence[float],
    pred_candidate: np.ndarray | Sequence[float],
    pred_baseline: np.ndarray | Sequence[float],
    *,
    kind: str = "regression",
    primary_metric: str | None = None,
    block_length: int = 20,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
    fold_ids: np.ndarray | Sequence[int] | None = None,
) -> BootstrapResult:
    """Moving-block bootstrap CI for the incremental primary metric.

    Parameters
    ----------
    block_length:
        Block length in **samples**.  The analysis layer converts protocol
        hours to samples with the evaluation stride (24h grid: 24h -> 1
        sample, 168h -> 7 samples).  If ``fold_ids`` is supplied, blocks are
        resampled independently within each fold and the fold blocks are
        concatenated in fold order; this avoids drawing blocks across purge
        gaps.
    n_boot:
        Number of bootstrap replications (2,000 by default).
    seed:
        Fixed seed for reproducibility.

    Returns
    -------
    BootstrapResult
        Percentile CI for the incremental primary metric.  The point estimate
        is computed on the full sample, not as the mean of replicates.
    """

    y, c, b = _check_pair(y_true, pred_candidate, pred_baseline)
    if kind not in {"regression", "classification"}:
        raise ValueError(f"unknown metric kind: {kind!r}")
    if primary_metric is None:
        primary_metric = "r2" if kind == "regression" else "auc"
    if block_length < 1:
        raise ValueError("block_length must be positive")
    if n_boot < 10:
        raise ValueError("n_boot must be at least 10")
    if not 0 < alpha < 1:
        raise ValueError("alpha must be in (0, 1)")

    n = int(y.size)
    effective_block = min(int(block_length), n)
    if fold_ids is None:
        folds = None
        fold_array = np.zeros(n, dtype=int)
    else:
        folds = np.asarray(fold_ids).ravel()
        if folds.size != n:
            raise ValueError("fold_ids must have the same length as the predictions")
        fold_array = folds
        # A fold shorter than the block cannot support block resampling; use
        # the whole fold as one block and record the effective length below.
        fold_sizes = np.asarray(
            [np.count_nonzero(fold_array == f) for f in np.unique(fold_array)],
            dtype=int,
        )
        if fold_sizes.size and int(fold_sizes.min()) < effective_block:
            effective_block = int(fold_sizes.min())

    estimate = _bootstrap_delta(
        y, c, b, kind=kind, primary_metric=primary_metric, idx=np.arange(n)
    )
    rng = np.random.default_rng(int(seed))
    replicates = np.empty(int(n_boot), dtype=float)
    for i in range(int(n_boot)):
        if folds is None:
            idx = block_indices(n, effective_block, rng)
        else:
            pieces: list[np.ndarray] = []
            for f in np.unique(fold_array):
                mask = fold_array == f
                pos = np.flatnonzero(mask)
                # Resample within this fold, then map back to global positions.
                local = block_indices(pos.size, min(effective_block, pos.size), rng)
                pieces.append(pos[local])
            idx = np.concatenate(pieces) if pieces else np.arange(0)
        replicates[i] = _bootstrap_delta(
            y, c, b, kind=kind, primary_metric=primary_metric, idx=idx
        )

    low, high = np.quantile(replicates, [alpha / 2.0, 1.0 - alpha / 2.0])
    return BootstrapResult(
        estimate=float(estimate),
        ci_low=float(low),
        ci_high=float(high),
        standard_error=float(np.std(replicates, ddof=1)) if n_boot > 1 else float("nan"),
        n_boot=int(n_boot),
        alpha=float(alpha),
        block_length=int(effective_block),
        n_obs=n,
        metric=primary_metric,
        fold_aware=folds is not None,
    )


# ---------------------------------------------------------------------------
# Block permutation test
# ---------------------------------------------------------------------------


def _permute_blocks_within(values: np.ndarray, block_length: int, rng: np.random.Generator) -> np.ndarray:
    """Permute contiguous blocks of a 1-D array, preserving within-block order."""

    values = np.asarray(values)
    n = values.size
    if block_length < 1:
        raise ValueError("block_length must be positive")
    if block_length > n:
        block_length = n
    n_blocks = int(np.ceil(n / block_length))
    blocks = [
        values[i * block_length : min(n, (i + 1) * block_length)]
        for i in range(n_blocks)
    ]
    order = rng.permutation(n_blocks)
    return np.concatenate([blocks[int(i)] for i in order])


def block_permutation_incremental(
    y_true: np.ndarray | Sequence[float],
    pred_candidate: np.ndarray | Sequence[float],
    pred_baseline: np.ndarray | Sequence[float],
    *,
    kind: str = "regression",
    primary_metric: str | None = None,
    block_length: int = 7,
    n_permutations: int = 2000,
    seed: int = 0,
    fold_ids: np.ndarray | Sequence[int] | None = None,
    alternative: str = "two-sided",
) -> PermutationResult:
    """Block-permutation test for the incremental primary metric.

    The null permutes target blocks (within each fold when ``fold_ids`` is
    supplied) while holding both prediction streams fixed.  This preserves
    within-block temporal dependence in the target and destroys the
    candidate/baseline target relationship.  It is not a test of market
    predictability in general; it is a test of incremental out-of-sample
    association on these rows.

    The p-value is ``(1 + #{|null| >= |observed|}) / (n_permutations + 1)``
    for a two-sided test.
    """

    y, c, b = _check_pair(y_true, pred_candidate, pred_baseline)
    if kind not in {"regression", "classification"}:
        raise ValueError(f"unknown metric kind: {kind!r}")
    if primary_metric is None:
        primary_metric = "r2" if kind == "regression" else "auc"
    if block_length < 1:
        raise ValueError("block_length must be positive")
    if n_permutations < 1:
        raise ValueError("n_permutations must be positive")
    if alternative not in {"two-sided", "greater", "less"}:
        raise ValueError("alternative must be 'two-sided', 'greater', or 'less'")

    n = int(y.size)
    effective_block = min(int(block_length), n)
    observed = _bootstrap_delta(
        y, c, b, kind=kind, primary_metric=primary_metric, idx=np.arange(n)
    )

    if fold_ids is None:
        fold_array = np.zeros(n, dtype=int)
        folds = None
    else:
        folds = np.asarray(fold_ids).ravel()
        if folds.size != n:
            raise ValueError("fold_ids must have the same length as the predictions")
        fold_array = folds

    rng = np.random.default_rng(int(seed))
    null = np.empty(int(n_permutations), dtype=float)
    for i in range(int(n_permutations)):
        if folds is None:
            y_perm = _permute_blocks_within(y, effective_block, rng)
        else:
            pieces = []
            for f in np.unique(fold_array):
                mask = fold_array == f
                pos = np.flatnonzero(mask)
                yp = _permute_blocks_within(y[pos], min(effective_block, pos.size), rng)
                pieces.append(yp)
            y_perm = np.concatenate(pieces) if pieces else y.copy()
        null[i] = _bootstrap_delta(
            y_perm, c, b, kind=kind, primary_metric=primary_metric, idx=np.arange(n)
        )

    if alternative == "two-sided":
        exceed = np.sum(np.abs(null) >= abs(observed))
    elif alternative == "greater":
        exceed = np.sum(null >= observed)
    else:
        exceed = np.sum(null <= observed)
    p_value = float((exceed + 1) / (n_permutations + 1))

    return PermutationResult(
        statistic=float(observed),
        p_value=min(1.0, p_value),
        null_samples=null,
        n_permutations=int(n_permutations),
        alternative=alternative,
        block_length=int(effective_block),
        n_obs=n,
        metric=primary_metric,
        fold_aware=folds is not None,
    )


@dataclass(frozen=True)
class PermutationResult:
    """Block-permutation result for one incremental metric."""

    statistic: float
    p_value: float
    null_samples: np.ndarray
    n_permutations: int
    alternative: str
    block_length: int
    n_obs: int
    metric: str
    fold_aware: bool

    def to_dict(self, include_null: bool = False) -> dict[str, object]:
        out: dict[str, object] = {
            "statistic": self.statistic,
            "p_value": self.p_value,
            "n_permutations": self.n_permutations,
            "alternative": self.alternative,
            "block_length": self.block_length,
            "n_obs": self.n_obs,
            "metric": self.metric,
            "fold_aware": self.fold_aware,
        }
        if include_null:
            out["null_samples"] = self.null_samples.tolist()
        return out


# ---------------------------------------------------------------------------
# Multiple testing and power
# ---------------------------------------------------------------------------


def benjamini_hochberg(pvals: np.ndarray | Sequence[float]) -> np.ndarray:
    """Benjamini-Hochberg adjusted p-values (FDR control).

    The input order is preserved.  NaN is not accepted; degenerate tests
    should be assigned p = 1.0 explicitly by the caller.
    """

    p = np.asarray(pvals, dtype=float).ravel()
    if p.size == 0:
        return np.array([], dtype=float)
    if not np.isfinite(p).all() or np.any(p < 0) or np.any(p > 1):
        raise ValueError("p-values must be finite and in [0, 1]")
    n = int(p.size)
    order = np.argsort(p, kind="mergesort")
    ranked = p[order]
    adjusted = ranked * n / np.arange(1, n + 1, dtype=float)
    # Enforce monotonicity from the largest p-value downward.
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
    adjusted = np.clip(adjusted, 0.0, 1.0)
    out = np.empty(n, dtype=float)
    out[order] = adjusted
    return out


def bh_with_nan(pvals: np.ndarray | Sequence[float]) -> np.ndarray:
    """BH that treats NaN p-values as 1.0 (degenerate/unavailable tests)."""

    p = np.asarray(pvals, dtype=float).ravel()
    if np.any(np.isnan(p)):
        p = np.where(np.isnan(p), 1.0, p)
    return benjamini_hochberg(p)


@dataclass(frozen=True)
class PowerResult:
    """Approximate minimum detectable effect for an incremental metric.

    ``mde_95`` is the smallest effect whose 95% CI would exclude zero given the
    observed bootstrap standard error; ``mde_80`` is the smallest effect
    detectable with 80% power at the stated alpha.  This is an approximate
    retrospective calculation, not a formal power analysis for R2 or AUC.
    """

    estimate: float
    standard_error: float
    n_obs: int
    block_length: int
    alpha: float
    power: float
    mde_95: float
    mde_80: float
    effective_n_approx: float
    note: str

    def to_dict(self) -> dict[str, float | int | str]:
        return {
            "estimate": self.estimate,
            "standard_error": self.standard_error,
            "n_obs": self.n_obs,
            "block_length": self.block_length,
            "alpha": self.alpha,
            "power": self.power,
            "mde_95": self.mde_95,
            "mde_80": self.mde_80,
            "effective_n_approx": self.effective_n_approx,
            "note": self.note,
        }


def power_mde(
    estimate: float,
    standard_error: float,
    *,
    n_obs: int,
    block_length: int = 1,
    alpha: float = 0.05,
    power: float = 0.80,
) -> PowerResult:
    """Approximate MDE from an observed estimate and bootstrap standard error.

    A null result with an MDE larger than the smallest practical effect is
    **inconclusive**, not evidence of zero edge.
    """

    if not np.isfinite(estimate):
        raise ValueError("estimate must be finite")
    if not np.isfinite(standard_error) or standard_error < 0:
        raise ValueError("standard_error must be finite and non-negative")
    if n_obs < 1:
        raise ValueError("n_obs must be positive")
    if not 0 < alpha < 1:
        raise ValueError("alpha must be in (0, 1)")
    if not 0 < power < 1:
        raise ValueError("power must be in (0, 1)")
    z_alpha = float(norm.ppf(1.0 - alpha / 2.0))
    z_beta = float(norm.ppf(power))
    mde_95 = z_alpha * standard_error
    mde_80 = (z_alpha + z_beta) * standard_error
    return PowerResult(
        estimate=float(estimate),
        standard_error=float(standard_error),
        n_obs=int(n_obs),
        block_length=int(block_length),
        alpha=float(alpha),
        power=float(power),
        mde_95=float(mde_95),
        mde_80=float(mde_80),
        effective_n_approx=float(n_obs) / float(max(1, int(block_length))),
        note=(
            "Approximate retrospective MDE using the bootstrap standard error; "
            "not a formal power calculation for R2, AUC, or PR-AUC."
        ),
    )


# ---------------------------------------------------------------------------
# Degenerate targets and event counts
# ---------------------------------------------------------------------------


def degenerate_target(
    y: np.ndarray | Sequence[float],
    *,
    kind: str = "regression",
) -> dict[str, object]:
    """Report whether a target is degenerate for the requested metric.

    Regression: non-finite values, fewer than two distinct values, or a
    constant target.  Classification: non-0/1 labels, a single class, or
    fewer than two observations.
    """

    arr = np.asarray(y).ravel()
    reasons: list[str] = []
    if arr.size == 0:
        reasons.append("empty target")
    if not np.isfinite(arr).all():
        reasons.append("non-finite target values")
    if kind == "regression":
        if np.unique(arr).size < 2:
            reasons.append("constant regression target")
    elif kind == "classification":
        if not np.isin(arr, [0, 1]).all():
            reasons.append("classification target is not 0/1")
        if np.unique(arr).size < 2:
            reasons.append("single-class classification target")
    else:
        raise ValueError(f"unknown kind: {kind!r}")
    return {
        "kind": kind,
        "n": int(arr.size),
        "n_unique": int(np.unique(arr).size),
        "degenerate": bool(len(reasons) > 0),
        "reasons": reasons,
    }


@dataclass(frozen=True)
class EventCounts:
    """Event counts and a minimum-event adequacy flag for classification labels."""

    n: int
    positives: int
    negatives: int
    positive_rate: float
    min_class_count: int
    adequate: bool
    reasons: tuple[str, ...]

    def to_dict(self) -> dict[str, int | float | bool | list[str]]:
        return {
            "n": self.n,
            "positives": self.positives,
            "negatives": self.negatives,
            "positive_rate": self.positive_rate,
            "min_class_count": self.min_class_count,
            "adequate": self.adequate,
            "reasons": list(self.reasons),
        }


def event_counts(y: np.ndarray | Sequence[int], *, min_events: int = 30) -> EventCounts:
    """Count positives/negatives and flag whether both classes are adequately represented.

    ``adequate`` is False when either class has fewer than ``min_events``
    observations or the target is not binary.  This supports the protocol's
    instruction to mark low-event H3 secondary labels inconclusive rather than
    making a definitive claim.
    """

    y_arr = np.asarray(y).ravel()
    if y_arr.size == 0:
        return EventCounts(0, 0, 0, float("nan"), 0, False, ("empty target",))
    if not np.isin(y_arr, [0, 1]).all():
        return EventCounts(
            int(y_arr.size),
            int(np.sum(y_arr == 1)),
            int(np.sum(y_arr == 0)),
            float(np.mean(y_arr == 1)),
            0,
            False,
            ("non-binary target",),
        )
    y_int = y_arr.astype(int)
    positives = int(np.sum(y_int == 1))
    negatives = int(np.sum(y_int == 0))
    reasons: list[str] = []
    if positives < min_events:
        reasons.append(f"positives < {min_events}")
    if negatives < min_events:
        reasons.append(f"negatives < {min_events}")
    return EventCounts(
        n=int(y_arr.size),
        positives=positives,
        negatives=negatives,
        positive_rate=float(positives / y_arr.size),
        min_class_count=int(min(positives, negatives)),
        adequate=bool(len(reasons) == 0),
        reasons=tuple(reasons),
    )


def primary_test_names() -> tuple[str, str, str]:
    """The three pre-registered primary tests, in BH order of hypothesis."""

    return ("H1_delta_r2", "H2_delta_r2", "H3_delta_auc")