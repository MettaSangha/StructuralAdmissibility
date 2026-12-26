import numpy as np
import pandas as pd
import pytest

import sa
from sa.regimes import regime_feature_names


def _frame(n=300, seed=0):
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    df = pd.DataFrame(
        {
            "open": np.r_[close[0], close[:-1]],
            "high": close * 1.005,
            "low": close * 0.995,
            "close": close,
            "volume": rng.lognormal(3, 0.5, n),
        },
        index=pd.date_range("2022-01-01", periods=n, freq="h", tz="UTC"),
    )
    X = sa.build_features(df, vol_window=20)
    dyn = np.log(df["close"]).diff().reindex(X.index)
    return X, dyn


def test_regime_feature_names_and_build():
    X, dyn = _frame(300)
    window_x = X.iloc[-200:]
    window_d = dyn.iloc[-200:]
    vec, names = sa.build_regime_features(window_x, window_d, config=sa.RegimeConfig())
    assert len(vec) == len(names)
    assert names == regime_feature_names(sa.RegimeConfig())
    assert len(names) == 15  # 3 geometry + 2 dynamics + 10 topology
    assert np.isfinite(vec).all()


def test_regime_series_is_causal_to_the_past():
    X, dyn = _frame(300)
    full = sa.compute_regime_series(X, dyn, window=60)
    cut = 220
    truncated = sa.compute_regime_series(
        X.iloc[: cut + 1], dyn.iloc[: cut + 1], window=60
    )
    cutoff = X.index[cut]
    full_mask = full.timestamps <= cutoff
    trunc_mask = truncated.timestamps <= cutoff
    assert full_mask.sum() == trunc_mask.sum()
    np.testing.assert_allclose(
        full.features[full_mask], truncated.features[trunc_mask], atol=1e-12
    )


def test_regime_space_distance_and_heuristic_score():
    X, dyn = _frame(300)
    rs = sa.compute_regime_series(X, dyn, window=60)
    space = sa.RegimeSpace.fit(rs.features[:100], rs.feature_names)
    assert space.distance(rs.features[100], rs.features[100]) == 0.0
    assert space.distance(rs.features[100], rs.features[200]) > 0.0
    score = sa.heuristic_admissibility(rs.features[100], rs.features[101], space)
    assert 0.0 < score <= 1.0
    assert np.isnan(sa.heuristic_admissibility(None, rs.features[100], space))


def test_calibrator_is_monotone_and_bounded():
    scores = np.array([0.05, 0.1, 0.2, 0.4, 0.6, 0.8, 0.9, 0.95])
    labels = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    cal = sa.AdmissibilityCalibrator().fit(scores, labels)
    grid = np.array([0.0, 0.1, 0.3, 0.5, 0.7, 0.9, 1.0])
    p = cal.predict_score(grid)
    assert np.all((p >= 0) & (p <= 1))
    assert np.all(np.diff(p) >= -1e-12)
    proba = cal.predict_proba(np.array([0.2, 0.8]))
    assert np.allclose(proba.sum(axis=1), 1.0)
    with pytest.raises(ValueError):
        sa.AdmissibilityCalibrator().fit(scores, np.zeros_like(labels))


def test_constant_dynamics_gives_zero_with_flag():
    rng = np.random.default_rng(0)
    window = rng.normal(size=(200, 5))
    vec, names = sa.build_regime_features(
        window, np.zeros(200), config=sa.RegimeConfig()
    )
    assert vec[names.index("dyn_lyapunov_max")] == 0.0
    assert vec[names.index("dyn_sufficient")] == 0.0
    assert np.isfinite(vec).all()