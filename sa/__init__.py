"""StructuralAdmissibility research package.

This package contains corrected, independently testable implementations of the
mathematical components sketched in the original prototype.  It intentionally
does not present heuristic scores as probabilities and does not claim market
predictive superiority without out-of-sample evidence.
"""

from .config import (
    DataConfig,
    DynamicsConfig,
    ExperimentConfig,
    FeatureConfig,
    GeometryConfig,
    RegimeConfig,
    TopologyConfig,
)
from .data import (
    DataQualityReport,
    DataValidationError,
    clean_ohlcv,
    synthetic_ohlcv,
)
from .features import build_features, feature_names, fit_feature_scaler, transform_features
from .geometry import GeometryFeatures, local_covariance_geometry, geometry_features
from .dynamics import (
    LyapunovEstimate,
    benettin_lyapunov,
    embed_series,
    estimate_max_lyapunov,
    estimate_max_lyapunov_series,
)
from .topology import (
    PersistenceSummary,
    persistence_entropy,
    persistent_homology,
    topology_features,
    wasserstein_distance,
    bottleneck_distance,
)
from .regimes import (
    AdmissibilityCalibrator,
    RegimeSpace,
    RegimeState,
    RegimeSeries,
    build_regime_features,
    compute_regime_series,
    heuristic_admissibility,
)
from .evaluation import (
    baseline_atr,
    baseline_realized_vol,
    chronological_split,
    classification_metrics,
    evaluate_walk_forward,
    pca_reconstruction_error,
    regression_metrics,
    rolling_covariance,
    turnover_net_returns,
    validate_walk_forward,
    walk_forward_folds,
)
from .information_theory import (
    conditional_mutual_information,
    gaussian_mutual_information,
    mutual_information,
    shannon_entropy,
    transfer_entropy,
)
from .random_matrix_theory import (
    correlation_matrix,
    denoise_covariance,
    eigenvector_participation_ratio,
    marchenko_pastur_cdf,
    marchenko_pastur_pdf,
    mp_ks_test,
    noise_edge,
    sample_covariance,
    spectral_summary,
    spiked_covariance_data,
)
from .measurements import Measurement, MeasurementSet
from .validation import (
    benjamini_hochberg,
    bootstrap_ci,
    holm_bonferroni,
    permutation_test_correlation,
    permutation_test_two_sample,
    phase_randomized_surrogate,
    surrogate_test,
)

__version__ = "0.1.0"

__all__ = [
    "DataConfig",
    "DataQualityReport",
    "DataValidationError",
    "DynamicsConfig",
    "ExperimentConfig",
    "FeatureConfig",
    "GeometryConfig",
    "GeometryFeatures",
    "LyapunovEstimate",
    "PersistenceSummary",
    "RegimeConfig",
    "RegimeSpace",
    "RegimeState",
    "RegimeSeries",
    "TopologyConfig",
    "baseline_atr",
    "baseline_realized_vol",
    "benettin_lyapunov",
    "bottleneck_distance",
    "build_features",
    "build_regime_features",
    "chronological_split",
    "classification_metrics",
    "clean_ohlcv",
    "compute_regime_series",
    "evaluate_walk_forward",
    "feature_names",
    "fit_feature_scaler",
    "geometry_features",
    "heuristic_admissibility",
    "embed_series",
    "estimate_max_lyapunov",
    "estimate_max_lyapunov_series",
    "local_covariance_geometry",
    "persistence_entropy",
    "persistent_homology",
    "pca_reconstruction_error",
    "regression_metrics",
    "rolling_covariance",
    "synthetic_ohlcv",
    "topology_features",
    "transform_features",
    "transfer_entropy",
    "turnover_net_returns",
    "validate_walk_forward",
    "walk_forward_folds",
    "wasserstein_distance",
    "benjamini_hochberg",
    "bootstrap_ci",
    "conditional_mutual_information",
    "correlation_matrix",
    "denoise_covariance",
    "eigenvector_participation_ratio",
    "gaussian_mutual_information",
    "holm_bonferroni",
    "marchenko_pastur_cdf",
    "marchenko_pastur_pdf",
    "Measurement",
    "MeasurementSet",
    "mp_ks_test",
    "mutual_information",
    "noise_edge",
    "permutation_test_correlation",
    "permutation_test_two_sample",
    "phase_randomized_surrogate",
    "sample_covariance",
    "shannon_entropy",
    "spectral_summary",
    "spiked_covariance_data",
    "surrogate_test",
]