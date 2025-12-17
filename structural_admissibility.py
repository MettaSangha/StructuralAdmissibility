import ccxt
import numpy as np
import pandas as pd
from ripser import ripser
from persim import wasserstein
from sklearn.decomposition import PCA
from sklearn.manifold import SpectralEmbedding
from scipy.linalg import sqrtm
from dataclasses import dataclass


# =========================
# Configuration
# =========================
@dataclass
class StrategyConfig:
    symbol: str = "BTC/USDT"
    timeframe: str = "1h"
    since: str = "2022-01-01T00:00:00Z"
    window: int = 200
    vol_window: int = 20
    low_risk: float = 0.3
    high_risk: float = 0.7
    topo_n_components: int = 3


# =========================
# Utility Functions
# =========================
def zscore(x, eps=1e-8):
    return (x - np.mean(x)) / (np.std(x) + eps)


# =========================
# Market Data
# =========================
def fetch_market_data(cfg: StrategyConfig) -> pd.DataFrame:
    exchange = ccxt.binanceus({"enableRateLimit": True})
    since_ms = exchange.parse8601(cfg.since)
    all_candles = []
    limit = 1000

    while True:
        candles = exchange.fetch_ohlcv(cfg.symbol, timeframe=cfg.timeframe, since=since_ms, limit=limit)
        if not candles:
            break
        all_candles.extend(candles)
        since_ms = candles[-1][0] + 1
        if len(candles) < limit:
            break

    df = pd.DataFrame(all_candles, columns=["timestamp", "open", "high", "low", "close", "volume"])
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
    df.set_index("timestamp", inplace=True)
    df["spread"] = (df["high"] - df["low"]) / df["close"]
    return df[["close", "volume", "spread"]].dropna()


# =========================
# Feature Construction
# =========================
def build_market_features(df: pd.DataFrame, vol_window: int = 20) -> np.ndarray:
    r = np.log(df["close"]).diff()
    vol = r.rolling(vol_window).std()
    dvol = vol.diff()
    dvol2 = dvol.diff()
    volume = df["volume"]
    dvolume = volume.diff()
    spread = df["spread"]

    X = pd.concat([r, vol, dvol, dvol2, volume, dvolume, spread], axis=1)
    X.columns = ["returns", "vol", "dvol", "dvol2", "volume", "dvolume", "spread"]
    return X.dropna().values


# =========================
# Manifold & Geometry
# =========================
def compute_fisher_rao_curvature(X_local, eps=1e-8):
    cov = np.cov(X_local.T) + eps * np.eye(X_local.shape[1])
    eigvals = np.linalg.eigvalsh(cov)
    curvature = np.var(eigvals)
    intrinsic_dim = np.sum(eigvals > eps)
    return curvature, eigvals, intrinsic_dim


# =========================
# Lyapunov (Directional)
# =========================
def compute_lyapunov_exponent(X_local, horizon=5):
    n, d = X_local.shape
    exponents = []
    for t in range(n - horizon):
        x0 = X_local[t]
        X_future = X_local[t + 1: t + horizon + 1]
        dists = np.linalg.norm(X_future - x0, axis=1)
        exponents.append(np.mean(np.log(dists + 1e-12)))
    return np.mean(exponents)


# =========================
# Persistent Homology
# =========================
def compute_topological_entropy(X_local, n_components=3, eps=1e-12):
    # Manifold embedding
    if X_local.shape[1] > n_components:
        emb = SpectralEmbedding(n_components=n_components).fit_transform(X_local)
    else:
        emb = X_local

    dgms = ripser(emb)["dgms"]
    entropies = []

    for dgm in dgms:
        finite_mask = np.isfinite(dgm[:, 1])
        lifetimes = dgm[finite_mask, 1] - dgm[finite_mask, 0]
        lifetimes = lifetimes[lifetimes > eps]
        if len(lifetimes) == 0:
            entropies.append(0.0)
            continue
        p = lifetimes / np.sum(lifetimes)
        entropies.append(-np.sum(p * np.log(p + eps)))

    return np.array(entropies), dgms


# =========================
# Market Regime Object
# =========================
class MarketRegime:
    def __init__(self, dim, curvature, lyap, topo_entropy):
        self.dim = dim
        self.curvature = curvature
        self.lyap = lyap
        self.topo_entropy = topo_entropy

    def vector(self):
        return np.array([self.dim, self.curvature, self.lyap, *self.topo_entropy])


def regime_distance(R1: MarketRegime, R2: MarketRegime):
    return np.linalg.norm(R1.vector() - R2.vector())


def compute_admissibility(R_prev: MarketRegime, R_curr: MarketRegime,
                          sigma_curv=1.5, sigma_lyap=0.5, sigma_topo=0.8):
    morph = regime_distance(R_prev, R_curr) if R_prev else 0.0
    p_curv = np.exp(-(R_curr.curvature / sigma_curv) ** 2)
    p_lyap = np.exp(-(R_curr.lyap / sigma_lyap) ** 2)
    p_topo = np.exp(-(np.mean(R_curr.topo_entropy) / sigma_topo) ** 2)
    p_morph = np.exp(-(morph / sigma_topo) ** 2)
    return p_curv * p_lyap * p_topo * p_morph


# =========================
# Structural Engine
# =========================
def structural_market_engine(X, max_window=200, topo_components=3):
    R_prev = None
    risk_probs = []

    for t in range(max_window, X.shape[0]):
        X_local = X[t - max_window: t]

        # Geometry
        curvature, eigvals, dim = compute_fisher_rao_curvature(X_local)

        # Chaos
        lyap = compute_lyapunov_exponent(X_local)

        # Topology
        topo_entropy, _ = compute_topological_entropy(X_local, n_components=topo_components)

        # Current regime
        R_curr = MarketRegime(dim, curvature, lyap, topo_entropy)

        # Risk probability
        risk = compute_admissibility(R_prev, R_curr)
        risk_probs.append(risk)
        R_prev = R_curr

    return np.array(risk_probs)


# =========================
# Main
# =========================
if __name__ == "__main__":
    cfg = StrategyConfig()
    df = fetch_market_data(cfg)
    X = build_market_features(df, cfg.vol_window)
    risk = structural_market_engine(X, max_window=cfg.window, topo_components=cfg.topo_n_components)
    print("Latest admissibility probability:", risk[-1])
