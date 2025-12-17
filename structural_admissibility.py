import ccxt
import numpy as np
import pandas as pd
from ripser import ripser
from scipy.linalg import sqrtm


# -------------------------
# 1. Fetch market data
# -------------------------
def fetch_binance(symbol="BTC/USDT", timeframe="1h", since="2022-01-01T00:00:00Z"):
    exchange = ccxt.binanceus({"enableRateLimit": True})
    since_ms = exchange.parse8601(since)
    all_candles = []
    limit = 1000
    while True:
        candles = exchange.fetch_ohlcv(symbol, timeframe=timeframe, since=since_ms, limit=limit)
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


# -------------------------
# 2. Build market state
# -------------------------
def build_market_state(df, vol_window=20):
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


# -------------------------
# 3. Fisher-Rao curvature
# -------------------------
def fisher_rao_curvature(X_local, eps=1e-8):
    cov = np.cov(X_local.T) + eps * np.eye(X_local.shape[1])
    cov_sqrt = sqrtm(cov)
    eigvals = np.linalg.eigvalsh(cov)
    curvature = np.var(eigvals)
    return curvature, eigvals


# -------------------------
# 4. Lyapunov spectrum (approximate)
# -------------------------
def lyapunov_spectrum(X_local, horizon=5):
    n, d = X_local.shape
    exponents = []
    for t in range(n - horizon):
        x0 = X_local[t]
        X_future = X_local[t + 1: t + horizon + 1]
        dists = np.linalg.norm(X_future - x0, axis=1)
        growth = np.log(dists + 1e-12)
        exponents.append(np.mean(growth))
    return np.array(exponents)


# -------------------------
# 5. Persistent homology (categorical)
# -------------------------
def persistence_functor(X_local, eps=1e-12):
    dgms = ripser(X_local)["dgms"]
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
    return np.array(entropies)


# -------------------------
# 6. Regime object
# -------------------------
class Regime:
    def __init__(self, dim, curvature, lyapunov, topo_entropy):
        self.dim = dim
        self.curvature = curvature
        self.lyapunov = lyapunov
        self.topo_entropy = topo_entropy

    def vector(self):
        return np.array([self.dim, self.curvature, self.lyapunov, *self.topo_entropy])


def regime_distance(R1, R2):
    return np.linalg.norm(R1.vector() - R2.vector())


# -------------------------
# 7. Bayesian admissibility
# -------------------------
def admissibility(R_prev, R_curr, sigma_curv=1.5, sigma_lyap=0.5, sigma_topo=0.8):
    morph = regime_distance(R_prev, R_curr) if R_prev else 0.0
    p_curv = np.exp(- (R_curr.curvature / sigma_curv) ** 2)
    p_lyap = np.exp(- (R_curr.lyapunov / sigma_lyap) ** 2)
    p_topo = np.exp(- (np.mean(R_curr.topo_entropy) / sigma_topo) ** 2)
    p_morph = np.exp(- (morph / sigma_topo) ** 2)
    return p_curv * p_lyap * p_topo * p_morph


# -------------------------
# 8. PhD Structural Engine
# -------------------------
def phd_structural_engine(X, max_window=200):
    R_prev = None
    risk_probs = []
    for t in range(max_window, X.shape[0]):
        X_local = X[t - max_window: t]
        curvature, eigvals = fisher_rao_curvature(X_local)
        lyap = np.mean(lyapunov_spectrum(X_local))
        topo = persistence_functor(X_local)
        dim = np.sum(eigvals > 0.1)
        R_curr = Regime(dim, curvature, lyap, topo)
        risk = admissibility(R_prev, R_curr)
        risk_probs.append(risk)
        R_prev = R_curr
    return np.array(risk_probs)


# -------------------------
# 9. Main
# -------------------------
if __name__ == "__main__":
    df = fetch_binance("BTC/USDT", "1h")
    X = build_market_state(df)
    risk = phd_structural_engine(X, max_window=200)
    print("Latest admissibility probability:", risk[-1])
