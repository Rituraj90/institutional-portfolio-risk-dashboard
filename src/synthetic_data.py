"""
synthetic_data.py
------------------
Generates realistic multi-asset price data using a regime-switching
Geometric Brownian Motion (GBM) model. This is used as an offline fallback
when live data (yfinance) isn't available, and is also genuinely useful
for demonstrating regime detection since we KNOW the ground-truth regimes
that were used to generate the data.

Three regimes are simulated, loosely calibrated to real market behavior:
  - Bull market:      positive drift, low volatility
  - Bear market:      negative drift, elevated volatility
  - High volatility:  near-zero drift, very high volatility (crisis-like)
"""

import numpy as np
import pandas as pd


REGIME_PARAMS = {
    "Bull":       {"mu": 0.14, "sigma": 0.11},
    "Bear":       {"mu": -0.22, "sigma": 0.20},
    "Volatile":   {"mu": 0.02, "sigma": 0.38},
}

# Transition matrix: rows = from-state, cols = to-state
# Ordered as Bull, Bear, Volatile. Regimes are "sticky" (high self-transition prob),
# which mirrors real markets where regimes persist for weeks/months.
TRANSITION_MATRIX = np.array([
    [0.985, 0.008, 0.007],   # from Bull
    [0.020, 0.960, 0.020],   # from Bear
    [0.030, 0.030, 0.940],   # from Volatile
])

REGIME_NAMES = list(REGIME_PARAMS.keys())


def _simulate_regime_path(n_days, start_state=0, seed=None):
    rng = np.random.default_rng(seed)
    states = np.zeros(n_days, dtype=int)
    states[0] = start_state
    for t in range(1, n_days):
        states[t] = rng.choice(3, p=TRANSITION_MATRIX[states[t - 1]])
    return states


def generate_synthetic_prices(
    tickers,
    start="2019-01-01",
    end="2024-12-31",
    seed=42,
    corr_strength=0.55,
):
    """
    Generate correlated synthetic daily price series for a list of tickers.

    Returns
    -------
    prices : pd.DataFrame          (Date index, one column per ticker)
    regimes : pd.Series            (Date index, ground-truth regime label)
    """
    dates = pd.bdate_range(start=start, end=end)
    n_days = len(dates)
    n_assets = len(tickers)
    rng = np.random.default_rng(seed)

    # Ground-truth regime path (shared market-wide regime)
    regime_path = _simulate_regime_path(n_days, start_state=0, seed=seed)

    # Build a correlation structure across assets (block-ish random corr)
    A = rng.normal(size=(n_assets, n_assets))
    corr = np.corrcoef(A)
    corr = corr_strength * corr + (1 - corr_strength) * np.eye(n_assets)
    L = np.linalg.cholesky(corr + 1e-6 * np.eye(n_assets))

    daily_returns = np.zeros((n_days, n_assets))
    for t in range(n_days):
        regime = REGIME_NAMES[regime_path[t]]
        mu = REGIME_PARAMS[regime]["mu"] / 252
        sigma = REGIME_PARAMS[regime]["sigma"] / np.sqrt(252)
        z = rng.normal(size=n_assets)
        correlated_shock = L @ z
        daily_returns[t] = mu + sigma * correlated_shock

    # Give each asset a slightly different base volatility/beta for realism
    asset_scale = rng.uniform(0.8, 1.3, size=n_assets)
    daily_returns = daily_returns * asset_scale

    prices = 100 * np.exp(np.cumsum(daily_returns, axis=0))
    prices_df = pd.DataFrame(prices, index=dates, columns=tickers)
    regimes_series = pd.Series(
        [REGIME_NAMES[s] for s in regime_path], index=dates, name="true_regime"
    )

    return prices_df, regimes_series


if __name__ == "__main__":
    prices, regimes = generate_synthetic_prices(["ASSET_A", "ASSET_B", "ASSET_C", "ASSET_D"])
    print(prices.tail())
    print(regimes.value_counts())
