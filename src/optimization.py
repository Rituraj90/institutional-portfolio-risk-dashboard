"""
optimization.py
----------------
Modern Portfolio Theory tooling:
  - Monte Carlo random-portfolio simulation (for visualizing the feasible
    region and the efficient frontier cloud)
  - Analytical optimization via scipy.optimize for:
      * Maximum Sharpe ratio portfolio
      * Minimum volatility portfolio
  - A traced-out efficient frontier (min vol for a grid of target returns)
"""

import numpy as np
from scipy.optimize import minimize

TRADING_DAYS = 252


def _port_return(weights, mean_returns):
    return np.sum(mean_returns * weights) * TRADING_DAYS


def _port_vol(weights, cov_matrix):
    return np.sqrt(weights.T @ cov_matrix @ weights * TRADING_DAYS)


def monte_carlo_portfolios(mean_returns, cov_matrix, n_portfolios=8000, seed=7, risk_free_rate=0.02):
    n_assets = len(mean_returns)
    rng = np.random.default_rng(seed)

    results = np.zeros((n_portfolios, 3))
    weights_record = np.zeros((n_portfolios, n_assets))

    for i in range(n_portfolios):
        w = rng.random(n_assets)
        w /= w.sum()
        weights_record[i] = w
        ret = _port_return(w, mean_returns)
        vol = _port_vol(w, cov_matrix)
        sharpe = (ret - risk_free_rate) / vol if vol > 0 else 0
        results[i] = [ret, vol, sharpe]

    return results, weights_record


def _negative_sharpe(weights, mean_returns, cov_matrix, risk_free_rate):
    ret = _port_return(weights, mean_returns)
    vol = _port_vol(weights, cov_matrix)
    return -(ret - risk_free_rate) / vol


def max_sharpe_portfolio(mean_returns, cov_matrix, risk_free_rate=0.02):
    n = len(mean_returns)
    args = (mean_returns, cov_matrix, risk_free_rate)
    constraints = ({"type": "eq", "fun": lambda w: np.sum(w) - 1},)
    bounds = tuple((0, 1) for _ in range(n))
    init = np.array(n * [1.0 / n])
    result = minimize(_negative_sharpe, init, args=args, method="SLSQP",
                       bounds=bounds, constraints=constraints)
    return result.x


def min_volatility_portfolio(mean_returns, cov_matrix):
    n = len(mean_returns)
    constraints = ({"type": "eq", "fun": lambda w: np.sum(w) - 1},)
    bounds = tuple((0, 1) for _ in range(n))
    init = np.array(n * [1.0 / n])
    result = minimize(lambda w: _port_vol(w, cov_matrix), init, method="SLSQP",
                       bounds=bounds, constraints=constraints)
    return result.x


def efficient_frontier(mean_returns, cov_matrix, n_points=40):
    n = len(mean_returns)
    min_ret = _port_return(min_volatility_portfolio(mean_returns, cov_matrix), mean_returns)
    max_ret = mean_returns.max() * TRADING_DAYS
    target_returns = np.linspace(min_ret, max_ret * 0.98, n_points)

    frontier_vols = []
    frontier_weights = []
    bounds = tuple((0, 1) for _ in range(n))
    for target in target_returns:
        constraints = (
            {"type": "eq", "fun": lambda w: np.sum(w) - 1},
            {"type": "eq", "fun": lambda w, target=target: _port_return(w, mean_returns) - target},
        )
        init = np.array(n * [1.0 / n])
        result = minimize(lambda w: _port_vol(w, cov_matrix), init, method="SLSQP",
                           bounds=bounds, constraints=constraints)
        if result.success:
            frontier_vols.append(result.fun)
            frontier_weights.append(result.x)
        else:
            frontier_vols.append(np.nan)
            frontier_weights.append(np.full(n, np.nan))

    return target_returns, np.array(frontier_vols), np.array(frontier_weights)


def risk_contribution(weights: np.ndarray, cov_matrix) -> np.ndarray:
    """
    Percent contribution of each asset to total portfolio variance.
    Additive display-layer helper — does not alter the optimization routines above.

    Uses the standard Euler decomposition: contribution_i = w_i * (Cov @ w)_i / (w' Cov w)
    which sums to 1 across all assets.
    """
    cov = np.asarray(cov_matrix)
    port_var = weights.T @ cov @ weights
    marginal_contrib = cov @ weights
    contrib = weights * marginal_contrib
    return contrib / port_var if port_var > 0 else np.zeros_like(weights)
