"""
metrics.py
----------
Core portfolio performance and risk analytics:
  - annualized return / volatility
  - Sharpe & Sortino ratios
  - max drawdown
  - historical & parametric Value-at-Risk (VaR) and Conditional VaR (CVaR)
"""

import numpy as np
import pandas as pd

TRADING_DAYS = 252


def daily_returns(prices: pd.DataFrame) -> pd.DataFrame:
    return prices.pct_change().dropna()


def portfolio_returns(returns: pd.DataFrame, weights: np.ndarray) -> pd.Series:
    return returns @ weights


def annualized_return(returns: pd.Series) -> float:
    growth = (1 + returns).prod()
    n_years = len(returns) / TRADING_DAYS
    return growth ** (1 / n_years) - 1


def annualized_volatility(returns: pd.Series) -> float:
    return returns.std() * np.sqrt(TRADING_DAYS)


def sharpe_ratio(returns: pd.Series, risk_free_rate: float = 0.02) -> float:
    ann_ret = annualized_return(returns)
    ann_vol = annualized_volatility(returns)
    return (ann_ret - risk_free_rate) / ann_vol if ann_vol > 0 else np.nan


def sortino_ratio(returns: pd.Series, risk_free_rate: float = 0.02) -> float:
    downside = returns[returns < 0]
    downside_std = downside.std() * np.sqrt(TRADING_DAYS)
    ann_ret = annualized_return(returns)
    return (ann_ret - risk_free_rate) / downside_std if downside_std > 0 else np.nan


def max_drawdown(returns: pd.Series) -> float:
    cum = (1 + returns).cumprod()
    running_max = cum.cummax()
    drawdown = cum / running_max - 1
    return drawdown.min()


def historical_var(returns: pd.Series, confidence: float = 0.95) -> float:
    return -np.percentile(returns, (1 - confidence) * 100)


def historical_cvar(returns: pd.Series, confidence: float = 0.95) -> float:
    var = historical_var(returns, confidence)
    tail = returns[returns <= -var]
    return -tail.mean() if len(tail) > 0 else var


def parametric_var(returns: pd.Series, confidence: float = 0.95) -> float:
    from scipy.stats import norm
    mu, sigma = returns.mean(), returns.std()
    z = norm.ppf(1 - confidence)
    return -(mu + z * sigma)


def summary_table(returns: pd.Series, risk_free_rate: float = 0.02) -> dict:
    return {
        "Annualized Return": annualized_return(returns),
        "Annualized Volatility": annualized_volatility(returns),
        "Sharpe Ratio": sharpe_ratio(returns, risk_free_rate),
        "Sortino Ratio": sortino_ratio(returns, risk_free_rate),
        "Max Drawdown": max_drawdown(returns),
        "Historical VaR (95%, daily)": historical_var(returns),
        "Historical CVaR (95%, daily)": historical_cvar(returns),
        "Parametric VaR (95%, daily)": parametric_var(returns),
    }


# ======================================================================
# Additive display-layer helpers (rolling analytics + composite risk score)
# These are NEW metrics for the UI only — they do not alter or replace any
# of the core return/risk/optimization calculations above.
# ======================================================================

def rolling_sharpe(returns: pd.Series, window: int = 63, risk_free_rate: float = 0.02) -> pd.Series:
    """Rolling annualized Sharpe ratio over a trailing window (default ~1 trading quarter)."""
    roll_mean = returns.rolling(window).mean() * TRADING_DAYS
    roll_std = returns.rolling(window).std() * np.sqrt(TRADING_DAYS)
    return ((roll_mean - risk_free_rate) / roll_std).dropna()


def rolling_volatility(returns: pd.Series, window: int = 63) -> pd.Series:
    """Rolling annualized volatility over a trailing window."""
    return (returns.rolling(window).std() * np.sqrt(TRADING_DAYS)).dropna()


def rolling_max_drawdown(returns: pd.Series, window: int = 63) -> pd.Series:
    """Trailing max drawdown computed within each rolling window (not full-history drawdown)."""
    cum = (1 + returns).cumprod()

    def _dd(x):
        running_max = np.maximum.accumulate(x)
        return (x / running_max - 1).min()

    return cum.rolling(window).apply(_dd, raw=True).dropna()


def risk_score(ann_vol: float, max_dd: float, var_95: float) -> float:
    """
    A simple 0-100 composite risk score for an at-a-glance gauge.
    This is a heuristic display metric (not a formal risk model): it
    linearly maps annualized volatility, max drawdown magnitude, and daily
    VaR against illustrative institutional reference ranges, then averages.
    """
    vol_score = np.clip(ann_vol / 0.40, 0, 1)          # 40% ann. vol -> max score
    dd_score = np.clip(abs(max_dd) / 0.50, 0, 1)        # 50% drawdown -> max score
    var_score = np.clip(abs(var_95) / 0.05, 0, 1)       # 5% daily VaR -> max score
    return float(np.mean([vol_score, dd_score, var_score]) * 100)
