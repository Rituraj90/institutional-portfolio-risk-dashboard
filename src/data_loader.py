"""
data_loader.py
--------------
Unified data loading interface. Tries to pull real historical prices via
yfinance; if that fails (no internet, rate-limited, invalid ticker, etc.)
or if `force_synthetic=True`, falls back to the regime-switching synthetic
data generator so the app always works out of the box.
"""

import pandas as pd
from src.synthetic_data import generate_synthetic_prices


def load_price_data(tickers, start="2019-01-01", end="2024-12-31", force_synthetic=False):
    """
    Returns
    -------
    prices : pd.DataFrame
    source : str            "yfinance" or "synthetic"
    true_regimes : pd.Series or None   (only populated for synthetic data)
    """
    if not force_synthetic:
        try:
            import yfinance as yf
            raw = yf.download(tickers, start=start, end=end, progress=False, auto_adjust=True)
            if raw is None or raw.empty:
                raise ValueError("Empty response from yfinance")
            prices = raw["Close"] if "Close" in raw else raw
            if isinstance(prices, pd.Series):
                prices = prices.to_frame()
            prices = prices.dropna(how="all").ffill().dropna()
            if prices.empty or prices.shape[0] < 100:
                raise ValueError("Insufficient real data returned")
            return prices, "yfinance", None
        except Exception:
            pass  # fall through to synthetic

    prices, true_regimes = generate_synthetic_prices(tickers, start=start, end=end)
    return prices, "synthetic", true_regimes
