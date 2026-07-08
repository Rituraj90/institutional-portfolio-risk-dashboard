# 🏛️ Institutional Portfolio Risk & Regime-Aware Optimization Platform

An interactive, dark-themed quantitative finance dashboard — styled after institutional risk platforms (BlackRock Aladdin, Bloomberg Terminal, MSCI Barra) — combining **Modern Portfolio Theory**, **Monte Carlo simulation**, and an **unsupervised Hidden Markov Model** for market regime detection, with full institutional-grade risk analytics.

Built with Python, Streamlit, Plotly, SciPy, and hmmlearn.

> 🟢 Works with **live market data** (via `yfinance`) or falls back automatically to a **regime-switching synthetic data generator**, so the app runs fully offline and the regime-detection model can be validated against known ground truth.

---

## 🔍 What this project demonstrates

| Skill area | What's implemented |
|---|---|
| **Quantitative finance** | Markowitz mean-variance optimization, efficient frontier, Sharpe/Sortino ratios, max drawdown |
| **Risk modeling** | Historical & parametric Value-at-Risk (VaR), Conditional VaR (CVaR), risk contribution decomposition, composite risk scoring |
| **Unsupervised ML** | Gaussian Hidden Markov Model (HMM) for latent market regime detection, with posterior-probability confidence scoring |
| **Simulation** | Monte Carlo random-portfolio generation (thousands of portfolios) to visualize the feasible investment region |
| **Numerical optimization** | Constrained optimization via `scipy.optimize.SLSQP` for max-Sharpe and min-volatility portfolios |
| **Data engineering** | Resilient data pipeline with live-API fallback to a physically-motivated synthetic generator; Streamlit caching layer |
| **Product / UI design** | Institutional dark-theme dashboard: KPI cards, gauges, treemaps, rolling analytics, regime cards |

---

## 🖥️ Dashboard Preview

### Executive Overview
KPI summary row (return, volatility, Sharpe, Sortino, drawdown, VaR, CVaR), a composite Risk Score gauge, a Current Market Regime card (regime, confidence, risk level, trend), and portfolio growth.
![Executive Overview](screenshots/01_executive_overview.png)

### Portfolio Overview
Normalized price performance, portfolio allocation vs. risk contribution (horizontal bars), an asset exposure treemap, and performance attribution.
![Portfolio Overview](screenshots/02_portfolio_overview.png)

### Efficient Frontier
Monte Carlo cloud of random portfolios colored by Sharpe ratio, the analytically-optimized efficient frontier, and side-by-side comparison of the Max Sharpe vs. Min Volatility portfolios.
![Efficient Frontier](screenshots/03_efficient_frontier.png)

### Risk Analytics
Full KPI panel, drawdown chart, return distribution with VaR overlay, and an expandable rolling analytics section (rolling Sharpe, rolling volatility, rolling drawdown).
![Risk Analytics](screenshots/04_risk_analytics.png)

### Regime Detection
Bull / Bear / Volatile regimes inferred by the HMM, overlaid on portfolio growth, with regime frequency and statistics.
![Regime Detection](screenshots/05_regime_detection.png)

### Correlation Analysis
Asset correlation heatmap.
![Correlation Analysis](screenshots/06_correlation_analysis.png)

---

## 📊 How to read each chart

| Chart | What it shows | How to use it |
|---|---|---|
| **KPI cards** (Return, Volatility, Sharpe, Sortino, Max Drawdown, VaR, CVaR) | Standard institutional performance & risk metrics for the currently selected portfolio | Compare Sharpe/Sortino to judge risk-adjusted quality; watch VaR/CVaR for tail-risk exposure |
| **Risk Score gauge** | A 0–100 composite of volatility, drawdown, and VaR (green = lower risk, red = higher risk) | Quick at-a-glance risk read before digging into details |
| **Current Market Regime card** | The HMM's latest inferred regime, its confidence, an implied risk level, and short-term trend | Use as a market-condition sanity check before making allocation decisions |
| **Portfolio Allocation (bar)** | % of capital assigned to each asset | Shows *where the money is* |
| **Risk Contribution (bar)** | % of total portfolio *variance* contributed by each asset | Shows *where the risk is* — often differs from allocation; a small position can carry outsized risk |
| **Asset Exposure (treemap)** | Box size = weight, color = annualized return (red→green) | Spot concentration risk and winners/losers at a glance |
| **Performance Attribution (bar)** | Each asset's weight × return contribution to total portfolio return | Explains *why* the portfolio returned what it did |
| **Efficient Frontier scatter** | Thousands of random portfolios (dots) plus the mathematically optimal frontier (line) | Anything below/right of the line is sub-optimal; the star/diamond mark the two portfolios the app recommends |
| **Drawdown chart** | Peak-to-trough decline over time | Shows the worst pain an investor would have felt holding this portfolio |
| **Return distribution + VaR line** | Histogram of daily returns with the VaR threshold marked | Everything left of the line is the "bad" tail the VaR is meant to flag |
| **Rolling Sharpe / Volatility / Drawdown** | Same metrics as above, computed on a moving window (not full history) | Reveals whether risk/return characteristics are stable or drifting over time |
| **Regime timeline** | Portfolio growth colored by inferred Bull/Bear/Volatile regime | See which periods drove gains/losses and whether the model's regime calls make intuitive sense |
| **Correlation heatmap** | Pairwise correlation between assets (-1 to +1) | Lower correlation = better diversification = a flatter, more favorable efficient frontier |

---

## 🧠 Methodology

### 1. Data pipeline with graceful fallback
`src/data_loader.py` attempts to pull real historical prices via `yfinance`. If that fails, it transparently falls back to `src/synthetic_data.py`, which simulates prices using a **regime-switching Geometric Brownian Motion** model with a sticky transition matrix and correlated shocks across assets — so the demo market behaves like a real one.

Because the synthetic generator's regimes are known, this project can **quantify how well the HMM recovers ground truth** — in testing, it recovers the true regime on **~75% of trading days**.

### 2. Portfolio optimization
`src/optimization.py`: Monte Carlo simulation of random long-only portfolios, `scipy.optimize` (SLSQP) for max-Sharpe and min-volatility portfolios, a traced efficient frontier, and a Euler risk-contribution decomposition.

### 3. Regime detection
`src/regime_detection.py` fits a `hmmlearn.GaussianHMM` unsupervised, then relabels the discovered states as "Bull," "Bear," or "Volatile" based on their statistical properties. The app also surfaces the model's posterior probability as a live confidence score.

### 4. Risk analytics
`src/metrics.py`: annualized return/volatility, Sharpe & Sortino ratios, max drawdown, historical & parametric VaR/CVaR, plus rolling-window variants and a composite risk score for the gauge.

---

## 🚀 Running it locally

```bash
git clone https://github.com/<your-username>/institutional-portfolio-risk-dashboard.git
cd institutional-portfolio-risk-dashboard
pip install -r requirements.txt
streamlit run app.py
```

Then open the local URL Streamlit prints (usually `http://localhost:8501`).

- To use **real market data**, enter valid tickers (e.g. `AAPL, MSFT, JPM, XOM, GLD`).
- To use the **offline synthetic demo** (recommended for a guaranteed working demo, and to see the ground-truth regime validation), check "Force synthetic demo data" in the sidebar.

---

## 📁 Project structure

```
institutional-portfolio-risk-dashboard/
├── app.py                       # Streamlit dashboard (entry point)
├── src/
│   ├── data_loader.py            # yfinance + synthetic data fallback
│   ├── synthetic_data.py         # regime-switching GBM synthetic price generator
│   ├── metrics.py                 # risk & performance analytics + rolling metrics + risk score
│   ├── optimization.py             # Monte Carlo + Markowitz optimization + risk contribution
│   ├── regime_detection.py         # Gaussian HMM market regime detection
│   └── theme.py                    # design system: dark palette, Plotly template, HTML components
├── screenshots/                  # dashboard screenshots used in this README
├── requirements.txt
├── LICENSE
└── README.md
```

---

## 🔮 Possible extensions

- Transaction-cost-aware rebalancing backtests
- Regime-conditioned factor models (e.g. Fama-French factors per regime)
- Black-Litterman module for incorporating investor views
- Deploy live on Streamlit Community Cloud and link it directly from this README
- Swap the HMM for a Bayesian change-point detection model and compare regime-recovery accuracy

---

## 📄 License

MIT — see [LICENSE](LICENSE).

---

## ✍️ Suggested resume / LinkedIn bullet points

- *Built an institutional-grade quantitative finance dashboard implementing Markowitz portfolio optimization, Monte Carlo simulation, risk contribution decomposition, and a Gaussian HMM for unsupervised market regime detection, validated at ~75% regime-recovery accuracy against simulated ground truth.*
- *Designed a resilient data pipeline with automatic fallback from live market data (yfinance) to a custom regime-switching stochastic price generator, ensuring the application is fully demoable offline.*
- *Implemented institutional-grade risk analytics (VaR, CVaR, Sharpe/Sortino ratios, rolling risk metrics, drawdown analysis) and deployed a dark-theme, multi-tab Streamlit application with Plotly visualizations, custom CSS, and a cached compute layer.*
