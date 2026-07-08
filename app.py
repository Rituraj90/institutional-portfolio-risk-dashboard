"""
Quantitative Portfolio Risk & Regime-Aware Optimization Dashboard
==================================================================
Institutional-grade dark-theme edition.

All portfolio optimization, HMM regime detection, and risk calculations
are unchanged from the original src/ modules. This file only adds the
presentation layer: layout, styling, additional display-only metrics
(rolling analytics, risk contribution, composite risk score) and new
chart types (treemap, horizontal bars, gauge).

Run locally with:  streamlit run app.py
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import streamlit as st

from src.data_loader import load_price_data
from src import metrics as M
from src.optimization import (
    monte_carlo_portfolios, max_sharpe_portfolio, min_volatility_portfolio,
    efficient_frontier, risk_contribution, TRADING_DAYS
)
from src import theme as T

try:
    from src.regime_detection import fit_regime_model, regime_accuracy
    HMM_AVAILABLE = True
except ImportError:
    HMM_AVAILABLE = False

st.set_page_config(page_title="Institutional Portfolio Risk Platform", page_icon="🏛️", layout="wide")
st.markdown(T.inject_css(), unsafe_allow_html=True)


# ============================================================== CACHED COMPUTE LAYER ==
@st.cache_data(show_spinner=False)
def cached_load_prices(tickers, start, end, force_synthetic):
    return load_price_data(tickers, start=start, end=end, force_synthetic=force_synthetic)


@st.cache_data(show_spinner=False)
def cached_monte_carlo(mean_returns, cov_matrix, n_portfolios, risk_free_rate):
    return monte_carlo_portfolios(mean_returns, cov_matrix, n_portfolios=n_portfolios, risk_free_rate=risk_free_rate)


@st.cache_data(show_spinner=False)
def cached_frontier(mean_returns, cov_matrix, n_points):
    return efficient_frontier(mean_returns, cov_matrix, n_points=n_points)


@st.cache_data(show_spinner=False)
def cached_regime_fit(returns_series, n_states, vol_window):
    return fit_regime_model(returns_series, n_states=n_states, vol_window=vol_window)


# ============================================================== SIDEBAR ==
with st.sidebar:
    st.markdown("## 🏛️ Control Panel")
    st.caption("Institutional Portfolio Risk Platform")

    with st.expander("📁 Portfolio Setup", expanded=True):
        default_tickers = "AAPL, MSFT, JPM, XOM, GLD"
        ticker_input = st.text_input("Tickers (comma-separated)", default_tickers)
        tickers = [t.strip().upper() for t in ticker_input.split(",") if t.strip()]
        c1, c2 = st.columns(2)
        start_date = c1.date_input("Start date", pd.to_datetime("2019-01-01"))
        end_date = c2.date_input("End date", pd.to_datetime("2024-12-31"))

    with st.expander("⚠️ Risk Controls", expanded=True):
        risk_free_rate = st.slider("Risk-free rate (annual)", 0.0, 0.06, 0.02, 0.005)
        var_confidence = st.slider("VaR / CVaR confidence", 0.90, 0.99, 0.95, 0.01)
        rolling_window = st.slider("Rolling analytics window (days)", 21, 126, 63, 7)

    with st.expander("🧮 Optimization Settings", expanded=False):
        n_mc_portfolios = st.slider("Monte Carlo portfolios", 1000, 10000, 6000, 500)
        n_frontier_points = st.slider("Efficient frontier resolution", 15, 60, 40, 5)
        portfolio_choice = st.radio("Portfolio for analysis", ["Max Sharpe", "Min Volatility"], horizontal=False)

    with st.expander("🌦️ Regime Settings", expanded=False):
        n_hmm_states = st.selectbox("Number of HMM regimes", [2, 3, 4], index=1)
        hmm_vol_window = st.slider("Regime volatility window (days)", 5, 30, 10, 1)

    with st.expander("🔌 Data Source Information", expanded=False):
        force_synthetic = st.checkbox("Force synthetic demo data", value=False)
        st.caption(
            "Live prices are fetched via `yfinance` when internet access is available. "
            "If unavailable, the platform automatically falls back to a regime-switching "
            "synthetic price generator so it always runs, and can be scored against "
            "known ground-truth regimes."
        )

# ============================================================== DATA LOAD ==
with st.spinner("Loading market data..."):
    prices, source, true_regimes = cached_load_prices(
        tuple(tickers), str(start_date), str(end_date), force_synthetic
    )

returns = M.daily_returns(prices)
mean_returns = returns.mean()
cov_matrix = returns.cov()
n_assets = len(tickers)

# ============================================================== HEADER ==
badge_class = "live" if source == "yfinance" else "demo"
badge_dot = T.SUCCESS if source == "yfinance" else T.WARNING
badge_text = "LIVE MARKET DATA" if source == "yfinance" else "SYNTHETIC DEMO DATA"

st.markdown(f"""
<div class="dash-header">
    <div class="eyebrow">INSTITUTIONAL RISK &amp; PORTFOLIO MANAGEMENT PLATFORM</div>
    <h1>Quantitative Portfolio Risk &amp; Regime-Aware Optimization</h1>
    <p>Modern Portfolio Theory · Monte Carlo Simulation · Hidden Markov Regime Detection · VaR / CVaR Risk Analytics</p>
    <span class="dash-badge {badge_class}"><span class="dot" style="background:{badge_dot};"></span>{badge_text}</span>
    <span class="dash-badge">UNIVERSE: {', '.join(tickers)}</span>
    <span class="dash-badge">{prices.index.min().date()} &nbsp;→&nbsp; {prices.index.max().date()}</span>
    <span class="dash-badge">{len(prices)} TRADING DAYS</span>
</div>
""", unsafe_allow_html=True)

# ============================================================== SHARED OPTIMIZATION (used across tabs) ==
with st.spinner("Solving portfolio optimization..."):
    w_max_sharpe = max_sharpe_portfolio(mean_returns, cov_matrix, risk_free_rate)
    w_min_vol = min_volatility_portfolio(mean_returns, cov_matrix)

active_weights = w_max_sharpe if portfolio_choice == "Max Sharpe" else w_min_vol
active_port_returns = M.portfolio_returns(returns, active_weights)

ret_sharpe = np.sum(mean_returns * w_max_sharpe) * TRADING_DAYS
vol_sharpe = np.sqrt(w_max_sharpe @ cov_matrix @ w_max_sharpe * TRADING_DAYS)
ret_minvol = np.sum(mean_returns * w_min_vol) * TRADING_DAYS
vol_minvol = np.sqrt(w_min_vol @ cov_matrix @ w_min_vol * TRADING_DAYS)

# ============================================================== TABS ==
tabs = st.tabs([
    "🏛️  Executive Overview", "📊  Portfolio Overview", "🧭  Efficient Frontier",
    "⚠️  Risk Analytics", "🌦️  Regime Detection", "🔗  Correlation Analysis"
])

# ================================================================================ EXECUTIVE OVERVIEW ==
with tabs[0]:
    st.markdown(T.section_label("Executive KPI Summary",
                                 f"Active portfolio: {portfolio_choice} · Risk-free rate: {risk_free_rate:.1%}"),
                unsafe_allow_html=True)

    ann_ret = M.annualized_return(active_port_returns)
    ann_vol = M.annualized_volatility(active_port_returns)
    sharpe = M.sharpe_ratio(active_port_returns, risk_free_rate)
    sortino = M.sortino_ratio(active_port_returns, risk_free_rate)
    mdd = M.max_drawdown(active_port_returns)
    var95 = M.historical_var(active_port_returns, var_confidence)
    cvar95 = M.historical_cvar(active_port_returns, var_confidence)

    kc = st.columns(7)
    kpi_specs = [
        ("Portfolio Return", f"{ann_ret:.2%}", "positive" if ann_ret >= 0 else "negative"),
        ("Portfolio Volatility", f"{ann_vol:.2%}", None),
        ("Sharpe Ratio", f"{sharpe:.2f}", "positive" if sharpe >= 1 else None),
        ("Sortino Ratio", f"{sortino:.2f}", "positive" if sortino >= 1 else None),
        ("Max Drawdown", f"{mdd:.2%}", "negative"),
        (f"VaR ({var_confidence:.0%})", f"{var95:.2%}", "negative"),
        (f"CVaR ({var_confidence:.0%})", f"{cvar95:.2%}", "negative"),
    ]
    for col, (label, value, tone) in zip(kc, kpi_specs):
        with col:
            st.markdown(T.kpi_card(label, value, tone=tone), unsafe_allow_html=True)

    st.write("")
    g1, g2, g3 = st.columns([1.1, 1.1, 1.6])

    with g1:
        st.markdown('<div class="kpi-card" style="text-align:center;">', unsafe_allow_html=True)
        st.markdown('<div class="kpi-label">Composite Risk Score</div>', unsafe_allow_html=True)
        rscore = M.risk_score(ann_vol, mdd, var95)
        st.plotly_chart(T.risk_gauge(rscore), use_container_width=True, config={"displayModeBar": False})
        st.markdown('</div>', unsafe_allow_html=True)

    with g2:
        if HMM_AVAILABLE:
            eq_ret = returns.mean(axis=1)
            eq_ret.name = "return"
            with st.spinner("Fitting regime model..."):
                labels, hmm_model, feat_df, label_map = cached_regime_fit(eq_ret, n_hmm_states, hmm_vol_window)
            posterior = hmm_model.predict_proba(feat_df.values)
            last_state_idx = int(np.argmax(posterior[-1]))
            confidence = float(posterior[-1, last_state_idx])
            current_regime = labels.iloc[-1]
            risk_level_map = {"Bull": "Low", "Bear": "High", "Volatile": "Elevated"}
            risk_level = risk_level_map.get(current_regime, "Moderate")
            recent_trend = eq_ret.tail(10).mean()
            trend = "Up" if recent_trend > 0.0005 else ("Down" if recent_trend < -0.0005 else "Flat")
            st.markdown(T.regime_card(current_regime, confidence, risk_level, trend), unsafe_allow_html=True)
        else:
            st.info("Install `hmmlearn` to enable regime detection.")

    with g3:
        st.markdown('<div class="kpi-card">', unsafe_allow_html=True)
        st.markdown('<div class="kpi-label">Portfolio Growth (Active Selection)</div>', unsafe_allow_html=True)
        cum_active = (1 + active_port_returns).cumprod() * 100
        fig = go.Figure(go.Scatter(x=cum_active.index, y=cum_active.values, mode="lines",
                                    line=dict(color=T.INFO, width=2), fill="tozeroy",
                                    fillcolor="rgba(59,130,246,0.08)"))
        fig.update_layout(height=190, margin=dict(l=0, r=0, t=10, b=0), showlegend=False)
        st.plotly_chart(T.style(fig), use_container_width=True, config={"displayModeBar": False})
        st.markdown('</div>', unsafe_allow_html=True)

# ================================================================================ PORTFOLIO OVERVIEW ==
with tabs[1]:
    st.markdown(T.section_label("Normalized Price Performance"), unsafe_allow_html=True)
    normed = prices / prices.iloc[0] * 100
    fig = px.line(normed, color_discrete_sequence=T.ASSET_COLORWAY)
    fig.update_traces(line=dict(width=2))
    fig.update_layout(legend_title_text="", hovermode="x unified", height=380,
                       yaxis_title="Growth of $100", xaxis_title="")
    st.plotly_chart(T.style(fig), use_container_width=True)

    st.markdown(T.section_label("Portfolio Allocation & Risk Contribution",
                                 f"Active portfolio: {portfolio_choice}"), unsafe_allow_html=True)
    rc1, rc2 = st.columns(2)

    with rc1:
        st.markdown("**Portfolio Allocation**")
        alloc_df = pd.DataFrame({"Ticker": tickers, "Weight": active_weights}).sort_values("Weight")
        fig = px.bar(alloc_df, x="Weight", y="Ticker", orientation="h",
                     color="Weight", color_continuous_scale=[T.BORDER, T.INFO])
        fig.update_traces(texttemplate="%{x:.1%}", textposition="outside")
        fig.update_layout(height=300, showlegend=False, coloraxis_showscale=False, xaxis_tickformat=".0%")
        st.plotly_chart(T.style(fig), use_container_width=True)

    with rc2:
        st.markdown("**Risk Contribution**")
        rc = risk_contribution(active_weights, cov_matrix.values)
        rc_df = pd.DataFrame({"Ticker": tickers, "RiskContribution": rc}).sort_values("RiskContribution")
        fig = px.bar(rc_df, x="RiskContribution", y="Ticker", orientation="h",
                     color="RiskContribution", color_continuous_scale=[T.BORDER, T.DANGER])
        fig.update_traces(texttemplate="%{x:.1%}", textposition="outside")
        fig.update_layout(height=300, showlegend=False, coloraxis_showscale=False, xaxis_tickformat=".0%")
        st.plotly_chart(T.style(fig), use_container_width=True)
    st.caption("Risk contribution shows each asset's share of total portfolio variance — "
               "note this often differs from its capital allocation share.")

    st.markdown(T.section_label("Asset Exposure & Performance Attribution"), unsafe_allow_html=True)
    ae1, ae2 = st.columns(2)

    with ae1:
        st.markdown("**Asset Exposure (sized by weight, colored by return)**")
        asset_ann_ret = pd.Series({t: M.annualized_return(returns[t]) for t in tickers})
        exp_df = pd.DataFrame({
            "Ticker": tickers, "Weight": active_weights,
            "AnnReturn": [asset_ann_ret[t] for t in tickers]
        })
        fig = px.treemap(exp_df, path=["Ticker"], values="Weight", color="AnnReturn",
                          color_continuous_scale=["#FF5252", "#F59E0B", "#00C853"],
                          color_continuous_midpoint=0)
        fig.update_traces(texttemplate="<b>%{label}</b><br>%{percentParent:.1%}",
                           textfont=dict(color="white", size=13))
        fig.update_layout(height=320, margin=dict(l=4, r=4, t=10, b=4),
                           paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig, use_container_width=True)

    with ae2:
        st.markdown("**Performance Attribution (weight × annualized return)**")
        attrib = pd.Series({t: active_weights[i] * asset_ann_ret[t] for i, t in enumerate(tickers)})
        attrib_df = attrib.rename("Contribution").reset_index().rename(columns={"index": "Ticker"})
        attrib_df = attrib_df.sort_values("Contribution")
        colors = [T.SUCCESS if v >= 0 else T.DANGER for v in attrib_df["Contribution"]]
        fig = go.Figure(go.Bar(x=attrib_df["Contribution"], y=attrib_df["Ticker"], orientation="h",
                                marker_color=colors,
                                texttemplate="%{x:.2%}", textposition="outside"))
        fig.update_layout(height=320, xaxis_tickformat=".1%", showlegend=False)
        st.plotly_chart(T.style(fig), use_container_width=True)
        st.caption(f"Sum of contributions ≈ portfolio annualized return of {attrib.sum():.2%}.")

    st.markdown(T.section_label("Per-Asset Summary Statistics"), unsafe_allow_html=True)
    stat_rows = {t: M.summary_table(returns[t], risk_free_rate) for t in tickers}
    stat_df = pd.DataFrame(stat_rows).T
    pct_cols = ["Annualized Return", "Annualized Volatility", "Max Drawdown",
                "Historical VaR (95%, daily)", "Historical CVaR (95%, daily)",
                "Parametric VaR (95%, daily)"]
    styled = stat_df.style.format({c: "{:.2%}" for c in pct_cols}) \
                          .format({"Sharpe Ratio": "{:.2f}", "Sortino Ratio": "{:.2f}"}) \
                          .background_gradient(subset=["Sharpe Ratio"], cmap="Blues")
    st.dataframe(styled, use_container_width=True)

# ================================================================================ EFFICIENT FRONTIER ==
with tabs[2]:
    st.markdown(T.section_label("Monte Carlo Simulation & Efficient Frontier",
                                 f"{n_mc_portfolios:,} randomly weighted portfolios, colored by Sharpe ratio"),
                unsafe_allow_html=True)

    with st.spinner("Running Monte Carlo simulation..."):
        mc_results, mc_weights = cached_monte_carlo(mean_returns, cov_matrix, n_mc_portfolios, risk_free_rate)
        target_returns, frontier_vols, frontier_weights = cached_frontier(mean_returns, cov_matrix, n_frontier_points)

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=mc_results[:, 1], y=mc_results[:, 0], mode="markers",
        marker=dict(size=4, color=mc_results[:, 2], colorscale=[[0, T.BORDER], [1, T.INFO]],
                    colorbar=dict(title="Sharpe", thickness=14), opacity=0.6, line=dict(width=0)),
        name="Random portfolios", hovertemplate="Vol: %{x:.2%}<br>Return: %{y:.2%}<extra></extra>"
    ))
    fig.add_trace(go.Scatter(x=frontier_vols, y=target_returns, mode="lines",
                              line=dict(color=T.TEXT, width=2.5), name="Efficient frontier"))
    fig.add_trace(go.Scatter(x=[vol_sharpe], y=[ret_sharpe], mode="markers",
                              marker=dict(size=18, color=T.WARNING, symbol="star", line=dict(width=1, color="white")),
                              name="Max Sharpe portfolio"))
    fig.add_trace(go.Scatter(x=[vol_minvol], y=[ret_minvol], mode="markers",
                              marker=dict(size=14, color=T.CYAN, symbol="diamond", line=dict(width=1, color="white")),
                              name="Min volatility portfolio"))
    fig.update_layout(xaxis_title="Annualized Volatility", yaxis_title="Annualized Return",
                       xaxis_tickformat=".0%", yaxis_tickformat=".0%", height=520, hovermode="closest",
                       legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0))
    st.plotly_chart(T.style(fig), use_container_width=True)

    st.markdown(T.section_label("Optimal Portfolio Comparison"), unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    with c1:
        st.markdown('<div class="kpi-card">', unsafe_allow_html=True)
        st.markdown("**⭐ Max Sharpe Portfolio**")
        w_df = pd.DataFrame({"Ticker": tickers, "Weight": w_max_sharpe}).sort_values("Weight")
        fig = px.bar(w_df, x="Weight", y="Ticker", orientation="h", color_discrete_sequence=[T.WARNING])
        fig.update_traces(texttemplate="%{x:.1%}", textposition="outside")
        fig.update_layout(height=230, showlegend=False, xaxis_tickformat=".0%")
        st.plotly_chart(T.style(fig), use_container_width=True)
        m1, m2, m3 = st.columns(3)
        m1.metric("Return", f"{ret_sharpe:.1%}")
        m2.metric("Volatility", f"{vol_sharpe:.1%}")
        m3.metric("Sharpe", f"{(ret_sharpe - risk_free_rate) / vol_sharpe:.2f}")
        st.markdown('</div>', unsafe_allow_html=True)
    with c2:
        st.markdown('<div class="kpi-card">', unsafe_allow_html=True)
        st.markdown("**🔷 Min Volatility Portfolio**")
        w_df2 = pd.DataFrame({"Ticker": tickers, "Weight": w_min_vol}).sort_values("Weight")
        fig = px.bar(w_df2, x="Weight", y="Ticker", orientation="h", color_discrete_sequence=[T.CYAN])
        fig.update_traces(texttemplate="%{x:.1%}", textposition="outside")
        fig.update_layout(height=230, showlegend=False, xaxis_tickformat=".0%")
        st.plotly_chart(T.style(fig), use_container_width=True)
        m1, m2, m3 = st.columns(3)
        m1.metric("Return", f"{ret_minvol:.1%}")
        m2.metric("Volatility", f"{vol_minvol:.1%}")
        m3.metric("Sharpe", f"{(ret_minvol - risk_free_rate) / vol_minvol:.2f}")
        st.markdown('</div>', unsafe_allow_html=True)

# ================================================================================ RISK ANALYTICS ==
with tabs[3]:
    st.markdown(T.section_label("Risk Analytics", f"Active portfolio: {portfolio_choice}"), unsafe_allow_html=True)

    kc = st.columns(7)
    kpi_specs = [
        ("Portfolio Return", f"{M.annualized_return(active_port_returns):.2%}", "positive"),
        ("Portfolio Volatility", f"{M.annualized_volatility(active_port_returns):.2%}", None),
        ("Sharpe Ratio", f"{M.sharpe_ratio(active_port_returns, risk_free_rate):.2f}", None),
        ("Sortino Ratio", f"{M.sortino_ratio(active_port_returns, risk_free_rate):.2f}", None),
        ("Max Drawdown", f"{M.max_drawdown(active_port_returns):.2%}", "negative"),
        (f"VaR ({var_confidence:.0%})", f"{M.historical_var(active_port_returns, var_confidence):.2%}", "negative"),
        (f"CVaR ({var_confidence:.0%})", f"{M.historical_cvar(active_port_returns, var_confidence):.2%}", "negative"),
    ]
    for col, (label, value, tone) in zip(kc, kpi_specs):
        with col:
            st.markdown(T.kpi_card(label, value, tone=tone), unsafe_allow_html=True)

    st.markdown(T.section_label("Drawdown & Return Distribution"), unsafe_allow_html=True)
    d1, d2 = st.columns(2)
    with d1:
        cum = (1 + active_port_returns).cumprod()
        dd = cum / cum.cummax() - 1
        fig = px.area(dd, color_discrete_sequence=[T.DANGER])
        fig.update_traces(line=dict(width=1), fillcolor="rgba(255,82,82,0.18)")
        fig.update_layout(yaxis_tickformat=".0%", showlegend=False, height=320, yaxis_title="Drawdown",
                           title="Drawdown Over Time")
        st.plotly_chart(T.style(fig), use_container_width=True)
    with d2:
        var_v = M.historical_var(active_port_returns, var_confidence)
        fig2 = px.histogram(active_port_returns, nbins=80, color_discrete_sequence=[T.INFO])
        fig2.add_vline(x=-var_v, line_dash="dash", line_color=T.DANGER,
                        annotation_text=f"{var_confidence:.0%} VaR", annotation_position="top")
        fig2.update_layout(showlegend=False, height=320, title="Daily Return Distribution", xaxis_title="Daily Return")
        st.plotly_chart(T.style(fig2), use_container_width=True)

    with st.expander("📈 Rolling Analytics (Sharpe · Volatility · Drawdown)", expanded=False):
        st.caption(f"Trailing {rolling_window}-day rolling windows over the active portfolio's return series.")
        r1, r2, r3 = st.columns(3)
        with r1:
            rs = M.rolling_sharpe(active_port_returns, rolling_window, risk_free_rate)
            fig = px.line(rs, color_discrete_sequence=[T.SUCCESS])
            fig.update_layout(height=260, showlegend=False, title="Rolling Sharpe Ratio")
            st.plotly_chart(T.style(fig), use_container_width=True)
        with r2:
            rv = M.rolling_volatility(active_port_returns, rolling_window)
            fig = px.line(rv, color_discrete_sequence=[T.WARNING])
            fig.update_layout(height=260, showlegend=False, title="Rolling Volatility", yaxis_tickformat=".0%")
            st.plotly_chart(T.style(fig), use_container_width=True)
        with r3:
            rd = M.rolling_max_drawdown(active_port_returns, rolling_window)
            fig = px.line(rd, color_discrete_sequence=[T.DANGER])
            fig.update_layout(height=260, showlegend=False, title="Rolling Max Drawdown", yaxis_tickformat=".0%")
            st.plotly_chart(T.style(fig), use_container_width=True)

# ================================================================================ REGIME DETECTION ==
with tabs[4]:
    st.markdown(T.section_label("Hidden Markov Model — Market Regime Detection"), unsafe_allow_html=True)

    if not HMM_AVAILABLE:
        st.warning(
            "⚠️ This tab needs the `hmmlearn` package. Install with `pip install hmmlearn` "
            "(on Windows, install the Microsoft C++ Build Tools first if the build fails, "
            "or use `conda install -c conda-forge hmmlearn`), then restart the app."
        )
    else:
        eq_ret = returns.mean(axis=1)
        eq_ret.name = "return"
        labels, hmm_model, feat_df, label_map = cached_regime_fit(eq_ret, n_hmm_states, hmm_vol_window)

        cum_growth = (1 + eq_ret.loc[labels.index]).cumprod() * 100
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=cum_growth.index, y=cum_growth.values, mode="lines",
                                  line=dict(color=T.TEXT_MUTED, width=1.2), opacity=0.6,
                                  showlegend=False))
        for regime in labels.unique():
            mask = labels == regime
            color = T.REGIME_COLORS.get(regime, T.TEXT_MUTED)
            fig.add_trace(go.Scatter(x=cum_growth.index[mask], y=cum_growth.values[mask],
                                      mode="markers", marker=dict(size=5, color=color, line=dict(width=0)),
                                      name=f"{regime} regime"))
        fig.update_layout(height=460, yaxis_title="Growth of $100 (equal-weight)", hovermode="x unified",
                           legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0))
        st.plotly_chart(T.style(fig), use_container_width=True)

        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Regime Frequency**")
            freq = labels.value_counts(normalize=True).rename("Share of days")
            fig = px.bar(freq, color=freq.index, color_discrete_map=T.REGIME_COLORS)
            fig.update_layout(showlegend=False, height=290, yaxis_tickformat=".0%")
            st.plotly_chart(T.style(fig), use_container_width=True)
        with c2:
            st.markdown("**Regime Statistics**")
            regime_stats = feat_df.copy()
            regime_stats["regime"] = labels
            summary = regime_stats.groupby("regime").agg(
                avg_daily_return=("return", "mean"), avg_ann_volatility=("volatility", "mean"),
                days=("return", "count"),
            )
            st.dataframe(
                summary.style.format({"avg_daily_return": "{:.3%}", "avg_ann_volatility": "{:.2%}"})
                       .background_gradient(subset=["avg_daily_return"], cmap="RdYlGn"),
                use_container_width=True, height=250
            )

        if source == "synthetic" and true_regimes is not None:
            acc = regime_accuracy(labels, true_regimes.loc[labels.index])
            st.success(f"✅ Ground-truth check (synthetic data only): the HMM's inferred regimes agree "
                       f"with the true simulated regimes on **{acc:.1%}** of trading days.")

# ================================================================================ CORRELATION ==
with tabs[5]:
    st.markdown(T.section_label("Asset Correlation Matrix"), unsafe_allow_html=True)
    corr = returns.corr()
    fig = px.imshow(corr, text_auto=".2f", color_continuous_scale="RdBu_r", zmin=-1, zmax=1)
    fig.update_layout(height=480)
    st.plotly_chart(T.style(fig), use_container_width=True)
    st.caption("Lower correlation between assets improves diversification — this directly "
               "shapes the curvature of the efficient frontier.")

st.markdown("<hr class='div'/>", unsafe_allow_html=True)
st.caption("Institutional Portfolio Risk Platform · Built with Python, Streamlit, Plotly, SciPy & hmmlearn · "
           "Markowitz portfolio theory, Monte Carlo simulation, and Gaussian HMM regime detection.")
