"""
theme.py
--------
Institutional dark-theme design system: color palette, Plotly dark
template, and reusable HTML components (KPI cards, gauges, regime card,
section headers) shared across the whole dashboard.
"""

import plotly.graph_objects as go
import plotly.io as pio

# ---------------------------------------------------------------- PALETTE --
BG = "#0B0F19"
CARD = "#131A26"
CARD_HOVER = "#161F2E"
BORDER = "#1F2937"
TEXT = "#E5E7EB"
TEXT_MUTED = "#8B96A5"
SUCCESS = "#00C853"
DANGER = "#FF5252"
INFO = "#3B82F6"
WARNING = "#F59E0B"
PURPLE = "#8B5CF6"
CYAN = "#22D3EE"
PINK = "#EC4899"

REGIME_COLORS = {"Bull": SUCCESS, "Bear": DANGER, "Volatile": WARNING}
ASSET_COLORWAY = [INFO, SUCCESS, WARNING, DANGER, PURPLE, CYAN, PINK]

# ---------------------------------------------------------------- PLOTLY TEMPLATE --
_dark_template = go.layout.Template()
_dark_template.layout = go.Layout(
    font=dict(family="Inter, -apple-system, Segoe UI, sans-serif", color=TEXT, size=12.5),
    title=dict(font=dict(size=15, color=TEXT, family="Inter, sans-serif"), x=0.01, xanchor="left"),
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    colorway=ASSET_COLORWAY,
    xaxis=dict(gridcolor=BORDER, zerolinecolor=BORDER, linecolor=BORDER, showline=True,
               title_font=dict(size=11.5, color=TEXT_MUTED), tickfont=dict(color=TEXT_MUTED)),
    yaxis=dict(gridcolor=BORDER, zerolinecolor=BORDER, linecolor=BORDER, showline=True,
               title_font=dict(size=11.5, color=TEXT_MUTED), tickfont=dict(color=TEXT_MUTED)),
    legend=dict(font=dict(size=11, color=TEXT), bgcolor="rgba(0,0,0,0)"),
    hoverlabel=dict(bgcolor=CARD, font=dict(family="Inter, sans-serif", size=12, color=TEXT),
                     bordercolor=BORDER),
    margin=dict(l=10, r=10, t=40, b=10),
)
pio.templates["institutional_dark"] = _dark_template


def style(fig: go.Figure, height=None) -> go.Figure:
    """Apply the shared institutional dark template to any Plotly figure."""
    fig.update_layout(template="institutional_dark")
    if height:
        fig.update_layout(height=height)
    return fig


# ---------------------------------------------------------------- CSS --
def inject_css():
    return f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;600&display=swap');

    html, body, [class*="css"] {{ font-family: 'Inter', sans-serif; }}

    .stApp {{ background-color: {BG}; }}
    .block-container {{ padding-top: 1.4rem; padding-bottom: 2.5rem; max-width: 1320px; }}

    h1, h2, h3, h4, h5, p, span, label, div {{ color: {TEXT}; }}

    /* ---------------- Header banner ---------------- */
    .dash-header {{
        background: linear-gradient(135deg, #0D1420 0%, #141E30 60%, #0D1420 100%);
        border: 1px solid {BORDER};
        border-radius: 16px;
        padding: 26px 32px;
        margin-bottom: 20px;
        position: relative;
        overflow: hidden;
    }}
    .dash-header::before {{
        content: ""; position: absolute; top: -40%; right: -8%; width: 320px; height: 320px;
        background: radial-gradient(circle, rgba(59,130,246,0.18) 0%, rgba(59,130,246,0) 70%);
        border-radius: 50%;
    }}
    .dash-header .eyebrow {{
        color: {INFO}; font-size: 11.5px; font-weight: 700; letter-spacing: 1.4px;
        text-transform: uppercase; margin-bottom: 6px;
    }}
    .dash-header h1 {{
        color: white; font-size: 25px; font-weight: 800; margin: 0 0 6px 0; letter-spacing: -0.3px;
    }}
    .dash-header p {{ color: {TEXT_MUTED}; font-size: 13.5px; margin: 0; font-weight: 400; }}
    .dash-badge {{
        display: inline-block; background: rgba(255,255,255,0.05); color: {TEXT};
        border-radius: 20px; padding: 4px 12px; font-size: 11.5px; font-weight: 500;
        margin-right: 8px; margin-top: 14px; border: 1px solid {BORDER};
    }}
    .dash-badge.live {{ background: rgba(0,200,83,0.1); border-color: rgba(0,200,83,0.35); color: {SUCCESS}; }}
    .dash-badge.demo {{ background: rgba(245,158,11,0.1); border-color: rgba(245,158,11,0.35); color: {WARNING}; }}
    .dash-badge .dot {{ display:inline-block; width:6px; height:6px; border-radius:50%; margin-right:6px; }}

    /* ---------------- KPI cards ---------------- */
    .kpi-card {{
        background: {CARD}; border: 1px solid {BORDER}; border-radius: 12px;
        padding: 15px 17px; height: 100%;
        transition: border-color 0.15s ease, transform 0.15s ease;
    }}
    .kpi-card:hover {{ border-color: #2A3B52; transform: translateY(-1px); }}
    .kpi-label {{
        font-size: 10.5px; font-weight: 600; color: {TEXT_MUTED}; text-transform: uppercase;
        letter-spacing: 0.6px; margin-bottom: 7px;
    }}
    .kpi-value {{
        font-size: 21px; font-weight: 800; color: {TEXT}; line-height: 1.1;
        font-family: 'JetBrains Mono', monospace;
    }}
    .kpi-sub {{ font-size: 11.5px; color: {TEXT_MUTED}; margin-top: 5px; }}
    .kpi-value.positive {{ color: {SUCCESS}; }}
    .kpi-value.negative {{ color: {DANGER}; }}
    .kpi-value.neutral-info {{ color: {INFO}; }}

    /* ---------------- Regime card ---------------- */
    .regime-card {{
        background: {CARD}; border: 1px solid {BORDER}; border-radius: 14px;
        padding: 18px 20px; height: 100%;
    }}
    .regime-pill {{
        display: inline-block; padding: 5px 14px; border-radius: 20px; font-weight: 700;
        font-size: 13px; letter-spacing: 0.3px;
    }}
    .regime-row {{ display: flex; justify-content: space-between; margin-top: 12px; font-size: 12.5px; }}
    .regime-row .k {{ color: {TEXT_MUTED}; }}
    .regime-row .v {{ color: {TEXT}; font-weight: 600; font-family: 'JetBrains Mono', monospace; }}

    /* ---------------- Section labels & dividers ---------------- */
    .section-label {{
        font-size: 12.5px; font-weight: 700; color: {TEXT}; text-transform: uppercase;
        letter-spacing: 0.8px; margin: 26px 0 12px 0; display: flex; align-items: center;
    }}
    .section-label::before {{
        content: ""; display: inline-block; width: 3px; height: 15px; background: {INFO};
        margin-right: 10px; border-radius: 2px;
    }}
    .section-sub {{ font-size: 12.5px; color: {TEXT_MUTED}; margin-top: -8px; margin-bottom: 14px; }}
    hr.div {{ border: none; border-top: 1px solid {BORDER}; margin: 24px 0; }}

    /* ---------------- Tabs ---------------- */
    button[data-baseweb="tab"] {{
        font-size: 13.5px; font-weight: 600; color: {TEXT_MUTED} !important;
    }}
    button[data-baseweb="tab"][aria-selected="true"] {{ color: {INFO} !important; }}
    div[data-baseweb="tab-highlight"] {{ background-color: {INFO} !important; }}
    div[data-baseweb="tab-border"] {{ background-color: {BORDER} !important; }}

    /* ---------------- Sidebar ---------------- */
    section[data-testid="stSidebar"] {{ background: #0D131F; border-right: 1px solid {BORDER}; }}
    section[data-testid="stSidebar"] h1, section[data-testid="stSidebar"] h2,
    section[data-testid="stSidebar"] h3 {{ color: {TEXT}; font-size: 14px !important; }}
    section[data-testid="stSidebar"] .stTextInput input,
    section[data-testid="stSidebar"] .stDateInput input,
    section[data-testid="stSidebar"] .stSelectbox div[data-baseweb="select"] {{
        background-color: {CARD}; color: {TEXT}; border-color: {BORDER};
    }}
    section[data-testid="stSidebar"] .streamlit-expanderHeader {{
        background-color: {CARD}; border-radius: 8px; font-size: 13px; font-weight: 600;
        border: 1px solid {BORDER};
    }}

    /* ---------------- Dataframe / tables ---------------- */
    [data-testid="stDataFrame"] {{ border: 1px solid {BORDER}; border-radius: 10px; overflow: hidden; }}

    /* ---------------- Metrics (native st.metric) ---------------- */
    [data-testid="stMetric"] {{
        background: {CARD}; border: 1px solid {BORDER}; border-radius: 10px; padding: 10px 14px;
    }}
    [data-testid="stMetricLabel"] {{ color: {TEXT_MUTED} !important; font-size: 11px !important; }}
    [data-testid="stMetricValue"] {{ font-family: 'JetBrains Mono', monospace; }}

    /* ---------------- Expander ---------------- */
    .streamlit-expanderHeader {{ font-weight: 600; }}
    div[data-testid="stExpander"] {{ border: 1px solid {BORDER}; border-radius: 10px; background: {CARD}; }}

    footer, #MainMenu {{ visibility: hidden; }}
    </style>
    """


def kpi_card(label, value, sub=None, tone=None):
    tone_class = f" {tone}" if tone else ""
    sub_html = f'<div class="kpi-sub">{sub}</div>' if sub else ""
    return f"""
    <div class="kpi-card">
        <div class="kpi-label">{label}</div>
        <div class="kpi-value{tone_class}">{value}</div>
        {sub_html}
    </div>
    """


def section_label(text, sub=None):
    sub_html = f'<div class="section-sub">{sub}</div>' if sub else ""
    return f'<div class="section-label">{text}</div>{sub_html}'


def regime_card(regime, confidence, risk_level, trend):
    color = REGIME_COLORS.get(regime, INFO)
    trend_arrow = "▲" if trend == "Up" else ("▼" if trend == "Down" else "▬")
    trend_color = SUCCESS if trend == "Up" else (DANGER if trend == "Down" else TEXT_MUTED)
    return f"""
    <div class="regime-card">
        <div class="kpi-label">Current Market Regime</div>
        <span class="regime-pill" style="background:{color}22; color:{color}; border:1px solid {color}55;">
            ● {regime}
        </span>
        <div class="regime-row"><span class="k">Confidence</span><span class="v">{confidence:.0%}</span></div>
        <div class="regime-row"><span class="k">Risk Level</span><span class="v">{risk_level}</span></div>
        <div class="regime-row"><span class="k">Trend</span>
            <span class="v" style="color:{trend_color};">{trend_arrow} {trend}</span></div>
    </div>
    """


def risk_gauge(score, height=220):
    """Return a Plotly gauge indicator figure (0-100 composite risk score)."""
    if score < 33:
        bar_color = SUCCESS
    elif score < 66:
        bar_color = WARNING
    else:
        bar_color = DANGER

    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=score,
        number={"suffix": " / 100", "font": {"size": 30, "color": TEXT, "family": "JetBrains Mono"}},
        gauge={
            "axis": {"range": [0, 100], "tickcolor": TEXT_MUTED, "tickfont": {"color": TEXT_MUTED, "size": 10}},
            "bar": {"color": bar_color, "thickness": 0.28},
            "bgcolor": "rgba(0,0,0,0)",
            "borderwidth": 0,
            "steps": [
                {"range": [0, 33], "color": "rgba(0,200,83,0.12)"},
                {"range": [33, 66], "color": "rgba(245,158,11,0.12)"},
                {"range": [66, 100], "color": "rgba(255,82,82,0.12)"},
            ],
        },
    ))
    fig.update_layout(
        height=height, margin=dict(l=20, r=20, t=10, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, sans-serif", color=TEXT),
    )
    return fig
