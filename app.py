import warnings
warnings.filterwarnings("ignore", category=FutureWarning)

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from datetime import datetime
import os
import sys

sys.path.append("scripts")

try:
    from scripts.analysis import NiftyAnalyzer
    from scripts.powerbi import PowerBIDataExporter
except ImportError as e:
    st.error(f"Error importing modules: {e}")
    st.stop()

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Nifty 50 Dashboard",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Design tokens ──────────────────────────────────────────────────────────────
CHART_THEME = "plotly_dark"
CLR_POS     = "#00d4aa"
CLR_NEG     = "#ff4b4b"
CLR_BLUE    = "#4f8ef7"
CLR_AMBER   = "#ffa040"
CLR_BG      = "rgba(0,0,0,0)"

# ── Global CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

.dash-header {
    background: linear-gradient(135deg, #111827 0%, #0d1321 100%);
    padding: 1.6rem 2rem; border-radius: 14px;
    margin-bottom: 1.6rem; border: 1px solid #1f2d50;
}
.dash-header h1 { margin: 0; font-size: 1.9rem; color: #e8ecf4; font-weight: 700; }
.dash-header p  { margin: 0.3rem 0 0; color: #6b7a9e; font-size: 0.85rem; }

.filter-badge {
    display: inline-block; background: rgba(79,142,247,0.15);
    color: #4f8ef7; border: 1px solid rgba(79,142,247,0.3);
    border-radius: 20px; padding: 0.2rem 0.8rem;
    font-size: 0.72rem; font-weight: 600; letter-spacing: 0.04em;
    margin-bottom: 1rem;
}

.kpi-row { display: flex; gap: 0.9rem; margin-bottom: 1.4rem; flex-wrap: wrap; }
.kpi-card {
    flex: 1; min-width: 140px; background: #111827;
    border: 1px solid #1f2d50; border-radius: 12px;
    padding: 1rem 1.2rem; position: relative; overflow: hidden;
}
.kpi-card::before {
    content: ''; position: absolute;
    top: 0; left: 0; right: 0; height: 3px; border-radius: 12px 12px 0 0;
}
.kpi-card.green::before  { background: #00d4aa; }
.kpi-card.red::before    { background: #ff4b4b; }
.kpi-card.blue::before   { background: #4f8ef7; }
.kpi-card.amber::before  { background: #ffa040; }

.kpi-label { font-size: 0.7rem; color: #6b7a9e; text-transform: uppercase; letter-spacing: 0.09em; font-weight: 600; }
.kpi-value { font-size: 1.55rem; font-weight: 700; color: #e8ecf4; line-height: 1.2; margin-top: 0.3rem; }
.kpi-sub   { font-size: 0.75rem; color: #6b7a9e; margin-top: 0.25rem; }
.kpi-badge { display: inline-block; padding: 0.12rem 0.55rem; border-radius: 5px; font-size: 0.72rem; font-weight: 600; }
.badge-green { background: rgba(0,212,170,0.15); color: #00d4aa; }
.badge-red   { background: rgba(255,75,75,0.15);  color: #ff4b4b; }

.section-title {
    font-size: 0.78rem; font-weight: 700; color: #8b9dc0;
    text-transform: uppercase; letter-spacing: 0.1em;
    margin: 1.4rem 0 0.5rem; padding-bottom: 0.5rem;
    border-bottom: 1px solid #1f2d50;
}
.sidebar-info {
    background: #111827; border-radius: 10px; padding: 0.85rem 1rem;
    margin-top: 0.6rem; font-size: 0.8rem; color: #6b7a9e;
    border: 1px solid #1f2d50; line-height: 1.7;
}
.sidebar-info b { color: #c0cae0; }
#MainMenu, footer { visibility: hidden; }
</style>
""", unsafe_allow_html=True)


# ── Helpers ────────────────────────────────────────────────────────────────────
def fig_layout(height=480, **kwargs):
    base = dict(
        template=CHART_THEME, height=height,
        margin=dict(l=20, r=20, t=46, b=20),
        paper_bgcolor=CLR_BG, plot_bgcolor=CLR_BG,
        font=dict(family="Inter", color="#c0cae0", size=12),
        title_font=dict(size=13, color="#e8ecf4"),
        hoverlabel=dict(bgcolor="#1a2540", font_size=12, font_family="Inter"),
    )
    base.update(kwargs)
    return base


def kpi_card(label, value, sub="", kind="blue"):
    return (
        f'<div class="kpi-card {kind}">'
        f'<div class="kpi-label">{label}</div>'
        f'<div class="kpi-value">{value}</div>'
        f'<div class="kpi-sub">{sub}</div>'
        f'</div>'
    )


def section(title):
    st.markdown(f'<div class="section-title">{title}</div>', unsafe_allow_html=True)


# ── Load raw data (cached — only reads CSV once) ───────────────────────────────
@st.cache_data(show_spinner=False)
def load_raw():
    analyzer = NiftyAnalyzer()
    if analyzer.df is None:
        return None, None
    return analyzer.df, analyzer.yearly_metrics


# ── Recompute ALL metrics from the filtered dataframe ─────────────────────────
# This is the key function: every chart calls it with fdf, so filters always
# propagate to every single visualisation on the dashboard.
@st.cache_data(show_spinner=False)
def compute_insights(fdf: pd.DataFrame) -> dict:
    """Return the same structure as NiftyAnalyzer.generate_insights()
       but computed entirely from the caller-supplied (filtered) dataframe."""
    if fdf is None or fdf.empty:
        return {}

    # ── Per-ticker metrics ─────────────────────────────────────────────────
    ym_rows = []
    for ticker, grp in fdf.groupby("ticker"):
        grp = grp.sort_values("date")
        if len(grp) < 2:
            continue
        first_px = grp["close"].iloc[0]
        last_px  = grp["close"].iloc[-1]
        yr  = (last_px - first_px) / first_px * 100
        dr  = grp["close"].pct_change().dropna()
        vol = dr.std() * np.sqrt(252) if len(dr) > 1 else 0
        shr = (dr.mean() * 252 - 0.05) / vol if vol > 0 else 0
        cum = (1 + dr).cumprod()
        mdd = float(((cum - cum.expanding().max()) / cum.expanding().max()).min())
        ym_rows.append({
            "ticker":          ticker,
            "sector":          grp["sector"].iloc[0],
            "yearly_return":   yr,
            "avg_price":       grp["close"].mean(),
            "avg_volume":      grp["volume"].mean(),
            "avg_volatility":  vol,
            "sharpe_ratio":    shr,
            "max_drawdown":    mdd,
            "total_trading_days": len(grp),
        })
    fym = pd.DataFrame(ym_rows)
    if fym.empty:
        return {}

    total = fym["ticker"].nunique()
    green = int((fym["yearly_return"] > 0).sum())
    red   = int((fym["yearly_return"] <= 0).sum())

    # ── Sector performance ─────────────────────────────────────────────────
    sp = (
        fym.groupby("sector")
           .agg(avg_return=("yearly_return", "mean"),
                stock_count=("ticker",       "count"))
           .reset_index()
           .sort_values("avg_return", ascending=False)
    )

    # ── Volatility top 10 ──────────────────────────────────────────────────
    vol_df = (
        fym.nlargest(10, "avg_volatility")[["ticker", "sector", "avg_volatility"]]
           .copy()
           .rename(columns={"avg_volatility": "volatility"})
    )

    # ── Risk metrics ───────────────────────────────────────────────────────
    risk_rows = []
    for ticker, grp in fdf.groupby("ticker"):
        grp = grp.sort_values("date")
        if len(grp) < 30:
            continue
        dr = grp["close"].pct_change().dropna()
        if len(dr) < 20:
            continue
        vol  = dr.std() * np.sqrt(252)
        v95  = float(np.percentile(dr, 5))
        v99  = float(np.percentile(dr, 1))
        cv95 = float(dr[dr <= v95].mean())
        cv99 = float(dr[dr <= v99].mean())
        cum  = (1 + dr).cumprod()
        mdd  = float(((cum - cum.expanding().max()) / cum.expanding().max()).min())
        exc  = dr.mean() * 252 - 0.05
        shr  = exc / vol if vol > 0 else 0
        dret = dr[dr < 0]
        dvol = dret.std() * np.sqrt(252)
        srt  = exc / dvol if dvol > 0 else 0
        risk_rows.append({
            "ticker": ticker, "sector": grp["sector"].iloc[0],
            "volatility": vol, "var_95": v95, "var_99": v99,
            "cvar_95": cv95, "cvar_99": cv99,
            "max_drawdown": mdd, "sharpe_ratio": shr, "sortino_ratio": srt,
        })
    risk_df = (
        pd.DataFrame(risk_rows).sort_values("volatility", ascending=False)
        if risk_rows else pd.DataFrame()
    )

    # ── Monthly performance ────────────────────────────────────────────────
    tmp = fdf.copy()
    tmp["year_month"] = tmp["date"].dt.to_period("M")
    monthly_perf = {}
    for period in sorted(tmp["year_month"].unique()):
        pdata = tmp[tmp["year_month"] == period]
        rows  = []
        for tkr, tdata in pdata.groupby("ticker"):
            tdata = tdata.sort_values("date")
            if len(tdata) < 2:
                continue
            mr = (tdata["close"].iloc[-1] - tdata["close"].iloc[0]) / tdata["close"].iloc[0] * 100
            rows.append({"ticker": tkr, "sector": tdata["sector"].iloc[0], "monthly_return": mr})
        if not rows:
            continue
        mdf = pd.DataFrame(rows).sort_values("monthly_return", ascending=False)
        monthly_perf[str(period)] = {
            "top_gainers":  mdf.head(5).to_dict("records"),
            "top_losers":   mdf.tail(5).to_dict("records"),
            "avg_return":   float(mdf["monthly_return"].mean()),
            "total_stocks": len(mdf),
        }

    return {
        "fym":   fym,
        "market_summary": {
            "total_stocks":     total,
            "green_stocks":     green,
            "red_stocks":       red,
            "green_percentage": green / total * 100 if total else 0,
            "red_percentage":   red   / total * 100 if total else 0,
            "avg_price":        float(fdf["close"].mean()),
            "avg_volume":       float(fdf["volume"].mean()),
            "date_range":       (fdf["date"].min(), fdf["date"].max()),
        },
        "top_gainers":        fym.nlargest(10,  "yearly_return"),
        "top_losers":         fym.nsmallest(10, "yearly_return"),
        "sector_performance": sp,
        "most_volatile":      vol_df,
        "risk_metrics":       risk_df,
        "monthly_performance": monthly_perf,
    }


# ══════════════════════════════════════════════════════════════════════════════
def main():

    st.markdown("""
    <div class="dash-header">
      <h1>📈 &nbsp;Nifty 50 · Stock Analysis Dashboard</h1>
      <p>Oct 2023 – Nov 2024 &nbsp;·&nbsp; 50 stocks &nbsp;·&nbsp; Built with Streamlit & Plotly</p>
    </div>
    """, unsafe_allow_html=True)

    with st.spinner("Loading data…"):
        df, _ = load_raw()          # full raw df — never changes

    if df is None:
        st.error("Data files not found. Run the cleaning pipeline first.")
        st.stop()

    # ── Sidebar ───────────────────────────────────────────────────────────────
    with st.sidebar:
        st.markdown("## 🎛 &nbsp;Controls")
        st.caption("All charts update instantly when you change a filter.")

        min_d = df["date"].min().date()
        max_d = df["date"].max().date()
        date_range = st.date_input(
            "Date Range", value=(min_d, max_d), min_value=min_d, max_value=max_d
        )

        sectors_list = ["All"] + sorted(df["sector"].dropna().unique().tolist())
        sel_sector = st.selectbox("Sector Filter", sectors_list)

        avail = (
            sorted(df[df["sector"] == sel_sector]["ticker"].unique())
            if sel_sector != "All"
            else sorted(df["ticker"].unique())
        )
        sel_stock = st.selectbox("Individual Stock", ["— None —"] + avail)

        st.markdown("---")
        if st.button("⬆️ Export for Power BI"):
            try:
                PowerBIDataExporter().export_for_powerbi()
                st.success("Exported to powerbi_data/")
            except Exception as ex:
                st.error(str(ex))

        st.markdown(
            f"""<div class="sidebar-info">
              <b>Full Dataset</b><br>
              Stocks: {df['ticker'].nunique()}<br>
              Records: {len(df):,}<br>
              From: {df['date'].min().strftime('%d %b %Y')}<br>
              To:&nbsp;&nbsp; {df['date'].max().strftime('%d %b %Y')}<br>
              Sectors: {df['sector'].nunique()}
            </div>""",
            unsafe_allow_html=True,
        )

    # ── Build filtered dataframe ───────────────────────────────────────────────
    fdf = df.copy()
    if sel_sector != "All":
        fdf = fdf[fdf["sector"] == sel_sector]
    if len(date_range) == 2:
        fdf = fdf[
            (fdf["date"].dt.date >= date_range[0])
            & (fdf["date"].dt.date <= date_range[1])
        ]

    # ── Recompute ALL metrics from fdf (cached per unique fdf content) ────────
    with st.spinner("Computing metrics…"):
        ins = compute_insights(fdf)

    if not ins:
        st.warning("Not enough data for the selected filters. Try widening the date range.")
        st.stop()

    ms  = ins["market_summary"]
    fym = ins["fym"]

    # Active-filter badge
    badge_parts = []
    if sel_sector != "All":
        badge_parts.append(f"Sector: {sel_sector}")
    if len(date_range) == 2 and (date_range[0] != min_d or date_range[1] != max_d):
        badge_parts.append(f"{date_range[0].strftime('%d %b %Y')} → {date_range[1].strftime('%d %b %Y')}")
    if badge_parts:
        st.markdown(
            f'<div class="filter-badge">🔍 Active filters: {" · ".join(badge_parts)}'
            f' &nbsp;|&nbsp; {ms["total_stocks"]} stocks shown</div>',
            unsafe_allow_html=True,
        )

    # ── Tabs ──────────────────────────────────────────────────────────────────
    tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
        "📊 Market Overview",
        "📈 Performance",
        "🔍 Risk & Correlation",
        "📅 Monthly Trends",
        "🎯 Stock Deep-Dive",
        "🧩 Power BI",
    ])

    # ══════════════════════════════════════════════════════════════════════
    # TAB 1 — MARKET OVERVIEW  (all from filtered ins)
    # ══════════════════════════════════════════════════════════════════════
    with tab1:
        gp = ms.get("green_percentage", 0)
        rp = ms.get("red_percentage",   0)
        kpi_html  = '<div class="kpi-row">'
        kpi_html += kpi_card("Stocks in View",   ms["total_stocks"],
                              "After applied filters", "blue")
        kpi_html += kpi_card("Green Stocks",     ms["green_stocks"],
                              f'<span class="kpi-badge badge-green">▲ {gp:.1f}%</span>', "green")
        kpi_html += kpi_card("Red Stocks",       ms["red_stocks"],
                              f'<span class="kpi-badge badge-red">▼ {rp:.1f}%</span>',   "red")
        kpi_html += kpi_card("Avg Close Price",  f"₹{ms['avg_price']:,.0f}",
                              "Filtered period", "amber")
        kpi_html += kpi_card("Avg Daily Volume", f"{ms['avg_volume']/1e6:.2f}M",
                              "Filtered period", "blue")
        kpi_html += "</div>"
        st.markdown(kpi_html, unsafe_allow_html=True)

        section("Market Sentiment & Sector Distribution")
        c1, c2 = st.columns([1, 2])

        with c1:
            fig_donut = go.Figure(go.Pie(
                labels=["Green", "Red"],
                values=[ms["green_stocks"], ms["red_stocks"]],
                hole=0.68, marker_colors=[CLR_POS, CLR_NEG],
                textinfo="percent+label",
                hovertemplate="%{label}: %{value} stocks (%{percent})<extra></extra>",
            ))
            fig_donut.add_annotation(
                text=f"<b>{ms['green_stocks']}</b><br><span style='font-size:11px'>Green</span>",
                x=0.5, y=0.5, showarrow=False,
                font=dict(size=18, color=CLR_POS),
            )
            fig_donut.update_layout(
                **fig_layout(300), showlegend=True,
                title=dict(text="Green vs Red", x=0.5),
                legend=dict(orientation="h", y=-0.05, x=0.5, xanchor="center"),
            )
            st.plotly_chart(fig_donut, use_container_width=True)

        with c2:
            sec_cnt = fdf.groupby("sector")["ticker"].nunique().reset_index()
            sec_cnt.columns = ["sector", "count"]
            fig_sec_pie = px.pie(
                sec_cnt, names="sector", values="count", hole=0.42,
                color_discrete_sequence=px.colors.qualitative.Safe,
            )
            fig_sec_pie.update_traces(textposition="inside", textinfo="percent+label",
                                      textfont_size=10)
            fig_sec_pie.update_layout(
                **fig_layout(300), showlegend=False,
                title=dict(text="Stocks by Sector", x=0.5),
            )
            st.plotly_chart(fig_sec_pie, use_container_width=True)

        section("Top 10 Gainers vs Losers — Filtered Period Return")
        c1, c2 = st.columns(2)

        with c1:
            g = ins["top_gainers"]
            fig_g = go.Figure(go.Bar(
                x=g["ticker"], y=g["yearly_return"],
                marker_color=CLR_POS,
                text=[f"{v:.1f}%" for v in g["yearly_return"]],
                textposition="outside",
                hovertemplate="<b>%{x}</b><br>Return: %{y:.2f}%<extra></extra>",
            ))
            fig_g.update_layout(
                **fig_layout(400), title="🟢 Top 10 Gainers",
                yaxis_title="Return (%)", xaxis_tickangle=-35,
            )
            fig_g.update_yaxes(zeroline=True, zerolinecolor="#2a3a5e")
            st.plotly_chart(fig_g, use_container_width=True)

        with c2:
            lo = ins["top_losers"]
            fig_l = go.Figure(go.Bar(
                x=lo["ticker"], y=lo["yearly_return"],
                marker_color=CLR_NEG,
                text=[f"{v:.1f}%" for v in lo["yearly_return"]],
                textposition="outside",
                hovertemplate="<b>%{x}</b><br>Return: %{y:.2f}%<extra></extra>",
            ))
            fig_l.update_layout(
                **fig_layout(400), title="🔴 Top 10 Losers",
                yaxis_title="Return (%)", xaxis_tickangle=-35,
            )
            fig_l.update_yaxes(zeroline=True, zerolinecolor="#2a3a5e")
            st.plotly_chart(fig_l, use_container_width=True)

        section("Average Return by Sector — Filtered Period")
        sp = ins["sector_performance"].sort_values("avg_return", ascending=True)
        bar_c = [CLR_POS if v >= 0 else CLR_NEG for v in sp["avg_return"]]
        fig_sec = go.Figure(go.Bar(
            y=sp["sector"], x=sp["avg_return"],
            orientation="h", marker_color=bar_c,
            text=[f"{v:.1f}%" for v in sp["avg_return"]],
            textposition="outside",
            hovertemplate="<b>%{y}</b><br>Avg Return: %{x:.2f}%<extra></extra>",
        ))
        fig_sec.update_layout(
            **fig_layout(max(380, len(sp) * 38)),
            title="Sector Performance",
            xaxis_title="Average Return (%)",
            xaxis=dict(zeroline=True, zerolinecolor="#2a3a5e"),
        )
        st.plotly_chart(fig_sec, use_container_width=True)

    # ══════════════════════════════════════════════════════════════════════
    # TAB 2 — PERFORMANCE  (all from filtered fym / fdf)
    # ══════════════════════════════════════════════════════════════════════
    with tab2:

        section("Cumulative Returns — Top 5 Performers (Filtered Period)")
        top5    = fym.nlargest(5, "yearly_return")["ticker"].tolist()
        palette = [CLR_POS, CLR_BLUE, CLR_AMBER, "#e84393", "#a8ff3e"]
        fig_cum = go.Figure()
        for i, tkr in enumerate(top5):
            sd = fdf[fdf["ticker"] == tkr].sort_values("date").copy()
            if len(sd) < 2:
                continue
            sd["dr"] = sd["close"].pct_change()
            sd["cr"] = (1 + sd["dr"]).cumprod() - 1
            fig_cum.add_trace(go.Scatter(
                x=sd["date"], y=sd["cr"] * 100,
                mode="lines", name=tkr,
                line=dict(color=palette[i], width=2.5),
                hovertemplate=f"<b>{tkr}</b> · %{{x|%d %b %Y}}<br>Cum: %{{y:.2f}}%<extra></extra>",
            ))
        fig_cum.add_hline(y=0, line_dash="dot", line_color="#2a3a5e")
        fig_cum.update_layout(
            **fig_layout(500), title="Cumulative Return — Top 5 Performers",
            xaxis_title="Date", yaxis_title="Cumulative Return (%)",
            hovermode="x unified",
            legend=dict(orientation="h", y=1.06, bgcolor="rgba(0,0,0,0)"),
        )
        st.plotly_chart(fig_cum, use_container_width=True)

        section("All Filtered Stocks — Period Return (Ranked)")
        ym_s   = fym.sort_values("yearly_return", ascending=True)
        bar_c2 = [CLR_POS if v >= 0 else CLR_NEG for v in ym_s["yearly_return"]]
        fig_all = go.Figure(go.Bar(
            y=ym_s["ticker"], x=ym_s["yearly_return"],
            orientation="h", marker_color=bar_c2,
            text=[f"{v:.1f}%" for v in ym_s["yearly_return"]],
            textposition="outside",
            hovertemplate="<b>%{y}</b><br>Return: %{x:.2f}%<extra></extra>",
        ))
        fig_all.update_layout(
            **fig_layout(max(600, len(ym_s) * 20)),
            title="All Filtered Stocks — Period Return Ranked",
            xaxis_title="Return (%)",
            xaxis=dict(zeroline=True, zerolinecolor="#2a3a5e"),
        )
        st.plotly_chart(fig_all, use_container_width=True)

        section("Detailed Performance Table")
        tbl = (
            fym[["ticker", "sector", "yearly_return",
                  "avg_volatility", "sharpe_ratio", "max_drawdown"]]
            .sort_values("yearly_return", ascending=False)
            .reset_index(drop=True)
            .copy()
        )
        tbl.columns = ["Ticker", "Sector", "Return (%)",
                        "Volatility", "Sharpe Ratio", "Max Drawdown"]
        tbl = tbl.round(3)
        st.dataframe(
            tbl.style
               .background_gradient(subset=["Return (%)"],    cmap="RdYlGn")
               .background_gradient(subset=["Volatility"],    cmap="YlOrRd")
               .background_gradient(subset=["Sharpe Ratio"],  cmap="RdYlGn")
               .format({"Return (%)": "{:.2f}", "Volatility": "{:.3f}",
                        "Sharpe Ratio": "{:.2f}", "Max Drawdown": "{:.3f}"}),
            use_container_width=True, height=440,
        )
        st.download_button(
            "⬇️ Download CSV", tbl.to_csv(index=False),
            "nifty50_performance_filtered.csv", "text/csv",
        )

    # ══════════════════════════════════════════════════════════════════════
    # TAB 3 — RISK & CORRELATION  (all from filtered ins / fdf)
    # ══════════════════════════════════════════════════════════════════════
    with tab3:

        c1, c2 = st.columns(2)

        with c1:
            section("Most Volatile Stocks — Filtered Period")
            mv = ins["most_volatile"]
            if not mv.empty:
                fig_vol = go.Figure(go.Bar(
                    x=mv["ticker"], y=mv["volatility"],
                    marker_color=CLR_AMBER,
                    text=[f"{v:.3f}" for v in mv["volatility"]],
                    textposition="outside",
                    hovertemplate="<b>%{x}</b><br>Volatility: %{y:.4f}<extra></extra>",
                ))
                fig_vol.update_layout(
                    **fig_layout(400), title="Annualised Volatility (σ × √252)",
                    yaxis_title="Volatility", xaxis_tickangle=-35,
                )
                st.plotly_chart(fig_vol, use_container_width=True)

        with c2:
            section("Risk vs Return — Filtered Period")
            rm = ins["risk_metrics"]
            if not rm.empty and not fym.empty:
                scatter_d = fym.merge(
                    rm[["ticker", "volatility"]], on="ticker", how="inner"
                )
                fig_rr = px.scatter(
                    scatter_d, x="volatility", y="yearly_return",
                    color="sector", text="ticker",
                    color_discrete_sequence=px.colors.qualitative.Safe,
                    labels={"volatility": "Volatility", "yearly_return": "Return (%)"},
                )
                fig_rr.update_traces(
                    textposition="top center", textfont_size=8, marker_size=9,
                )
                fig_rr.add_hline(y=0, line_dash="dot", line_color="#2a3a5e")
                fig_rr.update_layout(
                    **fig_layout(400), title="Risk vs Return",
                    legend=dict(font=dict(size=9)),
                )
                st.plotly_chart(fig_rr, use_container_width=True)

        section("Full Risk Metrics — Filtered Period")
        if not rm.empty:
            rm_disp = (
                rm[["ticker", "sector", "volatility", "max_drawdown",
                     "sharpe_ratio", "sortino_ratio", "var_95"]]
                .reset_index(drop=True).copy()
            )
            rm_disp.columns = ["Ticker", "Sector", "Volatility", "Max Drawdown",
                                "Sharpe", "Sortino", "VaR 95%"]
            rm_disp = rm_disp.round(4)
            st.dataframe(
                rm_disp.style
                   .background_gradient(subset=["Volatility"],   cmap="YlOrRd")
                   .background_gradient(subset=["Sharpe"],       cmap="RdYlGn")
                   .background_gradient(subset=["Max Drawdown"], cmap="Reds")
                   .format({c: "{:.4f}" for c in
                             ["Volatility", "Max Drawdown", "Sharpe", "Sortino", "VaR 95%"]}),
                use_container_width=True, height=400,
            )

        section("Stock Correlation Heatmap — Filtered Period")
        try:
            pivot   = fdf.pivot_table(index="date", columns="ticker",
                                      values="close", aggfunc="first")
            ret_mat = pivot.ffill().pct_change().dropna(how="all")
            corr    = ret_mat.corr()
            if not corr.empty:
                fig_heat = px.imshow(
                    corr.round(2),
                    color_continuous_scale="RdBu", zmin=-1, zmax=1,
                    text_auto=True, aspect="auto",
                )
                fig_heat.update_traces(
                    textfont_size=7,
                    hovertemplate="<b>%{x}</b> vs <b>%{y}</b><br>Corr: %{z:.3f}<extra></extra>",
                )
                fig_heat.update_layout(
                    **fig_layout(720),
                    title=f"Correlation Matrix ({corr.shape[0]} stocks · filtered period)",
                    xaxis_tickangle=-45,
                    coloraxis_colorbar=dict(title="Corr"),
                )
                st.plotly_chart(fig_heat, use_container_width=True)
        except Exception as ex:
            st.warning(f"Could not build heatmap: {ex}")

    # ══════════════════════════════════════════════════════════════════════
    # TAB 4 — MONTHLY TRENDS  (all from filtered ins)
    # ══════════════════════════════════════════════════════════════════════
    with tab4:
        mp = ins.get("monthly_performance", {})
        if not mp:
            st.info("No monthly data for selected filters.")
        else:
            months_sorted = sorted(mp.keys())

            section("Average Market Return — Month by Month (Filtered)")
            msum = pd.DataFrame([
                {"Month": m, "Avg Return (%)": mp[m]["avg_return"],
                 "Stocks": mp[m]["total_stocks"]}
                for m in months_sorted
            ])
            bar_mc = [CLR_POS if v >= 0 else CLR_NEG for v in msum["Avg Return (%)"]]
            fig_mb = go.Figure()
            fig_mb.add_trace(go.Bar(
                x=msum["Month"], y=msum["Avg Return (%)"],
                marker_color=bar_mc,
                text=[f"{v:.1f}%" for v in msum["Avg Return (%)"]],
                textposition="outside", name="Avg Return",
                hovertemplate="<b>%{x}</b><br>Avg Return: %{y:.2f}%<extra></extra>",
            ))
            fig_mb.add_trace(go.Scatter(
                x=msum["Month"], y=msum["Avg Return (%)"],
                mode="lines+markers",
                line=dict(color=CLR_BLUE, width=2.5),
                marker=dict(size=7, color=CLR_BLUE), name="Trend",
            ))
            fig_mb.add_hline(y=0, line_dash="dot", line_color="#2a3a5e")
            fig_mb.update_layout(
                **fig_layout(420), title="Monthly Average Return (%)",
                xaxis_tickangle=-35, hovermode="x unified",
                legend=dict(orientation="h", y=1.06, bgcolor="rgba(0,0,0,0)"),
            )
            st.plotly_chart(fig_mb, use_container_width=True)

            section("Monthly Returns Heatmap — Filtered Stocks × Months")
            tmp2 = fdf.copy()
            tmp2["ym"] = tmp2["date"].dt.to_period("M").astype(str)
            heat_rows = []
            for (tkr, ym), grp in tmp2.sort_values("date").groupby(["ticker", "ym"], sort=True):
                if len(grp) < 2:
                    continue
                ret = (grp["close"].iloc[-1] - grp["close"].iloc[0]) / grp["close"].iloc[0] * 100
                heat_rows.append({"ticker": tkr, "ym": ym, "ret": ret})
            if heat_rows:
                hp = pd.DataFrame(heat_rows).pivot(index="ticker", columns="ym", values="ret")
                hp["_total"] = hp.sum(axis=1, skipna=True)
                hp = hp.sort_values("_total", ascending=False).drop(columns="_total")
                fig_mheat = px.imshow(
                    hp.round(1), color_continuous_scale="RdYlGn",
                    zmin=-15, zmax=15, text_auto=True, aspect="auto",
                    labels=dict(color="Return (%)"),
                )
                fig_mheat.update_traces(
                    textfont_size=8,
                    hovertemplate="<b>%{y}</b> · %{x}<br>Return: %{z:.1f}%<extra></extra>",
                )
                fig_mheat.update_layout(
                    **fig_layout(max(600, len(hp) * 18)),
                    title="Monthly Returns Heatmap (%)",
                    xaxis_tickangle=-35,
                    coloraxis_colorbar=dict(title="Return %"),
                )
                st.plotly_chart(fig_mheat, use_container_width=True)

            section("Top 5 Gainers & Losers — Select Month")
            sel_month  = st.select_slider("Month", options=months_sorted,
                                          value=months_sorted[-1])
            payload    = mp.get(sel_month, {})
            gainers_df = pd.DataFrame(payload.get("top_gainers", []))
            losers_df  = pd.DataFrame(payload.get("top_losers",  []))
            c1, c2     = st.columns(2)
            with c1:
                if not gainers_df.empty:
                    gdf = gainers_df.sort_values("monthly_return", ascending=False)
                    fig_mg = go.Figure(go.Bar(
                        x=gdf["ticker"], y=gdf["monthly_return"],
                        marker_color=CLR_POS,
                        text=[f"{v:.1f}%" for v in gdf["monthly_return"]],
                        textposition="outside",
                        hovertemplate="<b>%{x}</b><br>Return: %{y:.2f}%<extra></extra>",
                    ))
                    fig_mg.update_layout(
                        **fig_layout(360), title=f"🟢 Top 5 Gainers — {sel_month}",
                        yaxis_title="Monthly Return (%)",
                    )
                    st.plotly_chart(fig_mg, use_container_width=True)
            with c2:
                if not losers_df.empty:
                    ldf = losers_df.sort_values("monthly_return", ascending=True)
                    fig_ml = go.Figure(go.Bar(
                        x=ldf["ticker"], y=ldf["monthly_return"],
                        marker_color=CLR_NEG,
                        text=[f"{v:.1f}%" for v in ldf["monthly_return"]],
                        textposition="outside",
                        hovertemplate="<b>%{x}</b><br>Return: %{y:.2f}%<extra></extra>",
                    ))
                    fig_ml.update_layout(
                        **fig_layout(360), title=f"🔴 Top 5 Losers — {sel_month}",
                        yaxis_title="Monthly Return (%)",
                    )
                    st.plotly_chart(fig_ml, use_container_width=True)

    # ══════════════════════════════════════════════════════════════════════
    # TAB 5 — STOCK DEEP-DIVE  (always from fdf for the selected stock)
    # ══════════════════════════════════════════════════════════════════════
    with tab5:
        if sel_stock == "— None —":
            st.info("👈 Select a stock from the sidebar to begin the deep-dive analysis.")
        else:
            sd = fdf[fdf["ticker"] == sel_stock].sort_values("date").copy()
            if sd.empty:
                st.warning(f"No data for **{sel_stock}** in the selected date range.")
            else:
                sd["dr"]   = sd["close"].pct_change()
                sd["cr"]   = (1 + sd["dr"]).cumprod() - 1
                first_px   = sd["close"].iloc[0]
                last_px    = sd["close"].iloc[-1]
                ret_pct    = (last_px - first_px) / first_px * 100
                vol        = sd["dr"].std() * np.sqrt(252) if sd["dr"].std() > 0 else 0
                sharpe     = (sd["dr"].mean() * 252 - 0.05) / vol if vol > 0 else 0
                sector_lbl = sd["sector"].iloc[0] if "sector" in sd.columns else "—"

                ret_kind = "green" if ret_pct >= 0 else "red"
                ret_sign = "▲" if ret_pct >= 0 else "▼"
                kpi_html  = '<div class="kpi-row">'
                kpi_html += kpi_card("Last Close",    f"₹{last_px:,.2f}",
                                     sd["date"].iloc[-1].strftime("%d %b %Y"), "blue")
                kpi_html += kpi_card("Period Return", f"{ret_sign} {abs(ret_pct):.2f}%",
                                     f"from ₹{first_px:,.2f}", ret_kind)
                kpi_html += kpi_card("Ann. Vol",      f"{vol:.3f}", "σ × √252", "amber")
                kpi_html += kpi_card("Sharpe Ratio",  f"{sharpe:.2f}", "Risk-free 5%", "blue")
                kpi_html += kpi_card("Period High",   f"₹{sd['high'].max():,.2f}", "", "green")
                kpi_html += kpi_card("Period Low",    f"₹{sd['low'].min():,.2f}",  "", "red")
                kpi_html += "</div>"
                st.markdown(kpi_html, unsafe_allow_html=True)

                section(f"{sel_stock} ({sector_lbl}) — Candlestick · MAs · Volume · RSI")
                fig_candle = make_subplots(
                    rows=3, cols=1, shared_xaxes=True,
                    row_heights=[0.58, 0.22, 0.20], vertical_spacing=0.03,
                    subplot_titles=("Candlestick + Moving Averages", "Volume", "RSI (14)"),
                )
                fig_candle.add_trace(
                    go.Candlestick(
                        x=sd["date"], open=sd["open"], high=sd["high"],
                        low=sd["low"], close=sd["close"], name="OHLC",
                        increasing_line_color=CLR_POS, decreasing_line_color=CLR_NEG,
                        increasing_fillcolor=CLR_POS,  decreasing_fillcolor=CLR_NEG,
                    ), row=1, col=1,
                )
                for ma_col, ma_color, ma_label in [
                    ("ma_5",  "#ffd700", "MA 5"),
                    ("ma_20", CLR_BLUE,  "MA 20"),
                    ("ma_50", CLR_AMBER, "MA 50"),
                ]:
                    if ma_col in sd.columns:
                        fig_candle.add_trace(
                            go.Scatter(x=sd["date"], y=sd[ma_col], mode="lines",
                                       name=ma_label, line=dict(color=ma_color, width=1.5)),
                            row=1, col=1,
                        )
                v_colors = [CLR_POS if c >= o else CLR_NEG
                            for c, o in zip(sd["close"], sd["open"])]
                fig_candle.add_trace(
                    go.Bar(x=sd["date"], y=sd["volume"], marker_color=v_colors,
                           name="Volume", showlegend=False),
                    row=2, col=1,
                )
                if "rsi" in sd.columns:
                    fig_candle.add_trace(
                        go.Scatter(x=sd["date"], y=sd["rsi"], mode="lines",
                                   name="RSI (14)", line=dict(color="#b388ff", width=1.8)),
                        row=3, col=1,
                    )
                    fig_candle.add_hline(y=70, line_dash="dot", line_color=CLR_NEG,
                                         line_width=1, row=3, col=1)
                    fig_candle.add_hline(y=30, line_dash="dot", line_color=CLR_POS,
                                         line_width=1, row=3, col=1)
                    fig_candle.add_hrect(y0=70, y1=100, fillcolor=CLR_NEG,
                                         opacity=0.05, line_width=0, row=3, col=1)
                    fig_candle.add_hrect(y0=0,  y1=30,  fillcolor=CLR_POS,
                                         opacity=0.05, line_width=0, row=3, col=1)
                fig_candle.update_layout(
                    **fig_layout(800),
                    title=f"{sel_stock} — Price & Technical Indicators (Filtered Period)",
                    hovermode="x unified", xaxis_rangeslider_visible=False,
                    legend=dict(orientation="h", y=1.04, bgcolor="rgba(0,0,0,0)"),
                )
                fig_candle.update_yaxes(title_text="Price (₹)", row=1, col=1)
                fig_candle.update_yaxes(title_text="Volume",    row=2, col=1)
                fig_candle.update_yaxes(title_text="RSI", row=3, col=1, range=[0, 100])
                st.plotly_chart(fig_candle, use_container_width=True)

                section("Cumulative Return — Filtered Period")
                fill_col = ("rgba(0,212,170,0.10)" if ret_pct >= 0
                            else "rgba(255,75,75,0.10)")
                line_col = CLR_POS if ret_pct >= 0 else CLR_NEG
                fig_cr   = go.Figure(go.Scatter(
                    x=sd["date"], y=sd["cr"] * 100,
                    mode="lines", name="Cumulative Return",
                    line=dict(color=line_col, width=2.5),
                    fill="tozeroy", fillcolor=fill_col,
                    hovertemplate="%{x|%d %b %Y}<br>Cum. Return: %{y:.2f}%<extra></extra>",
                ))
                fig_cr.add_hline(y=0, line_dash="dot", line_color="#2a3a5e")
                fig_cr.update_layout(
                    **fig_layout(320), title="Cumulative Return (%)",
                    yaxis_title="Return (%)",
                )
                st.plotly_chart(fig_cr, use_container_width=True)

                if "bb_upper" in sd.columns and "bb_lower" in sd.columns:
                    section("Bollinger Bands (20, 2σ) — Filtered Period")
                    fig_bb = go.Figure()
                    fig_bb.add_trace(go.Scatter(
                        x=sd["date"], y=sd["bb_upper"], mode="lines",
                        name="Upper", line=dict(color=CLR_BLUE, width=1, dash="dot"),
                    ))
                    fig_bb.add_trace(go.Scatter(
                        x=sd["date"], y=sd["bb_lower"], mode="lines",
                        name="Lower", line=dict(color=CLR_BLUE, width=1, dash="dot"),
                        fill="tonexty", fillcolor="rgba(79,142,247,0.07)",
                    ))
                    fig_bb.add_trace(go.Scatter(
                        x=sd["date"], y=sd["close"], mode="lines",
                        name="Close", line=dict(color="#e8ecf4", width=1.6),
                    ))
                    if "bb_middle" in sd.columns:
                        fig_bb.add_trace(go.Scatter(
                            x=sd["date"], y=sd["bb_middle"], mode="lines",
                            name="MA 20", line=dict(color=CLR_AMBER, width=1, dash="dash"),
                        ))
                    fig_bb.update_layout(
                        **fig_layout(380), title="Bollinger Bands (20, 2σ)",
                        yaxis_title="Price (₹)", hovermode="x unified",
                        legend=dict(orientation="h", y=1.06, bgcolor="rgba(0,0,0,0)"),
                    )
                    st.plotly_chart(fig_bb, use_container_width=True)

                section("Descriptive Statistics — Filtered Period")
                c1, c2 = st.columns(2)
                with c1:
                    st.caption("Close Price (₹)")
                    st.dataframe(sd["close"].describe().rename("Value").to_frame().round(2),
                                 use_container_width=True)
                with c2:
                    st.caption("Volume")
                    st.dataframe(sd["volume"].describe().rename("Value").to_frame().round(0),
                                 use_container_width=True)

    # ══════════════════════════════════════════════════════════════════════
    # TAB 6 — POWER BI
    # ══════════════════════════════════════════════════════════════════════
    with tab6:
        section("Power BI Integration")
        st.markdown(
            "Use **Export for Power BI** in the sidebar to refresh CSVs in `powerbi_data/`.  \n"
            "Connect Power BI Desktop to that folder, or paste a **Publish-to-web** embed URL below."
        )
        pb_dir = "powerbi_data"
        if os.path.isdir(pb_dir):
            rows = [{"File": f, "Size": f"{os.path.getsize(os.path.join(pb_dir, f))/1024:.1f} KB"}
                    for f in sorted(os.listdir(pb_dir))]
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
        pbi_url = st.text_input("Power BI Embed URL")
        if pbi_url:
            st.components.v1.iframe(src=pbi_url, height=700, scrolling=True)

    st.markdown("""
    <div style="text-align:center;color:#2a3a5e;padding:1.5rem 0 0.5rem;font-size:0.78rem;">
      Nifty 50 Stock Analysis Dashboard &nbsp;·&nbsp; Streamlit + Plotly
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
