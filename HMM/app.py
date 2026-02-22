"""
app.py  –  Regime-Based BTC Trading Dashboard
──────────────────────────────────────────────
Run with:
    streamlit run app.py
"""

import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from data_loader import load_btc_data, compute_features
from backtester  import (
    compute_indicators,
    HMMRegimeDetector,
    run_backtest,
    get_current_conditions,
)


# ─────────────────────────────────────────────────────────────────────────────
# Page configuration
# ─────────────────────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="Regime Trading Bot · BTC-USD",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────────────────────
# Custom CSS (dark theme polish)
# ─────────────────────────────────────────────────────────────────────────────

st.markdown("""
<style>
  [data-testid="stMetricValue"]  { font-size: 1.55rem !important; font-weight: 800; }
  [data-testid="stMetricLabel"]  { font-size: 0.78rem !important; color: #999;      }
  [data-testid="stMetricDelta"]  { font-size: 0.80rem !important;                   }
  .stat-card {
      background: #111128;
      border: 1px solid #252545;
      border-radius: 14px;
      padding: 18px 22px;
      text-align: center;
      margin-bottom: 4px;
  }
  .stat-label { font-size: 0.76rem; color: #777; margin-bottom: 6px; letter-spacing: .06em; text-transform: uppercase; }
  .stat-value { font-size: 2rem;   font-weight: 900; line-height: 1.15; }
  .cond-row   { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 8px; }
  .cond-pill  {
      padding: 4px 12px;
      border-radius: 20px;
      font-size: 0.78rem;
      font-weight: 600;
  }
  .pill-pass { background: rgba(0,255,136,.15); color: #00ff88; border: 1px solid #00ff8840; }
  .pill-fail { background: rgba(255,60,60,.12);  color: #ff5555; border: 1px solid #ff555540; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# Colour maps
# ─────────────────────────────────────────────────────────────────────────────

REGIME_FILL = {
    "Bull Run"  : "rgba(0,220,100,0.14)",
    "Bullish"   : "rgba(0,200,80,0.07)",
    "Neutral"   : "rgba(180,180,180,0.04)",
    "Bearish"   : "rgba(255,80,80,0.09)",
    "Bear Crash": "rgba(255,40,40,0.22)",
}
REGIME_COLOR = {
    "Bull Run"  : "#00ff88",
    "Bullish"   : "#55e89a",
    "Neutral"   : "#aaaaaa",
    "Bearish"   : "#ff9999",
    "Bear Crash": "#ff3333",
}


# ─────────────────────────────────────────────────────────────────────────────
# Data pipeline (cached 1 hour)
# ─────────────────────────────────────────────────────────────────────────────

@st.cache_data(ttl=3600, show_spinner=False)
def build_pipeline():
    df_raw  = load_btc_data(interval="1h")
    df_feat = compute_features(df_raw)
    df_ind  = compute_indicators(df_feat)

    detector = HMMRegimeDetector(n_components=7, n_iter=500)
    detector.fit(df_ind)

    results, trades, metrics = run_backtest(df_ind, detector)
    return results, trades, metrics, detector


# ─────────────────────────────────────────────────────────────────────────────
# Chart builders
# ─────────────────────────────────────────────────────────────────────────────

def _regime_vrects(fig, df, row=1, col=1):
    """Shade candlestick background by HMM regime."""
    labels       = df["regime_label"]
    change_mask  = labels.ne(labels.shift())
    starts       = df.index[change_mask].tolist() + [df.index[-1]]

    for i in range(len(starts) - 1):
        x0    = starts[i]
        x1    = starts[i + 1]
        label = labels.loc[x0]
        fill  = REGIME_FILL.get(label, REGIME_FILL["Neutral"])
        fig.add_vrect(x0=x0, x1=x1, fillcolor=fill, line_width=0,
                      row=row, col=col)


def build_price_chart(df: pd.DataFrame, trades: list) -> go.Figure:
    fig = make_subplots(
        rows=2, cols=1,
        shared_xaxes=True,
        row_heights=[0.72, 0.28],
        vertical_spacing=0.03,
    )

    # Candlestick
    fig.add_trace(go.Candlestick(
        x=df.index,
        open=df["Open"], high=df["High"],
        low=df["Low"],   close=df["Close"],
        increasing_line_color="#26a65b",
        decreasing_line_color="#e74c3c",
        name="BTC-USD",
        line=dict(width=1),
    ), row=1, col=1)

    # Regime background shading
    _regime_vrects(fig, df, row=1, col=1)

    # EMA overlays
    fig.add_trace(go.Scatter(
        x=df.index, y=df["ema50"],
        mode="lines",
        line=dict(color="#f39c12", width=1.2, dash="dot"),
        name="EMA 50",
    ), row=1, col=1)

    fig.add_trace(go.Scatter(
        x=df.index, y=df["ema200"],
        mode="lines",
        line=dict(color="#9b59b6", width=1.2, dash="dot"),
        name="EMA 200",
    ), row=1, col=1)

    # Trade entry / exit markers
    for trade in trades:
        # Entry ▲
        fig.add_trace(go.Scatter(
            x=[trade["entry_time"]], y=[trade["entry_price"]],
            mode="markers",
            marker=dict(symbol="triangle-up", size=11, color="#00ffaa",
                        line=dict(color="#ffffff", width=1)),
            name="Entry", showlegend=False,
            hovertemplate=(
                "<b>ENTRY</b><br>"
                f"Price: ${trade['entry_price']:,.0f}<br>"
                f"Time: {trade['entry_time']}<extra></extra>"
            ),
        ), row=1, col=1)

        # Exit ▼
        ex_col = "#00cc66" if trade["result"] == "Win" else "#ff4444"
        fig.add_trace(go.Scatter(
            x=[trade["exit_time"]], y=[trade["exit_price"]],
            mode="markers",
            marker=dict(symbol="triangle-down", size=11, color=ex_col,
                        line=dict(color="#ffffff", width=1)),
            name="Exit", showlegend=False,
            hovertemplate=(
                f"<b>EXIT ({trade['result']})</b><br>"
                f"Price: ${trade['exit_price']:,.0f}<br>"
                f"PnL: {trade['pnl_pct']:+.2f}%<extra></extra>"
            ),
        ), row=1, col=1)

    # Volume bars
    bar_colors = [
        "#26a65b" if c >= o else "#e74c3c"
        for c, o in zip(df["Close"], df["Open"])
    ]
    fig.add_trace(go.Bar(
        x=df.index, y=df["Volume"],
        marker_color=bar_colors, opacity=0.55,
        name="Volume",
    ), row=2, col=1)

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0d0d1a",
        plot_bgcolor="#0d0d1a",
        height=700,
        xaxis_rangeslider_visible=False,
        legend=dict(
            orientation="h", x=0.01, y=1.01,
            bgcolor="rgba(0,0,0,0)", font_size=11,
        ),
        margin=dict(l=8, r=8, t=10, b=8),
    )
    fig.update_xaxes(gridcolor="#1a1a2e", gridwidth=0.4)
    fig.update_yaxes(gridcolor="#1a1a2e", gridwidth=0.4)
    fig.update_yaxes(title_text="Price (USD)", row=1, col=1)
    fig.update_yaxes(title_text="Volume",      row=2, col=1)
    return fig


def build_portfolio_chart(results: pd.DataFrame, initial: float) -> go.Figure:
    bh = (results["Close"] / results["Close"].iloc[0]) * initial

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=results.index, y=results["portfolio_value"],
        mode="lines", name="Strategy (2.5× lev.)",
        line=dict(color="#00ffaa", width=2.2),
        fill="tozeroy", fillcolor="rgba(0,255,170,0.07)",
    ))
    fig.add_trace(go.Scatter(
        x=results.index, y=bh,
        mode="lines", name="Buy & Hold",
        line=dict(color="#9b9bff", width=1.5, dash="dot"),
    ))

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0d0d1a", plot_bgcolor="#0d0d1a",
        height=300,
        title=dict(text="Portfolio Value vs. Buy & Hold", font_size=14),
        yaxis_title="Value (USD)",
        legend=dict(orientation="h", x=0, y=1.05, bgcolor="rgba(0,0,0,0)"),
        margin=dict(l=8, r=8, t=44, b=8),
    )
    fig.update_xaxes(gridcolor="#1a1a2e")
    fig.update_yaxes(gridcolor="#1a1a2e")
    return fig


def build_regime_pie(results: pd.DataFrame) -> go.Figure:
    rc = results["regime_label"].value_counts()
    fig = go.Figure(go.Pie(
        labels=rc.index,
        values=rc.values,
        hole=0.45,
        marker_colors=[REGIME_COLOR.get(l, "#888") for l in rc.index],
        textinfo="label+percent",
        textfont_size=12,
    ))
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0d0d1a",
        height=320, showlegend=False,
        title=dict(text="HMM Regime Distribution", font_size=13),
        margin=dict(l=8, r=8, t=44, b=8),
    )
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# Stat card helper
# ─────────────────────────────────────────────────────────────────────────────

def stat_card(col, label: str, value: str, color: str = "#ffffff"):
    col.markdown(
        f"""<div class="stat-card">
          <div class="stat-label">{label}</div>
          <div class="stat-value" style="color:{color}">{value}</div>
        </div>""",
        unsafe_allow_html=True,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    # ── Header ────────────────────────────────────────────────────────────────
    st.title("📈 Regime-Based BTC Trading Bot")
    st.caption(
        "GaussianHMM · 7 latent states · 8-factor voting · "
        "2.5× leverage · 48-h cooldown · $10 000 start capital"
    )

    # ── Sidebar ───────────────────────────────────────────────────────────────
    with st.sidebar:
        st.header("Strategy Config")
        st.markdown("""
| Parameter     | Value       |
|---------------|-------------|
| Asset         | BTC-USD     |
| Interval      | 1 h         |
| History       | 730 days    |
| HMM states    | 7           |
| Min vote score| 7 / 8       |
| Leverage      | 2.5×        |
| Cooldown      | 48 h        |
| Capital       | $10 000     |
""")
        st.markdown("**Entry:** Bull Run regime + ≥ 7 / 8 signals  \n"
                    "**Exit:** Regime flips to Bear Crash")
        st.markdown("---")
        timeframe = st.selectbox(
            "Chart Window",
            ["All Data", "Last 180 Days", "Last 90 Days", "Last 30 Days"],
            index=1,
        )
        if st.button("↺  Refresh Data", use_container_width=True, type="primary"):
            st.cache_data.clear()
            st.rerun()

    # ── Load / train / backtest ────────────────────────────────────────────────
    with st.spinner("Fetching data · Training HMM · Running backtest …"):
        try:
            results, trades, metrics, detector = build_pipeline()
        except Exception as exc:
            st.error(f"Pipeline error: {exc}")
            return

    # ── Filter chart window ────────────────────────────────────────────────────
    days_map = {"Last 180 Days": 180, "Last 90 Days": 90, "Last 30 Days": 30}
    if timeframe in days_map:
        cutoff       = results.index[-1] - pd.Timedelta(days=days_map[timeframe])
        chart_df     = results[results.index >= cutoff]
        chart_trades = [t for t in trades if t["entry_time"] >= cutoff]
    else:
        chart_df, chart_trades = results.copy(), trades

    # ── Current status ────────────────────────────────────────────────────────
    last       = results.iloc[-1]
    cur_state  = int(last["regime"])
    cur_label  = str(last["regime_label"])
    cur_votes  = int(last["votes"])
    cur_price  = float(last["Close"])
    cur_conds  = get_current_conditions(last)

    is_long    = detector.is_bullish(cur_state) and cur_votes >= 7
    sig_text   = "LONG" if is_long else "CASH"
    sig_color  = "#00ff88" if is_long else "#ffaa00"
    reg_color  = REGIME_COLOR.get(cur_label, "#aaaaaa")

    st.subheader("Current Market Status")
    c1, c2, c3, c4 = st.columns(4)
    stat_card(c1, "Signal",       sig_text,             sig_color)
    stat_card(c2, "HMM Regime",   cur_label,            reg_color)
    stat_card(c3, "Vote Score",   f"{cur_votes} / 8",   "#88aaff")
    stat_card(c4, "BTC Price",    f"${cur_price:,.0f}",  "#ffffff")

    # Condition pills
    st.markdown("")
    with st.expander("Signal Conditions Breakdown", expanded=True):
        pills = "".join(
            f'<span class="cond-pill {"pill-pass" if met else "pill-fail"}">'
            f'{"✓" if met else "✗"} {cond}</span>'
            for cond, met in cur_conds.items()
        )
        st.markdown(f'<div class="cond-row">{pills}</div>', unsafe_allow_html=True)

    st.markdown("---")

    # ── Price chart ───────────────────────────────────────────────────────────
    st.subheader("BTC-USD · Hourly Candlestick with Regime Background")

    legend_html = " &nbsp; ".join(
        f'<span style="color:{v}; font-size:13px">■ {k}</span>'
        for k, v in REGIME_COLOR.items()
    )
    st.markdown(legend_html + "  &nbsp; · &nbsp; "
                "<span style='color:#00ffaa; font-size:13px'>▲ Entry</span> &nbsp; "
                "<span style='color:#ff4444; font-size:13px'>▼ Exit (Loss)</span> &nbsp; "
                "<span style='color:#00cc66; font-size:13px'>▼ Exit (Win)</span>",
                unsafe_allow_html=True)

    st.plotly_chart(
        build_price_chart(chart_df, chart_trades),
        use_container_width=True,
    )
    st.markdown("---")

    # ── Performance metrics ───────────────────────────────────────────────────
    st.subheader("Performance Metrics")

    tot_ret  = metrics["total_return"]
    bh_ret   = metrics["bh_return"]
    alpha    = metrics["alpha"]
    win_rate = metrics["win_rate"]
    max_dd   = metrics["max_drawdown"]
    n_trades = metrics["n_trades"]
    n_wins   = metrics["n_wins"]
    final_cap= metrics["final_capital"]
    init_cap = metrics["initial_capital"]

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Total Return",   f"{tot_ret:+.1f}%",   delta=f"Alpha {alpha:+.1f}%")
    m2.metric("Buy & Hold",     f"{bh_ret:+.1f}%")
    m3.metric("Win Rate",       f"{win_rate:.1f}%",   delta=f"{n_trades} trades total")
    m4.metric("Max Drawdown",   f"{max_dd:.1f}%")

    m5, m6, m7, m8 = st.columns(4)
    m5.metric("Final Capital",  f"${final_cap:,.0f}", delta=f"${final_cap - init_cap:+,.0f}")
    m6.metric("Wins / Losses",  f"{n_wins} / {n_trades - n_wins}")
    m7.metric("Leverage",       f"{metrics['leverage']}×")
    m8.metric("Alpha vs B&H",   f"{alpha:+.1f}%")

    st.plotly_chart(
        build_portfolio_chart(results, init_cap),
        use_container_width=True,
    )
    st.markdown("---")

    # ── Regime pie + Trade log ────────────────────────────────────────────────
    pie_col, log_col = st.columns([1, 2])

    with pie_col:
        st.plotly_chart(build_regime_pie(results), use_container_width=True)

        # State mean return table
        st.markdown("**State Mean Returns**")
        state_rows = [
            {
                "Label" : detector.state_labels[s],
                "Mean Return": f"{v*100:+.4f}%",
                "State": s,
            }
            for s, v in sorted(
                detector.state_mean_returns.items(),
                key=lambda kv: kv[1], reverse=True
            )
        ]
        st.dataframe(pd.DataFrame(state_rows), use_container_width=True, hide_index=True)

    with log_col:
        st.subheader("Trade Log")
        if trades:
            tdf = pd.DataFrame(trades)
            tdf["entry_time"]  = pd.to_datetime(tdf["entry_time"]).dt.strftime("%Y-%m-%d %H:%M")
            tdf["exit_time"]   = pd.to_datetime(tdf["exit_time"]).dt.strftime("%Y-%m-%d %H:%M")
            tdf["entry_price"] = tdf["entry_price"].map("${:,.0f}".format)
            tdf["exit_price"]  = tdf["exit_price"].map("${:,.0f}".format)
            tdf["pnl_pct"]     = tdf["pnl_pct"].map("{:+.2f}%".format)
            tdf["pnl_dollar"]  = tdf["pnl_dollar"].map("${:+,.0f}".format)
            tdf["capital_after"] = tdf["capital_after"].map("${:,.0f}".format)

            tdf = tdf.rename(columns={
                "entry_time"   : "Entry",
                "exit_time"    : "Exit",
                "entry_price"  : "In $",
                "exit_price"   : "Out $",
                "pnl_pct"      : "PnL %",
                "pnl_dollar"   : "PnL $",
                "capital_after": "Capital",
                "exit_reason"  : "Reason",
                "result"       : "W / L",
            })

            st.dataframe(
                tdf[["Entry","Exit","In $","Out $","PnL %","PnL $","Capital","Reason","W / L"]],
                use_container_width=True,
                height=380,
            )
        else:
            st.info("No trades were executed.")

    st.markdown("---")
    st.caption(
        "Built with Streamlit · Plotly · yfinance · hmmlearn  |  "
        "For educational purposes only – not financial advice."
    )


if __name__ == "__main__":
    main()
