"""
SPX Market Sentiment Dashboard
Run: streamlit run sentiment_dashboard/app.py
"""

import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from datetime import datetime, timezone, timedelta

from pipeline       import run_pipeline
from finbert_scorer import (
    load_finbert, score_articles_batch, aggregate_scores,
    apply_signal_gate, compute_theme_breakdown,
)
from fear_greed     import compute_fear_greed, fetch_market_data
from geo_analyzer   import analyze_geopolitical_events, count_total_geopolitical
from relevancy      import compute_relevancy_score, ranked_by_recency, ranked_by_relevancy
from chart           import fetch_spx_data, compute_indicators, compute_probabilities, build_chart
from combined_signal     import compute_combined_signal
from economic_calendar  import build_calendar, IMPACT_META

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="SPX Sentiment",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown("""
<style>
  section.main > div { padding-top: 1rem; }
  .metric-card { border-radius: 10px; padding: 16px 20px; margin-bottom: 8px; }
  .bullish-card { background: rgba(0,212,170,0.12); border-left: 4px solid #00d4aa; }
  .bearish-card { background: rgba(255,68,68,0.12);  border-left: 4px solid #ff4444; }
  .neutral-card { background: rgba(180,180,180,0.1); border-left: 4px solid #888; }
  .art-pos { border-left: 3px solid #00d4aa; padding: 10px 14px; margin: 4px 0;
             background: rgba(0,212,170,0.07); border-radius: 6px; }
  .art-neg { border-left: 3px solid #ff4444; padding: 10px 14px; margin: 4px 0;
             background: rgba(255,68,68,0.07); border-radius: 6px; }
  .art-neu { border-left: 3px solid #aaa;    padding: 10px 14px; margin: 4px 0;
             background: rgba(180,180,180,0.07); border-radius: 6px; }
  .blackout-banner { background: rgba(255,68,68,0.2); border: 1px solid #ff4444;
                     border-radius: 8px; padding: 12px 16px; color: #ff4444;
                     font-weight: bold; margin-bottom: 12px; }
  .cleared-banner  { background: rgba(0,212,170,0.1); border: 1px solid #00d4aa;
                     border-radius: 8px; padding: 12px 16px; color: #00d4aa;
                     font-weight: bold; margin-bottom: 12px; }
</style>
""", unsafe_allow_html=True)


# ── Cached model load ──────────────────────────────────────────────────────────
@st.cache_resource(show_spinner="Loading FinBERT onto GPU (one-time, ~30s)...")
def get_finbert():
    return load_finbert()


# ── Chart helpers ──────────────────────────────────────────────────────────────
SIGNAL_CSS  = {"BULLISH": "bullish-card", "BEARISH": "bearish-card", "FLAT": "neutral-card"}
SIGNAL_ICON = {"BULLISH": "🟢", "BEARISH": "🔴", "FLAT": "⚪"}
LABEL_CSS   = {"positive": "art-pos", "negative": "art-neg", "neutral": "art-neu"}


def _fear_greed_gauge(index: float, label: str, color: str) -> go.Figure:
    fig = go.Figure(go.Indicator(
        mode  = "gauge+number",
        value = index,
        number= {"font": {"size": 42, "color": color}},
        title = {"text": f"<b>{label}</b>", "font": {"size": 16, "color": color}},
        gauge = {
            "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": "#555"},
            "bar":  {"color": color, "thickness": 0.25},
            "bgcolor": "rgba(0,0,0,0)",
            "borderwidth": 0,
            "steps": [
                {"range": [0,  20], "color": "#b71c1c"},
                {"range": [20, 40], "color": "#e65100"},
                {"range": [40, 60], "color": "#f9a825"},
                {"range": [60, 80], "color": "#2e7d32"},
                {"range": [80,100], "color": "#1b5e20"},
            ],
            "threshold": {"line": {"color": "white", "width": 3}, "value": index},
        },
    ))
    fig.update_layout(
        height=220, margin=dict(t=20, b=0, l=20, r=20),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def _h_bar(names, vals, title="", x_range=None) -> go.Figure:
    colors = ["#00d4aa" if v >= 0 else "#ff4444" for v in vals]
    fig = go.Figure(go.Bar(
        x=vals, y=names, orientation="h",
        marker_color=colors,
        text=[f"{v:+.3f}" for v in vals],
        textposition="outside",
    ))
    fig.add_vline(x=0, line_color="#888", line_width=1)
    fig.update_layout(
        height=max(200, len(names) * 38),
        margin=dict(t=10, b=10, l=0, r=70),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(range=x_range or [-1, 1], gridcolor="#333", title="Sentiment Score"),
        yaxis=dict(gridcolor="#333"),
        showlegend=False,
    )
    return fig


def _geo_bar(geo_df: pd.DataFrame) -> go.Figure:
    colors = geo_df["sentiment"].apply(
        lambda s: "#00d4aa" if s > 0.05 else ("#ff4444" if s < -0.05 else "#888")
    ).tolist()
    fig = go.Figure(go.Bar(
        x=geo_df["articles"], y=geo_df["event"], orientation="h",
        marker_color=colors, text=geo_df["articles"], textposition="outside",
        hovertemplate="<b>%{y}</b><br>Articles: %{x}<br>Sentiment: %{customdata:+.3f}<extra></extra>",
        customdata=geo_df["sentiment"],
    ))
    fig.update_layout(
        height=max(250, len(geo_df) * 38),
        margin=dict(t=10, b=10, l=0, r=50),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(gridcolor="#333", title="Article Count"),
        yaxis=dict(gridcolor="#333"),
        showlegend=False,
    )
    return fig


def _article_card(row: pd.Series, rank: int, rank_col: str):
    css    = LABEL_CSS.get(row.get("label", "neutral"), "art-neu")
    icon   = {"positive": "📈", "negative": "📉", "neutral": "➖"}.get(row.get("label", "neutral"), "➖")
    score  = row.get("raw_score", 0.0)
    conf   = row.get("confidence", 0.0)
    age_h  = row.get("age_hours", 0.0)
    pub    = row.get("published_at")
    url    = row.get("url", "")
    rel    = row.get("relevancy_score")

    pub_str  = pub.strftime("%b %d %H:%M UTC") if (hasattr(pub, "strftime") and pd.notna(pub)) else "—"
    rank_val = f"Relevancy: {rel:.3f}" if isinstance(rel, float) and rank_col == "Relevancy" else f"Age: {age_h:.1f}h ago"
    title_html = f'<a href="{url}" target="_blank" style="color:inherit;text-decoration:none;">{row["title"]}</a>' if url else row.get("title", "")

    st.markdown(
        f'<div class="{css}">'
        f'<span style="font-size:0.75rem;opacity:0.6;">#{rank} &nbsp;{row.get("source","?")} &nbsp;·&nbsp; {pub_str} &nbsp;·&nbsp; {rank_val}</span><br>'
        f'{icon} <b>{title_html}</b><br>'
        f'<span style="font-size:0.8rem;opacity:0.75;">FinBERT: <b>{row.get("label","?").upper()}</b> '
        f'(score {score:+.3f}, confidence {conf:.0%})</span>'
        f'</div>',
        unsafe_allow_html=True,
    )


# ── Main layout ────────────────────────────────────────────────────────────────
st.title("📊 S&P 500 (SPX) Dashboard")
st.caption("Sentiment · Technical Analysis · Fear/Greed · Geopolitical Risk")

# Shared header controls (above tabs — always visible)
col_btn, col_ts = st.columns([2, 3])
with col_btn:
    run_btn = st.button("🔄  Get Today's Insights", type="primary", use_container_width=True)
with col_ts:
    if "last_run" in st.session_state:
        st.info(f"Last updated: {st.session_state['last_run']}")

TAB_SENTIMENT, TAB_CHART, TAB_COMBINED, TAB_CALENDAR = st.tabs([
    "📰 Sentiment Analysis", "📈 Technical Chart", "🎯 Combined Signal", "📅 Economic Calendar"
])

# ── Run pipeline on button click ───────────────────────────────────────────────
if run_btn:
    tokenizer, model, device = get_finbert()
    with st.status("Running full pipeline...", expanded=True) as status:
        st.write("📡 Fetching news from all sources (NewsAPI, Alpha Vantage, RSS)...")
        articles_df, blackout, ff_calendar = run_pipeline(lookback_hours=24)
        if articles_df.empty:
            st.error("No articles fetched. Check your API keys in the .env file.")
            st.stop()
        st.write(f"   -> {len(articles_df)} unique articles found")

        st.write("🤖 Running FinBERT scoring (GPU batch inference)...")
        scores_df   = pd.DataFrame(score_articles_batch(articles_df["finbert_input"].tolist(), tokenizer, model, device))
        articles_df = pd.concat([articles_df.reset_index(drop=True), scores_df], axis=1)
        articles_df["combined_weight"] = articles_df["confidence"] * articles_df["recency_weight"]

        st.write("📐 Computing dual relevancy rankings...")
        articles_df = compute_relevancy_score(articles_df)

        st.write("🌍 Analysing geopolitical event frequency...")
        geo_df    = analyze_geopolitical_events(articles_df)
        geo_count = count_total_geopolitical(geo_df)

        st.write("😰 Computing Fear/Greed Index (fetching VIX + SPX price)...")
        market_data = fetch_market_data()
        agg         = aggregate_scores(articles_df)
        fg_result   = compute_fear_greed(agg["score"], geo_count, market_data)

        st.write("🏁 Applying signal gate...")
        signal_out = apply_signal_gate(agg["score"], blackout)
        signal_out.update(agg)
        theme_df   = compute_theme_breakdown(articles_df)

        st.session_state.update({
            "articles_df": articles_df, "agg": agg, "signal_out": signal_out,
            "fg_result": fg_result, "geo_df": geo_df, "theme_df": theme_df,
            "blackout": blackout, "ff_calendar": ff_calendar,
            "last_run": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        })
        status.update(label="Analysis complete!", state="complete")

# ══════════════════════════════════════════════════════════════════════════════
# TAB 1 — SENTIMENT ANALYSIS
# ══════════════════════════════════════════════════════════════════════════════
with TAB_SENTIMENT:
    if "signal_out" not in st.session_state:
        st.info("Click **Get Today's Insights** to run the full analysis pipeline.")
        st.stop()

    signal_out  = st.session_state["signal_out"]
    agg         = st.session_state["agg"]
    fg_result   = st.session_state["fg_result"]
    geo_df      = st.session_state["geo_df"]
    theme_df    = st.session_state["theme_df"]
    articles_df = st.session_state["articles_df"]
    blackout    = st.session_state["blackout"]
    ff_calendar = st.session_state["ff_calendar"]
    signal      = signal_out["signal"]

    # Blackout / cleared banner
    if blackout["blackout"]:
        events_str = "<br>".join(f"-> {e}" for e in blackout["events"])
        st.markdown(f'<div class="blackout-banner">MACRO EVENT IMMINENT — exercise caution<br>{events_str}</div>', unsafe_allow_html=True)
    else:
        st.markdown('<div class="cleared-banner">No imminent high-impact macro events — pipeline cleared</div>', unsafe_allow_html=True)

    # Row 1: Signal · Fear/Greed · Market snapshot
    c1, c2, c3 = st.columns([1.2, 1.5, 1.3])
    with c1:
        css  = SIGNAL_CSS[signal]
        icon = SIGNAL_ICON[signal]
        st.markdown(
            f'<div class="metric-card {css}">'
            f'<span style="font-size:0.8rem;opacity:0.7;">FINBERT SIGNAL</span><br>'
            f'<span style="font-size:2.2rem;font-weight:800;">{icon} {signal}</span><br>'
            f'<span style="font-size:0.85rem;opacity:0.85;">Score: <b>{signal_out["score"]:+.4f}</b></span><br>'
            f'<span style="font-size:0.75rem;opacity:0.6;">{signal_out["reason"]}</span><br>'
            f'<span style="font-size:0.75rem;opacity:0.6;">Avg confidence: {agg["avg_confidence"]:.0%}</span>'
            f'</div>', unsafe_allow_html=True,
        )
        pos, neg, neu = agg["positive_count"], agg["negative_count"], agg["neutral_count"]
        st.markdown(
            f'<div class="metric-card neutral-card" style="margin-top:8px;">'
            f'<span style="font-size:0.75rem;opacity:0.6;">ARTICLE BREAKDOWN ({pos+neg+neu} total)</span><br>'
            f'📈 <b style="color:#00d4aa">{pos} Bullish</b> &nbsp;'
            f'📉 <b style="color:#ff4444">{neg} Bearish</b> &nbsp;'
            f'➖ <b style="color:#aaa">{neu} Neutral</b>'
            f'</div>', unsafe_allow_html=True,
        )
    with c2:
        st.markdown("**Fear / Greed Index**")
        st.plotly_chart(_fear_greed_gauge(fg_result["index"], fg_result["label"], fg_result["color"]),
                        use_container_width=True, config={"displayModeBar": False})
    with c3:
        st.markdown("**Market Snapshot**")
        spx_price = fg_result.get("spx_price")
        spx_ma50  = fg_result.get("spx_ma50")
        vix       = fg_result.get("vix")
        if spx_price:
            pct = (spx_price - spx_ma50) / spx_ma50 * 100 if spx_ma50 else 0.0
            st.metric("S&P 500 (SPX)", f"{spx_price:,.2f}", f"{pct:+.2f}% vs 50-day MA")
        else:
            st.metric("S&P 500 (SPX)", "Unavailable")
        if vix:
            vix_label = "Extreme Fear" if vix > 30 else ("Fear" if vix > 20 else ("Neutral" if vix > 15 else "Greed"))
            st.metric("VIX", f"{vix:.2f}", delta=vix_label, delta_color="inverse")
        else:
            st.metric("VIX", "Unavailable")
        st.markdown("**FG Components**")
        for name, comp in fg_result["components"].items():
            bar_pct = int(comp["value"])
            raw     = comp.get("raw", "")
            st.markdown(
                f'<span style="font-size:0.78rem;opacity:0.7;">{name}</span><br>'
                f'<div style="background:#333;border-radius:4px;height:8px;margin-bottom:4px;">'
                f'<div style="background:#888;width:{bar_pct}%;height:8px;border-radius:4px;"></div></div>'
                f'<span style="font-size:0.72rem;opacity:0.55;">{bar_pct}/100{" · " + raw if raw else ""}</span><br>',
                unsafe_allow_html=True,
            )

    st.divider()

    # Row 2: Macro themes · Source breakdown
    c_theme, c_source = st.columns([1.4, 1.0])
    with c_theme:
        st.markdown("**Macro Theme Sentiment Breakdown**")
        if not theme_df.empty:
            fig = _h_bar(theme_df["theme"].tolist(), theme_df["score"].tolist())
            fig.update_traces(
                customdata=theme_df["articles"].tolist(),
                hovertemplate="<b>%{y}</b><br>Score: %{x:+.4f}<br>Articles: %{customdata}<extra></extra>",
            )
            st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
        else:
            st.info("No theme data.")
    with c_source:
        st.markdown("**Sentiment by News Source**")
        src_scores = agg.get("source_scores", {})
        if src_scores:
            st.plotly_chart(_h_bar(list(src_scores.keys()), list(src_scores.values())),
                            use_container_width=True, config={"displayModeBar": False})
        else:
            st.info("No source data.")

    st.divider()

    # Row 3: Geopolitical frequency
    st.markdown("**Geopolitical & Macro Event Frequency** *(article count · color = sentiment direction)*")
    if not geo_df.empty:
        c_geo_chart, c_geo_table = st.columns([1.4, 1.0])
        with c_geo_chart:
            st.plotly_chart(_geo_bar(geo_df), use_container_width=True, config={"displayModeBar": False})
        with c_geo_table:
            st.dataframe(
                geo_df.rename(columns={"event":"Event","articles":"Articles","sentiment":"Sentiment","direction":"Direction"}
                             )[["Event","Articles","Sentiment","Direction"]],
                use_container_width=True, hide_index=True,
            )
    else:
        st.info("No geopolitical events detected.")

    st.divider()

    # Row 4: News articles
    st.markdown("**News Articles**")
    tab_date, tab_rel, tab_pos, tab_neg = st.tabs([
        "📅 By Date (Recency)", "⭐ By Relevancy", "📈 Bullish Only", "📉 Bearish Only",
    ])
    with tab_date:
        st.caption("Newest articles first — prioritises breaking news.")
        for i, (_, row) in enumerate(ranked_by_recency(articles_df).iterrows()):
            _article_card(row, i + 1, "Date")
    with tab_rel:
        st.caption("Ranked: source credibility · SPX keyword density · FinBERT confidence · macro theme coverage.")
        for i, (_, row) in enumerate(ranked_by_relevancy(articles_df).iterrows()):
            _article_card(row, i + 1, "Relevancy")
    with tab_pos:
        df_pos = ranked_by_relevancy(articles_df[articles_df["label"] == "positive"])
        st.caption(f"{len(df_pos)} bullish articles (ranked by relevancy)")
        if df_pos.empty:
            st.info("No bullish articles in current window.")
        for i, (_, row) in enumerate(df_pos.iterrows()):
            _article_card(row, i + 1, "Relevancy")
    with tab_neg:
        df_neg = ranked_by_relevancy(articles_df[articles_df["label"] == "negative"])
        st.caption(f"{len(df_neg)} bearish articles (ranked by relevancy)")
        if df_neg.empty:
            st.info("No bearish articles in current window.")
        for i, (_, row) in enumerate(df_neg.iterrows()):
            _article_card(row, i + 1, "Relevancy")

# ══════════════════════════════════════════════════════════════════════════════
# TAB 2 — TECHNICAL CHART
# ══════════════════════════════════════════════════════════════════════════════
with TAB_CHART:
    # ── Controls row ────────────────────────────────────────────────────────
    ctrl1, ctrl2, ctrl3, ctrl4 = st.columns([1.2, 1, 1, 1])
    with ctrl1:
        data_period = st.selectbox(
            "Data history", ["1y", "2y", "5y", "max"], index=1,
            help="How much historical data to load from Yahoo Finance",
        )
    with ctrl2:
        show_stoch = st.toggle("Stochastic RSI", value=True)
    with ctrl3:
        load_chart_btn = st.button("Load / Refresh Chart", type="primary", use_container_width=True)
    with ctrl4:
        st.markdown("")  # spacer

    # ── Load & cache chart data ─────────────────────────────────────────────
    cache_key = f"chart_{data_period}"
    if load_chart_btn or cache_key not in st.session_state:
        with st.spinner("Downloading SPX data and computing indicators..."):
            raw_df = fetch_spx_data(period=data_period)
            if raw_df.empty:
                st.error("Could not fetch SPX data. Check your internet connection.")
                st.stop()
            ind_df = compute_indicators(raw_df)
            probs  = compute_probabilities(ind_df)
            st.session_state[cache_key]      = (ind_df, probs)
            st.session_state["latest_probs"] = probs   # shared with combined tab
    else:
        ind_df, probs = st.session_state[cache_key]
        st.session_state["latest_probs"] = probs

    if ind_df.empty or not probs:
        st.warning("No chart data available.")
        st.stop()

    latest = ind_df.dropna(subset=["Close"]).iloc[-1]

    # ── Key stats bar ────────────────────────────────────────────────────────
    m1, m2, m3, m4, m5, m6 = st.columns(6)
    m1.metric("SPX Close",    f"{probs['close']:,.2f}")
    m2.metric("EMA 50",       f"{probs['ema50']:,.2f}",
              delta=f"{(probs['close']-probs['ema50'])/probs['ema50']*100:+.2f}%", delta_color="normal")
    m3.metric("EMA 200",      f"{probs['ema200']:,.2f}",
              delta=f"{probs['pct_vs_ema200']:+.2f}%", delta_color="normal")
    m4.metric("RSI (14)",     f"{probs['rsi']:.1f}",
              delta="Overbought" if probs['rsi'] > 70 else ("Oversold" if probs['rsi'] < 30 else "Neutral"),
              delta_color="inverse" if probs['rsi'] > 70 else ("off" if probs['rsi'] < 30 else "off"))
    m5.metric("52W High",     f"{probs['high_52w']:,.2f}",
              delta=f"{probs['pct_from_ath']:+.2f}% from ATH", delta_color="normal")
    m6.metric("ATR%",         f"{probs['atr_pct']:.2f}%",
              delta="Daily volatility", delta_color="off")

    # ── Cross status badge ───────────────────────────────────────────────────
    cross      = probs["cross_status"]
    cross_clr  = "#00d4aa" if "bullish" in cross.lower() or "golden" in cross.lower() else "#ff4444"
    st.markdown(
        f'<div style="border-left:3px solid {cross_clr};padding:6px 12px;'
        f'background:rgba(255,255,255,0.04);border-radius:4px;margin-bottom:8px;">'
        f'<span style="font-size:0.85rem;color:{cross_clr};font-weight:600;">MA Cross: {cross}</span>'
        f'</div>',
        unsafe_allow_html=True,
    )

    # ── Main chart ───────────────────────────────────────────────────────────
    fig = build_chart(ind_df, show_stoch=show_stoch)
    st.plotly_chart(fig, use_container_width=True, config={"scrollZoom": True, "displayModeBar": True,
                                                            "modeBarButtonsToRemove": ["select2d","lasso2d"]})

    st.divider()

    # ── Correction / Reversal probability panel ──────────────────────────────
    st.markdown("**Correction Risk vs Reversal Probability** *(indicator-derived signal strengths — not empirically calibrated)*")
    p_corr, p_rev = st.columns(2)

    def _prob_bar(label: str, score: float, factors: dict, high_color: str, low_color: str):
        clr = high_color if score >= 60 else (low_color if score <= 30 else "#fbc02d")
        st.markdown(
            f'<div style="border-left:4px solid {clr};padding:12px 16px;'
            f'background:rgba(255,255,255,0.04);border-radius:6px;">'
            f'<span style="font-size:0.8rem;opacity:0.65;">{label}</span><br>'
            f'<span style="font-size:2.4rem;font-weight:800;color:{clr};">{score:.0f}</span>'
            f'<span style="font-size:1rem;opacity:0.6;"> / 100</span><br>'
            f'<div style="background:#222;border-radius:4px;height:10px;margin:6px 0;">'
            f'<div style="background:{clr};width:{min(score,100):.0f}%;height:10px;border-radius:4px;"></div></div>'
            f'</div>',
            unsafe_allow_html=True,
        )
        st.markdown("")
        for fname, fval in factors.items():
            bar_w  = int(min(fval, 100))
            f_clr  = high_color if fval >= 60 else ("#fbc02d" if fval >= 30 else "#555")
            st.markdown(
                f'<div style="margin-bottom:5px;">'
                f'<span style="font-size:0.75rem;opacity:0.7;">{fname}</span>'
                f'<span style="float:right;font-size:0.75rem;color:{f_clr};">{fval:.0f}</span><br>'
                f'<div style="background:#222;border-radius:3px;height:6px;">'
                f'<div style="background:{f_clr};width:{bar_w}%;height:6px;border-radius:3px;"></div></div>'
                f'</div>',
                unsafe_allow_html=True,
            )

    with p_corr:
        st.markdown("**Correction Risk (downside pressure)**")
        _prob_bar("Correction Signal Strength", probs["correction_score"],
                  probs["correction_factors"], "#ff4444", "#00d4aa")

    with p_rev:
        st.markdown("**Reversal / Bounce Probability**")
        _prob_bar("Reversal Signal Strength", probs["reversal_score"],
                  probs["reversal_factors"], "#00d4aa", "#ff4444")

    # ── Interpretation guide ─────────────────────────────────────────────────
    with st.expander("How to read these scores"):
        st.markdown("""
**Correction Risk** measures how many technical indicators are in overbought / overextended territory:
- RSI > 70 (overbought)
- Price above upper Bollinger Band
- Price far above EMA 200 (mean-reversion risk)
- MACD histogram declining (momentum fading)
- Stochastic RSI > 75
- Price within 2% of 52-week high

**Reversal / Bounce Probability** measures how many indicators are in oversold / exhausted territory:
- RSI < 30 (oversold)
- Price below lower Bollinger Band
- Price below EMA 200 (historical support zone)
- MACD histogram rising from lows
- Stochastic RSI < 25
- Price within 10% of 52-week low

Both scores are **0–100** equal-weighted averages of their six factors.
A high Correction score + low Reversal score = technically extended market, watch for pullback.
A high Reversal score + low Correction score = oversold conditions, potential bounce candidate.
These are technical signals only — always combine with fundamental and news sentiment analysis.
        """)

# ══════════════════════════════════════════════════════════════════════════════
# TAB 3 — COMBINED SIGNAL
# ══════════════════════════════════════════════════════════════════════════════
with TAB_COMBINED:
    has_sentiment = "signal_out" in st.session_state
    has_chart     = "latest_probs" in st.session_state

    if not has_sentiment and not has_chart:
        st.info("Run **Get Today's Insights** (for sentiment) and load the **Technical Chart** to enable the Combined Signal.")
        st.stop()
    if not has_sentiment:
        st.warning("Sentiment data missing — click **Get Today's Insights** first.")
        st.stop()
    if not has_chart:
        st.warning("Technical data missing — open the **Technical Chart** tab and click **Load / Refresh Chart** first.")
        st.stop()

    probs_c      = st.session_state["latest_probs"]
    signal_out_c = st.session_state["signal_out"]
    agg_c        = st.session_state["agg"]
    theme_df_c   = st.session_state["theme_df"]
    geo_df_c     = st.session_state["geo_df"]
    fg_result_c  = st.session_state["fg_result"]

    cs = compute_combined_signal(probs_c, signal_out_c, agg_c, theme_df_c, geo_df_c, fg_result_c)

    bull = cs["combined_bull"]
    bear = cs["combined_bear"]
    direction  = cs["direction"]
    strength   = cs["strength"]
    confidence = cs["confidence"]

    DIR_COLOR = {"BULLISH": "#00d4aa", "BEARISH": "#ff4444", "NEUTRAL": "#fbc02d"}
    DIR_ICON  = {"BULLISH": "📈", "BEARISH": "📉", "NEUTRAL": "➖"}
    CONF_COLOR = {"High": "#00d4aa", "Medium": "#fbc02d", "Low": "#ff8c40"}
    dir_clr  = DIR_COLOR[direction]
    conf_clr = CONF_COLOR[confidence]

    # ── Hero probability display ──────────────────────────────────────────
    st.markdown(f"""
<div style="border:1px solid {dir_clr};border-radius:12px;padding:24px 28px;
            background:rgba(255,255,255,0.03);margin-bottom:16px;">
  <div style="font-size:0.8rem;opacity:0.55;letter-spacing:2px;">COMBINED SPX SIGNAL</div>
  <div style="font-size:3rem;font-weight:900;color:{dir_clr};line-height:1.1;">
    {DIR_ICON[direction]} {strength} {direction}
  </div>
  <div style="font-size:0.9rem;opacity:0.7;margin-top:4px;">
    {cs['conf_note']}
  </div>
</div>
""", unsafe_allow_html=True)

    # ── UP / DOWN probability bars ────────────────────────────────────────
    pb_up, pb_dn = st.columns(2)
    with pb_up:
        st.markdown(
            f'<div style="background:rgba(0,212,170,0.1);border-radius:8px;padding:14px 18px;">'
            f'<span style="font-size:0.8rem;opacity:0.6;">PROBABILITY UP</span><br>'
            f'<span style="font-size:2.8rem;font-weight:800;color:#00d4aa;">{bull:.1f}%</span><br>'
            f'<div style="background:#222;border-radius:4px;height:12px;margin-top:6px;">'
            f'<div style="background:#00d4aa;width:{bull:.1f}%;height:12px;border-radius:4px;"></div></div>'
            f'</div>', unsafe_allow_html=True,
        )
    with pb_dn:
        st.markdown(
            f'<div style="background:rgba(255,68,68,0.1);border-radius:8px;padding:14px 18px;">'
            f'<span style="font-size:0.8rem;opacity:0.6;">PROBABILITY DOWN</span><br>'
            f'<span style="font-size:2.8rem;font-weight:800;color:#ff4444;">{bear:.1f}%</span><br>'
            f'<div style="background:#222;border-radius:4px;height:12px;margin-top:6px;">'
            f'<div style="background:#ff4444;width:{bear:.1f}%;height:12px;border-radius:4px;"></div></div>'
            f'</div>', unsafe_allow_html=True,
        )

    st.markdown("")

    # ── Component breakdown ───────────────────────────────────────────────
    st.markdown("**Signal Component Breakdown**")
    comp_cols = st.columns(3)
    components = [
        ("Technical (45%)", cs["tech_score"], 0.45),
        ("Sentiment (40%)", cs["sent_score"], 0.40),
        ("Fear/Greed (15%)", cs["fg_score"],  0.15),
    ]
    for col, (label, score, weight) in zip(comp_cols, components):
        c_clr = "#00d4aa" if score >= 55 else ("#ff4444" if score <= 45 else "#fbc02d")
        c_dir = "BULLISH" if score >= 55 else ("BEARISH" if score <= 45 else "NEUTRAL")
        col.markdown(
            f'<div style="background:rgba(255,255,255,0.04);border-radius:8px;padding:12px 16px;">'
            f'<span style="font-size:0.78rem;opacity:0.6;">{label}</span><br>'
            f'<span style="font-size:1.8rem;font-weight:800;color:{c_clr};">{score:.1f}</span>'
            f'<span style="font-size:0.85rem;opacity:0.5;"> / 100</span><br>'
            f'<span style="font-size:0.8rem;color:{c_clr};">{c_dir}</span><br>'
            f'<div style="background:#222;border-radius:3px;height:7px;margin-top:6px;">'
            f'<div style="background:{c_clr};width:{score:.1f}%;height:7px;border-radius:3px;"></div></div>'
            f'</div>',
            unsafe_allow_html=True,
        )

    st.markdown(
        f'<div style="margin:8px 0 16px;padding:8px 14px;border-left:3px solid {conf_clr};'
        f'background:rgba(255,255,255,0.03);border-radius:4px;">'
        f'<span style="color:{conf_clr};font-weight:600;">Signal Confidence: {confidence}</span>'
        f'<span style="opacity:0.65;font-size:0.85rem;"> — {cs["conf_note"]}</span>'
        f'</div>',
        unsafe_allow_html=True,
    )

    st.divider()

    # ── Bull / Bear reasons ───────────────────────────────────────────────
    st.markdown("**Why the market may move in each direction**")
    r_bull, r_bear = st.columns(2)

    with r_bull:
        st.markdown(f'<span style="color:#00d4aa;font-weight:700;font-size:1.05rem;">📈 Bullish Factors ({len(cs["bull_reasons"])})</span>', unsafe_allow_html=True)
        if cs["bull_reasons"]:
            for reason in cs["bull_reasons"]:
                st.markdown(
                    f'<div style="border-left:3px solid #00d4aa;padding:8px 12px;margin:5px 0;'
                    f'background:rgba(0,212,170,0.06);border-radius:4px;font-size:0.88rem;">'
                    f'{reason}</div>',
                    unsafe_allow_html=True,
                )
        else:
            st.markdown('<span style="opacity:0.5;font-size:0.85rem;">No significant bullish factors detected</span>', unsafe_allow_html=True)

    with r_bear:
        st.markdown(f'<span style="color:#ff4444;font-weight:700;font-size:1.05rem;">📉 Bearish Factors ({len(cs["bear_reasons"])})</span>', unsafe_allow_html=True)
        if cs["bear_reasons"]:
            for reason in cs["bear_reasons"]:
                st.markdown(
                    f'<div style="border-left:3px solid #ff4444;padding:8px 12px;margin:5px 0;'
                    f'background:rgba(255,68,68,0.06);border-radius:4px;font-size:0.88rem;">'
                    f'{reason}</div>',
                    unsafe_allow_html=True,
                )
        else:
            st.markdown('<span style="opacity:0.5;font-size:0.85rem;">No significant bearish factors detected</span>', unsafe_allow_html=True)

    # Neutral factors (collapsible)
    if cs["neutral_reasons"]:
        with st.expander(f"➖ Neutral / Mixed Factors ({len(cs['neutral_reasons'])})"):
            for reason in cs["neutral_reasons"]:
                st.markdown(
                    f'<div style="border-left:3px solid #888;padding:8px 12px;margin:5px 0;'
                    f'background:rgba(180,180,180,0.06);border-radius:4px;font-size:0.88rem;">'
                    f'{reason}</div>',
                    unsafe_allow_html=True,
                )

    st.divider()

    # ── Key numbers at a glance ───────────────────────────────────────────
    st.markdown("**Key Numbers at a Glance**")
    kn1, kn2, kn3, kn4, kn5 = st.columns(5)
    kn1.metric("SPX Close",     f"{probs_c.get('close', 0):,.2f}")
    kn2.metric("vs EMA 200",    f"{probs_c.get('pct_vs_ema200', 0):+.2f}%",
               delta="Above" if probs_c.get("pct_vs_ema200", 0) > 0 else "Below",
               delta_color="normal" if probs_c.get("pct_vs_ema200", 0) > 0 else "inverse")
    kn3.metric("RSI (14)",      f"{probs_c.get('rsi', 0):.1f}")
    kn4.metric("FinBERT Score", f"{signal_out_c.get('score', 0):+.4f}")
    kn5.metric("Fear/Greed",    f"{fg_result_c.get('index', 0):.0f} — {fg_result_c.get('label','')}")

    # ── Disclaimer ────────────────────────────────────────────────────────
    st.caption(
        "These probabilities are derived from technical indicator signal strengths and NLP sentiment analysis. "
        "They are not empirically calibrated win rates and do not constitute financial advice. "
        "Always combine with your own research and risk management."
    )

# ══════════════════════════════════════════════════════════════════════════════
# TAB 4 — ECONOMIC CALENDAR
# ══════════════════════════════════════════════════════════════════════════════
with TAB_CALENDAR:

    # ── Controls ─────────────────────────────────────────────────────────
    cal_c1, cal_c2, cal_c3 = st.columns([1, 1, 2])
    with cal_c1:
        cal_weeks = st.selectbox("Show weeks ahead", [1, 2, 3], index=1)
    with cal_c2:
        load_cal_btn = st.button("🔄 Load Calendar", type="primary", use_container_width=True)
    with cal_c3:
        impact_filter = st.multiselect(
            "Filter by impact",
            ["Critical", "High", "Medium", "Low", "Earnings", "Geopolitical", "Central Bank"],
            default=["Critical", "High", "Central Bank", "Geopolitical", "Earnings"],
        )

    cal_key = f"calendar_{cal_weeks}"
    if load_cal_btn or cal_key not in st.session_state:
        with st.spinner("Fetching Forex Factory, earnings, and geopolitical radar..."):
            cal_data = build_calendar(weeks=cal_weeks)
            st.session_state[cal_key] = cal_data
    else:
        cal_data = st.session_state[cal_key]

    events_df  = cal_data["events_df"]
    by_date    = cal_data["by_date"]
    geo_radar  = cal_data["geo_radar"]
    date_range = cal_data["date_range"]

    # ── Legend ───────────────────────────────────────────────────────────
    legend_cols = st.columns(len(IMPACT_META))
    for col, (label, meta) in zip(legend_cols, IMPACT_META.items()):
        col.markdown(
            f'<span style="color:{meta["color"]};font-size:0.8rem;">'
            f'{meta["icon"]} {label}</span>',
            unsafe_allow_html=True,
        )

    st.divider()

    if events_df.empty and not by_date:
        st.warning("No events loaded. Check your internet connection and API keys.")
    else:
        # ── Weekly calendar grid ─────────────────────────────────────────
        from datetime import date as date_type
        today      = date_type.today()
        start_date = today - timedelta(days=today.weekday())   # Monday of current week

        for week_offset in range(cal_weeks + 1):
            week_start = start_date + timedelta(weeks=week_offset)
            week_days  = [week_start + timedelta(days=d) for d in range(7)]
            # Check if any day in this week has events
            week_has_events = any(d in by_date for d in week_days)
            if not week_has_events:
                continue

            # Week header
            week_label = "This Week" if week_offset == 0 else (
                "Next Week" if week_offset == 1 else
                f"Week of {week_start.strftime('%b %d')}"
            )
            st.markdown(f"#### {week_label} — {week_start.strftime('%b %d')} to {(week_start + timedelta(days=6)).strftime('%b %d, %Y')}")

            day_cols = st.columns(7)
            day_labels = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]

            for col, day, dlabel in zip(day_cols, week_days, day_labels):
                is_today    = (day == today)
                is_weekend  = (day.weekday() >= 5)
                header_bg   = "rgba(77,166,255,0.2)" if is_today else ("rgba(40,40,40,0.3)" if is_weekend else "rgba(255,255,255,0.04)")
                header_clr  = "#4da6ff" if is_today else ("#555" if is_weekend else "#ccc")

                col.markdown(
                    f'<div style="background:{header_bg};border-radius:6px 6px 0 0;'
                    f'padding:6px 8px;text-align:center;">'
                    f'<span style="color:{header_clr};font-weight:700;font-size:0.85rem;">'
                    f'{dlabel}<br>{day.strftime("%d")}</span>'
                    f'{"<br><span style=\'font-size:0.65rem;color:#4da6ff;\'>TODAY</span>" if is_today else ""}'
                    f'</div>',
                    unsafe_allow_html=True,
                )

                day_events = by_date.get(day, [])
                # Apply impact filter
                day_events = [
                    e for e in day_events
                    if e.get("impact") in impact_filter or e.get("type") in impact_filter
                ]

                if not day_events:
                    col.markdown(
                        '<div style="background:rgba(255,255,255,0.02);border-radius:0 0 6px 6px;'
                        'padding:8px;min-height:60px;text-align:center;">'
                        '<span style="opacity:0.25;font-size:0.75rem;">—</span></div>',
                        unsafe_allow_html=True,
                    )
                else:
                    cards_html = '<div style="background:rgba(255,255,255,0.02);border-radius:0 0 6px 6px;padding:6px;">'
                    for ev in day_events:
                        impact  = ev.get("impact", "Low")
                        ev_type = ev.get("type", "Economic Data")
                        # Determine display impact key
                        disp_key = ev_type if ev_type in IMPACT_META else impact
                        if disp_key not in IMPACT_META:
                            disp_key = "Low"
                        meta    = IMPACT_META[disp_key]
                        time_s  = ev.get("time_utc", "")
                        name    = ev.get("event", "")
                        detail  = ev.get("detail", "")
                        curr    = ev.get("currency", "")
                        curr_badge = f'<span style="font-size:0.6rem;background:rgba(255,255,255,0.1);padding:1px 4px;border-radius:3px;">{curr}</span> ' if curr and curr != "—" else ""

                        tooltip_text = detail[:120] + ("..." if len(detail) > 120 else "") if detail else ""

                        cards_html += (
                            f'<div title="{tooltip_text}" style="background:{meta["bg"]};'
                            f'border-left:3px solid {meta["color"]};border-radius:4px;'
                            f'padding:5px 7px;margin-bottom:4px;cursor:default;">'
                            f'<span style="font-size:0.68rem;opacity:0.65;">{meta["icon"]} {time_s} {curr_badge}</span><br>'
                            f'<span style="font-size:0.75rem;font-weight:600;line-height:1.2;">{name}</span>'
                            f'</div>'
                        )
                    cards_html += '</div>'
                    col.markdown(cards_html, unsafe_allow_html=True)

            st.markdown("")  # spacer between weeks

        st.divider()

        # ── Event detail table ────────────────────────────────────────────
        st.markdown("**Full Event List (sortable)**")
        if not events_df.empty:
            show_cols = ["date", "time_utc", "event", "currency", "impact", "type", "forecast", "previous", "detail", "source"]
            show_cols = [c for c in show_cols if c in events_df.columns]
            display_df = events_df[show_cols].copy()
            display_df = display_df[
                display_df["impact"].isin(impact_filter) | display_df["type"].isin(impact_filter)
            ] if impact_filter else display_df
            display_df["date"] = display_df["date"].astype(str)
            st.dataframe(display_df.rename(columns={
                "date":"Date","time_utc":"Time (UTC)","event":"Event","currency":"CCY",
                "impact":"Impact","type":"Category","forecast":"Forecast",
                "previous":"Previous","detail":"Detail","source":"Source",
            }), use_container_width=True, hide_index=True)

        st.divider()

        # ── Geopolitical radar ────────────────────────────────────────────
        st.markdown("**Geopolitical Radar** *(NewsAPI — articles about upcoming scheduled events)*")
        if geo_radar:
            for item in geo_radar:
                st.markdown(
                    f'<div style="border-left:3px solid #7b1fa2;padding:8px 12px;margin:5px 0;'
                    f'background:rgba(123,31,162,0.08);border-radius:4px;">'
                    f'<span style="font-size:0.75rem;opacity:0.55;">{item.get("published","")} · NewsAPI</span><br>'
                    f'<span style="font-size:0.85rem;">'
                    f'{"<a href=\'" + item["url"] + "\' target=\'_blank\' style=\'color:inherit;\'>" + item["title"] + "</a>" if item.get("url") else item.get("title","")}'
                    f'</span></div>',
                    unsafe_allow_html=True,
                )
        else:
            st.info("No geopolitical event articles detected. Check NewsAPI key.")

        # ── Source notes ──────────────────────────────────────────────────
        with st.expander("Data sources & notes"):
            st.markdown("""
**Forex Factory** (`nfs.faireconomy.media`) — this and next week's economic events.
Covers all USD high/medium-impact events + major central bank rate decisions globally.

**Alpha Vantage EARNINGS_CALENDAR** — upcoming earnings for mega-cap S&P 500 constituents (AAPL, MSFT, NVDA, JPM, etc.).

**Hardcoded schedule** — FOMC 2025–2027 meeting dates, ECB/BoE/BoJ approximate schedule,
G7 Summit, G20 Summit, NATO Summit, Jackson Hole Symposium, WEF Davos.
*These are approximate — always verify against official sources before trading.*

**NewsAPI geopolitical radar** — searches for news articles about upcoming summits,
diplomatic talks, and trade negotiations. These are article titles, not confirmed calendar entries.

**All times shown in UTC.** Convert to your local timezone: ET = UTC−4 (EDT) / UTC−5 (EST).
            """)

# ── Sidebar: Forex Factory calendar ───────────────────────────────────────────
with st.sidebar:
    st.header("📅 Economic Calendar")
    st.caption("Today's USD high/medium-impact events")
    ff_cal = st.session_state.get("ff_calendar", pd.DataFrame())
    if not ff_cal.empty:
        for _, ev in ff_cal.iterrows():
            impact_icon = "🔴" if ev["impact"] == "High" else "🟡"
            spx_tag     = " 📊" if ev.get("is_spx_driver") else ""
            st.markdown(
                f"{impact_icon} **{ev['event']}{spx_tag}**  \n"
                f"`{ev['time_utc'][:16]}` · Forecast: {ev['forecast']} · Prev: {ev['previous']}"
            )
    else:
        st.info("Run sentiment analysis to populate calendar.")

    st.divider()
    st.markdown("**Fear/Greed Scale**")
    for lo, hi, lbl, clr in [
        (0,  20, "Extreme Fear", "#d32f2f"),
        (21, 40, "Fear",         "#f57c00"),
        (41, 60, "Neutral",      "#fbc02d"),
        (61, 80, "Greed",        "#388e3c"),
        (81,100, "Extreme Greed","#1b5e20"),
    ]:
        st.markdown(f'<span style="color:{clr};font-weight:600;">{lo}-{hi}: {lbl}</span>', unsafe_allow_html=True)

    st.divider()
    st.markdown("**Indicator Legend**")
    st.markdown("""
- **EMA 12** — Yellow (short-term momentum)
- **EMA 50** — Blue (medium-term trend)
- **EMA 200** — Orange (long-term trend / bull-bear line)
- **BB** — Purple dotted (volatility bands)
- **MACD** — Blue/orange lines + histogram
- **RSI** — 70=overbought · 30=oversold
- **Stoch RSI** — 80=overbought · 20=oversold
    """)
