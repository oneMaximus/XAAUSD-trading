"""
SPX Interactive Technical Chart — Plotly multi-pane with:
  - Candlestick + EMA 12/50/200 + Bollinger Bands
  - MACD (12, 26, 9)
  - RSI (14)
  - Stochastic RSI (optional)
  - Volume + 20-period MA
  - ATR% overlay panel (optional)
  - OBV (On-Balance Volume)
  - Correction / Reversal probability model (6-factor each)
  - TradingView-style range selector: 1M 3M 6M YTD 1Y 2Y 5Y MAX
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

try:
    import yfinance as yf
    _YF = True
except ImportError:
    _YF = False

# ── Data ───────────────────────────────────────────────────────────────────────

def fetch_spx_data(period: str = "2y") -> pd.DataFrame:
    """Download ^GSPC OHLCV from Yahoo Finance. Returns empty DataFrame on failure."""
    if not _YF:
        return pd.DataFrame()
    try:
        raw = yf.download("^GSPC", period=period, progress=False, auto_adjust=True)
        # yfinance ≥0.2.x can return MultiIndex columns — flatten
        if isinstance(raw.columns, pd.MultiIndex):
            raw.columns = raw.columns.get_level_values(0)
        raw.index = pd.to_datetime(raw.index)
        raw = raw.sort_index()
        raw = raw[raw.index.notna()]          # drop NaT index rows
        return raw.dropna(subset=["Close"])
    except Exception as e:
        print(f"[Chart] fetch error: {e}")
        return pd.DataFrame()


# ── Indicators ─────────────────────────────────────────────────────────────────

def compute_indicators(df: pd.DataFrame) -> pd.DataFrame:
    df = df[df.index.notna()].copy()   # ensure clean DatetimeIndex
    c = df["Close"]

    # ── EMAs
    df["ema12"]  = c.ewm(span=12,  adjust=False).mean()
    df["ema50"]  = c.ewm(span=50,  adjust=False).mean()
    df["ema200"] = c.ewm(span=200, adjust=False).mean()

    # ── Bollinger Bands (20, 2σ)
    df["bb_mid"]   = c.rolling(20).mean()
    df["bb_std"]   = c.rolling(20).std()
    df["bb_upper"] = df["bb_mid"] + 2 * df["bb_std"]
    df["bb_lower"] = df["bb_mid"] - 2 * df["bb_std"]
    df["bb_pct"]   = (c - df["bb_lower"]) / (df["bb_upper"] - df["bb_lower"])  # 0–1

    # ── MACD (12, 26, 9)
    ema12          = c.ewm(span=12, adjust=False).mean()
    ema26          = c.ewm(span=26, adjust=False).mean()
    df["macd"]        = ema12 - ema26
    df["macd_signal"] = df["macd"].ewm(span=9, adjust=False).mean()
    df["macd_hist"]   = df["macd"] - df["macd_signal"]

    # ── RSI (14)
    delta = c.diff()
    gain  = delta.clip(lower=0).rolling(14).mean()
    loss  = (-delta.clip(upper=0)).rolling(14).mean()
    df["rsi"] = 100 - 100 / (1 + gain / loss.replace(0, np.nan))

    # ── Stochastic RSI (14, 3)
    rsi_lo = df["rsi"].rolling(14).min()
    rsi_hi = df["rsi"].rolling(14).max()
    df["stoch_k"] = (df["rsi"] - rsi_lo) / (rsi_hi - rsi_lo + 1e-9) * 100
    df["stoch_d"] = df["stoch_k"].rolling(3).mean()

    # ── ATR (14) as % of price
    prev_c     = c.shift(1)
    true_range = pd.concat([
        df["High"] - df["Low"],
        (df["High"] - prev_c).abs(),
        (df["Low"]  - prev_c).abs(),
    ], axis=1).max(axis=1)
    df["atr"]     = true_range.rolling(14).mean()
    df["atr_pct"] = df["atr"] / c * 100

    # ── Rate of Change (21-day momentum %)
    df["roc21"] = c.pct_change(21) * 100

    # ── OBV
    vol_signed = np.where(c.diff() >= 0, df["Volume"], -df["Volume"])
    df["obv"]       = pd.Series(vol_signed, index=df.index).cumsum()
    df["vol_ma20"]  = df["Volume"].rolling(20).mean()

    # ── Williams %R (14)
    hi14  = df["High"].rolling(14).max()
    lo14  = df["Low"].rolling(14).min()
    df["willr"] = (hi14 - c) / (hi14 - lo14 + 1e-9) * -100

    return df


# ── Correction / Reversal probability model ────────────────────────────────────

def compute_probabilities(df: pd.DataFrame) -> dict:
    """
    Score-based model (0–100 each direction).
    Six factors per direction → equal-weighted composite.
    These are INDICATOR-DERIVED signal strengths, not empirically calibrated probabilities.
    """
    clean = df.dropna(subset=["rsi", "macd", "bb_upper", "ema200"])
    if clean.empty:
        return {}
    row = clean.iloc[-1]
    prev = clean.iloc[-2] if len(clean) > 1 else row

    c          = float(row["Close"])
    rsi        = float(row["rsi"])
    bb_pct     = float(row["bb_pct"])
    ema200     = float(row["ema200"])
    ema50      = float(row["ema50"])
    macd_hist  = float(row["macd_hist"])
    macd_prev  = float(prev["macd_hist"])
    stoch_k    = float(row["stoch_k"])
    atr_pct    = float(row["atr_pct"])

    pct_vs_200 = (c - ema200) / ema200 * 100
    high_52w   = float(df["Close"].tail(252).max())
    low_52w    = float(df["Close"].tail(252).min())
    pct_ath    = (c - high_52w) / high_52w * 100   # ≤0
    pct_atl    = (c - low_52w)  / low_52w  * 100   # ≥0

    def clamp(v): return max(0.0, min(100.0, v))

    # ── Correction risk (downside pressure) ────────────────────────────────
    cf = {}
    cf["RSI Overbought"]       = clamp((rsi - 60) / 10 * 50) if rsi > 60 else clamp(max(0, rsi - 50) * 2)
    cf["Bollinger Extension"]  = clamp((bb_pct - 0.85) / 0.15 * 100)
    cf["EMA200 Overextension"] = clamp(pct_vs_200 * 2.0)
    cf["MACD Fade"]            = clamp(70 if macd_hist < 0 and macd_hist < macd_prev else 30)
    cf["Stoch RSI Overbought"] = clamp((stoch_k - 75) / 25 * 100)
    cf["ATH Proximity"]        = clamp((1 - abs(pct_ath) / 5) * 100)   # within 5% of ATH = high risk

    corr_score = round(np.mean(list(cf.values())), 1)

    # ── Reversal probability (upside bounce potential) ─────────────────────
    rf = {}
    rf["RSI Oversold"]         = clamp((30 - rsi) / 30 * 100)
    rf["Bollinger Compression"] = clamp((0.15 - bb_pct) / 0.15 * 100)
    rf["EMA200 Support Test"]  = clamp(-pct_vs_200 * 3.0)
    rf["MACD Rising"]          = clamp(70 if macd_hist > 0 and macd_hist > macd_prev else 20)
    rf["Stoch RSI Oversold"]   = clamp((25 - stoch_k) / 25 * 100)
    rf["52W Low Proximity"]    = clamp((1 - pct_atl / 10) * 100)  # within 10% of 52W low = bounce candidate

    rev_score = round(np.mean(list(rf.values())), 1)

    # ── Golden / Death Cross ────────────────────────────────────────────────
    cross_status = "No recent cross"
    if len(clean) >= 3:
        ema50_now  = float(row["ema50"])
        ema200_now = float(row["ema200"])
        ema50_prev  = float(clean.iloc[-3]["ema50"])
        ema200_prev = float(clean.iloc[-3]["ema200"])
        if ema50_prev < ema200_prev and ema50_now > ema200_now:
            cross_status = "Golden Cross (bullish)"
        elif ema50_prev > ema200_prev and ema50_now < ema200_now:
            cross_status = "Death Cross (bearish)"
        elif ema50_now > ema200_now:
            cross_status = "Above death cross (bullish regime)"
        else:
            cross_status = "Below golden cross (bearish regime)"

    return {
        "correction_score":    corr_score,
        "reversal_score":      rev_score,
        "correction_factors":  cf,
        "reversal_factors":    rf,
        "rsi":                 round(rsi, 1),
        "bb_pct":              round(bb_pct * 100, 1),
        "pct_vs_ema200":       round(pct_vs_200, 2),
        "pct_from_ath":        round(pct_ath, 2),
        "atr_pct":             round(atr_pct, 2),
        "stoch_k":             round(stoch_k, 1),
        "macd_hist":           round(float(macd_hist), 4),
        "cross_status":        cross_status,
        "close":               round(c, 2),
        "high_52w":            round(high_52w, 2),
        "low_52w":             round(low_52w, 2),
        "ema50":               round(ema50, 2),
        "ema200":              round(ema200, 2),
    }


# ── Chart builder ─────────────────────────────────────────────────────────────

def build_chart(
    df: pd.DataFrame,
    show_stoch: bool = True,
    show_obv: bool = False,
) -> go.Figure:
    """
    Build full multi-pane SPX chart.
    Rows: Candlestick | MACD | RSI | [Stoch RSI] | Volume
    """
    rows_config = [
        ("S&P 500 (^GSPC)", 0.52),
        ("MACD (12,26,9)",  0.14),
        ("RSI (14)",        0.14),
    ]
    if show_stoch:
        rows_config.append(("Stoch RSI (14,3)", 0.10))
    rows_config.append(("Volume", 0.10))

    n_rows       = len(rows_config)
    row_titles   = [r[0] for r in rows_config]
    row_heights  = [r[1] for r in rows_config]

    fig = make_subplots(
        rows=n_rows, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.025,
        row_heights=row_heights,
        subplot_titles=row_titles,
    )

    vol_row = n_rows  # always last

    # ── Candlestick ──────────────────────────────────────────────────────
    fig.add_trace(go.Candlestick(
        x=df.index,
        open=df["Open"], high=df["High"],
        low=df["Low"],   close=df["Close"],
        name="SPX",
        increasing_line_color="#00d4aa",  decreasing_line_color="#ff4444",
        increasing_fillcolor="#00d4aa",   decreasing_fillcolor="#ff4444",
        whiskerwidth=0.3,
    ), row=1, col=1)

    # ── EMA 12 ──────────────────────────────────────────────────────────
    fig.add_trace(go.Scatter(
        x=df.index, y=df["ema12"], name="EMA 12",
        line=dict(color="#f0c040", width=1.0), opacity=0.85,
    ), row=1, col=1)

    # ── EMA 50 ──────────────────────────────────────────────────────────
    fig.add_trace(go.Scatter(
        x=df.index, y=df["ema50"], name="EMA 50",
        line=dict(color="#4da6ff", width=1.5), opacity=0.90,
    ), row=1, col=1)

    # ── EMA 200 ─────────────────────────────────────────────────────────
    fig.add_trace(go.Scatter(
        x=df.index, y=df["ema200"], name="EMA 200",
        line=dict(color="#ff8c40", width=2.0), opacity=0.95,
    ), row=1, col=1)

    # ── Bollinger Bands ──────────────────────────────────────────────────
    fig.add_trace(go.Scatter(
        x=df.index, y=df["bb_upper"], name="BB Upper",
        line=dict(color="#9b59b6", width=1.0, dash="dot"), opacity=0.75,
        showlegend=True,
    ), row=1, col=1)
    fig.add_trace(go.Scatter(
        x=df.index, y=df["bb_lower"], name="BB Lower",
        line=dict(color="#9b59b6", width=1.0, dash="dot"), opacity=0.75,
        fill="tonexty", fillcolor="rgba(155,89,182,0.06)",
        showlegend=False,
    ), row=1, col=1)
    fig.add_trace(go.Scatter(
        x=df.index, y=df["bb_mid"], name="BB Mid (SMA 20)",
        line=dict(color="#9b59b6", width=0.8), opacity=0.55,
    ), row=1, col=1)

    # ── MACD ────────────────────────────────────────────────────────────
    hist_c = ["#00d4aa" if v >= 0 else "#ff4444" for v in df["macd_hist"].fillna(0)]
    fig.add_trace(go.Bar(
        x=df.index, y=df["macd_hist"], name="Histogram",
        marker_color=hist_c, opacity=0.75,
    ), row=2, col=1)
    fig.add_trace(go.Scatter(
        x=df.index, y=df["macd"], name="MACD",
        line=dict(color="#4da6ff", width=1.2),
    ), row=2, col=1)
    fig.add_trace(go.Scatter(
        x=df.index, y=df["macd_signal"], name="Signal",
        line=dict(color="#ff8c40", width=1.2),
    ), row=2, col=1)

    # ── RSI ─────────────────────────────────────────────────────────────
    fig.add_trace(go.Scatter(
        x=df.index, y=df["rsi"], name="RSI",
        line=dict(color="#e67e22", width=1.4),
    ), row=3, col=1)
    for lvl, clr, dash in [(70, "#ff4444", "dot"), (50, "#888", "dot"), (30, "#00d4aa", "dot")]:
        fig.add_hline(y=lvl, line_color=clr, line_dash=dash, line_width=1, row=3, col=1)

    # ── Stochastic RSI ───────────────────────────────────────────────────
    if show_stoch:
        stoch_row = 4
        fig.add_trace(go.Scatter(
            x=df.index, y=df["stoch_k"], name="%K",
            line=dict(color="#e74c3c", width=1.1),
        ), row=stoch_row, col=1)
        fig.add_trace(go.Scatter(
            x=df.index, y=df["stoch_d"], name="%D",
            line=dict(color="#3498db", width=1.1),
        ), row=stoch_row, col=1)
        for lvl, clr in [(80, "#ff4444"), (20, "#00d4aa")]:
            fig.add_hline(y=lvl, line_color=clr, line_dash="dot", line_width=1, row=stoch_row, col=1)

    # ── Volume ───────────────────────────────────────────────────────────
    bar_c = [
        "#00d4aa" if float(c) >= float(o) else "#ff4444"
        for c, o in zip(df["Close"], df["Open"])
    ]
    fig.add_trace(go.Bar(
        x=df.index, y=df["Volume"], name="Volume",
        marker_color=bar_c, opacity=0.55, showlegend=False,
    ), row=vol_row, col=1)
    fig.add_trace(go.Scatter(
        x=df.index, y=df["vol_ma20"], name="Vol MA20",
        line=dict(color="#f0c040", width=1.1), opacity=0.8,
    ), row=vol_row, col=1)

    # ── Global layout ────────────────────────────────────────────────────
    range_buttons = [
        dict(count=1,  label="1M",  step="month", stepmode="backward"),
        dict(count=3,  label="3M",  step="month", stepmode="backward"),
        dict(count=6,  label="6M",  step="month", stepmode="backward"),
        dict(count=1,  label="YTD", step="year",  stepmode="todate"),
        dict(count=1,  label="1Y",  step="year",  stepmode="backward"),
        dict(count=2,  label="2Y",  step="year",  stepmode="backward"),
        dict(count=5,  label="5Y",  step="year",  stepmode="backward"),
        dict(step="all", label="MAX"),
    ]

    fig.update_layout(
        height=820,
        template="plotly_dark",
        paper_bgcolor="#0e1117",
        plot_bgcolor="#111820",
        font=dict(family="monospace", size=11, color="#ccc"),
        margin=dict(t=40, b=30, l=60, r=20),
        showlegend=True,
        legend=dict(
            orientation="h", yanchor="bottom", y=1.01,
            xanchor="left", x=0, font=dict(size=10),
            bgcolor="rgba(0,0,0,0.4)",
        ),
        xaxis=dict(
            rangeselector=dict(
                bgcolor="#1a1a2e",
                activecolor="#4da6ff",
                font=dict(color="#ccc"),
                buttons=range_buttons,
            ),
            type="date",
            gridcolor="#1e2530",
            rangeslider=dict(visible=False),
        ),
        xaxis_rangeslider_visible=False,
        hovermode="x unified",
    )

    fig.update_yaxes(gridcolor="#1e2530", zerolinecolor="#2a2a2a")
    fig.update_yaxes(title_text="Price (USD)", row=1, col=1)
    fig.update_yaxes(title_text="RSI",    range=[0, 100], row=3, col=1)
    if show_stoch:
        fig.update_yaxes(title_text="Stoch%", range=[0, 100], row=4, col=1)
    fig.update_yaxes(title_text="Volume", row=vol_row, col=1)

    return fig
