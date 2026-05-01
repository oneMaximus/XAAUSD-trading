"""
Custom SPX Fear/Greed Index (0 = Extreme Fear, 100 = Extreme Greed).

Components:
  1. News Sentiment    (35%) — FinBERT weighted score mapped to 0-100
  2. Market Volatility (30%) — VIX inverted: high VIX = fear
  3. SPX Momentum      (25%) — S&P 500 vs 50-day MA
  4. Geopolitical      (10%) — article frequency inverted: more articles = more fear

Labels:
  0-20   Extreme Fear
  21-40  Fear
  41-60  Neutral
  61-80  Greed
  81-100 Extreme Greed
"""

import numpy as np

try:
    import yfinance as yf
    _YF_AVAILABLE = True
except ImportError:
    _YF_AVAILABLE = False


LABELS = [
    (0,  20,  "Extreme Fear", "#d32f2f"),
    (21, 40,  "Fear",         "#f57c00"),
    (41, 60,  "Neutral",      "#fbc02d"),
    (61, 80,  "Greed",        "#388e3c"),
    (81, 100, "Extreme Greed","#1b5e20"),
]


def _clamp(value: float, lo: float = 0.0, hi: float = 100.0) -> float:
    return max(lo, min(hi, value))


def _sentiment_to_fg(score: float) -> float:
    """Map FinBERT score [-1, 1] -> [0, 100]."""
    return _clamp((score + 1) / 2 * 100)


def _vix_to_fg(vix: float) -> float:
    """
    VIX <= 12  -> ~100 (Extreme Greed)
    VIX = 20   -> ~72
    VIX = 30   -> ~37
    VIX >= 40  -> ~0  (Extreme Fear)
    """
    return _clamp(100 - (vix - 12) * 3.5)


def _momentum_to_fg(pct_above_ma: float) -> float:
    """
    +5% above 50d MA -> ~100 (Greed)
    At MA (0%)       -> 50  (Neutral)
    -5% below 50d MA -> ~0  (Fear)
    """
    return _clamp(50 + pct_above_ma * 10)


def _geo_to_fg(geo_article_count: int, expected_max: int = 30) -> float:
    """More geopolitical articles -> more fear (lower score)."""
    ratio = min(geo_article_count / max(expected_max, 1), 1.0)
    return _clamp(100 - ratio * 100)


def fetch_market_data() -> dict:
    """Fetch VIX and S&P 500 (^GSPC) from Yahoo Finance."""
    result = {"vix": None, "spx_price": None, "spx_ma50": None, "pct_above_ma": None}
    if not _YF_AVAILABLE:
        return result
    try:
        vix_df = yf.download("^VIX",  period="5d",  progress=False, auto_adjust=True)
        spx_df = yf.download("^GSPC", period="60d", progress=False, auto_adjust=True)

        if not vix_df.empty:
            result["vix"] = float(vix_df["Close"].dropna().iloc[-1])

        if not spx_df.empty:
            closes = spx_df["Close"].dropna()
            result["spx_price"] = float(closes.iloc[-1])
            if len(closes) >= 50:
                result["spx_ma50"] = float(closes.tail(50).mean())
                result["pct_above_ma"] = (
                    (result["spx_price"] - result["spx_ma50"]) / result["spx_ma50"] * 100
                )
    except Exception as e:
        print(f"[FearGreed] market data fetch error: {e}")
    return result


def compute_fear_greed(
    sentiment_score: float,
    geo_article_count: int,
    market_data: dict | None = None,
) -> dict:
    """Returns the composite Fear/Greed index with per-component breakdown."""
    if market_data is None:
        market_data = fetch_market_data()

    components = {}

    # 1. News sentiment (35%)
    fg_sentiment = _sentiment_to_fg(sentiment_score)
    components["News Sentiment"] = {"value": round(fg_sentiment, 1), "weight": 0.35}

    # 2. VIX / Volatility (30%)
    vix = market_data.get("vix")
    fg_vix = _vix_to_fg(vix) if vix is not None else 50.0
    components["Market Volatility (VIX)"] = {
        "value": round(fg_vix, 1), "weight": 0.30,
        "raw": f"VIX = {vix:.1f}" if vix else "VIX unavailable",
    }

    # 3. SPX momentum vs 50-day MA (25%)
    pct = market_data.get("pct_above_ma")
    fg_momentum = _momentum_to_fg(pct) if pct is not None else 50.0
    components["SPX Momentum (vs 50d MA)"] = {
        "value": round(fg_momentum, 1), "weight": 0.25,
        "raw": f"{pct:+.2f}% vs 50-day MA" if pct is not None else "Price data unavailable",
    }

    # 4. Geopolitical risk (10%)
    fg_geo = _geo_to_fg(geo_article_count)
    components["Geopolitical Risk"] = {
        "value": round(fg_geo, 1), "weight": 0.10,
        "raw": f"{geo_article_count} geopolitical articles",
    }

    composite = round(_clamp(sum(c["value"] * c["weight"] for c in components.values())), 1)

    label, color = "Neutral", "#fbc02d"
    for lo, hi, lbl, clr in LABELS:
        if lo <= composite <= hi:
            label, color = lbl, clr
            break

    return {
        "index":      composite,
        "label":      label,
        "color":      color,
        "components": components,
        "vix":        vix,
        "spx_price":  market_data.get("spx_price"),
        "spx_ma50":   market_data.get("spx_ma50"),
    }
