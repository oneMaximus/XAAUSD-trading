"""
Combined Signal Engine — fuses technical indicator data with news sentiment
to produce a single UP / DOWN probability with factor-level reasoning.

Weight breakdown:
  Technical indicators : 45%
  News sentiment       : 40%
  Fear / Greed index   : 15%
"""

import numpy as np
import pandas as pd


def _clamp(v, lo=0.0, hi=100.0):
    return max(lo, min(hi, float(v)))


# ── Technical bull score ───────────────────────────────────────────────────────

def _technical_bull_score(probs: dict) -> tuple:
    """
    Returns (score 0-100, list of (direction, reason) tuples).
    direction is one of: "bull", "bear", "neutral"
    """
    indicators = []
    details    = []

    rsi        = probs.get("rsi", 50.0)
    pct_ema200 = probs.get("pct_vs_ema200", 0.0)
    cross      = probs.get("cross_status", "").lower()
    corr       = probs.get("correction_score", 50.0)
    rev        = probs.get("reversal_score", 50.0)
    macd_hist  = probs.get("macd_hist", 0.0)
    stoch_k    = probs.get("stoch_k", 50.0)
    pct_ath    = probs.get("pct_from_ath", 0.0)
    atr_pct    = probs.get("atr_pct", 1.0)

    # 1. Price vs EMA 200 — long-term regime
    if pct_ema200 > 8:
        indicators.append(52)
        details.append(("neutral", f"SPX {pct_ema200:+.1f}% above EMA 200 — bullish regime but historically extended, mean-reversion risk"))
    elif pct_ema200 > 0:
        indicators.append(72)
        details.append(("bull", f"SPX {pct_ema200:+.1f}% above EMA 200 — long-term bullish trend intact"))
    elif pct_ema200 > -5:
        indicators.append(33)
        details.append(("bear", f"SPX {abs(pct_ema200):.1f}% below EMA 200 — bearish regime, EMA 200 acting as resistance"))
    else:
        indicators.append(16)
        details.append(("bear", f"SPX {abs(pct_ema200):.1f}% below EMA 200 — confirmed downtrend, no technical floor nearby"))

    # 2. EMA 50 / 200 cross status
    if "golden" in cross:
        indicators.append(82)
        details.append(("bull", "Golden Cross (EMA 50 crossed above EMA 200) — high-conviction long-term bullish signal"))
    elif "death" in cross:
        indicators.append(18)
        details.append(("bear", "Death Cross (EMA 50 crossed below EMA 200) — high-conviction long-term bearish signal"))
    elif "bullish" in cross:
        indicators.append(65)
        details.append(("bull", "EMA 50 above EMA 200 — bullish structural regime, trend continuation likely"))
    else:
        indicators.append(35)
        details.append(("bear", "EMA 50 below EMA 200 — bearish structural regime, rallies likely to be sold"))

    # 3. RSI (14) zone
    if rsi < 25:
        indicators.append(90)
        details.append(("bull", f"RSI {rsi:.1f} — deeply oversold, historically strong mean-reversion setup"))
    elif rsi < 35:
        indicators.append(76)
        details.append(("bull", f"RSI {rsi:.1f} — oversold, elevated probability of near-term bounce"))
    elif rsi < 48:
        indicators.append(58)
        details.append(("neutral", f"RSI {rsi:.1f} — below midpoint, moderate bullish room to run upward"))
    elif rsi < 58:
        indicators.append(50)
        details.append(("neutral", f"RSI {rsi:.1f} — neutral zone, no strong directional edge from RSI"))
    elif rsi < 70:
        indicators.append(34)
        details.append(("bear", f"RSI {rsi:.1f} — elevated, correction risk rising as momentum becomes extended"))
    else:
        indicators.append(14)
        details.append(("bear", f"RSI {rsi:.1f} — overbought, high probability of pullback or consolidation"))

    # 4. MACD histogram direction + momentum
    if macd_hist > 0:
        indicators.append(68)
        details.append(("bull", "MACD histogram positive — buying momentum confirmed, trend likely continuing"))
    else:
        indicators.append(32)
        details.append(("bear", "MACD histogram negative — selling pressure dominant, watch for exhaustion reversal"))

    # 5. Stochastic RSI
    if stoch_k < 20:
        indicators.append(80)
        details.append(("bull", f"Stoch RSI %K {stoch_k:.1f} — oversold on short-term momentum, bounce likely"))
    elif stoch_k > 80:
        indicators.append(20)
        details.append(("bear", f"Stoch RSI %K {stoch_k:.1f} — overbought on short-term momentum, fade risk"))
    else:
        indicators.append(50)

    # 6. Correction vs reversal balance
    balance = _clamp((rev - corr + 100) / 2)
    indicators.append(balance)
    if rev > corr + 20:
        details.append(("bull", f"Reversal signals ({rev:.0f}/100) dominate correction risk ({corr:.0f}/100) — bullish setup"))
    elif corr > rev + 20:
        details.append(("bear", f"Correction risk ({corr:.0f}/100) dominates reversal signals ({rev:.0f}/100) — pullback setup"))
    else:
        details.append(("neutral", f"Balanced: correction risk {corr:.0f} vs reversal {rev:.0f} — no dominant technical bias"))

    # 7. ATH proximity (within 3% = extension risk)
    if abs(pct_ath) < 3:
        indicators.append(40)
        details.append(("bear", f"SPX within {abs(pct_ath):.1f}% of all-time high — distribution risk at highs"))
    elif abs(pct_ath) > 20:
        indicators.append(70)
        details.append(("bull", f"SPX {abs(pct_ath):.1f}% below all-time high — significant upside recovery room"))

    score = round(_clamp(np.mean(indicators)), 1)
    return score, details


# ── Sentiment bull score ───────────────────────────────────────────────────────

def _sentiment_bull_score(signal_out: dict, agg: dict, theme_df: pd.DataFrame, geo_df: pd.DataFrame) -> tuple:
    """Returns (score 0-100, list of (direction, reason) tuples)."""
    indicators = []
    details    = []

    finbert  = signal_out.get("score", 0.0)
    pos      = agg.get("positive_count", 0)
    neg      = agg.get("negative_count", 0)
    neu      = agg.get("neutral_count", 0)
    total    = max(pos + neg + neu, 1)
    conf     = agg.get("avg_confidence", 0.7)

    # 1. FinBERT aggregate score
    sent_score = _clamp((finbert + 1) / 2 * 100)
    indicators.append(sent_score)
    if finbert > 0.35:
        details.append(("bull", f"FinBERT score {finbert:+.3f} (confidence {conf:.0%}) — strongly bullish news tone, {pos}/{total} articles positive"))
    elif finbert > 0.12:
        details.append(("bull", f"FinBERT score {finbert:+.3f} — mildly positive news sentiment ({pos} bull / {neg} bear)"))
    elif finbert > -0.12:
        details.append(("neutral", f"FinBERT score {finbert:+.3f} — mixed news tone ({pos} bull / {neg} bear / {neu} neutral)"))
    elif finbert > -0.35:
        details.append(("bear", f"FinBERT score {finbert:+.3f} — mildly negative news sentiment ({neg} bearish articles)"))
    else:
        details.append(("bear", f"FinBERT score {finbert:+.3f} (confidence {conf:.0%}) — strongly bearish news tone, {neg}/{total} articles negative"))

    # 2. Article ratio as confirmation signal
    bull_ratio = pos / total
    bear_ratio = neg / total
    if bull_ratio > 0.55:
        indicators.append(70)
        details.append(("bull", f"{bull_ratio:.0%} of articles classified bullish — broad positive consensus across news sources"))
    elif bear_ratio > 0.55:
        indicators.append(30)
        details.append(("bear", f"{bear_ratio:.0%} of articles classified bearish — broad negative consensus across news sources"))

    # 3. Top macro themes
    if not theme_df.empty:
        bull_themes = theme_df[theme_df["direction"] == "BULLISH"].head(3)
        bear_themes = theme_df[theme_df["direction"] == "BEARISH"].sort_values("score").head(3)

        for _, row in bull_themes.iterrows():
            if row["score"] > 0.18:
                indicators.append(68)
                details.append(("bull", f"{row['theme']} sentiment bullish (score {row['score']:+.3f}, {row['articles']} articles)"))

        for _, row in bear_themes.iterrows():
            if row["score"] < -0.18:
                indicators.append(32)
                details.append(("bear", f"{row['theme']} sentiment bearish (score {row['score']:+.3f}, {row['articles']} articles)"))

    # 4. Geopolitical risk
    if not geo_df.empty:
        risk_events = geo_df[geo_df["is_risk"] == True] if "is_risk" in geo_df.columns else geo_df
        if not risk_events.empty:
            total_risk = int(risk_events["articles"].sum())
            top = risk_events.iloc[0]
            if total_risk > 25:
                indicators.append(22)
                details.append(("bear", f"Heavy geopolitical risk coverage: {total_risk} articles, led by '{top['event']}' — risk-off pressure"))
            elif total_risk > 10:
                indicators.append(38)
                details.append(("bear", f"Moderate geopolitical risk: {total_risk} articles including '{top['event']}'"))
            else:
                indicators.append(58)
                details.append(("neutral", f"Low geopolitical risk coverage ({total_risk} articles) — limited risk-off drag"))

    score = round(_clamp(np.mean(indicators)), 1) if indicators else 50.0
    return score, details


# ── Master combiner ───────────────────────────────────────────────────────────

def compute_combined_signal(
    probs: dict,
    signal_out: dict,
    agg: dict,
    theme_df: pd.DataFrame,
    geo_df: pd.DataFrame,
    fg_result: dict,
) -> dict:
    """
    Produces the final merged UP/DOWN probability with full reasoning.
    """
    tech_score, tech_details = _technical_bull_score(probs)
    sent_score, sent_details = _sentiment_bull_score(signal_out, agg, theme_df, geo_df)
    fg_score = float(fg_result.get("index", 50))

    combined_bull = round(_clamp(0.45 * tech_score + 0.40 * sent_score + 0.15 * fg_score), 1)
    combined_bear = round(100 - combined_bull, 1)

    # Direction + strength
    if combined_bull >= 68:
        direction, strength = "BULLISH", ("Strong" if combined_bull >= 78 else "Moderate")
    elif combined_bull <= 32:
        direction, strength = "BEARISH", ("Strong" if combined_bull <= 22 else "Moderate")
    else:
        direction, strength = "NEUTRAL", "Weak"

    # Confidence: how closely tech and sentiment agree
    delta = abs(tech_score - sent_score)
    if delta < 12:
        confidence = "High"
        conf_note  = "Technical and sentiment signals are strongly aligned"
    elif delta < 25:
        confidence = "Medium"
        conf_note  = "Technical and sentiment have moderate agreement"
    else:
        confidence = "Low"
        tech_dir   = "bullish" if tech_score >= 50 else "bearish"
        sent_dir   = "bullish" if sent_score >= 50 else "bearish"
        conf_note  = (
            f"Conflicting signals — technicals are {tech_dir} ({tech_score:.0f}/100) "
            f"while sentiment is {sent_dir} ({sent_score:.0f}/100) — use caution"
        )

    # Fear/Greed reason
    fg_label = fg_result.get("label", "Neutral")
    fg_reasons = []
    if fg_score >= 65:
        fg_reasons.append(("bull",    f"Fear/Greed Index {fg_score:.0f} ({fg_label}) — market confidence elevated, risk appetite present"))
    elif fg_score <= 35:
        fg_reasons.append(("bear",    f"Fear/Greed Index {fg_score:.0f} ({fg_label}) — elevated fear, risk-off environment"))
    else:
        fg_reasons.append(("neutral", f"Fear/Greed Index {fg_score:.0f} ({fg_label}) — neutral market mood"))

    all_details = tech_details + sent_details + fg_reasons
    bull_reasons    = [d[1] for d in all_details if d[0] == "bull"]
    bear_reasons    = [d[1] for d in all_details if d[0] == "bear"]
    neutral_reasons = [d[1] for d in all_details if d[0] == "neutral"]

    return {
        "combined_bull":   combined_bull,
        "combined_bear":   combined_bear,
        "direction":       direction,
        "strength":        strength,
        "confidence":      confidence,
        "conf_note":       conf_note,
        "tech_score":      tech_score,
        "sent_score":      sent_score,
        "fg_score":        fg_score,
        "bull_reasons":    bull_reasons,
        "bear_reasons":    bear_reasons,
        "neutral_reasons": neutral_reasons,
    }
