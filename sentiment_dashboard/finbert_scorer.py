"""
FinBERT scoring engine — SPX edition.
Loads ProsusAI/finbert once (cached by Streamlit) and scores article batches on GPU.
"""

import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from torch.nn.functional import softmax

MODEL_NAME = "ProsusAI/finbert"
LABEL_MAP  = {0: "positive", 1: "negative", 2: "neutral"}
THRESHOLD  = 0.55

MACRO_THEMES = {
    "Fed / Interest Rates":  ["fed", "fomc", "interest rate", "rate decision", "powell", "federal reserve", "rate cut", "rate hike"],
    "Inflation (CPI/PCE)":   ["cpi", "pce", "inflation", "consumer price", "core inflation", "ppi"],
    "Jobs (NFP)":            ["nfp", "non-farm", "payroll", "unemployment", "jobless", "jobs report", "labor"],
    "Corporate Earnings":    ["earnings", "eps", "revenue", "guidance", "profit", "quarterly results", "beat", "miss"],
    "Tech / AI Sector":      ["tech", "technology", "ai", "artificial intelligence", "semiconductor", "nvidia", "chip", "big tech"],
    "Treasury Yields":       ["yield", "treasury", "10-year", "10yr", "bond", "yield curve"],
    "USD Strength (DXY)":    ["dollar", "dxy", "usd", "greenback", "currency"],
    "Economic Growth (GDP)": ["gdp", "growth", "recession", "expansion", "soft landing", "hard landing", "stagflation"],
    "Geopolitical Risk":     ["war", "conflict", "geopolit", "sanctions", "middle east", "crisis", "tariff", "trade war"],
    "Market Technicals":     ["s&p", "spx", "bull market", "bear market", "correction", "rally", "support", "resistance", "volatility"],
}


def load_finbert():
    """Load model onto GPU if available. Call once and cache with @st.cache_resource."""
    device    = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model     = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME)
    model     = model.to(device)
    model.eval()
    return tokenizer, model, device


def score_articles_batch(
    texts: list,
    tokenizer,
    model,
    device: torch.device,
    batch_size: int = 32,
) -> list:
    results = []
    for i in range(0, len(texts), batch_size):
        batch   = texts[i : i + batch_size]
        encoded = tokenizer(
            batch, padding=True, truncation=True,
            max_length=512, return_tensors="pt",
        ).to(device)
        with torch.no_grad():
            logits = model(**encoded).logits
        probs = softmax(logits, dim=-1).cpu().numpy()
        for prob in probs:
            idx = int(np.argmax(prob))
            results.append({
                "label":         LABEL_MAP[idx],
                "confidence":    float(prob[idx]),
                "prob_positive": float(prob[0]),
                "prob_negative": float(prob[1]),
                "prob_neutral":  float(prob[2]),
                "raw_score":     float(prob[0]) - float(prob[1]),
            })
    return results


def aggregate_scores(df: pd.DataFrame) -> dict:
    """Weighted average across confidence x recency_weight."""
    df = df.copy()
    df["combined_weight"] = df["confidence"] * df["recency_weight"]
    total_w = df["combined_weight"].sum()
    if total_w == 0:
        return {"score": 0.0, "signal": "FLAT"}

    score = float((df["raw_score"] * df["combined_weight"]).sum() / total_w)

    source_scores = (
        df.groupby("source")
        .apply(lambda g: np.average(g["raw_score"], weights=g["combined_weight"]))
        .round(4).to_dict()
    )

    return {
        "score":          round(score, 4),
        "total_articles": len(df),
        "source_scores":  source_scores,
        "positive_count": int((df["label"] == "positive").sum()),
        "negative_count": int((df["label"] == "negative").sum()),
        "neutral_count":  int((df["label"] == "neutral").sum()),
        "avg_confidence": round(float(df["confidence"].mean()), 4),
    }


def apply_signal_gate(score: float, blackout: dict) -> dict:
    from datetime import datetime, timezone
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    if blackout.get("blackout"):
        return {"signal": "FLAT", "score": score, "reason": f"BLACKOUT — {blackout['reason']}", "timestamp": ts, "armed": False}
    if score >= THRESHOLD:
        return {"signal": "BULLISH", "score": score, "reason": f"Score {score:+.4f} >= +{THRESHOLD} — Bullish bias", "timestamp": ts, "armed": True}
    if score <= -THRESHOLD:
        return {"signal": "BEARISH", "score": score, "reason": f"Score {score:+.4f} <= -{THRESHOLD} — Bearish bias", "timestamp": ts, "armed": True}
    return {"signal": "FLAT", "score": score, "reason": f"Score {score:+.4f} within +/-{THRESHOLD} band — No directional edge", "timestamp": ts, "armed": False}


def compute_theme_breakdown(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for theme, keywords in MACRO_THEMES.items():
        mask   = df["finbert_input"].str.lower().apply(lambda t: any(kw in t for kw in keywords))
        subset = df[mask]
        if subset.empty:
            continue
        w     = subset.get("combined_weight", pd.Series(np.ones(len(subset)), index=subset.index))
        score = float(np.average(subset["raw_score"], weights=w))
        rows.append({
            "theme":     theme,
            "articles":  len(subset),
            "score":     round(score, 4),
            "direction": "BULLISH" if score > 0.1 else ("BEARISH" if score < -0.1 else "NEUTRAL"),
        })
    return pd.DataFrame(rows).sort_values("score", ascending=False) if rows else pd.DataFrame()
