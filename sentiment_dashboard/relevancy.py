"""
Article relevancy scorer — SPX edition.
Two ranked views:
  1. By Recency   — newest first
  2. By Relevancy — source credibility + keyword density + FinBERT confidence + theme match
"""

import numpy as np
import pandas as pd
from finbert_scorer import MACRO_THEMES

SOURCE_CREDIBILITY = {
    "Bloomberg Markets": 1.00,
    "WSJ Markets":       0.98,
    "Reuters Markets":   0.95,
    "Reuters Economy":   0.95,
    "FT Markets":        0.90,
    "CNBC Business":     0.85,
    "MarketWatch":       0.80,
    "AlphaVantage":      0.75,
    "NewsAPI":           0.70,
}

SPX_KEYWORDS_SHORT = [
    "s&p", "spx", "stock market", "equities", "nasdaq", "dow",
    "fed", "fomc", "inflation", "cpi", "pce", "dollar", "yield", "treasury",
    "tariff", "trade war", "geopolit", "recession", "nfp", "payroll", "gdp",
    "powell", "earnings", "eps", "revenue", "guidance", "tech", "nvidia",
    "apple", "microsoft", "amazon", "meta", "tesla", "semiconductor", "ai",
    "rate cut", "rate hike", "bear market", "bull market", "correction", "rally",
    "oil", "opec", "vix", "volatility", "buyback", "merger",
]


def _keyword_density(text: str) -> float:
    hits = sum(1 for kw in SPX_KEYWORDS_SHORT if kw in text.lower())
    return min(hits / len(SPX_KEYWORDS_SHORT), 1.0)


def _theme_match_count(text: str) -> int:
    t = text.lower()
    return sum(1 for kws in MACRO_THEMES.values() if any(kw in t for kw in kws))


def compute_relevancy_score(df: pd.DataFrame) -> pd.DataFrame:
    """
    Adds a `relevancy_score` column (0-1).
    Weights:
      Source credibility : 20%
      Keyword density    : 30%
      FinBERT confidence : 30%
      Theme match count  : 20%
    """
    df = df.copy()
    df["src_cred"]    = df["source"].map(SOURCE_CREDIBILITY).fillna(0.65)
    df["kw_density"]  = df["finbert_input"].apply(_keyword_density)
    df["theme_count"] = df["finbert_input"].apply(_theme_match_count)
    df["theme_norm"]  = df["theme_count"] / max(len(MACRO_THEMES), 1)

    df["relevancy_score"] = (
        0.20 * df["src_cred"]
        + 0.30 * df["kw_density"]
        + 0.30 * df["confidence"]
        + 0.20 * df["theme_norm"]
    ).round(4)
    return df


def ranked_by_recency(df: pd.DataFrame) -> pd.DataFrame:
    return df.sort_values("published_at", ascending=False).reset_index(drop=True)


def ranked_by_relevancy(df: pd.DataFrame) -> pd.DataFrame:
    if "relevancy_score" not in df.columns:
        df = compute_relevancy_score(df)
    return df.sort_values("relevancy_score", ascending=False).reset_index(drop=True)
