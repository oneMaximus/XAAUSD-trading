"""
Geopolitical event frequency analyzer — SPX edition.
Counts article mentions per known event cluster and computes per-event sentiment.
"""

import pandas as pd
import numpy as np

GEOPOLITICAL_EVENTS = {
    "US-China Trade War":      ["trade war", "tariff", "trade tension", "us china", "china trade", "trade deal", "trade policy", "import duty"],
    "Middle East Conflict":    ["middle east", "iran", "israel", "gaza", "hamas", "hezbollah", "red sea", "houthi", "beirut", "oil supply"],
    "Russia-Ukraine War":      ["russia", "ukraine", "war", "nato", "zelensky", "putin", "russian sanctions", "energy embargo"],
    "Taiwan Strait Tensions":  ["taiwan", "strait", "pla", "china invasion", "taiwanese", "chip supply", "tsmc"],
    "North Korea":             ["north korea", "kim jong", "dprk", "missile test", "nuclear"],
    "Fed Policy Pivot":        ["federal reserve", "fomc", "powell", "rate cut", "rate hike", "fed pivot", "quantitative"],
    "US Earnings Season":      ["earnings season", "earnings report", "quarterly results", "eps beat", "eps miss", "guidance cut", "profit warning"],
    "Banking / Credit Stress": ["bank failure", "credit stress", "banking crisis", "bank run", "fdic", "credit crunch", "loan default"],
    "US Fiscal / Debt Crisis": ["debt ceiling", "us debt", "fiscal cliff", "treasury default", "us deficit", "government shutdown"],
    "Oil / Energy Shock":      ["opec", "oil price", "energy crisis", "natural gas", "crude oil", "brent", "energy shock"],
    "Global Recession Risk":   ["recession", "economic slowdown", "gdp contraction", "stagflation", "hard landing", "growth scare"],
    "Big Tech Regulation":     ["antitrust", "tech regulation", "ftc", "doj tech", "data privacy", "ai regulation", "big tech fine"],
    "EU / Euro Area Crisis":   ["ecb", "euro crisis", "eurozone", "europe recession", "german recession", "eu sanctions"],
    "China Economic Slowdown": ["china slowdown", "china economy", "chinese growth", "pboc", "deflation china", "property crisis"],
}

RISK_EVENTS = {
    "US-China Trade War", "Middle East Conflict", "Russia-Ukraine War",
    "Taiwan Strait Tensions", "North Korea", "Banking / Credit Stress",
    "US Fiscal / Debt Crisis", "Oil / Energy Shock", "Global Recession Risk",
    "China Economic Slowdown",
}


def analyze_geopolitical_events(df: pd.DataFrame) -> pd.DataFrame:
    """
    For each geopolitical cluster, count articles and compute weighted sentiment.
    Returns a DataFrame sorted by article count descending.
    """
    if df.empty:
        return pd.DataFrame()

    rows = []
    for event_name, keywords in GEOPOLITICAL_EVENTS.items():
        mask  = df["finbert_input"].str.lower().apply(lambda t: any(kw in t for kw in keywords))
        subset = df[mask]
        count  = len(subset)
        if count == 0:
            continue
        w     = subset.get("combined_weight", pd.Series(np.ones(count), index=subset.index))
        score = float(np.average(subset["raw_score"], weights=w))
        rows.append({
            "event":     event_name,
            "articles":  count,
            "sentiment": round(score, 4),
            "direction": "BULLISH" if score > 0.05 else ("BEARISH" if score < -0.05 else "NEUTRAL"),
            "is_risk":   event_name in RISK_EVENTS,
        })

    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).sort_values("articles", ascending=False).reset_index(drop=True)


def count_total_geopolitical(geo_df: pd.DataFrame) -> int:
    if geo_df.empty:
        return 0
    return int(geo_df["articles"].sum())
