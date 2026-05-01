"""
News ingestion pipeline — SPX edition.
Fetches NewsAPI, Alpha Vantage, RSS feeds, and Forex Factory calendar.
"""

import os
import requests
import feedparser
import pandas as pd
import numpy as np
from datetime import datetime, timedelta, timezone
from dotenv import load_dotenv

load_dotenv(dotenv_path=os.path.join(os.path.dirname(__file__), "..", ".env"))

NEWSAPI_KEY       = os.getenv("NEWSAPI_KEY", "")
ALPHA_VANTAGE_KEY = os.getenv("ALPHA_VANTAGE_KEY", "")

SPX_KEYWORDS = [
    # Indices
    "S&P 500", "SPX", "S&P500", "SP500", "stock market", "equity market", "equities",
    "Dow Jones", "DJIA", "Nasdaq", "Russell 2000",
    # Fed & monetary policy
    "Federal Reserve", "the Fed", "Fed rate", "FOMC", "Jerome Powell", "Powell",
    "rate cut", "rate hike", "monetary policy", "quantitative tightening", "QT", "QE",
    # Macro data
    "inflation", "CPI", "core CPI", "PCE", "PPI",
    "NFP", "non-farm payroll", "GDP", "retail sales", "jobless claims", "unemployment",
    "consumer confidence", "ISM", "PMI", "durable goods",
    # Yields & dollar
    "treasury yield", "interest rates", "yield curve", "10-year yield", "2-year yield",
    "US dollar", "USD", "DXY",
    # Corporate earnings
    "earnings", "EPS", "revenue", "guidance", "profit warning", "quarterly results",
    "beats estimates", "misses estimates", "earnings season",
    # Big-cap movers (Fortune 500)
    "Apple", "Microsoft", "Amazon", "Alphabet", "Meta", "Tesla", "Nvidia",
    "JPMorgan", "Goldman Sachs", "Berkshire", "Exxon", "Chevron",
    # Geopolitics / risk
    "tariff", "trade war", "trade tension", "trade deal", "sanctions",
    "geopolitical risk", "geopolitical tension",
    "risk off", "risk-off", "risk appetite", "market crash", "equity selloff",
    # Market regime
    "recession", "economic slowdown", "soft landing", "hard landing",
    "bear market", "bull market", "correction", "rally", "volatility",
    # Sector themes
    "semiconductor", "tech sector", "AI", "artificial intelligence", "big tech",
    "banking sector", "financial sector", "energy sector", "oil price", "commodity",
    # M&A / corporate events
    "merger", "acquisition", "IPO", "buyback", "dividend", "layoffs",
]

RSS_FEEDS = {
    "Reuters Markets":   "https://feeds.reuters.com/reuters/businessNews",
    "Reuters Economy":   "https://feeds.reuters.com/reuters/economicNews",
    "Bloomberg Markets": "https://feeds.bloomberg.com/markets/news.rss",
    "FT Markets":        "https://www.ft.com/markets?format=rss",
    "MarketWatch":       "https://feeds.marketwatch.com/marketwatch/topstories/",
    "CNBC Business":     "https://www.cnbc.com/id/10001147/device/rss/rss.html",
    "WSJ Markets":       "https://feeds.wsj.com/wsj/xml/rss/3_7085.xml",
}

HIGH_IMPACT_EVENTS = [
    "Non-Farm Payrolls", "NFP", "CPI", "Core CPI", "PCE",
    "FOMC", "Fed Rate Decision", "Interest Rate", "GDP",
    "Unemployment Rate", "PPI", "Retail Sales", "ISM", "PMI",
    "Initial Jobless Claims", "Consumer Confidence", "Durable Goods",
]

SOURCE_WEIGHTS = {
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


def _mentions_spx(text: str) -> bool:
    text_lower = (text or "").lower()
    return any(kw.lower() in text_lower for kw in SPX_KEYWORDS)


def fetch_newsapi(since: str) -> list:
    if not NEWSAPI_KEY:
        return []
    query = "S&P 500 OR stock market OR Federal Reserve OR earnings OR recession OR inflation"
    params = {
        "q": query, "from": since, "sortBy": "publishedAt",
        "language": "en", "pageSize": 100, "apiKey": NEWSAPI_KEY,
    }
    articles = []
    try:
        resp = requests.get("https://newsapi.org/v2/everything", params=params, timeout=15)
        resp.raise_for_status()
        data = resp.json()
        for art in data.get("articles", []):
            title = art.get("title", "")
            desc  = art.get("description", "")
            if not _mentions_spx(f"{title} {desc}"):
                continue
            articles.append({
                "source": "NewsAPI", "title": title, "description": desc,
                "content": art.get("content", ""),
                "published_at": art.get("publishedAt", ""),
                "url": art.get("url", ""),
            })

        # Fallback — broader query if nothing found
        if not articles:
            params["q"] = "stock market OR equities OR SPX OR S&P OR Nasdaq OR earnings OR Fed"
            params["from"] = (datetime.now(timezone.utc) - timedelta(hours=168)).strftime("%Y-%m-%dT%H:%M:%SZ")
            params["sortBy"] = "relevancy"
            resp = requests.get("https://newsapi.org/v2/everything", params=params, timeout=15)
            resp.raise_for_status()
            for art in resp.json().get("articles", []):
                title = art.get("title", "")
                desc  = art.get("description", "")
                if not _mentions_spx(f"{title} {desc}"):
                    continue
                articles.append({
                    "source": "NewsAPI", "title": title, "description": desc,
                    "content": art.get("content", ""),
                    "published_at": art.get("publishedAt", ""),
                    "url": art.get("url", ""),
                })
    except Exception as e:
        print(f"[NewsAPI] ERROR: {e}")
    return articles


def fetch_alpha_vantage() -> list:
    if not ALPHA_VANTAGE_KEY:
        return []
    params = {
        "function": "NEWS_SENTIMENT",
        "topics": "economy_fiscal,economy_monetary,financial_markets,earnings",
        "sort": "LATEST", "limit": 50, "apikey": ALPHA_VANTAGE_KEY,
    }
    articles = []
    try:
        resp = requests.get("https://www.alphavantage.co/query", params=params, timeout=15)
        resp.raise_for_status()
        for item in resp.json().get("feed", []):
            title   = item.get("title", "")
            summary = item.get("summary", "")
            if not _mentions_spx(f"{title} {summary}"):
                continue
            articles.append({
                "source": "AlphaVantage", "title": title, "description": summary,
                "content": summary, "published_at": item.get("time_published", ""),
                "url": item.get("url", ""),
                "av_sentiment": item.get("overall_sentiment_score"),
            })
    except Exception as e:
        print(f"[AlphaVantage] ERROR: {e}")
    return articles


def fetch_rss_feeds(since_hours: int = 24) -> list:
    cutoff = datetime.now(timezone.utc) - timedelta(hours=since_hours)
    articles = []
    for feed_name, feed_url in RSS_FEEDS.items():
        try:
            feed = feedparser.parse(feed_url)
            for entry in feed.entries:
                title   = entry.get("title", "")
                summary = entry.get("summary", "")
                if not _mentions_spx(f"{title} {summary}"):
                    continue
                pub_time = None
                if hasattr(entry, "published_parsed") and entry.published_parsed:
                    pub_time = datetime(*entry.published_parsed[:6], tzinfo=timezone.utc)
                if pub_time and pub_time < cutoff:
                    continue
                articles.append({
                    "source": feed_name, "title": title, "description": summary,
                    "content": summary,
                    "published_at": pub_time.isoformat() if pub_time else "",
                    "url": entry.get("link", ""),
                })
        except Exception as e:
            print(f"[{feed_name}] ERROR: {e}")
    return articles


def fetch_forex_factory_calendar() -> pd.DataFrame:
    headers = {"User-Agent": "Mozilla/5.0"}
    events = []
    try:
        resp = requests.get(
            "https://nfs.faireconomy.media/ff_calendar_thisweek.json",
            headers=headers, timeout=15,
        )
        resp.raise_for_status()
        today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        for ev in resp.json():
            if ev.get("currency") != "USD":
                continue
            if ev.get("impact") not in ["High", "Medium"]:
                continue
            if ev.get("date", "")[:10] != today:
                continue
            title = ev.get("title", "")
            events.append({
                "event": title, "time_utc": ev.get("date", ""),
                "impact": ev.get("impact", ""),
                "forecast": ev.get("forecast", "N/A"),
                "previous": ev.get("previous", "N/A"),
                "is_spx_driver": any(kw.lower() in title.lower() for kw in HIGH_IMPACT_EVENTS),
            })
    except Exception as e:
        print(f"[ForexFactory] ERROR: {e}")
    return pd.DataFrame(events) if events else pd.DataFrame()


def check_blackout(ff_calendar: pd.DataFrame, window_minutes: int = 120) -> dict:
    status = {"blackout": False, "reason": None, "events": []}
    if ff_calendar.empty:
        return status
    now    = datetime.now(timezone.utc)
    cutoff = now + timedelta(minutes=window_minutes)
    for _, row in ff_calendar.iterrows():
        try:
            ev_time = pd.to_datetime(row["time_utc"], utc=True)
        except Exception:
            continue
        if now <= ev_time <= cutoff and row.get("is_spx_driver", False):
            status["blackout"] = True
            status["events"].append(
                f"{row['event']} at {ev_time.strftime('%H:%M UTC')} (Impact: {row['impact']})"
            )
    if status["blackout"]:
        status["reason"] = "High-impact macro event imminent — caution advised"
    return status


def build_dataframe(sources: list) -> pd.DataFrame:
    all_articles = [art for src in sources for art in src]
    if not all_articles:
        return pd.DataFrame()

    df = pd.DataFrame(all_articles)
    df["finbert_input"] = (
        df["title"].fillna("") + ". " + df["description"].fillna("")
    ).str.strip().str[:512]
    df = df[df["finbert_input"].str.len() > 20].copy()
    df = df.drop_duplicates(subset=["title"], keep="first").reset_index(drop=True)

    df["published_at"] = pd.to_datetime(df["published_at"], errors="coerce", utc=True)
    df = df.sort_values("published_at", ascending=False).reset_index(drop=True)

    # Recency weight: 6-hour half-life
    now = datetime.now(timezone.utc)
    df["age_hours"] = df["published_at"].apply(
        lambda t: (now - t).total_seconds() / 3600 if pd.notnull(t) else 24
    )
    decay_k = np.log(2) / 6.0
    df["recency_weight"] = np.exp(-decay_k * df["age_hours"])
    df["source_weight"]  = df["source"].map(SOURCE_WEIGHTS).fillna(0.65)

    return df


def run_pipeline(lookback_hours: int = 24) -> tuple:
    """Returns (articles_df, blackout_status, ff_calendar)."""
    since = (datetime.now(timezone.utc) - timedelta(hours=lookback_hours)).strftime("%Y-%m-%dT%H:%M:%SZ")

    newsapi_arts = fetch_newsapi(since)
    av_arts      = fetch_alpha_vantage()
    rss_arts     = fetch_rss_feeds(since_hours=lookback_hours)

    df          = build_dataframe([newsapi_arts, av_arts, rss_arts])
    ff_calendar = fetch_forex_factory_calendar()
    blackout    = check_blackout(ff_calendar)

    return df, blackout, ff_calendar
