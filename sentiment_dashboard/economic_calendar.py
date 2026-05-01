"""
Economic Calendar module.

Sources (all free / already-keyed):
  1. Forex Factory JSON   — economic data events this + next week (no key)
  2. Alpha Vantage        — S&P 500 earnings calendar (existing key)
  3. Hardcoded schedule   — FOMC, ECB, BoE, BoJ, G7/G20, Jackson Hole, NATO, Davos
  4. NewsAPI radar        — geopolitical event detection (existing key)
"""

import os
import io
import requests
import pandas as pd
from datetime import datetime, date, timedelta, timezone
from dotenv import load_dotenv

load_dotenv(dotenv_path=os.path.join(os.path.dirname(__file__), "..", ".env"))

NEWSAPI_KEY       = os.getenv("NEWSAPI_KEY", "")
ALPHA_VANTAGE_KEY = os.getenv("ALPHA_VANTAGE_KEY", "")

# ── Impact colours (for UI) ────────────────────────────────────────────────────
IMPACT_META = {
    "Critical":   {"color": "#c62828", "bg": "rgba(198,40,40,0.15)",  "icon": "🔴"},
    "High":       {"color": "#e53935", "bg": "rgba(229,57,53,0.12)",  "icon": "🔴"},
    "Medium":     {"color": "#f57c00", "bg": "rgba(245,124,0,0.12)",  "icon": "🟡"},
    "Low":        {"color": "#558b2f", "bg": "rgba(85,139,47,0.10)",  "icon": "🟢"},
    "Geopolitical":{"color":"#7b1fa2","bg": "rgba(123,31,162,0.12)", "icon": "🟣"},
    "Earnings":   {"color": "#1565c0", "bg": "rgba(21,101,192,0.12)", "icon": "🔵"},
    "Central Bank":{"color":"#00838f","bg": "rgba(0,131,143,0.12)",  "icon": "🏦"},
}

# ── FOMC 2025–2026 (decision day = second day of meeting) ─────────────────────
FOMC_SCHEDULE = [
    # 2025
    "2025-01-29", "2025-03-19", "2025-05-07", "2025-06-18",
    "2025-07-30", "2025-09-17", "2025-10-29", "2025-12-10",
    # 2026
    "2026-01-28", "2026-03-18", "2026-04-29", "2026-06-17",
    "2026-07-29", "2026-09-16", "2026-10-28", "2026-12-09",
    # 2027 (if planning ahead)
    "2027-01-27", "2027-03-17", "2027-05-05", "2027-06-16",
]

# ── Hardcoded major annual events ─────────────────────────────────────────────
# Dates are approximate — always verify against official sources.
# Format: (date_str YYYY-MM-DD, event_name, type, impact, detail)
KNOWN_EVENTS = [
    # ── Fed / Central Banks ──────────────────────────────────────────────────
    ("2026-08-27", "Jackson Hole Symposium — Day 1", "Central Bank", "Critical",
     "Fed Chair keynote expected. Markets move sharply on policy signals."),
    ("2026-08-28", "Jackson Hole Symposium — Day 2", "Central Bank", "High", ""),
    # ECB rate decisions (approximate 6-week cadence for 2026)
    ("2026-01-30", "ECB Rate Decision",  "Central Bank", "High", ""),
    ("2026-03-06", "ECB Rate Decision",  "Central Bank", "High", ""),
    ("2026-04-17", "ECB Rate Decision",  "Central Bank", "High", ""),
    ("2026-06-05", "ECB Rate Decision",  "Central Bank", "High", ""),
    ("2026-07-24", "ECB Rate Decision",  "Central Bank", "High", ""),
    ("2026-09-11", "ECB Rate Decision",  "Central Bank", "High", ""),
    ("2026-10-30", "ECB Rate Decision",  "Central Bank", "High", ""),
    ("2026-12-18", "ECB Rate Decision",  "Central Bank", "High", ""),
    # BoE (Bank of England — 8 meetings/year)
    ("2026-02-05", "BoE Rate Decision",  "Central Bank", "Medium", ""),
    ("2026-03-19", "BoE Rate Decision",  "Central Bank", "Medium", ""),
    ("2026-05-07", "BoE Rate Decision",  "Central Bank", "Medium", ""),
    ("2026-06-18", "BoE Rate Decision",  "Central Bank", "Medium", ""),
    ("2026-08-06", "BoE Rate Decision",  "Central Bank", "Medium", ""),
    ("2026-09-17", "BoE Rate Decision",  "Central Bank", "Medium", ""),
    ("2026-11-05", "BoE Rate Decision",  "Central Bank", "Medium", ""),
    ("2026-12-17", "BoE Rate Decision",  "Central Bank", "Medium", ""),
    # BoJ (Bank of Japan)
    ("2026-01-23", "BoJ Rate Decision",  "Central Bank", "Medium", ""),
    ("2026-03-19", "BoJ Rate Decision",  "Central Bank", "Medium", ""),
    ("2026-04-30", "BoJ Rate Decision",  "Central Bank", "Medium", ""),
    ("2026-06-18", "BoJ Rate Decision",  "Central Bank", "Medium", ""),
    ("2026-07-30", "BoJ Rate Decision",  "Central Bank", "Medium", ""),
    ("2026-09-17", "BoJ Rate Decision",  "Central Bank", "Medium", ""),
    ("2026-10-29", "BoJ Rate Decision",  "Central Bank", "Medium", ""),
    ("2026-12-17", "BoJ Rate Decision",  "Central Bank", "Medium", ""),
    # ── Geopolitical / Policy ─────────────────────────────────────────────────
    ("2026-01-19", "World Economic Forum (Davos) — Day 1", "Geopolitical", "High",
     "Global leaders, CEOs and central bankers discuss macro outlook."),
    ("2026-01-23", "World Economic Forum (Davos) — Final Day", "Geopolitical", "Medium", ""),
    ("2026-06-11", "G7 Summit — Day 1", "Geopolitical", "Critical",
     "G7 leaders discuss trade, security, and global economic coordination."),
    ("2026-06-12", "G7 Summit — Day 2", "Geopolitical", "High", ""),
    ("2026-06-13", "G7 Summit — Final Day", "Geopolitical", "High",
     "Joint communique released — watch for trade/tariff language."),
    ("2026-10-22", "G20 Summit — Day 1", "Geopolitical", "Critical",
     "G20 leaders on global growth, trade policy, and climate."),
    ("2026-10-23", "G20 Summit — Day 2", "Geopolitical", "High", ""),
    ("2026-07-08", "NATO Summit — Day 1", "Geopolitical", "High",
     "Defence spending and Ukraine discussed. USD/EUR sensitive."),
    ("2026-07-09", "NATO Summit — Day 2", "Geopolitical", "Medium", ""),
    ("2026-09-15", "UN General Assembly — Opening Week", "Geopolitical", "Medium",
     "World leaders address global crises. Risk-off sentiment possible."),
    # ── US Government / Fiscal ────────────────────────────────────────────────
    ("2026-01-20", "US Presidential Inauguration / State of Union (approx)", "Geopolitical", "High",
     "Policy priorities announced. Market-moving for fiscal and trade outlook."),
    ("2026-02-10", "US Federal Budget Proposal", "Geopolitical", "Medium",
     "White House budget sent to Congress. Watch for defence/spending signals."),
]

# Fortune 500 tickers to watch for earnings (the most market-moving)
MEGA_CAP_TICKERS = [
    "AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "META", "TSLA", "BRK.B",
    "JPM", "V", "UNH", "XOM", "JNJ", "WMT", "MA", "HD", "BAC", "AVGO",
    "PG", "ABBV", "KO", "MRK", "CVX", "COST", "LLY", "CRM", "TMO",
    "ACN", "MCD", "CSCO", "ABT", "NKE", "DIS", "ADBE", "NFLX",
    "GS", "MS", "C", "WFC",   # major banks
    "AMD", "INTC", "QCOM",    # semis
    "SPY", "QQQ",             # ETF earnings (skip these)
]


# ── Forex Factory ──────────────────────────────────────────────────────────────

def _fetch_ff(url: str) -> list:
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
    try:
        resp = requests.get(url, headers=headers, timeout=15)
        resp.raise_for_status()
        return resp.json()
    except Exception as e:
        print(f"[FF] {url} error: {e}")
        return []


def fetch_forex_factory(weeks: int = 2) -> pd.DataFrame:
    """
    Fetch Forex Factory economic events for this week and optionally next week.
    Filters for High / Medium impact USD events plus major non-USD central bank moves.
    """
    urls = ["https://nfs.faireconomy.media/ff_calendar_thisweek.json"]
    if weeks >= 2:
        urls.append("https://nfs.faireconomy.media/ff_calendar_nextweek.json")

    rows = []
    for url in urls:
        for ev in _fetch_ff(url):
            impact  = ev.get("impact", "Low")
            curr    = ev.get("currency", "")
            title   = ev.get("title", "")

            # Keep: USD high/medium OR major central bank decisions in any currency
            is_cb = any(kw in title for kw in ["Rate Decision", "Rate Statement", "Rate Vote", "Rate"])
            if curr == "USD" and impact in ("High", "Medium"):
                pass
            elif is_cb and impact in ("High", "Medium"):
                pass
            else:
                continue

            try:
                event_dt = pd.to_datetime(ev.get("date", ""), utc=True)
            except Exception:
                continue

            rows.append({
                "date":        event_dt.date(),
                "datetime":    event_dt,
                "time_utc":    event_dt.strftime("%H:%M") if event_dt.hour + event_dt.minute > 0 else "All Day",
                "event":       title,
                "currency":    curr,
                "impact":      impact,
                "forecast":    ev.get("forecast", "—"),
                "previous":    ev.get("previous", "—"),
                "type":        "Central Bank" if is_cb else "Economic Data",
                "detail":      f"Forecast: {ev.get('forecast','—')} | Prev: {ev.get('previous','—')}",
                "source":      "Forex Factory",
            })

    df = pd.DataFrame(rows) if rows else pd.DataFrame()
    return df


# ── Alpha Vantage earnings calendar ───────────────────────────────────────────

def fetch_earnings_week(horizon_days: int = 14) -> pd.DataFrame:
    """Fetch upcoming earnings from Alpha Vantage EARNINGS_CALENDAR endpoint."""
    if not ALPHA_VANTAGE_KEY:
        return pd.DataFrame()
    url = (
        f"https://www.alphavantage.co/query"
        f"?function=EARNINGS_CALENDAR&horizon=3month&apikey={ALPHA_VANTAGE_KEY}"
    )
    try:
        resp = requests.get(url, timeout=20)
        resp.raise_for_status()
        df = pd.read_csv(io.StringIO(resp.text))
        df.columns = [c.lower() for c in df.columns]

        if "reportdate" not in df.columns:
            return pd.DataFrame()

        df["date"] = pd.to_datetime(df["reportdate"], errors="coerce").dt.date
        today = date.today()
        cutoff = today + timedelta(days=horizon_days)
        df = df[(df["date"] >= today) & (df["date"] <= cutoff)].copy()

        # Filter for mega-caps only — rest would clutter the calendar
        if "symbol" in df.columns:
            df = df[df["symbol"].isin(MEGA_CAP_TICKERS)]

        if df.empty:
            return pd.DataFrame()

        df["event"]    = df.apply(
            lambda r: f"{r.get('name', r.get('symbol','?'))} ({r.get('symbol','')}) Earnings", axis=1
        )
        df["impact"]   = "Earnings"
        df["type"]     = "Earnings"
        df["time_utc"] = df.get("time", "Before Market").fillna("Before Market") if "time" in df.columns else "Before Market"
        df["detail"]   = df.apply(
            lambda r: f"EPS Est: {r.get('estimate','—')} | Currency: {r.get('currency','USD')}", axis=1
        )
        df["source"]   = "Alpha Vantage"
        df["currency"] = "USD"
        df["forecast"] = df.get("estimate", "—")
        df["previous"] = "—"
        df["datetime"] = pd.to_datetime(df["date"].astype(str), utc=True)

        return df[["date","datetime","time_utc","event","currency","impact","type",
                   "forecast","previous","detail","source"]]
    except Exception as e:
        print(f"[Earnings] ERROR: {e}")
        return pd.DataFrame()


# ── NewsAPI geopolitical radar ─────────────────────────────────────────────────

GEOPOLITICAL_QUERIES = [
    'scheduled summit diplomatic talks trade negotiations next week',
    'FOMC Federal Reserve speech testimony Powell',
    'NATO G7 G20 UN meeting scheduled',
    'trade war tariff announcement scheduled',
    'government shutdown debt ceiling vote scheduled',
]


def fetch_geopolitical_radar(days_ahead: int = 10) -> list:
    """
    Soft geopolitical radar — NewsAPI search for articles about upcoming events.
    Returns a list of detected event strings (not structured calendar entries).
    """
    if not NEWSAPI_KEY:
        return []

    today   = datetime.now(timezone.utc).date()
    from_dt = today.strftime("%Y-%m-%d")

    detected = []
    seen_titles = set()

    for query in GEOPOLITICAL_QUERIES[:3]:   # limit to 3 queries to save API calls
        try:
            resp = requests.get(
                "https://newsapi.org/v2/everything",
                params={
                    "q": query, "from": from_dt, "sortBy": "relevancy",
                    "language": "en", "pageSize": 5, "apiKey": NEWSAPI_KEY,
                },
                timeout=12,
            )
            resp.raise_for_status()
            for art in resp.json().get("articles", []):
                title = (art.get("title") or "").strip()
                url   = art.get("url", "")
                pub   = art.get("publishedAt", "")[:10]
                if title and title not in seen_titles and len(title) > 20:
                    seen_titles.add(title)
                    detected.append({"title": title, "url": url, "published": pub})
        except Exception as e:
            print(f"[GeoRadar] {e}")

    return detected[:12]   # cap at 12 articles


# ── Hardcoded known events ─────────────────────────────────────────────────────

def _known_events_this_fortnight() -> pd.DataFrame:
    """
    Return hardcoded major events falling in the next 14 days
    (FOMC, G7, G20, Jackson Hole, ECB, BoE, BoJ, etc.).
    """
    today   = date.today()
    cutoff  = today + timedelta(days=21)
    rows    = []

    # FOMC dates
    for ds in FOMC_SCHEDULE:
        d = date.fromisoformat(ds)
        if today <= d <= cutoff:
            rows.append({
                "date":     d,
                "datetime": pd.Timestamp(ds, tz="UTC"),
                "time_utc": "14:00",  # Fed typically announces at 14:00 ET = 19:00 UTC; adjust if needed
                "event":    "FOMC Rate Decision",
                "currency": "USD",
                "impact":   "Critical",
                "type":     "Central Bank",
                "forecast": "—",
                "previous": "—",
                "detail":   "Federal Reserve interest rate decision + press conference. Extreme market volatility expected.",
                "source":   "Federal Reserve Schedule",
            })
            # Also add prep day (day before)
            prep = d - timedelta(days=1)
            if today <= prep <= cutoff:
                rows.append({
                    "date":     prep,
                    "datetime": pd.Timestamp(prep.isoformat(), tz="UTC"),
                    "time_utc": "All Day",
                    "event":    "FOMC Meeting — Day 1 (no decision)",
                    "currency": "USD",
                    "impact":   "High",
                    "type":     "Central Bank",
                    "forecast": "—",
                    "previous": "—",
                    "detail":   "Two-day FOMC meeting begins. Rate decision tomorrow.",
                    "source":   "Federal Reserve Schedule",
                })

    # Other known events
    for ds, ev_name, ev_type, ev_impact, ev_detail in KNOWN_EVENTS:
        d = date.fromisoformat(ds)
        if today <= d <= cutoff:
            rows.append({
                "date":     d,
                "datetime": pd.Timestamp(ds, tz="UTC"),
                "time_utc": "All Day",
                "event":    ev_name,
                "currency": "—",
                "impact":   ev_impact if ev_impact != "Geopolitical" else "High",
                "type":     ev_type,
                "forecast": "—",
                "previous": "—",
                "detail":   ev_detail,
                "source":   "Known Schedule",
            })

    return pd.DataFrame(rows) if rows else pd.DataFrame()


# ── Master calendar builder ────────────────────────────────────────────────────

def build_calendar(weeks: int = 2) -> dict:
    """
    Returns a dict with keys:
      "events_df"   : full merged DataFrame sorted by date
      "by_date"     : dict[date -> list of event dicts] for the week view
      "geo_radar"   : list of NewsAPI-detected geopolitical event articles
      "date_range"  : (start_date, end_date)
    """
    frames = []

    ff_df       = fetch_forex_factory(weeks=weeks)
    earnings_df = fetch_earnings_week()
    known_df    = _known_events_this_fortnight()

    for df in [ff_df, earnings_df, known_df]:
        if not df.empty:
            frames.append(df)

    geo_radar = fetch_geopolitical_radar()

    if not frames:
        return {
            "events_df":  pd.DataFrame(),
            "by_date":    {},
            "geo_radar":  geo_radar,
            "date_range": (date.today(), date.today() + timedelta(days=14)),
        }

    merged = pd.concat(frames, ignore_index=True)
    merged = merged.sort_values("date").reset_index(drop=True)

    # Remove duplicates (same event + same date)
    merged = merged.drop_duplicates(subset=["date","event"], keep="first")

    # Build by-date index
    today  = date.today()
    end_dt = today + timedelta(days=weeks * 7)
    by_date: dict = {}
    for _, row in merged.iterrows():
        d = row["date"]
        if today <= d <= end_dt:
            by_date.setdefault(d, []).append(row.to_dict())

    return {
        "events_df":  merged,
        "by_date":    by_date,
        "geo_radar":  geo_radar,
        "date_range": (today, end_dt),
    }
