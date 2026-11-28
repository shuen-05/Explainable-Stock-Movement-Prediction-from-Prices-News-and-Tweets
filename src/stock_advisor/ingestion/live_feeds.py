"""Live market, news, and social stream adapters returning training-identical schemas."""

from __future__ import annotations

import os
from datetime import datetime, timedelta, timezone

import pandas as pd
import requests
import yfinance as yf

from stock_advisor.ingestion.prices import _normalize_yf_dataframe
from stock_advisor.utils.privacy import is_spam_cashtag_post, scrub_social_text


def fetch_live_prices(ticker: str, lookback_calendar_days: int = 120) -> pd.DataFrame:
    """Fetch recent OHLCV bars for live inference (default 120 calendar days >= 60 trading days)."""
    end_dt = datetime.now(timezone.utc) + timedelta(days=1)
    start_dt = end_dt - timedelta(days=lookback_calendar_days)
    raw = yf.download(
        ticker,
        start=start_dt.strftime("%Y-%m-%d"),
        end=end_dt.strftime("%Y-%m-%d"),
        auto_adjust=True,
        progress=False,
        threads=False,
    )
    return _normalize_yf_dataframe(raw, ticker=ticker)


def fetch_live_news(ticker: str, days_back: int = 45) -> pd.DataFrame:
    """Fetch recent news via Finnhub (if configured) -> Alpaca (if configured) -> yfinance fallback."""
    now = datetime.now(timezone.utc)
    start = now - timedelta(days=days_back)
    rows: list[dict] = []

    finnhub_key = os.getenv("FINNHUB_API_KEY", "").strip()
    if finnhub_key:
        try:
            resp = requests.get(
                "https://finnhub.io/api/v1/company-news",
                params={
                    "symbol": ticker,
                    "from": start.strftime("%Y-%m-%d"),
                    "to": now.strftime("%Y-%m-%d"),
                    "token": finnhub_key,
                },
                timeout=15,
            )
            if resp.ok:
                for item in resp.json():
                    ts = pd.to_datetime(item.get("datetime"), unit="s", utc=True, errors="coerce")
                    title = str(item.get("headline", "")).strip()
                    if pd.notna(ts) and title:
                        rows.append(
                            {
                                "published_utc": ts,
                                "is_date_only": False,
                                "ticker": ticker,
                                "title": title,
                                "summary": str(item.get("summary", "")).strip(),
                                "publisher": str(item.get("source", "")).strip(),
                                "url": str(item.get("url", "")).strip(),
                                "source_file": "finnhub_live",
                            }
                        )
        except Exception:
            pass

    if not rows:
        alpaca_key = os.getenv("ALPACA_API_KEY", "").strip()
        alpaca_sec = os.getenv("ALPACA_SECRET_KEY", "").strip()
        if alpaca_key and alpaca_sec:
            try:
                resp = requests.get(
                    "https://data.alpaca.markets/v1beta1/news",
                    headers={
                        "APCA-API-KEY-ID": alpaca_key,
                        "APCA-API-SECRET-KEY": alpaca_sec,
                    },
                    params={
                        "symbols": ticker,
                        "start": start.isoformat(),
                        "end": now.isoformat(),
                        "limit": 50,
                    },
                    timeout=15,
                )
                if resp.ok:
                    for item in resp.json().get("news", []):
                        ts = pd.to_datetime(item.get("created_at"), utc=True, errors="coerce")
                        title = str(item.get("headline", "")).strip()
                        if pd.notna(ts) and title:
                            rows.append(
                                {
                                    "published_utc": ts,
                                    "is_date_only": False,
                                    "ticker": ticker,
                                    "title": title,
                                    "summary": str(item.get("summary", "")).strip(),
                                    "publisher": str(item.get("source", "")).strip(),
                                    "url": str(item.get("url", "")).strip(),
                                    "source_file": "alpaca_live",
                                }
                            )
            except Exception:
                pass

    if not rows:
        try:
            news_items = yf.Ticker(ticker).news or []
            for item in news_items:
                content = item.get("content", item)
                title = str(content.get("title") or item.get("title") or "").strip()
                pub_raw = content.get("pubDate") or item.get("providerPublishTime")
                ts = (
                    pd.to_datetime(pub_raw, unit="s", utc=True, errors="coerce")
                    if isinstance(pub_raw, (int, float))
                    else pd.to_datetime(pub_raw, utc=True, errors="coerce")
                )
                if pd.notna(ts) and title:
                    rows.append(
                        {
                            "published_utc": ts,
                            "is_date_only": False,
                            "ticker": ticker,
                            "title": title,
                            "summary": str(content.get("summary", "")).strip(),
                            "publisher": str(
                                (content.get("provider") or {}).get("displayName")
                                or item.get("publisher")
                                or ""
                            ).strip(),
                            "url": str(
                                (content.get("canonicalUrl") or {}).get("url")
                                or item.get("link")
                                or ""
                            ).strip(),
                            "source_file": "yfinance_live",
                        }
                    )
        except Exception:
            pass

    if not rows:
        return pd.DataFrame(
            columns=[
                "published_utc",
                "is_date_only",
                "ticker",
                "title",
                "summary",
                "publisher",
                "url",
                "source_file",
            ]
        )
    df = pd.DataFrame(rows).drop_duplicates(subset=["ticker", "published_utc", "title"])
    return df.sort_values("published_utc").reset_index(drop=True)


def fetch_live_social(ticker: str, limit: int = 30) -> pd.DataFrame:
    """Fetch recent StockTwits cashtag messages with privacy scrubbing and graceful degradation."""
    rows: list[dict] = []
    try:
        resp = requests.get(
            f"https://api.stocktwits.com/api/2/streams/symbol/{ticker}.json",
            headers={"User-Agent": "Mozilla/5.0"},
            timeout=10,
        )
        if resp.ok:
            messages = resp.json().get("messages", [])[:limit]
            for msg in messages:
                raw_text = str(msg.get("body", ""))
                if is_spam_cashtag_post(raw_text):
                    continue
                clean = scrub_social_text(raw_text)
                ts = pd.to_datetime(msg.get("created_at"), utc=True, errors="coerce")
                if pd.notna(ts) and len(clean) >= 8:
                    rows.append(
                        {
                            "published_utc": ts,
                            "is_date_only": False,
                            "ticker": ticker,
                            "text": clean,
                            "source": "stocktwits_live",
                        }
                    )
    except Exception:
        pass

    if not rows:
        return pd.DataFrame(columns=["published_utc", "is_date_only", "ticker", "text", "source"])
    df = pd.DataFrame(rows).drop_duplicates(subset=["ticker", "published_utc", "text"])
    return df.sort_values("published_utc").reset_index(drop=True)
