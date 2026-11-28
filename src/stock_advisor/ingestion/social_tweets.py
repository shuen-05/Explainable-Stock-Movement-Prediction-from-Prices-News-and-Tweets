"""Ingestion and privacy scrubbing for public Hugging Face stock tweet corpora."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd
import requests

from stock_advisor.utils.privacy import is_spam_cashtag_post, scrub_social_text

KHAI_URL = (
    "https://huggingface.co/datasets/khaihernlow/stock-tweets-for-sentiment-analysis-and-prediction"
    "/resolve/main/data/stock_tweets.jsonl"
)
AKKERMAN_2020_URL = (
    "https://huggingface.co/datasets/StephanAkkerman/stock-market-tweets-data"
    "/resolve/main/stock-market-tweets-data.csv"
)
AKKERMAN_2023_URL = (
    "https://huggingface.co/datasets/StephanAkkerman/financial-tweets-stocks"
    "/resolve/main/stock.csv"
)

_CASHTAG_FINDER = re.compile(r"\$([A-Za-z]{1,6})\b")


def _download_cached(url: str, cache_path: Path) -> Path:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    if cache_path.exists() and cache_path.stat().st_size > 0:
        return cache_path
    with requests.get(url, stream=True, timeout=60, allow_redirects=True) as resp:
        resp.raise_for_status()
        tmp = cache_path.with_suffix(cache_path.suffix + ".part")
        with tmp.open("wb") as f:
            for chunk in resp.iter_content(chunk_size=1_048_576):
                if chunk:
                    f.write(chunk)
        tmp.replace(cache_path)
    return cache_path


def _extract_cohort_tickers(
    text: str,
    allowed_set: set[str],
    aliases: dict[str, str],
) -> list[str]:
    found: set[str] = set()
    for m in _CASHTAG_FINDER.finditer(text):
        sym = aliases.get(m.group(1).upper(), m.group(1).upper())
        if sym in allowed_set:
            found.add(sym)
    return sorted(found)


def fetch_cohort_tweets(
    tickers: list[str],
    symbol_aliases: dict[str, str] | None = None,
    cache_dir: Path | None = None,
    out_path: Path | None = None,
) -> pd.DataFrame:
    """Load, filter, anonymize, and combine public cashtag tweets for the target cohort."""
    symbol_aliases = {k.upper(): v.upper() for k, v in (symbol_aliases or {}).items()}
    allowed = {t.upper() for t in tickers}
    cache_dir = cache_dir or Path("data/raw/tweets/cache")

    records: list[dict] = []

    # 1. khaihernlow/stock-tweets-for-sentiment-analysis-and-prediction (2021-2022)
    p1 = _download_cached(KHAI_URL, cache_dir / "khaihernlow_stock_tweets.jsonl")
    with p1.open("r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            raw_text = str(obj.get("Tweet", ""))
            if is_spam_cashtag_post(raw_text):
                continue
            stock_sym = str(obj.get("Stock Name", "")).strip().upper()
            stock_sym = symbol_aliases.get(stock_sym, stock_sym)
            matched = [stock_sym] if stock_sym in allowed else _extract_cohort_tickers(
                raw_text, allowed, symbol_aliases
            )
            if not matched:
                continue
            clean = scrub_social_text(raw_text)
            if len(clean) < 8:
                continue
            for sym in matched:
                records.append(
                    {
                        "published_raw": obj.get("Date"),
                        "ticker": sym,
                        "text": clean,
                        "source": "hf_khaihernlow",
                    }
                )

    # 2. StephanAkkerman/stock-market-tweets-data (2020)
    p2 = _download_cached(AKKERMAN_2020_URL, cache_dir / "akkerman_2020_tweets.csv")
    for chunk in pd.read_csv(
        p2, usecols=["created_at", "text"], chunksize=100_000, on_bad_lines="skip"
    ):
        for row in chunk.itertuples(index=False):
            raw_text = str(row.text)
            if is_spam_cashtag_post(raw_text):
                continue
            matched = _extract_cohort_tickers(raw_text, allowed, symbol_aliases)
            if not matched:
                continue
            clean = scrub_social_text(raw_text)
            if len(clean) < 8:
                continue
            for sym in matched:
                records.append(
                    {
                        "published_raw": row.created_at,
                        "ticker": sym,
                        "text": clean,
                        "source": "hf_akkerman_2020",
                    }
                )

    # 3. StephanAkkerman/financial-tweets-stocks (2021-2023+)
    p3 = _download_cached(AKKERMAN_2023_URL, cache_dir / "akkerman_financial_tweets.csv")
    for chunk in pd.read_csv(
        p3, usecols=["timestamp", "description"], chunksize=50_000, on_bad_lines="skip"
    ):
        for row in chunk.itertuples(index=False):
            raw_text = str(row.description)
            if is_spam_cashtag_post(raw_text):
                continue
            matched = _extract_cohort_tickers(raw_text, allowed, symbol_aliases)
            if not matched:
                continue
            clean = scrub_social_text(raw_text)
            if len(clean) < 8:
                continue
            for sym in matched:
                records.append(
                    {
                        "published_raw": row.timestamp,
                        "ticker": sym,
                        "text": clean,
                        "source": "hf_akkerman_financial",
                    }
                )

    if not records:
        df = pd.DataFrame(columns=["published_utc", "is_date_only", "ticker", "text", "source"])
    else:
        df = pd.DataFrame(records)
        df["published_utc"] = pd.to_datetime(df["published_raw"], utc=True, errors="coerce")
        df = df.dropna(subset=["published_utc"]).drop(columns=["published_raw"]).copy()
        df["is_date_only"] = False
        df = df.drop_duplicates(subset=["ticker", "published_utc", "text"])
        df = df.sort_values(["ticker", "published_utc"]).reset_index(drop=True)

    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(out_path, index=False)

    return df
