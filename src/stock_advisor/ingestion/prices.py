"""Historical OHLCV ingestion via yfinance aligned to NYSE trading sessions."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import yfinance as yf

from stock_advisor.features.alignment import MarketSessionAligner


def _normalize_yf_dataframe(df: pd.DataFrame, ticker: str) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(columns=["date", "ticker", "open", "high", "low", "close", "volume"])

    if isinstance(df.columns, pd.MultiIndex):
        df = df.copy()
        df.columns = [c[0] for c in df.columns]

    df = df.reset_index()
    col_map = {c: str(c).strip().lower() for c in df.columns}
    df = df.rename(columns=col_map)
    date_col = "date" if "date" in df.columns else "datetime"

    out = pd.DataFrame(
        {
            "date": pd.to_datetime(df[date_col]).dt.tz_localize(None).dt.normalize().dt.as_unit("ns"),
            "ticker": ticker,
            "open": pd.to_numeric(df["open"], errors="coerce"),
            "high": pd.to_numeric(df["high"], errors="coerce"),
            "low": pd.to_numeric(df["low"], errors="coerce"),
            "close": pd.to_numeric(df["close"], errors="coerce"),
            "volume": pd.to_numeric(df["volume"], errors="coerce").fillna(0.0),
        }
    )
    return out


def fetch_cohort_prices(
    tickers: list[str],
    start_date: str,
    end_date: str | None = None,
    out_path: Path | None = None,
    aligner: MarketSessionAligner | None = None,
) -> pd.DataFrame:
    """Download adjusted daily OHLCV for cohort tickers and validate NYSE session alignment."""
    aligner = aligner or MarketSessionAligner()
    frames: list[pd.DataFrame] = []

    for ticker in tickers:
        raw = yf.download(
            ticker,
            start=start_date,
            end=end_date,
            auto_adjust=True,
            progress=False,
            threads=False,
        )
        norm = _normalize_yf_dataframe(raw, ticker=ticker)
        if norm.empty:
            raise RuntimeError(f"yfinance returned empty OHLCV dataframe for {ticker}")
        frames.append(norm)

    combined = pd.concat(frames, ignore_index=True)
    combined = combined[combined["date"].isin(aligner.session_dates)].copy()
    combined = combined.dropna(subset=["open", "high", "low", "close"])
    combined = combined[(combined["close"] > 0) & (combined["open"] > 0)]
    combined = combined.drop_duplicates(subset=["ticker", "date"]).sort_values(["ticker", "date"])
    combined = combined.reset_index(drop=True)

    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        combined.to_parquet(out_path, index=False)

    return combined
