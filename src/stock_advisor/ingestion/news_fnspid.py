"""Surgical HTTP Range slicer for Zihan1004/FNSPID financial news on Hugging Face."""

from __future__ import annotations

import csv
import io
import json
import re
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import requests
from tqdm import tqdm

csv.field_size_limit(20_000_000)

FNSPID_ALL_EXTERNAL_URL = (
    "https://huggingface.co/datasets/Zihan1004/FNSPID/resolve/main/Stock_news/All_external.csv"
)
FNSPID_NASDAQ_URL = (
    "https://huggingface.co/datasets/Zihan1004/FNSPID/resolve/main/Stock_news/nasdaq_exteral_data.csv"
)
FNSPID_TREE_API = "https://huggingface.co/api/datasets/Zihan1004/FNSPID/tree/main/Stock_news"

_RECORD_START_NO_IDX = re.compile(r"\n(?=\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2} UTC,)")
_RECORD_START_WITH_IDX = re.compile(r"\n(?=\d+(?:\.\d+)?,\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2} UTC,)")


@dataclass(frozen=True)
class FnspidFileSpec:
    name: str
    url: str
    has_index_col: bool
    default_size: int

    @property
    def date_idx(self) -> int:
        return 1 if self.has_index_col else 0

    @property
    def title_idx(self) -> int:
        return 2 if self.has_index_col else 1

    @property
    def sym_idx(self) -> int:
        return 3 if self.has_index_col else 2

    @property
    def url_idx(self) -> int:
        return 4 if self.has_index_col else 3

    @property
    def pub_idx(self) -> int:
        return 5 if self.has_index_col else 4

    @property
    def lsa_idx(self) -> int:
        return 8 if self.has_index_col else 7

    @property
    def record_re(self) -> re.Pattern[str]:
        return _RECORD_START_WITH_IDX if self.has_index_col else _RECORD_START_NO_IDX


FNSPID_SPECS = [
    FnspidFileSpec(
        name="All_external.csv",
        url=FNSPID_ALL_EXTERNAL_URL,
        has_index_col=False,
        default_size=5_731_397_037,
    ),
    FnspidFileSpec(
        name="nasdaq_exteral_data.csv",
        url=FNSPID_NASDAQ_URL,
        has_index_col=True,
        default_size=23_232_979_597,
    ),
]


def _get_file_sizes(session: requests.Session) -> dict[str, int]:
    sizes = {spec.name: spec.default_size for spec in FNSPID_SPECS}
    try:
        resp = session.get(FNSPID_TREE_API, timeout=15)
        resp.raise_for_status()
        for entry in resp.json():
            fname = Path(entry.get("path", "")).name
            if fname in sizes and entry.get("size"):
                sizes[fname] = int(entry["size"])
    except Exception:
        pass
    return sizes


def _fetch_range(
    session: requests.Session, url: str, start: int, end: int, retries: int = 4
) -> bytes:
    headers = {"Range": f"bytes={start}-{end}"}
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            resp = session.get(url, headers=headers, timeout=30, allow_redirects=True)
            if resp.status_code in (200, 206):
                return resp.content
            resp.raise_for_status()
        except Exception as err:
            last_err = err
    raise RuntimeError(f"Range request failed for {url} [{start}-{end}]: {last_err}")


def probe_symbol_at(
    session: requests.Session,
    spec: FnspidFileSpec,
    byte_pos: int,
    file_size: int,
) -> str:
    """Read a 128 KB slice starting at `byte_pos`, align to next CSV record, and return Stock_symbol."""
    pos = max(0, byte_pos)
    step = 131_072
    for _ in range(10):
        if pos >= file_size:
            return "\xff"
        end = min(file_size - 1, pos + step - 1)
        text = _fetch_range(session, spec.url, pos, end).decode("utf-8", errors="replace")

        if pos == 0:
            # Skip CSV header line
            nl = text.find("\n")
            start_off = nl + 1 if nl != -1 else 0
        else:
            m = spec.record_re.search(text)
            if m is None:
                pos += step
                continue
            start_off = m.start() + 1

        reader = csv.reader(io.StringIO(text[start_off:]))
        for row in reader:
            if len(row) > spec.sym_idx:
                sym = row[spec.sym_idx].strip()
                return sym if sym else "\xff"
        pos += step
    return "\xff"


def _lower_bound_symbol(
    session: requests.Session,
    spec: FnspidFileSpec,
    file_size: int,
    target_sym: str,
) -> int:
    lo, hi = 0, file_size
    # ~35 iterations covers >32 GB to within ~1 KB
    while hi - lo > 65_536:
        mid = (lo + hi) // 2
        sym = probe_symbol_at(session, spec, mid, file_size)
        if sym >= target_sym:
            hi = mid
        else:
            lo = mid
    return lo


def _upper_bound_symbol(
    session: requests.Session,
    spec: FnspidFileSpec,
    file_size: int,
    target_sym: str,
) -> int:
    lo, hi = 0, file_size
    while hi - lo > 65_536:
        mid = (lo + hi) // 2
        sym = probe_symbol_at(session, spec, mid, file_size)
        if sym > target_sym:
            hi = mid
        else:
            lo = mid
    return hi


def _stream_symbol_slice(
    session: requests.Session,
    spec: FnspidFileSpec,
    file_size: int,
    raw_symbol: str,
    canonical_ticker: str,
    min_date: str,
    pad_bytes: int = 262_144,
) -> list[dict]:
    lo = _lower_bound_symbol(session, spec, file_size, raw_symbol)
    hi = _upper_bound_symbol(session, spec, file_size, raw_symbol)
    if hi <= lo:
        return []

    start = max(0, lo - pad_bytes)
    end = min(file_size - 1, hi + pad_bytes)
    raw_bytes = _fetch_range(session, spec.url, start, end)
    text = raw_bytes.decode("utf-8", errors="replace")

    if start == 0:
        nl = text.find("\n")
        start_off = nl + 1 if nl != -1 else 0
    else:
        m = spec.record_re.search(text)
        start_off = m.start() + 1 if m else 0

    rows: list[dict] = []
    reader = csv.reader(io.StringIO(text[start_off:]))
    for row in reader:
        if len(row) <= spec.sym_idx:
            continue
        sym = row[spec.sym_idx].strip()
        if sym != raw_symbol:
            if sym > raw_symbol and sym != "\xff":
                break
            continue

        date_str = row[spec.date_idx].strip()
        if len(date_str) < 10 or date_str[:10] < min_date:
            continue

        title = row[spec.title_idx].strip()
        if not title:
            continue

        lsa_summary = row[spec.lsa_idx].strip() if len(row) > spec.lsa_idx else ""
        publisher = row[spec.pub_idx].strip() if len(row) > spec.pub_idx else ""
        url = row[spec.url_idx].strip() if len(row) > spec.url_idx else ""

        rows.append(
            {
                "published_raw": date_str,
                "ticker": canonical_ticker,
                "raw_symbol": raw_symbol,
                "title": title,
                "summary": lsa_summary,
                "publisher": publisher,
                "url": url,
                "source_file": spec.name,
            }
        )
    return rows


def fetch_fnspid_cohort_news(
    tickers: list[str],
    symbol_aliases: dict[str, str] | None = None,
    min_date: str = "2019-01-01",
    out_path: Path | None = None,
) -> pd.DataFrame:
    """Surgically extract FNSPID news for the target cohort via HTTP Range binary search."""
    symbol_aliases = symbol_aliases or {}
    query_pairs: list[tuple[str, str]] = [(t, t) for t in tickers]
    for alias_sym, canonical in symbol_aliases.items():
        if canonical in tickers and alias_sym not in tickers:
            query_pairs.append((alias_sym, canonical))

    session = requests.Session()
    session.headers.update({"User-Agent": "stock-xai-advisor/0.1 (academic FYP)"})
    sizes = _get_file_sizes(session)

    all_rows: list[dict] = []
    for spec in FNSPID_SPECS:
        file_size = sizes[spec.name]
        for raw_sym, canonical in tqdm(
            query_pairs, desc=f"FNSPID {spec.name}", unit="ticker"
        ):
            rows = _stream_symbol_slice(
                session=session,
                spec=spec,
                file_size=file_size,
                raw_symbol=raw_sym,
                canonical_ticker=canonical,
                min_date=min_date,
            )
            all_rows.extend(rows)

    if not all_rows:
        df = pd.DataFrame(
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
    else:
        df = pd.DataFrame(all_rows)
        df["published_utc"] = pd.to_datetime(
            df["published_raw"].str.replace(" UTC", "", regex=False),
            utc=True,
            errors="coerce",
        )
        df = df.dropna(subset=["published_utc"]).copy()
        # Flag midnight-UTC rows as date-only so alignment shifts them strictly to next trading day
        df["is_date_only"] = (
            (df["published_utc"].dt.hour == 0)
            & (df["published_utc"].dt.minute == 0)
            & (df["published_utc"].dt.second == 0)
        )
        df = df.drop(columns=["published_raw", "raw_symbol"])
        df = df.drop_duplicates(subset=["ticker", "published_utc", "title"])
        df = df.sort_values(["ticker", "published_utc"]).reset_index(drop=True)

    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(out_path, index=False)

    return df
