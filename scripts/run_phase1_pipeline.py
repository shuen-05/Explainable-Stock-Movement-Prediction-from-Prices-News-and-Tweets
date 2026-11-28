"""End-to-end Phase 1 runner: prices, FNSPID news, public tweets, FinBERT GPU, aligned tensors."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from stock_advisor.config import PROJECT_ROOT, load_config
from stock_advisor.features.alignment import MarketSessionAligner
from stock_advisor.features.pipeline import build_track2_dataset
from stock_advisor.features.text_encoder import FinBertTextEncoder
from stock_advisor.ingestion.news_fnspid import fetch_fnspid_cohort_news
from stock_advisor.ingestion.prices import fetch_cohort_prices
from stock_advisor.ingestion.social_tweets import fetch_cohort_tweets


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Phase 1 Track-2 data & FinBERT pipeline.")
    parser.add_argument("--config", type=str, default=None, help="Path to YAML config.")
    parser.add_argument(
        "--skip-download",
        action="store_true",
        help="Reuse existing raw parquet files in data/raw/ if present.",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    aligner = MarketSessionAligner(
        exchange=cfg.temporal.exchange,
        market_timezone=cfg.temporal.market_timezone,
    )

    prices_path = cfg.paths.resolve("raw_prices", PROJECT_ROOT)
    news_path = cfg.paths.resolve("raw_news", PROJECT_ROOT)
    tweets_path = cfg.paths.resolve("raw_tweets", PROJECT_ROOT)

    print(f"[Phase 1] Track={cfg.project.get('track')} | Tickers={len(cfg.cohort.tickers)}")

    if args.skip_download and prices_path.exists():
        print(f"[1/4] Loading cached prices from {prices_path}")
        prices_df = pd.read_parquet(prices_path)
    else:
        print(f"[1/4] Downloading OHLCV prices since {cfg.temporal.price_warmup_start}...")
        prices_df = fetch_cohort_prices(
            tickers=cfg.cohort.tickers,
            start_date=cfg.temporal.price_warmup_start,
            out_path=prices_path,
            aligner=aligner,
        )
    print(f"      Prices shape: {prices_df.shape}")

    if args.skip_download and news_path.exists():
        print(f"[2/4] Loading cached FNSPID news from {news_path}")
        news_df = pd.read_parquet(news_path)
    else:
        print("[2/4] Slicing FNSPID news via HTTP Range binary search...")
        news_df = fetch_fnspid_cohort_news(
            tickers=cfg.cohort.tickers,
            symbol_aliases=cfg.cohort.dataset_symbol_aliases,
            min_date=cfg.temporal.feature_start_date,
            out_path=news_path,
        )
    print(f"      FNSPID news rows: {len(news_df)}")

    if args.skip_download and tweets_path.exists():
        print(f"[3/4] Loading cached tweets from {tweets_path}")
        tweets_df = pd.read_parquet(tweets_path)
    else:
        print("[3/4] Downloading & scrubbing public cashtag tweet datasets...")
        tweets_df = fetch_cohort_tweets(
            tickers=cfg.cohort.tickers,
            symbol_aliases=cfg.cohort.dataset_symbol_aliases,
            cache_dir=Path(PROJECT_ROOT / "data" / "raw" / "tweets" / "cache"),
            out_path=tweets_path,
        )
    print(f"      Cleaned tweet rows: {len(tweets_df)}")

    print("[4/4] Encoding text with FinBERT & fitting train-only PCA/scaler...")
    encoder = FinBertTextEncoder(
        model_name=cfg.encoders.finbert_model,
        batch_size=cfg.encoders.finbert_batch_size,
        max_length=cfg.encoders.finbert_max_length,
    )
    print(f"      FinBERT device: {encoder.device}")
    merged, _, manifest = build_track2_dataset(
        cfg=cfg,
        prices_df=prices_df,
        news_df=news_df,
        tweets_df=tweets_df,
        encoder=encoder,
        aligner=aligner,
        show_progress=True,
    )
    print("[Phase 1 Complete] Manifest summary:")
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
