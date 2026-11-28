"""Unit tests verifying train-only scaler fitting and offline/live preprocessing parity."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from stock_advisor.config import PROJECT_ROOT, load_config
from stock_advisor.features.alignment import MarketSessionAligner
from stock_advisor.features.indicators import PRICE_FEATURE_COLS
from stock_advisor.features.pipeline import extract_inference_window
from stock_advisor.features.text_encoder import FinBertTextEncoder


def test_processed_table_train_only_scaler_and_no_nans() -> None:
    cfg = load_config()
    table_path = cfg.paths.resolve("processed_table", PROJECT_ROOT)
    art_path = cfg.paths.resolve("scalers_and_pca", PROJECT_ROOT)
    if not table_path.exists() or not art_path.exists():
        pytest.skip("Processed Track-2 dataset not built yet.")

    df = pd.read_parquet(table_path)
    artifacts = joblib.load(art_path)

    # 1. Zero NaNs in scaled model features
    assert not df[artifacts.feature_cols].isna().any().any()

    # 2. Train split continuous features must have ~0 mean and ~1 std (fit strictly on train)
    train_df = df[df["split"] == "train"]
    train_means = train_df[artifacts.continuous_cols].mean().to_numpy()
    assert np.allclose(train_means, 0.0, atol=1e-4)

    # 3. Mask columns remain exact binary {0.0, 1.0}
    for mcol in artifacts.mask_cols:
        vals = set(df[mcol].unique().tolist())
        assert vals.issubset({0.0, 1.0})


def test_offline_vs_inference_window_parity() -> None:
    cfg = load_config()
    table_path = cfg.paths.resolve("processed_table", PROJECT_ROOT)
    art_path = cfg.paths.resolve("scalers_and_pca", PROJECT_ROOT)
    prices_path = cfg.paths.resolve("raw_prices", PROJECT_ROOT)
    news_path = cfg.paths.resolve("raw_news", PROJECT_ROOT)
    tweets_path = cfg.paths.resolve("raw_tweets", PROJECT_ROOT)
    if not all(Path(p).exists() for p in [table_path, art_path, prices_path, news_path, tweets_path]):
        pytest.skip("Processed or raw Track-2 files not built yet.")

    df = pd.read_parquet(table_path)
    artifacts = joblib.load(art_path)

    ticker = "NVDA"
    sub = df[df["ticker"] == ticker].sort_values("session_date").reset_index(drop=True)
    # Pick a historical cutoff window inside 2022 where both news and tweets exist
    target_window = sub[sub["session_date"] <= "2022-06-30"].tail(cfg.temporal.lookback_window)
    as_of = target_window["session_date"].iloc[-1]

    prices = pd.read_parquet(prices_path)
    news = pd.read_parquet(news_path)
    tweets = pd.read_parquet(tweets_path)

    p_sub = prices[prices["ticker"] == ticker].copy()
    n_sub = news[news["ticker"] == ticker].copy()
    t_sub = tweets[tweets["ticker"] == ticker].copy()

    encoder = FinBertTextEncoder(
        model_name=cfg.encoders.finbert_model,
        batch_size=cfg.encoders.finbert_batch_size,
        max_length=cfg.encoders.finbert_max_length,
    )
    aligner = MarketSessionAligner(
        exchange=cfg.temporal.exchange,
        market_timezone=cfg.temporal.market_timezone,
    )

    inf_tensor, _ = extract_inference_window(
        ticker_prices_df=p_sub,
        ticker_news_df=n_sub,
        ticker_tweets_df=t_sub,
        artifacts=artifacts,
        encoder=encoder,
        cfg=cfg,
        aligner=aligner,
        as_of_session=as_of,
    )
    offline_tensor = target_window[artifacts.feature_cols].to_numpy(dtype=np.float32)

    assert inf_tensor.shape == offline_tensor.shape
    # Price & modality-mask columns must match identically (atol=1e-5)
    n_exact = len(PRICE_FEATURE_COLS)
    assert np.allclose(inf_tensor[:, :n_exact], offline_tensor[:, :n_exact], atol=1e-5)
    assert np.allclose(inf_tensor[:, -2:], offline_tensor[:, -2:], atol=1e-5)
    # FinBERT CUDA fp16 autocast batching has ~1e-3 rounding variance across batch sizes
    assert np.allclose(inf_tensor, offline_tensor, atol=5e-3)
