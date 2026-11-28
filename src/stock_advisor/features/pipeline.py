"""Shared leak-free preprocessing pipeline for offline training and live inference."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from stock_advisor.config import PROJECT_ROOT, AppConfig
from stock_advisor.features.alignment import MarketSessionAligner
from stock_advisor.features.indicators import PRICE_FEATURE_COLS, compute_price_indicators
from stock_advisor.features.text_encoder import (
    DailyTextFeatures,
    FinBertTextEncoder,
    aggregate_daily_text_features,
    modality_scalar_cols,
)


@dataclass
class PipelineArtifacts:
    feature_cols: list[str]
    continuous_cols: list[str]
    mask_cols: list[str]
    news_pca: PCA
    tweet_pca: PCA
    feature_scaler: StandardScaler
    pca_dims: int


def _pca_col_names(prefix: str, n_dims: int) -> list[str]:
    return [f"{prefix}_pca_{i:02d}" for i in range(n_dims)]


def _assign_splits(dates: pd.Series, cfg: AppConfig) -> pd.Series:
    train_end = pd.Timestamp(cfg.temporal.train_end_date)
    val_end = pd.Timestamp(cfg.temporal.val_end_date)
    test_end = pd.Timestamp(cfg.temporal.test_end_date)

    split = np.where(
        dates <= train_end,
        "train",
        np.where(dates <= val_end, "val", np.where(dates <= test_end, "test", "forward")),
    )
    return pd.Series(split, index=dates.index)


def _compute_targets(df: pd.DataFrame, deadzone: float) -> pd.DataFrame:
    out = df.sort_values(["ticker", "session_date"]).copy()
    parts: list[pd.DataFrame] = []
    for _, sub in out.groupby("ticker", sort=False):
        s = sub.copy()
        c = s["close"].astype(float)
        s["fwd_ret_1d"] = c.shift(-1) / c - 1.0
        s["fwd_ret_5d"] = c.shift(-5) / c - 1.0
        s["y_up_1d"] = np.where(s["fwd_ret_1d"].notna(), (s["fwd_ret_1d"] > 0.0).astype(float), np.nan)
        s["y_up_5d"] = np.where(s["fwd_ret_5d"].notna(), (s["fwd_ret_5d"] > 0.0).astype(float), np.nan)
        s["y_acl18_1d"] = np.where(
            s["fwd_ret_1d"].isna() | (s["fwd_ret_1d"].abs() < deadzone),
            np.nan,
            s["y_up_1d"],
        )
        parts.append(s)
    return pd.concat(parts, ignore_index=True)


def _merge_text_modalities(
    base_df: pd.DataFrame,
    news_daily: DailyTextFeatures,
    tweet_daily: DailyTextFeatures,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    df = base_df.copy()

    # Map (ticker, session_date) -> row index in cls_embeddings
    news_lookup = {
        (row.ticker, row.session_date): idx
        for idx, row in enumerate(news_daily.scalars[["ticker", "session_date"]].itertuples(index=False))
    }
    tweet_lookup = {
        (row.ticker, row.session_date): idx
        for idx, row in enumerate(tweet_daily.scalars[["ticker", "session_date"]].itertuples(index=False))
    }

    if not news_daily.scalars.empty:
        df = df.merge(news_daily.scalars, on=["ticker", "session_date"], how="left")
    else:
        for col in modality_scalar_cols("news"):
            df[col] = 0.0

    if not tweet_daily.scalars.empty:
        df = df.merge(tweet_daily.scalars, on=["ticker", "session_date"], how="left")
    else:
        for col in modality_scalar_cols("tweet"):
            df[col] = 0.0

    for col in modality_scalar_cols("news") + modality_scalar_cols("tweet"):
        df[col] = df[col].fillna(0.0).astype(float)

    n_rows = len(df)
    news_cls = np.zeros((n_rows, 768), dtype=np.float32)
    tweet_cls = np.zeros((n_rows, 768), dtype=np.float32)

    for i, row in enumerate(df[["ticker", "session_date"]].itertuples(index=False)):
        key = (row.ticker, row.session_date)
        if key in news_lookup:
            news_cls[i] = news_daily.cls_embeddings[news_lookup[key]]
        if key in tweet_lookup:
            tweet_cls[i] = tweet_daily.cls_embeddings[tweet_lookup[key]]

    return df, news_cls, tweet_cls


def _fit_pca_safe(embeddings: np.ndarray, active_mask: np.ndarray, n_components: int) -> PCA:
    active_vecs = embeddings[active_mask]
    pca = PCA(n_components=n_components, random_state=42)
    if len(active_vecs) >= n_components:
        pca.fit(active_vecs)
    else:
        # Fallback if a small synthetic test has fewer active rows than n_components
        padded = np.zeros((max(n_components, len(active_vecs)), embeddings.shape[1]), dtype=np.float32)
        if len(active_vecs) > 0:
            padded[: len(active_vecs)] = active_vecs
        pca.fit(padded)
    return pca


def _apply_pca_masked(pca: PCA, embeddings: np.ndarray, active_mask: np.ndarray) -> np.ndarray:
    out = np.zeros((len(embeddings), pca.n_components), dtype=np.float32)
    if active_mask.any():
        out[active_mask] = pca.transform(embeddings[active_mask]).astype(np.float32)
    return out


def build_track2_dataset(
    cfg: AppConfig,
    prices_df: pd.DataFrame,
    news_df: pd.DataFrame,
    tweets_df: pd.DataFrame,
    encoder: FinBertTextEncoder | None = None,
    aligner: MarketSessionAligner | None = None,
    show_progress: bool = True,
) -> tuple[pd.DataFrame, PipelineArtifacts, dict]:
    """Run full Phase-1 preprocessing, train-only PCA/scaler fitting, and save processed artifacts."""
    aligner = aligner or MarketSessionAligner(
        exchange=cfg.temporal.exchange,
        market_timezone=cfg.temporal.market_timezone,
    )
    encoder = encoder or FinBertTextEncoder(
        model_name=cfg.encoders.finbert_model,
        batch_size=cfg.encoders.finbert_batch_size,
        max_length=cfg.encoders.finbert_max_length,
    )

    # 1. Price indicators
    price_feat_df = compute_price_indicators(prices_df)
    start_ts = pd.Timestamp(cfg.temporal.feature_start_date)
    price_feat_df = price_feat_df[price_feat_df["session_date"] >= start_ts].copy()
    price_feat_df = price_feat_df.dropna(subset=PRICE_FEATURE_COLS).reset_index(drop=True)

    # 2. Strict timestamp alignment for news and tweets
    if not news_df.empty:
        news_aligned = news_df.copy()
        news_aligned["session_date"] = aligner.align_timestamps_to_session(
            news_aligned["published_utc"], news_aligned["is_date_only"]
        )
        news_text = (
            news_aligned["title"].fillna("").astype(str)
            + ". "
            + news_aligned["summary"].fillna("").astype(str)
        ).str.strip()
        news_daily = aggregate_daily_text_features(
            news_aligned,
            news_text,
            prefix="news",
            encoder=encoder,
            max_per_day=cfg.temporal.max_news_per_ticker_day,
            show_progress=show_progress,
        )
    else:
        news_daily = DailyTextFeatures(
            scalars=pd.DataFrame(columns=["ticker", "session_date", *modality_scalar_cols("news")]),
            cls_embeddings=np.zeros((0, 768), dtype=np.float32),
        )

    if not tweets_df.empty:
        tweets_aligned = tweets_df.copy()
        tweets_aligned["session_date"] = aligner.align_timestamps_to_session(
            tweets_aligned["published_utc"], tweets_aligned["is_date_only"]
        )
        tweet_daily = aggregate_daily_text_features(
            tweets_aligned,
            tweets_aligned["text"],
            prefix="tweet",
            encoder=encoder,
            max_per_day=cfg.temporal.max_tweets_per_ticker_day,
            show_progress=show_progress,
        )
    else:
        tweet_daily = DailyTextFeatures(
            scalars=pd.DataFrame(columns=["ticker", "session_date", *modality_scalar_cols("tweet")]),
            cls_embeddings=np.zeros((0, 768), dtype=np.float32),
        )

    # 3. Merge, assign targets & chronological splits
    merged, news_cls, tweet_cls = _merge_text_modalities(price_feat_df, news_daily, tweet_daily)
    merged = _compute_targets(merged, deadzone=cfg.temporal.acl18_deadzone_threshold)
    merged["split"] = _assign_splits(merged["session_date"], cfg)

    # 4. Fit PCA and StandardScaler STRICTLY on split == "train"
    train_mask = (merged["split"] == "train").to_numpy()
    if not train_mask.any():
        raise ValueError("No training rows found after split assignment; check date boundaries.")

    news_active = merged["news_has_modality"].to_numpy() > 0.5
    tweet_active = merged["tweet_has_modality"].to_numpy() > 0.5
    pca_dims = cfg.encoders.embedding_pca_dims

    news_pca = _fit_pca_safe(news_cls, train_mask & news_active, pca_dims)
    tweet_pca = _fit_pca_safe(tweet_cls, train_mask & tweet_active, pca_dims)

    news_pca_feats = _apply_pca_masked(news_pca, news_cls, news_active)
    tweet_pca_feats = _apply_pca_masked(tweet_pca, tweet_cls, tweet_active)

    news_pca_cols = _pca_col_names("news", pca_dims)
    tweet_pca_cols = _pca_col_names("tweet", pca_dims)

    for j, col in enumerate(news_pca_cols):
        merged[col] = news_pca_feats[:, j]
    for j, col in enumerate(tweet_pca_cols):
        merged[col] = tweet_pca_feats[:, j]

    mask_cols = ["news_has_modality", "tweet_has_modality"]
    continuous_cols = (
        PRICE_FEATURE_COLS
        + [c for c in modality_scalar_cols("news") if c != "news_has_modality"]
        + [c for c in modality_scalar_cols("tweet") if c != "tweet_has_modality"]
        + news_pca_cols
        + tweet_pca_cols
    )
    feature_cols = continuous_cols + mask_cols

    scaler = StandardScaler()
    scaler.fit(merged.loc[train_mask, continuous_cols].to_numpy(dtype=np.float64))

    scaled_vals = scaler.transform(merged[continuous_cols].to_numpy(dtype=np.float64))
    merged[continuous_cols] = scaled_vals.astype(np.float32)
    merged[mask_cols] = merged[mask_cols].astype(np.float32)

    artifacts = PipelineArtifacts(
        feature_cols=feature_cols,
        continuous_cols=continuous_cols,
        mask_cols=mask_cols,
        news_pca=news_pca,
        tweet_pca=tweet_pca,
        feature_scaler=scaler,
        pca_dims=pca_dims,
    )

    # 5. Save outputs and manifest
    out_table = cfg.paths.resolve("processed_table", PROJECT_ROOT)
    out_artifacts = cfg.paths.resolve("scalers_and_pca", PROJECT_ROOT)
    out_manifest = cfg.paths.resolve("phase1_manifest", PROJECT_ROOT)
    out_table.parent.mkdir(parents=True, exist_ok=True)

    merged.to_parquet(out_table, index=False)
    joblib.dump(artifacts, out_artifacts)

    split_counts = merged["split"].value_counts().to_dict()
    manifest = {
        "track": cfg.project.get("track", "track2"),
        "tickers": cfg.cohort.tickers,
        "num_rows": int(len(merged)),
        "num_features": len(feature_cols),
        "feature_cols": feature_cols,
        "date_min": str(merged["session_date"].min().date()),
        "date_max": str(merged["session_date"].max().date()),
        "split_counts": {str(k): int(v) for k, v in split_counts.items()},
        "news_coverage_rate_overall": float(merged["news_has_modality"].mean()),
        "tweet_coverage_rate_overall": float(merged["tweet_has_modality"].mean()),
        "news_rows_raw": int(len(news_df)),
        "tweet_rows_raw": int(len(tweets_df)),
        "news_coverage_by_year": {
            str(yr): float(grp["news_has_modality"].mean())
            for yr, grp in merged.groupby(merged["session_date"].dt.year)
        },
        "tweet_coverage_by_year": {
            str(yr): float(grp["tweet_has_modality"].mean())
            for yr, grp in merged.groupby(merged["session_date"].dt.year)
        },
    }
    with out_manifest.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    return merged, artifacts, manifest


def extract_inference_window(
    ticker_prices_df: pd.DataFrame,
    ticker_news_df: pd.DataFrame,
    ticker_tweets_df: pd.DataFrame,
    artifacts: PipelineArtifacts,
    encoder: FinBertTextEncoder,
    cfg: AppConfig,
    aligner: MarketSessionAligner | None = None,
    as_of_session: pd.Timestamp | None = None,
    lookback: int | None = None,
) -> tuple[np.ndarray, pd.DataFrame]:
    """Produce a (lookback, n_features) scaled tensor for one ticker using training-identical logic."""
    aligner = aligner or MarketSessionAligner(
        exchange=cfg.temporal.exchange,
        market_timezone=cfg.temporal.market_timezone,
    )
    lookback = lookback or cfg.temporal.lookback_window

    price_df = compute_price_indicators(ticker_prices_df)
    price_df = price_df.dropna(subset=PRICE_FEATURE_COLS).copy()
    if as_of_session is not None:
        cutoff = pd.Timestamp(as_of_session).tz_localize(None).normalize()
        price_df = price_df[price_df["session_date"] <= cutoff].copy()

    price_df = price_df.sort_values("session_date").tail(lookback).reset_index(drop=True)
    if len(price_df) < lookback:
        raise ValueError(f"Need {lookback} valid price sessions, got {len(price_df)}")

    target_sessions = set(price_df["session_date"])

    if not ticker_news_df.empty:
        na = ticker_news_df.copy()
        na["session_date"] = aligner.align_timestamps_to_session(
            na["published_utc"], na["is_date_only"]
        )
        na = na[na["session_date"].isin(target_sessions)].copy()
        news_text = (
            na["title"].fillna("").astype(str) + ". " + na["summary"].fillna("").astype(str)
        ).str.strip()
        news_daily = aggregate_daily_text_features(
            na,
            news_text,
            prefix="news",
            encoder=encoder,
            max_per_day=cfg.temporal.max_news_per_ticker_day,
            show_progress=False,
        )
    else:
        news_daily = DailyTextFeatures(
            scalars=pd.DataFrame(columns=["ticker", "session_date", *modality_scalar_cols("news")]),
            cls_embeddings=np.zeros((0, 768), dtype=np.float32),
        )

    if not ticker_tweets_df.empty:
        ta = ticker_tweets_df.copy()
        ta["session_date"] = aligner.align_timestamps_to_session(
            ta["published_utc"], ta["is_date_only"]
        )
        ta = ta[ta["session_date"].isin(target_sessions)].copy()
        tweet_daily = aggregate_daily_text_features(
            ta,
            ta["text"],
            prefix="tweet",
            encoder=encoder,
            max_per_day=cfg.temporal.max_tweets_per_ticker_day,
            show_progress=False,
        )
    else:
        tweet_daily = DailyTextFeatures(
            scalars=pd.DataFrame(columns=["ticker", "session_date", *modality_scalar_cols("tweet")]),
            cls_embeddings=np.zeros((0, 768), dtype=np.float32),
        )

    merged, news_cls, tweet_cls = _merge_text_modalities(price_df, news_daily, tweet_daily)

    news_active = merged["news_has_modality"].to_numpy() > 0.5
    tweet_active = merged["tweet_has_modality"].to_numpy() > 0.5
    news_pca_feats = _apply_pca_masked(artifacts.news_pca, news_cls, news_active)
    tweet_pca_feats = _apply_pca_masked(artifacts.tweet_pca, tweet_cls, tweet_active)

    for j, col in enumerate(_pca_col_names("news", artifacts.pca_dims)):
        merged[col] = news_pca_feats[:, j]
    for j, col in enumerate(_pca_col_names("tweet", artifacts.pca_dims)):
        merged[col] = tweet_pca_feats[:, j]

    scaled_cont = artifacts.feature_scaler.transform(
        merged[artifacts.continuous_cols].to_numpy(dtype=np.float64)
    ).astype(np.float32)
    merged[artifacts.continuous_cols] = scaled_cont
    merged[artifacts.mask_cols] = merged[artifacts.mask_cols].astype(np.float32)

    tensor = merged[artifacts.feature_cols].to_numpy(dtype=np.float32)
    return tensor, merged
