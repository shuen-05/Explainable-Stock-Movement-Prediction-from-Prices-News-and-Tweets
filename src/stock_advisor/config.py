"""Typed configuration loader for Track-2 pipeline and local Ollama runtime."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "track2.yaml"


class CohortConfig(BaseModel):
    tickers: list[str]
    dataset_symbol_aliases: dict[str, str] = Field(default_factory=dict)
    query_aliases: dict[str, str] = Field(default_factory=dict)


class TemporalConfig(BaseModel):
    exchange: str = "XNYS"
    market_timezone: str = "America/New_York"
    date_only_policy: str = "shift_to_next_trading_day"
    price_warmup_start: str = "2018-09-01"
    feature_start_date: str = "2019-01-02"
    train_end_date: str = "2023-12-31"
    val_end_date: str = "2024-12-31"
    test_end_date: str = "2025-12-31"
    lookback_window: int = 30
    horizons: list[int] = Field(default_factory=lambda: [1, 5])
    acl18_deadzone_threshold: float = 0.005
    max_news_per_ticker_day: int = 25
    max_tweets_per_ticker_day: int = 40


class EncodersConfig(BaseModel):
    finbert_model: str = "ProsusAI/finbert"
    embedding_pca_dims: int = 16
    finbert_batch_size: int = 256
    finbert_max_length: int = 128


class LLMConfig(BaseModel):
    provider: str = "ollama"
    ollama_base_url: str = "http://127.0.0.1:11434"
    ollama_model: str = "qwen2.5:3b"
    temperature: float = 0.0
    timeout_seconds: float = 60.0


class PathsConfig(BaseModel):
    raw_prices: str
    raw_news: str
    raw_tweets: str
    processed_table: str
    scalers_and_pca: str
    phase1_manifest: str
    glossary: str

    def resolve(self, key: str, root: Path = PROJECT_ROOT) -> Path:
        return root / getattr(self, key)


class AppConfig(BaseModel):
    project: dict[str, Any]
    cohort: CohortConfig
    temporal: TemporalConfig
    encoders: EncodersConfig
    llm: LLMConfig
    paths: PathsConfig


def load_config(config_path: Path | str | None = None) -> AppConfig:
    """Load YAML config and apply .env overrides for Ollama URL/model."""
    load_dotenv(PROJECT_ROOT / ".env", override=False)
    path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    with path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    cfg = AppConfig.model_validate(raw)
    if env_url := os.getenv("OLLAMA_BASE_URL"):
        cfg.llm.ollama_base_url = env_url.rstrip("/")
    if env_model := os.getenv("OLLAMA_MODEL"):
        cfg.llm.ollama_model = env_model
    return cfg
