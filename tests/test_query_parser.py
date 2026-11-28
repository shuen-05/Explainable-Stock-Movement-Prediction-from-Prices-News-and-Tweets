"""Unit tests for deterministic query validation and live local Ollama structured parsing."""

import pytest

from stock_advisor.advisor.ollama_client import OllamaClient
from stock_advisor.advisor.query_parser import ParsedStockQuery, QueryParser
from stock_advisor.config import load_config


def test_deterministic_allowlist_and_refusals() -> None:
    cfg = load_config()
    parser = QueryParser(cfg)

    ok_nvidia = parser.validate_parsed(
        ParsedStockQuery(
            is_stock_prediction_query=True,
            company_or_ticker="NVIDIA",
            horizon_days=5,
        )
    )
    assert ok_nvidia.accepted
    assert ok_nvidia.ticker == "NVDA"
    assert ok_nvidia.horizon_days == 5

    ok_default_horizon = parser.validate_parsed(
        ParsedStockQuery(
            is_stock_prediction_query=True,
            company_or_ticker="Apple",
            horizon_days=None,
        )
    )
    assert ok_default_horizon.accepted
    assert ok_default_horizon.ticker == "AAPL"
    assert ok_default_horizon.horizon_days == 1

    bad_ticker = parser.validate_parsed(
        ParsedStockQuery(
            is_stock_prediction_query=True,
            company_or_ticker="GME",
            horizon_days=1,
        )
    )
    assert not bad_ticker.accepted
    assert "Unsupported stock" in bad_ticker.message

    bad_horizon = parser.validate_parsed(
        ParsedStockQuery(
            is_stock_prediction_query=True,
            company_or_ticker="MSFT",
            horizon_days=30,
        )
    )
    assert not bad_horizon.accepted
    assert "Unsupported horizon" in bad_horizon.message

    off_topic = parser.validate_parsed(
        ParsedStockQuery(
            is_stock_prediction_query=False,
            company_or_ticker=None,
            horizon_days=None,
            refusal_reason="Not a stock movement question.",
        )
    )
    assert not off_topic.accepted


def test_live_ollama_query_parsing() -> None:
    cfg = load_config()
    client = OllamaClient(
        base_url=cfg.llm.ollama_base_url,
        model=cfg.llm.ollama_model,
        temperature=0.0,
    )
    if not client.is_available() or not client.has_model():
        pytest.skip(f"Ollama server or model '{cfg.llm.ollama_model}' is not running locally.")

    parser = QueryParser(cfg, client=client)

    res1 = parser.parse_and_validate("Will NVIDIA go up over the next 5 days?")
    assert res1.accepted
    assert res1.ticker == "NVDA"
    assert res1.horizon_days == 5

    res2 = parser.parse_and_validate("What is the best recipe for carbonara pasta?")
    assert not res2.accepted
