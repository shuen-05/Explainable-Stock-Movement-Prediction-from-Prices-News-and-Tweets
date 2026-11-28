"""Plain-English stock query parsing (local Ollama) + deterministic allowlist validation."""

from __future__ import annotations

import re

from pydantic import BaseModel, Field

from stock_advisor.advisor.ollama_client import OllamaClient
from stock_advisor.config import AppConfig


class ParsedStockQuery(BaseModel):
    is_stock_prediction_query: bool = Field(
        description="True only if the user is asking about stock price movement, direction, or outlook."
    )
    company_or_ticker: str | None = Field(
        default=None,
        description="Company name or stock ticker symbol mentioned by the user, or null if none.",
    )
    horizon_days: int | None = Field(
        default=None,
        description="Forecast horizon in trading days: 1 for tomorrow/next-day, 5 for next-week/5-day, or null if unspecified.",
    )
    refusal_reason: str | None = Field(
        default=None,
        description="Short reason if off-topic or not a stock movement question.",
    )


class ValidatedQueryResult(BaseModel):
    accepted: bool
    ticker: str | None = None
    horizon_days: int | None = None
    message: str = ""
    raw_parsed: ParsedStockQuery | None = None


_SYSTEM_PROMPT = """You are a strict financial query parser.
Extract structured fields from the user's question about stock price movement.
Rules:
1. Set `is_stock_prediction_query` to true ONLY if the user is asking about a stock's future direction, rise/fall, outlook, or movement. Set false for cooking recipes, weather, general trivia, or non-stock questions.
2. Extract `company_or_ticker` exactly as mentioned (e.g. "NVIDIA", "NVDA", "Apple", "GameStop", "GME"). Return null if no company or stock is mentioned.
3. Map horizon phrases: "tomorrow", "next day", "1 day", "1d", or unspecified stock question -> 1; "next week", "5 days", "5-day", "five days", "weekly" -> 5. If the user explicitly asks for an unsupported multi-month/year horizon (e.g. "next year", "30 days"), return that integer (e.g. 365 or 30).
4. Never invent a ticker if none was asked about."""


class QueryParser:
    """Combines local Ollama structured extraction with deterministic Python allowlist validation."""

    def __init__(self, cfg: AppConfig, client: OllamaClient | None = None) -> None:
        self.cfg = cfg
        self.client = client or OllamaClient(
            base_url=cfg.llm.ollama_base_url,
            model=cfg.llm.ollama_model,
            temperature=cfg.llm.temperature,
            timeout_seconds=cfg.llm.timeout_seconds,
        )
        self.supported_tickers = set(t.upper() for t in cfg.cohort.tickers)
        self.alias_map = {k.lower().strip(): v.upper() for k, v in cfg.cohort.query_aliases.items()}
        for t in self.supported_tickers:
            self.alias_map.setdefault(t.lower(), t)
        self.supported_horizons = set(cfg.temporal.horizons)

    def resolve_ticker(self, raw_mention: str | None) -> str | None:
        """Deterministically resolve a company name or symbol against the supported cohort."""
        if not raw_mention:
            return None
        cleaned = re.sub(r"[^a-zA-Z0-9&\s\-]", "", raw_mention).strip().lower()
        if cleaned in self.alias_map:
            return self.alias_map[cleaned]
        upper = raw_mention.strip().lstrip("$").upper()
        if upper in self.supported_tickers:
            return upper
        return None

    def validate_parsed(self, parsed: ParsedStockQuery) -> ValidatedQueryResult:
        """Validate LLM-extracted fields against supported tickers and horizons in code."""
        if not parsed.is_stock_prediction_query:
            reason = parsed.refusal_reason or (
                "Off-topic query: please ask about short-term movement (1-day or 5-day) "
                f"for one of the supported stocks: {', '.join(sorted(self.supported_tickers))}."
            )
            return ValidatedQueryResult(accepted=False, message=reason, raw_parsed=parsed)

        ticker = self.resolve_ticker(parsed.company_or_ticker)
        if ticker is None:
            mention = parsed.company_or_ticker or "the requested asset"
            return ValidatedQueryResult(
                accepted=False,
                message=(
                    f"Unsupported stock '{mention}'. Supported cohort: "
                    f"{', '.join(self.cfg.cohort.tickers)}."
                ),
                raw_parsed=parsed,
            )

        horizon = 1 if parsed.horizon_days is None else parsed.horizon_days
        if horizon not in self.supported_horizons:
            return ValidatedQueryResult(
                accepted=False,
                ticker=ticker,
                message=(
                    f"Unsupported horizon ({horizon} days). "
                    f"Supported horizons are {sorted(self.supported_horizons)} trading days."
                ),
                raw_parsed=parsed,
            )

        return ValidatedQueryResult(
            accepted=True,
            ticker=ticker,
            horizon_days=horizon,
            message=f"Parsed query for {ticker} ({horizon}-day horizon).",
            raw_parsed=parsed,
        )

    def parse_and_validate(self, user_question: str) -> ValidatedQueryResult:
        parsed = self.client.chat_structured(
            system_prompt=_SYSTEM_PROMPT,
            user_prompt=user_question,
            response_model=ParsedStockQuery,
        )
        return self.validate_parsed(parsed)
