"""Unit tests guaranteeing zero look-ahead leakage in NYSE session alignment."""

import pandas as pd

from stock_advisor.features.alignment import MarketSessionAligner


def test_pre_close_at_close_and_after_close() -> None:
    aligner = MarketSessionAligner()
    # 2024-05-01 is a Wednesday (EDT = UTC-4 -> regular close is 20:00:00 UTC)
    timestamps = pd.Series(
        [
            "2024-05-01T19:59:59Z",  # 15:59:59 ET -> same day 2024-05-01
            "2024-05-01T20:00:00Z",  # 16:00:00 ET exact close -> next day 2024-05-02
            "2024-05-01T20:05:00Z",  # 16:05:00 ET after close -> next day 2024-05-02
        ]
    )
    aligned = aligner.align_timestamps_to_session(timestamps, is_date_only=pd.Series([False, False, False]))
    assert str(aligned.iloc[0].date()) == "2024-05-01"
    assert str(aligned.iloc[1].date()) == "2024-05-02"
    assert str(aligned.iloc[2].date()) == "2024-05-02"


def test_weekend_and_nyse_holiday_roll_forward() -> None:
    aligner = MarketSessionAligner()
    # 2024-07-04 is Independence Day (closed); 2024-07-06 is Saturday -> Monday 2024-07-08
    timestamps = pd.Series(
        [
            "2024-07-04T15:00:00Z",  # holiday -> 2024-07-05
            "2024-07-06T12:00:00Z",  # Saturday -> 2024-07-08
        ]
    )
    aligned = aligner.align_timestamps_to_session(timestamps, is_date_only=pd.Series([False, False]))
    assert str(aligned.iloc[0].date()) == "2024-07-05"
    assert str(aligned.iloc[1].date()) == "2024-07-08"


def test_nyse_early_close_1300_et() -> None:
    aligner = MarketSessionAligner()
    # 2024-07-03 is day before July 4th -> NYSE closes early at 13:00 ET (17:00 UTC)
    timestamps = pd.Series(
        [
            "2024-07-03T16:59:00Z",  # 12:59 ET -> 2024-07-03
            "2024-07-03T18:00:00Z",  # 14:00 ET (after 13:00 early close) -> skips July 4 -> 2024-07-05
        ]
    )
    aligned = aligner.align_timestamps_to_session(timestamps, is_date_only=pd.Series([False, False]))
    assert str(aligned.iloc[0].date()) == "2024-07-03"
    assert str(aligned.iloc[1].date()) == "2024-07-05"


def test_date_only_news_shifts_to_next_trading_day() -> None:
    aligner = MarketSessionAligner()
    # 2024-05-01 00:00:00 UTC flagged as date-only must NOT leak into 2024-05-01 close
    timestamps = pd.Series(["2024-05-01T00:00:00Z"])
    aligned = aligner.align_timestamps_to_session(timestamps, is_date_only=pd.Series([True]))
    assert str(aligned.iloc[0].date()) == "2024-05-02"
