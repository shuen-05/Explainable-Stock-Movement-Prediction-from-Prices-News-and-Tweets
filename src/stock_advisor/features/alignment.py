"""Strict leak-free temporal alignment to NYSE (XNYS) trading sessions."""

from __future__ import annotations

from zoneinfo import ZoneInfo

import exchange_calendars as xcals
import numpy as np
import pandas as pd


class MarketSessionAligner:
    """Maps UTC timestamps to the earliest NYSE session whose close is strictly after the timestamp."""

    def __init__(
        self,
        exchange: str = "XNYS",
        market_timezone: str = "America/New_York",
        start_date: str = "2018-01-01",
        end_date: str = "2027-12-31",
    ) -> None:
        self.exchange = exchange
        self.market_timezone = market_timezone
        self.tz = ZoneInfo(market_timezone)
        self.calendar = xcals.get_calendar(exchange)

        schedule = self.calendar.schedule.loc[start_date:end_date]
        self.session_dates = pd.DatetimeIndex(schedule.index).tz_localize(None).as_unit("ns")
        closes_utc = pd.DatetimeIndex(schedule["close"]).tz_convert("UTC").as_unit("ns")
        self.session_closes_utc = closes_utc
        self.session_closes_utc_ns = closes_utc.asi8

    def is_trading_session(self, date_like: str | pd.Timestamp) -> bool:
        ts = pd.Timestamp(date_like).tz_localize(None).normalize()
        return ts in self.session_dates

    def session_close_utc(self, session_date: str | pd.Timestamp) -> pd.Timestamp:
        ts = pd.Timestamp(session_date).tz_localize(None).normalize()
        idx = self.session_dates.get_loc(ts)
        return self.session_closes_utc[idx]

    def align_timestamps_to_session(
        self,
        timestamps_utc: pd.Series,
        is_date_only: pd.Series | None = None,
    ) -> pd.Series:
        """Align timestamps to NYSE session dates with zero look-ahead leakage.

        Rules:
        - Timestamp strictly before session close (< 16:00 ET regular, < 13:00 ET early close)
          maps to that same trading session `t`.
        - Timestamp at or after session close (>= 16:00 ET), or on a weekend/holiday,
          maps to the next trading session `t + 1`.
        - If `is_date_only` is True (e.g., midnight UTC placeholder without intraday clock),
          effective time is treated as 23:59:59 ET on that calendar date so it strictly
          rolls forward to the next trading session (`shift_to_next_trading_day`).
        """
        if len(timestamps_utc) == 0:
            return pd.Series([], index=timestamps_utc.index, dtype="datetime64[ns]")

        ts_utc = pd.to_datetime(timestamps_utc, utc=True, errors="coerce").dt.as_unit("ns")
        effective_utc = ts_utc.copy()

        if is_date_only is not None:
            mask = is_date_only.fillna(False).to_numpy(dtype=bool) & ts_utc.notna().to_numpy()
            if mask.any():
                # Convert calendar date to 23:59:59 in market timezone, then back to UTC
                date_strs = ts_utc[mask].dt.strftime("%Y-%m-%d")
                eod_local = (
                    pd.to_datetime(date_strs + " 23:59:59")
                    .dt.tz_localize(self.tz, ambiguous="NaT", nonexistent="shift_forward")
                    .dt.tz_convert("UTC")
                    .dt.as_unit("ns")
                )
                effective_utc.loc[mask] = eod_local

        valid_mask = effective_utc.notna().to_numpy()
        out = pd.Series(pd.NaT, index=timestamps_utc.index, dtype="datetime64[ns]")
        if not valid_mask.any():
            return out

        effective_ns = pd.DatetimeIndex(effective_utc[valid_mask]).as_unit("ns").asi8
        indices = np.searchsorted(self.session_closes_utc_ns, effective_ns, side="right")

        in_range = indices < len(self.session_dates)
        aligned_vals = np.full(len(effective_ns), np.datetime64("NaT", "ns"), dtype="datetime64[ns]")
        aligned_vals[in_range] = self.session_dates.to_numpy()[indices[in_range]]
        out.loc[valid_mask] = aligned_vals
        return out
