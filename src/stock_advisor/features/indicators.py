"""Strictly causal daily price and technical indicator computation."""

from __future__ import annotations

import numpy as np
import pandas as pd
from ta.momentum import RSIIndicator
from ta.trend import MACD
from ta.volatility import AverageTrueRange, BollingerBands
from ta.volume import OnBalanceVolumeIndicator

PRICE_FEATURE_COLS: list[str] = [
    "log_ret_1d",
    "log_ret_5d",
    "hl_range_pct",
    "oc_ret_pct",
    "vol_log_chg",
    "vol_zscore_20d",
    "rsi_14",
    "macd_norm",
    "macd_signal_norm",
    "macd_diff_norm",
    "bb_pct_b",
    "bb_width",
    "atr_14_pct",
    "obv_roc_5d",
    "sma_10_dist",
    "sma_30_dist",
    "realized_vol_10d",
]


def _compute_single_ticker_indicators(df: pd.DataFrame) -> pd.DataFrame:
    g = df.sort_values("date").copy().reset_index(drop=True)
    close = g["close"].astype(float)
    high = g["high"].astype(float)
    low = g["low"].astype(float)
    open_ = g["open"].astype(float)
    volume = g["volume"].astype(float)

    prev_close = close.shift(1)
    g["log_ret_1d"] = np.log(close / prev_close.replace(0.0, np.nan))
    g["log_ret_5d"] = np.log(close / close.shift(5).replace(0.0, np.nan))
    g["hl_range_pct"] = (high - low) / close.replace(0.0, np.nan)
    g["oc_ret_pct"] = (close - open_) / open_.replace(0.0, np.nan)

    log_vol = np.log1p(np.maximum(volume, 0.0))
    g["vol_log_chg"] = log_vol - log_vol.shift(1)
    vol_mean_20 = log_vol.rolling(20, min_periods=20).mean()
    vol_std_20 = log_vol.rolling(20, min_periods=20).std().replace(0.0, np.nan)
    g["vol_zscore_20d"] = ((log_vol - vol_mean_20) / vol_std_20).fillna(0.0)

    g["rsi_14"] = RSIIndicator(close=close, window=14, fillna=False).rsi() / 100.0

    macd_ind = MACD(close=close, window_slow=26, window_fast=12, window_sign=9, fillna=False)
    g["macd_norm"] = macd_ind.macd() / close.replace(0.0, np.nan)
    g["macd_signal_norm"] = macd_ind.macd_signal() / close.replace(0.0, np.nan)
    g["macd_diff_norm"] = macd_ind.macd_diff() / close.replace(0.0, np.nan)

    bb = BollingerBands(close=close, window=20, window_dev=2, fillna=False)
    bb_h = bb.bollinger_hband()
    bb_l = bb.bollinger_lband()
    bb_m = bb.bollinger_mavg()
    bb_span = (bb_h - bb_l).replace(0.0, np.nan)
    g["bb_pct_b"] = ((close - bb_l) / bb_span).fillna(0.5)
    g["bb_width"] = (bb_span / bb_m.replace(0.0, np.nan)).fillna(0.0)

    atr = AverageTrueRange(high=high, low=low, close=close, window=14, fillna=False)
    g["atr_14_pct"] = atr.average_true_range() / close.replace(0.0, np.nan)

    obv = OnBalanceVolumeIndicator(close=close, volume=volume, fillna=False).on_balance_volume()
    obv_prev5 = obv.shift(5)
    denom = obv_prev5.abs().replace(0.0, np.nan)
    g["obv_roc_5d"] = ((obv - obv_prev5) / denom).clip(-5.0, 5.0).fillna(0.0)

    sma10 = close.rolling(10, min_periods=10).mean()
    sma30 = close.rolling(30, min_periods=30).mean()
    g["sma_10_dist"] = (close - sma10) / sma10.replace(0.0, np.nan)
    g["sma_30_dist"] = (close - sma30) / sma30.replace(0.0, np.nan)

    g["realized_vol_10d"] = g["log_ret_1d"].rolling(10, min_periods=10).std()

    g = g.rename(columns={"date": "session_date"})
    return g


def compute_price_indicators(prices_df: pd.DataFrame) -> pd.DataFrame:
    """Compute causal indicators independently per ticker (no cross-ticker or future leakage)."""
    parts = [
        _compute_single_ticker_indicators(sub)
        for _, sub in prices_df.groupby("ticker", sort=False)
    ]
    out = pd.concat(parts, ignore_index=True)
    return out.sort_values(["ticker", "session_date"]).reset_index(drop=True)
