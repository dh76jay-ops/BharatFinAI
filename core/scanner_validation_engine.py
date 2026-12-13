"""Historical signal validation for BharatFinAI Advanced Market Scanner.

Signals are generated using information available at each historical close.
Forward outcomes are measured separately using subsequent OHLCV bars.
This module reports research metrics, not trading recommendations.
"""

from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd

from core.market_scanner_engine import (
    compute_indicators,
    _classify_setup,
)


DEFAULT_HORIZONS = (5, 10, 20)

NON_SIGNAL_SETUP = "No Clear Setup"


def _safe_number(value):
    """Convert a pandas/numpy value to a finite float or None."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None

    return number if np.isfinite(number) else None


def validate_historical_signals(
    history: pd.DataFrame,
    symbol: str = "UNKNOWN",
    horizons: Iterable[int] = DEFAULT_HORIZONS,
) -> pd.DataFrame:
    """Detect historical scanner setups and evaluate subsequent price movement.

    Return calculations:
    - Forward return: close-to-close from signal close to horizon close.
    - MFE: highest subsequent high relative to signal close.
    - MAE: lowest subsequent low relative to signal close.

    The signal candle itself is excluded from MFE/MAE.
    Incomplete forward horizons are returned as NaN.
    """

    if history is None or history.empty:
        raise ValueError("Historical OHLCV data is empty.")

    horizon_values = tuple(dict.fromkeys(int(h) for h in horizons))

    if not horizon_values or any(h <= 0 for h in horizon_values):
        raise ValueError("Horizons must contain positive trading-day integers.")

    df = compute_indicators(history)

    required_columns = {"Close", "High", "Low"}
    missing = required_columns.difference(df.columns)

    if missing:
        raise ValueError(f"Required OHLCV columns missing: {sorted(missing)}")

    records = []
    symbol = str(symbol).strip().upper()

    for position in range(len(df)):
        row = df.iloc[position]

        metrics = {
            "close": _safe_number(row["Close"]),
            "sma20": _safe_number(row["SMA20"]),
            "sma50": _safe_number(row["SMA50"]),
            "rsi14": _safe_number(row["RSI14"]),
            "adx14": _safe_number(row["ADX14"]),
            "volume_ratio20": _safe_number(row["VolumeRatio20"]),
            "macd_hist": _safe_number(row["MACD_Hist"]),
            "return20d_pct": _safe_number(row["Return20D_pct"]),
            "breakout20d": (
                bool(row["Breakout20D"])
                if pd.notna(row["Breakout20D"])
                else False
            ),
        }

        setup = _classify_setup(metrics)

        if setup == NON_SIGNAL_SETUP:
            continue

        signal_close = metrics["close"]

        if signal_close is None or signal_close <= 0:
            continue

        record = {
            "symbol": symbol,
            "signal_date": df.index[position],
            "signal_position": position,
            "signal_close": signal_close,
            "setup": setup,
            "is_actionable_signal": setup != "Mean-Reversion Watch (not a buy signal)",
        }

        for horizon in horizon_values:
            future_position = position + horizon
            suffix = f"{horizon}d"

            if future_position >= len(df):
                record[f"forward_return_{suffix}_pct"] = np.nan
                record[f"mfe_{suffix}_pct"] = np.nan
                record[f"mae_{suffix}_pct"] = np.nan
                record[f"outcome_complete_{suffix}"] = False
                continue

            future_close = _safe_number(df["Close"].iloc[future_position])

            if future_close is None:
                record[f"forward_return_{suffix}_pct"] = np.nan
                record[f"mfe_{suffix}_pct"] = np.nan
                record[f"mae_{suffix}_pct"] = np.nan
                record[f"outcome_complete_{suffix}"] = False
                continue

            future_window = df.iloc[position + 1:future_position + 1]

            highest_high = _safe_number(future_window["High"].max())
            lowest_low = _safe_number(future_window["Low"].min())

            record[f"forward_return_{suffix}_pct"] = (
                (future_close / signal_close - 1.0) * 100.0
            )

            record[f"mfe_{suffix}_pct"] = (
                (highest_high / signal_close - 1.0) * 100.0
                if highest_high is not None else np.nan
            )

            record[f"mae_{suffix}_pct"] = (
                (lowest_low / signal_close - 1.0) * 100.0
                if lowest_low is not None else np.nan
            )

            record[f"outcome_complete_{suffix}"] = True

        records.append(record)

    return pd.DataFrame(records)


def summarize_signal_validation(
    signals: pd.DataFrame,
    horizon: int = 20,
) -> dict:
    """Summarize historical forward-return outcomes for one horizon."""

    if signals is None or signals.empty:
        return {
            "signal_count": 0,
            "evaluated_count": 0,
            "win_rate_pct": None,
            "mean_return_pct": None,
            "median_return_pct": None,
        }

    column = f"forward_return_{int(horizon)}d_pct"

    if column not in signals.columns:
        raise ValueError(f"Missing forward-return column: {column}")

    eligible = signals[
        signals["is_actionable_signal"].fillna(False)
    ]

    returns = pd.to_numeric(
        eligible[column], errors="coerce"
    ).dropna()

    if returns.empty:
        return {
            "signal_count": int(len(eligible)),
            "evaluated_count": 0,
            "win_rate_pct": None,
            "mean_return_pct": None,
            "median_return_pct": None,
        }

    return {
        "signal_count": int(len(eligible)),
        "evaluated_count": int(len(returns)),
        "win_rate_pct": float((returns > 0).mean() * 100.0),
        "mean_return_pct": float(returns.mean()),
        "median_return_pct": float(returns.median()),
        "positive_signals": int((returns > 0).sum()),
        "negative_signals": int((returns < 0).sum()),
        "breakeven_signals": int((returns == 0).sum()),
    }
