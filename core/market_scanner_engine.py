"""Research-oriented OHLCV scanner engine for BharatFinAI.

Phase 1 focuses on transparent metrics and ranking. It does not issue trade
recommendations and does not contain a backtesting engine.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from math import floor
from typing import Any, Mapping, Optional

import numpy as np
import pandas as pd


# Initial engineering weights, not statistically validated or optimized.
DEFAULT_WEIGHTS: dict[str, float] = {
    "trend": 0.20,
    "relative_strength": 0.20,
    "momentum": 0.15,
    "volume": 0.10,
    "liquidity": 0.10,
    "volatility_risk": 0.10,
    "regime_fit": 0.05,
    "data_quality": 0.10,
}

# Nifty 50 constituent snapshot, checked against a published NSE Indices file
# on 2026-10-06. Index memberships can change; maintain this file at rebalances.
NIFTY_50_SNAPSHOT_DATE = "2026-10-06"
NIFTY_50_SYMBOLS: tuple[str, ...] = (
    "ADANIENT", "ADANIPORTS", "APOLLOHOSP", "ASIANPAINT", "AXISBANK",
    "BSE", "BAJAJ-AUTO", "BAJFINANCE", "BAJAJFINSV", "BEL",
    "BHARTIARTL", "CIPLA", "COALINDIA", "DRREDDY", "EICHERMOT",
    "ETERNAL", "GRASIM", "HCLTECH", "HDFCBANK", "HDFCLIFE",
    "HINDALCO", "HINDUNILVR", "ICICIBANK", "ITC", "INFY",
    "INDIGO", "JSWSTEEL", "JIOFIN", "KOTAKBANK", "LT",
    "M&M", "MARUTI", "MAXHEALTH", "NTPC", "NESTLEIND",
    "ONGC", "POWERGRID", "RELIANCE", "SBILIFE", "SHRIRAMFIN",
    "SBIN", "SUNPHARMA", "TCS", "TATACONSUM", "TMPV",
    "TATASTEEL", "TECHM", "TITAN", "TRENT", "ULTRACEMCO",
)


@dataclass(frozen=True)
class ScannerConfig:
    min_history_bars: int = 200
    min_avg_turnover_cr: float = 5.0
    atr_stop_multiple: float = 2.0
    max_position_pct: float = 10.0
    weights: Mapping[str, float] = field(default_factory=lambda: DEFAULT_WEIGHTS.copy())

    def validated_weights(self) -> dict[str, float]:
        values = {k: max(0.0, float(self.weights.get(k, 0.0))) for k in DEFAULT_WEIGHTS}
        total = sum(values.values())
        if total <= 0:
            raise ValueError("At least one scanner score weight must be positive.")
        return {k: v / total for k, v in values.items()}


def _clamp(value: float, low: float = 0.0, high: float = 100.0) -> float:
    return float(np.clip(value, low, high))


def _safe_float(value: Any) -> Optional[float]:
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return result if np.isfinite(result) else None


def _prepare_ohlcv(history: pd.DataFrame) -> pd.DataFrame:
    if history is None or not isinstance(history, pd.DataFrame) or history.empty:
        raise ValueError("No OHLCV history supplied.")

    frame = history.copy()
    if isinstance(frame.columns, pd.MultiIndex):
        # Accept yfinance's multi-level columns when a single ticker was returned.
        new_cols = []
        for col in frame.columns:
            parts = [str(p) for p in col if str(p) not in ("", "None")]
            # Prefer a known OHLCV label from any level.
            found = next((p for p in parts if p.lower() in {"open", "high", "low", "close", "volume", "adj close"}), parts[0] if parts else "")
            new_cols.append(found)
        frame.columns = new_cols

    rename: dict[Any, str] = {}
    for col in frame.columns:
        lower = str(col).strip().lower()
        if lower in {"open", "high", "low", "close", "volume"}:
            rename[col] = lower.title()
        elif lower == "adj close":
            rename[col] = "Adj Close"
    frame = frame.rename(columns=rename)

    if "Close" not in frame.columns:
        raise ValueError("OHLCV history must contain a Close column.")

    close = pd.to_numeric(frame["Close"], errors="coerce")
    for col in ("Open", "High", "Low"):
        if col not in frame.columns:
            frame[col] = close
        frame[col] = pd.to_numeric(frame[col], errors="coerce")
    if "Volume" not in frame.columns:
        frame["Volume"] = np.nan
    frame["Volume"] = pd.to_numeric(frame["Volume"], errors="coerce")
    frame["Close"] = close

    try:
        frame.index = pd.to_datetime(frame.index)
    except (TypeError, ValueError):
        pass
    frame = frame.loc[~frame.index.duplicated(keep="last")].sort_index()
    frame = frame.dropna(subset=["Close"])
    frame = frame[(frame["Close"] > 0) & np.isfinite(frame["Close"])]
    if frame.empty:
        raise ValueError("No valid positive Close prices after cleaning.")
    return frame


def compute_indicators(history: pd.DataFrame) -> pd.DataFrame:
    """Return cleaned OHLCV plus trend, momentum, volatility and volume fields."""
    df = _prepare_ohlcv(history)
    close, high, low, open_, volume = (df[c] for c in ("Close", "High", "Low", "Open", "Volume"))

    for window in (20, 50, 200):
        df[f"SMA{window}"] = close.rolling(window, min_periods=window).mean()
        df[f"EMA{window}"] = close.ewm(span=window, adjust=False, min_periods=window).mean()

    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    avg_loss = loss.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    rsi = rsi.mask((avg_loss == 0) & (avg_gain > 0), 100.0)
    rsi = rsi.mask((avg_gain == 0) & (avg_loss > 0), 0.0)
    df["RSI14"] = rsi

    ema12 = close.ewm(span=12, adjust=False, min_periods=12).mean()
    ema26 = close.ewm(span=26, adjust=False, min_periods=26).mean()
    df["MACD"] = ema12 - ema26
    df["MACD_Signal"] = df["MACD"].ewm(span=9, adjust=False, min_periods=9).mean()
    df["MACD_Hist"] = df["MACD"] - df["MACD_Signal"]

    prev_close = close.shift(1)
    true_range = pd.concat(
        [(high - low).abs(), (high - prev_close).abs(), (low - prev_close).abs()], axis=1
    ).max(axis=1)
    df["ATR14"] = true_range.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()

    up_move = high.diff()
    down_move = -low.diff()
    plus_dm = up_move.where((up_move > down_move) & (up_move > 0), 0.0)
    minus_dm = down_move.where((down_move > up_move) & (down_move > 0), 0.0)
    atr_safe = df["ATR14"].replace(0, np.nan)
    plus_di = 100 * plus_dm.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean() / atr_safe
    minus_di = 100 * minus_dm.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean() / atr_safe
    di_sum = (plus_di + minus_di).replace(0, np.nan)
    dx = 100 * (plus_di - minus_di).abs() / di_sum
    df["ADX14"] = dx.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    df["PlusDI14"] = plus_di
    df["MinusDI14"] = minus_di

    df["VolumeSMA20"] = volume.rolling(20, min_periods=20).mean()
    df["VolumeRatio20"] = volume / df["VolumeSMA20"].replace(0, np.nan)
    df["Turnover"] = close * volume
    df["AvgTurnover20"] = df["Turnover"].rolling(20, min_periods=20).mean()
    df["Return1D_pct"] = close.pct_change() * 100.0
    df["Return20D_pct"] = close.pct_change(20) * 100.0
    df["Return60D_pct"] = close.pct_change(60) * 100.0
    df["Return120D_pct"] = close.pct_change(120) * 100.0
    df["Gap_pct"] = (open_ / prev_close - 1.0) * 100.0
    df["ATR_pct"] = (df["ATR14"] / close) * 100.0

    # Exclude the current bar for breakout comparison: avoids comparing a high to itself.
    df["Prior20DHigh"] = high.rolling(20, min_periods=20).max().shift(1)
    df["Prior20DLow"] = low.rolling(20, min_periods=20).min().shift(1)
    df["Breakout20D"] = close > df["Prior20DHigh"]

    # Only call this a 52-week position after a full ~252-session window exists.
    df["High252D"] = high.rolling(252, min_periods=252).max()
    df["Low252D"] = low.rolling(252, min_periods=252).min()
    range_ = df["High252D"] - df["Low252D"]
    df["RangePosition252D_pct"] = ((close - df["Low252D"]) / range_.replace(0, np.nan)) * 100.0
    return df


def _period_return(close: pd.Series, bars: int) -> Optional[float]:
    if len(close) <= bars:
        return None
    first, last = _safe_float(close.iloc[-bars - 1]), _safe_float(close.iloc[-1])
    if first is None or last is None or first == 0:
        return None
    return (last / first - 1.0) * 100.0


def market_regime(benchmark_history: pd.DataFrame) -> dict[str, Any]:
    """Classify benchmark regime from observable daily bars only."""
    df = compute_indicators(benchmark_history)
    last = df.iloc[-1]
    price = _safe_float(last["Close"])
    sma50 = _safe_float(last["SMA50"])
    sma200 = _safe_float(last["SMA200"])
    ret20 = _safe_float(last["Return20D_pct"])
    vol20 = _safe_float(df["Return1D_pct"].tail(20).std() * np.sqrt(252))

    enough_for_long_trend = sma200 is not None
    if enough_for_long_trend and price is not None and sma50 is not None and price > sma50 > sma200 and (ret20 or 0) > 0:
        regime = "BULL_TREND"
    elif enough_for_long_trend and price is not None and sma50 is not None and price < sma50 < sma200 and (ret20 or 0) < 0:
        regime = "BEAR_TREND"
    elif sma50 is not None and price is not None and ret20 is not None:
        regime = "TRANSITION / RANGE"
    else:
        regime = "INSUFFICIENT_HISTORY"

    return {
        "regime": regime,
        "benchmark_close": price,
        "benchmark_sma20": _safe_float(last.get("SMA20")),
        "benchmark_sma50": sma50,
        "benchmark_sma200": sma200,
        "benchmark_return_20d_pct": ret20,
        "benchmark_return_60d_pct": _safe_float(last.get("Return60D_pct")),
        "benchmark_annualized_vol20": vol20,
        "history_bars": int(len(df)),
    }


def _component_scores(metrics: dict[str, Any], regime: Optional[Mapping[str, Any]]) -> dict[str, float]:
    close = metrics.get("close")
    sma20, sma50, sma200 = metrics.get("sma20"), metrics.get("sma50"), metrics.get("sma200")

    trend_parts = []
    for ma, weight in ((sma20, 0.25), (sma50, 0.35), (sma200, 0.25)):
        if close is not None and ma is not None:
            trend_parts.append((100.0 if close > ma else 0.0) * weight)
    alignment = 100.0 if sma20 is not None and sma50 is not None and sma20 > sma50 else 0.0
    trend_parts.append(alignment * 0.15)
    # Missing long-term averages do not get a fabricated pass; down-weight remaining checks.
    available_trend_weight = sum(w for ma, w in ((sma20, .25), (sma50, .35), (sma200, .25)) if close is not None and ma is not None) + (.15 if sma20 is not None and sma50 is not None else 0)
    trend_score = _clamp(sum(trend_parts) / available_trend_weight) if available_trend_weight > 0 else 50.0

    rsi = metrics.get("rsi14")
    if rsi is None:
        rsi_score = 50.0
    elif rsi < 30:
        rsi_score = 35.0 + rsi * 0.5  # Oversold is a watch condition, not automatically bullish.
    elif rsi <= 70:
        rsi_score = 50.0 + (rsi - 50.0) * 1.25
    elif rsi <= 80:
        rsi_score = 75.0 - (rsi - 70.0) * 4.0
    else:
        rsi_score = 25.0
    macd_hist = metrics.get("macd_hist")
    macd_score = 75.0 if macd_hist is not None and macd_hist > 0 else (25.0 if macd_hist is not None else 50.0)
    roc20 = metrics.get("return20d_pct")
    roc_score = _clamp(50 + (roc20 or 0) * 2.5) if roc20 is not None else 50.0
    momentum_score = _clamp(0.45 * rsi_score + 0.35 * macd_score + 0.20 * roc_score)

    rs60 = metrics.get("relative_strength_60d_pct")
    rs20 = metrics.get("relative_strength_20d_pct")
    if rs60 is None and rs20 is None:
        relative_strength_score = 50.0
    else:
        rs_score60 = _clamp(50 + (rs60 or 0) * 2.0)
        rs_score20 = _clamp(50 + (rs20 or 0) * 1.5)
        if rs60 is None:
            relative_strength_score = rs_score20
        elif rs20 is None:
            relative_strength_score = rs_score60
        else:
            relative_strength_score = 0.7 * rs_score60 + 0.3 * rs_score20

    volume_ratio = metrics.get("volume_ratio20")
    if volume_ratio is None:
        volume_score = 50.0
    elif volume_ratio < 0.5:
        volume_score = 20.0
    elif volume_ratio < 1.0:
        volume_score = 35.0 + (volume_ratio - 0.5) * 30.0
    else:
        volume_score = _clamp(50 + (volume_ratio - 1.0) * 25.0)
    if metrics.get("breakout20d") is True:
        volume_score = _clamp(volume_score + 10)

    turnover_cr = metrics.get("avg_turnover20_cr")
    if turnover_cr is None:
        liquidity_score = 30.0
    elif turnover_cr < 1:
        liquidity_score = 10.0
    elif turnover_cr < 5:
        liquidity_score = 25.0 + (turnover_cr - 1) * 6.25
    elif turnover_cr < 25:
        liquidity_score = 50.0 + (turnover_cr - 5) * 1.25
    elif turnover_cr < 100:
        liquidity_score = 75.0 + (turnover_cr - 25) * 0.2
    else:
        liquidity_score = 90.0

    atr_pct = metrics.get("atr_pct")
    if atr_pct is None:
        volatility_score = 40.0
    elif atr_pct <= 1.5:
        volatility_score = 90.0
    elif atr_pct <= 3:
        volatility_score = 75.0
    elif atr_pct <= 5:
        volatility_score = 55.0
    elif atr_pct <= 8:
        volatility_score = 30.0
    else:
        volatility_score = 10.0

    market = (regime or {}).get("regime", "INSUFFICIENT_HISTORY")
    if market == "BULL_TREND":
        regime_fit = 85.0 if close is not None and sma50 is not None and close > sma50 else 30.0
    elif market == "BEAR_TREND":
        regime_fit = 30.0 if close is not None and sma50 is not None and close > sma50 else 55.0
    elif market == "TRANSITION / RANGE":
        regime_fit = 55.0
    else:
        regime_fit = 50.0

    bars = int(metrics.get("history_bars") or 0)
    quality = 25.0 if bars < 60 else 50.0 if bars < 120 else 70.0 if bars < 200 else 90.0 if bars < 252 else 100.0
    if metrics.get("volume_ratio20") is None or metrics.get("avg_turnover20_cr") is None:
        quality = max(0.0, quality - 15.0)
    return {
        "trend": trend_score,
        "relative_strength": relative_strength_score,
        "momentum": momentum_score,
        "volume": _clamp(volume_score),
        "liquidity": _clamp(liquidity_score),
        "volatility_risk": _clamp(volatility_score),
        "regime_fit": _clamp(regime_fit),
        "data_quality": _clamp(quality),
    }


def _classify_setup(m: dict[str, Any]) -> str:
    close, sma20, sma50 = m.get("close"), m.get("sma20"), m.get("sma50")
    rsi, adx, volume_ratio = m.get("rsi14"), m.get("adx14"), m.get("volume_ratio20")
    if m.get("breakout20d") is True and (volume_ratio or 0) >= 1.5:
        return "20D Breakout + Volume"
    if close is not None and sma20 is not None and sma50 is not None and close > sma20 > sma50 and (rsi is None or 50 <= rsi <= 72) and (adx is None or adx >= 18):
        return "Trend Continuation"
    if close is not None and sma50 is not None and close > sma50 and sma20 is not None and abs(close / sma20 - 1) <= 0.03:
        return "Pullback in Uptrend"
    if m.get("macd_hist") is not None and m["macd_hist"] > 0 and (m.get("return20d_pct") or 0) >= 5 and (volume_ratio or 0) >= 1.2:
        return "Momentum Expansion"
    if rsi is not None and rsi < 30:
        return "Mean-Reversion Watch (not a buy signal)"
    return "No Clear Setup"


def analyze_symbol(
    symbol: str,
    history: pd.DataFrame,
    benchmark_history: Optional[pd.DataFrame] = None,
    regime: Optional[Mapping[str, Any]] = None,
    config: Optional[ScannerConfig] = None,
) -> dict[str, Any]:
    """Calculate latest-bar metrics and transparent score for one symbol."""
    config = config or ScannerConfig()
    df = compute_indicators(history)
    last = df.iloc[-1]
    close_series = df["Close"]
    metrics: dict[str, Any] = {
        "symbol": symbol.strip().upper(),
        "history_bars": int(len(df)),
        "as_of": str(df.index[-1].date()) if hasattr(df.index[-1], "date") else str(df.index[-1]),
        "close": _safe_float(last["Close"]),
        "change_1d_pct": _safe_float(last["Return1D_pct"]),
        "return20d_pct": _safe_float(last["Return20D_pct"]),
        "return60d_pct": _safe_float(last["Return60D_pct"]),
        "return120d_pct": _safe_float(last["Return120D_pct"]),
        "sma20": _safe_float(last["SMA20"]), "sma50": _safe_float(last["SMA50"]), "sma200": _safe_float(last["SMA200"]),
        "ema20": _safe_float(last["EMA20"]), "ema50": _safe_float(last["EMA50"]), "ema200": _safe_float(last["EMA200"]),
        "rsi14": _safe_float(last["RSI14"]), "macd": _safe_float(last["MACD"]),
        "macd_signal": _safe_float(last["MACD_Signal"]), "macd_hist": _safe_float(last["MACD_Hist"]),
        "adx14": _safe_float(last["ADX14"]), "atr14": _safe_float(last["ATR14"]), "atr_pct": _safe_float(last["ATR_pct"]),
        "volume": _safe_float(last["Volume"]), "volume_ratio20": _safe_float(last["VolumeRatio20"]),
        "avg_turnover20_cr": (_safe_float(last["AvgTurnover20"]) / 1e7 if _safe_float(last["AvgTurnover20"]) is not None else None),
        "gap_pct": _safe_float(last["Gap_pct"]),
        "high252d": _safe_float(last["High252D"]), "low252d": _safe_float(last["Low252D"]),
        "range_position252d_pct": _safe_float(last["RangePosition252D_pct"]),
        "prior20d_high": _safe_float(last["Prior20DHigh"]), "prior20d_low": _safe_float(last["Prior20DLow"]),
        "breakout20d": bool(last["Breakout20D"]) if pd.notna(last["Breakout20D"]) else False,
    }

    if benchmark_history is not None and not benchmark_history.empty:
        bench = _prepare_ohlcv(benchmark_history)["Close"]
        for period in (20, 60, 120):
            stock_return = _period_return(close_series, period)
            benchmark_return = _period_return(bench, period)
            metrics[f"relative_strength_{period}d_pct"] = (
                stock_return - benchmark_return
                if stock_return is not None and benchmark_return is not None
                else None
            )
    else:
        metrics["relative_strength_20d_pct"] = None
        metrics["relative_strength_60d_pct"] = None
        metrics["relative_strength_120d_pct"] = None

    components = _component_scores(metrics, regime)
    weights = config.validated_weights()
    score = sum(components[name] * weights[name] for name in weights)
    flags: list[str] = []
    if len(df) < config.min_history_bars:
        flags.append(f"History below configured minimum ({len(df)} bars; need {config.min_history_bars}).")
    if metrics["range_position252d_pct"] is None:
        flags.append("52-week range is unavailable: fewer than 252 daily bars or flat range.")
    if metrics["avg_turnover20_cr"] is None:
        flags.append("Average traded turnover is unavailable.")
    elif metrics["avg_turnover20_cr"] < config.min_avg_turnover_cr:
        flags.append(f"Average turnover is below configured floor ({config.min_avg_turnover_cr:g} crore/day).")
    if metrics["relative_strength_60d_pct"] is None:
        flags.append("Relative-strength comparison unavailable for the selected history.")

    m = {**metrics}
    m["setup"] = _classify_setup(m)
    m["score"] = round(_clamp(score), 2)
    m["score_components"] = {k: round(v, 1) for k, v in components.items()}
    m["score_weights"] = weights
    m["atr_stop"] = round(metrics["close"] - config.atr_stop_multiple * metrics["atr14"], 2) if metrics["close"] is not None and metrics["atr14"] is not None else None
    m["atr_stop_distance_pct"] = round((config.atr_stop_multiple * metrics["atr14"] / metrics["close"]) * 100, 2) if metrics["close"] and metrics["atr14"] is not None else None
    m["meets_min_history"] = len(df) >= config.min_history_bars
    m["meets_min_liquidity"] = metrics["avg_turnover20_cr"] is not None and metrics["avg_turnover20_cr"] >= config.min_avg_turnover_cr
    m["data_flags"] = flags
    m["score_explanation"] = _explain_score(m, components)
    return m


def _explain_score(metrics: Mapping[str, Any], components: Mapping[str, float]) -> str:
    ordered = sorted(components.items(), key=lambda kv: kv[1], reverse=True)
    strongest = ", ".join(f"{name.replace('_', ' ')} {value:.0f}/100" for name, value in ordered[:2])
    weakest = ", ".join(f"{name.replace('_', ' ')} {value:.0f}/100" for name, value in ordered[-2:])
    return f"Stronger components: {strongest}. Weaker components: {weakest}. Setup: {metrics.get('setup', 'unclassified')}."


def scan_universe(
    histories: Mapping[str, pd.DataFrame],
    benchmark_history: Optional[pd.DataFrame] = None,
    config: Optional[ScannerConfig] = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Analyze a mapping of symbol -> OHLCV frame; return ranked rows and regime/breadth."""
    config = config or ScannerConfig()
    regime = market_regime(benchmark_history) if benchmark_history is not None and not benchmark_history.empty else None
    rows: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []
    for symbol, history in histories.items():
        try:
            rows.append(analyze_symbol(symbol, history, benchmark_history, regime, config))
        except Exception as exc:
            errors.append({"symbol": str(symbol), "error": f"{type(exc).__name__}: {exc}"})
    results = pd.DataFrame(rows)
    if not results.empty:
        results = results.sort_values(["score", "relative_strength_60d_pct"], ascending=[False, False], na_position="last").reset_index(drop=True)
        results.insert(0, "rank", np.arange(1, len(results) + 1))
        above50 = results["sma50"].notna() & (results["close"] > results["sma50"])
        above200 = results["sma200"].notna() & (results["close"] > results["sma200"])
        returns = results["change_1d_pct"].dropna()
        advancers, decliners, unchanged = int((returns > 0).sum()), int((returns < 0).sum()), int((returns == 0).sum())
        breadth = {
            "symbols_requested": len(histories), "symbols_scanned": int(len(results)),
            "symbols_failed": errors, "advancers": advancers, "decliners": decliners,
            "unchanged": unchanged,
            "pct_above_sma50": float(above50.sum() / max(1, results["sma50"].notna().sum()) * 100) if results["sma50"].notna().any() else None,
            "pct_above_sma200": float(above200.sum() / max(1, results["sma200"].notna().sum()) * 100) if results["sma200"].notna().any() else None,
        }
    else:
        breadth = {"symbols_requested": len(histories), "symbols_scanned": 0, "symbols_failed": errors,
                   "advancers": 0, "decliners": 0, "unchanged": 0,
                   "pct_above_sma50": None, "pct_above_sma200": None}
    summary = {"regime": regime or {"regime": "BENCHMARK_NOT_SUPPLIED"}, "breadth": breadth,
               "weights_note": "Initial engineering weights; not statistically validated or optimized."}
    return results, summary


def calculate_risk_position_size(
    capital: float,
    entry_price: float,
    stop_price: float,
    risk_budget_pct: float = 1.0,
    max_position_pct: float = 10.0,
) -> dict[str, Any]:
    """Illustrative long-position size using risk budget and a position-value cap."""
    values = (capital, entry_price, stop_price, risk_budget_pct, max_position_pct)
    if any(not np.isfinite(float(v)) for v in values):
        raise ValueError("All sizing inputs must be finite numbers.")
    if capital <= 0 or entry_price <= 0 or stop_price < 0 or stop_price >= entry_price:
        raise ValueError("Require capital > 0 and 0 <= stop_price < entry_price.")
    if not (0 < risk_budget_pct <= 100 and 0 < max_position_pct <= 100):
        raise ValueError("Risk budget and position cap must be between 0 and 100 percent.")
    risk_per_share = entry_price - stop_price
    risk_budget = capital * risk_budget_pct / 100.0
    qty_by_risk = floor(risk_budget / risk_per_share)
    max_value = capital * max_position_pct / 100.0
    qty_by_value = floor(max_value / entry_price)
    qty = max(0, min(qty_by_risk, qty_by_value))
    return {
        "quantity": qty,
        "estimated_position_value": round(qty * entry_price, 2),
        "risk_budget": round(risk_budget, 2),
        "estimated_stop_risk": round(qty * risk_per_share, 2),
        "quantity_by_risk": qty_by_risk,
        "quantity_by_position_cap": qty_by_value,
    }
