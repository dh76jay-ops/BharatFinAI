import unittest

import numpy as np
import pandas as pd

from core.market_scanner_engine import (
    DEFAULT_WEIGHTS,
    ScannerConfig,
    analyze_symbol,
    calculate_risk_position_size,
    compute_indicators,
    market_regime,
    scan_universe,
)


def make_ohlcv(n=320, start=100.0, drift=0.001, seed=7, volume=250_000):
    rng = np.random.default_rng(seed)
    returns = drift + rng.normal(0, 0.009, n)
    close = start * np.cumprod(1 + returns)
    open_ = np.r_[close[0], close[:-1]] * (1 + rng.normal(0, 0.002, n))
    high = np.maximum(open_, close) * (1 + rng.uniform(0.001, 0.012, n))
    low = np.minimum(open_, close) * (1 - rng.uniform(0.001, 0.012, n))
    vol = rng.integers(int(volume * 0.6), int(volume * 1.5), n).astype(float)
    idx = pd.bdate_range("2024-01-01", periods=n)
    return pd.DataFrame({"Open": open_, "High": high, "Low": low, "Close": close, "Volume": vol}, index=idx)


class TestIndicatorEngine(unittest.TestCase):
    def test_indicators_produce_expected_columns(self):
        df = compute_indicators(make_ohlcv())
        for column in ("SMA20", "SMA50", "SMA200", "EMA20", "RSI14", "MACD_Hist", "ATR14", "ADX14", "VolumeRatio20", "Prior20DHigh", "High252D", "RangePosition252D_pct"):
            self.assertIn(column, df.columns)
        self.assertTrue(np.isfinite(df["SMA200"].iloc[-1]))
        self.assertTrue(0 <= df["RSI14"].iloc[-1] <= 100)
        self.assertGreater(df["ATR14"].iloc[-1], 0)

    def test_52_week_range_not_reported_when_history_is_short(self):
        metrics = analyze_symbol("TEST", make_ohlcv(n=200))
        self.assertIsNone(metrics["range_position252d_pct"])
        self.assertTrue(any("252 daily bars" in flag for flag in metrics["data_flags"]))

    def test_full_history_has_252_bar_range(self):
        metrics = analyze_symbol("TEST", make_ohlcv(n=300))
        self.assertIsNotNone(metrics["range_position252d_pct"])
        self.assertGreaterEqual(metrics["range_position252d_pct"], 0)
        self.assertLessEqual(metrics["range_position252d_pct"], 100)

    def test_missing_close_is_rejected(self):
        bad = pd.DataFrame({"Open": [1, 2], "High": [2, 3], "Low": [0.5, 1], "Volume": [100, 100]})
        with self.assertRaisesRegex(ValueError, "Close"):
            compute_indicators(bad)

    def test_multiindex_yfinance_columns_supported(self):
        df = make_ohlcv()
        df.columns = pd.MultiIndex.from_product([df.columns, ["TEST.NS"]])
        result = compute_indicators(df)
        self.assertIn("SMA20", result.columns)


class TestRankingAndRegime(unittest.TestCase):
    def test_weights_are_normalized(self):
        config = ScannerConfig(weights={"trend": 2, "relative_strength": 1})
        weights = config.validated_weights()
        self.assertAlmostEqual(sum(weights.values()), 1.0)
        self.assertAlmostEqual(weights["trend"], 2 / 3)

    def test_invalid_all_zero_weights_rejected(self):
        with self.assertRaises(ValueError):
            ScannerConfig(weights={k: 0 for k in DEFAULT_WEIGHTS}).validated_weights()

    def test_scan_returns_rank_and_breadth(self):
        histories = {
            "AAA": make_ohlcv(n=320, drift=0.002, seed=11),
            "BBB": make_ohlcv(n=320, start=200, drift=-0.0005, seed=13),
        }
        benchmark = make_ohlcv(n=320, drift=0.0005, seed=17)
        results, summary = scan_universe(histories, benchmark)
        self.assertEqual(len(results), 2)
        self.assertEqual(results["rank"].tolist(), [1, 2])
        self.assertTrue(results["score"].between(0, 100).all())
        self.assertIn("regime", summary)
        self.assertEqual(summary["breadth"]["symbols_scanned"], 2)
        self.assertIn("symbols_failed", summary["breadth"])

    def test_bad_symbol_error_is_reported_not_silently_dropped(self):
        good = make_ohlcv()
        bad = pd.DataFrame({"Open": [1, 2]})
        results, summary = scan_universe({"GOOD": good, "BAD": bad})
        self.assertEqual(len(results), 1)
        self.assertEqual(summary["breadth"]["symbols_failed"][0]["symbol"], "BAD")

    def test_market_regime_returns_key_fields(self):
        summary = market_regime(make_ohlcv(n=320, drift=0.0015))
        self.assertIn(summary["regime"], {"BULL_TREND", "BEAR_TREND", "TRANSITION / RANGE", "INSUFFICIENT_HISTORY"})
        self.assertIn("benchmark_sma200", summary)


class TestRiskSizing(unittest.TestCase):
    def test_position_size_respects_risk_and_value_caps(self):
        result = calculate_risk_position_size(100_000, 100, 95, risk_budget_pct=1, max_position_pct=10)
        self.assertEqual(result["quantity"], 100)
        self.assertLessEqual(result["estimated_stop_risk"], 1_000)
        self.assertLessEqual(result["estimated_position_value"], 10_000)

    def test_invalid_position_size_inputs_rejected(self):
        with self.assertRaises(ValueError):
            calculate_risk_position_size(100_000, 100, 100)
        with self.assertRaises(ValueError):
            calculate_risk_position_size(100_000, 100, 95, risk_budget_pct=0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
