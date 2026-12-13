import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from core.scanner_validation_engine import (
    validate_historical_signals,
    summarize_signal_validation,
)


def make_test_history(n=40):
    close = np.arange(100.0, 100.0 + n)

    return pd.DataFrame(
        {
            "Open": close - 0.5,
            "High": close + 2.0,
            "Low": close - 2.0,
            "Close": close,
            "Volume": np.full(n, 250000.0),
        },
        index=pd.bdate_range("2024-01-01", periods=n),
    )


class TestHistoricalSignalValidation(unittest.TestCase):

    @patch(
        "core.scanner_validation_engine._classify_setup",
        return_value="Trend Continuation",
    )
    def test_historical_signals_are_detected(self, mock_setup):
        result = validate_historical_signals(
            make_test_history(),
            symbol="TEST",
        )

        self.assertFalse(result.empty)
        self.assertTrue((result["symbol"] == "TEST").all())
        self.assertTrue((result["setup"] == "Trend Continuation").all())

    @patch(
        "core.scanner_validation_engine._classify_setup",
        return_value="Trend Continuation",
    )
    def test_forward_returns_are_calculated_correctly(self, mock_setup):
        result = validate_historical_signals(
            make_test_history(),
            symbol="TEST",
            horizons=(5,),
        )

        row = result[result["signal_position"] == 10].iloc[0]

        expected = ((115.0 / 110.0) - 1.0) * 100.0

        self.assertAlmostEqual(
            row["forward_return_5d_pct"],
            expected,
            places=6,
        )

    @patch(
        "core.scanner_validation_engine._classify_setup",
        return_value="Trend Continuation",
    )
    def test_mfe_and_mae_are_calculated(self, mock_setup):
        result = validate_historical_signals(
            make_test_history(),
            symbol="TEST",
            horizons=(5,),
        )

        row = result[result["signal_position"] == 10].iloc[0]

        expected_mfe = ((117.0 / 110.0) - 1.0) * 100.0
        expected_mae = ((109.0 / 110.0) - 1.0) * 100.0

        self.assertAlmostEqual(row["mfe_5d_pct"], expected_mfe)
        self.assertAlmostEqual(row["mae_5d_pct"], expected_mae)

    @patch(
        "core.scanner_validation_engine._classify_setup",
        return_value="Trend Continuation",
    )
    def test_incomplete_forward_horizon_is_not_evaluated(self, mock_setup):
        result = validate_historical_signals(
            make_test_history(),
            symbol="TEST",
            horizons=(20,),
        )

        last_row = result.iloc[-1]

        self.assertFalse(last_row["outcome_complete_20d"])
        self.assertTrue(np.isnan(last_row["forward_return_20d_pct"]))

    @patch(
        "core.scanner_validation_engine._classify_setup",
        return_value="Mean-Reversion Watch (not a buy signal)",
    )
    def test_mean_reversion_is_not_actionable(self, mock_setup):
        result = validate_historical_signals(
            make_test_history(),
            symbol="TEST",
            horizons=(5,),
        )

        self.assertFalse(result["is_actionable_signal"].any())

    def test_empty_history_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "empty"):
            validate_historical_signals(pd.DataFrame())

    def test_invalid_horizon_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "positive"):
            validate_historical_signals(
                make_test_history(),
                horizons=(0,),
            )

    @patch(
        "core.scanner_validation_engine._classify_setup",
        return_value="Trend Continuation",
    )
    def test_validation_summary(self, mock_setup):
        result = validate_historical_signals(
            make_test_history(),
            symbol="TEST",
            horizons=(5,),
        )

        summary = summarize_signal_validation(result, horizon=5)

        self.assertGreater(summary["signal_count"], 0)
        self.assertGreater(summary["evaluated_count"], 0)
        self.assertEqual(summary["win_rate_pct"], 100.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
