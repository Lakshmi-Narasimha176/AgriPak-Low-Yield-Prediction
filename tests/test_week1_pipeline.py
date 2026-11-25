"""Unit tests for the AgriPak Week 1 pipeline."""
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.data_cleaning import load_and_clean_data
from src.data_splitting import create_and_save_split
from src.baseline_model import train_and_evaluate
from src.leakage_check import create_leakage_report

def sample_frame(rows=120):
    records = []
    for i in range(rows):
        records.append({
            "region": ["North", "South", "East"][i % 3],
            "soil_type": ["Loam", "Silt", "Sandy"][i % 3],
            "crop": ["Maize", "Rice", "Wheat"][i % 3],
            "weather_condition": ["Sunny", "Rainy", "Cloudy"][i % 3],
            "rainfall_mm": float(100 + (i % 17) * 10),
            "temperature_c": float(18 + (i % 12)),
            "fertilizer_used": i % 2,
            "irrigation_used": (i // 2) % 2,
            "days_to_harvest": 60 + (i % 90),
            "low_yield_risk": int((i % 5) in (0, 1)),
        })
    return pd.DataFrame(records)

class TestDataCleaning(unittest.TestCase):
    def write_csv(self, frame, directory):
        path = Path(directory) / "sample.csv"
        frame.to_csv(path, index=False)
        return path

    def test_valid_data_loads_and_has_expected_columns(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = load_and_clean_data(self.write_csv(sample_frame(), tmp))
        self.assertEqual(len(result), 120)
        self.assertEqual(result["low_yield_risk"].isin([0, 1]).all(), True)

    def test_fractional_target_is_rejected_not_truncated(self):
        frame = sample_frame()
        frame["low_yield_risk"] = frame["low_yield_risk"].astype(float)
        frame.loc[0, "low_yield_risk"] = 0.7
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, "low_yield_risk must contain only 0 and 1"):
                load_and_clean_data(self.write_csv(frame, tmp))

    def test_invalid_binary_predictor_is_rejected(self):
        frame = sample_frame()
        frame["fertilizer_used"] = frame["fertilizer_used"].astype(float)
        frame.loc[0, "fertilizer_used"] = 0.5
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, "fertilizer_used must contain only 0 and 1"):
                load_and_clean_data(self.write_csv(frame, tmp))

    def test_fractional_days_to_harvest_are_rejected(self):
        frame = sample_frame()
        frame["days_to_harvest"] = frame["days_to_harvest"].astype(float)
        frame.loc[0, "days_to_harvest"] = 60.5
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, "whole-number day counts"):
                load_and_clean_data(self.write_csv(frame, tmp))

class TestWeekOnePipeline(unittest.TestCase):
    def test_split_is_reproducible_and_stratified(self):
        frame = sample_frame()
        with tempfile.TemporaryDirectory() as tmp:
            first = create_and_save_split(frame, Path(tmp) / "first", random_state=42)
            second = create_and_save_split(frame, Path(tmp) / "second", random_state=42)
        self.assertTrue(first[0].equals(second[0]))
        self.assertTrue(first[1].equals(second[1]))
        self.assertEqual(len(first[0]), 96)
        self.assertEqual(len(first[1]), 24)
        self.assertAlmostEqual(first[2].mean(), frame["low_yield_risk"].mean(), delta=0.03)

    def test_baseline_and_leakage_report_are_generated(self):
        frame = sample_frame()
        with tempfile.TemporaryDirectory() as tmp:
            X_train, X_test, y_train, y_test = create_and_save_split(
                frame, Path(tmp) / "processed", random_state=42
            )
            metrics = train_and_evaluate(
                X_train, X_test, y_train, y_test, Path(tmp) / "reports"
            )
            report = create_leakage_report(
                frame, Path(tmp) / "reports" / "leakage_report.csv"
            )
            self.assertTrue((Path(tmp) / "reports" / "baseline_metrics.json").exists())
            self.assertTrue((Path(tmp) / "reports" / "classification_report.txt").exists())
            self.assertEqual(metrics["test_rows"], 24)
            self.assertEqual(len(report), 9)
            self.assertIn("above_threshold", report.columns)

if __name__ == "__main__":
    unittest.main()
