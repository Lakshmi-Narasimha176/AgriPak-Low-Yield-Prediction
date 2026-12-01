"""Run the complete Week 1-2 AgriPak pipeline from the repository root."""
from pathlib import Path
import sys
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data_cleaning import load_and_clean_data
from src.data_splitting import create_and_save_split
from src.baseline_model import train_and_evaluate
from src.leakage_check import create_leakage_report
from src.model_comparison import compare_models

def main():
    raw_path = ROOT / "data" / "raw" / "crop_data.csv"
    processed_dir = ROOT / "data" / "processed"
    reports_dir = ROOT / "reports"

    df = load_and_clean_data(raw_path)
    df.to_csv(processed_dir / "cleaned_crop_data.csv", index=False)

    X_train, X_test, y_train, y_test = create_and_save_split(
        df, processed_dir, random_state=42
    )
    metrics = train_and_evaluate(
        X_train, X_test, y_train, y_test, reports_dir
    )
    leakage = create_leakage_report(
        df, reports_dir / "leakage_report.csv", threshold=0.90
    )
    comparison, selection = compare_models(
        X_train, X_test, y_train, y_test, reports_dir, ROOT / "models", random_state=42
    )

    print(f"Cleaned dataset: {len(df):,} rows")
    print(f"Training rows: {len(X_train):,}; test rows: {len(X_test):,}")
    print("\nBaseline metrics:")
    for name, value in metrics.items():
        if isinstance(value, float):
            print(f"  {name}: {value:.4f}")
        else:
            print(f"  {name}: {value}")
    flagged = leakage[leakage["above_threshold"]]
    print("\nLeakage scan:")
    if flagged.empty:
        print("  No feature exceeded the absolute correlation threshold of 0.90.")
    else:
        print(flagged[["feature", "correlation"]].to_string(index=False))
    print(f"\nReports saved in: {reports_dir}")
    print(f"\nSelected project model: {selection['selected_model']}")
    print(comparison[["model", "cv_recall_mean", "cv_recall_std", "test_recall"]].to_string(index=False))

if __name__ == "__main__":
    main()
