"""Correlation-based leakage sanity check for every original feature."""
from pathlib import Path
import pandas as pd

TARGET = "low_yield_risk"
CATEGORICAL_COLUMNS = ["region", "soil_type", "crop", "weather_condition"]

def create_leakage_report(df: pd.DataFrame, output_path: str | Path, threshold: float = 0.90):
    rows = []
    y = df[TARGET].astype(float)

    for column in df.columns:
        if column == TARGET:
            continue

        if column in CATEGORICAL_COLUMNS:
            # For a categorical feature, one-hot encode its levels and report
            # the largest absolute Pearson correlation of any level indicator.
            encoded = pd.get_dummies(df[column], prefix=column, dtype=float)
            correlations = encoded.apply(lambda series: series.corr(y)).dropna()
            if correlations.empty:
                max_corr, associated_level = 0.0, "not_available"
            else:
                associated_level = correlations.abs().idxmax()
                max_corr = float(correlations[associated_level])
        else:
            series = pd.to_numeric(df[column], errors="coerce")
            max_corr = float(series.corr(y)) if series.notna().any() else 0.0
            associated_level = ""

        rows.append({
            "feature": column,
            "correlation": max_corr,
            "absolute_correlation": abs(max_corr),
            "strongest_category_level": associated_level,
            "above_threshold": abs(max_corr) > threshold,
        })

    report = pd.DataFrame(rows).sort_values(
        "absolute_correlation", ascending=False
    )
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    report.to_csv(output_path, index=False)
    return report
