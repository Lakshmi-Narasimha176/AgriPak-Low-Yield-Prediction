"""Load and clean the AgriPak crop dataset."""
from pathlib import Path
import pandas as pd

TARGET = "low_yield_risk"
CATEGORICAL_COLUMNS = ["region", "soil_type", "crop", "weather_condition"]
NUMERIC_COLUMNS = [
    "rainfall_mm", "temperature_c", "fertilizer_used",
    "irrigation_used", "days_to_harvest"
]
EXPECTED_COLUMNS = CATEGORICAL_COLUMNS + NUMERIC_COLUMNS + [TARGET]

def load_and_clean_data(input_path: str | Path) -> pd.DataFrame:
    """Load CSV, validate schema, normalize values, and clean data types."""
    df = pd.read_csv(input_path)

    missing_columns = sorted(set(EXPECTED_COLUMNS) - set(df.columns))
    extra_columns = sorted(set(df.columns) - set(EXPECTED_COLUMNS))
    if missing_columns:
        raise ValueError(f"Dataset is missing required columns: {missing_columns}")
    if extra_columns:
        raise ValueError(f"Unexpected columns found; review schema first: {extra_columns}")

    for column in NUMERIC_COLUMNS + [TARGET]:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    for column in CATEGORICAL_COLUMNS:
        df[column] = df[column].astype("string").str.strip()
        df[column] = df[column].replace("", pd.NA)

    df = df.drop_duplicates().copy()

    # A missing target cannot be used for supervised training.
    df = df.dropna(subset=[TARGET]).copy()
    df[TARGET] = df[TARGET].astype(int)
    if not set(df[TARGET].unique()).issubset({0, 1}):
        raise ValueError("Target low_yield_risk must contain only 0 and 1.")

    # Validate binary indicators while allowing missing predictor values.
    for column in ["fertilizer_used", "irrigation_used"]:
        values = set(df[column].dropna().unique())
        if not values.issubset({0, 1}):
            raise ValueError(f"{column} must contain only 0 and 1; found {values}")
        df[column] = df[column].astype("Int64")

    # Imputation of predictor columns is intentionally performed by the
    # sklearn pipeline after the split, fitted on training data only.
    df["days_to_harvest"] = df["days_to_harvest"].astype("Int64")
    return df[EXPECTED_COLUMNS].reset_index(drop=True)
