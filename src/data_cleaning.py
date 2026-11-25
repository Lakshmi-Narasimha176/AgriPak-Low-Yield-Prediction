"""Load and validate the AgriPak crop dataset."""
from pathlib import Path
import pandas as pd

TARGET = "low_yield_risk"
CATEGORICAL_COLUMNS = ["region", "soil_type", "crop", "weather_condition"]
NUMERIC_COLUMNS = [
    "rainfall_mm", "temperature_c", "fertilizer_used",
    "irrigation_used", "days_to_harvest"
]
EXPECTED_COLUMNS = CATEGORICAL_COLUMNS + NUMERIC_COLUMNS + [TARGET]
BINARY_COLUMNS = ["fertilizer_used", "irrigation_used"]

def load_and_clean_data(input_path: str | Path) -> pd.DataFrame:
    """Load CSV, validate schema/labels, normalize text and remove duplicates."""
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

    # Rows with unknown labels cannot be used for supervised training.
    df = df.dropna(subset=[TARGET]).copy()

    # Validate labels BEFORE integer conversion; never silently truncate fractions.
    invalid_targets = sorted(set(df[TARGET].unique()) - {0, 1})
    if invalid_targets:
        raise ValueError(
            f"Target {TARGET} must contain only 0 and 1; found {invalid_targets}"
        )
    df[TARGET] = df[TARGET].astype(int)

    # Validate binary predictors BEFORE nullable-integer conversion.
    for column in BINARY_COLUMNS:
        values = set(df[column].dropna().unique())
        invalid_values = values - {0, 1}
        if invalid_values:
            raise ValueError(
                f"{column} must contain only 0 and 1; found {sorted(invalid_values)}"
            )
        df[column] = df[column].astype("Int64")

    # Keep days_to_harvest as nullable integer only if all observed values are whole days.
    days = df["days_to_harvest"].dropna()
    fractional_days = days[days % 1 != 0]
    if not fractional_days.empty:
        raise ValueError(
            "days_to_harvest must contain whole-number day counts; "
            f"found {fractional_days.head(5).tolist()}"
        )
    df["days_to_harvest"] = df["days_to_harvest"].astype("Int64")

    # Predictor imputation is fitted inside the sklearn pipeline on training data only.
    return df[EXPECTED_COLUMNS].reset_index(drop=True)
