"""Create a reproducible stratified train/test split."""
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

TARGET = "low_yield_risk"

def create_and_save_split(df: pd.DataFrame, output_dir: str | Path, random_state: int = 42):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    X = df.drop(columns=[TARGET])
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=random_state, stratify=y
    )

    X_train.to_csv(output_dir / "X_train.csv", index=False)
    X_test.to_csv(output_dir / "X_test.csv", index=False)
    y_train.to_frame(TARGET).to_csv(output_dir / "y_train.csv", index=False)
    y_test.to_frame(TARGET).to_csv(output_dir / "y_test.csv", index=False)

    return X_train, X_test, y_train, y_test
