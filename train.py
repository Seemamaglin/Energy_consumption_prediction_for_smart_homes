"""
Train a Linear Regression model to predict home appliance energy consumption
using the UCI 'energydata_complete.csv' dataset.

Steps:
- Load dataset from data/energydata_complete.csv
- Select relevant temperature/humidity/pressure/wind/visibility features
- Target: 'Appliances'
- Handle missing values
- Train/test split
- Train Linear Regression
- Evaluate with MAE and RMSE
- Save model to model/model.pkl
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.preprocessing import (
    FEATURE_COLUMNS_DEFAULT,
    TARGET_COLUMN_DEFAULT,
    clean_numeric,
    select_features,
)
from src.utils import ensure_directories, MODEL_PATH

DATA_PATH = Path("data") / "energydata_complete.csv"


def load_dataset(path: Path) -> pd.DataFrame:
    """Load dataset, parsing dates when present, and coerce numeric columns.

    The UCI dataset contains a 'date' column; we parse it if present.
    """
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at '{path}'. Please place 'energydata_complete.csv' in the 'data/' directory."
        )
    df = pd.read_csv(path)

    # Optional: parse 'date' column if it exists
    if "date" in df.columns:
        # Do not set index here to keep a flat frame; we can engineer time features later if desired
        df["date"] = pd.to_datetime(df["date"], errors="coerce")

    # Coerce numerics where possible
    df = clean_numeric(df)
    return df


def build_pipeline() -> Pipeline:
    """Build a preprocessing + Linear Regression pipeline.

    - Impute missing values with median
    - Optionally scale features to zero-mean/unit-variance (helps numerical stability)
    - LinearRegression as the estimator
    """
    pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler(with_mean=True, with_std=True)),
            ("regressor", LinearRegression(n_jobs=None)),
        ]
    )
    return pipeline


def train_and_evaluate(
    df: pd.DataFrame,
    feature_columns: list[str] = FEATURE_COLUMNS_DEFAULT,
    target_column: str = TARGET_COLUMN_DEFAULT,
    test_size: float = 0.2,
    random_state: int = 42,
) -> Tuple[Pipeline, dict]:
    """Train model and return fitted pipeline plus metrics.

    - Selects features/target with safety for missing columns (intersect)
    - Splits into train/test
    - Trains pipeline
    - Evaluates on test split (MAE, RMSE)
    - Attaches 'feature_names_' and 'target_name_' to the pipeline for app usage
    """
    X, y = select_features(df, feature_columns, target_column)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    pipeline = build_pipeline()
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)

    mae = mean_absolute_error(y_test, y_pred)
    rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))

    # Attach helpful metadata to the trained pipeline
    pipeline.feature_names_ = list(X.columns)
    pipeline.target_name_ = target_column
    pipeline.metrics_ = {"MAE": float(mae), "RMSE": float(rmse)}

    metrics = {"MAE": float(mae), "RMSE": float(rmse)}
    return pipeline, metrics


def main() -> None:
    ensure_directories()

    try:
        df = load_dataset(DATA_PATH)
    except FileNotFoundError as e:
        # Friendly message and early exit when dataset is missing
        print(str(e))
        return

    model, metrics = train_and_evaluate(df)

    # Persist model
    model_dir = Path(MODEL_PATH).parent
    os.makedirs(model_dir, exist_ok=True)
    joblib.dump(model, MODEL_PATH)

    # Print evaluation metrics
    print("Model trained and saved to:", MODEL_PATH)
    print("Evaluation metrics on test set:")
    print(f"- MAE:  {metrics['MAE']:.3f}")
    print(f"- RMSE: {metrics['RMSE']:.3f}")


if __name__ == "__main__":
    main()
