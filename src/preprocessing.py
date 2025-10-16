import pandas as pd
from typing import List, Tuple

FEATURE_COLUMNS_DEFAULT: List[str] = [
    # Common environmental and weather-related features
    "T1",  # Temperature in kitchen area
    "RH_1",  # Humidity in kitchen area
    "T2",  # Temperature in living room area
    "RH_2",  # Humidity in living room area
    "T3", "RH_3",
    "T4", "RH_4",
    "T5", "RH_5",
    "T6", "RH_6",
    "T7", "RH_7",
    "T8", "RH_8",
    "T9", "RH_9",
    # Weather from nearby station
    "T_out",  # Outdoor temperature
    "Press_mm_hg",  # Pressure
    "RH_out",  # Outdoor humidity
    "Windspeed",
    "Visibility",
    "Tdewpoint",
]

TARGET_COLUMN_DEFAULT: str = "Appliances"


def select_features(df: pd.DataFrame,
                    feature_columns: List[str] = FEATURE_COLUMNS_DEFAULT,
                    target_column: str = TARGET_COLUMN_DEFAULT
                    ) -> Tuple[pd.DataFrame, pd.Series]:
    """Select features and target from the input dataframe.

    - Ensures columns exist and handles missing ones by intersecting.
    - Returns X (features) and y (target) without rows where target is NA.
    """
    available_features = [c for c in feature_columns if c in df.columns]
    if target_column not in df.columns:
        missing = set([target_column])
        raise ValueError(f"Target column(s) missing from data: {missing}")

    # Drop rows where target is NA before selecting
    df = df.dropna(subset=[target_column])

    X = df[available_features].copy()
    y = df[target_column].copy()
    return X, y


def clean_numeric(df: pd.DataFrame) -> pd.DataFrame:
    """Coerce numeric-like columns to numeric and handle missing values.

    - Attempts to convert all columns to numeric where possible
    - Keeps non-convertible columns as-is
    - Leaves missing values as NaN (to be imputed later)
    """
    cleaned = df.copy()
    for col in cleaned.columns:
        cleaned[col] = pd.to_numeric(cleaned[col], errors="ignore")
    return cleaned
