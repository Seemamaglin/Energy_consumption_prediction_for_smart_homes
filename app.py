"""
Streamlit app for Smart Home Energy Consumption Prediction

- Loads trained Linear Regression pipeline from model/model.pkl
- Lets the user input environmental features
- Predicts 'Appliances' energy consumption
- Optionally displays correlation heatmap if dataset is available
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import joblib
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from matplotlib import pyplot as plt

from src.utils import MODEL_PATH

st.set_page_config(
    page_title="Smart Home Energy Consumption Prediction",
    layout="centered",
)

st.title("Smart Home Energy Consumption Prediction")

# Load model
model = None
if Path(MODEL_PATH).exists():
    try:
        model = joblib.load(MODEL_PATH)
    except Exception as e:
        st.error(f"Failed to load model: {e}")
else:
    st.warning("Model file not found. Please run train.py to train and save the model.")

# Helper to build inputs based on model.feature_names_
def render_feature_inputs(feature_names: List[str]) -> Dict[str, float]:
    st.subheader("Input Features")
    values: Dict[str, float] = {}

    # Reasonable default ranges for each feature; fallback generic range if unknown
    default_ranges = {
        "T1": (10.0, 30.0, 20.0),
        "RH_1": (10.0, 90.0, 40.0),
        "T2": (10.0, 30.0, 20.0),
        "RH_2": (10.0, 90.0, 40.0),
        "T3": (10.0, 30.0, 20.0), "RH_3": (10.0, 90.0, 40.0),
        "T4": (10.0, 30.0, 20.0), "RH_4": (10.0, 90.0, 40.0),
        "T5": (10.0, 30.0, 20.0), "RH_5": (10.0, 90.0, 40.0),
        "T6": (10.0, 30.0, 20.0), "RH_6": (10.0, 90.0, 40.0),
        "T7": (10.0, 30.0, 20.0), "RH_7": (10.0, 90.0, 40.0),
        "T8": (10.0, 30.0, 20.0), "RH_8": (10.0, 90.0, 40.0),
        "T9": (10.0, 30.0, 20.0), "RH_9": (10.0, 90.0, 40.0),
        "T_out": (-20.0, 40.0, 10.0),
        "Press_mm_hg": (700.0, 800.0, 750.0),
        "RH_out": (10.0, 100.0, 50.0),
        "Windspeed": (0.0, 50.0, 5.0),
        "Visibility": (0.0, 50.0, 20.0),
        "Tdewpoint": (-30.0, 30.0, 5.0),
    }

    cols = st.columns(2)
    for i, name in enumerate(feature_names):
        col = cols[i % 2]
        low, high, default = default_ranges.get(name, (-100.0, 100.0, 0.0))
        with col:
            values[name] = st.number_input(
                label=name,
                min_value=float(low),
                max_value=float(high),
                value=float(default),
                step=0.1,
            )
    return values

if model is not None and hasattr(model, "feature_names_"):
    user_values = render_feature_inputs(model.feature_names_)

    if st.button("Predict"):
        # Build input DataFrame in correct column order
        X_input = pd.DataFrame([[user_values[name] for name in model.feature_names_]], columns=model.feature_names_)
        try:
            y_pred = model.predict(X_input)
            st.success(f"Predicted appliance energy consumption: {float(y_pred[0]):.2f}")
        except Exception as e:
            st.error(f"Prediction failed: {e}")

    # Optional charts
    with st.expander("Show correlation heatmap (requires dataset in data/)"):
        data_path = Path("data") / "energydata_complete.csv"
        if data_path.exists():
            df = pd.read_csv(data_path)
            # Keep only columns we use + target
            cols = [c for c in getattr(model, "feature_names_", [])] + [getattr(model, "target_name_", "Appliances")]
            cols = [c for c in cols if c in df.columns]
            if cols:
                corr = df[cols].corr(numeric_only=True)
                fig, ax = plt.subplots(figsize=(8, 6))
                sns.heatmap(corr, ax=ax, cmap="coolwarm", annot=False)
                st.pyplot(fig)
            else:
                st.info("Selected columns not found in dataset.")
        else:
            st.info("Place 'energydata_complete.csv' in the 'data/' directory to see the heatmap.")
else:
    st.info("Waiting for a trained model with feature metadata.")
