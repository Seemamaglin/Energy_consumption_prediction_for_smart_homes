# Smart Home Energy Consumption Prediction

Predict appliance energy consumption using a Linear Regression model trained on the UCI "Appliance energy prediction" dataset.

- `train.py`: loads data, selects features, trains a model, evaluates it, and saves artifacts
- `app.py`: Streamlit app to interactively make predictions using the trained model

## Dataset

Place `energydata_complete.csv` in the `data/` directory.

- Target column: `Appliances`
- Example features used: `T1..T9`, `RH_1..RH_9`, `T_out`, `Press_mm_hg`, `RH_out`, `Windspeed`, `Visibility`, `Tdewpoint`

## Project Structure

```
Energy_cunsumption_prediction_for_smart_homes/
  data/
    energydata_complete.csv          # Put dataset here
  model/
  src/
    preprocessing.py                 # Feature selection and helpers
    utils.py                         # I/O helpers (model path, dirs)
  train.py                           # Training script
  app.py                             # Streamlit web app
  requirements.txt                   # Python dependencies
  README.md
```

## Setup

1) Create and activate a Python 3.10+ environment.

2) Install dependencies:
```bash
python3 -m pip install -r requirements.txt
```

3) Ensure the dataset file exists at `data/energydata_complete.csv`.

## Train the Model

```bash
python3 train.py
```

This will:
- Load the dataset
- Train Linear Regression with preprocessing (median imputation + standardization)
- Print MAE and RMSE
- Save the model to `model/model.pkl`

## Run the App

```bash
streamlit run app.py
```

Open the displayed local URL in your browser. Use the inputs to set feature values and click "Predict" to see the estimated energy consumption.

## Example Usage

- After training, launch the app.
- Adjust numeric inputs (e.g., `T_out`, `RH_out`, `Press_mm_hg`).
- Click Predict to see the estimated appliance energy consumption.

## Notes

- Missing values are handled via median imputation in the pipeline.
- Numeric features are standardized before regression to improve numerical stability.

## Future Improvements

- Add cross-validation and hyperparameter search
- Add more domain-specific feature engineering (e.g., lagged features, interaction terms)
- Explore alternative models (e.g., Ridge/Lasso, Gradient Boosting)
- Add model monitoring and data drift detection
