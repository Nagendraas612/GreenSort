"""Project GreenSort - Member 1: waste-generation forecasting.

Trains on the shared cleaned_data.csv using the frozen schema, compares
Linear Regression, Random Forest and Gradient Boosting with a time-aware
split (train 2015-2023, test 2024-2026), and saves the best full pipeline.

Outputs (written next to this script):
    forecast_model.joblib    full sklearn Pipeline (preprocessing + model)
    forecast_metrics.json    {"MAE": ..., "RMSE": ..., "R2": ...}
    forecast_chart.png       actual vs predicted on the test years
    model_comparison.json    metrics for all three models compared

Run:
    python train_forecast.py [path/to/cleaned_data.csv]
"""
import json
import sys
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

FEATURES = ["Year", "Month", "Season", "City_Category", "Waste_Type",
            "Population_Density", "Urbanization_Rate"]
TARGET = "Daily_Waste_Generation_Tons"
CATEGORICAL = ["Season", "City_Category", "Waste_Type"]
NUMERIC = ["Year", "Month", "Population_Density", "Urbanization_Rate"]

HERE = Path(__file__).resolve().parent


def make_pipeline(model):
    preprocess = ColumnTransformer([
        ("num", StandardScaler(), NUMERIC),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
    ])
    return Pipeline([("preprocess", preprocess), ("model", model)])


def main():
    csv_path = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "cleaned_data.csv"
    df = pd.read_csv(csv_path)

    missing = [c for c in FEATURES + [TARGET] if c not in df.columns]
    if missing:
        raise SystemExit(f"Missing expected columns: {missing}")

    train = df[df["Year"] <= 2023]
    test = df[df["Year"] >= 2024]
    print(f"Rows: {len(df)}  train (2015-2023): {len(train)}  test (2024-2026): {len(test)}")

    candidates = {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(n_estimators=150, max_depth=18, min_samples_leaf=2, random_state=42, n_jobs=-1),
        "Gradient Boosting": GradientBoostingRegressor(random_state=42),
    }

    results, fitted = {}, {}
    for name, model in candidates.items():
        pipe = make_pipeline(model)
        pipe.fit(train[FEATURES], train[TARGET])
        pred = pipe.predict(test[FEATURES])
        results[name] = {
            "MAE": round(float(mean_absolute_error(test[TARGET], pred)), 4),
            "RMSE": round(float(np.sqrt(mean_squared_error(test[TARGET], pred))), 4),
            "R2": round(float(r2_score(test[TARGET], pred)), 4),
        }
        fitted[name] = (pipe, pred)
        print(name, results[name])

    best_name = min(results, key=lambda n: results[n]["RMSE"])
    best_pipe, best_pred = fitted[best_name]
    print(f"Best model by RMSE: {best_name}")

    joblib.dump(best_pipe, HERE / "forecast_model.joblib", compress=3)
    (HERE / "forecast_metrics.json").write_text(json.dumps(results[best_name], indent=2))
    (HERE / "model_comparison.json").write_text(
        json.dumps({"best_model": best_name, "models": results,
                    "features": FEATURES, "target": TARGET,
                    "split": "train 2015-2023, test 2024-2026"}, indent=2))

    # Actual vs predicted (sampled so the chart stays readable)
    sample = pd.DataFrame({"actual": test[TARGET].to_numpy(), "predicted": best_pred})
    if len(sample) > 2000:
        sample = sample.sample(2000, random_state=42)
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(sample["actual"], sample["predicted"], s=8, alpha=0.35)
    lims = [0, max(sample["actual"].max(), sample["predicted"].max())]
    ax.plot(lims, lims, "r--", label="Perfect prediction")
    ax.set_xlabel("Actual Daily Waste Generation (tons/day)")
    ax.set_ylabel("Predicted (tons/day)")
    ax.set_title(f"GreenSort forecasting - {best_name}\nTest years 2024-2026, R2 = {results[best_name]['R2']}")
    ax.legend()
    fig.tight_layout()
    fig.savefig(HERE / "forecast_chart.png", dpi=150)

    # Sanity check: reload exactly as the Flask app will and predict one row
    loaded = joblib.load(HERE / "forecast_model.joblib")
    example = pd.DataFrame([{"Year": 2026, "Month": 6, "Season": "Summer",
                             "City_Category": "Tier-1", "Waste_Type": "Organic",
                             "Population_Density": 10000, "Urbanization_Rate": 55}])[FEATURES]
    print("Reload check, example prediction (tons/day):",
          round(float(loaded.predict(example)[0]), 2))
    print("Saved forecast_model.joblib, forecast_metrics.json, forecast_chart.png")


if __name__ == "__main__":
    main()
