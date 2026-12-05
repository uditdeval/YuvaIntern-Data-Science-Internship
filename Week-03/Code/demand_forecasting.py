"""Week 3: Predictive Modeling for Demand Forecasting in Logistics.

This end-to-end script creates a reproducible synthetic daily-demand dataset,
engineers leakage-safe time-series features, compares four forecasting models,
uses chronological validation, and saves metrics, predictions and charts.

Install dependencies with: pip install -r requirements.txt
Run from this folder with: python Code/demand_forecasting.py
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import TimeSeriesSplit, GridSearchCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

SEED = 42
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "Dataset"
OUTPUT_DIR = ROOT / "Output"
PLOT_DIR = ROOT / "Visualizations"
for folder in (DATA_DIR, OUTPUT_DIR, PLOT_DIR):
    folder.mkdir(parents=True, exist_ok=True)

FEATURES = [
    "is_weekend", "holiday_flag", "promotion_flag", "weather_disruption",
    "fuel_price_index", "temperature_c", "day_of_week", "month",
    "day_of_year", "week_of_year", "day_sin", "day_cos", "year_sin",
    "year_cos", "lag_1", "lag_7", "lag_14", "lag_28",
    "rolling_mean_7", "rolling_std_7", "rolling_mean_14",
    "rolling_std_14", "rolling_mean_28", "rolling_std_28",
    "rolling_median_7",
]


def make_dataset() -> pd.DataFrame:
    """Create synthetic shipment counts with trend, seasonality and events."""
    np.random.seed(SEED)
    dates = pd.date_range("2022-01-01", "2024-12-31", freq="D")
    n = len(dates)
    data = pd.DataFrame({"date": dates})
    dow = data.date.dt.dayofweek.to_numpy()
    doy = data.date.dt.dayofyear.to_numpy()
    month = data.date.dt.month.to_numpy()
    t = np.arange(n)

    data["is_weekend"] = (dow >= 5).astype(int)
    holidays = pd.to_datetime([
        "2022-01-26", "2022-03-18", "2022-08-15", "2022-10-24", "2022-10-25", "2022-11-08", "2022-12-25",
        "2023-01-26", "2023-03-08", "2023-08-15", "2023-10-24", "2023-11-12", "2023-12-25",
        "2024-01-26", "2024-03-25", "2024-08-15", "2024-10-12", "2024-11-01", "2024-12-25",
    ])
    data["holiday_flag"] = data.date.isin(holidays).astype(int)
    promotion_probability = np.where(np.isin(month, [10, 11, 12]), 0.18, 0.08)
    data["promotion_flag"] = (np.random.rand(n) < promotion_probability).astype(int)

    # Weather events can persist across consecutive days.
    weather = np.zeros(n)
    for i in range(n):
        if np.random.rand() < 0.045:
            weather[i] = 1
        elif i > 0 and weather[i - 1] and np.random.rand() < 0.35:
            weather[i] = 1
    data["weather_disruption"] = weather.astype(int)
    data["fuel_price_index"] = (
        100 + 0.018 * t + 4 * np.sin(2 * np.pi * t / 365.25)
        + np.random.normal(0, 1.2, n)
    )
    data["temperature_c"] = (
        27 + 7 * np.sin(2 * np.pi * (doy - 105) / 365.25)
        + np.random.normal(0, 2, n)
    )

    weekly = np.select(
        [dow == i for i in range(7)],
        [1.10, 1.06, 1.02, 1.00, 1.08, 0.78, 0.62],
    )
    annual = (
        1 + 0.12 * np.sin(2 * np.pi * (doy - 35) / 365.25)
        + 0.07 * np.cos(4 * np.pi * doy / 365.25)
    )
    trend = 1 + 0.00042 * t
    baseline = 420 * trend * weekly * annual
    noise = np.random.normal(0, 30, n)
    demand = (
        baseline + 85 * data.promotion_flag + 55 * data.holiday_flag
        - 75 * data.weather_disruption
        - 0.65 * (data.fuel_price_index - 100) + noise
    )
    data["shipments"] = np.maximum(40, np.round(demand)).astype(int)
    return data


def add_features(data: pd.DataFrame) -> pd.DataFrame:
    """Create calendar and past-only lag/rolling features (no target leakage)."""
    d = data.copy()
    dow = d.date.dt.dayofweek
    doy = d.date.dt.dayofyear
    d["day_of_week"] = dow
    d["month"] = d.date.dt.month
    d["day_of_year"] = doy
    d["week_of_year"] = d.date.dt.isocalendar().week.astype(int)
    d["day_sin"] = np.sin(2 * np.pi * dow / 7)
    d["day_cos"] = np.cos(2 * np.pi * dow / 7)
    d["year_sin"] = np.sin(2 * np.pi * doy / 365.25)
    d["year_cos"] = np.cos(2 * np.pi * doy / 365.25)
    for lag in (1, 7, 14, 28):
        d[f"lag_{lag}"] = d.shipments.shift(lag)
    for window in (7, 14, 28):
        # shift(1) ensures the current day's target is never in its own features.
        past = d.shipments.shift(1).rolling(window)
        d[f"rolling_mean_{window}"] = past.mean()
        d[f"rolling_std_{window}"] = past.std()
    d["rolling_median_7"] = d.shipments.shift(1).rolling(7).median()
    return d


def calculate_metrics(actual, predicted) -> dict:
    """Calculate error metrics on the untouched test period."""
    return {
        "MAE": mean_absolute_error(actual, predicted),
        "RMSE": mean_squared_error(actual, predicted) ** 0.5,
        "MAPE (%)": np.mean(
            np.abs((actual - predicted) / np.maximum(actual, 1))
        ) * 100,
        "R2": r2_score(actual, predicted),
    }


def save_visualizations(data, test, actual, predictions, results, forest):
    """Save the figures used in the technical report."""
    plt.figure(figsize=(11, 4))
    plt.plot(data.date, data.shipments, linewidth=0.8)
    plt.title("Daily shipment demand — synthetic dataset")
    plt.xlabel("Date")
    plt.ylabel("Daily shipments")
    plt.tight_layout()
    plt.savefig(PLOT_DIR / "01_demand_history.png", dpi=160)
    plt.close()

    best_model = results.index[0]
    plt.figure(figsize=(11, 4))
    plt.plot(test.date, actual, label="Actual")
    plt.plot(test.date, predictions[best_model], label=best_model)
    plt.title("Actual vs predicted demand — final 91-day holdout")
    plt.xlabel("Date")
    plt.ylabel("Daily shipments")
    plt.legend()
    plt.tight_layout()
    plt.savefig(PLOT_DIR / "02_forecast_vs_actual.png", dpi=160)
    plt.close()

    results["MAE"].sort_values().plot(
        kind="bar", figsize=(8, 4), title="Holdout MAE by model (lower is better)"
    )
    plt.ylabel("MAE (shipments/day)")
    plt.tight_layout()
    plt.savefig(PLOT_DIR / "03_model_comparison.png", dpi=160)
    plt.close()

    importances = pd.Series(forest.feature_importances_, index=FEATURES).sort_values().tail(12)
    plt.figure(figsize=(8, 5))
    importances.plot(kind="barh")
    plt.title("Random Forest — top 12 feature importances")
    plt.xlabel("Impurity-based importance")
    plt.tight_layout()
    plt.savefig(PLOT_DIR / "04_feature_importance.png", dpi=160)
    plt.close()


def main():
    raw = make_dataset()
    raw.to_csv(DATA_DIR / "logistics_daily_demand_synthetic.csv", index=False)
    featured = add_features(raw).dropna().reset_index(drop=True)

    # Final 91 calendar days stay unseen until the last evaluation step.
    cutoff = pd.Timestamp("2024-10-02")
    train = featured[featured.date < cutoff]
    test = featured[featured.date >= cutoff]
    X_train, y_train = train[FEATURES], train.shipments
    X_test, y_test = test[FEATURES], test.shipments

    # Expanding time windows preserve temporal order during hyperparameter search.
    cv = TimeSeriesSplit(n_splits=4)
    search = GridSearchCV(
        RandomForestRegressor(random_state=SEED, n_jobs=-1),
        {
            "n_estimators": [250, 400],
            "max_depth": [8, 14, None],
            "min_samples_leaf": [2, 4],
        },
        scoring="neg_mean_absolute_error",
        cv=cv,
        n_jobs=-1,
    )
    search.fit(X_train, y_train)
    forest = search.best_estimator_

    ridge = Pipeline([
        ("scale", StandardScaler()),
        ("model", Ridge(alpha=10.0)),
    ]).fit(X_train, y_train)
    boosting = HistGradientBoostingRegressor(
        max_iter=250,
        learning_rate=0.06,
        max_leaf_nodes=15,
        l2_regularization=2.0,
        random_state=SEED,
    ).fit(X_train, y_train)

    predictions = {
        "Seasonal naive (lag 7)": test.lag_7.to_numpy(),
        "Ridge regression": ridge.predict(X_test),
        "Random forest (tuned)": forest.predict(X_test),
        "Hist. gradient boosting": boosting.predict(X_test),
    }
    results = pd.DataFrame({
        name: calculate_metrics(y_test.to_numpy(), pred)
        for name, pred in predictions.items()
    }).T.sort_values("MAE")
    results.to_csv(OUTPUT_DIR / "model_evaluation_results.csv", float_format="%.6f")

    prediction_frame = pd.DataFrame({
        "date": test.date.to_numpy(),
        "actual_shipments": y_test.to_numpy(),
        **{f"predicted_{name.lower().replace(' ', '_').replace('.', '')}": value
           for name, value in predictions.items()},
    })
    prediction_frame.to_csv(OUTPUT_DIR / "holdout_predictions.csv", index=False)
    save_visualizations(raw, test, y_test.to_numpy(), predictions, results, forest)

    summary = [
        "WEEK 3 — MODEL EVALUATION SUMMARY",
        "=================================",
        f"Raw observations: {len(raw):,} daily rows",
        f"Training observations after feature warm-up: {len(train):,}",
        f"Holdout observations: {len(test):,} ({test.date.min().date()} to {test.date.max().date()})",
        f"Best Random Forest parameters: {search.best_params_}",
        "",
        results.round(3).to_string(),
        "",
        f"Best model by MAE: {results.index[0]}",
        "Data note: target and covariates are synthetic, not carrier operational data.",
    ]
    (OUTPUT_DIR / "model_evaluation_summary.txt").write_text("\n".join(summary), encoding="utf-8")
    print("Best Random Forest parameters:", search.best_params_)
    print("\nHoldout results (lower MAE/RMSE/MAPE is better):\n")
    print(results.round(3))
    print(f"\nFiles saved under: {ROOT}")


if __name__ == "__main__":
    main()
