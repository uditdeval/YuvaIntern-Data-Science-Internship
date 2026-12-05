# Week 3 — Predictive Modeling for Demand Forecasting in Logistics

## Project objective
Build and evaluate machine-learning models that estimate daily shipment demand. The workflow covers data generation, time-aware feature engineering, chronological validation, model comparison and operational interpretation.

## Repository contents

| Folder / file | Description |
|---|---|
| `Code/demand_forecasting.py` | Annotated, reproducible end-to-end Python implementation |
| `Dataset/logistics_daily_demand_synthetic.csv` | Three years of simulated daily logistics demand |
| `Dataset/Readme.txt` | Dataset description, variables and limitations |
| `Output/model_evaluation_results.csv` | MAE, RMSE, MAPE and R² for each model |
| `Output/holdout_predictions.csv` | Actual and predicted values for the final test period |
| `Output/model_evaluation_summary.txt` | Human-readable run summary |
| `Report/Week_3_Logistics_Demand_Forecasting_Report.docx` | Detailed technical report |
| `Visualizations/` | Demand history, forecast comparison, model metrics and feature importance |
| `requirements.txt` | Required Python packages |

## Dataset
The project uses a deterministic synthetic dataset containing 1,096 daily records from 1 January 2022 to 31 December 2024. It simulates trend, weekly and annual seasonality, promotions, holidays, weather disruptions, temperature and a fuel-price index. The assignment permits simulated data. These records are not observations from a real logistics company and results should not be represented as real-world carrier performance.

## Modeling workflow
1. Generate the daily time series and inspect the target and explanatory variables.
2. Build calendar features, cyclical encodings, lag features and rolling statistics.
3. Use `shift(1)` before rolling calculations so each day's features contain only information available before that day's target.
4. Split by date: train before 2 October 2024; test on 2 October–31 December 2024 (91 days).
5. Tune Random Forest with four-fold expanding-window `TimeSeriesSplit`; compare it with a seasonal-naive baseline, Ridge Regression and Histogram Gradient Boosting.
6. Evaluate with MAE, RMSE, MAPE and R². Lower MAE/RMSE/MAPE and higher R² are preferred.

## Holdout results

| Model | MAE | RMSE | MAPE | R² |
|---|---:|---:|---:|---:|
| Ridge Regression | 29.179 | 37.392 | 5.981% | 0.892 |
| Histogram Gradient Boosting | 30.123 | 38.896 | 6.167% | 0.883 |
| Tuned Random Forest | 34.442 | 43.993 | 7.019% | 0.850 |
| Seasonal Naive (lag 7) | 54.637 | 68.258 | 11.102% | 0.639 |

Ridge Regression had the lowest MAE in this experiment. The small difference from Histogram Gradient Boosting suggests that both capture the main synthetic patterns effectively. The baseline is materially less accurate, showing the benefit of combining historical demand with additional signals.

## Run locally
Run these commands from the repository root:

```bash
pip install -r Week-03/requirements.txt
python Week-03/Code/demand_forecasting.py
```

The script automatically creates or refreshes the dataset, evaluation files and visualizations in this Week-03 folder.

## Practical implications and limitations
Forecasts can support daily capacity planning, staffing, vehicle allocation and exception monitoring. A production system should use authorized historical shipment records and point-in-time forecasts for weather, campaigns and holidays. It should also be tested over multiple rolling-origin windows and monitored for forecast bias and drift. The present exercise is a reproducible demonstration, not a deployed planning system.
