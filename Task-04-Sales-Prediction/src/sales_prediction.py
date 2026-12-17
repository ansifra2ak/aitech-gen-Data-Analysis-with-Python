# Task 04 - Sales Prediction using Python
# AI Tech Gen Technologies

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import (
    train_test_split,
    cross_val_score,
    KFold
)
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# 1. Project directories

BASE = Path(__file__).resolve().parent.parent
DATA = BASE / "data"
OUTPUT = BASE / "outputs"
MODELS = BASE / "models"

OUTPUT.mkdir(exist_ok=True)
MODELS.mkdir(exist_ok=True)

sns.set_theme(style="whitegrid")

print("\nSALES PREDICTION USING PYTHON")
print("=" * 60)

# 2. Load dataset

df = pd.read_csv(DATA / "advertising.csv")

df.columns = df.columns.str.strip().str.lower()

original_records = len(df)

print("\nOriginal Dataset Shape:", df.shape)
print("\nFirst Five Records:")
print(df.head())

# 3. Data cleaning

features = ["tv", "radio", "newspaper"]
required = features + ["sales"]

df = df[required].copy()

for column in required:
    df[column] = pd.to_numeric(
        df[column],
        errors="coerce"
    )

print("\nMissing Values Before Cleaning:")
print(df.isnull().sum())

df = df.dropna()
df = df[(df[required] >= 0).all(axis=1)]
df = df.reset_index(drop=True)

df["total_advertising"] = df[features].sum(axis=1)

df.to_csv(
    DATA / "cleaned_advertising.csv",
    index=False
)

print("\nCleaned Dataset Shape:", df.shape)
print("\nStatistical Summary:")
print(df.describe())

print("\nMissing Values After Cleaning:")
print(df.isnull().sum())

# Helper function

def save_plot(filename):
    plt.tight_layout()
    plt.savefig(OUTPUT / filename, dpi=300)
    plt.close()

# 4. Exploratory data analysis

plt.figure(figsize=(10, 6))
sns.histplot(df["sales"], bins=20, kde=True)
plt.title("Sales Distribution")
plt.xlabel("Sales (Thousands of Units)")
save_plot("sales_distribution.png")

# Advertising channel comparison

plt.figure(figsize=(9, 6))

df[features].mean().plot(
    kind="bar",
    color=["steelblue", "seagreen", "coral"]
)

plt.title("Average Advertising Expenditure")
plt.ylabel("Advertising Budget ($ Thousands)")
plt.xticks(rotation=0)

save_plot("advertising_expenditure.png")

# Advertising vs sales

for channel in features:

    plt.figure(figsize=(10, 6))

    sns.regplot(
        data=df,
        x=channel,
        y="sales",
        scatter_kws={"alpha": 0.7}
    )

    plt.title(f"{channel.title()} Advertising vs Sales")
    plt.xlabel(f"{channel.title()} Budget ($ Thousands)")
    plt.ylabel("Sales (Thousands of Units)")

    save_plot(f"{channel}_vs_sales.png")

# Total expenditure vs sales

plt.figure(figsize=(10, 6))

sns.regplot(
    data=df,
    x="total_advertising",
    y="sales"
)

plt.title("Total Advertising Expenditure vs Sales")

save_plot("total_advertising_vs_sales.png")

# Correlation heatmap

correlation = df[required].corr()

plt.figure(figsize=(9, 7))

sns.heatmap(
    correlation,
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Advertising and Sales Correlation")

save_plot("correlation_heatmap.png")

correlation.to_csv(
    OUTPUT / "correlation_summary.csv"
)

# 5. Feature selection

X = df[features]
y = df["sales"]

# 6. Split dataset

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# 7. Regression models

algorithms = {
    "Linear Regression": LinearRegression(),
    "Random Forest": RandomForestRegressor(
        n_estimators=200,
        random_state=42,
        n_jobs=-1
    )
}

cv = KFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

results = []
trained_models = {}
predictions = {}

# 8. Train and evaluate models

for name, model in algorithms.items():

    cv_scores = cross_val_score(
        model,
        X_train,
        y_train,
        cv=cv,
        scoring="neg_mean_squared_error"
    )

    cv_rmse = np.sqrt(-cv_scores).mean()

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, y_pred)

    results.append({
        "Model": name,
        "CV_RMSE": cv_rmse,
        "MAE": mae,
        "MSE": mse,
        "RMSE": rmse,
        "R2": r2
    })

    trained_models[name] = model
    predictions[name] = y_pred

    filename = name.lower().replace(" ", "_")

    joblib.dump(
        model,
        MODELS / f"{filename}.joblib"
    )

# 9. Model comparison

results_df = pd.DataFrame(results)

results_df.to_csv(
    OUTPUT / "model_comparison.csv",
    index=False
)

print("\nMODEL PERFORMANCE")
print("=" * 60)
print(results_df.round(4).to_string(index=False))

# Select model using training cross-validation

best_row = results_df.loc[
    results_df["CV_RMSE"].idxmin()
]

best_name = best_row["Model"]
best_model = trained_models[best_name]
best_predictions = predictions[best_name]

joblib.dump(
    best_model,
    MODELS / "best_sales_model.joblib"
)

# R-squared comparison

plt.figure(figsize=(9, 6))

plt.bar(
    results_df["Model"],
    results_df["R2"],
    color=["steelblue", "seagreen"]
)

plt.axhline(0, color="black", linewidth=1)
plt.title("Regression Model R-Squared Comparison")
plt.ylabel("R-Squared")

save_plot("model_comparison.png")

# RMSE comparison

plt.figure(figsize=(9, 6))

plt.bar(
    results_df["Model"],
    results_df["RMSE"],
    color=["coral", "teal"]
)

plt.title("Model RMSE Comparison")
plt.ylabel("RMSE")

save_plot("rmse_comparison.png")

# 10. Actual vs predicted sales

plt.figure(figsize=(9, 7))

plt.scatter(
    y_test,
    best_predictions,
    alpha=0.7
)

minimum = min(y_test.min(), best_predictions.min())
maximum = max(y_test.max(), best_predictions.max())

plt.plot(
    [minimum, maximum],
    [minimum, maximum],
    "r--"
)

plt.title(f"Actual vs Predicted Sales - {best_name}")
plt.xlabel("Actual Sales")
plt.ylabel("Predicted Sales")

save_plot("actual_vs_predicted.png")

# 11. Residual analysis

residuals = y_test.to_numpy() - best_predictions

plt.figure(figsize=(10, 6))

plt.scatter(
    best_predictions,
    residuals,
    alpha=0.7
)

plt.axhline(0, color="red", linestyle="--")
plt.title("Sales Prediction Residual Analysis")
plt.xlabel("Predicted Sales")
plt.ylabel("Residual")

save_plot("residual_analysis.png")

# 12. Feature importance

rf_model = trained_models["Random Forest"]

importance = pd.Series(
    rf_model.feature_importances_,
    index=features
).sort_values(ascending=False)

importance.to_csv(
    OUTPUT / "feature_importance.csv",
    header=["Importance"]
)

plt.figure(figsize=(9, 6))

importance.sort_values().plot(
    kind="barh",
    color="steelblue"
)

plt.title("Random Forest Advertising Feature Importance")
plt.xlabel("Importance Score")

save_plot("feature_importance.png")

# 13. Advertising budget scenario analysis

baseline = X_train.median()

scenarios = [baseline.copy()]
scenario_names = ["Baseline"]

for channel in features:

    scenario = baseline.copy()

    scenario[channel] = min(
        baseline[channel] * 1.10,
        X_train[channel].max()
    )

    scenarios.append(scenario)

    scenario_names.append(
        f"{channel.title()} budget +10%"
    )

scenario_df = pd.DataFrame(
    scenarios,
    columns=features
)

scenario_df["Predicted_Sales"] = best_model.predict(
    scenario_df[features]
)

scenario_df.insert(
    0,
    "Scenario",
    scenario_names
)

baseline_sales = scenario_df.loc[
    0,
    "Predicted_Sales"
]

scenario_df["Sales_Change"] = (
    scenario_df["Predicted_Sales"] - baseline_sales
)

scenario_df.to_csv(
    OUTPUT / "advertising_scenarios.csv",
    index=False
)

print("\nADVERTISING BUDGET SCENARIOS")
print(scenario_df.round(3).to_string(index=False))

plt.figure(figsize=(11, 6))

plt.bar(
    scenario_df["Scenario"],
    scenario_df["Predicted_Sales"],
    color=["gray", "steelblue", "seagreen", "coral"]
)

plt.title("Predicted Sales Under Advertising Scenarios")
plt.ylabel("Predicted Sales (Thousands of Units)")
plt.xticks(rotation=15)

save_plot("advertising_scenario_analysis.png")

# 14. Save model predictions

prediction_df = pd.DataFrame({
    "Actual_Sales": y_test.to_numpy(),
    "Linear_Regression": predictions["Linear Regression"],
    "Random_Forest": predictions["Random Forest"],
    "Best_Model_Prediction": best_predictions,
    "Residual": residuals
})

prediction_df.to_csv(
    OUTPUT / "sales_predictions.csv",
    index=False
)

# 15. Generate findings and evaluation report

strongest_channel = (
    correlation["sales"]
    .drop("sales")
    .idxmax()
)

top_feature = importance.idxmax()

report = f"""
SALES PREDICTION USING PYTHON
============================================================

Company: AI Tech Gen Technologies
Task: 04

DATASET SUMMARY
------------------------------------------------------------
Original records: {original_records}
Cleaned records: {len(df)}
Training records: {len(X_train)}
Testing records: {len(X_test)}
Input features: {len(features)}

MODEL COMPARISON
------------------------------------------------------------
{results_df.round(4).to_string(index=False)}

SELECTED MODEL
------------------------------------------------------------
Best model: {best_name}
Selection: Lowest training cross-validation RMSE

Test R-squared: {best_row['R2']:.4f}
Test MAE: {best_row['MAE']:.4f}
Test RMSE: {best_row['RMSE']:.4f}

KEY FINDINGS
------------------------------------------------------------
Strongest positive sales correlation:
{strongest_channel.title()}

Most important Random Forest feature:
{top_feature.title()}

ADVERTISING SCENARIOS
------------------------------------------------------------
{scenario_df.round(3).to_string(index=False)}

RECOMMENDATIONS
------------------------------------------------------------
1. Investigate advertising channels associated with sales.
2. Evaluate alternative advertising budget scenarios.
3. Validate model recommendations through controlled tests.
4. Monitor campaign costs and realized sales.
5. Retrain models when new campaign data become available.

LIMITATIONS
------------------------------------------------------------
The dataset contains advertising channels, not customer
segments or time-series observations.

Scenario predictions are model-based estimates, not causal
effects or guaranteed sales improvements.

Sales are expressed in thousands of units.

PROJECT STATUS
------------------------------------------------------------
Successfully completed.
"""

(OUTPUT / "model_results.txt").write_text(
    report,
    encoding="utf-8"
)

print(report)

# 16. Generate README automatically

readme = f"""# Task 04 - Sales Prediction using Python

## Internship Details

- Company: AI Tech Gen Technologies
- Internship: Data Analysis with Python
- Task Number: 04
- Status: Completed

## Objective

Predict product sales based on advertising expenditure
across TV, radio and newspaper channels.

## Dataset Source

Advertising dataset from An Introduction to Statistical
Learning by James, Witten, Hastie and Tibshirani.

Source: https://www.statlearning.com/

Download: https://www.statlearning.com/s/Advertising.csv

## Dataset Summary

| Parameter | Result |
|---|---:|
| Original records | {original_records} |
| Cleaned records | {len(df)} |
| Training records | {len(X_train)} |
| Testing records | {len(X_test)} |
| Input features | {len(features)} |

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Joblib

## Methodology

1. Dataset collection
2. Data cleaning
3. Exploratory data analysis
4. Feature selection
5. Training and testing split
6. Linear Regression
7. Random Forest Regression
8. Five-fold cross-validation
9. Model evaluation
10. Advertising budget scenario analysis

## Model Performance

| Model | CV RMSE | MAE | MSE | RMSE | R-squared |
|---|---:|---:|---:|---:|---:|
"""

for _, row in results_df.iterrows():

    readme += (
        f"| {row['Model']} | {row['CV_RMSE']:.4f} | "
        f"{row['MAE']:.4f} | {row['MSE']:.4f} | "
        f"{row['RMSE']:.4f} | {row['R2']:.4f} |\n"
    )

readme += f"""
## Selected Model

**{best_name}**

Selected using the lowest training cross-validation RMSE.

- Test R-squared: {best_row['R2']:.4f}
- Test MAE: {best_row['MAE']:.4f}
- Test RMSE: {best_row['RMSE']:.4f}

## Key Findings

- Strongest positive sales correlation: {strongest_channel.title()}
- Most important Random Forest feature: {top_feature.title()}

## Visualizations

"""

graphs = {
    "Sales Distribution": "sales_distribution.png",
    "Advertising Expenditure": "advertising_expenditure.png",
    "TV vs Sales": "tv_vs_sales.png",
    "Radio vs Sales": "radio_vs_sales.png",
    "Newspaper vs Sales": "newspaper_vs_sales.png",
    "Total Advertising vs Sales": "total_advertising_vs_sales.png",
    "Correlation Heatmap": "correlation_heatmap.png",
    "Model Comparison": "model_comparison.png",
    "RMSE Comparison": "rmse_comparison.png",
    "Actual vs Predicted Sales": "actual_vs_predicted.png",
    "Residual Analysis": "residual_analysis.png",
    "Feature Importance": "feature_importance.png",
    "Advertising Scenarios": "advertising_scenario_analysis.png"
}

for title, filename in graphs.items():

    readme += f"### {title}\n\n"
    readme += f"![{title}](outputs/{filename})\n\n"

readme += """
## Reports

- [Model Results](outputs/model_results.txt)
- [Model Comparison](outputs/model_comparison.csv)
- [Correlation Summary](outputs/correlation_summary.csv)
- [Feature Importance](outputs/feature_importance.csv)
- [Advertising Scenarios](outputs/advertising_scenarios.csv)

## Project Structure

- data/ - Local original and cleaned datasets
- src/ - Python source code
- outputs/ - Visualizations and reports
- models/ - Trained regression models

## How to Run

From the main repository directory:

    python -m pip install -r requirements.txt

    mkdir -p Task-04-Sales-Prediction/data

    curl -fL https://www.statlearning.com/s/Advertising.csv -o Task-04-Sales-Prediction/data/advertising.csv

    python Task-04-Sales-Prediction/src/sales_prediction.py

## Recommendations

- Evaluate advertising channels using model predictions.
- Compare alternative budget allocations.
- Validate recommendations through controlled campaigns.

## Limitations

The dataset does not include customer segments or dates.
The models predict sales under given advertising budgets
rather than forecasting a chronological time series.

Model predictions and feature importance do not establish
causal advertising effects.

## Conclusion

This project demonstrates exploratory data analysis,
regression modelling, sales prediction and marketing
budget scenario analysis.

## Project Status

Successfully Completed.
"""

(BASE / "README.md").write_text(
    readme,
    encoding="utf-8"
)

print("\nBest Model:", best_name)
print("All visualizations generated.")
print("All trained models saved.")
print("README generated successfully.")
print("\nTask 04 Completed Successfully!")
