# Task 03 - Car Price Prediction with Machine Learning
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
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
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

# 2. Load dataset

columns = [
    "symboling", "normalized_losses", "make",
    "fuel_type", "aspiration", "num_doors",
    "body_style", "drive_wheels", "engine_location",
    "wheel_base", "length", "width", "height",
    "curb_weight", "engine_type", "num_cylinders",
    "engine_size", "fuel_system", "bore", "stroke",
    "compression_ratio", "horsepower", "peak_rpm",
    "city_mpg", "highway_mpg", "price"
]

df = pd.read_csv(
    DATA / "car_price.csv",
    names=columns,
    na_values="?"
)

print("\nCAR PRICE PREDICTION")
print("=" * 60)
print("\nOriginal Dataset Shape:", df.shape)
print("\nFirst Five Records:")
print(df.head())
print("\nMissing Values:")
print(df.isnull().sum())

original_records = len(df)

# 3. Data cleaning

numeric_columns = [
    "normalized_losses", "wheel_base",
    "length", "width", "height", "curb_weight",
    "engine_size", "bore", "stroke",
    "compression_ratio", "horsepower",
    "peak_rpm", "city_mpg", "highway_mpg", "price"
]

for col in numeric_columns:
    df[col] = pd.to_numeric(df[col], errors="coerce")

df = df.dropna(subset=["price"])
df = df[df["price"] > 0]
df = df.drop_duplicates().reset_index(drop=True)

# Feature engineering

df["average_mpg"] = (
    df["city_mpg"] + df["highway_mpg"]
) / 2

df["power_to_weight"] = (
    df["horsepower"] / df["curb_weight"]
)

df.to_csv(DATA / "cleaned_car_price.csv", index=False)

print("\nCleaned Dataset Shape:", df.shape)
print("\nStatistical Summary:")
print(df.describe())

# Helper function

def save_plot(filename):
    plt.tight_layout()
    plt.savefig(OUTPUT / filename, dpi=300)
    plt.close()

# 4. Exploratory data analysis

plt.figure(figsize=(10, 6))
sns.histplot(df["price"], bins=25, kde=True)
plt.title("Car Price Distribution")
plt.xlabel("Car Price")
save_plot("price_distribution.png")

# Average price by brand

brand_prices = df.groupby("make")["price"].mean().sort_values()

plt.figure(figsize=(12, 9))
brand_prices.plot(kind="barh", color="steelblue")
plt.title("Average Car Price by Brand")
plt.xlabel("Average Price")
save_plot("brand_price_comparison.png")

# Horsepower vs price

plt.figure(figsize=(10, 6))
sns.scatterplot(
    data=df,
    x="horsepower",
    y="price",
    hue="fuel_type"
)
plt.title("Horsepower vs Car Price")
save_plot("horsepower_vs_price.png")

# Engine size vs price

plt.figure(figsize=(10, 6))
sns.regplot(
    data=df,
    x="engine_size",
    y="price",
    scatter_kws={"alpha": 0.6}
)
plt.title("Engine Size vs Car Price")
save_plot("engine_size_vs_price.png")

# Fuel efficiency vs price

plt.figure(figsize=(10, 6))
sns.scatterplot(
    data=df,
    x="average_mpg",
    y="price"
)
plt.title("Fuel Efficiency vs Car Price")
save_plot("mileage_vs_price.png")

# Correlation heatmap

correlation_columns = [
    "horsepower", "engine_size", "curb_weight",
    "city_mpg", "highway_mpg", "wheel_base",
    "length", "width", "price"
]

plt.figure(figsize=(12, 9))
sns.heatmap(
    df[correlation_columns].corr(),
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)
plt.title("Car Features Correlation Heatmap")
save_plot("correlation_heatmap.png")

# 5. Feature selection

numeric_features = [
    "horsepower",
    "engine_size",
    "curb_weight",
    "wheel_base",
    "length",
    "width",
    "height",
    "average_mpg",
    "power_to_weight"
]

categorical_features = [
    "make",
    "fuel_type",
    "aspiration",
    "body_style",
    "drive_wheels",
    "engine_type",
    "num_cylinders"
]

features = numeric_features + categorical_features

X = df[features]
y = df["price"]

# 6. Training and testing split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# 7. Data preprocessing pipeline

def create_preprocessor():

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline([
        (
            "imputer",
            SimpleImputer(strategy="most_frequent")
        ),
        (
            "encoder",
            OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=False
            )
        )
    ])

    return ColumnTransformer([
        ("numeric", numeric_pipeline, numeric_features),
        ("categorical", categorical_pipeline, categorical_features)
    ])

# 8. Regression models

algorithms = {
    "Linear Regression": LinearRegression(),
    "Random Forest": RandomForestRegressor(
        n_estimators=200,
        random_state=42,
        n_jobs=-1
    )
}

results = []
trained_models = {}
predictions = {}

cv = KFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

# 9. Model training and evaluation

for name, algorithm in algorithms.items():

    pipeline = Pipeline([
        ("preprocessor", create_preprocessor()),
        ("model", algorithm)
    ])

    cv_scores = cross_val_score(
        pipeline,
        X_train,
        y_train,
        cv=cv,
        scoring="neg_mean_squared_error"
    )

    cv_rmse = np.sqrt(-cv_scores).mean()

    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)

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

    trained_models[name] = pipeline
    predictions[name] = y_pred

    filename = name.lower().replace(" ", "_")

    joblib.dump(
        pipeline,
        MODELS / f"{filename}.joblib"
    )

# 10. Model comparison

results_df = pd.DataFrame(results)

results_df.to_csv(
    OUTPUT / "model_comparison.csv",
    index=False
)

print("\nMODEL PERFORMANCE")
print("=" * 60)
print(results_df.round(4).to_string(index=False))

# Select best model using training cross-validation

best_row = results_df.loc[results_df["CV_RMSE"].idxmin()]
best_name = best_row["Model"]

best_model = trained_models[best_name]
best_predictions = predictions[best_name]

joblib.dump(
    best_model,
    MODELS / "best_car_price_model.joblib"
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
plt.title("Regression Model RMSE Comparison")
plt.ylabel("RMSE")
save_plot("rmse_comparison.png")

# 11. Actual vs predicted prices

plt.figure(figsize=(9, 7))
plt.scatter(y_test, best_predictions, alpha=0.7)

minimum = min(y_test.min(), best_predictions.min())
maximum = max(y_test.max(), best_predictions.max())

plt.plot(
    [minimum, maximum],
    [minimum, maximum],
    "r--"
)

plt.title(f"Actual vs Predicted Prices - {best_name}")
plt.xlabel("Actual Price")
plt.ylabel("Predicted Price")
save_plot("actual_vs_predicted.png")

# 12. Residual analysis

residuals = y_test.to_numpy() - best_predictions

plt.figure(figsize=(10, 6))
plt.scatter(best_predictions, residuals, alpha=0.7)
plt.axhline(0, color="red", linestyle="--")
plt.title("Residual Analysis")
plt.xlabel("Predicted Price")
plt.ylabel("Residual")
save_plot("residual_analysis.png")

# 13. Random Forest feature importance

rf_pipeline = trained_models["Random Forest"]

feature_names = (
    rf_pipeline.named_steps["preprocessor"]
    .get_feature_names_out()
)

importance = pd.Series(
    rf_pipeline.named_steps["model"].feature_importances_,
    index=feature_names
).sort_values(ascending=False)

importance.to_csv(
    OUTPUT / "feature_importance.csv",
    header=["Importance"]
)

plt.figure(figsize=(11, 8))
importance.head(15).sort_values().plot(
    kind="barh",
    color="steelblue"
)
plt.title("Top 15 Random Forest Feature Importances")
plt.xlabel("Importance")
save_plot("feature_importance.png")

# 14. Save predictions

prediction_df = pd.DataFrame({
    "Actual_Price": y_test.to_numpy(),
    "Linear_Regression": predictions["Linear Regression"],
    "Random_Forest": predictions["Random Forest"],
    "Best_Model_Prediction": best_predictions,
    "Residual": residuals
})

prediction_df.to_csv(
    OUTPUT / "price_predictions.csv",
    index=False
)

# 15. Save evaluation report

report = f"""
CAR PRICE PREDICTION WITH MACHINE LEARNING
============================================================

Company: AI Tech Gen Technologies
Task: 03

DATASET SUMMARY
------------------------------------------------------------
Original records: {original_records}
Cleaned records: {len(df)}
Training records: {len(X_train)}
Testing records: {len(X_test)}
Selected features: {len(features)}

MODEL COMPARISON
------------------------------------------------------------
{results_df.round(4).to_string(index=False)}

SELECTED MODEL
------------------------------------------------------------
Best model: {best_name}
Selection: Lowest training cross-validation RMSE

Test R-squared: {best_row['R2']:.4f}
Test MAE: {best_row['MAE']:.2f}
Test MSE: {best_row['MSE']:.2f}
Test RMSE: {best_row['RMSE']:.2f}

LIMITATIONS
------------------------------------------------------------
The dataset contains historical automobile records.
Predictions do not represent current automobile market prices.
Brand is represented by manufacturer identity rather than
a separately measured brand goodwill score.
The dataset is relatively small.

PROJECT STATUS
------------------------------------------------------------
Completed successfully.
"""

(OUTPUT / "model_results.txt").write_text(
    report,
    encoding="utf-8"
)

print(report)

# 16. Generate README automatically

readme = f"""# Task 03 - Car Price Prediction with Machine Learning

## Internship Details

- Company: AI Tech Gen Technologies
- Internship: Data Analysis with Python
- Task: 03
- Status: Completed

## Objective

Predict automobile prices using vehicle specifications,
manufacturer, engine performance and fuel efficiency.

## Dataset Source

Schlimmer, J. (1985). Automobile [Dataset].
UCI Machine Learning Repository.

- Source: https://archive.ics.uci.edu/dataset/10/automobile
- DOI: https://doi.org/10.24432/C5B01C
- License: https://creativecommons.org/licenses/by/4.0/
- Modifications: column naming, cleaning and feature engineering.

## Dataset Summary

| Parameter | Result |
|---|---:|
| Original records | {original_records} |
| Cleaned records | {len(df)} |
| Training records | {len(X_train)} |
| Testing records | {len(X_test)} |
| Selected features | {len(features)} |

## Technologies

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Joblib

## Methodology

1. Dataset collection and cleaning
2. Exploratory data analysis
3. Feature engineering
4. Training and testing split
5. Missing value imputation
6. Categorical feature encoding
7. Regression model training
8. Five-fold cross-validation
9. Model evaluation and export

## Models

- Linear Regression
- Random Forest Regression

## Model Performance

| Model | CV RMSE | MAE | MSE | RMSE | R-squared |
|---|---:|---:|---:|---:|---:|
"""

for _, row in results_df.iterrows():
    readme += (
        f"| {row['Model']} | {row['CV_RMSE']:.2f} | "
        f"{row['MAE']:.2f} | {row['MSE']:.2f} | "
        f"{row['RMSE']:.2f} | {row['R2']:.4f} |\n"
    )

readme += f"""
## Selected Model

**{best_name}**

Selected using the lowest training cross-validation RMSE.

- Test R-squared: {best_row['R2']:.4f}
- Test MAE: {best_row['MAE']:.2f}
- Test RMSE: {best_row['RMSE']:.2f}

## Visualizations

"""

graphs = {
    "Price Distribution": "price_distribution.png",
    "Brand Price Comparison": "brand_price_comparison.png",
    "Horsepower vs Price": "horsepower_vs_price.png",
    "Engine Size vs Price": "engine_size_vs_price.png",
    "Mileage vs Price": "mileage_vs_price.png",
    "Correlation Heatmap": "correlation_heatmap.png",
    "Model Comparison": "model_comparison.png",
    "RMSE Comparison": "rmse_comparison.png",
    "Actual vs Predicted": "actual_vs_predicted.png",
    "Residual Analysis": "residual_analysis.png",
    "Feature Importance": "feature_importance.png"
}

for title, filename in graphs.items():
    readme += f"### {title}\n\n"
    readme += f"![{title}](outputs/{filename})\n\n"

readme += """
## Project Structure

- data/ - Original and cleaned datasets
- src/ - Python source code
- outputs/ - Visualizations and analytical reports
- models/ - Trained machine learning pipelines

## Reports

- [Model Results](outputs/model_results.txt)
- [Model Comparison](outputs/model_comparison.csv)
- [Price Predictions](outputs/price_predictions.csv)
- [Feature Importance](outputs/feature_importance.csv)

## How to Run

From the main repository directory:

    python -m pip install -r requirements.txt
    python Task-03-Car-Price-Prediction/src/car_price_prediction.py

## Limitations

This project uses a small historical dataset and is intended
for educational purposes, not current market valuation.

## Conclusion

This project demonstrates data preprocessing, feature
engineering, regression modelling and performance evaluation
for automobile price prediction.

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
print("\nTask 03 Completed Successfully!")
