# Task 03 - Car Price Prediction with Machine Learning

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
| Original records | 205 |
| Cleaned records | 201 |
| Training records | 160 |
| Testing records | 41 |
| Selected features | 16 |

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
| Linear Regression | 2651.34 | 2059.53 | 11015765.17 | 3319.00 | 0.9100 |
| Random Forest | 2378.77 | 1778.86 | 7828161.80 | 2797.89 | 0.9360 |

## Selected Model

**Random Forest**

Selected using the lowest training cross-validation RMSE.

- Test R-squared: 0.9360
- Test MAE: 1778.86
- Test RMSE: 2797.89

## Visualizations

### Price Distribution

![Price Distribution](outputs/price_distribution.png)

### Brand Price Comparison

![Brand Price Comparison](outputs/brand_price_comparison.png)

### Horsepower vs Price

![Horsepower vs Price](outputs/horsepower_vs_price.png)

### Engine Size vs Price

![Engine Size vs Price](outputs/engine_size_vs_price.png)

### Mileage vs Price

![Mileage vs Price](outputs/mileage_vs_price.png)

### Correlation Heatmap

![Correlation Heatmap](outputs/correlation_heatmap.png)

### Model Comparison

![Model Comparison](outputs/model_comparison.png)

### RMSE Comparison

![RMSE Comparison](outputs/rmse_comparison.png)

### Actual vs Predicted

![Actual vs Predicted](outputs/actual_vs_predicted.png)

### Residual Analysis

![Residual Analysis](outputs/residual_analysis.png)

### Feature Importance

![Feature Importance](outputs/feature_importance.png)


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
