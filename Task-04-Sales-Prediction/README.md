# Task 04 - Sales Prediction using Python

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
| Original records | 200 |
| Cleaned records | 200 |
| Training records | 160 |
| Testing records | 40 |
| Input features | 3 |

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
| Linear Regression | 1.6758 | 1.4608 | 3.1741 | 1.7816 | 0.8994 |
| Random Forest | 0.8955 | 0.6296 | 0.5736 | 0.7574 | 0.9818 |

## Selected Model

**Random Forest**

Selected using the lowest training cross-validation RMSE.

- Test R-squared: 0.9818
- Test MAE: 0.6296
- Test RMSE: 0.7574

## Key Findings

- Strongest positive sales correlation: Tv
- Most important Random Forest feature: Tv

## Visualizations

### Sales Distribution

![Sales Distribution](outputs/sales_distribution.png)

### Advertising Expenditure

![Advertising Expenditure](outputs/advertising_expenditure.png)

### TV vs Sales

![TV vs Sales](outputs/tv_vs_sales.png)

### Radio vs Sales

![Radio vs Sales](outputs/radio_vs_sales.png)

### Newspaper vs Sales

![Newspaper vs Sales](outputs/newspaper_vs_sales.png)

### Total Advertising vs Sales

![Total Advertising vs Sales](outputs/total_advertising_vs_sales.png)

### Correlation Heatmap

![Correlation Heatmap](outputs/correlation_heatmap.png)

### Model Comparison

![Model Comparison](outputs/model_comparison.png)

### RMSE Comparison

![RMSE Comparison](outputs/rmse_comparison.png)

### Actual vs Predicted Sales

![Actual vs Predicted Sales](outputs/actual_vs_predicted.png)

### Residual Analysis

![Residual Analysis](outputs/residual_analysis.png)

### Feature Importance

![Feature Importance](outputs/feature_importance.png)

### Advertising Scenarios

![Advertising Scenarios](outputs/advertising_scenario_analysis.png)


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
