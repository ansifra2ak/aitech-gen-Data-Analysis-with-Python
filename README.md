# Data Analysis with Python Internship

### AI Tech Gen Technologies | One-Month Internship

![Python](https://img.shields.io/badge/Python-3776AB)
![Pandas](https://img.shields.io/badge/Pandas-150458)
![NumPy](https://img.shields.io/badge/NumPy-013243)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-F7931E)
![Status](https://img.shields.io/badge/Projects-4%2F4-brightgreen)

## Internship Overview

This repository contains four completed data analysis and
machine learning projects undertaken during the internship
at AI Tech Gen Technologies.

## Completed Projects

| Task | Project | Result | Status |
|---|---|---|---|
| 01 | [Iris Flower Classification](Task-01-Iris-Flower-Classification/) | 90% Accuracy | Completed |
| 02 | [Unemployment Analysis](Task-02-Unemployment-Analysis/) | 27 States/UTs | Completed |
| 03 | [Car Price Prediction](Task-03-Car-Price-Prediction/) | R² = 0.9360 | Completed |
| 04 | [Sales Prediction](Task-04-Sales-Prediction/) | R² = 0.9818 | Completed |

## Task 01 - Iris Flower Classification

- Model: Random Forest Classifier
- Dataset records: 150
- Accuracy: 90%
- Weighted F1-score: 0.90

![Confusion Matrix](Task-01-Iris-Flower-Classification/outputs/confusion_matrix.png)

## Task 02 - Unemployment Analysis

- Historical cleaned records: 740
- 2020 records: 267
- States and UTs analyzed: 27
- Average observed unemployment: 12.24%
- COVID-19 period increase: 8.65 percentage points

![COVID Analysis](Task-02-Unemployment-Analysis/outputs/covid_impact_analysis.png)

## Task 03 - Car Price Prediction

- Best model: Random Forest Regressor
- Cleaned records: 201
- Test R²: 0.9360
- MAE: 1778.86
- RMSE: 2797.89

![Car Price Prediction](Task-03-Car-Price-Prediction/outputs/actual_vs_predicted.png)

## Task 04 - Sales Prediction

- Best model: Random Forest Regressor
- Dataset records: 200
- Test R²: 0.9818
- MAE: 0.6296
- RMSE: 0.7574

![Sales Prediction](Task-04-Sales-Prediction/outputs/actual_vs_predicted.png)

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Joblib
- VS Code
- Git and GitHub

## Skills Developed

- Data Cleaning and Preprocessing
- Exploratory Data Analysis
- Statistical Analysis
- Data Visualization
- Feature Engineering
- Machine Learning
- Classification and Regression
- Cross-Validation
- Predictive Analytics
- Model Evaluation
- Technical Documentation

## Project Deliverables

- 4 completed projects
- 4 Python source programs
- 37 visualizations
- 6 serialized model files
- 4 evaluation reports
- Individual project documentation

## Installation

    git clone https://github.com/ansifra2ak/aitech-gen-Data-Analysis-with-Python.git

    cd aitech-gen-Data-Analysis-with-Python

    python3 -m venv .venv

    source .venv/bin/activate

    python -m pip install -r requirements.txt

## How to Run

### Task 01

    python Task-01-Iris-Flower-Classification/src/iris_classification.py

### Task 02

    python Task-02-Unemployment-Analysis/src/unemployment_analysis.py

### Task 03

    python Task-03-Car-Price-Prediction/src/car_price_prediction.py

### Task 04

    mkdir -p Task-04-Sales-Prediction/data

    curl -fL https://www.statlearning.com/s/Advertising.csv -o Task-04-Sales-Prediction/data/advertising.csv

    python Task-04-Sales-Prediction/src/sales_prediction.py

## Dataset Sources

- Scikit-learn Iris Dataset
- Kaggle Unemployment in India Dataset
- UCI Automobile Dataset
- ISLR Advertising Dataset

## Limitations

These projects are intended for educational purposes.
Unemployment averages are descriptive and unweighted.
Historical car prices do not represent current market prices.
Advertising predictions do not establish causal effects.
Regression R² scores are not classification accuracy.

## Internship Status

All four technical projects completed and uploaded.

## Author

Ansif Rasak

GitHub: https://github.com/ansifra2ak

## Acknowledgement

AI Tech Gen Technologies for providing the internship
opportunity and practical learning experience.
