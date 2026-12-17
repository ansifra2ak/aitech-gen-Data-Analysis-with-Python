# Task 01 - Iris Flower Classification

## Internship Details

- Company: AI Tech Gen Technologies
- Internship: Data Analysis with Python
- Task Number: 01
- Status: Completed

## Objective

Develop a machine learning classification model to identify
Iris flower species based on their physical measurements.

## Dataset

The Iris dataset is obtained from Scikit-learn.

- Total records: 150
- Input features: 4
- Flower species: 3
- Missing values: 0

### Species

- Setosa
- Versicolor
- Virginica

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn

## Methodology

1. Dataset collection
2. Data exploration and validation
3. Exploratory data analysis
4. Data visualization
5. Training and testing split
6. Random Forest model training
7. Model evaluation
8. Result visualization

## Model Performance

| Metric | Result |
|--------|--------|
| Algorithm | Random Forest Classifier |
| Training records | 120 |
| Testing records | 30 |
| Accuracy | 90.00% |
| Precision (weighted) | 0.90 |
| Recall (weighted) | 0.90 |
| F1-score (weighted) | 0.90 |

## Classification Report

| Species | Precision | Recall | F1-score |
|---------|-----------|--------|----------|
| Setosa | 1.00 | 1.00 | 1.00 |
| Versicolor | 0.82 | 0.90 | 0.86 |
| Virginica | 0.89 | 0.80 | 0.84 |

## Visualizations

### Species Distribution

![Species Distribution](outputs/species_distribution.png)

### Correlation Heatmap

![Correlation Heatmap](outputs/correlation_heatmap.png)

### Iris Pairplot

![Iris Pairplot](outputs/iris_pairplot.png)

### Confusion Matrix

![Confusion Matrix](outputs/confusion_matrix.png)

### Feature Importance

![Feature Importance](outputs/feature_importance.png)

## Project Structure

- data/ - Iris dataset
- src/ - Python source code
- outputs/ - Visualizations and evaluation report

## How to Run

From the main repository directory:

    python -m pip install -r requirements.txt
    python Task-01-Iris-Flower-Classification/src/iris_classification.py

## Conclusion

The Random Forest Classifier achieved 90% accuracy on
the test dataset, correctly classifying 27 out of 30
flower samples.

The project demonstrates data exploration, visualization,
machine learning classification and performance evaluation.

## Project Status

Successfully Completed.
