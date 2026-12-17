# Task 01 - Iris Flower Classification
# AI Tech Gen Technologies
# Data Analysis with Python Internship

from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# 1. Configure project directories
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "outputs"

DATA_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)

sns.set_theme(style="whitegrid")

# 2. Load Iris dataset
iris = load_iris()

df = pd.DataFrame(
    iris.data,
    columns=iris.feature_names
)

df["species"] = iris.target
df["species_name"] = df["species"].map(
    dict(enumerate(iris.target_names))
)

df.to_csv(DATA_DIR / "iris.csv", index=False)

# 3. Dataset exploration
print("\nIRIS FLOWER CLASSIFICATION")
print("=" * 50)

print("\nFirst Five Records:")
print(df.head())

print("\nDataset Shape:")
print(df.shape)

print("\nMissing Values:")
print(df.isnull().sum())

print("\nStatistical Summary:")
print(df.describe())

print("\nSpecies Distribution:")
print(df["species_name"].value_counts())

# 4. Exploratory data analysis
plt.figure(figsize=(8, 5))

sns.countplot(
    data=df,
    x="species_name",
    hue="species_name",
    legend=False
)

plt.title("Iris Species Distribution")
plt.xlabel("Species")
plt.ylabel("Count")
plt.tight_layout()
plt.savefig(
    OUTPUT_DIR / "species_distribution.png",
    dpi=300
)
plt.close()

# Correlation heatmap
plt.figure(figsize=(9, 6))

sns.heatmap(
    df[iris.feature_names].corr(),
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Iris Feature Correlation")
plt.tight_layout()
plt.savefig(
    OUTPUT_DIR / "correlation_heatmap.png",
    dpi=300
)
plt.close()

# Pairplot
pairplot = sns.pairplot(
    df[iris.feature_names + ["species_name"]],
    hue="species_name",
    diag_kind="hist"
)

pairplot.savefig(
    OUTPUT_DIR / "iris_pairplot.png",
    dpi=300
)
plt.close("all")

# 5. Prepare features and target
X = df[iris.feature_names]
y = df["species"]

# 6. Split training and testing data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# 7. Train classification model
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

# 8. Generate predictions
y_pred = model.predict(X_test)

# 9. Evaluate model
accuracy = accuracy_score(y_test, y_pred)

report = classification_report(
    y_test,
    y_pred,
    target_names=iris.target_names,
    zero_division=0
)

print("\nModel: Random Forest Classifier")
print(f"\nModel Accuracy: {accuracy * 100:.2f}%")

print("\nClassification Report:")
print(report)

# 10. Confusion matrix
cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(8, 6))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=iris.target_names,
    yticklabels=iris.target_names
)

plt.title("Confusion Matrix")
plt.xlabel("Predicted Species")
plt.ylabel("Actual Species")
plt.tight_layout()
plt.savefig(
    OUTPUT_DIR / "confusion_matrix.png",
    dpi=300
)
plt.close()

# 11. Feature importance
importance = pd.Series(
    model.feature_importances_,
    index=iris.feature_names
).sort_values()

plt.figure(figsize=(9, 5))
importance.plot(kind="barh", color="steelblue")

plt.title("Feature Importance")
plt.xlabel("Importance Score")
plt.tight_layout()
plt.savefig(
    OUTPUT_DIR / "feature_importance.png",
    dpi=300
)
plt.close()

# 12. Save model evaluation report
with open(
    OUTPUT_DIR / "model_results.txt",
    "w",
    encoding="utf-8"
) as file:
    file.write("IRIS FLOWER CLASSIFICATION\n")
    file.write("=" * 50 + "\n")
    file.write("Model: Random Forest Classifier\n")
    file.write(f"Dataset Records: {len(df)}\n")
    file.write(f"Training Records: {len(X_train)}\n")
    file.write(f"Testing Records: {len(X_test)}\n")
    file.write(f"Accuracy: {accuracy * 100:.2f}%\n\n")
    file.write("Classification Report:\n")
    file.write(report)

print("\nAll output files saved successfully.")
print(f"Output Directory: {OUTPUT_DIR}")
print("\nTask 01 Completed Successfully!")
