# Task 02 - Unemployment Analysis with Python
# AI Tech Gen Technologies

from pathlib import Path

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

# 1. Project directories
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "outputs"

OUTPUT_DIR.mkdir(exist_ok=True)

sns.set_theme(style="whitegrid")

# 2. Load datasets
df = pd.read_csv(DATA_DIR / "unemployment_india.csv")
df2020 = pd.read_csv(DATA_DIR / "unemployment_2020.csv")

print("\nUNEMPLOYMENT ANALYSIS WITH PYTHON")
print("=" * 60)

print("\nOriginal Dataset Shape:", df.shape)
print("2020 Dataset Shape:", df2020.shape)

# 3. Data cleaning
def clean_data(data):
    data = data.copy()

    data.columns = data.columns.str.strip()

    data = data.rename(columns={
        "Region": "State",
        "Estimated Unemployment Rate (%)": "Unemployment_Rate",
        "Estimated Employed": "Employed",
        "Estimated Labour Participation Rate (%)": "Participation_Rate"
    })

    data["Date"] = pd.to_datetime(
        data["Date"].astype(str).str.strip(),
        dayfirst=True,
        errors="coerce"
    )

    numeric_columns = [
        "Unemployment_Rate",
        "Employed",
        "Participation_Rate"
    ]

    for column in numeric_columns:
        data[column] = pd.to_numeric(
            data[column],
            errors="coerce"
        )

    data = data.dropna(
        subset=["State", "Date"] + numeric_columns
    ).copy()

    data["State"] = data["State"].str.strip()

    if "Area" in data.columns:
        data["Area"] = data["Area"].str.strip()

    data = data.drop_duplicates()

    data = data[
        data["Unemployment_Rate"].between(0, 100)
        & data["Participation_Rate"].between(0, 100)
        & (data["Employed"] >= 0)
    ].copy()

    data["Year"] = data["Date"].dt.year
    data["Month"] = data["Date"].dt.month
    data["Year_Month"] = data["Date"].dt.to_period("M").astype(str)

    return data.sort_values("Date")


df = clean_data(df)
df2020 = clean_data(df2020)

if df.empty or df2020.empty:
    raise ValueError("One of the cleaned datasets is empty.")

df.to_csv(
    DATA_DIR / "cleaned_unemployment_india.csv",
    index=False
)

df2020.to_csv(
    DATA_DIR / "cleaned_unemployment_2020.csv",
    index=False
)

# 4. Exploratory data analysis
print("\nCleaned Dataset Shape:", df.shape)
print("Cleaned 2020 Dataset Shape:", df2020.shape)

print("\nFirst Five Records:")
print(df.head())

print("\nMissing Values:")
print(df.isnull().sum())

print("\nStatistical Summary:")
print(df.describe(include="number"))

print("\nNumber of States/UTs:", df2020["State"].nunique())

print("\nAverage Observed Unemployment Rate:")
print(f'{df2020["Unemployment_Rate"].mean():.2f}%')

# Helper function for saving graphs
def save_plot(filename):
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / filename, dpi=300)
    plt.close()

# 5. Monthly unemployment trend
monthly = df2020.groupby(
    "Year_Month"
)["Unemployment_Rate"].mean()

plt.figure(figsize=(12, 6))

plt.plot(
    monthly.index,
    monthly.values,
    marker="o",
    linewidth=2,
    color="royalblue"
)

plt.title("Average Monthly Unemployment Rate - 2020")
plt.xlabel("Month")
plt.ylabel("Average Unemployment Rate (%)")
plt.xticks(rotation=45)

save_plot("monthly_unemployment_trend.png")

# 6. State-wise unemployment analysis
state_rates = df2020.groupby(
    "State"
)["Unemployment_Rate"].mean().sort_values(
    ascending=False
)

print("\nTop 10 States/UTs by Average Unemployment:")
print(state_rates.head(10))

plt.figure(figsize=(12, 8))

state_rates.sort_values().plot(
    kind="barh",
    color="steelblue"
)

plt.title("Average Unemployment Rate by State/UT")
plt.xlabel("Unemployment Rate (%)")
plt.ylabel("State/UT")

save_plot("state_wise_unemployment.png")

# 7. Unemployment rate distribution
plt.figure(figsize=(10, 6))

sns.histplot(
    data=df2020,
    x="Unemployment_Rate",
    bins=25,
    kde=True,
    color="purple"
)

plt.title("Distribution of Unemployment Rates")
plt.xlabel("Unemployment Rate (%)")

save_plot("unemployment_distribution.png")

# 8. Correlation analysis
plt.figure(figsize=(8, 6))

correlation = df2020[[
    "Unemployment_Rate",
    "Employed",
    "Participation_Rate"
]].corr()

sns.heatmap(
    correlation,
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Employment Indicators - Correlation Heatmap")

save_plot("correlation_heatmap.png")

# 9. Rural vs Urban unemployment
if "Area" in df.columns:
    area_rates = df.groupby(
        "Area"
    )["Unemployment_Rate"].mean()

    print("\nRural vs Urban Unemployment:")
    print(area_rates)

    plt.figure(figsize=(8, 5))

    area_rates.plot(
        kind="bar",
        color=["steelblue", "coral"]
    )

    plt.title("Average Rural vs Urban Unemployment")
    plt.ylabel("Unemployment Rate (%)")
    plt.xlabel("Area")
    plt.xticks(rotation=0)

    save_plot("rural_vs_urban.png")

# 10. COVID-19 period comparison
# January-March versus April-June 2020.
# Compare only states observed in both periods.

covid_data = df2020[
    (df2020["Year"] == 2020)
    & df2020["Month"].between(1, 6)
].copy()

covid_data["Period"] = np.where(
    covid_data["Month"] <= 3,
    "Jan-Mar 2020",
    "Apr-Jun 2020"
)

comparison = covid_data.groupby([
    "State", "Period"
])["Unemployment_Rate"].mean().unstack()

comparison = comparison.reindex(
    columns=["Jan-Mar 2020", "Apr-Jun 2020"]
).dropna()

if comparison.empty:
    raise ValueError("Insufficient data for COVID period comparison.")

pre_rate = comparison["Jan-Mar 2020"].mean()
covid_rate = comparison["Apr-Jun 2020"].mean()

change = covid_rate - pre_rate

print("\nCOVID-19 PERIOD ANALYSIS")
print("=" * 60)

print(f"Comparable States/UTs: {len(comparison)}")
print(f"January-March Average: {pre_rate:.2f}%")
print(f"April-June Average: {covid_rate:.2f}%")
print(f"Change: {change:+.2f} percentage points")

plt.figure(figsize=(9, 6))

plt.bar(
    ["Jan-Mar 2020", "Apr-Jun 2020"],
    [pre_rate, covid_rate],
    color=["seagreen", "tomato"]
)

plt.title("Unemployment Before and During COVID-19 Lockdown Period")
plt.ylabel("Average Unemployment Rate (%)")

for i, value in enumerate([pre_rate, covid_rate]):
    plt.text(
        i,
        value,
        f"{value:.2f}%",
        ha="center",
        va="bottom"
    )

save_plot("covid_impact_analysis.png")

# 11. Employment and unemployment relationship
plt.figure(figsize=(10, 6))

sns.scatterplot(
    data=df2020,
    x="Participation_Rate",
    y="Unemployment_Rate",
    alpha=0.7,
    color="teal"
)

plt.title("Labour Participation vs Unemployment")
plt.xlabel("Labour Participation Rate (%)")
plt.ylabel("Unemployment Rate (%)")

save_plot("participation_vs_unemployment.png")

# 12. State-wise monthly heatmap
heatmap_data = df2020.pivot_table(
    index="State",
    columns="Year_Month",
    values="Unemployment_Rate",
    aggfunc="mean"
)

plt.figure(figsize=(14, 11))

sns.heatmap(
    heatmap_data,
    cmap="YlOrRd",
    linewidths=0.3
)

plt.title("State-wise Monthly Unemployment Rates")
plt.xlabel("Month")
plt.ylabel("State/UT")

save_plot("state_monthly_heatmap.png")

# 13. Save analytical reports
state_rates.to_csv(
    OUTPUT_DIR / "state_wise_summary.csv"
)

monthly.to_csv(
    OUTPUT_DIR / "monthly_summary.csv"
)

comparison.to_csv(
    OUTPUT_DIR / "covid_period_comparison.csv"
)

highest_state = state_rates.idxmax()
lowest_state = state_rates.idxmin()
peak_month = monthly.idxmax()

report = f"""
UNEMPLOYMENT ANALYSIS WITH PYTHON
============================================================

Company: AI Tech Gen Technologies
Task: 02

DATASET SUMMARY
------------------------------------------------------------
Cleaned historical records: {len(df)}
Cleaned 2020 records: {len(df2020)}
States/UTs represented: {df2020["State"].nunique()}
Average observed unemployment:
{df2020["Unemployment_Rate"].mean():.2f}%

KEY FINDINGS
------------------------------------------------------------
Highest average unemployment:
{highest_state} - {state_rates.max():.2f}%

Lowest average unemployment:
{lowest_state} - {state_rates.min():.2f}%

Peak observed month:
{peak_month} - {monthly.max():.2f}%

COVID-19 PERIOD COMPARISON
------------------------------------------------------------
Comparable states/UTs: {len(comparison)}
January-March 2020: {pre_rate:.2f}%
April-June 2020: {covid_rate:.2f}%
Change: {change:+.2f} percentage points

RECOMMENDATIONS
------------------------------------------------------------
1. Investigate regions with persistently high unemployment.
2. Support employment generation and skill development.
3. Monitor labour participation and unemployment together.
4. Evaluate employment support during economic disruptions.
5. Consider regional and rural-urban differences in policy.

LIMITATIONS
------------------------------------------------------------
The reported averages are unweighted averages of available
observations, not official national unemployment estimates.
The COVID-19 comparison is descriptive and does not establish
causation. State coverage can vary between months.
The short observation period cannot establish reliable
recurring seasonal patterns.

PROJECT STATUS
------------------------------------------------------------
Analysis completed successfully.
"""

(OUTPUT_DIR / "analysis_report.txt").write_text(
    report,
    encoding="utf-8"
)

print(report)

print("\nAll visualizations and reports saved successfully.")
print(f"Output Directory: {OUTPUT_DIR}")
print("\nTask 02 Completed Successfully!")
