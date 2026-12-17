# Task 02 - Unemployment Analysis with Python

## Internship Details

- Company: AI Tech Gen Technologies
- Internship: Data Analysis with Python
- Task Number: 02
- Status: Completed

## Objective

Analyze unemployment trends in India, understand regional
differences and investigate unemployment during COVID-19.

## Dataset Source

[Kaggle - Unemployment in India](https://www.kaggle.com/datasets/gokulrajkmv/unemployment-in-india)

## Dataset Summary

| Parameter | Result |
|-----------|--------|
| Original historical records | 768 |
| Cleaned historical records | 740 |
| Removed records | 28 |
| 2020 dataset records | 267 |
| States and UTs analyzed | 27 |
| Historical missing values after cleaning | 0 |

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn

## Methodology

1. Dataset collection
2. Data cleaning and preprocessing
3. Missing value treatment
4. Exploratory data analysis
5. State-wise unemployment analysis
6. Rural and urban comparison
7. COVID-19 period comparison
8. Data visualization
9. Report generation

## Key Findings

| Parameter | Result |
|-----------|--------|
| Average observed unemployment | 12.24% |
| Highest average unemployment | Haryana - 27.48% |
| Lowest average unemployment | Meghalaya - 3.87% |
| Peak unemployment month | May 2020 |
| Peak monthly average | 23.24% |
| Rural unemployment | 10.32% |
| Urban unemployment | 13.17% |

## COVID-19 Period Analysis

| Period | Average Unemployment |
|--------|----------------------|
| January-March 2020 | 10.10% |
| April-June 2020 | 18.75% |
| Increase | 8.65 percentage points |

## Visualizations

### Monthly Unemployment Trend

![Monthly Trend](outputs/monthly_unemployment_trend.png)

### State-wise Unemployment

![State Analysis](outputs/state_wise_unemployment.png)

### Unemployment Distribution

![Distribution](outputs/unemployment_distribution.png)

### Correlation Heatmap

![Correlation](outputs/correlation_heatmap.png)

### Rural vs Urban Unemployment

![Rural vs Urban](outputs/rural_vs_urban.png)

### COVID-19 Period Analysis

![COVID Analysis](outputs/covid_impact_analysis.png)

### Labour Participation vs Unemployment

![Participation](outputs/participation_vs_unemployment.png)

### State-wise Monthly Heatmap

![Monthly Heatmap](outputs/state_monthly_heatmap.png)

## Project Structure

- data/ - Original and cleaned datasets
- src/ - Python source code
- outputs/ - Visualizations and analytical reports

## Analytical Reports

- [Analysis Report](outputs/analysis_report.txt)
- [State-wise Summary](outputs/state_wise_summary.csv)
- [Monthly Summary](outputs/monthly_summary.csv)
- [COVID Period Comparison](outputs/covid_period_comparison.csv)

## How to Run

From the main repository directory:

    python -m pip install -r requirements.txt
    python Task-02-Unemployment-Analysis/src/unemployment_analysis.py

## Recommendations

- Promote regional employment opportunities.
- Support skill development programs.
- Monitor labour participation and unemployment.
- Consider rural and urban differences in employment policies.
- Strengthen employment support during economic disruptions.

## Limitations

The results represent unweighted averages of available
dataset observations, not official national estimates.

The COVID-19 period comparison is descriptive and does
not establish causation.

The observation period is insufficient to establish
reliable recurring seasonal patterns.

## Conclusion

The analysis identified significant regional differences
and an observed increase in unemployment during the
COVID-19 lockdown period.

## Project Status

Successfully Completed.
