# Apex Lark AI & Machine Learning Internship Program — Day 3

## Task: Exploratory Data Analysis (EDA) Using Python

### Objective
Understand the structure, patterns, and relationships in a retail sales dataset using EDA before building ML models.

### Dataset
- **Name:** Sample Superstore Sales (retail dataset)
- **File:** `superstore_sales.csv`
- **Size:** 10,800 rows, 21 columns
- **Scenario:** Retail customer sales data (orders, customers, products, sales, profit)

### What was done
- Loaded dataset with Pandas and did basic cleanup (duplicates/missing key rows).
- Dataset overview: first/last 10 rows, shape, columns, info, describe.
- Identified numerical and categorical features.
- EDA: distributions, category frequencies, correlation, missing values/outliers, target (Sales) analysis, trends/patterns.
- Visualizations: histogram, bar chart, box plot, count plot, scatter plot, correlation heatmap, pair plot.
- Statistical analysis: mean, median, mode, std, variance, min/max, quartiles.
- Business insights: observations, trends, challenges, recommendations.

### Files
- `eda_analysis.py` — main Python script
- `Apex_Day3_EDA.ipynb` — notebook version
- `Apex_Day3_EDA_Report.pdf` — EDA report
- `superstore_sales.csv` — dataset
- `outputs/` — charts

### How to run
```bash
pip install pandas numpy matplotlib
python eda_analysis.py
```
