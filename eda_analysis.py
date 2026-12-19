import os
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "superstore_sales.csv")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# 1. Load dataset
df = pd.read_csv(DATA_PATH, encoding="latin1")
print("Shape:", df.shape)
print("Columns:", df.columns.tolist())

# quick cleanup for analysis (drop duplicate rows and rows missing key fields)
print("\nMissing values:\n", df.isnull().sum()[df.isnull().sum() > 0])
print("\nDuplicate rows:", int(df.duplicated().sum()))
df = df.drop_duplicates().copy()
df = df.dropna(subset=["Sales", "Profit", "Order Date", "Customer ID"]).copy()

# parse dates
df["Order Date"] = pd.to_datetime(df["Order Date"], errors="coerce")
df["Ship Date"] = pd.to_datetime(df["Ship Date"], errors="coerce")
df = df.dropna(subset=["Order Date", "Ship Date"])

print("\nShape after basic cleanup:", df.shape)

# 2. Dataset overview
print("\n--- First 10 rows ---")
print(df.head(10).to_string())
print("\n--- Last 10 rows ---")
print(df.tail(10).to_string())
print("\nShape:", df.shape)
print("Columns:", df.columns.tolist())
print("\nInfo:")
df.info()
print("\nDescriptive statistics:")
print(df.describe(include="all").to_string())

num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
cat_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()
print("\nNumerical features:", num_cols)
print("Categorical features:", cat_cols)

# 3. EDA
# distribution of numerical features
print("\n--- Numerical distribution (skewness) ---")
for col in ["Sales", "Quantity", "Discount", "Profit"]:
    print(col, "skew:", round(df[col].skew(), 2))

# frequency of categorical variables
print("\n--- Category counts ---")
for col in ["Category", "Segment", "Region", "Ship Mode"]:
    print(f"\n{col}:")
    print(df[col].value_counts().to_string())

# correlation
corr = df[["Sales", "Quantity", "Discount", "Profit", "Postal Code"]].corr()
print("\n--- Correlation ---")
print(corr.to_string())

# missing values and outliers
print("\nMissing values after cleanup:", int(df.isnull().sum().sum()))

print("\n--- Outliers (IQR) ---")
for col in ["Sales", "Quantity", "Discount", "Profit"]:
    q1, q3 = df[col].quantile(0.25), df[col].quantile(0.75)
    iqr = q3 - q1
    lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    out_count = int(((df[col] < lower) | (df[col] > upper)).sum())
    print(f"{col}: {out_count} outliers (lower={lower:.2f}, upper={upper:.2f})")

# target variable analysis (Sales as main business target)
print("\n--- Sales (target) summary ---")
print(df["Sales"].describe().to_string())
print("Mode:", float(df["Sales"].mode().iloc[0]))

# simple trends
df["Order Month"] = df["Order Date"].dt.to_period("M").astype(str)
monthly_sales = df.groupby("Order Month")["Sales"].sum()
print("\nTop 5 months by sales:")
print(monthly_sales.sort_values(ascending=False).head().to_string())

print("\nSales by Category:")
print(df.groupby("Category")["Sales"].sum().sort_values(ascending=False).to_string())
print("\nProfit by Category:")
print(df.groupby("Category")["Profit"].sum().sort_values(ascending=False).to_string())

# 4. Visualizations
# Histogram (Sales)
plt.figure(figsize=(8, 5))
plt.hist(df["Sales"], bins=40, color="steelblue", edgecolor="black", alpha=0.8)
plt.title("Histogram of Sales")
plt.xlabel("Sales")
plt.ylabel("Frequency")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "1_histogram_sales.png"), dpi=150)
plt.close()

# Bar chart (Sales by Category)
plt.figure(figsize=(8, 5))
cat_sales = df.groupby("Category")["Sales"].sum().sort_values(ascending=False)
plt.bar(cat_sales.index, cat_sales.values, color=["#4c72b0", "#55a868", "#c44e52"])
plt.title("Total Sales by Category")
plt.xlabel("Category")
plt.ylabel("Total Sales")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "2_bar_sales_by_category.png"), dpi=150)
plt.close()

# Box plot (Profit)
plt.figure(figsize=(8, 5))
plt.boxplot(df["Profit"], vert=True)
plt.title("Box Plot of Profit")
plt.ylabel("Profit")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "3_boxplot_profit.png"), dpi=150)
plt.close()

# Count plot (Segment)
plt.figure(figsize=(8, 5))
seg_counts = df["Segment"].value_counts()
plt.bar(seg_counts.index.astype(str), seg_counts.values, color=["#66c2a5", "#fc8d62", "#8da0cb"])
plt.title("Count Plot of Customer Segment")
plt.xlabel("Segment")
plt.ylabel("Count")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "4_countplot_segment.png"), dpi=150)
plt.close()

# Scatter plot (Sales vs Profit)
plt.figure(figsize=(8, 5))
plt.scatter(df["Sales"], df["Profit"], alpha=0.4, s=15)
plt.title("Scatter Plot: Sales vs Profit")
plt.xlabel("Sales")
plt.ylabel("Profit")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "5_scatter_sales_profit.png"), dpi=150)
plt.close()

# Correlation heatmap
plt.figure(figsize=(8, 6))
corr_cols = ["Sales", "Quantity", "Discount", "Profit", "Postal Code"]
corr_matrix = df[corr_cols].corr()
im = plt.imshow(corr_matrix, cmap="coolwarm", vmin=-1, vmax=1)
plt.colorbar(im)
plt.xticks(range(len(corr_cols)), corr_cols, rotation=45, ha="right")
plt.yticks(range(len(corr_cols)), corr_cols)
for i in range(len(corr_cols)):
    for j in range(len(corr_cols)):
        plt.text(j, i, f"{corr_matrix.iloc[i, j]:.2f}", ha="center", va="center", fontsize=8)
plt.title("Correlation Heatmap")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "6_correlation_heatmap.png"), dpi=150)
plt.close()

# Pair plot (optional) - simple matplotlib version
pair_cols = ["Sales", "Quantity", "Discount", "Profit"]
fig, axes = plt.subplots(len(pair_cols), len(pair_cols), figsize=(10, 10))
for i, col_y in enumerate(pair_cols):
    for j, col_x in enumerate(pair_cols):
        ax = axes[i, j]
        if i == j:
            ax.hist(df[col_x], bins=20, color="gray", alpha=0.7)
        else:
            ax.scatter(df[col_x], df[col_y], s=5, alpha=0.2)
        if i == len(pair_cols) - 1:
            ax.set_xlabel(col_x, fontsize=7)
        if j == 0:
            ax.set_ylabel(col_y, fontsize=7)
        ax.tick_params(labelsize=6)
plt.suptitle("Pair Plot (Key Numerical Features)", fontsize=12)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "7_pair_plot.png"), dpi=150)
plt.close()

print("\nSaved plots to:", OUTPUT_DIR)

# 5. Statistical analysis
print("\n--- Statistical Analysis ---")
for col in ["Sales", "Quantity", "Discount", "Profit"]:
    series = df[col]
    print(f"\n{col}")
    print("Mean:", round(series.mean(), 2))
    print("Median:", round(series.median(), 2))
    print("Mode:", round(float(series.mode().iloc[0]), 2))
    print("Std Dev:", round(series.std(), 2))
    print("Variance:", round(series.var(), 2))
    print("Min:", round(series.min(), 2))
    print("Max:", round(series.max(), 2))
    print("Q1:", round(series.quantile(0.25), 2))
    print("Q2:", round(series.quantile(0.50), 2))
    print("Q3:", round(series.quantile(0.75), 2))

# 6. Business insights
print("\n--- Business Insights ---")
print("Observations:")
print("1. Sales are right-skewed with a few very high-value orders (max much larger than median).")
print("2. Technology and Office Supplies generate strong sales; Furniture has high sales but lower profit.")
print("3. Consumer segment is the largest customer group.")
print("4. Higher discounts are often associated with lower or negative profit.")
print("5. Some records had missing values/duplicates, which can distort analysis if not handled.")

print("\nTrends:")
print("1. Sales show seasonal/monthly variation with peak months.")
print("2. Profit does not always increase with sales (discounting hurts margin).")
print("3. Certain categories/sub-categories drive volume while others drive profit.")

print("\nChallenges:")
print("1. High discounts causing negative profit on some orders.")
print("2. Data quality issues (missing values and duplicate rows).")
print("3. Sales concentration in a few large orders/customers can increase risk.")

print("\nRecommendations:")
print("1. Limit aggressive discounts on low-margin products.")
print("2. Focus on profitable categories/customers and review loss-making sub-categories.")
print("3. Improve data capture/validation to reduce missing and duplicate records.")
print("4. Track monthly sales trends for inventory and promotion planning.")
print("5. Use customer segments to target marketing and retention strategies.")

print("\nDone.")
