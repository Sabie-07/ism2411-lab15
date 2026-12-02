from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

charts_dir = Path("charts")
charts_dir.mkdir(parents=True, exist_ok=True)

df = pd.read_csv("data/clean_sales.csv")
df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")

df["revenue"] = pd.to_numeric(df["revenue"], errors="coerce")
df = df.dropna(subset=["revenue"]).copy()

# ==============================================================================
# EXERCISE 1: Q1 — Revenue by region
# Business question: Which region generates the highest total revenue?
# Finding: The South is the top region with $605,454.95 in total revenue,
# which is 57.5% above the regional average of $384,354.44.
# ==============================================================================
df["region"] = df["region"].fillna("Unknown").astype(str).str.strip()

region_rev = (
    df.groupby("region")["revenue"]
    .sum()
    .reset_index()
    .sort_values("revenue", ascending=False)
)

x_regions = region_rev["region"].astype(str).tolist()
y_region_rev = region_rev["revenue"].astype(float).tolist()

plt.figure(figsize=(8, 5))
plt.bar(x_regions, y_region_rev, color="#2b6cb0")
plt.title("Total Revenue by Region")
plt.xlabel("Region")
plt.ylabel("Total Revenue ($)")
plt.tight_layout()
plt.savefig(charts_dir / "q1_revenue_by_region.png", dpi=150)
plt.close()


# ==============================================================================
# EXERCISE 2: Q2 — Monthly revenue trend
# Business question: How does revenue trend across all 12 months, and which month peaks?
# Finding: Month 12 is the peak month with $199,684.11 in revenue, which is
# 26.5% above the 12-month average of $157,883.43.
# ==============================================================================
df["order_date"] = pd.to_datetime(df["order_date"], errors="coerce")
df["month"] = df["order_date"].dt.month

monthly_rev = (
    df.dropna(subset=["month"])
    .groupby("month")["revenue"]
    .sum()
    .reindex(range(1, 13), fill_value=0)
)

x_months = list(range(1, 13))
y_monthly_rev = monthly_rev.astype(float).tolist()

plt.figure(figsize=(9, 5))
plt.plot(x_months, y_monthly_rev, marker="o", linewidth=2, color="#c05621")
plt.xticks(x_months)
plt.title("Monthly Revenue Trend")
plt.xlabel("Month")
plt.ylabel("Total Revenue ($)")
plt.grid(axis="y", linestyle="--", alpha=0.4)
plt.tight_layout()
plt.savefig(charts_dir / "q2_monthly_trend.png", dpi=150)
plt.close()


# ==============================================================================
# EXERCISE 3: Q3 — Order size distribution
# Business question: How are individual order sizes distributed, and should we use mean or median?
# Finding: Order revenue is right-skewed (skewness = 6.25, mean = $409.32 vs.
# median = $144.99), so the median is better than the mean for representing a
# typical order without high-dollar outliers pulling the average up.
# ==============================================================================
order_revenues = df["revenue"].astype(float).tolist()

plt.figure(figsize=(8, 5))
plt.hist(order_revenues, bins=20, color="#2c7a7b", edgecolor="white")
plt.title("Order Size Distribution")
plt.xlabel("Order Revenue ($)")
plt.ylabel("Number of Orders")
plt.tight_layout()
plt.savefig(charts_dir / "q3_order_distribution.png", dpi=150)
plt.close()

print("Q3 Median order size:", f"${df['revenue'].median():,.2f}")
print("Q3 Mean order size:", f"${df['revenue'].mean():,.2f}")
print("Q3 Skewness:", f"{df['revenue'].skew():.2f}")


# ==============================================================================
# EXERCISE 4: Q4 — Custom business question
# Business question: Which product category generates the most total revenue?
# Chart justification: A horizontal bar chart ranks product categories clearly
# without overlapping category names and lets managers compare revenue quickly.
# ==============================================================================
q4_col = "product_category" if "product_category" in df.columns else "region"
df[q4_col] = df[q4_col].fillna("Unknown").astype(str).str.strip()

q4_summary = (
    df.groupby(q4_col)["revenue"]
    .sum()
    .reset_index()
    .sort_values("revenue", ascending=True)
    .tail(10)
)
q4_labels = q4_summary[q4_col].astype(str).tolist()
q4_values = q4_summary["revenue"].astype(float).tolist()

plt.figure(figsize=(9, 5))
plt.barh(q4_labels, q4_values, color="#4a5568")
plt.title(f"Total Revenue by {q4_col.replace('_', ' ').title()}")
plt.xlabel("Total Revenue ($)")
plt.ylabel(q4_col.replace("_", " ").title())
plt.tight_layout()
plt.savefig(charts_dir / "q4_custom.png", dpi=150)
plt.close()


# ==============================================================================
# EXERCISE 5: Seaborn version (replacing Q1 bar chart with sns.barplot)
# Observation: sns.barplot provides cleaner default styling and color palette
# formatting with concise code while plotting the same regional totals.
# ==============================================================================
plt.figure(figsize=(8, 5))
sns.barplot(
    data=region_rev,
    x="region",
    y="revenue",
    hue="region",
    palette="Blues_d",
    legend=False,
)
plt.title("Total Revenue by Region (Seaborn)")
plt.xlabel("Region")
plt.ylabel("Total Revenue ($)")
plt.tight_layout()
plt.savefig(charts_dir / "q1_revenue_by_region.png", dpi=150)
plt.close()


# ==============================================================================
# EXERCISE 6: Multiple aggregations per region (.agg())
# ==============================================================================
region_summary = df.groupby("region").agg(
    total_revenue=("revenue", "sum"),
    order_count=("revenue", "count"),
)
region_summary["aov"] = region_summary["total_revenue"] / region_summary["order_count"]
region_summary = region_summary.sort_values("total_revenue", ascending=False)

print("\n--- Exercise 6: Regional Summary (.agg) ---")
print(region_summary)
print("Most orders region:", region_summary["order_count"].idxmax())
print("Highest AOV region:", region_summary["aov"].idxmax())
# Exercise 6 answer: Inspect the printed summary above to confirm the region
# with the highest order_count and the region with the highest aov
# (total_revenue / order_count).


# ==============================================================================
# EXERCISE 7 & SELF-ASSESSMENT (Section comments in aggregate.py)
# ==============================================================================
# Self-Assessment 1: Each chart has a descriptive title, labeled axes, and
# clear scales (such as all 12 months on Q2) so a first-time viewer can spot
# the main takeaway within 10 seconds.
#
# Self-Assessment 2: Context sentences with dollar totals and percentage
# differences relative to average are included for the key metrics.
#
# Self-Assessment 3: Keeping data/clean_sales.csv and charts/*.png inside the
# repository with relative paths makes the script reproducible and prepares the
# workflow for the Module 16 capstone.