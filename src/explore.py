
"""Part 2: What drives churn?
Run from the repo root: python src/explore.py
"""

import polars as pl
from cleaning import clean, load_raw

pl.Config.set_tbl_rows(20)

# Load and clean the customer data
df = clean(load_raw())

# Step 1: Churn rate by contract type
contract_churn = (
    df.group_by("contract_type")
    .agg(
        pl.len().alias("customers"),
        pl.col("churn").sum().alias("churned_customers"),
        (pl.col("churn").mean() * 100)
        .round(2)
        .alias("churn_rate_pct")
    )
    .sort("churn_rate_pct", descending=True)
)

print("\nChurn Rate by Contract Type")
print(contract_churn)



# Step 2: Churn by tenure and contract type

# Create customer tenure groups
df = df.with_columns(
    pl.when(pl.col("tenure_months") <= 6)
    .then(pl.lit("0-6 months"))
    .when(pl.col("tenure_months") <= 12)
    .then(pl.lit("7-12 months"))
    .when(pl.col("tenure_months") <= 24)
    .then(pl.lit("13-24 months"))
    .otherwise(pl.lit("25+ months"))
    .alias("tenure_group")
)

# Calculate churn rate by tenure and contract
tenure_churn = (
    df.group_by(["tenure_group", "contract_type"])
    .agg(
        pl.len().alias("customers"),
        pl.col("churn").sum().alias("churned_customers"),
        (pl.col("churn").mean() * 100)
        .round(2)
        .alias("churn_rate_pct")
    )
    .sort("churn_rate_pct", descending=True)
)

print("\nChurn Rate by Tenure and Contract Type")
print(tenure_churn)




# Step 3: Lazy query and optimization

q = (
    pl.scan_csv("data/raw/churn_raw.csv")

    # Remove exact duplicate records
    .unique(maintain_order=True)

    # Select the columns needed for this analysis
    .select(["contract_type", "churn"])

    # Standardize contract labels
    .with_columns(
        pl.col("contract_type").replace(
            "month-to-month", "Month-to-month"
        )
    )

    # Calculate churn rate by contract type
    .group_by("contract_type")
    .agg(
        pl.len().alias("customers"),
        pl.col("churn").sum().alias("churned_customers"),
        (pl.col("churn").mean() * 100)
        .round(2)
        .alias("churn_rate_pct")
    )
    .sort("churn_rate_pct", descending=True)
)

print("\nOptimized Lazy Query Plan")
print(q.explain())

print("\nLazy Query Results")
lazy_result = q.collect()
print(lazy_result)

# Verify that eager and lazy results match
print("\nEager and lazy results match:")
print(contract_churn.equals(lazy_result))

