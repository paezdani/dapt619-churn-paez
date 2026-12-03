
import polars as pl


def load_raw(path="data/raw/churn_raw.csv"):
    return pl.read_csv(path)


def clean(df: pl.DataFrame) -> pl.DataFrame:
    """Return a cleaned copy of the raw data."""

    # 1. Remove exact duplicate records
    df = df.unique(maintain_order=True)

    # 2. Replace invalid ages with null
    df = df.with_columns(
        pl.when(pl.col("age").is_between(18, 100))
        .then(pl.col("age"))
        .otherwise(None)
        .alias("age")
    )

    # 3. Correct negative monthly charges
    df = df.with_columns(
        pl.col("monthly_charges").abs()
    )

    # 4. Fill missing total charges for new customers
    df = df.with_columns(
        pl.when(
            pl.col("total_charges").is_null()
            & (pl.col("tenure_months") == 0)
        )
        .then(0.0)
        .otherwise(pl.col("total_charges"))
        .alias("total_charges")
    )

    # 5. Standardize contract labels
    df = df.with_columns(
        pl.col("contract_type").replace(
            "month-to-month", "Month-to-month"
        )
    )

    # 6. Remove extra whitespace from payment methods
    df = df.with_columns(
        pl.col("payment_method").str.strip_chars()
    )

    return df

