
"""Tests to check the quality of the raw customer data."""

import pytest
import polars as pl
from cleaning import load_raw


@pytest.fixture(scope="module")
def raw():
    return load_raw()


# Test 1: Churn must be binary
def test_churn_is_binary(raw):
    assert set(raw["churn"].unique()) <= {0, 1}


# Test 2: Customer IDs must be unique
def test_customer_id_unique(raw):
    n = raw["customer_id"].is_duplicated().sum()
    assert n == 0, f"{n} rows share a customer_id"


# Test 3: Customer ages must be plausible
def test_age_plausible(raw):
    n = raw.filter(
        ~pl.col("age").is_between(18, 100)
    ).height

    assert n == 0, f"{n} rows have invalid ages"


# Test 4: Monthly charges must not be negative
def test_monthly_charges_nonnegative(raw):
    n = raw.filter(
        pl.col("monthly_charges") < 0
    ).height

    assert n == 0, f"{n} rows have negative monthly charges"


# Test 5: Total charges must not be negative
def test_total_charges_nonnegative(raw):
    n = raw.filter(
        pl.col("total_charges") < 0
    ).height

    assert n == 0, f"{n} rows have negative total charges"


# Test 6: Category labels must be consistent
@pytest.mark.parametrize("column, allowed", [
    ("contract_type", {
        "Month-to-month", "One year", "Two year"
    }),
    ("payment_method", {
        "Electronic check", "Mailed check",
        "Credit card", "Bank transfer"
    }),
    ("gender", {"Male", "Female"}),
    ("paperless_billing", {"Yes", "No"}),
    ("internet_service", {"DSL", "Fiber optic", "No"}),
    ("phone_service", {"Yes", "No"}),
    ("online_security", {
        "Yes", "No", "No internet service"
    }),
    ("tech_support", {
        "Yes", "No", "No internet service"
    })
])
def test_category_labels(raw, column, allowed):
    n = raw.filter(
        ~pl.col(column).is_in(list(allowed))
    ).height

    assert n == 0, f"{n} rows have invalid labels in {column}"


# Test 7: Total charges should not be missing
def test_total_charges_not_missing(raw):
    n = raw["total_charges"].null_count()

    assert n == 0, f"{n} rows have missing total charges"


# Test 8: Tenure must not be negative
def test_tenure_nonnegative(raw):
    n = raw.filter(
        pl.col("tenure_months") < 0
    ).height

    assert n == 0, f"{n} rows have negative tenure"


# Test 9: Essential fields must not be missing
def test_required_fields_not_missing(raw):
    columns = [
        c for c in raw.columns
        if c not in ["cancellation_reason", "total_charges"]
    ]

    for column in columns:
        n = raw[column].null_count()

        assert n == 0, f"{column} has {n} missing values"
