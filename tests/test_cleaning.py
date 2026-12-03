
"""Tests for the customer data cleaning function."""

import polars as pl
import pytest
from cleaning import clean


@pytest.fixture
def tiny():
    return pl.DataFrame({
        "customer_id": ["A", "A", "B", "C"],
        "age": [0, 0, 45, 60],
        "tenure_months": [0, 0, 12, 24],
        "monthly_charges": [-50.0, -50.0, 70.0, 80.0],
        "total_charges": [None, None, 840.0, 1920.0],
        "contract_type": [
            "month-to-month",
            "month-to-month",
            "One year",
            "Two year"
        ],
        "payment_method": [
            "Electronic check ",
            "Electronic check ",
            "Credit card",
            "Bank transfer"
        ],
        "churn": [1, 1, 0, 0]
    })


# Test 1: Duplicate records are removed
def test_remove_duplicates(tiny):
    result = clean(tiny)

    assert result.height == 3
    assert result["customer_id"].n_unique() == 3


# Test 2: Invalid ages become null
def test_invalid_age(tiny):
    result = clean(tiny)

    assert result["age"].to_list() == [None, 45, 60]


# Test 3: Negative charges become positive
def test_negative_monthly_charges(tiny):
    result = clean(tiny)

    assert result["monthly_charges"].to_list() == [
        50.0, 70.0, 80.0
    ]


# Test 4: Missing charges are filled for new customers
def test_missing_total_charges(tiny):
    result = clean(tiny)

    assert result["total_charges"].to_list() == [
        0.0, 840.0, 1920.0
    ]


# Test 5: Contract labels are standardized
def test_contract_labels(tiny):
    result = clean(tiny)

    assert result["contract_type"].to_list() == [
        "Month-to-month", "One year", "Two year"
    ]


# Test 6: Extra whitespace is removed
def test_payment_whitespace(tiny):
    result = clean(tiny)

    assert result["payment_method"].to_list() == [
        "Electronic check", "Credit card", "Bank transfer"
    ]


# Test 7: Valid customer information is preserved
def test_valid_records_preserved(tiny):
    result = clean(tiny)

    original = tiny.filter(pl.col("customer_id") == "B")
    cleaned = result.filter(pl.col("customer_id") == "B")

    assert original.equals(cleaned)


# Test 8: Cleaning does not modify the original data
def test_original_data_unchanged(tiny):
    original = tiny.clone()

    clean(tiny)

    assert tiny.equals(original)
