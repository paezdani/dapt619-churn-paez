
# Customer churn: Daniela Paez

DAPT 619 · Fall 2026 homework.
Instructions: `class-material/HW_instructions.md` in the course repo.

## How to run

```bash
git clone https://github.com/paezdani/dapt619-churn-paez.git
cd dapt619-churn-paez
conda create -n churn python=3.12
conda activate churn
pip install -r requirements.txt
pytest -v
python src/app.py
```

Expected: Six tests in `tests/test_raw_data.py` fail because the raw dataset contains data quality problems. All eight tests in `tests/test_cleaning.py` pass.

## 1. Data issues

### Raw Data Assessment

The raw dataset contains 3,020 rows and 15 columns, representing 3,000 unique customers. I used Polars to explore the dataset and pytest to evaluate its quality.

A total of 16 raw-data tests were executed. Ten tests passed, and six failed, identifying the following data quality issues.

### Data Quality Issues

| # | Problem | Rows affected | How I found it | Cleaning decision and justification |
|---|---|---:|---|---|
| 1 | Duplicate customer IDs | 40 | Customer ID uniqueness test | Remove 20 extra identical records to avoid double-counting customers. |
| 2 | Invalid customer ages | 35 | Age range test | Replace ages outside the assumed range of 18–100 with null. Missing ages will be imputed during model preprocessing. |
| 3 | Negative monthly charges | 4 | Nonnegative monthly charges test | Convert negative charges to positive values. The accumulated charges suggest that these are likely sign errors. |
| 4 | Missing total charges | 42 | Missing values test | Replace missing total charges with zero when tenure is zero, assuming these customers have not accumulated charges. |
| 5 | Inconsistent contract labels | 40 | Category validation test | Replace "month-to-month" with "Month-to-month" to maintain consistent categories. |
| 6 | Extra whitespace in payment method | 31 | Category validation test and string length inspection | Remove leading and trailing whitespace to prevent identical payment methods from being treated as separate categories. |

The affected row counts were calculated before removing duplicates. Some records may contain more than one data quality issue.

### Data Leakage

The `cancellation_reason` column contains missing values for all 2,143 non-churned records and contains a cancellation reason for all 877 churned records in the raw dataset.

Since cancellation information is not expected to be available before a customer leaves, including this variable in the predictive model would introduce data leakage.

Therefore, `cancellation_reason` will be excluded from the model features, along with `customer_id`.

### Cleaning Results

After applying the `clean()` function, the dataset was reduced from 3,020 records to 3,000 unique customer records while retaining all 15 columns.

| Quality metric | Before cleaning | After cleaning |
|---|---:|---:|
| Total records | 3,020 | 3,000 |
| Rows with duplicate customer IDs | 40 | 0 |
| Invalid ages | 35 | 0 |
| Missing ages | 0 | 35 |
| Minimum monthly charge | -109.26 | 18.50 |
| Missing total charges | 42 | 0 |
| Contract categories | 4 | 3 |
| Payment method categories | 5 | 4 |

Invalid ages were intentionally replaced with null values. These values will be imputed during model preprocessing to avoid data leakage during cross-validation.

### Cleaning Tests

I created eight automated tests using a small handmade dataset containing the same problems identified in the raw data. The tests verify that each cleaning transformation works correctly, valid records are preserved, and the original dataset remains unchanged.

All eight cleaning tests passed.

### Final Test Results

Command: `pytest -v`

| Test category | Passed | Failed |
|---|---:|---:|
| Raw-data tests | 10 | 6 |
| Cleaning tests | 8 | 0 |
| Total | 18 | 6 |

The six raw-data failures are expected because the original dataset contains data quality problems. All cleaning tests passed, demonstrating that the cleaning function successfully addresses the identified issues in the test cases.

The original CSV file was not modified.

Final pytest output:

```text
tests/test_cleaning.py::test_remove_duplicates PASSED
tests/test_cleaning.py::test_invalid_age PASSED
tests/test_cleaning.py::test_negative_monthly_charges PASSED
tests/test_cleaning.py::test_missing_total_charges PASSED
tests/test_cleaning.py::test_contract_labels PASSED
tests/test_cleaning.py::test_payment_whitespace PASSED
tests/test_cleaning.py::test_valid_records_preserved PASSED
tests/test_cleaning.py::test_original_data_unchanged PASSED
tests/test_raw_data.py::test_churn_is_binary PASSED
tests/test_raw_data.py::test_customer_id_unique FAILED
tests/test_raw_data.py::test_age_plausible FAILED
tests/test_raw_data.py::test_monthly_charges_nonnegative FAILED
tests/test_raw_data.py::test_total_charges_nonnegative PASSED
tests/test_raw_data.py::test_category_labels[contract_type-allowed0] FAILED
tests/test_raw_data.py::test_category_labels[payment_method-allowed1] FAILED
tests/test_raw_data.py::test_category_labels[gender-allowed2] PASSED
tests/test_raw_data.py::test_category_labels[paperless_billing-allowed3] PASSED
tests/test_raw_data.py::test_category_labels[internet_service-allowed4] PASSED
tests/test_raw_data.py::test_category_labels[phone_service-allowed5] PASSED
tests/test_raw_data.py::test_category_labels[online_security-allowed6] PASSED
tests/test_raw_data.py::test_category_labels[tech_support-allowed7] PASSED
tests/test_raw_data.py::test_total_charges_not_missing FAILED
tests/test_raw_data.py::test_tenure_nonnegative PASSED
tests/test_raw_data.py::test_required_fields_not_missing PASSED

6 failed, 18 passed in 2.10s
```

## 2. What drives churn?

### Churn rate by contract type

### My question:

### Lazy query plan

```text
paste .explain() output here
```

What Polars optimized:

## 3. Model comparison

| Model | CV AUC (mean ± sd) | Time |
|---|---|---|
| Logistic regression | | |
| Gradient boosting | | |
| TabICL | | |

Which model I would deploy, and why:

## 4. App

![A prediction](screenshots/prediction.png)

![The error message for bad input](screenshots/error.png)
