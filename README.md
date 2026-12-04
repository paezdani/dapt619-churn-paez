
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

| Contract type | Customers | Churned customers | Churn rate |
|---|---:|---:|---:|
| Month-to-month | 1,638 | 719 | 43.89% |
| One year | 742 | 110 | 14.82% |
| Two year | 620 | 43 | 6.94% |
| Total | 3,000 | 872 | 29.07% |

Month-to-month customers have the highest churn rate at 43.89%, compared to 14.82% for one-year contracts and 6.94% for two-year contracts.

Although month-to-month customers represent 54.6% of the customer base, they account for 82.5% of all churned customers.

Recommendation: The retention team should prioritize month-to-month customers and consider offering incentives to transition to longer-term contracts.

### My question: How does customer churn vary by tenure and contract type?

I divided customers into four tenure groups to identify which stages of the customer lifecycle are associated with higher churn rates.

| Tenure group | Contract type | Customers | Churned customers | Churn rate |
|---|---|---:|---:|---:|
| 0-6 months | Month-to-month | 179 | 141 | 78.77% |
| 7-12 months | Month-to-month | 129 | 71 | 55.04% |
| 0-6 months | One year | 76 | 32 | 42.11% |
| 13-24 months | Month-to-month | 265 | 110 | 41.51% |
| 25+ months | Month-to-month | 1,065 | 397 | 37.28% |
| 7-12 months | One year | 60 | 18 | 30.00% |
| 0-6 months | Two year | 61 | 14 | 22.95% |
| 13-24 months | One year | 128 | 20 | 15.62% |
| 13-24 months | Two year | 114 | 10 | 8.77% |
| 25+ months | One year | 478 | 40 | 8.37% |
| 7-12 months | Two year | 42 | 3 | 7.14% |
| 25+ months | Two year | 403 | 16 | 3.97% |

#### Key findings

- Month-to-month customers with 0-6 months of tenure have the highest churn rate at 78.77%.
- Month-to-month customers with 7-12 months of tenure also have a high churn rate of 55.04%.
- Month-to-month customers with 25 or more months of tenure account for the largest number of churned customers (397).
- Two-year contract customers with 25 or more months of tenure have the lowest observed churn rate at 3.97%.

#### Business recommendation

The retention team should focus on improving onboarding and customer satisfaction during the first six months, especially for month-to-month customers.

The company should also consider loyalty programs and personalized offers for established month-to-month customers because this segment accounts for the largest number of lost customers.

These results show associations between tenure, contract type, and churn, but they do not establish causation.

### Lazy query plan

I rewrote the contract type analysis using `pl.scan_csv()` to demonstrate lazy execution in Polars.

The following is the optimized query plan generated using `q.explain()`:

```text
SORT BY [descending: [true]] [col("churn_rate_pct")]
  AGGREGATE[maintain_order: false]
    [len().alias("customers"), col("churn").sum().alias("churned_customers"), ((col("churn").mean() * 100.0)).round().alias("churn_rate_pct")] BY [col("contract_type")]
    FROM
     WITH_COLUMNS:
     [col("contract_type").replace([["month-to-month"], ["Month-to-month"]])]
      simple π 2/2 ["contract_type", "churn"]
        UNIQUE[maintain_order: false, keep_strategy: Any] BY None
          Csv SCAN [data/raw/churn_raw.csv]
          PROJECT */15 COLUMNS
          ESTIMATED ROWS: 2482
```

What Polars optimized:

Polars removed the unnecessary row-order preservation during deduplication and retained only the two columns needed for aggregation after checking all 15 columns for exact duplicates.

I also compared the eager and lazy query results to verify that both approaches produced the same output.

```text
Eager and lazy results match:
True
```


## 3. Model comparison

### Modeling approach

After cleaning the data, I used 3,000 customer records
and 12 predictor variables to predict customer churn.

I excluded customer_id because it is an identifier and
cancellation_reason because it introduces data leakage.

Missing ages were handled using median imputation.
Categorical variables were converted into numerical
indicators using one-hot encoding. Numerical features
were also standardized for logistic regression.

Preprocessing was performed inside scikit-learn
pipelines to prevent information from the validation
folds from influencing training.

All three models were evaluated using 3-fold stratified
cross-validation with shuffle=True, random_state=314,
and ROC AUC as the evaluation metric.

### Results

| Model | Mean AUC | Standard deviation | Time (seconds) |
|---|---:|---:|---:|
| Logistic regression | 0.8315 | 0.0019 | 0.52 |
| Gradient boosting | 0.8088 | 0.0038 | 2.26 |
| TabICL | 0.8386 | 0.0069 | 115.95 |

Individual fold results:

| Model | Fold 1 | Fold 2 | Fold 3 |
|---|---:|---:|---:|
| Logistic regression | 0.8338 | 0.8291 | 0.8317 |
| Gradient boosting | 0.8133 | 0.8092 | 0.8039 |
| TabICL | 0.8459 | 0.8293 | 0.8406 |

### Model selection

I selected logistic regression as the final model.

Although TabICL achieved the highest mean AUC of
0.8386, logistic regression achieved a very similar
performance of 0.8315 with a much shorter execution
time.

Logistic regression also had the lowest standard
deviation across the three validation folds, indicating
more consistent performance in this experiment.

From a business perspective, logistic regression is
easier to explain to the retention team, requires fewer
computational resources, and is easier to retrain and
deploy.

The small improvement in AUC from TabICL does not
justify its additional complexity for this application.

### Computational considerations

All three models were evaluated locally on my Windows
laptop using the churn Conda environment.

TabICL downloaded a pretrained checkpoint from
Hugging Face during its first execution. Therefore,
its reported execution time includes the initial
download and may be lower in subsequent runs.

The reported times include preprocessing, model
fitting, and validation across all three folds.

The AUC results measure the models' ability to rank
customers by churn risk. They do not independently
establish that the predicted probabilities are
well calibrated.


### Saved model

The selected logistic regression model was trained
using all 3,000 cleaned customer records.

The trained model, preprocessing pipeline, and
12 original feature column names are saved in:

`models/churn_model.joblib`

The preprocessing pipeline is included in the saved
model so that new customer data can be transformed
consistently without retraining the model.

The Gradio application will load this saved artifact
to generate customer churn probabilities.


## 4. App

### Customer Churn Prediction

I developed a Gradio application that allows the
customer retention team to enter customer information
and obtain an estimated probability of churn.

The application loads the saved logistic regression
model and its preprocessing pipeline without
requiring retraining.

To launch the application, run:

```bash
python src/app.py
```

### Successful prediction

The application accepts valid customer information
and displays the estimated probability of churn.

![Successful prediction](screenshots/prediction.png)

### Input validation

The application checks that monthly charges are
greater than zero before generating a prediction.

If the user enters negative monthly charges, the
application displays a clear error message.

![Input validation error](screenshots/validation_error.png)

### Limitation

Total charges are estimated by multiplying monthly
charges by customer tenure. Actual historical charges
may differ from this estimate.

The application is a prototype designed to support
customer retention decisions.
