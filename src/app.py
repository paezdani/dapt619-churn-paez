
"""Part 4: A churn prediction app for the retention team.
Run from the repo root: python src/app.py
"""

import gradio as gr
import joblib
import polars as pl
import math

# Load the saved model and feature columns
bundle = joblib.load("models/churn_model.joblib")
model = bundle["model"]
columns = bundle["columns"]


def predict(age, tenure, monthly, contract, payment,
            internet, security, support, paperless,
            gender, phone):

    # Step 1: Validate customer inputs
    if monthly is None or not math.isfinite(monthly) or monthly <= 0:
        raise gr.Error("Monthly charges must be greater than zero.")

    # Check whether the customer has internet service
    no_internet = internet == "No"

    # Create a customer record
    row = pl.DataFrame({
        "age": [age],
        "tenure_months": [tenure],
        "monthly_charges": [monthly],
        "total_charges": [tenure * monthly],
        "gender": [gender],
        "contract_type": [contract],
        "payment_method": [payment],
        "paperless_billing": [paperless],
        "internet_service": [internet],
        "phone_service": [phone],
        "online_security": [
            "No internet service" if no_internet else security
        ],
        "tech_support": [
            "No internet service" if no_internet else support
        ]
    })

    # Match the original feature columns used during training
    X = row.to_pandas().reindex(columns=columns)

    # The saved pipeline handles preprocessing automatically
    probability = model.predict_proba(X)[0, 1]

    return f"Churn probability: {probability:.2%}"


# Customer input fields
inputs = [
    gr.Slider(
        18, 90, value=35, step=1, label="Age"
    ),

    gr.Slider(
        0, 72, value=6, step=1, label="Tenure (months)"
    ),

    gr.Number(
        value=85, label="Monthly charges ($)"
    ),

    gr.Dropdown(
        ["Month-to-month", "One year", "Two year"],
        value="Month-to-month",
        label="Contract"
    ),

    gr.Dropdown(
        ["Electronic check", "Mailed check",
         "Bank transfer", "Credit card"],
        value="Electronic check",
        label="Payment method"
    ),

    gr.Dropdown(
        ["DSL", "Fiber optic", "No"],
        value="Fiber optic",
        label="Internet service"
    ),

    gr.Radio(
        ["Yes", "No"], value="No",
        label="Online security"
    ),

    gr.Radio(
        ["Yes", "No"], value="No",
        label="Tech support"
    ),

    gr.Radio(
        ["Yes", "No"], value="Yes",
        label="Paperless billing"
    ),

    gr.Radio(
        ["Male", "Female"], value="Female",
        label="Gender"
    ),

    gr.Radio(
        ["Yes", "No"], value="Yes",
        label="Phone service"
    )
]


# Step 2: Create the Gradio interface
demo = gr.Interface(
    fn=predict,
    inputs=inputs,
    outputs=gr.Textbox(label="Prediction"),
    title="Customer Churn Prediction",
    description=(
        "Enter customer information to estimate the "
        "probability of churn using a trained logistic "
        "regression model. This application supports "
        "customer retention decisions."
    )
)


# Step 3: Launch the application
if __name__ == "__main__":
    demo.launch()
