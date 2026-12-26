import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import os

# Page configuration
st.set_page_config(
    page_title="Bank Customer Churn Prediction",
    page_icon="🏦",
    layout="wide"
)

# Load trained model
model = joblib.load("models/random_forest_churn.pkl")
threshold = joblib.load("models/churn_threshold.pkl")

# Dashboard heading
st.title("🏦 Bank Customer Churn Prediction Dashboard")

st.markdown("""
### Predictive Modeling and Risk Scoring

This dashboard uses a trained Machine Learning model to estimate
the likelihood of a bank customer leaving the bank.

It helps identify potential churn risks and supports
data-driven customer retention strategies.
""")

st.divider()

# Project overview
st.subheader("Project Overview")

col1, col2, col3 = st.columns(3)

col1.metric("Dataset Size", "10,000 Customers")
col2.metric("Selected Model", "Random Forest")
col3.metric("Risk Threshold", f"{threshold:.0%}")

st.divider()

st.header("🔍 Customer Churn Risk Calculator")

st.write("Enter customer details to estimate their churn risk.")

col1, col2, col3 = st.columns(3)

with col1:
    credit_score = st.number_input("Credit Score", 300, 900, 650)
    geography = st.selectbox("Geography", ["France", "Germany", "Spain"])
    gender = st.selectbox("Gender", ["Male", "Female"])
    age = st.number_input("Age", 18, 100, 35)

with col2:
    tenure = st.number_input("Tenure (Years)", 0, 10, 5)
    balance = st.number_input("Account Balance", min_value=0.0, value=50000.0)
    products = st.selectbox("Number of Products", [1, 2, 3, 4])
    has_card = st.selectbox("Has Credit Card?", [1, 0])

with col3:
    active_member = st.selectbox("Is Active Member?", [1, 0])
    salary = st.number_input(
        "Estimated Salary",
        min_value=0.0,
        value=50000.0
    )

st.caption("The model will calculate the four engineered features automatically.")

st.divider()

if st.button("Predict Customer Churn", type="primary"):

    # Calculate engineered features
    balance_salary_ratio = balance / (salary + 1)
    product_density = products / (tenure + 1)
    engagement_product = active_member * products
    age_tenure_interaction = age * tenure

    # Prepare customer data
    customer_data = pd.DataFrame([{
        "CreditScore": credit_score,
        "Geography": geography,
        "Gender": gender,
        "Age": age,
        "Tenure": tenure,
        "Balance": balance,
        "NumOfProducts": products,
        "HasCrCard": has_card,
        "IsActiveMember": active_member,
        "EstimatedSalary": salary,
        "BalanceSalaryRatio": balance_salary_ratio,
        "ProductDensity": product_density,
        "EngagementProduct": engagement_product,
        "AgeTenureInteraction": age_tenure_interaction
    }])

    # Predict churn probability
    churn_probability = model.predict_proba(customer_data)[0][1]

    # Display results
    st.subheader("Prediction Results")

    col1, col2 = st.columns(2)

    col1.metric(
        "Estimated Churn Probability",
        f"{churn_probability:.2%}"
    )

    if churn_probability >= threshold:
        col2.error("High Churn Risk")
        st.warning(
            "This customer may be at higher risk of leaving the bank. "
            "Consider reviewing their engagement and retention needs."
        )
    else:
        col2.success("Below Selected Risk Threshold")
        st.info(
            "This customer's estimated churn probability is below "
            "the selected model threshold."
        )

        st.divider()

st.header("📊 Customer Churn Probability Distribution")

# Load saved test probabilities
test_probabilities = joblib.load("models/test_probabilities.pkl")

# Create histogram
fig, ax = plt.subplots(figsize=(10, 5))

ax.hist(
    test_probabilities,
    bins=20,
    edgecolor="black"
)

ax.set_title("Distribution of Predicted Churn Probabilities")
ax.set_xlabel("Churn Probability")
ax.set_ylabel("Number of Customers")

st.pyplot(fig)

plt.close(fig)

st.divider()

st.header("📈 Important Factors Affecting Customer Churn")

# Load feature importance data
importance_data = pd.read_csv("models/feature_importance.csv")

# Display top 10 features
top_features = importance_data.sort_values(
    by="Importance",
    ascending=False
).head(10)

# Create chart
fig, ax = plt.subplots(figsize=(10, 6))

ax.barh(
    top_features["Feature"],
    top_features["Importance"]
)

ax.set_title("Top 10 Churn Prediction Features")
ax.set_xlabel("Feature Importance")
ax.set_ylabel("Features")

ax.invert_yaxis()

st.pyplot(fig)

plt.close(fig)

# Display feature importance table
st.subheader("Feature Importance Details")
st.dataframe(top_features, use_container_width=True)

st.divider()

st.header("🔄 Customer Churn What-If Simulator")

st.write(
    "Change customer details below to understand how different "
    "situations affect the estimated churn probability."
)

col1, col2, col3 = st.columns(3)

with col1:
    scenario_age = st.slider(
        "Customer Age",
        18, 100, int(age)
    )

    scenario_balance = st.number_input(
        "Scenario Balance",
        min_value=0.0,
        value=float(balance),
        key="scenario_balance"
    )

with col2:
    scenario_products = st.selectbox(
        "Number of Products",
        [1, 2, 3, 4],
        index=products - 1,
        key="scenario_products"
    )

    scenario_active = st.selectbox(
        "Active Member",
        [1, 0],
        index=0 if active_member == 1 else 1,
        key="scenario_active"
    )

with col3:
    scenario_tenure = st.slider(
        "Tenure",
        0, 10, int(tenure)
    )

if st.button("Calculate What-If Scenario"):

    scenario_data = pd.DataFrame([{
        "CreditScore": credit_score,
        "Geography": geography,
        "Gender": gender,
        "Age": scenario_age,
        "Tenure": scenario_tenure,
        "Balance": scenario_balance,
        "NumOfProducts": scenario_products,
        "HasCrCard": has_card,
        "IsActiveMember": scenario_active,
        "EstimatedSalary": salary,
        "BalanceSalaryRatio": scenario_balance / (salary + 1),
        "ProductDensity": scenario_products / (scenario_tenure + 1),
        "EngagementProduct": scenario_active * scenario_products,
        "AgeTenureInteraction": scenario_age * scenario_tenure
    }])

    scenario_probability = model.predict_proba(
        scenario_data
    )[0][1]

    st.subheader("What-If Prediction")

    st.metric(
        "Scenario Churn Probability",
        f"{scenario_probability:.2%}"
    )

    st.write(
        f"Selected model threshold: {threshold:.0%}"
    )

    if scenario_probability >= threshold:
        st.warning("This scenario is above the selected churn risk threshold.")
    else:
        st.success("This scenario is below the selected churn risk threshold.")