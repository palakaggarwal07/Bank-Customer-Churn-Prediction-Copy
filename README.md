
# Bank Customer Churn Prediction

## Project Overview
This project uses machine learning to predict whether a bank customer is likely to leave the bank. It analyzes customer information and behavior to identify potential churn risks and support better customer retention strategies.

## Objectives
-Analyze customer data and identify churn patterns.
-Perform data cleaning and feature engineering.
-Train and compare multiple machine learning models.
-Identify important factors influencing customer churn.
-Develop an interactive Streamlit dashboard for churn prediction.

## Technologies Used
-Python
-Pandas and NumPy
-Matplotlib and Seaborn
-Scikit-learn
-SHAP
-Streamlit
-Jupyter Notebook

## Machine Learning Models
The following models were trained and evaluated:
1. Logistic Regression
2. Decision Tree
3. Random Forest
4. Gradient Boosting

Random Forest was selected based on its balanced F1-score and overall performance.

## Model Performance

| Model | Accuracy | F1-Score | ROC-AUC |
|---|---:|---:|---:|
| Logistic Regression | 70.95% | 49.43% | 77.59% |
| Decision Tree | 76.00% | 56.83% | 83.37% |
| Random Forest | 81.80% | 61.92% | 86.54% |
| Gradient Boosting | 86.85% | 59.60% | 86.81% |

## Key Findings
-Customer age was the most influential feature in the Random Forest model.
-Number of products also played an important role in churn prediction.
-SHAP and feature importance analysis were used to understand model behavior.
-A Streamlit dashboard was developed to make predictions interactively.

## Project Structure

```text
Bank-Customer-Churn-Prediction/
│
├── data/
├── models/
├── notebooks/
├── documentation/
├── app.py
├── requirements.txt
├── README.md
└── .gitignore
```

## How to Run the Project

1. Clone the repository:

   `git clone YOUR_GITHUB_REPOSITORY_URL`

2. Open the project folder.

3. Install the required packages:

   `pip install -r requirements.txt`

4. Run the Streamlit application:

   `streamlit run app.py`

## Dashboard Features
-Customer churn prediction
-Churn probability visualization
-Feature importance analysis
-What-if customer risk simulation

## Limitations
The prediction threshold was explored using the test-set probabilities. This can introduce evaluation bias; future work should select the threshold using a separate validation set.

## Conclusion
This project demonstrates how machine learning can help identify customers at risk of leaving a bank. The dashboard provides an interactive way to explore customer information and generate churn predictions.

---
**Project Type:** Machine Learning | Data Analytics  
**Application:** Bank Customer Churn Prediction
