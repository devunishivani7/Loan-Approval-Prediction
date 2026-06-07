# Loan Approval Prediction using Machine Learning

## Overview

This project predicts whether a loan application will be approved based on an applicant's demographic and financial information. Machine Learning models are used to analyze various factors and classify loan applications as approved or rejected.

## Dataset

The project uses the Loan Prediction dataset containing applicant details and loan approval status.

### Dataset Statistics

* Total Records: 614
* Features: 13
* Target Variable: Loan_Status

## Project Workflow

### Data Preprocessing

* Handled missing values using mode and median imputation.
* Removed the `Loan_ID` column.
* Encoded categorical variables using One-Hot Encoding.
* Scaled numerical features using StandardScaler.

### Machine Learning Models

* Logistic Regression
* Random Forest Classifier

## Model Performance

### Logistic Regression

| Metric   | Score  |
| -------- | ------ |
| Accuracy | 78.86% |

### Random Forest Classifier

| Metric   | Score  |
| -------- | ------ |
| Accuracy | 77.24% |

Logistic Regression achieved the highest accuracy on this dataset.

## Top Features Influencing Loan Approval

1. Credit_History
2. ApplicantIncome
3. LoanAmount
4. CoapplicantIncome
5. Loan_Amount_Term
6. Property_Area_Semiurban
7. Married_Yes
8. Property_Area_Urban
9. Education_Not Graduate
10. Gender_Male

## Key Insights

* Credit History is the most important factor influencing loan approval.
* Higher applicant income increases the likelihood of approval.
* Loan amount and co-applicant income significantly impact approval decisions.
* Financial factors have a greater influence than demographic factors.

## Technologies Used

* Python
* Pandas
* NumPy
* Scikit-Learn

## Project Structure

```text
Loan-Approval-Prediction/
│
├── loan_approval_prediction.py
├── README.md
├── requirements.txt
└── train_u6lujuX_CVtuZ9i.csv
```

## Future Improvements

* Hyperparameter Tuning
* Cross Validation
* ROC-AUC Analysis
* Model Deployment using Streamlit

## Conclusion

This project demonstrates an end-to-end Machine Learning workflow involving data cleaning, preprocessing, feature engineering, model training, evaluation, and feature importance analysis for loan approval prediction.
