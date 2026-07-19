# Loan Repayment Prediction

## Overview

This project develops an interpretable and fairness-aware machine learning framework for loan repayment prediction using the Lending Club and UCI Credit Card datasets.

The framework combines predictive modelling, explainable AI, fairness assessment, demographic sensitivity analysis, and survival analysis to improve transparency and trust in credit risk assessment.

---

## Research Objectives

- Identify key predictive features influencing repayment.
- Assess fairness across demographic groups.
- Predict borrower repayment probability.
- Explain predictions using SHAP.
- Estimate repayment timelines using the Cox Proportional Hazards model.
- Analyse the sensitivity of predictions to demographic changes.

---

## Repository Structure

\`\`\`
loan-repayment-prediction/
├── analysis/
├── datasets/
│   ├── lending_club/
│   └── uci_credit_card/
├── images/
├── manuscript/
├── models/
└── research/
    ├── fairness/
    ├── predictive_features/
    ├── repayment_prediction/
    ├── repayment_drivers/
    ├── repayment_timeline/
    └── sensitivity_analysis/
\`\`\`

---

## Datasets

- Lending Club Loan Dataset
- UCI Credit Card Default Dataset

---

## Methods

### Predictive Models
- XGBoost
- Logistic Regression
- Random Forest

### Explainability
- SHAP (SHapley Additive exPlanations)

### Fairness Assessment
- ROC Curves
- Calibration Curves

### Survival Analysis
- Cox Proportional Hazards Model

### Sensitivity Analysis
- Counterfactual demographic analysis

---

## Technologies

- Python
- Pandas
- NumPy
- Scikit-learn
- XGBoost
- SHAP
- Lifelines
- Matplotlib
- Joblib

---

## Results

The project investigates:

- Key predictive features
- Fairness across demographic groups
- Repayment probability prediction
- Repayment timeline estimation
- Demographic sensitivity

Figures used in the manuscript are available in the \`images/\` directory.

---

## Manuscript

The complete research paper is available in:

\`\`\`
manuscript/loan_repayment_prediction.pdf
\`\`\`

---

## Author

Chirag Dahal
