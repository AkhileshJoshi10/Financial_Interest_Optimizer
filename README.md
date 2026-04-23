# Loan Rate of Interest Optimization

## Predictive Modelling for Loan Default and Interest Rate Optimization

## Project Overview

This project leverages **Machine Learning** to predict borrower default probability and dynamically optimize loan interest rates based on individual risk profiles. By replacing static, one-size-fits-all rate structures with data-driven, risk-adjusted pricing, financial institutions can:

- Reduce Non-Performing Assets (NPAs)
- Improve ROI
- Lend more responsibly

The system is deployed as an **interactive Streamlit dashboard** for real-time prediction and visualization.

---

## Live Demo

Run the app locally using the instructions below. No external hosting required.

---

## Repository Structure

```
├── app.py
├── Interest_rate_Optimization.ipynb
├── xgb_model.json
├── training_columns.pkl
├── model_metrics.json
├── infographic.html
├── .gitignore
└── README.md
```

---

## Setup & Installation

### 1. Clone the repository

```bash
git clone https://github.com/AkhileshJoshi10/Financial_Interest_Optimizer.git
```

### 2. Install dependencies

```bash
pip install streamlit xgboost scikit-learn pandas numpy plotly
```

### 3. Run the Streamlit dashboard

```bash
streamlit run app.py
```

> **Note:** Make sure `xgb_model.json`, `training_columns.pkl`, and `model_metrics.json` are in the **same directory** as `app.py`.

---

## Dashboard Features

The Streamlit app has three pages:

| Page | Description |
|------|-------------|
| **Home** | Project overview and key features |
| **Model Performance** | Accuracy, ROC-AUC, and full classification report with gradient heatmap |
| **Prediction Demo** | Enter borrower details for real-time predictions |

### Prediction Demo outputs:
- Real-time default risk classification (**High Risk / Low Risk**)
- Default probability score
- Interactive **Interest Rate vs. Default Probability** chart
- **Maximum Safe Rate** recommendation for the borrower

---

## ML Pipeline

```
Data Collection
      ↓
Preprocessing & Cleaning
      ↓
EDA
      ↓
Feature Engineering
      ↓
Train/Test Split
      ↓
Model Training (Logistic Regression + XGBoost)
      ↓
Evaluation
      ↓
Interest Rate Optimization
      ↓
Streamlit Dashboard Deployment
```
