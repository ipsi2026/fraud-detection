#  Fraud Detection System (End-to-End ML + API Project)

##  Project Overview
This project is an end-to-end **credit card fraud detection system** built using Machine Learning and deployed as a REST API using FastAPI.  
It predicts whether a transaction is **Fraudulent or Legitimate** in real time.

The system handles **highly imbalanced data**, optimizes fraud recall, and exposes predictions via an API and a simple frontend UI.

---

##  Problem Statement
Credit card fraud is rare but costly.  
Traditional accuracy-based models fail because fraud cases represent less than **0.2%** of transactions.

**Goal:**  
Detect fraudulent transactions with **high recall**, even at the cost of some false positives.

## Dataset
The dataset is publicly available at:
https://www.kaggle.com/mlg-ulb/creditcardfraud

##  System Architecture

User / Frontend
↓
FastAPI Backend
↓
Preprocessing (Scaling)
↓
ML Model (Logistic Regression)
↓
Prediction + Logging


##  Project Structure
 
 fraud-detection/
│
├── api/
│ └── app.py # FastAPI application
│
├── model/
│ ├── train.py # Model training & tuning
│ ├── fraud_model.pkl # Saved ML model
│ └── scaler.pkl # Saved scaler
│
├── frontend/
│ └── index.html # Simple UI
│
├── data/
│ └── transactions.csv # Dataset
│
├── logs/
│ └── prediction_logs.csv # Prediction logs
│
└── README.md


---

## Technologies Used
- Python
- Pandas, NumPy
- Scikit-learn
- FastAPI
- Uvicorn
- HTML, JavaScript
- Postman

---

## Machine Learning Details
- Model: **Logistic Regression**
- Class imbalance handled using:
  - `class_weight = "balanced"`
- Evaluation metrics:
  - Precision
  - Recall
  - F1-score
- Custom probability threshold:
  - Default: 0.5
  - Tuned to: **0.7** to reduce false positives

---

## API Endpoints

### Health Check

### Fraud Prediction

**Sample Request:**
```json
{
  "Time": 50000,
  "V1": 0.12,
  "...": 0.0,
  "Amount": 120.50
}
{
  "fraud_probability": 0.02,
  "prediction": "Legit",
  "threshold_used": 0.7
}

