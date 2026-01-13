from fastapi import FastAPI
from pydantic import BaseModel
import numpy as np
import csv
import joblib
import os
import joblib
from fastapi.middleware.cors import CORSMiddleware
from datetime import datetime 


BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

model = joblib.load(os.path.join(BASE_DIR, "model", "fraud_model.pkl"))
scaler = joblib.load(os.path.join(BASE_DIR, "model", "scaler.pkl"))

THRESHOLD = 0.7

# FastAPI app
app = FastAPI(
    title="Fraud Detection API",
    description="Predicts whether a transaction is fraudulent",
    version="1.0"
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # allow all for development
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Input schema
class Transaction(BaseModel):
    Time: float
    V1: float
    V2: float
    V3: float
    V4: float
    V5: float
    V6: float
    V7: float
    V8: float
    V9: float
    V10: float
    V11: float
    V12: float
    V13: float
    V14: float
    V15: float
    V16: float
    V17: float
    V18: float
    V19: float
    V20: float
    V21: float
    V22: float
    V23: float
    V24: float
    V25: float
    V26: float
    V27: float
    V28: float
    Amount: float

# Health check
@app.get("/health")
def health():
    return {"status": "API is running"}

# Prediction endpoint
@app.post("/predict")
def predict(transaction: Transaction):
    data = np.array([[ 
        transaction.Time,
        transaction.V1, transaction.V2, transaction.V3, transaction.V4,
        transaction.V5, transaction.V6, transaction.V7, transaction.V8,
        transaction.V9, transaction.V10, transaction.V11, transaction.V12,
        transaction.V13, transaction.V14, transaction.V15, transaction.V16,
        transaction.V17, transaction.V18, transaction.V19, transaction.V20,
        transaction.V21, transaction.V22, transaction.V23, transaction.V24,
        transaction.V25, transaction.V26, transaction.V27, transaction.V28,
        transaction.Amount
    ]])

    # Scale Time & Amount (columns 0 and -1)
    data[:, [0, -1]] = scaler.transform(data[:, [0, -1]])

    # Predict probability
    prob = model.predict_proba(data)[0][1]
    prediction = "Fraud" if prob >= THRESHOLD else "Legit"

    # LOG THE PREDICTION
    log_file = "logs/prediction_logs.csv"

    with open(log_file, mode="a", newline="") as file:
        writer = csv.writer(file)
        writer.writerow([
            datetime.now().isoformat(),
            transaction.Time,
            transaction.Amount,
            round(prob, 4),
            prediction
        ])

    return {
        "fraud_probability": round(prob, 4),
        "prediction": prediction,
        "threshold_used": THRESHOLD
    }
