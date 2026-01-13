import pandas as pd
import numpy as np
import joblib

from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix

# Load data
df = pd.read_csv("../data/transactions.csv")

X = df.drop("Class", axis=1)
y = df["Class"]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Scale Time & Amount
scaler = StandardScaler()
X_train[['Time', 'Amount']] = scaler.fit_transform(
    X_train[['Time', 'Amount']]
)
X_test[['Time', 'Amount']] = scaler.transform(
    X_test[['Time', 'Amount']]
)

# Train Logistic Regression (handle imbalance)
model = LogisticRegression(
    max_iter=1000,
    class_weight='balanced'
)

model.fit(X_train, y_train)

# Predictions
y_pred_default = model.predict(X_test)

# Evaluation
print(" DEFAULT THRESHOLD (0.5)")
print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred_default))

print("\nClassification Report:")
print(classification_report(y_test, y_pred_default))

y_probs = model.predict_proba(X_test)[:, 1]

threshold = 0.7
y_pred_custom = (y_probs >= threshold).astype(int)

print("\n CUSTOM THRESHOLD (0.7) ")
print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred_custom))

print("\nClassification Report:")
print(classification_report(y_test, y_pred_custom))

joblib.dump(model, "fraud_model.pkl")
joblib.dump(scaler, "scaler.pkl")

print("\nModel and scaler saved successfully.")
