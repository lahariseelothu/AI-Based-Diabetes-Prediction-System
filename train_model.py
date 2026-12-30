import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

# Load dataset
data = pd.read_csv("dataset/diabetes_prediction_dataset.csv")

# Encode categorical columns
gender_encoder = LabelEncoder()
smoking_encoder = LabelEncoder()

data["gender"] = gender_encoder.fit_transform(data["gender"])
data["smoking_history"] = smoking_encoder.fit_transform(
    data["smoking_history"]
)

# Separate input and output
X = data.drop("diabetes", axis=1)
y = data["diabetes"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Train model
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# Evaluation
print("\nMODEL PERFORMANCE")
print("-------------------------")

print("Accuracy:", accuracy_score(y_test, y_pred))
print("Precision:", precision_score(y_test, y_pred, zero_division=0))
print("Recall:", recall_score(y_test, y_pred, zero_division=0))
print("F1 Score:", f1_score(y_test, y_pred, zero_division=0))

print("\nClassification Report:")
print(classification_report(y_test, y_pred, zero_division=0))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# Save model and encoders
joblib.dump(model, "diabetes_model.pkl")
joblib.dump(gender_encoder, "gender_encoder.pkl")
joblib.dump(smoking_encoder, "smoking_encoder.pkl")
print("\nModel and encoders saved successfully!")