import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import pickle

CSV_PATH = "motion_data.csv"
MODEL_PATH = "motion_model.pkl"

# Load the data
df = pd.read_csv(CSV_PATH)

print(f"Loaded {len(df)} samples")
print(df["label"].value_counts())

# Split features (everything except the last column) from labels (the last column)
X = df.drop("label", axis=1)
y = df["label"]

# Split into train/test sets so we can check accuracy on unseen data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Train the model
model = RandomForestClassifier(n_estimators=200, random_state=42)
model.fit(X_train, y_train)

# Evaluate
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"\nTest accuracy: {accuracy:.4f}")

print("\nConfusion matrix:")
print(confusion_matrix(y_test, y_pred, labels=model.classes_))
print("Labels order:", model.classes_)

print("\nClassification report:")
print(classification_report(y_test, y_pred))

# Save the trained model
with open(MODEL_PATH, "wb") as f:
    pickle.dump(model, f)

print(f"\nModel saved to {MODEL_PATH}")
