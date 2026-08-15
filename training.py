import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import joblib

df = pd.read_csv("sign_data.csv")

# print("Total samples:", len(df))
# print("\nSamples per letter:")
# print(df["label"].value_counts().sort_index())

X = df.drop(columns=["label"])
y = df["label"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# print("\nTraining samples:",  len(X_train))
# print("Test samples:", len(X_test))

model = RandomForestClassifier(n_estimators=100, random_state=42)

model.fit(X_train, y_train)

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

print(f"\nTest accuracy: {accuracy:.2%}")
print("\nClassification report:")
print(classification_report(y_test, y_pred))

joblib.dump(model, "sign_model.pkl")
print("\nModel saved to sign_model.pkl")