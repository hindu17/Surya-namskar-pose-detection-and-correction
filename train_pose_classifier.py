import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
import pickle

# -------------------
# Config
# -------------------
CSV_FILE = "pose_features.csv"
MODEL_FILE = "pose_classifier.pkl"
SCALER_FILE = "scaler.pkl"
ENCODER_FILE = "label_encoder.pkl"

# -------------------
# Load Data
# -------------------
df = pd.read_csv(CSV_FILE)

X = df.drop("label", axis=1).values
y = df["label"].values

# Encode labels
encoder = LabelEncoder()
y_encoded = encoder.fit_transform(y)

# Scale features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y_encoded, test_size=0.2, random_state=42
)

# Train classifier
clf = RandomForestClassifier(n_estimators=200, random_state=42)
clf.fit(X_train, y_train)

acc = clf.score(X_test, y_test)
print(f"✅ Model trained. Test Accuracy: {acc:.2f}")

# Save everything
with open(MODEL_FILE, "wb") as f:
    pickle.dump(clf, f)

with open(SCALER_FILE, "wb") as f:
    pickle.dump(scaler, f)

with open(ENCODER_FILE, "wb") as f:
    pickle.dump(encoder, f)

print(f"🎉 Model saved: {MODEL_FILE}, {SCALER_FILE}, {ENCODER_FILE}")
