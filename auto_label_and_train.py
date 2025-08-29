import pandas as pd
import numpy as np
import pickle
import json
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from tensorflow import keras
from tensorflow.keras import layers

# Load features
df = pd.read_csv("pose_features.csv")

# Only feature columns (f1..f9)
feature_cols = [f"f{i}" for i in range(1, 10)]
X = df[feature_cols].values

# Scale features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Save scaler with pickle
with open("scaler.pkl", "wb") as f:
    pickle.dump(scaler, f)

# Auto-label with KMeans
K = 12
kmeans = KMeans(n_clusters=K, random_state=42, n_init=10)
labels = kmeans.fit_predict(X_scaled)
df["cluster"] = labels

# Save kmeans model
with open("kmeans.pkl", "wb") as f:
    pickle.dump(kmeans, f)

# Save label map (cluster -> pose name)
label_map = {i: f"Pose_{i}" for i in range(K)}
with open("label_map.json", "w") as f:
    json.dump(label_map, f, indent=2)

df.to_csv("pose_features_labeled.csv", index=False)
print("✅ Saved pose_features_labeled.csv")
print("✅ Saved scaler.pkl, kmeans.pkl, label_map.json")

# Train classifier
y = labels
num_classes = len(np.unique(y))

model = keras.Sequential([
    layers.Input(shape=(X_scaled.shape[1],)),
    layers.Dense(64, activation="relu"),
    layers.Dropout(0.3),
    layers.Dense(64, activation="relu"),
    layers.Dense(num_classes, activation="softmax")
])

model.compile(optimizer="adam",
              loss="sparse_categorical_crossentropy",
              metrics=["accuracy"])

history = model.fit(
    X_scaled, y,
    validation_split=0.2,
    epochs=100,
    batch_size=32,
    verbose=1
)

# Save model in new format
model.save("pose_classifier.keras")
print("✅ Saved pose_classifier.keras")
