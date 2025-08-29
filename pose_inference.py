# pose_inference.py
import numpy as np
import pandas as pd
from tensorflow.keras.models import load_model

# =====================
# File paths
# =====================
MODEL_FILE = "pose_classifier_model.h5"       # your saved model
LABELS_FILE = "pose_labels.npy"               # your saved labels
NEW_CSV_FILE = r"C:\Users\Hindu\surya_nam\surya namaskar.v1i.coco\csv_output\test.csv"


# =====================
# Load model and labels
# =====================
model = load_model(MODEL_FILE)
labels = np.load(LABELS_FILE, allow_pickle=True)  # <-- allow_pickle=True for string labels

# =====================
# Load new data
# =====================
df = pd.read_csv(NEW_CSV_FILE)
df.columns = df.columns.str.strip()  # remove extra spaces

# Features used for prediction
FEATURE_COLUMNS = ['bbox_x', 'bbox_y', 'bbox_width', 'bbox_height']  # update if needed

X_new = df[FEATURE_COLUMNS].values.astype("float32")

# =====================
# Predict
# =====================
pred_probs = model.predict(X_new)
pred_indices = np.argmax(pred_probs, axis=1)
pred_labels = labels[pred_indices]

# =====================
# Add predictions to DataFrame
# =====================
df['predicted_pose'] = pred_labels

# =====================
# Save predictions
# =====================
OUTPUT_FILE = "predictions.csv"
df.to_csv(OUTPUT_FILE, index=False)
print(f"Predictions saved to {OUTPUT_FILE}")

# =====================
# Optional: print predictions
# =====================
for i, pose in enumerate(pred_labels):
    print(f"Row {i}: Predicted Pose = {pose}")
