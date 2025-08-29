import os
import json
import csv
import cv2
import mediapipe as mp

# -------------------
# CONFIG
# -------------------
DATASET_DIR = r"C:\Users\Hindu\surya_dataset\surya namaskar.v1i.coco"
OUTPUT_CSV = "pose_features.csv"

# Pose sequence (8 unique)
POSE_CLASSES = [
    "pranamasana",
    "hasta utthanasana",
    "padahastasana",
    "ashwa sanchalanasana",
    "kumbhakasana",
    "ashtanga namaskara",
    "bhujangasana",
    "adho mukh svanasana"
]

# -------------------
# Mediapipe Pose
# -------------------
mp_pose = mp.solutions.pose
pose = mp_pose.Pose(static_image_mode=True, min_detection_confidence=0.5)

# -------------------
# Helper to extract landmarks
# -------------------
def extract_keypoints(image):
    results = pose.process(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    if not results.pose_landmarks:
        return None
    keypoints = []
    for lm in results.pose_landmarks.landmark:
        keypoints.extend([lm.x, lm.y, lm.z, lm.visibility])
    return keypoints

# -------------------
# Process COCO dataset
# -------------------
def process_coco(split="train"):
    json_path = os.path.join(DATASET_DIR, split, "_annotations.coco.json")
    with open(json_path, "r") as f:
        coco = json.load(f)

    # Map category ID → name
    categories = {cat["id"]: cat["name"] for cat in coco["categories"]}

    samples = []

    for img in coco["images"]:
        img_path = os.path.join(DATASET_DIR, split, img["file_name"])
        if not os.path.exists(img_path):
            print(f"⚠️ Missing image: {img_path}")
            continue

        anns = [a for a in coco["annotations"] if a["image_id"] == img["id"]]
        if not anns:
            continue

        # Take first label (if multiple)
        label = categories[anns[0]["category_id"]]
        if label not in POSE_CLASSES:
            continue

        image = cv2.imread(img_path)
        keypoints = extract_keypoints(image)
        if keypoints is None:
            continue

        samples.append([label] + keypoints)

    return samples

# -------------------
# Main
# -------------------
all_samples = []
for split in ["train", "valid", "test"]:
    samples = process_coco(split)
    print(f"✅ Processed {len(samples)} samples from {split}")
    all_samples.extend(samples)

# Save CSV
header = ["label"] + [f"{i}_{coord}" for i in range(33) for coord in ("x","y","z","v")]
with open(OUTPUT_CSV, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(header)
    writer.writerows(all_samples)

print(f"🎉 Features saved to {OUTPUT_CSV} with {len(all_samples)} samples")
