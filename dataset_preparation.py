import pandas as pd
import cv2
import mediapipe as mp
import os

mp_pose = mp.solutions.pose

def extract_keypoints(image_path):
    with mp_pose.Pose(static_image_mode=True) as pose:
        image = cv2.imread(image_path)
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        results = pose.process(image_rgb)
        if results.pose_landmarks:
            return [coord for lm in results.pose_landmarks.landmark for coord in (lm.x, lm.y)]
    return None

def process_folder(folder_path, label):
    data = []
    for img_file in os.listdir(folder_path):
        if img_file.lower().endswith(('.jpg', '.png')):
            keypoints = extract_keypoints(os.path.join(folder_path, img_file))
            if keypoints:
                data.append(keypoints + [label])
    return data

# Paths for train dataset
train_dir = r"C:\Users\Hindu\surya_dataset\surya namaskar.v1i.coco\train"

# Each subfolder should be named as the step (e.g., step1, step2, ...)
all_data = []
for step_folder in os.listdir(train_dir):
    step_path = os.path.join(train_dir, step_folder)
    if os.path.isdir(step_path):
        all_data.extend(process_folder(step_path, step_folder))

df = pd.DataFrame(all_data)
df.to_csv("pose_train_data.csv", index=False)
print(f"✅ Saved pose data: {df.shape}")
