import cv2
import mediapipe as mp
import numpy as np
import pickle
import time

# -------------------
# Config
# -------------------
MODEL_FILE = "pose_classifier.pkl"
SCALER_FILE = "scaler.pkl"
ENCODER_FILE = "label_encoder.pkl"

POSE_SEQUENCE = [
    "pranamasana",
    "hasta utthanasana",
    "padahastasana",
    "ashwa sanchalanasana",
    "kumbhakasana",
    "ashtanga namaskara",
    "bhujangasana",
    "adho mukh svanasana",
    "ashwa sanchalanasana",
    "padahastasana",
    "hasta utthanasana",
    "pranamasana"
]

POSE_HOLD_TIME = 3  # seconds hold for each pose

# -------------------
# Load Model + Utils
# -------------------
with open(MODEL_FILE, "rb") as f:
    clf = pickle.load(f)

with open(SCALER_FILE, "rb") as f:
    scaler = pickle.load(f)

with open(ENCODER_FILE, "rb") as f:
    encoder = pickle.load(f)

# -------------------
# Mediapipe
# -------------------
mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils
pose = mp_pose.Pose(min_detection_confidence=0.6, min_tracking_confidence=0.6)

# -------------------
# Helper: Calculate Angle
# -------------------
def calculate_angle(a, b, c):
    a = np.array(a); b = np.array(b); c = np.array(c)
    radians = np.arctan2(c[1]-b[1], c[0]-b[0]) - np.arctan2(a[1]-b[1], a[0]-b[0])
    angle = np.abs(radians*180.0/np.pi)
    if angle > 180:
        angle = 360 - angle
    return angle

# -------------------
# Pose Corrections (sample rules)
# -------------------
POSE_CORRECTIONS = {
    "hasta utthanasana": {
        "elbow_angle": (170, 190, "Keep arms straight"),
    },
    "padahastasana": {
        "hip_angle": (60, 100, "Bend forward more"),
    },
    "ashwa sanchalanasana": {
        "front_knee": (80, 100, "Bend front knee to ~90°"),
    },
    "kumbhakasana": {
        "elbow_angle": (160, 190, "Keep arms straight"),
        "body_line": (160, 180, "Keep body straight"),
    },
    "bhujangasana": {
        "back_angle": (90, 120, "Lift chest higher"),
    },
    "adho mukh svanasana": {
        "hip_angle": (70, 110, "Push hips up, form inverted V"),
    },
}

# -------------------
# Realtime Classification with Correction
# -------------------
cap = cv2.VideoCapture(0)

current_index = 0
pose_start_time = None

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = pose.process(rgb)

    if results.pose_landmarks:
        keypoints = []
        for lm in results.pose_landmarks.landmark:
            keypoints.extend([lm.x, lm.y, lm.z, lm.visibility])

        X_input = scaler.transform([keypoints])
        pred = clf.predict(X_input)
        pred_label = encoder.inverse_transform(pred)[0]

        expected_pose = POSE_SEQUENCE[current_index]
        correct = pred_label == expected_pose

        # Timer logic
        if correct:
            if pose_start_time is None:
                pose_start_time = time.time()
            elapsed = time.time() - pose_start_time

            if elapsed >= POSE_HOLD_TIME:
                if current_index < len(POSE_SEQUENCE) - 1:
                    current_index += 1
                    pose_start_time = None
                else:
                    expected_pose = "✅ Completed"
                    break
        else:
            pose_start_time = None  # reset timer if wrong

        # --- Correction Feedback ---
        feedback = []
        if correct and expected_pose in POSE_CORRECTIONS:
            lm = results.pose_landmarks.landmark
            h, w, _ = frame.shape

            def get_point(lm_idx):
                return [lm[lm_idx].x * w, lm[lm_idx].y * h]

            for check, (low, high, message) in POSE_CORRECTIONS[expected_pose].items():
                angle = None
                if check == "elbow_angle":
                    angle = calculate_angle(get_point(mp_pose.PoseLandmark.LEFT_SHOULDER.value),
                                            get_point(mp_pose.PoseLandmark.LEFT_ELBOW.value),
                                            get_point(mp_pose.PoseLandmark.LEFT_WRIST.value))
                elif check == "front_knee":
                    angle = calculate_angle(get_point(mp_pose.PoseLandmark.LEFT_HIP.value),
                                            get_point(mp_pose.PoseLandmark.LEFT_KNEE.value),
                                            get_point(mp_pose.PoseLandmark.LEFT_ANKLE.value))
                elif check == "hip_angle":
                    angle = calculate_angle(get_point(mp_pose.PoseLandmark.LEFT_SHOULDER.value),
                                            get_point(mp_pose.PoseLandmark.LEFT_HIP.value),
                                            get_point(mp_pose.PoseLandmark.LEFT_ANKLE.value))
                elif check == "back_angle":
                    angle = calculate_angle(get_point(mp_pose.PoseLandmark.LEFT_HIP.value),
                                            get_point(mp_pose.PoseLandmark.LEFT_SHOULDER.value),
                                            get_point(mp_pose.PoseLandmark.LEFT_WRIST.value))
                elif check == "body_line":
                    angle = calculate_angle(get_point(mp_pose.PoseLandmark.LEFT_SHOULDER.value),
                                            get_point(mp_pose.PoseLandmark.LEFT_HIP.value),
                                            get_point(mp_pose.PoseLandmark.LEFT_ANKLE.value))

                if angle is not None and not (low <= angle <= high):
                    feedback.append(message)

        # --- Draw landmarks ---
        mp_drawing.draw_landmarks(frame, results.pose_landmarks, mp_pose.POSE_CONNECTIONS)

        # --- Display Info ---
        cv2.putText(frame, f"Detected: {pred_label}", (30, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
        cv2.putText(frame, f"Expected: {expected_pose}", (30, 90),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0) if correct else (0, 0, 255), 2)

        if correct and pose_start_time is not None:
            remaining = max(0, int(POSE_HOLD_TIME - (time.time() - pose_start_time)))
            cv2.putText(frame, f"Hold for: {remaining}s", (30, 130),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 255), 2)

        if feedback:
            for i, msg in enumerate(feedback):
                cv2.putText(frame, msg, (30, 200 + i*30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        elif correct:
            cv2.putText(frame, "✔ Good Alignment", (30, 200),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 200, 0), 2)

    cv2.imshow("Surya Namaskar Pose Detection & Correction", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
