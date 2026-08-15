import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import urllib.request
import os
import numpy as np
import math
import joblib
from collections import deque
import time

model_path = "hand_landmarker.task"
if not os.path.exists(model_path):
    print("Downloading hand landmarker model...")
    urllib.request.urlretrieve("https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task", model_path)
    print("Done!")

base_options = python.BaseOptions(model_asset_path=model_path)

options = vision.HandLandmarkerOptions(
    base_options=base_options,
    num_hands=1,
    min_hand_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

detector = vision.HandLandmarker.create_from_options(options)

static_model = joblib.load("sign_model.pkl")

motion_model = joblib.load("motion_model.pkl")
WINDOW_SIZE = 20
TRACKED_POINTS = [0, 4, 8, 20] # must match capture_motion.py exactly
MOTION_CONFIDENCE_THRESHOLD = 0.85

# Rolling buffer of the last WINDOW_SIZE frames' tracked coords
motion_buffer = deque(maxlen=WINDOW_SIZE)

hold_until = 0
held_letter = None
HOLD_SECONDS = 1.5

def normalize_landmarks(hand_landmarks):
    wrist = hand_landmarks[0]
    coords = []
    for lm in hand_landmarks:
        coords.append((lm.x - wrist.x, lm.y - wrist.y, lm.z - wrist.z))

    max_dist = max(math.sqrt(x**2 + y**2 + z**2) for x, y, z in coords)
    if max_dist == 0:
        max_dist = 1e-6
    
    normalized = []
    for x, y, z in coords:
        normalized.extend([x / max_dist, y / max_dist, z / max_dist])

    return normalized

def get_tracked_coords(hand_landmarks):
    wrist = hand_landmarks[0]
    coords = []
    for point in TRACKED_POINTS:
        lm = hand_landmarks[point]
        coords.extend([lm.x - wrist.x, lm.y - wrist.y, lm.z - wrist.z])
    return coords

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    results = detector.detect(mp_image)

    current_hand = None

    if results.hand_landmarks:
        for hand in results.hand_landmarks:
            current_hand = hand
            h, w, _ = frame.shape

            CONNECTIONS = mp.tasks.vision.HandLandmarksConnections.HAND_CONNECTIONS
            for connection in CONNECTIONS:
                start = connection.start
                end = connection.end
                x1, y1 = int(hand[start].x * w), int(hand[start].y * h)
                x2, y2 = int(hand[end].x * w), int(hand[end].y * h)
                cv2.line(frame, (x1, y1), (x2, y2), (255, 255, 255), 2)

            for landmark in hand:
                cx, cy = int(landmark.x * w), int(landmark.y * h)
                cv2.circle(frame, (cx, cy), 5, (0, 255, 0), -1)

    # ----- Static prediction (unchanged behavior) ---
    predicted_letter = ""
    if current_hand is not None:
        features = normalize_landmarks(current_hand)
        predicted_letter = static_model.predict([features])[0]

    # ----- Motion tracking (always runs, fills the rolling buffer) ---
    if current_hand is not None:
        motion_buffer.append(get_tracked_coords(current_hand))
    else:
        motion_buffer.append([0.0] * (len(TRACKED_POINTS) * 3))

    final_letter = predicted_letter
    motion_label = None
    motion_confidence = 0.0

    # Only attempt a motion prediction once the buffer is full
    if len(motion_buffer) == WINDOW_SIZE:
        flat_sequence = []
        for frame_coords in motion_buffer:
            flat_sequence.extend(frame_coords)

        probs = motion_model.predict_proba([flat_sequence])[0]
        # print("classes:", motion_model.classes_)
        # print("raw probs:", probs)
        best_idx = np.argmax(probs)
        motion_label = motion_model.classes_[best_idx]
        motion_confidence = probs[best_idx]

        if motion_confidence >= MOTION_CONFIDENCE_THRESHOLD:
            held_letter = motion_label
            hold_until = time.time() + HOLD_SECONDS

    if time.time() < hold_until:
        final_letter = held_letter

    cv2.putText(frame, f"Prediction: {final_letter}", (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 0, 0), 2)

    if motion_label is not None:
        cv2.putText(frame, f"(motion: {motion_label} {motion_confidence:.2f})",
                    (10, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 255), 2)

    cv2.imshow("Sign Detector", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()