import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import urllib.request
import os 
import math
import csv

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

cap = cv2.VideoCapture(0)

# Only the letters that need work - recaptured in this specific order
LETTERS = ["B", "E", "K", "R", "S", "T", "U", "V", "W", "F"]
letter_index = 0
current_letter = LETTERS[letter_index]

CSV_PATH = "sign_data.csv"
file_exists = os.path.exists(CSV_PATH)
csv_file = open(CSV_PATH, "a", newline="")
csv_writer = csv.writer(csv_file)
if not file_exists:
    header = [f"{axis}{i}" for i in range(21) for axis in ("x", "y", "z")] + ["label"]
    csv_writer.writerow(header)

# Tracks how many NEW samples captured this session (old data already deleted)
counts = {letter: 0 for letter in LETTERS}

if file_exists:
    with open(CSV_PATH, "r", newline="") as f:
        reader = csv.reader(f)
        next(reader, None)
        for row in reader:
            if row:
                label = row[-1]
                if label in counts:
                    counts[label] += 1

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

    cv2.putText(frame, f"Letter: {current_letter} (NEW capture) Count: {counts[current_letter]}",
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
    cv2.putText(frame, f"{letter_index + 1}/{len(LETTERS)} in fixup list",
                (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 200, 0), 2)
    cv2.imshow("Hand", frame)

    key = cv2.waitKey(1) & 0xFF

    if key == ord("q"):
        break
    elif key == ord("n"):
        letter_index = (letter_index + 1) % len(LETTERS)
        current_letter = LETTERS[letter_index]
    elif key == ord(" "):
        if current_hand is not None:
            row = normalize_landmarks(current_hand) + [current_letter]
            csv_writer.writerow(row)
            counts[current_letter] += 1
        else:
            print("No hand detected, capture skipped.")

cap.release()
cv2.destroyAllWindows()
csv_file.close()


