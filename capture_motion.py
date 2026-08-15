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

LETTERS = ["J", "Z"]
letter_index = 0
current_letter = LETTERS[letter_index]

WINDOW_SIZE = 20 # frames per gesture sample

# Which landmarks to track: wrist, thumb tip, index tip, pinky tip
# (indices 0, 4, 8, 20 in MediaPipe's 21-point hand model)
TRACKED_POINTS = [0, 4, 8, 20]

CSV_PATH = "motion_data.csv"
file_exists = os.path.exists(CSV_PATH)
csv_file = open(CSV_PATH, "a", newline="")
csv_writer = csv.writer(csv_file)

if not file_exists:
    header = []
    for frame_num in range (WINDOW_SIZE):
        for point in TRACKED_POINTS:
            for axis in ("x", "y", "z"):
                header.append(f"f{frame_num}_p{point}_{axis}")
    header.append("label")
    csv_writer.writerow(header)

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

def get_tracked_coords(hand_landmarks):
    wrist = hand_landmarks[0]
    coords = []
    for point in TRACKED_POINTS:
        lm = hand_landmarks[point]
        coords.extend([lm.x - wrist.x, lm.y - wrist.y, lm.z - wrist.z])
    return coords

recording = False
recorded_frames = []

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


    # If we're mid-recording, grab this frame's data
    if recording:
        if current_hand is not None:
            recorded_frames.append(get_tracked_coords(current_hand))

        else:
            recorded_frames.append([0.0] * (len(TRACKED_POINTS) * 3))

        cv2.putText(frame, f"RECORDING {len(recorded_frames)}/{WINDOW_SIZE}", (10, 90),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

        if len(recorded_frames) >= WINDOW_SIZE:
            row = []
            for frame_coords in recorded_frames:
                row.extend(frame_coords)
            row.append(current_letter)
            csv_writer.writerow(row)
            counts[current_letter] += 1

            recording = False
            recorded_frames = []

    cv2.putText(frame, f"Letter: {current_letter} Count: {counts[current_letter]}",
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
    cv2.putText(frame, "SPACE = record gesture | N = next letter | Q = quit",
                 (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 200, 0), 2)
    cv2.imshow("Hand", frame)

    key = cv2.waitKey(1) & 0xFF

    if key == ord("q"):
        break
    elif key == ord("n"):
        letter_index = (letter_index + 1) % len(LETTERS)
        current_letter = LETTERS[letter_index]
    elif key == ord(" ") and not recording:
        recording = True
        recorded_frames = []

cap.release()
cv2.destroyAllWindows()
csv_file.close()