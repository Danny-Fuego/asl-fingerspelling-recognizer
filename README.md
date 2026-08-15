# ASL Fingerspelling Recognizer

A real-time American Sign Language fingerspelling recognizer built with OpenCV and MediaPipe. It identifies all 26 letters of the ASL alphabet from a live webcam feed — the 24 static handshapes (A-Y, excluding J and Z) plus the two motion-based letters, J and Z.

## How it works

Fingerspelling isn't one uniform problem: 24 letters are static handshapes, but J and Z are actually small gestures traced in the air. Rather than force both into a single model, this project uses two purpose-built classifiers running side by side:

- **Static classifier** — MediaPipe Hand Landmarker extracts 21 3D hand landmarks per frame, which are normalized (relative to the wrist, scaled by max distance) and fed into a `RandomForestClassifier` trained on single-frame snapshots. Handles all 24 static letters.
- **Motion classifier** — A separate `RandomForestClassifier` trained on short sequences (a rolling 20-frame window) of wrist/fingertip positions, used to detect the hooking motion of J and the zigzag motion of Z.

At runtime, both models run in parallel on every frame. The static classifier's prediction is shown by default; if the motion classifier becomes confident (above a set threshold) that a J or Z gesture just happened, its prediction briefly overrides the display. This keeps the two systems fully independent — retraining or tweaking one never risks affecting the other.

## Project structure

| File | Purpose |
|---|---|
| `sign_detector.py` | Main live detection script — runs both classifiers together on webcam input |
| `collect_data.py` | Captures static handshape training data (all 26 letters) |
| `recapture_fixup.py` | Recaptures static training data for a specific subset of letters |
| `capture_motion.py` | Captures motion training data for J and Z |
| `delete.py` | Removes specific letters' rows from the static training CSV |
| `training.py` | Trains the static handshape classifier |
| `train_motion.py` | Trains the J/Z motion classifier |
| `sign_data.csv` | Training data for static letters |
| `motion_data.csv` | Training data for J/Z motion sequences |
| `sign_model.pkl` | Trained static classifier |
| `motion_model.pkl` | Trained motion classifier |
| `hand_landmarker.task` | MediaPipe hand landmark model (auto-downloaded on first run if missing) |

## Setup

```bash
pip install -r requirements.txt
```

## Usage

Run the live recognizer:

```bash
python3 sign_detector.py
```

- Show a static handshape to the camera to see it classified in real time.
- Perform the J or Z motion naturally; the prediction will briefly switch to show the detected letter.
- Press `q` to quit.

To recreate or extend the training data:

```bash
python3 collect_data.py       # capture static letters from scratch
python3 capture_motion.py     # capture J/Z motion sequences
python3 training.py           # retrain the static classifier
python3 train_motion.py       # retrain the motion classifier
```

## Tech stack

- **OpenCV** — webcam capture and display
- **MediaPipe (Hand Landmarker)** — hand landmark detection
- **scikit-learn** — RandomForest classifiers for both static and motion recognition
- **joblib** — model persistence

## Notes

- The static classifier was iteratively improved by identifying commonly confused letters (B/E/K/R/S/T/U/V/W/F) and retraining specifically on those, rather than the whole alphabet.
- The motion classifier uses a confidence threshold and a short display hold so a brief high-confidence detection is visible on screen rather than flickering past in a single frame.