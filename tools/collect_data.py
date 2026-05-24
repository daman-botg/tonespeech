"""
ToneSpeech — ASL Training Data Collector

Records MediaPipe hand landmarks for each sign in the vocabulary.
Run this script, show each sign to the camera, and it saves the
landmark vectors to a CSV file for training.

Usage:
    python tools/collect_data.py

Controls:
    - Press the NUMBER KEY shown next to each sign to start recording
    - Hold the sign steady for ~3 seconds (captures 60+ samples)
    - Press 'n' to skip to next sign
    - Press 'q' to quit and save
    - Press 'r' to redo the current sign

Output:
    data/asl_training_data.csv  — one row per frame, columns: 63 landmarks + label
"""

import csv
import os
import sys
import time

import cv2
import mediapipe as mp
import numpy as np

# Add project root to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

VOCABULARY = [
    "hello", "goodbye", "please", "thank_you", "sorry",
    "me", "you", "friend",
    "help", "want", "need", "like", "stop", "go",
    "good", "bad", "happy", "sad", "sick", "love",
    "water", "food", "home",
    "more", "now", "yes", "no",
]

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
OUTPUT_FILE = os.path.join(OUTPUT_DIR, "asl_training_data.csv")

SAMPLES_PER_SIGN = 80   # ~2.5 seconds at 30fps


def extract_features(hand_landmarks) -> np.ndarray:
    """Extract 63-dim feature vector from MediaPipe hand landmarks."""
    coords = []
    for lm in hand_landmarks.landmark:
        coords.extend([lm.x, lm.y, lm.z])
    features = np.array(coords, dtype=np.float32)

    # Normalize: center on wrist, scale by max absolute value
    wrist = features[:3].copy()
    features = features.reshape(21, 3) - wrist
    scale = np.abs(features).max() + 1e-8
    features = (features / scale).flatten()
    return features


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    mp_hands = mp.solutions.hands
    hands = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        min_detection_confidence=0.7,
        min_tracking_confidence=0.5,
    )

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open camera")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    all_samples = []
    sign_idx = 0

    print("\n" + "=" * 60)
    print("  ToneSpeech — ASL Training Data Collector")
    print("=" * 60)
    print(f"\n  Signs to record: {len(VOCABULARY)}")
    print(f"  Samples per sign: {SAMPLES_PER_SIGN}")
    print("\n  Controls:")
    print("    SPACE  = Start/stop recording current sign")
    print("    n      = Next sign")
    print("    r      = Redo current sign")
    print("    q      = Quit and save")
    print("=" * 60 + "\n")

    recording = False
    current_samples = []
    samples_count = 0

    while cap.isOpened() and sign_idx < len(VOCABULARY):
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = hands.process(rgb)

        # Draw hand landmarks
        sign_name = VOCABULARY[sign_idx]
        hand_detected = False

        if result.multi_hand_landmarks:
            hand_detected = True
            for hlm in result.multi_hand_landmarks:
                mp.solutions.drawing_utils.draw_landmarks(
                    frame, hlm, mp_hands.HAND_CONNECTIONS
                )

                if recording:
                    features = extract_features(hlm)
                    current_samples.append(features)
                    samples_count += 1

        # UI overlay
        color = (0, 255, 0) if recording else (255, 255, 255)
        status = "RECORDING" if recording else "READY"
        if recording and samples_count >= SAMPLES_PER_SIGN:
            recording = False
            all_samples.extend([(s, sign_name) for s in current_samples])
            print(f"  Collected {len(current_samples)} samples for '{sign_name}'")
            current_samples = []
            samples_count = 0
            sign_idx += 1
            if sign_idx < len(VOCABULARY):
                print(f"\n  Next sign: {VOCABULARY[sign_idx].upper()}")

        cv2.rectangle(frame, (0, 0), (640, 80), (0, 0, 0), -1)
        cv2.putText(frame, f"Sign: {sign_name.upper()}", (10, 30),
                     cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
        cv2.putText(frame, f"[{status}] {samples_count}/{SAMPLES_PER_SIGN}  |  Hand: {'YES' if hand_detected else 'NO'}",
                     (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 1)
        cv2.putText(frame, f"Progress: {sign_idx}/{len(VOCABULARY)}  |  SPACE=record  n=next  q=quit",
                     (10, 475), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

        cv2.imshow("ToneSpeech Data Collector", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            if current_samples:
                all_samples.extend([(s, sign_name) for s in current_samples])
            break
        elif key == ord(' '):
            recording = not recording
            if recording:
                current_samples = []
                samples_count = 0
                print(f"  Recording '{sign_name}'...")
        elif key == ord('n'):
            if current_samples:
                all_samples.extend([(s, sign_name) for s in current_samples])
                print(f"  Saved {len(current_samples)} samples for '{sign_name}'")
            current_samples = []
            samples_count = 0
            recording = False
            sign_idx += 1
            if sign_idx < len(VOCABULARY):
                print(f"\n  Next sign: {VOCABULARY[sign_idx].upper()}")
        elif key == ord('r'):
            current_samples = []
            samples_count = 0
            recording = False
            print(f"  Redo '{sign_name}'")

    cap.release()
    cv2.destroyAllWindows()
    hands.close()

    # Save to CSV
    if all_samples:
        with open(OUTPUT_FILE, "w", newline="") as f:
            writer = csv.writer(f)
            header = [f"lm_{i}" for i in range(63)] + ["label"]
            writer.writerow(header)
            for features, label in all_samples:
                writer.writerow(list(features) + [label])

        print(f"\n  Saved {len(all_samples)} total samples to {OUTPUT_FILE}")
        print(f"  Now run: python tools/train_classifier.py")
    else:
        print("\n  No samples collected.")


if __name__ == "__main__":
    main()
