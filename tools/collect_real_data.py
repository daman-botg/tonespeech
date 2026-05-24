"""
ToneSpeech — Real ASL Landmark Data Collector

Interactive webcam tool that guides you through recording each of the 16 signs.
Captures real MediaPipe hand landmarks at 30fps and extracts engineered features.

Usage:
    python tools/collect_real_data.py
    python tools/collect_real_data.py --signs hello good stop   # specific signs only
    python tools/collect_real_data.py --rounds 5                # 5 rounds per sign
    python tools/collect_real_data.py --append                  # add to existing data

Each sign: hold the sign steady for 3 seconds while landmarks are captured.
Multiple rounds per sign ensure natural variation (different angles, distances).

Output:
    data/real_landmarks.csv    — raw 63-dim landmarks + label
    data/real_features.csv     — engineered 49-dim features + label
"""

import argparse
import csv
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

# Add parent to path for imports
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import mediapipe as mp

from pipeline.feature_extractor import extract_features, FEATURE_DIM

# ─── Config ──────────────────────────────────────────────────────────────────

DATA_DIR = Path(__file__).parent.parent / "data"
LANDMARKS_CSV = DATA_DIR / "real_landmarks.csv"
FEATURES_CSV = DATA_DIR / "real_features.csv"

DEFAULT_SIGNS = [
    "hello", "please", "me", "you",
    "help", "need", "stop", "food",
    "good", "sick", "love",
    "water", "home",
    "more", "now", "no",
]

SIGN_INSTRUCTIONS = {
    "hello":   "OPEN HAND — all 5 fingers spread wide, palm facing camera",
    "please":  "4 FINGERS — index+middle+ring+pinky extended, thumb curled in",
    "me":      "POINT — only index finger extended, pointing up",
    "you":     "L-SHAPE — thumb + index extended, others curled (like an L)",
    "help":    "PEACE SIGN — index + middle extended (V shape), others curled",
    "need":    "HORNS — index + pinky extended, thumb curled, others curled",
    "stop":    "CLOSED FIST — all fingers curled into a fist",
    "food":    "THREE — thumb + index + middle extended, ring + pinky curled",
    "good":    "THUMBS UP — only thumb extended upward, fist closed",
    "sick":    "MIDDLE FINGER — only middle finger extended (yes, really)",
    "love":    "I LOVE YOU — thumb + index + pinky extended (ILY sign)",
    "water":   "W-SHAPE — index + middle + ring extended, thumb + pinky curled",
    "home":    "THUMB + RING — only thumb and ring finger extended",
    "more":    "PINKY ONLY — only pinky finger extended",
    "now":     "Y-SHAPE — thumb + pinky extended (shaka/hang loose)",
    "no":      "THREE SPREAD — index + middle + pinky extended, ring curled, no thumb",
}

CAPTURE_SECONDS = 3.0      # seconds to hold each sign
COUNTDOWN_SECONDS = 2.0    # countdown before capture starts
DEFAULT_ROUNDS = 3          # repetitions per sign
MIN_DETECTION_CONF = 0.7
MIN_TRACKING_CONF = 0.5


# ─── MediaPipe setup ────────────────────────────────────────────────────────

def _setup_mediapipe():
    """Initialize MediaPipe Hands."""
    mp_hands = mp.solutions.hands
    hands = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        min_detection_confidence=MIN_DETECTION_CONF,
        min_tracking_confidence=MIN_TRACKING_CONF,
    )
    mp_drawing = mp.solutions.drawing_utils
    mp_styles = mp.solutions.drawing_styles
    return hands, mp_hands, mp_drawing, mp_styles


# ─── Feature extraction from MediaPipe result ───────────────────────────────

def _extract_from_result(result, mp_hands) -> tuple:
    """Extract raw landmarks (63,) and engineered features (FEATURE_DIM,) from MediaPipe result."""
    if not result.multi_hand_world_landmarks:
        return None, None

    world_landmarks = result.multi_hand_world_landmarks[0]
    coords = np.array(
        [[lm.x, lm.y, lm.z] for lm in world_landmarks.landmark],
        dtype=np.float32,
    )

    # Raw: wrist-centered, scale-normalized, flattened
    raw = coords.copy()
    raw -= raw[0]  # center on wrist
    max_val = np.max(np.abs(raw))
    if max_val > 0:
        raw /= max_val
    raw_flat = raw.flatten()  # (63,)

    # Engineered features
    feats = extract_features(coords)  # (FEATURE_DIM,)

    return raw_flat, feats


# ─── Draw overlay on frame ───────────────────────────────────────────────────

def _draw_overlay(frame, sign_name, instruction, state, progress=0.0,
                  countdown=0, samples=0, hand_detected=False):
    """Draw collection UI overlay on the camera frame."""
    h, w = frame.shape[:2]

    # Semi-transparent background bar at top
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 100), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)

    # Sign name
    cv2.putText(frame, f"Sign: {sign_name.upper()}", (15, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

    # Instruction
    cv2.putText(frame, instruction, (15, 58),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)

    # State
    if state == "waiting":
        cv2.putText(frame, "Press SPACE to start recording", (15, 88),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (100, 200, 255), 1)
    elif state == "countdown":
        cv2.putText(frame, f"Get ready... {countdown}", (15, 88),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    elif state == "recording":
        # Progress bar
        bar_w = w - 30
        cv2.rectangle(frame, (15, 78), (15 + bar_w, 95), (50, 50, 50), -1)
        fill_w = int(bar_w * progress)
        cv2.rectangle(frame, (15, 78), (15 + fill_w, 95), (0, 200, 0), -1)
        cv2.putText(frame, f"RECORDING — {samples} samples", (15 + bar_w // 3, 92),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)

    # Hand detection indicator
    color = (0, 255, 0) if hand_detected else (0, 0, 255)
    label = "Hand: YES" if hand_detected else "Hand: NO"
    cv2.putText(frame, label, (w - 140, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)

    # Bottom bar with controls
    overlay2 = frame.copy()
    cv2.rectangle(overlay2, (0, h - 35), (w, h), (0, 0, 0), -1)
    cv2.addWeighted(overlay2, 0.7, frame, 0.3, 0, frame)
    cv2.putText(frame, "SPACE=record  S=skip  Q=quit", (15, h - 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, (150, 150, 150), 1)


# ─── Main collection loop ───────────────────────────────────────────────────

def collect(signs: list, rounds: int, append: bool):
    """Run the interactive data collection."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    hands, mp_hands, mp_drawing, mp_styles = _setup_mediapipe()

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("ERROR: Cannot open webcam.")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    # Prepare CSV writers
    mode = "a" if append else "w"
    landmarks_file = open(LANDMARKS_CSV, mode, newline="")
    features_file = open(FEATURES_CSV, mode, newline="")
    lm_writer = csv.writer(landmarks_file)
    ft_writer = csv.writer(features_file)

    if not append or not LANDMARKS_CSV.exists() or LANDMARKS_CSV.stat().st_size == 0:
        lm_writer.writerow([f"lm_{i}" for i in range(63)] + ["label"])
        ft_writer.writerow([f"feat_{i}" for i in range(FEATURE_DIM)] + ["label"])

    total_samples = 0
    sign_queue = []
    for r in range(rounds):
        for s in signs:
            sign_queue.append((s, r + 1))

    print(f"\n{'=' * 55}")
    print(f"  ToneSpeech — Real ASL Data Collector")
    print(f"{'=' * 55}")
    print(f"\n  Signs to record: {len(signs)}")
    print(f"  Rounds per sign: {rounds}")
    print(f"  Total recordings: {len(sign_queue)}")
    print(f"  Hold time per recording: {CAPTURE_SECONDS}s")
    print(f"\n  Controls:")
    print(f"    SPACE = start recording this sign")
    print(f"    S     = skip this sign")
    print(f"    Q     = quit and save")
    print(f"\n{'=' * 55}\n")

    idx = 0
    while idx < len(sign_queue):
        sign_name, round_num = sign_queue[idx]
        instruction = SIGN_INSTRUCTIONS.get(sign_name, f"Show the '{sign_name}' sign")

        state = "waiting"
        countdown_start = 0
        record_start = 0
        sign_samples = 0

        print(f"  [{idx+1}/{len(sign_queue)}] {sign_name.upper()} (round {round_num}) — {instruction}")

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.flip(frame, 1)  # Mirror for natural interaction
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            rgb.flags.writeable = False
            result = hands.process(rgb)
            rgb.flags.writeable = True

            hand_detected = result.multi_hand_landmarks is not None

            # Draw hand skeleton
            if hand_detected:
                mp_drawing.draw_landmarks(
                    frame,
                    result.multi_hand_landmarks[0],
                    mp_hands.HAND_CONNECTIONS,
                    mp_styles.get_default_hand_landmarks_style(),
                    mp_styles.get_default_hand_connections_style(),
                )

            now = time.time()

            if state == "waiting":
                _draw_overlay(frame, f"{sign_name} (R{round_num})", instruction,
                              "waiting", hand_detected=hand_detected)

            elif state == "countdown":
                elapsed = now - countdown_start
                remaining = max(0, int(COUNTDOWN_SECONDS - elapsed) + 1)
                _draw_overlay(frame, f"{sign_name} (R{round_num})", instruction,
                              "countdown", countdown=remaining, hand_detected=hand_detected)
                if elapsed >= COUNTDOWN_SECONDS:
                    state = "recording"
                    record_start = now
                    sign_samples = 0

            elif state == "recording":
                elapsed = now - record_start
                progress = min(1.0, elapsed / CAPTURE_SECONDS)
                _draw_overlay(frame, f"{sign_name} (R{round_num})", instruction,
                              "recording", progress=progress, samples=sign_samples,
                              hand_detected=hand_detected)

                # Capture landmarks
                if hand_detected:
                    raw_flat, feats = _extract_from_result(result, mp_hands)
                    if raw_flat is not None and feats is not None:
                        lm_writer.writerow(list(raw_flat) + [sign_name])
                        ft_writer.writerow(list(feats) + [sign_name])
                        sign_samples += 1
                        total_samples += 1

                if elapsed >= CAPTURE_SECONDS:
                    print(f"    ✓ Captured {sign_samples} samples")
                    idx += 1
                    break

            cv2.imshow("ToneSpeech — Data Collector", frame)
            key = cv2.waitKey(1) & 0xFF

            if key == ord('q') or key == 27:
                print(f"\n  Quit early. Saved {total_samples} samples total.")
                idx = len(sign_queue)  # exit outer loop
                break
            elif key == ord('s'):
                print(f"    ⏭ Skipped")
                idx += 1
                break
            elif key == ord(' ') and state == "waiting":
                state = "countdown"
                countdown_start = time.time()

    # Cleanup
    landmarks_file.close()
    features_file.close()
    cap.release()
    cv2.destroyAllWindows()
    hands.close()

    print(f"\n{'=' * 55}")
    print(f"  Collection complete!")
    print(f"  Total samples: {total_samples}")
    print(f"  Landmarks:     {LANDMARKS_CSV}")
    print(f"  Features:      {FEATURES_CSV}")
    print(f"\n  Next step: python tools/train_improved.py")
    print(f"{'=' * 55}\n")


# ─── CLI ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="ToneSpeech — Collect real ASL landmark data")
    parser.add_argument("--signs", nargs="+", default=None,
                        help="Specific signs to record (default: all 16)")
    parser.add_argument("--rounds", type=int, default=DEFAULT_ROUNDS,
                        help=f"Rounds per sign (default: {DEFAULT_ROUNDS})")
    parser.add_argument("--append", action="store_true",
                        help="Append to existing data files instead of overwriting")
    args = parser.parse_args()

    signs = args.signs if args.signs else DEFAULT_SIGNS

    # Validate sign names
    invalid = [s for s in signs if s not in SIGN_INSTRUCTIONS]
    if invalid:
        print(f"Unknown signs: {invalid}")
        print(f"Valid signs: {list(SIGN_INSTRUCTIONS.keys())}")
        return

    collect(signs, args.rounds, args.append)


if __name__ == "__main__":
    main()
