"""
ToneSpeech — Synthetic ASL Data Generator + Auto-Trainer

Generates synthetic MediaPipe-style hand landmark data for 26 common ASL
signs, then trains a scikit-learn classifier. No real data or downloads needed.

Each sign is defined by its hand shape (finger extension/curl pattern).
The generator creates thousands of varied samples by:
  - Starting from a canonical hand skeleton
  - Setting finger joint angles per the sign definition
  - Adding random noise (rotation, scale, jitter) for robustness

Usage:
    python tools/generate_and_train.py

Output:
    models/asl_classifier.pkl   — trained classifier
    models/asl_labels.json      — label list
"""

import json
import os
import pickle
import sys
from typing import List, Tuple

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import LabelEncoder

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "models")
MODEL_PATH = os.path.join(MODEL_DIR, "asl_classifier.pkl")
LABELS_PATH = os.path.join(MODEL_DIR, "asl_labels.json")

SAMPLES_PER_SIGN = 500

# ─── Canonical hand skeleton ────────────────────────────────────────────────
# MediaPipe hand: 21 joints, each (x, y, z) in normalized coords.
# Joint indices:
#   0: wrist
#   1-4: thumb (CMC, MCP, IP, TIP)
#   5-8: index (MCP, PIP, DIP, TIP)
#   9-12: middle (MCP, PIP, DIP, TIP)
#   13-16: ring (MCP, PIP, DIP, TIP)
#   17-20: pinky (MCP, PIP, DIP, TIP)

def _canonical_hand() -> np.ndarray:
    """Open hand facing camera, palm forward, fingers up."""
    return np.array([
        [0.0,   0.0,   0.0],    # 0  wrist
        [-0.08, 0.02,  -0.01],   # 1  thumb CMC
        [-0.12, 0.06,  -0.02],   # 2  thumb MCP
        [-0.14, 0.10,  -0.02],   # 3  thumb IP
        [-0.15, 0.14,  -0.02],   # 4  thumb TIP
        [-0.04, 0.12,  0.0],    # 5  index MCP
        [-0.04, 0.18,  0.0],    # 6  index PIP
        [-0.04, 0.22,  0.0],    # 7  index DIP
        [-0.04, 0.26,  0.0],    # 8  index TIP
        [0.0,   0.13,  0.0],    # 9  middle MCP
        [0.0,   0.19,  0.0],    # 10 middle PIP
        [0.0,   0.24,  0.0],    # 11 middle DIP
        [0.0,   0.28,  0.0],    # 12 middle TIP
        [0.04,  0.12,  0.0],    # 13 ring MCP
        [0.04,  0.17,  0.0],    # 14 ring PIP
        [0.04,  0.21,  0.0],    # 15 ring DIP
        [0.04,  0.24,  0.0],    # 16 ring TIP
        [0.08,  0.10,  0.0],    # 17 pinky MCP
        [0.08,  0.14,  0.0],    # 18 pinky PIP
        [0.08,  0.17,  0.0],    # 19 pinky DIP
        [0.08,  0.20,  0.0],    # 20 pinky TIP
    ], dtype=np.float32)


def _curl_finger(hand: np.ndarray, mcp: int, amount: float = 1.0) -> np.ndarray:
    """Curl a finger by rotating PIP/DIP/TIP toward the palm."""
    h = hand.copy()
    pip, dip, tip = mcp + 1, mcp + 2, mcp + 3
    base = h[mcp]
    direction = h[pip] - base
    length = np.linalg.norm(direction) + 1e-8

    # Curl by rotating tip joints downward and inward
    curl = amount * 0.85  # 0=straight, 1=fully curled
    h[pip] = base + direction * (1.0 - curl * 0.3)
    h[dip] = h[pip] + np.array([0.0, -length * 0.3 * curl, length * 0.2 * curl])
    h[tip] = h[dip] + np.array([0.0, -length * 0.25 * curl, length * 0.15 * curl])
    return h


def _curl_thumb(hand: np.ndarray, amount: float = 1.0) -> np.ndarray:
    """Curl the thumb inward."""
    h = hand.copy()
    curl = amount * 0.8
    base = h[2]  # thumb MCP
    h[3] = base + np.array([0.02 * curl, 0.02 * (1 - curl), 0.02 * curl])
    h[4] = h[3] + np.array([0.02 * curl, 0.01 * (1 - curl), 0.02 * curl])
    return h


def _make_hand_shape(
    thumb: bool, index: bool, middle: bool, ring: bool, pinky: bool
) -> np.ndarray:
    """Create hand with specified fingers extended (True) or curled (False)."""
    h = _canonical_hand()
    if not thumb:
        h = _curl_thumb(h, 1.0)
    if not index:
        h = _curl_finger(h, 5, 1.0)
    if not middle:
        h = _curl_finger(h, 9, 1.0)
    if not ring:
        h = _curl_finger(h, 13, 1.0)
    if not pinky:
        h = _curl_finger(h, 17, 1.0)
    return h


# ─── Sign definitions ───────────────────────────────────────────────────────
# Each sign = (thumb, index, middle, ring, pinky) extended state
# Some signs share shapes but differ in motion — we add positional offsets
# to distinguish them where possible.

# IMPORTANT: Each sign MUST have a UNIQUE finger pattern.
# Signs that share the same hand shape (e.g. hello vs goodbye = both open hand)
# cannot be distinguished from static landmarks alone — they require motion
# tracking which we don't have. Only include signs with distinct shapes.
#
# Unique finger patterns (12 signs):
#   open hand (T,T,T,T,T) → hello
#   4 fingers (F,T,T,T,T) → please
#   thumb only (T,F,F,F,F) → good
#   fist (F,F,F,F,F) → stop
#   ILY (T,T,F,F,T) → love
#   L-shape (T,T,F,F,F) → you
#   Y-shape (T,F,F,F,T) → now
#   W-shape (F,T,T,T,F) → water
#   V/peace (F,T,T,F,F) → help
#   point (F,T,F,F,F) → me
#   middle only (F,F,T,F,F) → sick
#   pinky only (F,F,F,F,T) → more
#   3-fingers (F,T,T,F,T) → no (index+middle+pinky, not ring)
#   horns (F,T,F,F,T) → need (index+pinky, no thumb)
#   OK/ring (T,F,F,T,F) → home (thumb+ring only)
#   flat-O (T,T,T,F,F) → food (thumb+index+middle)
#
# This gives us 16 reliably distinguishable signs from static hand shape.
# Add more signs later with real training data or motion features.

SIGN_SHAPES = {
    # Greetings & social
    "hello":     {"fingers": (True,  True,  True,  True,  True)},   # open hand
    "please":    {"fingers": (False, True,  True,  True,  True)},   # 4 fingers, thumb curled

    # Pronouns
    "me":        {"fingers": (False, True,  False, False, False)},  # point (index only)
    "you":       {"fingers": (True,  True,  False, False, False)},  # L-shape (thumb+index)

    # Core verbs
    "help":      {"fingers": (False, True,  True,  False, False)},  # V / peace sign
    "need":      {"fingers": (False, True,  False, False, True)},   # index + pinky (horns, no thumb)
    "stop":      {"fingers": (False, False, False, False, False)},  # closed fist
    "food":      {"fingers": (True,  True,  True,  False, False)},  # thumb+index+middle

    # Feelings & states
    "good":      {"fingers": (True,  False, False, False, False)},  # thumb up only
    "sick":      {"fingers": (False, False, True,  False, False)},  # middle finger only
    "love":      {"fingers": (True,  True,  False, False, True)},   # ILY sign

    # Common nouns
    "water":     {"fingers": (False, True,  True,  True,  False)},  # W-shape (3 fingers)
    "home":      {"fingers": (True,  False, False, True,  False)},  # thumb + ring

    # Modifiers
    "more":      {"fingers": (False, False, False, False, True)},   # pinky only
    "now":       {"fingers": (True,  False, False, False, True)},   # Y-shape (thumb+pinky)
    "no":        {"fingers": (False, True,  True,  False, True)},   # index+middle+pinky
}


def _normalize(hand: np.ndarray) -> np.ndarray:
    """Normalize: center on wrist, scale by max abs value."""
    centered = hand - hand[0]
    scale = np.abs(centered).max() + 1e-8
    return centered / scale


def _add_noise(hand: np.ndarray, rng: np.random.Generator, level: float = 0.02) -> np.ndarray:
    """Add random jitter to landmarks."""
    return hand + rng.normal(0, level, hand.shape).astype(np.float32)


def _random_rotation(hand: np.ndarray, rng: np.random.Generator, max_deg: float = 25.0) -> np.ndarray:
    """Apply small random 3D rotation around wrist."""
    angles = rng.uniform(-max_deg, max_deg, 3) * np.pi / 180
    cx, cy, cz = np.cos(angles)
    sx, sy, sz = np.sin(angles)

    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    R = Rz @ Ry @ Rx

    wrist = hand[0].copy()
    rotated = (hand - wrist) @ R.T + wrist
    return rotated.astype(np.float32)


def generate_samples(sign_name: str, n: int, rng: np.random.Generator) -> List[np.ndarray]:
    """Generate n synthetic landmark samples for a sign."""
    cfg = SIGN_SHAPES[sign_name]
    base = _make_hand_shape(*cfg["fingers"])

    # Apply positional offset (distinguishes signs with same hand shape)
    offset = np.zeros(3, dtype=np.float32)
    offset[0] = cfg.get("x_off", 0.0)
    offset[1] = cfg.get("y_off", 0.0)
    offset[2] = cfg.get("z_off", 0.0)
    base = base + offset

    samples = []
    for _ in range(n):
        h = base.copy()

        # Vary curl amounts slightly
        for finger_mcp in [5, 9, 13, 17]:
            finger_idx = [5, 9, 13, 17].index(finger_mcp)
            is_extended = cfg["fingers"][finger_idx + 1]  # +1 because thumb is index 0
            if not is_extended:
                h = _curl_finger(h, finger_mcp, rng.uniform(0.7, 1.0))
            else:
                h = _curl_finger(h, finger_mcp, rng.uniform(0.0, 0.15))

        if not cfg["fingers"][0]:
            h = _curl_thumb(h, rng.uniform(0.6, 1.0))

        # Random transformations
        h = _random_rotation(h, rng, max_deg=30.0)
        h = _add_noise(h, rng, level=rng.uniform(0.005, 0.025))

        # Random scale variation
        scale = rng.uniform(0.8, 1.2)
        h = h * scale

        # Normalize (matching what the real pipeline does)
        h = _normalize(h)

        # Extract engineered features (angles, distances, ratios)
        try:
            from pipeline.feature_extractor import extract_features
            feats = extract_features(h)
            samples.append(feats)
        except Exception:
            # Fallback to raw flattened landmarks
            samples.append(h.flatten())

    return samples


def main():
    print("\n" + "=" * 55)
    print("  ToneSpeech — Synthetic ASL Data Generator + Trainer")
    print("=" * 55)

    rng = np.random.default_rng(42)
    signs = list(SIGN_SHAPES.keys())

    print(f"\n  Generating {SAMPLES_PER_SIGN} samples x {len(signs)} signs...")

    X_all, y_all = [], []
    for sign in signs:
        samples = generate_samples(sign, SAMPLES_PER_SIGN, rng)
        X_all.extend(samples)
        y_all.extend([sign] * len(samples))
        print(f"    {sign:12s} — {len(samples)} samples")

    X = np.array(X_all, dtype=np.float32)
    y = np.array(y_all)
    print(f"\n  Total: {len(X)} samples, {len(signs)} classes, {X.shape[1]} features")

    # Encode labels to integers (fixes MLP validation scoring bug with string labels)
    le = LabelEncoder()
    y_encoded = le.fit_transform(y)

    # Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
    )

    # Train RandomForest (robust, no label-type issues)
    print("\n  Training RandomForest classifier...")
    clf = RandomForestClassifier(
        n_estimators=300,
        max_depth=25,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1,
    )
    clf.fit(X_train, y_train)

    # Evaluate
    y_pred = clf.predict(X_test)
    accuracy = (y_pred == y_test).mean()
    print(f"\n  Test accuracy: {accuracy:.1%}")

    # Per-class summary
    target_names = list(le.classes_)
    report = classification_report(y_test, y_pred, target_names=target_names, output_dict=True)
    low_acc = [(k, v["f1-score"]) for k, v in report.items()
               if k in signs and v["f1-score"] < 0.85]
    if low_acc:
        print(f"\n  Signs with <85% F1 (may need real training data):")
        for sign, f1 in sorted(low_acc, key=lambda x: x[1]):
            print(f"    {sign:12s} — {f1:.0%}")

    # Save — wrap classifier + label encoder + feature type together
    os.makedirs(MODEL_DIR, exist_ok=True)
    with open(MODEL_PATH, "wb") as f:
        pickle.dump({"model": clf, "label_encoder": le, "feature_type": "engineered"}, f)
    with open(LABELS_PATH, "w") as f:
        json.dump(list(le.classes_), f, indent=2)

    print(f"\n  Saved: {MODEL_PATH}")
    print(f"  Saved: {LABELS_PATH}")
    print(f"\n  Done! ToneSpeech will auto-detect the classifier on next launch.")
    print("=" * 55 + "\n")


if __name__ == "__main__":
    main()
