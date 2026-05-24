"""
ToneSpeech — Improved ASL Classifier Training Pipeline

Trains on real webcam data (from collect_real_data.py) with engineered features.
Benchmarks multiple models and picks the best one.

Can also augment with synthetic data for signs with too few real samples.

Usage:
    python tools/train_improved.py                    # Train on real data
    python tools/train_improved.py --augment          # Add synthetic augmentation
    python tools/train_improved.py --min-samples 50   # Min samples per sign

Output:
    models/asl_classifier.pkl   — best model (bundled with label encoder)
    models/asl_labels.json      — label list
    Training report with per-sign F1 scores
"""

import argparse
import csv
import json
import os
import pickle
import sys
import warnings
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.pipeline import Pipeline

warnings.filterwarnings("ignore", category=UserWarning)

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from pipeline.feature_extractor import extract_features, FEATURE_DIM

# ─── Paths ───────────────────────────────────────────────────────────────────

DATA_DIR = Path(__file__).parent.parent / "data"
MODEL_DIR = Path(__file__).parent.parent / "models"
FEATURES_CSV = DATA_DIR / "real_features.csv"
LANDMARKS_CSV = DATA_DIR / "real_landmarks.csv"
MODEL_PATH = MODEL_DIR / "asl_classifier.pkl"
LABELS_PATH = MODEL_DIR / "asl_labels.json"

MIN_SAMPLES_DEFAULT = 30  # Minimum real samples per sign before training


# ─── Synthetic augmentation ──────────────────────────────────────────────────

def _generate_synthetic_features(
    real_samples: np.ndarray,
    n_synthetic: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """
    Generate synthetic samples by adding controlled noise to real samples.
    This is MUCH better than generating from scratch because it preserves
    the real distribution of MediaPipe landmarks.

    Strategy:
      - Pick a random real sample
      - Add Gaussian noise (small for angles, larger for distances)
      - Clip to valid range
    """
    synthetic = []
    for _ in range(n_synthetic):
        # Pick a random real sample as template
        template = real_samples[rng.integers(0, len(real_samples))].copy()

        # Add small noise (features are already normalized ~[0,1])
        noise_level = rng.uniform(0.01, 0.05)
        noise = rng.normal(0, noise_level, template.shape).astype(np.float32)
        augmented = template + noise

        # Clip to reasonable range
        augmented = np.clip(augmented, -1.0, 2.0)
        synthetic.append(augmented)

    return np.array(synthetic, dtype=np.float32)


def _generate_from_landmarks(
    landmarks_csv: Path,
    sign_name: str,
    n_samples: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """
    Generate augmented features from real landmark data.
    Applies random rotation, scale, and jitter to real landmarks,
    then extracts features — much more realistic than pure synthetic.
    """
    # Load raw landmarks for this sign
    raw_landmarks = []
    if landmarks_csv.exists():
        with open(landmarks_csv, "r") as f:
            reader = csv.reader(f)
            header = next(reader)
            for row in reader:
                if row[-1] == sign_name:
                    coords = np.array([float(v) for v in row[:-1]], dtype=np.float32)
                    raw_landmarks.append(coords.reshape(21, 3))

    if not raw_landmarks:
        return np.array([], dtype=np.float32).reshape(0, FEATURE_DIM)

    augmented_features = []
    for _ in range(n_samples):
        # Pick a random real landmark set
        lm = raw_landmarks[rng.integers(0, len(raw_landmarks))].copy()

        # Random rotation (small)
        angles = rng.uniform(-15, 15, 3) * np.pi / 180
        cx, cy, cz = np.cos(angles)
        sx, sy, sz = np.sin(angles)
        Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
        Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
        Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
        R = Rz @ Ry @ Rx
        wrist = lm[0].copy()
        lm = (lm - wrist) @ R.T + wrist

        # Random scale
        lm *= rng.uniform(0.85, 1.15)

        # Random jitter
        lm += rng.normal(0, 0.003, lm.shape).astype(np.float32)

        # Extract features
        try:
            feats = extract_features(lm)
            augmented_features.append(feats)
        except Exception:
            continue

    if augmented_features:
        return np.array(augmented_features, dtype=np.float32)
    return np.array([], dtype=np.float32).reshape(0, FEATURE_DIM)


# ─── Data loading ────────────────────────────────────────────────────────────

def load_feature_data(csv_path: Path) -> Tuple[np.ndarray, np.ndarray]:
    """Load features + labels from CSV."""
    X, y = [], []
    with open(csv_path, "r") as f:
        reader = csv.reader(f)
        header = next(reader)  # skip header
        for row in reader:
            features = [float(v) for v in row[:-1]]
            label = row[-1]
            X.append(features)
            y.append(label)
    return np.array(X, dtype=np.float32), np.array(y)


# ─── Model definitions ──────────────────────────────────────────────────────

def _get_models() -> Dict[str, Pipeline]:
    """Define candidate models to benchmark."""
    return {
        "RandomForest": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", RandomForestClassifier(
                n_estimators=500,
                max_depth=30,
                min_samples_leaf=2,
                class_weight="balanced",
                random_state=42,
                n_jobs=-1,
            )),
        ]),
        "MLP": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", MLPClassifier(
                hidden_layer_sizes=(128, 64, 32),
                activation="relu",
                max_iter=500,
                early_stopping=True,
                validation_fraction=0.15,
                random_state=42,
            )),
        ]),
        "GradientBoosting": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", GradientBoostingClassifier(
                n_estimators=300,
                max_depth=6,
                learning_rate=0.1,
                min_samples_leaf=3,
                random_state=42,
            )),
        ]),
    }


# ─── Training ───────────────────────────────────────────────────────────────

def train(augment: bool, min_samples: int):
    """Full training pipeline."""
    print(f"\n{'=' * 60}")
    print(f"  ToneSpeech — Improved ASL Classifier Training")
    print(f"{'=' * 60}\n")

    # ── Load data ────────────────────────────────────────────────────────
    if not FEATURES_CSV.exists():
        print("  ERROR: No training data found!")
        print(f"  Run: python tools/collect_real_data.py")
        print(f"  Expected: {FEATURES_CSV}")
        return

    X, y = load_feature_data(FEATURES_CSV)
    print(f"  Loaded {len(X)} real samples, {len(set(y))} classes")

    # Per-sign counts
    signs = sorted(set(y))
    sign_counts = {s: int(np.sum(y == s)) for s in signs}
    for s, c in sorted(sign_counts.items()):
        status = "✓" if c >= min_samples else "⚠ LOW"
        print(f"    {s:12s} — {c:4d} samples  {status}")

    # ── Augmentation ─────────────────────────────────────────────────────
    if augment:
        rng = np.random.default_rng(42)
        target_per_sign = max(min_samples * 3, max(sign_counts.values()))
        print(f"\n  Augmenting to {target_per_sign} samples per sign...")

        X_aug_list, y_aug_list = [X], [y]
        for sign in signs:
            current = sign_counts[sign]
            if current < target_per_sign:
                needed = target_per_sign - current
                sign_mask = y == sign
                sign_X = X[sign_mask]

                if len(sign_X) > 0:
                    # Method 1: noise-augmented features
                    synth_feats = _generate_synthetic_features(sign_X, needed // 2, rng)
                    if len(synth_feats) > 0:
                        X_aug_list.append(synth_feats)
                        y_aug_list.append(np.full(len(synth_feats), sign))

                    # Method 2: rotation-augmented from raw landmarks
                    lm_feats = _generate_from_landmarks(
                        LANDMARKS_CSV, sign, needed - len(synth_feats), rng
                    )
                    if len(lm_feats) > 0:
                        X_aug_list.append(lm_feats)
                        y_aug_list.append(np.full(len(lm_feats), sign))

                    added = (len(synth_feats) if len(synth_feats) > 0 else 0) + \
                            (len(lm_feats) if len(lm_feats) > 0 else 0)
                    print(f"    {sign:12s} — +{added} augmented → {current + added} total")

        X = np.concatenate(X_aug_list, axis=0)
        y = np.concatenate(y_aug_list, axis=0)
        print(f"\n  Total after augmentation: {len(X)} samples")

    # ── Encode labels ────────────────────────────────────────────────────
    le = LabelEncoder()
    y_encoded = le.fit_transform(y)
    signs = list(le.classes_)
    print(f"\n  Classes: {signs}")

    # ── Benchmark models ─────────────────────────────────────────────────
    print(f"\n  Benchmarking models (5-fold cross-validation)...")
    models = _get_models()
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    best_name = None
    best_score = 0.0
    best_model = None

    for name, pipeline in models.items():
        try:
            scores = cross_val_score(
                pipeline, X, y_encoded, cv=cv,
                scoring="f1_macro", n_jobs=-1,
            )
            mean_f1 = scores.mean()
            std_f1 = scores.std()
            marker = ""
            if mean_f1 > best_score:
                best_score = mean_f1
                best_name = name
                best_model = pipeline
                marker = " ← BEST"
            print(f"    {name:20s}  F1={mean_f1:.3f} ±{std_f1:.3f}{marker}")
        except Exception as exc:
            print(f"    {name:20s}  FAILED: {exc}")

    if best_model is None:
        print("\n  ERROR: All models failed to train!")
        return

    # ── Train final model on all data ────────────────────────────────────
    print(f"\n  Training final {best_name} on all {len(X)} samples...")
    best_model.fit(X, y_encoded)

    # ── Per-sign F1 report ───────────────────────────────────────────────
    y_pred = best_model.predict(X)  # train set (for per-sign report)
    report = classification_report(
        y_encoded, y_pred,
        target_names=signs,
        output_dict=True,
    )

    print(f"\n  Per-sign performance (training set):")
    print(f"  {'Sign':12s}  {'Precision':>9s}  {'Recall':>6s}  {'F1':>5s}  {'Samples':>7s}")
    print(f"  {'─' * 50}")

    low_signs = []
    for sign in signs:
        r = report[sign]
        f1 = r["f1-score"]
        marker = "  ⚠" if f1 < 0.90 else ""
        print(f"  {sign:12s}  {r['precision']:9.2%}  {r['recall']:6.2%}  {f1:5.2%}  {int(r['support']):7d}{marker}")
        if f1 < 0.90:
            low_signs.append(sign)

    overall_f1 = f1_score(y_encoded, y_pred, average="macro")
    print(f"\n  Overall macro F1: {overall_f1:.2%}")

    if low_signs:
        print(f"\n  Signs with <90% F1 (collect more data for these):")
        for s in low_signs:
            print(f"    → {s}")
        print(f"    Fix: python tools/collect_real_data.py --signs {' '.join(low_signs)} --rounds 5 --append")

    # ── Cross-validation F1 (honest estimate) ────────────────────────────
    print(f"\n  Cross-validated F1 (honest estimate): {best_score:.2%}")

    # ── Save ─────────────────────────────────────────────────────────────
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    with open(MODEL_PATH, "wb") as f:
        pickle.dump({"model": best_model, "label_encoder": le, "feature_type": "engineered"}, f)
    with open(LABELS_PATH, "w") as f:
        json.dump(signs, f, indent=2)

    print(f"\n  Saved: {MODEL_PATH}")
    print(f"  Saved: {LABELS_PATH}")
    print(f"\n  Model type: {best_name}")
    print(f"  Feature dim: {FEATURE_DIM}")
    print(f"  Feature type: engineered (angles, distances, ratios)")
    print(f"\n  ToneSpeech will auto-detect the new classifier on next launch.")
    print(f"{'=' * 60}\n")


# ─── CLI ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="ToneSpeech — Train improved ASL classifier")
    parser.add_argument("--augment", action="store_true",
                        help="Augment with synthetic data for underrepresented signs")
    parser.add_argument("--min-samples", type=int, default=MIN_SAMPLES_DEFAULT,
                        help=f"Min samples per sign (default: {MIN_SAMPLES_DEFAULT})")
    args = parser.parse_args()

    train(augment=args.augment, min_samples=args.min_samples)


if __name__ == "__main__":
    main()
