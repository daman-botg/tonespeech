"""
ToneSpeech — ASL Classifier Trainer

Trains a scikit-learn classifier on the landmark data collected by collect_data.py.
Outputs models/asl_classifier.pkl and models/asl_labels.json.

Usage:
    python tools/train_classifier.py

Options:
    --model mlp        Use MLP neural network (default)
    --model rf         Use RandomForest
    --data PATH        Path to training CSV (default: data/asl_training_data.csv)
"""

import argparse
import json
import os
import pickle
import sys

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import LabelEncoder

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

DEFAULT_DATA = os.path.join(os.path.dirname(__file__), "..", "data", "asl_training_data.csv")
MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "models")
MODEL_PATH = os.path.join(MODEL_DIR, "asl_classifier.pkl")
LABELS_PATH = os.path.join(MODEL_DIR, "asl_labels.json")


def load_data(csv_path: str):
    """Load landmark CSV into features (X) and labels (y)."""
    import csv
    X, y = [], []
    with open(csv_path, "r") as f:
        reader = csv.reader(f)
        header = next(reader)
        for row in reader:
            features = [float(v) for v in row[:-1]]
            label = row[-1]
            X.append(features)
            y.append(label)
    return np.array(X, dtype=np.float32), np.array(y)


def train(data_path: str, model_type: str = "mlp"):
    print("\n" + "=" * 60)
    print("  ToneSpeech — ASL Classifier Trainer")
    print("=" * 60)

    if not os.path.exists(data_path):
        print(f"\n  Error: Training data not found at {data_path}")
        print("  Run 'python tools/collect_data.py' first to collect data.")
        return

    X, y_raw = load_data(data_path)
    print(f"\n  Loaded {len(X)} samples, {len(set(y_raw))} classes")

    # Encode labels
    le = LabelEncoder()
    y = le.fit_transform(y_raw)
    labels = list(le.classes_)
    print(f"  Classes: {', '.join(labels)}")

    # Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"  Train: {len(X_train)} | Test: {len(X_test)}")

    # Train
    if model_type == "rf":
        print("\n  Training RandomForest classifier...")
        clf = RandomForestClassifier(
            n_estimators=200,
            max_depth=20,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1,
        )
    else:
        print("\n  Training MLP classifier...")
        clf = MLPClassifier(
            hidden_layer_sizes=(128, 64),
            activation="relu",
            max_iter=500,
            random_state=42,
            early_stopping=True,
            validation_fraction=0.15,
        )

    clf.fit(X_train, y_train)

    # Evaluate
    y_pred = clf.predict(X_test)
    accuracy = (y_pred == y_test).mean()
    print(f"\n  Test accuracy: {accuracy:.1%}")
    print(f"\n{classification_report(y_test, y_pred, target_names=labels)}")

    # Cross-validation
    cv_scores = cross_val_score(clf, X, y, cv=5, scoring="accuracy")
    print(f"  Cross-validation: {cv_scores.mean():.1%} (+/- {cv_scores.std() * 2:.1%})")

    # Save
    os.makedirs(MODEL_DIR, exist_ok=True)

    with open(MODEL_PATH, "wb") as f:
        pickle.dump(clf, f)
    print(f"\n  Model saved to {MODEL_PATH}")

    with open(LABELS_PATH, "w") as f:
        json.dump(labels, f, indent=2)
    print(f"  Labels saved to {LABELS_PATH}")

    print("\n  Done! The classifier is ready for ToneSpeech.")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train ASL classifier")
    parser.add_argument("--model", choices=["mlp", "rf"], default="mlp")
    parser.add_argument("--data", default=DEFAULT_DATA)
    args = parser.parse_args()
    train(args.data, args.model)
