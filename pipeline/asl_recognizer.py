"""
ToneSpeech — ASL Recognizer Module (v2 — ML-based)

Architecture:
  MediaPipe hand landmarks (21 joints × 3 axes = 63 features)
  → Trained ML classifier (RandomForest or MLP)
  → Word prediction from 26+ sign vocabulary

Recognition modes (tried in order):
  1. ML CLASSIFIER: loads a scikit-learn model from models/asl_classifier.pkl
     Trained on MediaPipe hand landmark features. See collect_data.py to build
     your own training set + train_classifier.py to train.
  2. RULE FALLBACK: geometry-based joint-angle rules for 12 core signs.
     Used when no trained model is available.

Deduplication (solves the "spam" problem):
  When a sign is detected, it is LOCKED. The same sign is ignored until:
    1. A DIFFERENT sign is detected (user changed hand shape)
    2. The hand DISAPPEARS for ASL_RELEASE_SECONDS (user dropped hand)
    3. ASL_COOLDOWN_SECONDS elapse (hard timeout, prevents permanent lock)
  This means holding a sign produces exactly ONE detection — no repeats.

Word Buffering:
  Detected signs accumulate in a phrase buffer. The buffer is flushed
  (emitted as a PhraseResult) when the user pauses signing for
  ASL_PHRASE_PAUSE_SECONDS. The phrase is then sent to the LLM for
  natural English sentence construction.
"""

import json
import logging
import pickle
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, List, Tuple

import numpy as np

import config

logger = logging.getLogger(__name__)


# ─── Sign Vocabulary (16 distinct hand shapes) ────────────────────────────────
# Each sign has a UNIQUE finger pattern so the static landmark classifier
# can reliably distinguish them. Signs that differ only by motion (e.g.
# hello vs goodbye = same open hand) are collapsed to one representative.
DEFAULT_VOCABULARY = [
    # Greetings & social
    "hello", "please",
    # Pronouns
    "me", "you",
    # Core verbs
    "help", "need", "stop", "food",
    # Feelings & states
    "good", "sick", "love",
    # Common nouns
    "water", "home",
    # Modifiers
    "more", "now", "no",
]


# ─── Result dataclass ───────────────────────────────────────────────────────

@dataclass
class PhraseResult:
    """Emitted by the word buffer when a signing pause is detected."""
    gloss: List[str]
    emotion_label: str = "neutral"
    emotion_intensity: float = 0.0
    timestamp: float = field(default_factory=time.time)

    def as_string(self) -> str:
        return " ".join(w.upper() for w in self.gloss)


# ─── Gesture Rules (fallback — no model needed) ─────────────────────────────

def _rule_based_predict(landmarks: np.ndarray) -> Optional[str]:
    """
    Geometry-based gesture detection using PIP joint angles.
    Covers 12 core signs. Used as fallback when no ML model is available.

    Uses dot-product angle at PIP joints (MCP→PIP→DIP) to determine
    finger extension. Rotation- and scale-invariant.
    """
    joints = landmarks.reshape(21, 3)

    def _angle(a: int, b: int, c: int) -> float:
        ba = joints[a] - joints[b]
        bc = joints[c] - joints[b]
        denom = np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-8
        cos_a = np.dot(ba, bc) / denom
        return float(np.degrees(np.arccos(np.clip(cos_a, -1.0, 1.0))))

    EXTEND = 150.0
    THUMB_EXT = 145.0

    thumb  = _angle(2, 3, 4) > THUMB_EXT
    index  = _angle(5, 6, 7) > EXTEND
    middle = _angle(9, 10, 11) > EXTEND
    ring   = _angle(13, 14, 15) > EXTEND
    pinky  = _angle(17, 18, 19) > EXTEND
    n_fingers = sum([index, middle, ring, pinky])

    # Most specific patterns first (16 unique hand shapes)
    if thumb and index and middle and ring and pinky:
        return "hello"          # open hand
    if index and middle and ring and pinky and not thumb:
        return "please"         # 4 fingers, no thumb
    if index and middle and pinky and not ring and not thumb:
        return "no"             # index + middle + pinky
    if index and middle and ring and not pinky and not thumb:
        return "water"          # W-shape (3 fingers)
    if thumb and index and middle and not ring and not pinky:
        return "food"           # thumb + index + middle
    if thumb and index and not middle and not ring and pinky:
        return "love"           # ILY sign
    if index and not middle and not ring and pinky and not thumb:
        return "need"           # index + pinky (horns, no thumb)
    if thumb and index and not middle and not ring and not pinky:
        return "you"            # L-shape
    if index and middle and not ring and not pinky and not thumb:
        return "help"           # V / peace sign
    if thumb and pinky and not index and not middle and not ring:
        return "now"            # Y-shape
    if thumb and not index and not middle and ring and not pinky:
        return "home"           # thumb + ring
    if thumb and n_fingers == 0:
        return "good"           # thumb up only
    if n_fingers == 0 and not thumb:
        return "stop"           # closed fist
    if index and not middle and not ring and not pinky and not thumb:
        return "me"             # point (index only)
    if middle and not index and not ring and not pinky and not thumb:
        return "sick"           # middle only
    if pinky and not index and not middle and not ring and not thumb:
        return "more"           # pinky only

    return None


# ─── ML Classifier Wrapper ──────────────────────────────────────────────────

class _MLClassifier:
    """Wraps a scikit-learn model for ASL sign classification.

    Supports two feature formats:
      - "engineered" (49-dim): angles, distances, ratios from feature_extractor.py
      - "raw" (63-dim): flattened wrist-centered landmarks (legacy)

    The feature type is auto-detected from the saved model metadata.
    If the model was trained with engineered features, the pipeline must
    pass engineered features at inference time (handled by hand_tracker.py).
    """

    def __init__(self) -> None:
        self.model = None
        self.labels: List[str] = []
        self.ready = False
        self.feature_type: str = "raw"  # "raw" (63-dim) or "engineered" (49-dim)

    def load(self, model_path: str, labels_path: str) -> bool:
        """Load a trained classifier and its label mapping."""
        model_file = Path(model_path)
        labels_file = Path(labels_path)

        if not model_file.exists():
            logger.info(f"No ML classifier found at {model_path}")
            return False

        try:
            with open(model_file, "rb") as f:
                data = pickle.load(f)

            # Support both bundled format {model, label_encoder} and raw model
            if isinstance(data, dict) and "model" in data:
                self.model = data["model"]
                le = data.get("label_encoder")
                if le is not None:
                    self.labels = list(le.classes_)
                    self._label_encoder = le
                # Detect feature type from model metadata
                self.feature_type = data.get("feature_type", "raw")
            else:
                self.model = data
                self._label_encoder = None
                self.feature_type = "raw"

            if not self.labels and labels_file.exists():
                with open(labels_file, "r") as f:
                    self.labels = json.load(f)
            elif not self.labels:
                self.labels = list(DEFAULT_VOCABULARY)

            self.ready = True
            logger.info(
                f"ASL ML classifier loaded: {model_file.name} "
                f"({len(self.labels)} signs, features={self.feature_type})"
            )
            return True

        except Exception as e:
            logger.error(f"Failed to load ML classifier: {e}")
            self.model = None
            self.ready = False
            return False

    def predict(self, features: np.ndarray) -> Tuple[Optional[str], float]:
        """
        Predict sign from feature vector.
        Accepts either 49-dim engineered or 63-dim raw features.
        Returns (label, confidence) or (None, 0.0).
        """
        if not self.ready or self.model is None:
            return None, 0.0

        try:
            X = features.reshape(1, -1)
            proba = self.model.predict_proba(X)[0]
            best_idx = int(np.argmax(proba))
            confidence = float(proba[best_idx])

            if best_idx < len(self.labels):
                return self.labels[best_idx], confidence
            return None, 0.0

        except Exception as e:
            logger.debug(f"ML classifier prediction error: {e}")
            return None, 0.0


# ─── Main Recognizer ────────────────────────────────────────────────────────

class ASLRecognizer:
    """
    Full ASL recognition pipeline with proper deduplication.

    Usage:
        rec = ASLRecognizer()
        rec.load_model()
        # In your frame loop:
        phrase = rec.update(feature_vector, gesture=mp_gesture)
        # phrase is None most frames; PhraseResult when user pauses signing
    """

    def __init__(
        self,
        enable_rule_fallback: Optional[bool] = None,
    ) -> None:
        self._classifier = _MLClassifier()
        self._rule_fallback = (
            enable_rule_fallback if enable_rule_fallback is not None
            else config.ASL_ENABLE_RULE_FALLBACK
        )

        # ── Deduplication state ──────────────────────────────────────────
        self._locked_sign: Optional[str] = None   # currently locked sign
        self._lock_time: float = 0.0               # when it was locked
        self._last_hand_seen: float = 0.0          # last frame with a hand

        # ── Stability filter ─────────────────────────────────────────────
        self._recent_preds: deque = deque(maxlen=config.ASL_STABLE_FRAMES + 2)

        # ── Word buffer ──────────────────────────────────────────────────
        self._word_buffer: List[str] = []
        self._last_sign_time: float = 0.0
        self._buffer_start_time: float = 0.0
        self.last_detected_word: str = ""

        # ── MediaPipe gesture (set per frame) ────────────────────────────
        self._latest_gesture: Optional[str] = None

        # ── Status ───────────────────────────────────────────────────────
        self._backend: str = "none"
        self._recognition_disabled_reason: str = ""

    # ─── Setup ───────────────────────────────────────────────────────────

    def load_model(self) -> bool:
        """
        Try to load ML classifier. Falls back to rules if unavailable.
        Returns True if any recognition backend is available.
        """
        if self._classifier.load(
            config.ASL_CLASSIFIER_PATH,
            config.ASL_CLASSIFIER_LABELS_PATH,
        ):
            self._backend = "ml_classifier"
            return True

        if self._rule_fallback:
            self._backend = "rules"
            logger.info(
                "Using rule-based ASL detection (12 signs). "
                "Train a classifier for 26+ signs — see tools/train_classifier.py"
            )
            return True

        self._backend = "none"
        self._recognition_disabled_reason = (
            "No ASL model available. Train a classifier with "
            "tools/collect_data.py + tools/train_classifier.py, "
            "or enable rule-based fallback."
        )
        logger.error(self._recognition_disabled_reason)
        return False

    # ─── Main Update (call every frame) ──────────────────────────────────

    def update(
        self,
        feature_vector: Optional[np.ndarray],
        gesture: Optional[str] = None,
        raw_landmarks: Optional[np.ndarray] = None,
    ) -> Optional[PhraseResult]:
        """
        Feed one frame's hand features into the pipeline.

        Args:
            feature_vector: Feature vector from HandTracker (49-dim engineered
                            or 63-dim raw depending on model), or None if no hand.
            gesture:        Optional label from MediaPipe GestureRecognizer.
            raw_landmarks:  Raw (63,) flattened landmarks for rule-based fallback.
                            Only needed when using engineered features + rule fallback.

        Returns:
            PhraseResult if a signing pause was detected, else None.
        """
        self._latest_gesture = gesture
        self._raw_landmarks = raw_landmarks
        now = time.time()

        if self._backend == "none":
            return None

        # ── No hand visible ──────────────────────────────────────────────
        if feature_vector is None:
            # If hand has been gone long enough, release the lock
            if (
                self._locked_sign is not None
                and self._last_hand_seen > 0
                and (now - self._last_hand_seen) >= config.ASL_RELEASE_SECONDS
            ):
                logger.debug(f"Sign '{self._locked_sign}' released (hand dropped)")
                self._locked_sign = None
                self._lock_time = 0.0

            self._recent_preds.clear()
            return self._check_phrase_pause(now)

        self._last_hand_seen = now

        # ── Predict ──────────────────────────────────────────────────────
        word, confidence = self._predict(feature_vector)

        if word is None or confidence < config.ASL_CONFIDENCE_THRESHOLD:
            self._recent_preds.append(None)
            return self._check_phrase_pause(now)

        self._recent_preds.append(word)

        # ── Stability check ──────────────────────────────────────────────
        if not self._is_stable(word):
            return self._check_phrase_pause(now)

        # ── Deduplication ────────────────────────────────────────────────
        if self._locked_sign == word:
            # Same sign is still held — check cooldown timeout
            if (now - self._lock_time) < config.ASL_COOLDOWN_SECONDS:
                return self._check_phrase_pause(now)  # still locked, ignore
            else:
                # Cooldown expired — release and re-detect
                logger.debug(f"Sign '{word}' cooldown expired, re-accepting")

        # ── Accept the sign ──────────────────────────────────────────────
        if self._locked_sign is not None and self._locked_sign != word:
            logger.debug(f"Sign changed: '{self._locked_sign}' → '{word}'")

        self._locked_sign = word
        self._lock_time = now

        if not self._word_buffer:
            self._buffer_start_time = now

        self._word_buffer.append(word)
        self.last_detected_word = word
        self._last_sign_time = now
        logger.info(f"✋ Sign detected: {word.upper()} (conf={confidence:.2f})")

        return self._check_phrase_pause(now)

    # ─── Prediction ──────────────────────────────────────────────────────

    def _predict(self, features: np.ndarray) -> Tuple[Optional[str], float]:
        """Run prediction using the active backend."""
        # Priority 1: MediaPipe GestureRecognizer (if available)
        if self._latest_gesture is not None:
            return self._latest_gesture, 0.85

        # Priority 2: ML classifier (works with both raw and engineered features)
        if self._backend == "ml_classifier" and self._classifier.ready:
            return self._classifier.predict(features)

        # Priority 3: Rule-based fallback (needs raw 63-dim landmarks)
        if self._rule_fallback:
            # Use raw landmarks if available (rule-based needs 63-dim, not engineered)
            raw = getattr(self, '_raw_landmarks', None)
            if raw is not None and raw.shape[0] == 63:
                word = _rule_based_predict(raw)
            elif features.shape[0] == 63:
                word = _rule_based_predict(features)
            else:
                # Can't use rule fallback with engineered features
                word = None
            return (word, 0.75) if word else (None, 0.0)

        return None, 0.0

    def _is_stable(self, word: str) -> bool:
        """Require N consecutive identical predictions to filter jitter."""
        n = config.ASL_STABLE_FRAMES
        if len(self._recent_preds) < n:
            return False
        recent = list(self._recent_preds)[-n:]
        return all(p == word for p in recent)

    # ─── Phrase Emission ─────────────────────────────────────────────────

    def _check_phrase_pause(self, now: float) -> Optional[PhraseResult]:
        """Emit phrase if user has paused signing long enough."""
        if not self._word_buffer or self._last_sign_time <= 0:
            return None

        pause = self._effective_pause()
        if (now - self._last_sign_time) >= pause:
            return self._emit_phrase()

        # Force-emit if buffer is very old (prevents infinite accumulation)
        if (now - self._buffer_start_time) >= config.ASL_MAX_BUFFER_AGE_SECONDS:
            logger.info("Phrase force-emitted (max buffer age)")
            return self._emit_phrase()

        return None

    def _emit_phrase(self) -> PhraseResult:
        phrase = PhraseResult(gloss=list(self._word_buffer))
        logger.info(f"📝 Phrase emitted: {phrase.as_string()}")
        self._word_buffer.clear()
        self.last_detected_word = ""
        self._last_sign_time = 0.0
        self._buffer_start_time = 0.0
        return phrase

    def _effective_pause(self) -> float:
        if len(self._word_buffer) <= 1:
            return config.ASL_SINGLE_WORD_PAUSE_SECONDS
        return config.ASL_PHRASE_PAUSE_SECONDS

    # ─── Utility ─────────────────────────────────────────────────────────

    def reset(self) -> None:
        """Clear all state — call when muting or restarting."""
        self._word_buffer.clear()
        self._recent_preds.clear()
        self._locked_sign = None
        self._lock_time = 0.0
        self.last_detected_word = ""
        self._last_sign_time = 0.0
        self._last_hand_seen = 0.0
        self._buffer_start_time = 0.0

    @property
    def recognition_disabled_reason(self) -> str:
        return self._recognition_disabled_reason

    @property
    def active_backend(self) -> str:
        return self._backend
