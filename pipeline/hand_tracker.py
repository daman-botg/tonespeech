"""
ToneSpeech — Hand Tracker Module

Two complementary gesture-detection systems run in parallel:

1. HandTracker  — MediaPipe Hands (21 3D landmarks per hand)
   Output feeds the LSTM/rule-based ASL recognizer (frame-by-frame sequences)

2. GestureTracker — MediaPipe Gesture Recognizer (Tasks API)
   Pre-trained Google model recognizing 7 gestures out-of-the-box:
     Open_Palm, Thumb_Up, Closed_Fist, Victory, Pointing_Up, ILove_You, Thumb_Down
   Mapped to our sign vocabulary: hello, good, stop, help, me, love, stop
   Results are stored in HandResult.gesture and given priority over joint-angle rules.

The GestureRecognizer model file (~5 MB) is auto-downloaded from Google's CDN
on first use and stored in models/gesture_recognizer.task.
"""

from __future__ import annotations

import logging
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import cv2
import mediapipe as mp
import numpy as np

import config

logger = logging.getLogger(__name__)

# MediaPipe Hands landmark indices (used in ASL recognizer)
WRIST             = 0
THUMB_TIP         = 4
INDEX_FINGER_TIP  = 8
MIDDLE_FINGER_TIP = 12
RING_FINGER_TIP   = 16
PINKY_TIP         = 20

# ─── GestureRecognizer model ──────────────────────────────────────────────────

_GESTURE_MODEL_PATH = (
    Path(__file__).parent.parent / "models" / "gesture_recognizer.task"
)
_GESTURE_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "gesture_recognizer/gesture_recognizer/float16/1/gesture_recognizer.task"
)

# MediaPipe gesture category names → ToneSpeech sign labels
_MEDIAPIPE_GESTURE_MAP: dict[str, str] = {
    "Open_Palm":   "hello",   # Open hand / greeting
    "Thumb_Up":    "good",    # Thumbs up / affirmation
    "Closed_Fist": "stop",    # Closed fist / negation
    "Victory":     "help",    # Peace/V / help request
    "Pointing_Up": "me",      # Single index up / self-reference
    "ILove_You":   "love",    # ILY sign
    "Thumb_Down":  "stop",    # Thumbs down → also maps to stop/no
}


# ─── HandResult ───────────────────────────────────────────────────────────────

@dataclass
class HandResult:
    """
    Landmarks and gesture classification for one detected hand.

    landmarks_norm:  (21, 3) array, x/y/z normalized 0-1 relative to image size.
    landmarks_world: (21, 3) array, real-world metric coordinates in metres,
                     wrist-relative. Used for joint-angle gesture rules.
    handedness:      "Left" or "Right" (already mirrored from MediaPipe's view).
    gesture:         Sign label from MediaPipe GestureRecognizer, e.g. "hello",
                     or None if no pre-trained gesture was matched. When set,
                     this takes priority over joint-angle rule output in the
                     ASL recognizer.
    gesture_score:   Confidence score [0, 1] from the GestureRecognizer.
    """
    landmarks_norm:  np.ndarray          # shape (21, 3), normalized
    landmarks_world: np.ndarray          # shape (21, 3), world coords
    handedness:      str                 # "Left" | "Right"
    gesture:         Optional[str] = None
    gesture_score:   float         = 0.0


# ─── GestureTracker ───────────────────────────────────────────────────────────

class GestureTracker:
    """
    Runs MediaPipe GestureRecognizer on camera frames to detect pre-trained
    hand gestures. Results supplement the joint-angle rule system.

    The recognizer model (~5 MB) is downloaded on first use.
    If the download fails or the Tasks API is unavailable, this tracker
    silently disables itself and returns None for all frames.
    """

    def __init__(self) -> None:
        self._recognizer = None
        self.ready = False
        self._setup()

    def _setup(self) -> None:
        model_path = self._ensure_model()
        if model_path is None:
            return
        try:
            from mediapipe.tasks.python import vision as mp_vision  # type: ignore
            from mediapipe.tasks import python as mp_tasks           # type: ignore

            # Read model as bytes to avoid Windows path concatenation bug
            # (MediaPipe prepends site-packages to absolute paths)
            with open(str(model_path), "rb") as f:
                model_data = f.read()

            base_opts = mp_tasks.BaseOptions(model_asset_buffer=model_data)
            opts = mp_vision.GestureRecognizerOptions(
                base_options=base_opts,
                num_hands=1,
                min_hand_detection_confidence=0.6,
                min_hand_presence_confidence=0.6,
                min_tracking_confidence=0.5,
            )
            self._recognizer = mp_vision.GestureRecognizer.create_from_options(opts)
            self.ready = True
            logger.info("GestureTracker ready (MediaPipe Gesture Recognizer).")
        except Exception as exc:
            logger.warning(
                f"GestureTracker disabled (Tasks API unavailable): {exc}. "
                "Joint-angle rules will be used instead."
            )

    def _ensure_model(self) -> Optional[Path]:
        """Download the model file if missing. Returns path or None on failure."""
        if _GESTURE_MODEL_PATH.exists():
            return _GESTURE_MODEL_PATH
        _GESTURE_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        logger.info(
            f"Downloading MediaPipe Gesture Recognizer model (~5 MB) — "
            f"one-time download..."
        )
        tmp = _GESTURE_MODEL_PATH.with_suffix(".task.part")
        try:
            urllib.request.urlretrieve(_GESTURE_MODEL_URL, str(tmp))
            tmp.rename(_GESTURE_MODEL_PATH)
            logger.info(
                f"GestureRecognizer model saved "
                f"({_GESTURE_MODEL_PATH.stat().st_size // 1024} KB)."
            )
            return _GESTURE_MODEL_PATH
        except Exception as exc:
            logger.warning(
                f"GestureRecognizer model download failed: {exc}. "
                "Joint-angle rules will be used as sole recognition backend."
            )
            if tmp.exists():
                tmp.unlink()
            return None

    def recognize(self, rgb_frame: np.ndarray) -> tuple[Optional[str], float]:
        """
        Run gesture recognition on an RGB frame.

        Returns:
            (sign_label, score) — sign_label is None if no mapped gesture found.
        """
        if not self.ready or self._recognizer is None:
            return None, 0.0
        try:
            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB, data=rgb_frame
            )
            result = self._recognizer.recognize(mp_image)
            if not result.gestures:
                return None, 0.0
            top = result.gestures[0][0]
            name  = top.category_name
            score = float(top.score)
            sign  = _MEDIAPIPE_GESTURE_MAP.get(name)
            if sign and score >= 0.70:
                return sign, score
            return None, 0.0
        except Exception as exc:
            logger.debug(f"GestureTracker error: {exc}")
            return None, 0.0

    def close(self) -> None:
        if self._recognizer is not None:
            try:
                self._recognizer.close()
            except Exception:
                pass


# ─── HandTracker ──────────────────────────────────────────────────────────────

class HandTracker:
    """
    Wraps MediaPipe Hands for 21-landmark hand tracking.
    Also runs GestureTracker on each frame for pre-trained gesture detection.

    Call process(frame) every frame. Returns HandResult or None.
    The HandResult.gesture field contains the MediaPipe gesture label if one
    was confidently detected (takes priority over joint-angle rules downstream).
    """

    def __init__(
        self,
        max_num_hands: int   = config.HANDS_MAX_NUM_HANDS,
        min_detection_confidence: float = config.HANDS_MIN_DETECTION_CONFIDENCE,
        min_tracking_confidence:  float = config.HANDS_MIN_TRACKING_CONFIDENCE,
    ) -> None:
        self._mp_hands         = mp.solutions.hands
        self._mp_drawing       = mp.solutions.drawing_utils
        self._mp_drawing_styles= mp.solutions.drawing_styles

        self._hands = self._mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=max_num_hands,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )

        # Companion gesture recognizer (pre-trained 7-gesture model)
        self._gesture_tracker = GestureTracker()
        if self._gesture_tracker.ready:
            logger.info(
                "HandTracker: gesture recognition ENABLED "
                "(MediaPipe Tasks + joint-angle fallback)."
            )
        else:
            logger.info(
                "HandTracker: gesture recognition via joint-angle rules only "
                "(GestureTracker not available)."
            )

    def process(
        self,
        frame: np.ndarray,
        draw_skeleton: bool = True,
    ) -> Optional[HandResult]:
        """
        Process one BGR frame.

        Args:
            frame:          BGR numpy array from OpenCV (modified in-place if draw_skeleton).
            draw_skeleton:  Draw landmark connections onto the frame.

        Returns:
            HandResult for the first detected hand, or None.
            HandResult.gesture is populated from the MediaPipe Gesture Recognizer
            when a confident match is found.
        """
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        results = self._hands.process(rgb)
        rgb.flags.writeable = True

        if not results.multi_hand_landmarks:
            return None

        # Take the first detected hand
        hand_landmarks       = results.multi_hand_landmarks[0]
        hand_world_landmarks = results.multi_hand_world_landmarks[0]
        handedness_label     = results.multi_handedness[0].classification[0].label

        if draw_skeleton:
            self._mp_drawing.draw_landmarks(
                frame,
                hand_landmarks,
                self._mp_hands.HAND_CONNECTIONS,
                self._mp_drawing_styles.get_default_hand_landmarks_style(),
                self._mp_drawing_styles.get_default_hand_connections_style(),
            )

        landmarks_norm = np.array(
            [[lm.x, lm.y, lm.z] for lm in hand_landmarks.landmark],
            dtype=np.float32,
        )
        landmarks_world = np.array(
            [[lm.x, lm.y, lm.z] for lm in hand_world_landmarks.landmark],
            dtype=np.float32,
        )

        # Run GestureRecognizer on the same RGB frame
        gesture, gesture_score = self._gesture_tracker.recognize(rgb)

        return HandResult(
            landmarks_norm  = landmarks_norm,
            landmarks_world = landmarks_world,
            handedness      = handedness_label,
            gesture         = gesture,
            gesture_score   = gesture_score,
        )

    def close(self) -> None:
        """Release MediaPipe resources."""
        self._hands.close()
        self._gesture_tracker.close()
        logger.info("HandTracker closed.")

    def extract_feature_vector(self, hand_result: HandResult) -> np.ndarray:
        """
        Extract features from hand landmarks for the ASL recognizer.

        If the trained model uses engineered features (angles, distances, ratios),
        returns a (FEATURE_DIM,) vector from the feature extractor.
        Otherwise falls back to the raw (63,) flattened landmarks.

        Returns:
            np.ndarray — feature vector for the classifier
        """
        from pipeline.feature_extractor import extract_features
        try:
            return extract_features(hand_result.landmarks_world)
        except Exception:
            # Fallback to raw landmarks if feature extraction fails
            coords = hand_result.landmarks_world.copy()
            coords -= coords[WRIST]
            max_val = np.max(np.abs(coords))
            if max_val > 0:
                coords /= max_val
            return coords.flatten()  # (63,)
