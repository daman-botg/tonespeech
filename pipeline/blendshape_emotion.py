"""
ToneSpeech — Blend Shape Emotion Engine

Replaces the manual AU geometry approach with MediaPipe FaceLandmarker's
52 ML-derived blend shape coefficients.

Why this is better than rule-based AU scoring:
  - AU geometry requires precise sub-pixel measurements from a webcam — fragile
  - Blend shapes are produced by a neural model trained on thousands of faces
  - 52 coefficients directly encode muscle activations (mouthSmileLeft, browDownLeft, etc.)
  - Detects all 7 major emotions reliably, not just happiness

Blend shapes that drive each emotion:
  happiness  → mouthSmileLeft/Right + cheekSquintLeft/Right (Duchenne smile)
  sadness    → mouthFrownLeft/Right + browInnerUp
  anger      → browDownLeft/Right + eyeSquintLeft/Right
  surprise   → jawOpen + eyeWideLeft/Right + browOuterUpLeft/Right
  fear       → eyeWideLeft/Right + browInnerUp  (unlike surprise: no jaw open)
  disgust    → noseSneerLeft/Right + mouthUpperUpLeft/Right (lip curl) + browDownLeft/Right
  worry      → browInnerUp + mild mouthFrown (no jaw, no wide eyes)

Setup: downloads face_landmarker.task (~3 MB) from Google on first run.
       Subsequent runs use the cached file at models/face_landmarker.task.
"""

import logging
import urllib.request
from collections import deque
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

import config
from pipeline.emotion_engine import EmotionVector

logger = logging.getLogger(__name__)

# ─── Model download ───────────────────────────────────────────────────────────

_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "face_landmarker/face_landmarker/float16/1/face_landmarker.task"
)
_MODEL_PATH = Path(__file__).parent.parent / "models" / "face_landmarker.task"


def _ensure_model() -> bool:
    """Download the FaceLandmarker model if not already present. Returns True on success."""
    if _MODEL_PATH.exists():
        return True
    _MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    logger.info(
        f"Downloading FaceLandmarker model (~3 MB) to {_MODEL_PATH} ..."
    )
    try:
        urllib.request.urlretrieve(_MODEL_URL, _MODEL_PATH)
        logger.info("FaceLandmarker model downloaded successfully.")
        return True
    except Exception as e:
        logger.error(f"Failed to download FaceLandmarker model: {e}")
        if _MODEL_PATH.exists():
            _MODEL_PATH.unlink()   # remove partial download
        return False


# ─── Blend shape → emotion mapping ───────────────────────────────────────────
# Each entry: list of (blend_shape_name, weight) → weighted sum = raw score.
# Weights sum to 1.0 within each emotion.

_BLEND_MAP: dict[str, list[tuple[str, float]]] = {
    "happiness": [
        ("mouthSmileLeft",    0.30),
        ("mouthSmileRight",   0.30),
        ("cheekSquintLeft",   0.20),
        ("cheekSquintRight",  0.20),
    ],
    "sadness": [
        # browInnerUp (AU1) is the single most reliable sadness cue —
        # the inner corner of the brow lifts involuntarily and is very
        # hard to fake. Increase its weight above mouthFrown.
        ("browInnerUp",            0.40),
        ("mouthFrownLeft",         0.22),
        ("mouthFrownRight",        0.22),
        ("mouthLowerDownLeft",     0.08),
        ("mouthLowerDownRight",    0.08),
    ],
    "anger": [
        ("browDownLeft",      0.35),
        ("browDownRight",     0.35),
        ("eyeSquintLeft",     0.15),
        ("eyeSquintRight",    0.15),
    ],
    "surprise": [
        ("jawOpen",           0.40),
        ("eyeWideLeft",       0.20),
        ("eyeWideRight",      0.20),
        ("browOuterUpLeft",   0.10),
        ("browOuterUpRight",  0.10),
    ],
    "fear": [
        ("eyeWideLeft",       0.25),
        ("eyeWideRight",      0.25),
        ("browInnerUp",       0.30),
        ("browOuterUpLeft",   0.10),
        ("browOuterUpRight",  0.10),
    ],
    "disgust": [
        # noseSneerLeft/Right (nose wrinkle + lip curl) is the primary
        # disgust signal — raise its weight since it's the most distinctive.
        # mouthUpperUpLeft/Right is the lip-curl component of disgust
        # (upper lip raises slightly, exposing upper teeth) — very reliable.
        # browDown is secondary and shared with anger, so keep weight low.
        ("noseSneerLeft",      0.28),
        ("noseSneerRight",     0.28),
        ("mouthUpperUpLeft",   0.15),
        ("mouthUpperUpRight",  0.15),
        ("browDownLeft",       0.07),
        ("browDownRight",      0.07),
    ],
    "worry": [
        ("browInnerUp",       0.55),
        ("mouthFrownLeft",    0.225),
        ("mouthFrownRight",   0.225),
    ],
}


def _classify_blend_shapes(bs: dict[str, float]) -> tuple[str, float]:
    """
    Map a blend shape coefficient dict to an (emotion_label, intensity) pair.

    Disambiguation rules applied after scoring:
      • Suppress fear  if jaw is open  → more like surprise
      • Suppress surprise if browInnerUp dominates without jaw → more like fear/worry
      • Suppress anger if nose sneer is high → more like disgust
    """
    scores: dict[str, float] = {}
    for emotion, components in _BLEND_MAP.items():
        scores[emotion] = sum(bs.get(name, 0.0) * w for name, w in components)

    # ── Disambiguation ────────────────────────────────────────────────────────
    jaw        = bs.get("jawOpen", 0.0)
    brow_inner = bs.get("browInnerUp", 0.0)
    nose_sneer = (bs.get("noseSneerLeft", 0.0) + bs.get("noseSneerRight", 0.0)) / 2

    # If jaw is wide open, fear is less likely (that's surprise territory)
    if jaw > 0.25:
        scores["fear"] *= max(0.2, 1.0 - jaw * 2.0)

    # If brow inner is high but jaw is barely open, suppress surprise
    if brow_inner > 0.20 and jaw < 0.10:
        scores["surprise"] *= 0.4

    # If nose sneer dominates, suppress anger (it's disgust)
    if nose_sneer > 0.15:
        scores["anger"] *= max(0.2, 1.0 - nose_sneer * 3.0)

    # Sadness vs Disgust: browInnerUp (AU1) is the key differentiator.
    # In genuine sadness the inner brow lifts — in disgust it does not.
    # When browInnerUp is elevated, heavily discount the disgust score.
    # Threshold 0.12 is intentionally low to catch moderate expressions.
    if brow_inner > 0.12:
        scores["disgust"] *= max(0.10, 1.0 - brow_inner * 3.0)

    # Conversely, if nose sneer is present but browInnerUp is absent,
    # it's probably disgust not sadness — suppress sadness slightly.
    if nose_sneer > 0.10 and brow_inner < 0.08:
        scores["sadness"] *= max(0.3, 1.0 - nose_sneer * 2.0)

    # ── Pick winner ───────────────────────────────────────────────────────────
    best_label = max(scores, key=scores.__getitem__)
    best_score = scores[best_label]
    sorted_scores = sorted(scores.values(), reverse=True)
    second_score = sorted_scores[1] if len(sorted_scores) > 1 else 0.0

    if best_score < config.EMOTION_INTENSITY_THRESHOLD:
        return "neutral", 0.0
    if (best_score - second_score) < config.EMOTION_NEUTRAL_HYSTERESIS:
        return "neutral", 0.0

    return best_label, float(np.clip(best_score, 0.0, 1.0))


# ─── Blend Shape Emotion Engine ───────────────────────────────────────────────

class BlendshapeEmotionEngine:
    """
    ML-based facial emotion detection using MediaPipe FaceLandmarker blend shapes.

    Accepts a BGR frame directly (no separate FaceTracker needed).
    Returns the same EmotionVector type as the AU-based EmotionEngine so
    the rest of the pipeline is unchanged.

    Temporal smoothing: same rolling-window approach as the AU engine.
    """

    def __init__(
        self,
        smoothing_frames: int = config.EMOTION_SMOOTHING_FRAMES,
    ) -> None:
        self._landmarker = None
        self._ready = False
        self._history: deque = deque(maxlen=smoothing_frames)
        self._frame_count = 0
        self._setup()

    def _setup(self) -> None:
        """Download model if needed and initialise the FaceLandmarker."""
        try:
            import mediapipe as mp
            # Tasks API requires mediapipe >= 0.10
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python.vision import (
                FaceLandmarker,
                FaceLandmarkerOptions,
                RunningMode,
            )
        except (ImportError, AttributeError) as e:
            logger.warning(
                f"MediaPipe tasks API not available ({e}). "
                "Blend shape emotion engine disabled — using AU fallback."
            )
            return

        if not _ensure_model():
            logger.warning(
                "FaceLandmarker model unavailable. "
                "Blend shape emotion engine disabled — using AU fallback."
            )
            return

        try:
            # Read model as bytes to avoid Windows path concatenation bug
            # (MediaPipe prepends site-packages to absolute paths on Windows)
            with open(str(_MODEL_PATH), "rb") as f:
                model_data = f.read()

            options = FaceLandmarkerOptions(
                base_options=mp_python.BaseOptions(
                    model_asset_buffer=model_data
                ),
                running_mode=RunningMode.IMAGE,
                output_face_blendshapes=True,
                num_faces=1,
            )
            self._landmarker = FaceLandmarker.create_from_options(options)
            self._ready = True
            logger.info("BlendshapeEmotionEngine ready (FaceLandmarker + blend shapes).")
        except Exception as e:
            logger.error(
                f"Failed to initialise FaceLandmarker: {e}. "
                "Blend shape emotion engine disabled."
            )

    # ─── Public API ───────────────────────────────────────────────────────────

    @property
    def is_ready(self) -> bool:
        return self._ready

    def update(self, frame_bgr: np.ndarray) -> Optional[EmotionVector]:
        """
        Process one BGR camera frame and return a smoothed EmotionVector,
        or None if the engine is not ready.

        During the first EMOTION_CALIBRATION_FRAMES frames the method returns
        neutral so the model can warm up and the history buffer can fill.
        """
        if not self._ready or self._landmarker is None:
            return None

        import mediapipe as mp

        self._frame_count += 1

        try:
            rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            # np.ascontiguousarray ensures the buffer is C-contiguous;
            # mp.Image will raise if the underlying numpy array is not.
            rgb = np.ascontiguousarray(rgb)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            result = self._landmarker.detect(mp_image)
        except Exception as e:
            logger.debug(f"FaceLandmarker detect error: {e}")
            return EmotionVector(label="neutral", intensity=0.0, au_scores={})

        if not result.face_blendshapes:
            # No face detected this frame — return last smoothed value or neutral
            return self._smoothed_result()

        # Convert list of Category objects to a plain dict
        bs = {cat.category_name: float(cat.score)
              for cat in result.face_blendshapes[0]}

        # Calibration warmup: fill history with raw scores but report neutral
        if self._frame_count <= config.EMOTION_CALIBRATION_FRAMES:
            self._history.append(bs)
            return EmotionVector(label="neutral", intensity=0.0, au_scores=bs)

        self._history.append(bs)
        return self._smoothed_result()

    def reset(self) -> None:
        """Clear smoothing history."""
        self._history.clear()
        self._frame_count = 0

    def close(self) -> None:
        """Release the FaceLandmarker model and free MediaPipe resources."""
        if self._landmarker is not None:
            try:
                self._landmarker.close()
            except Exception:
                pass
            self._landmarker = None
        self._ready = False

    # ─── Internals ────────────────────────────────────────────────────────────

    def _smoothed_result(self) -> EmotionVector:
        """Average blend shapes over rolling window then classify."""
        if not self._history:
            return EmotionVector(label="neutral", intensity=0.0, au_scores={})

        all_keys = self._history[0].keys()
        smoothed = {
            k: float(np.mean([frame.get(k, 0.0) for frame in self._history]))
            for k in all_keys
        }

        label, intensity = _classify_blend_shapes(smoothed)
        return EmotionVector(label=label, intensity=intensity, au_scores=smoothed)
