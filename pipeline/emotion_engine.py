"""
ToneSpeech — Facial Emotion Engine (Core Innovation)

This is the technical heart of ToneSpeech. No existing consumer ASL app does this.

Pipeline:
  FaceResult (468 face landmarks from MediaPipe Face Mesh)
  → Action Unit (AU) scoring via geometric landmark ratios
  → Emotion label + intensity score

Action Units (AUs) are from the Facial Action Coding System (FACS),
the scientific standard for describing facial muscle movements.
We approximate them purely from landmark geometry — no separate AU model needed.

Supported AU combinations and their emotion mappings:
  AU1 + AU4              → worry / concern
  AU6 + AU12             → happiness
  AU15 + AU17            → sadness
  AU2 + AU5              → surprise / fear
  AU4 alone              → frustration / anger
  AU23 + AU24            → disgust / discomfort
  AU1 + AU2 + AU4 + AU5  → distress / alarm

Smoothing: raw frame-by-frame AU scores are averaged over a rolling window
to prevent jittery emotion switches mid-sentence.
"""

import logging
from collections import deque
from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np

from pipeline.face_tracker import (
    FaceResult,
    # Eyebrows
    LEFT_EYEBROW_INNER, LEFT_EYEBROW_OUTER,
    RIGHT_EYEBROW_INNER, RIGHT_EYEBROW_OUTER,
    # Eyes
    LEFT_EYE_TOP, LEFT_EYE_BOTTOM,
    RIGHT_EYE_TOP, RIGHT_EYE_BOTTOM,
    # Nose & forehead reference
    NOSE_BRIDGE, FOREHEAD_CENTER, CHIN,
    # Lips
    LEFT_LIP_CORNER, RIGHT_LIP_CORNER,
    UPPER_LIP_CENTER, LOWER_LIP_CENTER,
    LEFT_LIP_CORNER_LOWER, RIGHT_LIP_CORNER_LOWER,
    CHIN_RAISE_REF,
    # Cheeks
    LEFT_CHEEK, RIGHT_CHEEK,
)
import config

logger = logging.getLogger(__name__)


# ─── Emotion Output ───────────────────────────────────────────────────────────

@dataclass
class EmotionVector:
    """
    Output of the emotion engine for one frame (or smoothed over N frames).

    label:     One of: neutral, happiness, sadness, anger, fear,
                       surprise, disgust, worry, urgency
    intensity: 0.0 (barely detectable) to 1.0 (extreme expression)
    au_scores: Raw Action Unit scores for transparency/debugging
    """
    label: str
    intensity: float
    au_scores: Dict[str, float]

    def is_neutral(self) -> bool:
        return self.label == "neutral" or self.intensity < config.EMOTION_INTENSITY_THRESHOLD

    def __repr__(self) -> str:
        return f"EmotionVector(label={self.label!r}, intensity={self.intensity:.2f})"


# ─── Action Unit Scoring ──────────────────────────────────────────────────────

class ActionUnitScorer:
    """
    Computes approximated FACS Action Unit scores from MediaPipe Face Mesh landmarks.

    All measurements are normalized by face height (forehead → chin distance)
    to be scale-invariant — the system works regardless of how close the
    user is to the camera.
    """

    def score(self, face: FaceResult) -> Dict[str, float]:
        """
        Compute AU scores for a single face.

        Returns a dict of AU_name → score (0.0 to 1.0, clamped).
        Higher = stronger activation of that muscle group.
        """
        face_h = face.face_height()
        if face_h < 1.0:
            # Face too small / tracking unreliable
            return {au: 0.0 for au in ["AU1", "AU2", "AU4", "AU5", "AU6", "AU12", "AU15", "AU17", "AU23", "AU24"]}

        scores: Dict[str, float] = {}

        # ── AU1: Inner Brow Raise ─────────────────────────────────────────────
        # Both inner brow corners lifted relative to neutral position.
        # Proxy: distance from inner brow to nose bridge, normalized.
        left_inner_to_nose  = face.pixel_distance(LEFT_EYEBROW_INNER,  NOSE_BRIDGE)
        right_inner_to_nose = face.pixel_distance(RIGHT_EYEBROW_INNER, NOSE_BRIDGE)
        au1_raw = (left_inner_to_nose + right_inner_to_nose) / (2 * face_h)
        # Typical neutral ratio ~0.22; raised ~0.30+
        scores["AU1"] = _normalize_au(au1_raw, baseline=0.22, max_val=0.34)

        # ── AU2: Outer Brow Raise ─────────────────────────────────────────────
        # Outer brow corners lifted (without inner brows — that's AU1+AU2 together).
        left_outer_to_nose  = face.pixel_distance(LEFT_EYEBROW_OUTER,  NOSE_BRIDGE)
        right_outer_to_nose = face.pixel_distance(RIGHT_EYEBROW_OUTER, NOSE_BRIDGE)
        au2_raw = (left_outer_to_nose + right_outer_to_nose) / (2 * face_h)
        scores["AU2"] = _normalize_au(au2_raw, baseline=0.28, max_val=0.42)

        # ── AU4: Brow Lowerer (furrow) ────────────────────────────────────────
        # Inner brows pulled DOWN and together — the "scowl" or "worry" furrow.
        # Proxy: inner brows closer to each other (horizontal distance decreases).
        brow_inner_separation = face.pixel_distance(LEFT_EYEBROW_INNER, RIGHT_EYEBROW_INNER)
        au4_raw = 1.0 - (brow_inner_separation / (face.image_w * 0.15))
        # Closer together = higher AU4
        scores["AU4"] = _normalize_au(au4_raw, baseline=0.0, max_val=1.0)

        # ── AU5: Upper Lid Raiser (wide eyes) ────────────────────────────────
        # Eye opening height increases. Proxy: vertical distance between eyelids.
        left_eye_h  = face.pixel_distance(LEFT_EYE_TOP,  LEFT_EYE_BOTTOM)
        right_eye_h = face.pixel_distance(RIGHT_EYE_TOP, RIGHT_EYE_BOTTOM)
        au5_raw = ((left_eye_h + right_eye_h) / 2) / face_h
        # Typical neutral eye height ~0.06; wide open ~0.10+
        scores["AU5"] = _normalize_au(au5_raw, baseline=0.04, max_val=0.10)

        # ── AU6: Cheek Raiser ─────────────────────────────────────────────────
        # Cheeks pushed up during genuine smiling.
        # Proxy: cheeks rise toward lower eyelids.
        left_cheek_to_eye   = face.pixel_distance(LEFT_CHEEK,  LEFT_EYE_BOTTOM)
        right_cheek_to_eye  = face.pixel_distance(RIGHT_CHEEK, RIGHT_EYE_BOTTOM)
        cheek_ratio = ((left_cheek_to_eye + right_cheek_to_eye) / 2) / face_h
        au6_raw = max(0.0, cheek_ratio - 0.12)
        scores["AU6"] = _normalize_au(au6_raw, baseline=0.0, max_val=0.08)

        # ── AU12: Lip Corner Puller (smile) ───────────────────────────────────
        # Lip corners pulled outward and upward.
        # Proxy: horizontal spread of lip corners relative to face width.
        lip_width = face.pixel_distance(LEFT_LIP_CORNER, RIGHT_LIP_CORNER)
        lip_width_ratio = lip_width / max(face.face_height(), 1.0)
        au12_raw = max(0.0, lip_width_ratio - 0.30)
        scores["AU12"] = _normalize_au(au12_raw, baseline=0.0, max_val=0.10)

        # ── AU15: Lip Corner Depressor ────────────────────────────────────────
        # Lip corners pulled DOWN — the inverted smile of sadness.
        # Proxy: vertical position of lip corners relative to upper lip center.
        left_corner_y   = face.get_point(LEFT_LIP_CORNER)[1]
        right_corner_y  = face.get_point(RIGHT_LIP_CORNER)[1]
        upper_lip_y     = face.get_point(UPPER_LIP_CENTER)[1]
        au15_raw = ((left_corner_y + right_corner_y) / 2 - upper_lip_y) / face_h
        # Positive = corners are below the upper lip center (drooping)
        scores["AU15"] = _normalize_au(au15_raw, baseline=0.02, max_val=0.12)

        # ── AU17: Chin Raiser ─────────────────────────────────────────────────
        # Chin pushed up, creating a "chin wrinkle" — often accompanies sadness.
        # Proxy: distance from lower lip to chin decreases.
        lower_lip_to_chin = face.pixel_distance(LOWER_LIP_CENTER, CHIN_RAISE_REF)
        au17_raw = 1.0 - (lower_lip_to_chin / (face_h * 0.18))
        scores["AU17"] = _normalize_au(au17_raw, baseline=0.0, max_val=1.0)

        # ── AU23/24: Lip Press / Tightener ────────────────────────────────────
        # Lips ACTIVELY pressed together (disgust, discomfort).
        # This AU is difficult to separate from a neutral closed mouth purely by
        # gap distance, so we use a very tight threshold: only fires when the
        # lip gap is essentially zero (< 1.5% of face height).
        # Neutral closed mouth is typically 2–6% of face height.
        lip_gap = face.pixel_distance(UPPER_LIP_CENTER, LOWER_LIP_CENTER)
        lip_gap_ratio = lip_gap / max(face_h, 1.0)
        # Use a more conservative threshold to avoid false disgust on neutral closed mouth.
        au23_24_raw = max(0.0, 0.045 - lip_gap_ratio) / 0.045
        scores["AU23"] = float(np.clip(au23_24_raw, 0.0, 1.0))
        scores["AU24"] = scores["AU23"]  # They fire together

        return scores


def _normalize_au(raw: float, baseline: float, max_val: float) -> float:
    """
    Map a raw geometric ratio to a 0–1 AU score.
    Values below baseline → 0.0; values at or above max_val → 1.0.
    """
    if max_val <= baseline:
        return 0.0
    score = (raw - baseline) / (max_val - baseline)
    return float(np.clip(score, 0.0, 1.0))


# ─── Emotion Classification ───────────────────────────────────────────────────

def classify_emotion(au_scores: Dict[str, float]) -> Tuple[str, float]:
    """
    Map Action Unit scores → (emotion_label, intensity).

    Rules are based on standard FACS emotion prototypes.
    Priority: distress > fear/surprise > anger > disgust > sadness > happiness > worry > neutral.

    Returns:
        (label, intensity) where intensity is 0.0–1.0
    """
    au1  = au_scores.get("AU1",  0.0)
    au2  = au_scores.get("AU2",  0.0)
    au4  = au_scores.get("AU4",  0.0)
    au5  = au_scores.get("AU5",  0.0)
    au6  = au_scores.get("AU6",  0.0)
    au12 = au_scores.get("AU12", 0.0)
    au15 = au_scores.get("AU15", 0.0)
    au17 = au_scores.get("AU17", 0.0)
    au23 = au_scores.get("AU23", 0.0)

    # Score each emotion as a weighted combination
    emotion_scores: Dict[str, float] = {
        # Distress / alarm: inner brow raise + furrow + outer brow + wide eyes
        "urgency":   _weighted([au1, au2, au4, au5], [0.25, 0.25, 0.25, 0.25]),
        # Fear / surprise: outer brow raise + wide eyes (without furrow)
        "fear":      _weighted([au2, au5], [0.5, 0.5]) * _penalty(au4, threshold=0.4),
        # Surprise alone: wide eyes + outer brow, minimal furrow
        "surprise":  _weighted([au2, au5], [0.6, 0.4]) * _penalty(au4, threshold=0.3),
        # Anger / frustration: brow furrow alone (no raise)
        "anger":     _weighted([au4], [1.0]) * _penalty(au1, threshold=0.3) * _penalty(au2, threshold=0.3),
        # Disgust / discomfort: lip press
        "disgust":   _weighted([au23], [1.0]) * _penalty(au12, threshold=0.25) * _penalty(au6, threshold=0.25),
        # Sadness: lip corner depress + chin raise
        "sadness":   _weighted([au15, au17], [0.6, 0.4]),
        # Happiness / joy: cheek raise + lip corner pull
        "happiness": _weighted([au6, au12], [0.4, 0.6]) * _penalty(au15, threshold=0.2),
        # Worry / concern: inner brow raise + mild furrow (not extreme)
        "worry":     _weighted([au1, au4], [0.6, 0.4]) * _penalty(au5, threshold=0.5),
    }

    best_label = max(emotion_scores, key=emotion_scores.__getitem__)
    best_score = emotion_scores[best_label]
    second_best = sorted(emotion_scores.values(), reverse=True)[1]

    if best_score < config.EMOTION_INTENSITY_THRESHOLD:
        return "neutral", 0.0

    # Require a confidence margin so weakly separated scores default to neutral.
    if (best_score - second_best) < config.EMOTION_NEUTRAL_HYSTERESIS:
        return "neutral", 0.0

    return best_label, float(np.clip(best_score, 0.0, 1.0))


def _weighted(values: list, weights: list) -> float:
    """Weighted average of AU scores."""
    return sum(v * w for v, w in zip(values, weights))


def _penalty(au_value: float, threshold: float) -> float:
    """
    Return a multiplicative penalty (0–1) that suppresses an emotion
    when a contradictory AU is too strong.
    e.g., anger shouldn't fire if brow-raise (AU2) is high.
    """
    if au_value >= threshold:
        penalty = 1.0 - (au_value - threshold) / (1.0 - threshold + 1e-6)
        return float(np.clip(penalty, 0.0, 1.0))
    return 1.0


# ─── Main Emotion Engine (with smoothing) ────────────────────────────────────

class EmotionEngine:
    """
    Full emotion detection pipeline with temporal smoothing.

    Call update(face_result) once per frame. Returns a smoothed EmotionVector.

    Smoothing prevents jarring emotion switches mid-phrase:
    scores are averaged over a rolling window (EMOTION_SMOOTHING_FRAMES).
    """

    def __init__(
        self,
        smoothing_frames: int = config.EMOTION_SMOOTHING_FRAMES,
        calibration_frames: int = config.EMOTION_CALIBRATION_FRAMES,
    ) -> None:
        self._scorer = ActionUnitScorer()
        self._smoothing_frames = smoothing_frames
        self._calibration_frames = calibration_frames

        # Rolling history of AU scores — one dict per frame
        self._history: deque = deque(maxlen=smoothing_frames)
        self._baseline_au: Dict[str, float] = {}
        self._baseline_count = 0

        logger.info(
            f"EmotionEngine initialized (smoothing={smoothing_frames} frames, "
            f"calibration={calibration_frames} frames)."
        )

    def update(self, face: FaceResult) -> EmotionVector:
        """
        Process one frame's FaceResult and return a smoothed EmotionVector.

        Args:
            face: FaceResult from FaceTracker.process()

        Returns:
            EmotionVector with smoothed label and intensity.
        """
        raw_scores = self._scorer.score(face)

        # Learn per-user neutral baseline at startup to suppress persistent false positives.
        if self._baseline_count < self._calibration_frames:
            self._accumulate_baseline(raw_scores)
            self._history.append(raw_scores)
            return EmotionVector(label="neutral", intensity=0.0, au_scores=self._average_scores())

        calibrated_scores = self._apply_baseline(raw_scores)
        self._history.append(calibrated_scores)

        # Average AU scores across the rolling window
        smoothed = self._average_scores()

        label, intensity = classify_emotion(smoothed)

        return EmotionVector(
            label=label,
            intensity=intensity,
            au_scores=smoothed,
        )

    def get_last(self) -> EmotionVector:
        """Return the most recent smoothed emotion without processing a new frame."""
        if not self._history:
            return EmotionVector(label="neutral", intensity=0.0, au_scores={})
        smoothed = self._average_scores()
        label, intensity = classify_emotion(smoothed)
        return EmotionVector(label=label, intensity=intensity, au_scores=smoothed)

    def reset(self) -> None:
        """Clear smoothing history."""
        self._history.clear()
        self._baseline_au.clear()
        self._baseline_count = 0

    def _average_scores(self) -> Dict[str, float]:
        """Average AU scores across all frames in the rolling window."""
        if not self._history:
            return {}
        all_keys = self._history[0].keys()
        return {
            key: float(np.mean([frame.get(key, 0.0) for frame in self._history]))
            for key in all_keys
        }

    def _accumulate_baseline(self, scores: Dict[str, float]) -> None:
        """Accumulate AU baseline during startup neutral calibration."""
        if not self._baseline_au:
            self._baseline_au = {k: 0.0 for k in scores.keys()}
        self._baseline_count += 1
        for k, v in scores.items():
            self._baseline_au[k] += float(v)

    def _apply_baseline(self, scores: Dict[str, float]) -> Dict[str, float]:
        """Subtract learned neutral baseline from raw AU scores."""
        if self._baseline_count <= 0:
            return scores

        baseline = {k: self._baseline_au.get(k, 0.0) / self._baseline_count for k in scores.keys()}
        adjusted = {}
        for k, v in scores.items():
            adjusted[k] = float(np.clip(v - baseline[k], 0.0, 1.0))
        return adjusted
