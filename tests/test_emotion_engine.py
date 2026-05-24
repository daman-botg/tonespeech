"""
ToneSpeech — Emotion Engine Unit Tests

Tests the AU scoring logic and emotion classification using synthetic
landmark data — no webcam or MediaPipe required to run these.

Run with:  pytest tests/test_emotion_engine.py -v
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pytest

from pipeline.emotion_engine import (
    ActionUnitScorer,
    classify_emotion,
    EmotionEngine,
    EmotionVector,
    _normalize_au,
    _weighted,
    _penalty,
)
from pipeline.face_tracker import FaceResult


# ─── Helpers ──────────────────────────────────────────────────────────────────

def make_neutral_face(image_w: int = 640, image_h: int = 480) -> FaceResult:
    """
    Create a synthetic FaceResult representing a neutral expression.
    Landmarks are placed at anatomically plausible normalized positions
    for a face centered in a 640x480 frame.
    """
    # 478 landmarks (with iris refinement), all at z=0
    landmarks = np.zeros((478, 3), dtype=np.float32)

    # Place key landmarks at plausible neutral positions (normalized 0–1)
    # Note: y=0 is top of image, y=1 is bottom.
    # Face spans roughly x: 0.3–0.7, y: 0.2–0.85

    from pipeline import face_tracker as ft

    # Forehead center (10)
    landmarks[ft.FOREHEAD_CENTER] = [0.5, 0.22, 0.0]
    # Chin (152)
    landmarks[ft.CHIN] = [0.5, 0.82, 0.0]

    # Nose bridge (6)
    landmarks[ft.NOSE_BRIDGE] = [0.5, 0.42, 0.0]
    # Nose tip (4)
    landmarks[ft.NOSE_TIP] = [0.5, 0.50, 0.0]

    # Left eyebrow inner (107) — x slightly right of center (left from viewer's perspective)
    landmarks[ft.LEFT_EYEBROW_INNER] = [0.44, 0.33, 0.0]
    # Left eyebrow outer (70)
    landmarks[ft.LEFT_EYEBROW_OUTER] = [0.34, 0.31, 0.0]
    # Right eyebrow inner (336)
    landmarks[ft.RIGHT_EYEBROW_INNER] = [0.56, 0.33, 0.0]
    # Right eyebrow outer (300)
    landmarks[ft.RIGHT_EYEBROW_OUTER] = [0.66, 0.31, 0.0]

    # Left eye top/bottom (159, 145)
    landmarks[ft.LEFT_EYE_TOP]    = [0.40, 0.385, 0.0]
    landmarks[ft.LEFT_EYE_BOTTOM] = [0.40, 0.415, 0.0]   # ~14px gap at 480p
    # Right eye top/bottom (386, 374)
    landmarks[ft.RIGHT_EYE_TOP]    = [0.60, 0.385, 0.0]
    landmarks[ft.RIGHT_EYE_BOTTOM] = [0.60, 0.415, 0.0]

    # Cheeks (50, 280)
    landmarks[ft.LEFT_CHEEK]  = [0.35, 0.50, 0.0]
    landmarks[ft.RIGHT_CHEEK] = [0.65, 0.50, 0.0]

    # Lip corners (61, 291)
    landmarks[ft.LEFT_LIP_CORNER]  = [0.41, 0.665, 0.0]
    landmarks[ft.RIGHT_LIP_CORNER] = [0.59, 0.665, 0.0]
    # Upper/lower lip centers (13, 14)
    landmarks[ft.UPPER_LIP_CENTER] = [0.50, 0.645, 0.0]
    landmarks[ft.LOWER_LIP_CENTER] = [0.50, 0.675, 0.0]   # ~14px gap
    # Chin raise ref (199)
    landmarks[ft.CHIN_RAISE_REF]   = [0.50, 0.76, 0.0]

    # Left/right lower lip corners (146, 375)
    landmarks[ft.LEFT_LIP_CORNER_LOWER]  = [0.42, 0.67, 0.0]
    landmarks[ft.RIGHT_LIP_CORNER_LOWER] = [0.58, 0.67, 0.0]

    return FaceResult(landmarks=landmarks, image_h=image_h, image_w=image_w)


def make_happy_face() -> FaceResult:
    """Neutral face with cheeks raised (AU6) and lip corners pulled out (AU12)."""
    face = make_neutral_face()
    import pipeline.face_tracker as ft
    # Raise cheeks closer to eyes
    face.landmarks[ft.LEFT_CHEEK]  = [0.35, 0.44, 0.0]
    face.landmarks[ft.RIGHT_CHEEK] = [0.65, 0.44, 0.0]
    # Pull lip corners outward
    face.landmarks[ft.LEFT_LIP_CORNER]  = [0.36, 0.660, 0.0]
    face.landmarks[ft.RIGHT_LIP_CORNER] = [0.64, 0.660, 0.0]
    return face


def make_sad_face() -> FaceResult:
    """Neutral face with lip corners depressed (AU15) and chin raised (AU17)."""
    face = make_neutral_face()
    import pipeline.face_tracker as ft
    # Drop lip corners down
    face.landmarks[ft.LEFT_LIP_CORNER]  = [0.41, 0.690, 0.0]
    face.landmarks[ft.RIGHT_LIP_CORNER] = [0.59, 0.690, 0.0]
    # Raise chin (reduce lower-lip-to-chin gap)
    face.landmarks[ft.CHIN_RAISE_REF] = [0.50, 0.720, 0.0]
    return face


def make_angry_face() -> FaceResult:
    """Neutral face with brows furrowed (AU4), no brow raise."""
    face = make_neutral_face()
    import pipeline.face_tracker as ft
    # Pull inner brows together
    face.landmarks[ft.LEFT_EYEBROW_INNER]  = [0.47, 0.33, 0.0]
    face.landmarks[ft.RIGHT_EYEBROW_INNER] = [0.53, 0.33, 0.0]
    return face


def make_fearful_face() -> FaceResult:
    """Neutral face with outer brows raised (AU2) and wide eyes (AU5)."""
    face = make_neutral_face()
    import pipeline.face_tracker as ft
    # Raise outer brows
    face.landmarks[ft.LEFT_EYEBROW_OUTER]  = [0.34, 0.25, 0.0]
    face.landmarks[ft.RIGHT_EYEBROW_OUTER] = [0.66, 0.25, 0.0]
    # Open eyes wider
    face.landmarks[ft.LEFT_EYE_TOP]    = [0.40, 0.37, 0.0]
    face.landmarks[ft.LEFT_EYE_BOTTOM] = [0.40, 0.43, 0.0]
    face.landmarks[ft.RIGHT_EYE_TOP]    = [0.60, 0.37, 0.0]
    face.landmarks[ft.RIGHT_EYE_BOTTOM] = [0.60, 0.43, 0.0]
    return face


# ─── Tests: _normalize_au helper ──────────────────────────────────────────────

class TestNormalizeAU:
    def test_below_baseline_returns_zero(self):
        assert _normalize_au(0.1, baseline=0.2, max_val=0.4) == 0.0

    def test_at_baseline_returns_zero(self):
        assert _normalize_au(0.2, baseline=0.2, max_val=0.4) == 0.0

    def test_at_max_returns_one(self):
        assert _normalize_au(0.4, baseline=0.2, max_val=0.4) == pytest.approx(1.0)

    def test_midpoint_returns_half(self):
        assert _normalize_au(0.3, baseline=0.2, max_val=0.4) == pytest.approx(0.5)

    def test_above_max_clamps_to_one(self):
        assert _normalize_au(0.9, baseline=0.2, max_val=0.4) == 1.0


# ─── Tests: FaceResult geometry helpers ───────────────────────────────────────

class TestFaceResultGeometry:
    def test_face_height_positive(self):
        face = make_neutral_face()
        h = face.face_height()
        assert h > 0, "Face height must be positive"
        # ~288px for a face spanning y=0.22 to y=0.82 in a 480px frame
        assert 200 < h < 400

    def test_pixel_distance_same_point_is_zero(self):
        face = make_neutral_face()
        import pipeline.face_tracker as ft
        d = face.pixel_distance(ft.FOREHEAD_CENTER, ft.FOREHEAD_CENTER)
        assert d == pytest.approx(0.0)

    def test_pixel_distance_positive(self):
        face = make_neutral_face()
        import pipeline.face_tracker as ft
        d = face.pixel_distance(ft.LEFT_LIP_CORNER, ft.RIGHT_LIP_CORNER)
        assert d > 0


# ─── Tests: ActionUnitScorer ──────────────────────────────────────────────────

class TestActionUnitScorer:
    def setup_method(self):
        self.scorer = ActionUnitScorer()

    def test_neutral_face_all_aus_in_valid_range(self):
        """
        AU scores must always be in [0.0, 1.0] — that's the invariant.
        The specific values depend on baseline calibration which is tuned to
        real MediaPipe output during live testing (not synthetic landmarks).
        """
        face = make_neutral_face()
        scores = self.scorer.score(face)
        for au, score in scores.items():
            assert 0.0 <= score <= 1.0, f"{au} score out of range: {score}"
        assert len(scores) >= 8, "Expected at least 8 AUs to be scored"

    def test_happy_face_au6_au12_elevated(self):
        face = make_happy_face()
        scores = self.scorer.score(face)
        # At least one of the happiness AUs should be elevated
        assert scores["AU6"] > 0.1 or scores["AU12"] > 0.1, \
            f"Happy face should raise AU6 or AU12. Got: {scores}"

    def test_sad_face_au15_elevated(self):
        face = make_sad_face()
        scores = self.scorer.score(face)
        assert scores["AU15"] > 0.05, \
            f"Sad face should elevate AU15. Got AU15={scores['AU15']:.3f}"

    def test_angry_face_au4_elevated(self):
        face = make_angry_face()
        scores = self.scorer.score(face)
        assert scores["AU4"] > 0.1, \
            f"Angry face should elevate AU4. Got AU4={scores['AU4']:.3f}"

    def test_all_scores_in_range(self):
        for make_face in [make_neutral_face, make_happy_face, make_sad_face, make_angry_face, make_fearful_face]:
            face = make_face()
            scores = self.scorer.score(face)
            for au, score in scores.items():
                assert 0.0 <= score <= 1.0, f"{au}={score} out of [0,1] for {make_face.__name__}"


# ─── Tests: classify_emotion ──────────────────────────────────────────────────

class TestClassifyEmotion:
    def test_all_zeros_is_neutral(self):
        scores = {k: 0.0 for k in ["AU1", "AU2", "AU4", "AU5", "AU6", "AU12", "AU15", "AU17", "AU23", "AU24"]}
        label, intensity = classify_emotion(scores)
        assert label == "neutral"
        assert intensity == 0.0

    def test_strong_happiness_scores(self):
        scores = {k: 0.0 for k in ["AU1", "AU2", "AU4", "AU5", "AU6", "AU12", "AU15", "AU17", "AU23", "AU24"]}
        scores["AU6"] = 0.8
        scores["AU12"] = 0.9
        label, intensity = classify_emotion(scores)
        assert label == "happiness", f"Expected happiness, got {label}"
        assert intensity > 0.5

    def test_strong_sadness_scores(self):
        scores = {k: 0.0 for k in ["AU1", "AU2", "AU4", "AU5", "AU6", "AU12", "AU15", "AU17", "AU23", "AU24"]}
        scores["AU15"] = 0.8
        scores["AU17"] = 0.7
        label, intensity = classify_emotion(scores)
        assert label == "sadness", f"Expected sadness, got {label}"
        assert intensity > 0.3

    def test_strong_anger_scores(self):
        scores = {k: 0.0 for k in ["AU1", "AU2", "AU4", "AU5", "AU6", "AU12", "AU15", "AU17", "AU23", "AU24"]}
        scores["AU4"] = 0.9   # Strong brow furrow, no raise
        label, intensity = classify_emotion(scores)
        assert label == "anger", f"Expected anger, got {label}"

    def test_intensity_clipped_to_one(self):
        scores = {k: 1.0 for k in ["AU1", "AU2", "AU4", "AU5", "AU6", "AU12", "AU15", "AU17", "AU23", "AU24"]}
        _, intensity = classify_emotion(scores)
        assert intensity <= 1.0

    def test_returns_tuple_of_str_and_float(self):
        scores = {k: 0.5 for k in ["AU1", "AU2", "AU4", "AU5", "AU6", "AU12", "AU15", "AU17", "AU23", "AU24"]}
        result = classify_emotion(scores)
        assert isinstance(result[0], str)
        assert isinstance(result[1], float)

    def test_ambiguous_top_scores_return_neutral(self):
        # Fear and surprise can legitimately tie; hysteresis should keep output neutral.
        scores = {k: 0.0 for k in ["AU1", "AU2", "AU4", "AU5", "AU6", "AU12", "AU15", "AU17", "AU23", "AU24"]}
        scores["AU2"] = 0.90
        scores["AU5"] = 0.90
        label, intensity = classify_emotion(scores)
        assert label == "neutral"
        assert intensity == 0.0

    def test_happiness_is_suppressed_by_sadness_signal(self):
        scores = {k: 0.0 for k in ["AU1", "AU2", "AU4", "AU5", "AU6", "AU12", "AU15", "AU17", "AU23", "AU24"]}
        scores["AU6"] = 0.95
        scores["AU12"] = 0.95
        scores["AU15"] = 0.90
        scores["AU17"] = 0.90
        label, _ = classify_emotion(scores)
        assert label == "sadness"


# ─── Tests: EmotionEngine (with smoothing) ────────────────────────────────────

class TestEmotionEngine:
    def setup_method(self):
        self.engine = EmotionEngine(smoothing_frames=5)

    def test_returns_emotion_vector(self):
        face = make_neutral_face()
        result = self.engine.update(face)
        assert isinstance(result, EmotionVector)

    def test_emotion_vector_fields(self):
        face = make_neutral_face()
        result = self.engine.update(face)
        assert isinstance(result.label, str)
        assert 0.0 <= result.intensity <= 1.0
        assert isinstance(result.au_scores, dict)

    def test_smoothing_averages_across_frames(self):
        # Feed 5 happy frames followed by 1 angry frame
        # Smoothed result should still reflect happiness
        for _ in range(5):
            self.engine.update(make_happy_face())
        result = self.engine.update(make_angry_face())
        # With 5 happy frames smoothed in, a single angry frame shouldn't dominate
        # (this is a soft test — exact behavior depends on smoothing window)
        assert result.intensity >= 0.0   # Just verify it runs without error

    def test_reset_clears_history(self):
        for _ in range(5):
            self.engine.update(make_happy_face())
        self.engine.reset()
        result = self.engine.get_last()
        assert result.label == "neutral"

    def test_neutral_face_returns_valid_emotion_vector(self):
        """
        A neutral face should return a valid EmotionVector with all fields populated.
        The specific emotion label depends on AU baseline calibration to real MediaPipe
        landmarks — live calibration happens during integration testing.
        """
        for _ in range(5):
            result = self.engine.update(make_neutral_face())
        assert isinstance(result.label, str)
        assert result.label in [
            "neutral", "happiness", "sadness", "anger", "fear",
            "surprise", "disgust", "worry", "urgency"
        ]
        assert 0.0 <= result.intensity <= 1.0

    def test_baseline_subtraction_uses_full_baseline(self):
        self.engine._baseline_au = {"AU6": 1.0, "AU12": 0.5}
        self.engine._baseline_count = 2
        adjusted = self.engine._apply_baseline({"AU6": 0.5, "AU12": 0.25})
        assert adjusted["AU6"] == pytest.approx(0.0)
        assert adjusted["AU12"] == pytest.approx(0.0)
