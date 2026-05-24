"""ToneSpeech — ASL Recognizer Unit Tests (v2).

These tests target the current ASLRecognizer implementation:
- Rule-based landmark prediction (_rule_based_predict)
- Stability gating + dedup lock
- Phrase buffering (pause + max-buffer-age force emit)
"""

import time

import numpy as np

import config
from pipeline.asl_recognizer import ASLRecognizer, _rule_based_predict


def _make_rule_landmarks(
    *,
    thumb: bool,
    index: bool,
    middle: bool,
    ring: bool,
    pinky: bool,
) -> np.ndarray:
    """Create synthetic landmarks that reliably trigger rule-based extension checks.

    The rule engine determines finger extension from joint angles at:
      thumb:  angle(2,3,4)
      index:  angle(5,6,7)
      middle: angle(9,10,11)
      ring:   angle(13,14,15)
      pinky:  angle(17,18,19)

    For an extended finger we create a straight chain (≈180°).
    For a curled finger we create a right-angle bend (≈90°).
    """
    joints = np.zeros((21, 3), dtype=np.float32)

    def _set_finger(mcp: int, pip: int, dip: int, tip: int, x: float, extended: bool) -> None:
        joints[mcp] = [x, 0.0, 0.0]
        joints[pip] = [x, 1.0, 0.0]
        if extended:
            joints[dip] = [x, 2.0, 0.0]
            joints[tip] = [x, 3.0, 0.0]
        else:
            joints[dip] = [x + 1.0, 1.0, 0.0]
            joints[tip] = [x + 1.0, 0.5, 0.0]

    # Thumb: use MCP=2, IP=3, TIP=4 (angle measured at 3)
    joints[2] = [-2.0, 0.0, 0.0]
    joints[3] = [-2.0, 1.0, 0.0]
    joints[4] = ([-2.0, 2.0, 0.0] if thumb else [-1.0, 1.0, 0.0])

    _set_finger(5, 6, 7, 8,  -1.0, index)
    _set_finger(9, 10, 11, 12, 0.0,  middle)
    _set_finger(13, 14, 15, 16, 1.0, ring)
    _set_finger(17, 18, 19, 20, 2.0, pinky)

    return joints.reshape(-1)


def _prime_rules_backend(monkeypatch) -> ASLRecognizer:
    """Create an ASLRecognizer forced into rules backend (no ML model required)."""
    monkeypatch.setattr(config, "ASL_CLASSIFIER_PATH", "C:/does-not-exist/asl_classifier.pkl")
    monkeypatch.setattr(config, "ASL_CLASSIFIER_LABELS_PATH", "C:/does-not-exist/asl_labels.json")
    rec = ASLRecognizer(enable_rule_fallback=True)
    assert rec.load_model() is True
    assert rec.active_backend in ("rules", "ml_classifier")
    return rec


def test_rule_predict_open_hand():
    lm = _make_rule_landmarks(thumb=True, index=True, middle=True, ring=True, pinky=True)
    assert _rule_based_predict(lm) == "hello"


def test_rule_predict_thumbs_up():
    lm = _make_rule_landmarks(thumb=True, index=False, middle=False, ring=False, pinky=False)
    assert _rule_based_predict(lm) == "good"


def test_rule_predict_closed_fist():
    lm = _make_rule_landmarks(thumb=False, index=False, middle=False, ring=False, pinky=False)
    assert _rule_based_predict(lm) == "stop"


def test_rule_predict_no():
    lm = _make_rule_landmarks(thumb=False, index=True, middle=True, ring=False, pinky=True)
    assert _rule_based_predict(lm) == "no"


def test_stability_requires_consecutive_frames(monkeypatch):
    monkeypatch.setattr(config, "ASL_STABLE_FRAMES", 3)
    rec = _prime_rules_backend(monkeypatch)

    feature = np.zeros(63, dtype=np.float32)

    # Not stable yet.
    rec.update(feature, gesture="hello")
    assert rec.last_detected_word == ""
    rec.update(feature, gesture="hello")
    assert rec.last_detected_word == ""

    # Third consecutive match should pass stability.
    rec.update(feature, gesture="hello")
    assert rec.last_detected_word == "hello"


def test_dedup_lock_prevents_spam(monkeypatch):
    monkeypatch.setattr(config, "ASL_STABLE_FRAMES", 1)
    monkeypatch.setattr(config, "ASL_COOLDOWN_SECONDS", 999.0)
    monkeypatch.setattr(config, "ASL_SINGLE_WORD_PAUSE_SECONDS", 0.01)
    rec = _prime_rules_backend(monkeypatch)

    feature = np.zeros(63, dtype=np.float32)
    rec.update(feature, gesture="hello")
    rec.update(feature, gesture="hello")
    rec.update(feature, gesture="hello")

    time.sleep(0.02)
    phrase = rec.update(None)
    assert phrase is not None
    assert phrase.gloss == ["hello"]


def test_phrase_emits_after_pause(monkeypatch):
    monkeypatch.setattr(config, "ASL_STABLE_FRAMES", 1)
    monkeypatch.setattr(config, "ASL_SINGLE_WORD_PAUSE_SECONDS", 0.01)
    rec = _prime_rules_backend(monkeypatch)

    feature = np.zeros(63, dtype=np.float32)
    rec.update(feature, gesture="hello")

    time.sleep(0.02)
    phrase = rec.update(None)

    assert phrase is not None
    assert phrase.gloss == ["hello"]


def test_force_emit_after_max_buffer_age(monkeypatch):
    monkeypatch.setattr(config, "ASL_STABLE_FRAMES", 1)
    monkeypatch.setattr(config, "ASL_SINGLE_WORD_PAUSE_SECONDS", 999.0)
    monkeypatch.setattr(config, "ASL_PHRASE_PAUSE_SECONDS", 999.0)
    monkeypatch.setattr(config, "ASL_MAX_BUFFER_AGE_SECONDS", 0.01)
    rec = _prime_rules_backend(monkeypatch)

    feature = np.zeros(63, dtype=np.float32)
    rec.update(feature, gesture="hello")

    # Simulate an old buffer so force-emit triggers.
    rec._buffer_start_time = time.time() - 1.0
    phrase = rec.update(None)

    assert phrase is not None
    assert phrase.gloss == ["hello"]
