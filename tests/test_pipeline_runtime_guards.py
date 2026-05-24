"""
ToneSpeech — Runtime guard tests

Validates defensive behaviors introduced for buffering and audio playback.
"""

import time

import numpy as np

import config

from pipeline.asl_recognizer import ASLRecognizer
from pipeline.audio_router import AudioRouter


def test_asl_force_emit_after_max_buffer_age(monkeypatch):
    monkeypatch.setattr(config, "ASL_CLASSIFIER_PATH", "C:/does-not-exist/asl_classifier.pkl")
    monkeypatch.setattr(config, "ASL_CLASSIFIER_LABELS_PATH", "C:/does-not-exist/asl_labels.json")
    monkeypatch.setattr(config, "ASL_STABLE_FRAMES", 1)
    monkeypatch.setattr(config, "ASL_SINGLE_WORD_PAUSE_SECONDS", 999.0)
    monkeypatch.setattr(config, "ASL_PHRASE_PAUSE_SECONDS", 999.0)
    monkeypatch.setattr(config, "ASL_MAX_BUFFER_AGE_SECONDS", 0.01)

    rec = ASLRecognizer(enable_rule_fallback=True)
    assert rec.load_model() is True

    feature = np.zeros(63, dtype=np.float32)
    rec.update(feature, gesture="hello")

    # Simulate a long-running buffer to trigger the max-age fallback.
    rec._buffer_start_time = time.time() - 1.0

    phrase = rec.update(None)
    assert phrase is not None
    assert phrase.gloss == ["hello"]


def test_audio_router_tiny_payload_is_ignored(monkeypatch):
    router = AudioRouter()

    calls = {"played": False}

    def fake_play(*args, **kwargs):
        calls["played"] = True

    monkeypatch.setattr("sounddevice.play", fake_play)

    # Tiny non-WAV payload should be treated as too small PCM and skipped.
    router._play_now(b"1234")
    assert calls["played"] is False
