"""
ToneSpeech — Pipeline Orchestrator (v2)

Connects all modules and runs the real-time pipeline:
  Camera → Hand + Face Tracking → ASL Recognition → Emotion Engine
  → (phrase pause) → LLM Synthesis → TTS → Audio Router

Threading model:
  - Main thread:   Frame capture + MediaPipe inference (~30 fps)
  - Worker thread: LLM + TTS synthesis (triggered per phrase, ~1-3s)

Key v2 changes:
  - Simplified: no SSML, LLM outputs plain text + emotion → TTS directly
  - Better deduplication in ASL recognizer (no more sign spam)
  - Orpheus TTS integration (human-quality voice with emotion tags)
  - Cleaner status tracking
"""

import logging
import queue
import threading
import time
from dataclasses import dataclass, replace
from enum import Enum, auto
from typing import Callable, Optional

import numpy as np

import config
from pipeline.camera import CameraCapture
from pipeline.hand_tracker import HandTracker
from pipeline.face_tracker import FaceTracker
from pipeline.asl_recognizer import ASLRecognizer, PhraseResult
from pipeline.emotion_engine import EmotionEngine, EmotionVector
from pipeline.llm_synthesizer import LLMSynthesizer, SynthesisResult
from pipeline.tts_engine import TTSEngine
from pipeline.audio_router import AudioRouter

logger = logging.getLogger(__name__)


# ─── Status ──────────────────────────────────────────────────────────────────

class PipelineState(Enum):
    IDLE = auto()
    TRACKING = auto()
    SIGNING = auto()
    PROCESSING = auto()
    SPEAKING = auto()
    MUTED = auto()
    ERROR = auto()


@dataclass
class PipelineStatus:
    """Snapshot of pipeline state, consumed by the UI."""
    state: PipelineState = PipelineState.IDLE
    current_emotion: Optional[EmotionVector] = None
    last_sentence: str = ""
    last_phrase_gloss: str = ""
    current_sign_word: str = ""
    last_latency_ms: float = 0.0
    last_queue_delay_ms: float = 0.0
    last_synthesis_ms: float = 0.0
    hand_detected: bool = False
    face_detected: bool = False
    using_virtual_mic: bool = False
    error_message: str = ""


StatusCallback = Callable[[PipelineStatus], None]
FrameCallback = Callable[[np.ndarray], None]


# ─── Orchestrator ────────────────────────────────────────────────────────────

class Orchestrator:
    def __init__(self, enable_rule_fallback: bool = True) -> None:
        # Modules
        self.camera = CameraCapture()
        self.hand_tracker = HandTracker()
        self.face_tracker = FaceTracker()
        self.asl_recognizer = ASLRecognizer(enable_rule_fallback=enable_rule_fallback)

        # Emotion: try ML blendshapes first, fall back to AU geometry
        self._blendshape_engine = None
        self.emotion_engine = EmotionEngine()
        self._use_blendshape = False
        try:
            from pipeline.blendshape_emotion import BlendshapeEmotionEngine
            self._blendshape_engine = BlendshapeEmotionEngine()
            if self._blendshape_engine.is_ready:
                self._use_blendshape = True
                logger.info("Emotion: ML blendshape engine active.")
            else:
                logger.info("Emotion: AU geometry fallback.")
        except Exception:
            logger.info("Emotion: AU geometry fallback (blendshape unavailable).")

        self.llm_synthesizer = LLMSynthesizer()
        self.tts_engine = TTSEngine()
        self.audio_router = AudioRouter()

        # State
        self._status = PipelineStatus()
        self._muted = False
        self._running = False

        # Threading
        self._stop_event = threading.Event()
        self._main_thread: Optional[threading.Thread] = None
        self._synthesis_queue: queue.Queue[PhraseResult] = queue.Queue(maxsize=1)
        self._synthesis_thread: Optional[threading.Thread] = None
        self._status_lock = threading.Lock()

        # Callbacks
        self.on_status_update: Optional[StatusCallback] = None
        self.on_frame: Optional[FrameCallback] = None

    # ─── Public API ──────────────────────────────────────────────────────

    def start(self, load_model: bool = True, require_asl_model: bool = True) -> None:
        if self._running:
            return

        logger.info("Starting ToneSpeech pipeline...")

        if load_model:
            model_loaded = self.asl_recognizer.load_model()
            if require_asl_model and not model_loaded:
                raise RuntimeError(
                    "ASL model required but not loaded. "
                    "See tools/collect_data.py + tools/train_classifier.py"
                )

        self.camera.start()
        self._stop_event.clear()
        self._running = True

        self._synthesis_thread = threading.Thread(
            target=self._synthesis_worker, daemon=True, name="SynthesisThread"
        )
        self._synthesis_thread.start()

        self._main_thread = threading.Thread(
            target=self._main_loop, daemon=True, name="PipelineMain"
        )
        self._main_thread.start()

        self._status.using_virtual_mic = self.audio_router.is_using_virtual_mic
        if self.asl_recognizer.recognition_disabled_reason:
            self._status.error_message = self.asl_recognizer.recognition_disabled_reason
        logger.info(
            f"Pipeline started. ASL={self.asl_recognizer.active_backend}, "
            f"TTS={self.tts_engine.backend}"
        )

    def stop(self) -> None:
        logger.info("Stopping pipeline...")
        self._stop_event.set()
        self._running = False
        self.camera.stop()
        self.hand_tracker.close()
        self.face_tracker.close()
        if self._blendshape_engine:
            self._blendshape_engine.close()
        if self._main_thread:
            self._main_thread.join(timeout=5.0)
        if self._synthesis_thread:
            self._synthesis_thread.join(timeout=5.0)
        logger.info("Pipeline stopped.")

    def toggle_mute(self) -> bool:
        self._muted = not self._muted
        if self._muted:
            self.asl_recognizer.reset()
            self.emotion_engine.reset()
            if self._blendshape_engine:
                self._blendshape_engine.reset()
            self._update_state(PipelineState.MUTED)
        else:
            self._update_state(PipelineState.TRACKING)
        return self._muted

    def play_voice_test(self, text: str, emotion_label: str = "neutral") -> None:
        result = self.tts_engine.synthesize(text=text, emotion=emotion_label)
        if result.used_mock_audio:
            self._set_fields(error_message=result.warning)
        self.audio_router.play(result.audio_data, blocking=False)

    @property
    def status(self) -> PipelineStatus:
        with self._status_lock:
            return replace(self._status)

    # ─── Main Loop ───────────────────────────────────────────────────────

    def _main_loop(self) -> None:
        self._update_state(PipelineState.TRACKING)

        while not self._stop_event.is_set():
            frame = self.camera.get_frame()
            if frame is None:
                time.sleep(0.005)
                continue

            if self._muted:
                if self.on_frame:
                    self.on_frame(frame)
                continue

            # ── Hand tracking ────────────────────────────────────────────
            hand_result = self.hand_tracker.process(frame, draw_skeleton=True)
            self._set_fields(hand_detected=hand_result is not None)

            feature_vector = None
            raw_landmarks = None
            if hand_result is not None:
                feature_vector = self.hand_tracker.extract_feature_vector(hand_result)
                # Also extract raw landmarks for rule-based fallback
                coords = hand_result.landmarks_world.copy()
                coords -= coords[0]  # wrist-center
                max_val = np.max(np.abs(coords))
                if max_val > 0:
                    coords /= max_val
                raw_landmarks = coords.flatten()  # (63,)

            # ── Face + Emotion ───────────────────────────────────────────
            if self._use_blendshape and self._blendshape_engine:
                emotion = self._blendshape_engine.update(frame)
                face_result = self.face_tracker.process(frame, draw_mesh=False)
                self._set_fields(face_detected=face_result is not None)
                if emotion is not None:
                    self._set_fields(current_emotion=emotion)
            else:
                face_result = self.face_tracker.process(frame, draw_mesh=False)
                self._set_fields(face_detected=face_result is not None)
                if face_result is not None:
                    emotion = self.emotion_engine.update(face_result)
                    self._set_fields(current_emotion=emotion)

            # ── ASL Recognition ──────────────────────────────────────────
            mp_gesture = hand_result.gesture if hand_result is not None else None
            phrase = self.asl_recognizer.update(
                feature_vector=feature_vector,
                gesture=mp_gesture,
                raw_landmarks=raw_landmarks,
            )
            self._set_fields(current_sign_word=self.asl_recognizer.last_detected_word)

            # Update state
            if hand_result is not None:
                self._update_state(PipelineState.SIGNING)
            elif self.status.state not in (PipelineState.PROCESSING, PipelineState.SPEAKING):
                self._update_state(PipelineState.TRACKING)

            # ── Phrase → synthesis queue ──────────────────────────────────
            if phrase is not None:
                snapshot = self.status
                if snapshot.current_emotion is not None:
                    phrase.emotion_label = snapshot.current_emotion.label
                    phrase.emotion_intensity = snapshot.current_emotion.intensity

                self._set_fields(
                    last_phrase_gloss=phrase.as_string(),
                    current_sign_word="",
                )
                self._update_state(PipelineState.PROCESSING)
                logger.info(f"Phrase → synthesis: {phrase.as_string()}")

                try:
                    self._synthesis_queue.put_nowait(phrase)
                except queue.Full:
                    try:
                        self._synthesis_queue.get_nowait()
                    except queue.Empty:
                        pass
                    self._synthesis_queue.put_nowait(phrase)

            # ── Send frame to UI ─────────────────────────────────────────
            if self.on_frame:
                self.on_frame(frame)
            self._publish_status()

    # ─── Synthesis Worker ────────────────────────────────────────────────

    def _synthesis_worker(self) -> None:
        while not self._stop_event.is_set():
            try:
                phrase: PhraseResult = self._synthesis_queue.get(timeout=0.5)
            except queue.Empty:
                continue

            t_start = time.perf_counter()
            queue_delay_ms = max(0.0, (time.time() - phrase.timestamp) * 1000)

            # ── LLM: gloss → English sentence ────────────────────────────
            logger.info(f"LLM: {phrase.as_string()} (emotion={phrase.emotion_label})")
            synthesis: SynthesisResult = self.llm_synthesizer.synthesize(
                gloss_sequence=phrase.gloss,
                emotion_label=phrase.emotion_label,
                emotion_intensity=phrase.emotion_intensity,
            )

            if synthesis.fallback_used:
                self._set_fields(error_message=f"llm_fallback:{synthesis.fallback_reason}")
            else:
                self._set_fields(error_message="")

            logger.info(f"LLM → \"{synthesis.sentence}\" ({synthesis.latency_ms:.0f}ms)")

            # ── TTS: sentence → WAV audio ────────────────────────────────
            tts_result = self.tts_engine.synthesize(
                text=synthesis.sentence,
                emotion=synthesis.emotion_label,
            )

            if tts_result.used_mock_audio:
                self._set_fields(error_message=tts_result.warning)

            synthesis_ms = (time.perf_counter() - t_start) * 1000
            total_ms = queue_delay_ms + synthesis_ms

            self._set_fields(
                last_sentence=synthesis.sentence,
                last_queue_delay_ms=queue_delay_ms,
                last_synthesis_ms=synthesis_ms,
                last_latency_ms=total_ms,
            )

            logger.info(
                f"Latency: queue={queue_delay_ms:.0f}ms "
                f"synth={synthesis_ms:.0f}ms total={total_ms:.0f}ms "
                f"(tts={tts_result.backend})"
            )

            # ── Play audio ───────────────────────────────────────────────
            self._update_state(PipelineState.SPEAKING)
            self.audio_router.play(tts_result.audio_data, blocking=True)
            time.sleep(config.SYNTHESIS_MIN_GAP_SECONDS)
            self._update_state(PipelineState.TRACKING)

    # ─── Status Helpers ──────────────────────────────────────────────────

    def _update_state(self, state: PipelineState) -> None:
        with self._status_lock:
            self._status.state = state
        self._publish_status()

    def _set_fields(self, **kwargs) -> None:
        with self._status_lock:
            for k, v in kwargs.items():
                setattr(self._status, k, v)

    def _publish_status(self) -> None:
        cb = self.on_status_update
        if cb is None:
            return
        with self._status_lock:
            snapshot = replace(self._status)
        cb(snapshot)
