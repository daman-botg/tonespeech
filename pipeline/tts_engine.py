"""
ToneSpeech — TTS Engine (v2)

Backend priority:
  1. Kokoro-ONNX  (local, free, primary)
     - 82M parameters, ~0.5-2s latency on CPU
     - Multiple voices with emotion-mapped selection
     - Requires: pip install kokoro-onnx soundfile

  2. Azure Neural TTS  (cloud, requires API key)
     - SSML with mstts:express-as style expressions

  3. Mock  (silent, for dev/testing)

Note: Orpheus TTS (orpheus-speech) is supported but NOT recommended
alongside Kokoro due to vLLM requiring numpy<2.0 which conflicts with
kokoro-onnx requiring numpy>=2.0. Install in a separate venv if needed.

Emotion Mapping:
  - Kokoro:  voice + speed selection per emotion
  - Azure:   SSML express-as style attributes
"""

from __future__ import annotations

import io
import logging
import struct
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import config

logger = logging.getLogger(__name__)


# ─── Result ──────────────────────────────────────────────────────────────────

@dataclass
class TTSResult:
    """Output from one TTS synthesis call."""
    audio_data: bytes
    duration_ms: float
    latency_ms: float
    used_mock_audio: bool = False
    warning: str = ""
    backend: str = "unknown"


# ─── WAV builder (no soundfile dependency) ─────────────────────────────────

def _numpy_to_wav(samples, sample_rate: int) -> bytes:
    """Convert a numpy float32 audio array to 16-bit PCM WAV bytes.
    Works without the soundfile package."""
    import numpy as np
    # Ensure 1D
    if hasattr(samples, 'numpy'):
        samples = samples.numpy()
    samples = np.asarray(samples, dtype=np.float32).flatten()
    # Clip and convert to int16
    samples = np.clip(samples, -1.0, 1.0)
    pcm = (samples * 32767).astype(np.int16)
    data_bytes = pcm.tobytes()
    data_sz = len(data_bytes)
    # Build WAV header
    header = struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF", 36 + data_sz, b"WAVE", b"fmt ",
        16, 1, 1, sample_rate, sample_rate * 2, 2, 16,
        b"data", data_sz,
    )
    return header + data_bytes


# ─── Orpheus TTS Backend ────────────────────────────────────────────────────

# Emotion → (Orpheus voice, emotion tags to prepend/append)
_ORPHEUS_EMOTION_MAP: dict[str, dict] = {
    "happiness": {"voice": "tara",  "prefix": "",        "suffix": ""},
    "sadness":   {"voice": "leah",  "prefix": "<sigh> ", "suffix": ""},
    "anger":     {"voice": "leo",   "prefix": "",        "suffix": ""},
    "fear":      {"voice": "leah",  "prefix": "<gasp> ", "suffix": ""},
    "urgency":   {"voice": "zac",   "prefix": "",        "suffix": ""},
    "surprise":  {"voice": "tara",  "prefix": "<gasp> ", "suffix": ""},
    "worry":     {"voice": "leah",  "prefix": "",        "suffix": " <sigh>"},
    "neutral":   {"voice": "tara",  "prefix": "",        "suffix": ""},
}


class _OrpheusEngine:
    """Wraps the orpheus-speech package for human-quality local TTS."""

    def __init__(self) -> None:
        self._model = None
        self.ready = False
        self._setup()

    def _setup(self) -> None:
        try:
            from orpheus_speech import OrpheusModel
        except ImportError:
            logger.info(
                "orpheus-speech not installed. For human-quality TTS, run: "
                "pip install orpheus-speech"
            )
            return

        try:
            logger.info("Loading Orpheus TTS model (this may take a minute on first run)...")
            self._model = OrpheusModel(
                model_name=config.ORPHEUS_MODEL,
                max_model_len=config.ORPHEUS_MAX_TOKENS,
            )
            self.ready = True
            logger.info("Orpheus TTS ready — human-quality voice with emotion tags.")
        except Exception as exc:
            logger.warning(f"Orpheus TTS init failed: {exc}")
            self._model = None

    def synthesize(self, text: str, emotion: str = "neutral") -> Optional[TTSResult]:
        """Synthesize text with emotion. Returns TTSResult or None."""
        if not self.ready or self._model is None:
            return None

        t0 = time.perf_counter()

        try:
            import numpy as np

            emotion_cfg = _ORPHEUS_EMOTION_MAP.get(
                emotion.lower(), _ORPHEUS_EMOTION_MAP["neutral"]
            )
            voice = emotion_cfg["voice"]
            tagged_text = f"{emotion_cfg['prefix']}{text}{emotion_cfg['suffix']}"

            # Generate audio using Orpheus
            audio_chunks = self._model.generate_speech(
                prompt=tagged_text,
                voice=voice,
            )

            # Collect all audio chunks
            all_samples = []
            for chunk in audio_chunks:
                if hasattr(chunk, 'numpy'):
                    all_samples.append(chunk.numpy())
                elif isinstance(chunk, np.ndarray):
                    all_samples.append(chunk)
                else:
                    all_samples.append(np.array(chunk, dtype=np.float32))

            if not all_samples:
                logger.warning("Orpheus returned no audio")
                return None

            samples = np.concatenate(all_samples)
            sample_rate = 24000  # Orpheus default

            # Convert to WAV bytes (no soundfile dependency)
            wav_bytes = _numpy_to_wav(samples, sample_rate)

            latency_ms = (time.perf_counter() - t0) * 1000
            duration_ms = (int(len(samples)) / float(sample_rate)) * 1000

            logger.info(
                f"Orpheus: voice={voice} emotion={emotion} "
                f"dur={duration_ms:.0f}ms latency={latency_ms:.0f}ms"
            )

            return TTSResult(
                audio_data=wav_bytes,
                duration_ms=duration_ms,
                latency_ms=latency_ms,
                backend="orpheus",
            )

        except Exception as exc:
            logger.error(f"Orpheus synthesis error: {exc}")
            return None


# ─── Kokoro Backend ──────────────────────────────────────────────────────────

_KOKORO_VOICE_MAP: dict[str, tuple[str, float]] = {
    "happiness": ("af_heart",  1.00),
    "sadness":   ("af_bella",  0.85),
    "anger":     ("am_adam",   1.05),
    "fear":      ("af_nicole", 0.90),
    "urgency":   ("af_sarah",  1.08),
    "surprise":  ("af_heart",  1.02),
    "worry":     ("af_bella",  0.90),
    "neutral":   ("af_heart",  0.95),
}


class _KokoroEngine:
    """Wraps kokoro-onnx for lightweight local TTS."""

    _MODEL_URLS = {
        "kokoro-v1.0.onnx": "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/kokoro-v1.0.onnx",
        "voices-v1.0.bin":  "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/voices-v1.0.bin",
    }

    def __init__(self) -> None:
        self._kokoro = None
        self.ready = False
        self._setup()

    def _setup(self) -> None:
        try:
            from kokoro_onnx import Kokoro
        except ImportError:
            logger.info(
                "kokoro-onnx not installed. For TTS: "
                "pip install kokoro-onnx soundfile"
            )
            return

        kokoro_dir = Path(config.KOKORO_MODEL_DIR)
        onnx_path = kokoro_dir / "kokoro-v1.0.onnx"
        voices_path = kokoro_dir / "voices-v1.0.bin"

        # Auto-download if missing
        if not onnx_path.exists() or not voices_path.exists():
            try:
                self._download_models(kokoro_dir, onnx_path, voices_path)
            except Exception as exc:
                logger.error(f"Kokoro model download failed: {exc}")
                return

        try:
            logger.info("Loading Kokoro TTS...")
            self._kokoro = Kokoro(str(onnx_path), str(voices_path))
            self.ready = True
            logger.info("Kokoro TTS ready.")
        except Exception as exc:
            logger.error(f"Kokoro load error: {exc}")

    def _download_models(self, dest_dir: Path, onnx_path: Path, voices_path: Path):
        dest_dir.mkdir(parents=True, exist_ok=True)
        files = {onnx_path: self._MODEL_URLS["kokoro-v1.0.onnx"],
                 voices_path: self._MODEL_URLS["voices-v1.0.bin"]}
        for path, url in files.items():
            if path.exists():
                continue
            logger.info(f"Downloading {path.name} (first-time setup)...")
            tmp = path.with_suffix(path.suffix + ".part")
            urllib.request.urlretrieve(url, str(tmp))
            tmp.rename(path)
            logger.info(f"Downloaded {path.name}")

    def synthesize(self, text: str, emotion: str = "neutral") -> Optional[TTSResult]:
        if not self.ready or self._kokoro is None:
            return None

        t0 = time.perf_counter()
        voice, speed = _KOKORO_VOICE_MAP.get(
            emotion.lower(), _KOKORO_VOICE_MAP["neutral"]
        )

        try:
            samples, sample_rate = self._kokoro.create(
                text, voice=voice, speed=speed, lang="en-us",
            )

            # Convert numpy samples to WAV bytes
            wav_bytes = _numpy_to_wav(samples, sample_rate)

            latency_ms = (time.perf_counter() - t0) * 1000
            duration_ms = (int(len(samples)) / float(sample_rate)) * 1000

            return TTSResult(
                audio_data=wav_bytes,
                duration_ms=duration_ms,
                latency_ms=latency_ms,
                backend="kokoro",
            )
        except Exception as exc:
            logger.error(f"Kokoro synthesis error: {exc}")
            return None


# ─── Azure Backend ───────────────────────────────────────────────────────────

_AZURE_STYLE_MAP: dict[str, str] = {
    "neutral":   "general",   "happiness": "cheerful",
    "sadness":   "sad",       "anger":     "angry",
    "fear":      "terrified", "urgency":   "excited",
    "surprise":  "excited",   "worry":     "hopeful",
}


class _AzureEngine:
    """Azure Neural TTS with SSML express-as styles."""

    def __init__(self) -> None:
        self._config = None
        self.ready = False
        self._setup()

    def _setup(self) -> None:
        if not config.AZURE_SPEECH_KEY or config.AZURE_SPEECH_KEY == "your_azure_speech_key_here":
            return
        try:
            import azure.cognitiveservices.speech as speechsdk
            cfg = speechsdk.SpeechConfig(
                subscription=config.AZURE_SPEECH_KEY,
                region=config.AZURE_SPEECH_REGION,
            )
            cfg.set_speech_synthesis_output_format(
                speechsdk.SpeechSynthesisOutputFormat.Riff24Khz16BitMonoPcm
            )
            self._config = cfg
            self.ready = True
            logger.info("Azure TTS ready (cloud fallback).")
        except Exception as exc:
            logger.warning(f"Azure TTS setup failed: {exc}")

    def synthesize(self, text: str, emotion: str = "neutral") -> Optional[TTSResult]:
        if not self.ready or self._config is None:
            return None
        import azure.cognitiveservices.speech as speechsdk

        style = _AZURE_STYLE_MAP.get(emotion.lower(), "general")
        ssml = (
            '<speak version="1.0" xmlns="http://www.w3.org/2001/10/synthesis" '
            'xmlns:mstts="http://www.w3.org/2001/mstts" xml:lang="en-US">'
            f'<voice name="{config.AZURE_VOICE_NAME}">'
            f'<mstts:express-as style="{style}">'
            f'{text}'
            f'</mstts:express-as></voice></speak>'
        )

        t0 = time.perf_counter()
        try:
            synth = speechsdk.SpeechSynthesizer(
                speech_config=self._config, audio_config=None
            )
            result = synth.speak_ssml_async(ssml).get()
            latency_ms = (time.perf_counter() - t0) * 1000

            if result.reason == speechsdk.ResultReason.SynthesizingAudioCompleted:
                audio = result.audio_data
                return TTSResult(
                    audio_data=audio,
                    duration_ms=(len(audio) / 48_000) * 1000,
                    latency_ms=latency_ms,
                    backend="azure",
                )
            logger.error(f"Azure TTS failed: {result.cancellation_details}")
            return None
        except Exception as exc:
            logger.error(f"Azure TTS error: {exc}")
            return None


# ─── Main TTS Engine ─────────────────────────────────────────────────────────

class TTSEngine:
    """
    TTS engine with automatic backend selection.
    Priority: orpheus → kokoro → azure → mock

    The backend is selected at startup based on what's installed.
    Use config.TTS_BACKEND to force a specific backend.
    """

    def __init__(self) -> None:
        self._orpheus: Optional[_OrpheusEngine] = None
        self._kokoro: Optional[_KokoroEngine] = None
        self._azure: Optional[_AzureEngine] = None
        self._backend: str = "none"
        self._setup()

    def _setup(self) -> None:
        forced = config.TTS_BACKEND.lower()

        # ── Try Orpheus (best quality) ────────────────────────────────────
        if forced in ("auto", "orpheus"):
            try:
                engine = _OrpheusEngine()
                if engine.ready:
                    self._orpheus = engine
                    self._backend = "orpheus"
                    logger.info("TTSEngine: Orpheus active (human-quality, emotion tags).")
                    if forced == "orpheus":
                        return
            except Exception as exc:
                logger.info(f"Orpheus not available: {exc}")

        # ── Try Kokoro (lightweight fallback) ─────────────────────────────
        if forced in ("auto", "kokoro") and self._backend != "orpheus":
            try:
                engine = _KokoroEngine()
                if engine.ready:
                    self._kokoro = engine
                    if self._backend == "none":
                        self._backend = "kokoro"
                    logger.info("TTSEngine: Kokoro available as fallback.")
                    if forced == "kokoro":
                        return
            except Exception as exc:
                logger.info(f"Kokoro not available: {exc}")

        # ── Try Azure (cloud fallback) ────────────────────────────────────
        if forced in ("auto", "azure") and self._backend == "none":
            try:
                engine = _AzureEngine()
                if engine.ready:
                    self._azure = engine
                    self._backend = "azure"
                    logger.info("TTSEngine: Azure active (cloud fallback).")
                    if forced == "azure":
                        return
            except Exception as exc:
                logger.info(f"Azure not available: {exc}")

        if self._backend == "none":
            logger.warning(
                "No TTS backend available! Install one of:\n"
                "  pip install orpheus-speech       (best quality, needs GPU)\n"
                "  pip install kokoro-onnx soundfile (lightweight, CPU ok)\n"
                "  Set AZURE_SPEECH_KEY in .env      (cloud, needs internet)"
            )

    @property
    def backend(self) -> str:
        return self._backend

    def synthesize(
        self,
        text: str,
        emotion: str = "neutral",
    ) -> TTSResult:
        """
        Synthesize text to WAV audio bytes.
        Automatically tries backends in priority order.
        """
        # ── Orpheus (primary) ─────────────────────────────────────────────
        if self._orpheus is not None:
            result = self._orpheus.synthesize(text, emotion)
            if result is not None:
                return result
            logger.warning("Orpheus synthesis failed, trying fallback...")

        # ── Kokoro (fallback) ─────────────────────────────────────────────
        if self._kokoro is not None:
            result = self._kokoro.synthesize(text, emotion)
            if result is not None:
                return result
            logger.warning("Kokoro synthesis failed, trying Azure...")

        # ── Azure (cloud fallback) ────────────────────────────────────────
        if self._azure is not None:
            result = self._azure.synthesize(text, emotion)
            if result is not None:
                return result

        # ── Mock ──────────────────────────────────────────────────────────
        return self._mock_result()

    @staticmethod
    def _mock_result() -> TTSResult:
        """500ms of silent WAV for pipeline testing."""
        sr = 24_000
        n = int(sr * 0.5)
        data_sz = n * 2
        header = struct.pack(
            "<4sI4s4sIHHIIHH4sI",
            b"RIFF", 36 + data_sz, b"WAVE", b"fmt ",
            16, 1, 1, sr, sr * 2, 2, 16,
            b"data", data_sz,
        )
        return TTSResult(
            audio_data=header + bytes(data_sz),
            duration_ms=500.0,
            latency_ms=0.0,
            used_mock_audio=True,
            warning="No TTS backend available — install orpheus-speech or kokoro-onnx",
            backend="mock",
        )
