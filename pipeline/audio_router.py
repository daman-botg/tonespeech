"""
ToneSpeech — Audio Router Module (Windows / VB-Cable)

Routes TTS audio output to VB-Cable, which appears as a virtual microphone
in Zoom, Teams, and Google Meet. Meeting participants hear ToneSpeech as
the user's voice.

Prerequisites (one-time setup):
  1. Download VB-Audio Virtual Cable: https://vb-audio.com/Cable/
  2. Run the installer as Administrator
  3. Restart your computer
  4. In Zoom/Teams settings → Microphone → select "CABLE Output (VB-Audio Virtual Cable)"
     NOTE: VB-Cable is named confusingly:
       - We write audio TO "CABLE Input"   (appears as playback device in Windows)
       - Zoom/Teams reads FROM "CABLE Output" (appears as recording device)

Flow:
  ToneSpeech TTS audio → sounddevice → "CABLE Input" → VB-Cable loopback → "CABLE Output" → Zoom
"""

import logging
import struct
import threading
from typing import Optional

import numpy as np
import sounddevice as sd

import config

logger = logging.getLogger(__name__)

# Audio parameters — must match TTS engine output
SAMPLE_RATE = 24000     # Hz (Azure 24kHz format)
CHANNELS = 1            # Mono
DTYPE = np.int16        # 16-bit PCM
WAV_HEADER_SIZE = 44    # Standard RIFF WAV header bytes


class AudioRouter:
    """
    Plays WAV audio bytes to a sounddevice output device.

    In production: output device = VB-Cable Input (virtual mic)
    In dev/test:   output device = default speakers (fallback)

    Thread-safe: uses a dedicated playback thread with a queue so that
    audio chunks can be submitted by the orchestrator without blocking
    the main pipeline loop.
    """

    def __init__(self) -> None:
        self._device_id: Optional[int] = None
        self._device_name: Optional[str] = None
        self._ready = False
        self._playback_lock = threading.Lock()
        self._setup()

    # ─── Setup ────────────────────────────────────────────────────────────────

    def _setup(self) -> None:
        """Find VB-Cable Input device. Falls back to default speakers."""
        try:
            devices = sd.query_devices()
        except Exception as e:
            logger.error(f"sounddevice unavailable: {e}. Audio routing disabled.")
            return

        if not config.AUDIO_PREFER_VIRTUAL_MIC:
            preferred_id = int(getattr(config, "AUDIO_OUTPUT_DEVICE_ID", -1))
            if preferred_id >= 0:
                if 0 <= preferred_id < len(devices) and devices[preferred_id]["max_output_channels"] > 0:
                    self._device_id = preferred_id
                    self._device_name = devices[preferred_id]["name"]
                    self._ready = True
                    logger.info(
                        f"AudioRouter: using configured output device #{preferred_id} "
                        f"'{self._device_name}'."
                    )
                    return
                logger.warning(
                    f"Configured AUDIO_OUTPUT_DEVICE_ID={preferred_id} is invalid. "
                    "Falling back to name/default selection."
                )

            preferred_name = (config.AUDIO_OUTPUT_DEVICE_NAME or "").strip().lower()
            if preferred_name:
                for idx, dev in enumerate(devices):
                    if (
                        preferred_name in dev["name"].lower()
                        and dev["max_output_channels"] > 0
                    ):
                        self._device_id = idx
                        self._device_name = dev["name"]
                        self._ready = True
                        logger.info(
                            f"AudioRouter: using configured output device #{idx} '{dev['name']}'."
                        )
                        return
                logger.warning(
                    f"Configured AUDIO_OUTPUT_DEVICE_NAME='{config.AUDIO_OUTPUT_DEVICE_NAME}' not found. "
                    "Falling back to default speakers."
                )

            self._device_id = None
            self._device_name = "Default speakers"
            self._ready = True
            logger.info("AudioRouter: using default speakers (AUDIO_PREFER_VIRTUAL_MIC=False).")
            return

        # Search for VB-Cable by partial name match
        for idx, dev in enumerate(devices):
            if (
                config.VIRTUAL_AUDIO_DEVICE_NAME.lower() in dev["name"].lower()
                and dev["max_output_channels"] > 0
            ):
                self._device_id = idx
                self._device_name = dev["name"]
                self._ready = True
                logger.info(
                    f"AudioRouter: VB-Cable found → device #{idx} '{dev['name']}'"
                )
                return

        # Fallback
        if config.AUDIO_FALLBACK_TO_SPEAKERS:
            logger.warning(
                f"VB-Cable not found (searched for '{config.VIRTUAL_AUDIO_DEVICE_NAME}'). "
                "Falling back to default speakers. "
                "Install VB-Cable and restart to route audio to Zoom/Teams."
            )
            self._device_id = None   # None = sounddevice default
            self._device_name = "Default speakers"
            self._ready = True
        else:
            logger.error("VB-Cable not found and fallback is disabled. Audio routing inactive.")

    # ─── Main API ─────────────────────────────────────────────────────────────

    def play(self, wav_bytes: bytes, blocking: bool = False) -> None:
        """
        Play WAV audio bytes through the virtual microphone (or fallback device).

        Args:
            wav_bytes:  Raw WAV audio from TTSEngine.synthesize()
            blocking:   If True, wait for playback to finish before returning.
                        If False (default), plays in a background thread so the
                        pipeline can continue processing the next frame.
        """
        if not self._ready:
            logger.debug("AudioRouter not ready — audio discarded.")
            return

        if blocking:
            self._play_now(wav_bytes)
        else:
            t = threading.Thread(
                target=self._play_now,
                args=(wav_bytes,),
                daemon=True,
                name="AudioPlaybackThread",
            )
            t.start()

    def list_devices(self) -> str:
        """Return a formatted list of all audio output devices (for debugging)."""
        try:
            devices = sd.query_devices()
            lines = ["Available audio output devices:"]
            for i, dev in enumerate(devices):
                if dev["max_output_channels"] > 0:
                    marker = " ← VB-Cable" if self._device_id == i else ""
                    lines.append(f"  [{i}] {dev['name']}{marker}")
            return "\n".join(lines)
        except Exception as e:
            return f"Could not query devices: {e}"

    @property
    def is_using_virtual_mic(self) -> bool:
        """True if routing to VB-Cable (not speakers)."""
        return self._device_id is not None and "CABLE" in (self._device_name or "").upper()

    # ─── Internal ─────────────────────────────────────────────────────────────

    def _play_now(self, wav_bytes: bytes) -> None:
        """
        Decode WAV bytes and play through sounddevice.
        WAV header parsing handles the offset to the raw PCM data.
        """
        try:
            pcm_data = self._strip_wav_header(wav_bytes)
            if len(pcm_data) < 1000:
                logger.warning(f"Audio PCM too small ({len(pcm_data)} bytes). Skipping playback.")
                return

            audio_array = np.frombuffer(pcm_data, dtype=DTYPE)

            # Reshape for mono
            audio_array = audio_array.reshape(-1, CHANNELS)

            # Convert to float32 for sounddevice (range -1.0 to 1.0)
            audio_float = audio_array.astype(np.float32) / 32768.0
            peak = float(np.max(np.abs(audio_float))) if audio_float.size else 0.0
            if peak < 1e-4:
                logger.warning("Audio appears silent (near-zero amplitude). Skipping playback.")
                return

            with self._playback_lock:
                sd.play(
                    audio_float,
                    samplerate=SAMPLE_RATE,
                    device=self._device_id,
                    blocking=True,
                )

        except Exception as e:
            logger.error(f"Audio playback error: {e}")

    @staticmethod
    def _strip_wav_header(wav_bytes: bytes) -> bytes:
        """
        Parse a WAV file and return the raw PCM data (strips RIFF header).

        The WAV format:
          - Bytes 0–3:   "RIFF"
          - Bytes 4–7:   file size - 8
          - Bytes 8–11:  "WAVE"
          - Bytes 12+:   chunks (fmt, data, etc.)

        We scan for the "data" chunk to find where PCM starts.
        This is more robust than assuming a fixed 44-byte header.
        """
        if len(wav_bytes) < 44:
            # Not a valid WAV — treat as raw PCM
            return wav_bytes

        if wav_bytes[:4] != b"RIFF" or wav_bytes[8:12] != b"WAVE":
            # Not a WAV file — treat as raw PCM
            return wav_bytes

        # Scan for "data" chunk
        pos = 12
        while pos < len(wav_bytes) - 8:
            chunk_id = wav_bytes[pos:pos+4]
            chunk_size = struct.unpack_from("<I", wav_bytes, pos + 4)[0]
            # Bounds check: prevent infinite loop or overflow on corrupted WAV
            if chunk_size > len(wav_bytes) - pos - 8:
                break
            if chunk_id == b"data":
                return wav_bytes[pos + 8: pos + 8 + chunk_size]
            pos += 8 + chunk_size

        # Fallback: skip standard 44-byte header
        return wav_bytes[WAV_HEADER_SIZE:]
