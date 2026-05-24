"""
ToneSpeech — Centralized Configuration
All tunable parameters live here. No magic numbers scattered through the code.
"""

import os
from dotenv import load_dotenv

load_dotenv()

# ─── API Keys ────────────────────────────────────────────────────────────────
AZURE_SPEECH_KEY: str = os.getenv("AZURE_SPEECH_KEY", "")
AZURE_SPEECH_REGION: str = os.getenv("AZURE_SPEECH_REGION", "eastus")

# ─── Camera ──────────────────────────────────────────────────────────────────
CAMERA_INDEX: int = 0
CAMERA_WIDTH: int = 640
CAMERA_HEIGHT: int = 480
CAMERA_FPS: int = 30

# ─── MediaPipe Hands ─────────────────────────────────────────────────────────
HANDS_MAX_NUM_HANDS: int = 1
HANDS_MIN_DETECTION_CONFIDENCE: float = 0.7
HANDS_MIN_TRACKING_CONFIDENCE: float = 0.5

# ─── MediaPipe Face Mesh ─────────────────────────────────────────────────────
FACE_MIN_DETECTION_CONFIDENCE: float = 0.5
FACE_MIN_TRACKING_CONFIDENCE: float = 0.5
FACE_REFINE_LANDMARKS: bool = True

# ─── ASL Recognition ─────────────────────────────────────────────────────────
# ML classifier model path (RandomForest or MLP trained on MediaPipe landmarks)
ASL_CLASSIFIER_PATH: str = os.path.join(
    os.path.dirname(__file__), "models", "asl_classifier.pkl"
)
ASL_CLASSIFIER_LABELS_PATH: str = os.path.join(
    os.path.dirname(__file__), "models", "asl_labels.json"
)

# Confidence threshold for classifier predictions
ASL_CONFIDENCE_THRESHOLD: float = 0.65

# Deduplication: after detecting a sign, ignore the SAME sign until one of:
#   1. A different sign is detected
#   2. The hand disappears for ASL_RELEASE_SECONDS
#   3. ASL_COOLDOWN_SECONDS elapses (prevents permanent lock)
ASL_COOLDOWN_SECONDS: float = 2.0
ASL_RELEASE_SECONDS: float = 0.5

# Stability: require N consecutive identical predictions before accepting
ASL_STABLE_FRAMES: int = 3

# Phrase buffering: how long to wait after last sign before emitting phrase
ASL_PHRASE_PAUSE_SECONDS: float = 1.5
ASL_SINGLE_WORD_PAUSE_SECONDS: float = 1.0
ASL_MAX_BUFFER_AGE_SECONDS: float = 8.0

# Rule-based fallback (for when no ML model is available)
ASL_ENABLE_RULE_FALLBACK: bool = True

# ─── Emotion Engine ──────────────────────────────────────────────────────────
EMOTION_INTENSITY_THRESHOLD: float = 0.28
EMOTION_NEUTRAL_HYSTERESIS: float = 0.08
EMOTION_SMOOTHING_FRAMES: int = 10
EMOTION_CALIBRATION_FRAMES: int = 20

# ─── Ollama (local LLM for gloss → English) ─────────────────────────────────
OLLAMA_ENABLED: bool = True
OLLAMA_BASE_URL: str = "http://localhost:11434"
OLLAMA_MODEL: str = "llama3.1:8b"
OLLAMA_TIMEOUT_SECONDS: float = 30.0       # Must be high enough for cold start (~5s) + generation

# ─── TTS Backend Selection ───────────────────────────────────────────────────
# Priority: orpheus → kokoro → azure → mock
# Set to "orpheus", "kokoro", "azure", or "auto" (tries in priority order)
TTS_BACKEND: str = os.getenv("TTS_BACKEND", "auto")

# ─── Orpheus TTS (primary — human-quality, emotion tags, local) ──────────────
# Requires: pip install orpheus-speech
# Model: canopylabs/orpheus-tts-0.1-finetune-prod (3B, auto-downloaded)
# Voices: tara, leah, jess, leo, dan, mia, zac, zoe
ORPHEUS_MODEL: str = "canopylabs/orpheus-tts-0.1-finetune-prod"
ORPHEUS_DEFAULT_VOICE: str = "tara"
ORPHEUS_MAX_TOKENS: int = 2048
# GPU memory fraction for vLLM (leave room for Ollama)
ORPHEUS_GPU_MEM_UTIL: float = float(os.getenv("ORPHEUS_GPU_MEM_UTIL", "0.45"))

# ─── Kokoro TTS (fallback — lightweight, fast, decent quality) ───────────────
# Requires: pip install kokoro-onnx soundfile
KOKORO_MODEL_DIR: str = os.path.join(os.path.dirname(__file__), "models", "kokoro")

# ─── Azure Neural TTS (cloud fallback) ──────────────────────────────────────
AZURE_VOICE_NAME: str = "en-US-JennyNeural"
AZURE_SPEECH_FORMAT: str = "Riff24Khz16BitMonoPcm"

# ─── Virtual Audio (Windows — VB-Cable) ──────────────────────────────────────
VIRTUAL_AUDIO_DEVICE_NAME: str = "CABLE Input"
AUDIO_PREFER_VIRTUAL_MIC: bool = False
AUDIO_OUTPUT_DEVICE_NAME: str = ""
AUDIO_OUTPUT_DEVICE_ID: int = -1
AUDIO_FALLBACK_TO_SPEAKERS: bool = True

# ─── Pipeline Timing ─────────────────────────────────────────────────────────
LLM_TIMEOUT_SECONDS: float = 5.0
TTS_TIMEOUT_SECONDS: float = 5.0
SYNTHESIS_MIN_GAP_SECONDS: float = 0.5

# ─── Misc ────────────────────────────────────────────────────────────────────
PREVIEW_VOICE_TEST_PHRASE: str = "Hello! I'm ToneSpeech. If you can hear me clearly, everything is working."
