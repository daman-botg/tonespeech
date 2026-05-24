"""
ToneSpeech — Entry Point

Modes:
  python main.py             → Full app with pywebview overlay UI
  python main.py --headless  → Pipeline only (no UI), status in terminal
  python main.py --headless --preview  → Pipeline + OpenCV debug window
  python main.py --test      → Environment smoke test
  python main.py --audio-check  → Test TTS without camera
"""

import argparse
import logging
import os
import sys
import time
import warnings

# ── Suppress noisy warnings ──────────────────────────────────────────────────
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("GLOG_minloglevel", "3")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
os.environ.setdefault("PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION", "python")
# Suppress absl/mediapipe C++ stderr spam (inference_feedback_manager, etc.)
os.environ.setdefault("ABSL_MIN_LOG_LEVEL", "2")       # WARNING+ only
os.environ.setdefault("MEDIAPIPE_DISABLE_GPU", "1")     # Suppress GPU probe logs
warnings.filterwarnings("ignore", category=UserWarning, module="google.protobuf")
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning, module="mediapipe")
warnings.filterwarnings("ignore", category=UserWarning, module="mediapipe")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
    datefmt="%H:%M:%S",
)
# Quiet down noisy loggers
for noisy in ("PIL", "urllib3", "mediapipe", "absl", "tensorflow",
              "google.protobuf", "h5py"):
    logging.getLogger(noisy).setLevel(logging.ERROR)

logger = logging.getLogger("ToneSpeech")


def run_smoke_test() -> None:
    """Quick environment check."""
    print("\n" + "=" * 50)
    print("  ToneSpeech — Environment Check")
    print("=" * 50 + "\n")

    checks = [
        ("mediapipe",   "MediaPipe (hand + face tracking)"),
        ("cv2",         "OpenCV (camera)"),
        ("numpy",       "NumPy"),
        ("sklearn",     "scikit-learn (ASL classifier)"),
        ("sounddevice", "sounddevice (audio playback)"),
        ("soundfile",   "soundfile (optional — WAV utilities)"),
        ("webview",     "pywebview (overlay UI)"),
    ]

    for mod, label in checks:
        try:
            __import__(mod)
            print(f"  OK  {label}")
        except ImportError as e:
            print(f"  !!  {label}: {e}")

    # TTS backends
    print()
    for pkg, name in [
        ("kokoro_onnx",    "Kokoro TTS (primary — lightweight, local)"),
        ("orpheus_speech", "Orpheus TTS (optional — human-quality, needs GPU)"),
    ]:
        try:
            __import__(pkg)
            print(f"  OK  {name}")
        except ImportError:
            print(f"  --  {name}: not installed")

    # Ollama
    print()
    import config
    import urllib.request
    try:
        urllib.request.urlopen(f"{config.OLLAMA_BASE_URL}/api/tags", timeout=2)
        print(f"  OK  Ollama: running at {config.OLLAMA_BASE_URL}")
    except Exception:
        print(f"  !!  Ollama: not running — start with: ollama serve")

    # Audio
    print()
    try:
        from pipeline.audio_router import AudioRouter
        router = AudioRouter()
        print(router.list_devices())
    except Exception as e:
        print(f"  !!  Audio: {e}")

    # ASL model
    print()
    from pathlib import Path
    model_path = Path(config.ASL_CLASSIFIER_PATH)
    if model_path.exists():
        print(f"  OK  ASL classifier: {model_path}")
    else:
        print(f"  --  ASL classifier: not found (using rule-based fallback)")
        print(f"      Train one: python tools/collect_data.py → python tools/train_classifier.py")

    print("\n" + "=" * 50 + "\n")


def run_audio_check() -> None:
    """Test TTS without camera."""
    from pipeline.tts_engine import TTSEngine
    from pipeline.audio_router import AudioRouter
    import config

    print("\n" + "=" * 50)
    print("  ToneSpeech — Audio Check")
    print("=" * 50 + "\n")

    router = AudioRouter()
    print(router.list_devices())

    tts = TTSEngine()
    print(f"\n  TTS backend: {tts.backend}")

    phrase = config.PREVIEW_VOICE_TEST_PHRASE
    print(f"  Synthesizing: \"{phrase}\"")

    result = tts.synthesize(phrase, emotion="neutral")
    print(f"  Audio: {len(result.audio_data)} bytes, {result.duration_ms:.0f}ms")

    if result.used_mock_audio:
        print(f"\n  FAILED: {result.warning}")
        return

    print("\n  Playing...")
    router.play(result.audio_data, blocking=True)
    print("  Done! If you heard speech, everything is working.")
    print("\n" + "=" * 50 + "\n")


def run_headless(preview: bool = False) -> None:
    """Run pipeline without UI."""
    from pipeline.orchestrator import Orchestrator, PipelineStatus, PipelineState

    cv2 = None
    if preview:
        import cv2 as _cv2
        cv2 = _cv2

    logger.info("Starting headless mode. Press Ctrl+C to stop.")

    orch = Orchestrator(enable_rule_fallback=True)
    latest_status = None
    latest_frame = None

    def on_status(status: PipelineStatus) -> None:
        nonlocal latest_status
        latest_status = status

        icons = {
            PipelineState.IDLE:       "  ",
            PipelineState.TRACKING:   "👁 ",
            PipelineState.SIGNING:    "✋",
            PipelineState.PROCESSING: "⚙️ ",
            PipelineState.SPEAKING:   "🔊",
            PipelineState.MUTED:      "🔇",
        }
        icon = icons.get(status.state, "  ")
        sentence = f' → "{status.last_sentence}"' if status.last_sentence else ""
        sign = f" [{status.current_sign_word}]" if status.current_sign_word else ""
        latency = f" {status.last_latency_ms:.0f}ms" if status.last_latency_ms > 0 else ""

        print(f"\r  {icon}{sign}{sentence}{latency}          ", end="", flush=True)

    def on_frame(frame) -> None:
        nonlocal latest_frame
        latest_frame = frame.copy()

    orch.on_status_update = on_status
    if preview:
        orch.on_frame = on_frame

    try:
        orch.start(require_asl_model=False)
    except RuntimeError as e:
        logger.error(str(e))
        return

    try:
        if not preview:
            while True:
                time.sleep(0.1)
        else:
            cv2.namedWindow("ToneSpeech Debug", cv2.WINDOW_NORMAL)
            while True:
                if latest_frame is not None:
                    cv2.imshow("ToneSpeech Debug", latest_frame)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord('q'), 27):
                    break
                if key == ord('m'):
                    orch.toggle_mute()
                time.sleep(0.01)
    except KeyboardInterrupt:
        print("\n\nShutting down...")
    finally:
        if preview and cv2:
            cv2.destroyAllWindows()
        orch.stop()
        print("Goodbye.")


def run_full_app() -> None:
    """Launch with pywebview overlay UI."""
    try:
        from ui.overlay import ToneSpeechOverlay
    except ImportError as exc:
        logger.error(f"UI import failed: {exc}. Use --headless mode.")
        sys.exit(1)

    from pipeline.orchestrator import Orchestrator
    orch = Orchestrator(enable_rule_fallback=True)
    overlay = ToneSpeechOverlay(orchestrator=orch)
    overlay.start()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ToneSpeech — ASL to expressive speech")
    parser.add_argument("--headless", action="store_true", help="Run without UI")
    parser.add_argument("--preview", action="store_true", help="Show debug camera window (with --headless)")
    parser.add_argument("--test", action="store_true", help="Environment smoke test")
    parser.add_argument("--audio-check", action="store_true", help="Test TTS output")
    args = parser.parse_args()

    if args.test:
        run_smoke_test()
    elif args.audio_check:
        run_audio_check()
    elif args.headless:
        run_headless(preview=args.preview)
    else:
        run_full_app()
