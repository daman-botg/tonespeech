# ToneSpeech

**Real-time ASL → emotion-aware speech**, built as a local-first desktop overlay.

ToneSpeech turns **hand-sign “gloss”** into a **natural spoken sentence**, then routes the audio either to your **speakers** or a **virtual microphone** (VB‑Cable) so apps like Zoom/Teams can “hear” it.

> Status: research prototype / builder project. The default vocabulary is intentionally small (static handshapes), but the pipeline is designed to scale with better models and more data.

---

## Why it’s interesting

- **End-to-end real-time pipeline**: webcam → MediaPipe tracking → ASL phrase buffer → LLM → expressive TTS → audio routing
- **Emotion-aware speech**: facial expression is classified into an emotion label + intensity and used to steer both the LLM phrasing and TTS voice style
- **Local-first by default**:
  - LLM via **Ollama** (no API keys)
  - TTS via **Kokoro-ONNX** (auto-downloads model files on first run)
- **Virtual microphone output (Windows)**: routes generated speech to **VB‑Cable** so meeting software receives it as a mic
- **Overlay UI**: a frameless, transparent **pywebview** overlay with a system tray menu (mute/show/quit)
- **Fallbacks everywhere**: if optional pieces are missing, the system degrades gracefully (rule-based signs, word-map LLM fallback, mock audio)

---

## Architecture

```mermaid
flowchart LR
  CAM[Webcam
OpenCV] --> HT[HandTracker
MediaPipe Hands]
  CAM --> FT[Face Tracking
(Blendshapes or FaceMesh)]

  HT --> ASL[ASLRecognizer
ML classifier / rules
+ phrase buffer]
  FT --> EMO[Emotion Engine
label + intensity]

  ASL -->|phrase pause| LLM[LLMSynthesizer
Ollama → sentence
fallback → word-map]
  EMO --> LLM
  LLM --> TTS[TTSEngine
Orpheus / Kokoro / Azure / mock]
  TTS --> AUD[AudioRouter
Speakers or VB‑Cable]

  CAM --> UI[Overlay UI
pywebview HTML]
  UI <-- status/frames --> ORCH[Orchestrator
threads + state]
  ORCH --> HT
  ORCH --> FT
  ORCH --> ASL
  ORCH --> LLM
  ORCH --> TTS
  ORCH --> AUD
```

**Threading model** (see [pipeline/orchestrator.py](pipeline/orchestrator.py)):
- Main loop: camera capture + MediaPipe inference (target ~30 FPS)
- Worker thread: LLM + TTS synthesis triggered per emitted phrase

---

## Quick start (Windows 10/11 recommended)

### 1) Install Python deps

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

### 2) Install Ollama (local LLM)

- Install Ollama: https://ollama.com
- Start the server:

```powershell
ollama serve
```

- (Optional) pre-pull the default model:

```powershell
ollama pull llama3.1:8b
```

### 3) Run the built-in environment check

```powershell
python main.py --test
```

### 4) Verify audio output (no camera needed)

```powershell
python main.py --audio-check
```

### 5) Run the pipeline

**Headless (terminal status):**

```powershell
python main.py --headless
```

**Headless + OpenCV debug preview:**

```powershell
python main.py --headless --preview
```

**Full overlay UI (pywebview):**

```powershell
python main.py
```

---

## ASL recognition (what works today)

ToneSpeech is currently optimized for **static handshapes** (not continuous sign language translation). It supports multiple recognition layers (see [pipeline/asl_recognizer.py](pipeline/asl_recognizer.py) and [pipeline/hand_tracker.py](pipeline/hand_tracker.py)):

1. **MediaPipe Gesture Recognizer (pretrained)**
   - Auto-downloads Google’s `gesture_recognizer.task` (~5MB)
   - Recognizes 7 gestures out-of-the-box and maps them to ToneSpeech signs

2. **Custom ML classifier (recommended for expanding vocabulary)**
   - scikit-learn classifier stored at `models/asl_classifier.pkl`
   - Supports either **raw** (63-dim landmarks) or **engineered** (49-dim invariant features)

3. **Rule-based fallback (always available)**
   - Joint-angle geometry rules for a small core vocabulary

### Option A — Generate a starter model (no data collection)

Creates an engineered-features model from synthetic hand skeletons:

```powershell
python tools/generate_and_train.py
```

This writes:
- `models/asl_classifier.pkl`
- `models/asl_labels.json`

### Option B — Collect real webcam data (best accuracy)

Collect real landmarks + engineered features:

```powershell
python tools/collect_real_data.py
```

Train and benchmark multiple models:

```powershell
python tools/train_improved.py
```

### Option C — Legacy raw-landmark workflow

```powershell
python tools/collect_data.py
python tools/train_classifier.py
```

---

## Emotion engine

ToneSpeech detects facial emotion and uses it to steer:
- **wording** (LLM prompt includes emotion label + intensity)
- **voice style/choice** (TTS backend maps emotion → voice/speed/tags)

Two engines are supported:

- **BlendshapeEmotionEngine (preferred when available)**: ML blendshapes via MediaPipe FaceLandmarker (auto-downloads `face_landmarker.task`) — see [pipeline/blendshape_emotion.py](pipeline/blendshape_emotion.py)
- **AU geometry fallback**: action-unit-inspired geometric ratios from Face Mesh landmarks — see [pipeline/emotion_engine.py](pipeline/emotion_engine.py)

---

## Text-to-speech (TTS)

Backends are selected automatically (see [pipeline/tts_engine.py](pipeline/tts_engine.py)):

1. **Orpheus** (optional, best quality, GPU-oriented)
2. **Kokoro-ONNX** (default local fallback, CPU-friendly)
3. **Azure Neural TTS** (optional cloud fallback)
4. **Mock** (silent dev fallback)

### Note on Orpheus vs Kokoro

Orpheus uses `vLLM` and typically requires `numpy<2.0`, while Kokoro prefers `numpy>=2.0`.
If you want Orpheus, use a **separate virtual environment** and set `TTS_BACKEND=orpheus`.

---

## Audio routing (virtual microphone)

On Windows, ToneSpeech can route generated speech into a virtual mic using **VB‑Audio Virtual Cable**.

1. Install VB‑Cable: https://vb-audio.com/Cable/
2. In Zoom/Teams/Meet, set microphone to **“CABLE Output (VB-Audio Virtual Cable)”**
3. In ToneSpeech, enable virtual routing in [config.py](config.py):
   - `AUDIO_PREFER_VIRTUAL_MIC = True`
   - `VIRTUAL_AUDIO_DEVICE_NAME = "CABLE Input"`

Implementation details: [pipeline/audio_router.py](pipeline/audio_router.py)

---

## Configuration

All knobs live in [config.py](config.py).

Optional `.env` support is enabled via `python-dotenv`. The main environment variables used today:

```bash
# Cloud TTS (optional)
AZURE_SPEECH_KEY=
AZURE_SPEECH_REGION=eastus

# TTS backend selection: auto | orpheus | kokoro | azure
TTS_BACKEND=auto

# Orpheus tuning (optional)
ORPHEUS_GPU_MEM_UTIL=0.45
```

---

## Tests

```powershell
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

---

## Repo layout

- [main.py](main.py) — CLI entrypoint (`--headless`, `--preview`, `--test`, `--audio-check`)
- [config.py](config.py) — centralized configuration
- [pipeline/](pipeline/) — camera, trackers, ASL recognizer, emotion engine, LLM, TTS, audio routing, orchestrator
- [ui/](ui/) — pywebview overlay + system tray integration
- [tools/](tools/) — data collection + training scripts
- [ui-reference/](ui-reference/) — Vite/React reference UI (not used in runtime overlay)

---

## Troubleshooting

- **Ollama not running**: start it with `ollama serve` and rerun `python main.py --test`
- **No camera frames**: make sure another app isn’t holding the webcam; try changing `CAMERA_INDEX` in [config.py](config.py)
- **No speech / silent output**: run `python main.py --audio-check` and confirm your output device in the printed device list
- **VB‑Cable not found**: install VB‑Cable and reboot; set `AUDIO_FALLBACK_TO_SPEAKERS=True` to avoid hard failure
- **Overlay UI import fails**: run `python main.py --headless` (UI requires pywebview + WebView2 runtime)

---

## Disclaimer

This project is a technical prototype intended for experimentation and learning. It is **not** a certified accessibility tool, and it is **not** a complete ASL translation system.

---

## Acknowledgements

Built on:
- MediaPipe (hands, face mesh, gesture recognizer, face landmarker)
- Ollama (local LLM runtime)
- Kokoro-ONNX / Orpheus / Azure Speech (TTS backends)
- pywebview + WebView2 (desktop overlay)
- sounddevice (audio playback)
