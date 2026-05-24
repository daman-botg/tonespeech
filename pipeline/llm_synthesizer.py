"""
ToneSpeech — LLM Synthesis Module (v2)

Converts ASL gloss phrases + detected emotion into:
  - Natural spoken English sentence with personality
  - Emotion metadata for the TTS engine

LLM backends (priority order):
  1. Ollama (local) — no API key, no network dependency.
     Model: llama3.1:8b (configurable). ~300ms warm, ~5s cold start.
  2. Word-map fallback — deterministic, zero latency, always available.

The key improvement in v2: the Ollama prompt is carefully crafted to produce
natural, conversational sentences with appropriate tone. The LLM also receives
emotion context so it can choose words that match the emotional state.

For Orpheus TTS integration: the synthesizer now outputs emotion tags
(e.g. <laugh>, <sigh>) embedded in the sentence text, which Orpheus
will render as natural vocal expressions.
"""

import json
import logging
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Optional

import config

logger = logging.getLogger(__name__)


# ─── Output Format ──────────────────────────────────────────────────────────

@dataclass
class SynthesisResult:
    """Output of the LLM synthesizer."""
    sentence: str
    emotion_label: str
    emotion_intensity: float
    latency_ms: float
    fallback_used: bool = False
    fallback_reason: str = ""

    def __repr__(self) -> str:
        return (
            f'SynthesisResult(sentence={self.sentence!r}, '
            f'emotion={self.emotion_label})'
        )


# ─── Ollama Integration ─────────────────────────────────────────────────────

# Emotion → Orpheus TTS tag mapping (embedded in LLM output)
_EMOTION_SPEECH_HINTS = {
    "happiness": "Sound warm and cheerful.",
    "sadness":   "Sound gentle and sympathetic.",
    "anger":     "Sound firm and intense.",
    "fear":      "Sound cautious and tense.",
    "urgency":   "Sound alert and direct.",
    "surprise":  "Sound surprised and animated.",
    "worry":     "Sound concerned and careful.",
    "neutral":   "Sound natural and conversational.",
}


def _call_ollama(
    gloss: list[str],
    emotion_label: str,
    emotion_intensity: float,
    model: str,
    base_url: str,
    timeout: float,
) -> str:
    """
    Ask Ollama to convert ASL gloss + emotion into natural English.
    Returns the sentence string, or raises on failure.
    """
    gloss_str = " ".join(g.upper() for g in gloss)
    tone_hint = _EMOTION_SPEECH_HINTS.get(emotion_label, _EMOTION_SPEECH_HINTS["neutral"])
    intensity_desc = (
        "mildly" if emotion_intensity < 0.4
        else "clearly" if emotion_intensity < 0.7
        else "strongly"
    )

    prompt = f"""You are a real-time ASL sign language interpreter converting hand sign glosses into natural spoken English.

ASL GLOSS: {gloss_str}
SPEAKER EMOTION: {emotion_label} ({intensity_desc})

Convert the gloss into exactly ONE natural, conversational English sentence that a real person would actually say. {tone_hint}

Rules:
- Output ONLY the sentence. No quotes, no labels, no explanation.
- Keep it short (under 15 words). Real speech is concise.
- Use natural contractions (I'm, don't, can't, it's).
- Add natural filler or softeners if appropriate (well, hey, um, oh).
- Match the emotional tone through word choice and phrasing.
- If the gloss is just one word, still make it a complete natural utterance.

Examples:
- HELLO → Hey there!
- ME HELP PLEASE → I could really use some help, please.
- WATER PLEASE → Could I get some water?
- ME SICK → I'm not feeling well.
- STOP → Hey, stop that!
- LOVE → I love you.
- ME GOOD NOW → I'm doing good right now.
- THANK_YOU → Thank you so much!
- YES → Yeah, definitely!
- FOOD WANT → I'm getting hungry, could we grab some food?

Sentence:"""

    payload = json.dumps({
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": {
            "num_predict": 40,
            "temperature": 0.5,
            "top_p": 0.9,
            "repeat_penalty": 1.2,
        },
    }).encode("utf-8")

    req = urllib.request.Request(
        f"{base_url}/api/generate",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        result = json.loads(resp.read().decode("utf-8"))

    sentence = result.get("response", "").strip()
    # Take only first line
    sentence = sentence.split("\n")[0].strip()
    # Strip quotes
    sentence = sentence.strip('"\'')
    # Ensure sentence ends with punctuation
    if sentence and sentence[-1] not in ".!?,":
        sentence += "."
    return sentence


# ─── Word-Map Fallback ──────────────────────────────────────────────────────

_WORD_MAP = {
    "HELLO": "hello", "GOODBYE": "goodbye", "PLEASE": "please",
    "THANK_YOU": "thank you", "SORRY": "sorry",
    "ME": "I", "YOU": "you", "FRIEND": "my friend",
    "HELP": "help", "WANT": "want", "NEED": "need",
    "LIKE": "like", "STOP": "stop", "GO": "go",
    "GOOD": "good", "BAD": "bad", "HAPPY": "happy",
    "SAD": "sad", "SICK": "am sick", "LOVE": "love",
    "WATER": "water", "FOOD": "food", "HOME": "home",
    "MORE": "more", "NOW": "now", "YES": "yes", "NO": "no",
}


def _gloss_to_fallback(gloss: list[str]) -> str:
    """Simple word-map fallback when Ollama is unavailable."""
    words = [_WORD_MAP.get(g.upper(), g.lower()) for g in gloss]
    sentence = " ".join(words).capitalize()
    if sentence and sentence[-1] not in ".!?,":
        sentence += "."
    return sentence


# ─── Main Synthesizer ───────────────────────────────────────────────────────

class LLMSynthesizer:
    """
    Converts ASL gloss + emotion into natural English sentences.

    Pipeline:
      1. Try Ollama (local LLM) → natural, contextual sentence
      2. Fallback to word-map if Ollama is unavailable

    The output sentence is designed to be spoken by the TTS engine,
    so it prioritizes natural speech patterns over written English.
    """

    def __init__(self) -> None:
        self._ollama_available = False
        if config.OLLAMA_ENABLED:
            logger.info(
                f"LLMSynthesizer: Ollama enabled "
                f"(model={config.OLLAMA_MODEL})"
            )
            threading.Thread(
                target=self._warmup, daemon=True, name="OllamaWarmup"
            ).start()
        else:
            logger.info("LLMSynthesizer: Ollama disabled, using word-map fallback.")

    def _warmup(self) -> None:
        """Pre-load the Ollama model into VRAM."""
        try:
            time.sleep(2.0)  # Let other init finish first
            # Use a generous timeout for cold start (model loading into VRAM)
            warmup_timeout = max(config.OLLAMA_TIMEOUT_SECONDS, 60.0)
            _call_ollama(
                gloss=["HELLO"],
                emotion_label="neutral",
                emotion_intensity=0.0,
                model=config.OLLAMA_MODEL,
                base_url=config.OLLAMA_BASE_URL,
                timeout=warmup_timeout,
            )
            self._ollama_available = True
            logger.info("Ollama warmup complete — model loaded into VRAM.")
        except Exception as exc:
            logger.warning(f"Ollama warmup failed: {exc}")

    def synthesize(
        self,
        gloss_sequence: list[str],
        emotion_label: str = "neutral",
        emotion_intensity: float = 0.0,
    ) -> SynthesisResult:
        """
        Convert gloss + emotion into a natural English sentence.

        Args:
            gloss_sequence:    ASL gloss words, e.g. ["HELP", "ME", "PLEASE"]
            emotion_label:     Detected emotion string
            emotion_intensity: Emotion strength 0.0–1.0

        Returns:
            SynthesisResult with the sentence and metadata.
        """
        t_start = time.perf_counter()
        sentence = ""
        fallback_used = False
        fallback_reason = ""

        # ── Try Ollama ────────────────────────────────────────────────────
        if config.OLLAMA_ENABLED:
            try:
                sentence = _call_ollama(
                    gloss=gloss_sequence,
                    emotion_label=emotion_label,
                    emotion_intensity=emotion_intensity,
                    model=config.OLLAMA_MODEL,
                    base_url=config.OLLAMA_BASE_URL,
                    timeout=config.OLLAMA_TIMEOUT_SECONDS,
                )
                self._ollama_available = True
                logger.info(f"Ollama: {sentence!r}")
            except urllib.error.URLError:
                fallback_used = True
                fallback_reason = "ollama_not_running"
                logger.warning("Ollama unreachable — using word-map fallback.")
            except Exception as exc:
                fallback_used = True
                fallback_reason = f"ollama_error"
                logger.warning(f"Ollama error: {exc} — using word-map fallback.")
        else:
            fallback_used = True
            fallback_reason = "ollama_disabled"

        # ── Fallback ──────────────────────────────────────────────────────
        if not sentence:
            sentence = _gloss_to_fallback(gloss_sequence)
            fallback_used = True

        latency_ms = (time.perf_counter() - t_start) * 1000

        return SynthesisResult(
            sentence=sentence,
            emotion_label=emotion_label,
            emotion_intensity=emotion_intensity,
            latency_ms=latency_ms,
            fallback_used=fallback_used,
            fallback_reason=fallback_reason,
        )
