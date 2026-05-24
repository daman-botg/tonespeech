"""
ToneSpeech Pipeline Package

Modules (in pipeline order):
  camera          → threaded webcam frame capture
  hand_tracker    → MediaPipe Hands (21 landmarks/hand) + GestureRecognizer
  face_tracker    → MediaPipe Face Mesh (468/478 landmarks)
  asl_recognizer  → ML classifier / rules → word buffer → phrase
  emotion_engine  → face landmarks → emotion vector
  llm_synthesizer → gloss + emotion → natural English sentence (Ollama)
  tts_engine      → text + emotion → audio (Orpheus / Kokoro / Azure)
  audio_router    → audio bytes → speakers / VB-Cable
  orchestrator    → wires all modules together, manages threads
"""
