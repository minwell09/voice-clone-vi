# voice-clone-vi

NLP & Speech-to-Speech pipeline for **voice cloning** and **translating/dubbing speech into Vietnamese**.

## Pipeline Architecture

```text
Input Audio (Any Language)
   │
   ├──► [1. ASR] Speech-to-Text + Timestamps (e.g., Whisper / faster-whisper)
   │        │
   │        ▼
   │    [2. Translation] Translate transcript to natural Vietnamese (NMT / LLM)
   │        │
   ├──► [Speaker Reference Clip] ──┐
   │                               ▼
   └────────────────────────► [3. Voice Cloning TTS] Synthesize Vietnamese speech
                                   preserving original speaker timbre
                                   (e.g., ViXTTS / XTTS-v2 / F5-TTS)
                                   │
                                   ▼
                              Output Vietnamese Audio
```

## Project Structure

```text
voice-clone-vi/
├── configs/
│   └── default.yaml          # Pipeline & model configuration
├── data/
│   ├── raw/                  # Source audio/video inputs
│   ├── references/           # Clean speaker reference clips (6-15s)
│   └── outputs/              # Synthesized Vietnamese audio outputs
├── docs/
│   ├── reports/              # Project reports (PDF, DOCX, Markdown, LaTeX)
│   ├── slides/               # Presentation slides
│   ├── architecture/         # System design & diagrams
│   └── references/           # Papers & reference materials
├── notebooks/                # Experiments & prototyping
├── scripts/                  # CLI & helper scripts
├── src/voice_clone_vi/
│   ├── asr/                  # Automatic Speech Recognition
│   ├── translation/          # Translation to Vietnamese
│   ├── tts/                  # Voice Cloning Text-to-Speech
│   └── pipeline.py           # End-to-end orchestration
└── tests/                    # Unit & integration tests
```

## Getting Started

1. Create a virtual environment (recommended: `uv` or `venv`):
   ```bash
   uv venv && source .venv/bin/activate
   ```
2. Install dependencies based on your chosen ASR / Translation / TTS backends.
3. Configure models in `configs/default.yaml`.
