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
│   ├── ingestion/            # YouTube download, vocal separation, subtitles & segmentation
│   ├── asr/                  # Automatic Speech Recognition
│   ├── translation/          # Translation to Vietnamese
│   ├── tts/                  # Voice Cloning Text-to-Speech
│   └── pipeline.py           # End-to-end orchestration
└── tests/                    # Unit & integration tests
```

## YouTube Data Preparation Module

Download a YouTube video, separate clean vocals (`demucs`), extract/clean subtitles (`.vtt`/`.srt` with `faster-whisper` fallback), and slice into model-ready segments (`segments/*.wav`, `reference.wav`, `metadata.jsonl`, `metadata.csv`):

```bash
# Prerequisites: ffmpeg on PATH + pip install -e ".[ingestion,asr]"
python scripts/prepare_youtube_data.py "https://www.youtube.com/watch?v=VIDEO_ID" \
  --sub-langs en,vi \
  --min-duration 1.5 \
  --max-duration 15.0
```

Outputs are written to `data/raw/<VIDEO_ID>/dataset/`:
- `segments/seg_0001.wav`, ... — Clean mono 24 kHz vocal clips
- `reference.wav` — Automatically selected 6–12s speaker reference clip for zero-shot voice cloning
- `metadata.jsonl` & `metadata.csv` — Aligned timestamps and transcript text
- `manifest.json` — Dataset summary

## Getting Started

1. Create a virtual environment (recommended: `uv` or `venv`):
   ```bash
   uv venv && source .venv/bin/activate
   ```
2. Install dependencies based on your chosen ASR / Translation / TTS backends.
3. Configure models in `configs/default.yaml`.
