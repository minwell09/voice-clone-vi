#!/usr/bin/env python3
"""CLI script to download a YouTube video, separate vocals, extract subtitles, and segment audio."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Allow running directly without installing the package first.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from voice_clone_vi.ingestion import (  # noqa: E402
    IngestionConfig,
    SegmenterConfig,
    VocalSeparatorConfig,
    YouTubeDownloadConfig,
    YouTubeIngestionPipeline,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Download YouTube audio, separate vocals, extract subtitles, and slice into model-ready segments."
    )
    parser.add_argument("url", help="YouTube video URL")
    parser.add_argument(
        "-o",
        "--output-dir",
        default="data/raw",
        help="Root directory for downloaded and processed outputs (default: data/raw)",
    )
    parser.add_argument(
        "--sub-langs",
        default="en,vi",
        help="Comma-separated preferred subtitle languages (default: en,vi)",
    )
    parser.add_argument(
        "--download-video",
        action="store_true",
        help="Also keep the MP4 video file alongside extracted audio",
    )
    parser.add_argument(
        "--no-separate",
        action="store_true",
        help="Skip Demucs vocal separation and use raw audio directly",
    )
    parser.add_argument(
        "--demucs-model",
        default="htdemucs",
        help="Demucs model name for vocal separation (default: htdemucs)",
    )
    parser.add_argument(
        "--device",
        default="auto",
        choices=["auto", "cpu", "cuda"],
        help="Compute device for Demucs / Whisper (default: auto)",
    )
    parser.add_argument(
        "--force-asr",
        action="store_true",
        help="Ignore YouTube subtitles and transcribe vocals with faster-whisper",
    )
    parser.add_argument(
        "--no-asr-fallback",
        action="store_true",
        help="Fail instead of falling back to Whisper if no subtitles exist",
    )
    parser.add_argument(
        "--asr-model",
        default="large-v3",
        help="faster-whisper model size for ASR fallback (default: large-v3)",
    )
    parser.add_argument(
        "--min-duration",
        type=float,
        default=1.5,
        help="Minimum segment duration in seconds (default: 1.5)",
    )
    parser.add_argument(
        "--max-duration",
        type=float,
        default=15.0,
        help="Maximum segment duration in seconds (default: 15.0)",
    )
    parser.add_argument(
        "--sample-rate",
        type=int,
        default=24000,
        help="Target WAV sample rate in Hz (default: 24000)",
    )
    parser.add_argument(
        "--ffmpeg-location",
        default=None,
        help="Explicit path to ffmpeg executable or directory containing ffmpeg & ffprobe",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    sub_langs = tuple(lang.strip() for lang in args.sub_langs.split(",") if lang.strip())
    config = IngestionConfig(
        download=YouTubeDownloadConfig(
            sample_rate=args.sample_rate,
            download_video=args.download_video,
            subtitle_langs=sub_langs,
            ffmpeg_location=args.ffmpeg_location,
        ),
        separator=VocalSeparatorConfig(
            backend="none" if args.no_separate else "demucs",
            model_name=args.demucs_model,
            device=args.device,
            sample_rate=args.sample_rate,
            ffmpeg_location=args.ffmpeg_location,
        ),
        segmenter=SegmenterConfig(
            min_duration=args.min_duration,
            max_duration=args.max_duration,
            sample_rate=args.sample_rate,
            ffmpeg_location=args.ffmpeg_location,
        ),
        use_asr_fallback=not args.no_asr_fallback,
        force_asr=args.force_asr,
        asr_model_size=args.asr_model,
        asr_device=args.device,
    )

    pipeline = YouTubeIngestionPipeline(config=config)
    manifest = pipeline.run(args.url, output_root=args.output_dir)
    print(json.dumps(manifest.to_summary(), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
