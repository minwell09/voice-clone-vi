"""End-to-end YouTube ingestion pipeline: Download -> Vocal Separation -> Subtitles -> Segmentation."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from .schemas import DatasetManifest, SubtitleSegment
from .segmenter import AudioSegmenter, SegmenterConfig
from .separator import VocalSeparator, VocalSeparatorConfig
from .subtitles import parse_subtitle_file, transcribe_with_whisper
from .youtube import YouTubeDownloadConfig, YouTubeDownloader


@dataclass
class IngestionConfig:
    """Full configuration for YouTube data preparation."""

    download: YouTubeDownloadConfig = field(default_factory=YouTubeDownloadConfig)
    separator: VocalSeparatorConfig = field(default_factory=VocalSeparatorConfig)
    segmenter: SegmenterConfig = field(default_factory=SegmenterConfig)
    use_asr_fallback: bool = True
    force_asr: bool = False
    asr_model_size: str = "large-v3"
    asr_language: str | None = None
    asr_device: str = "auto"


class YouTubeIngestionPipeline:
    """Prepares model-ready voice cloning & translation datasets from a YouTube URL."""

    def __init__(
        self,
        config: IngestionConfig | None = None,
        downloader: YouTubeDownloader | None = None,
        separator: VocalSeparator | None = None,
        segmenter: AudioSegmenter | None = None,
    ) -> None:
        self.config = config or IngestionConfig()
        self.downloader = downloader or YouTubeDownloader(self.config.download)
        self.separator = separator or VocalSeparator(self.config.separator)
        self.segmenter = segmenter or AudioSegmenter(self.config.segmenter)

    def _extract_subtitles(
        self, subtitle_path: Path | None, vocals_path: Path
    ) -> list[SubtitleSegment]:
        if not self.config.force_asr and subtitle_path is not None and subtitle_path.exists():
            segments = parse_subtitle_file(subtitle_path)
            if segments:
                return segments

        if self.config.use_asr_fallback or self.config.force_asr:
            return transcribe_with_whisper(
                vocals_path,
                model_size=self.config.asr_model_size,
                language=self.config.asr_language,
                device=self.config.asr_device,
            )

        raise RuntimeError(
            "No subtitles were found for this video and ASR fallback is disabled."
        )

    def run(self, url: str, output_root: Path | str = "data/raw") -> DatasetManifest:
        """Download, separate vocals, extract subtitles, and segment audio for a YouTube URL."""
        root = Path(output_root)
        dl = self.downloader.download(url, root)

        work_dir = root / dl.video_id
        sep = self.separator.separate(dl.audio_path, work_dir / "separated")
        subtitle_segments = self._extract_subtitles(dl.subtitle_path, sep.vocals_path)

        dataset_dir = work_dir / "dataset"
        prepared, reference_clip, jsonl_path, csv_path = self.segmenter.segment(
            vocals_path=sep.vocals_path,
            subtitle_segments=subtitle_segments,
            output_dir=dataset_dir,
            source_url=url,
        )

        manifest = DatasetManifest(
            video_id=dl.video_id,
            title=dl.title,
            source_url=url,
            output_dir=dataset_dir,
            vocals_path=sep.vocals_path,
            reference_clip_path=reference_clip,
            metadata_jsonl_path=jsonl_path,
            metadata_csv_path=csv_path,
            segments=prepared,
        )

        manifest_path = dataset_dir / "manifest.json"
        manifest_path.write_text(
            json.dumps(manifest.to_summary(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return manifest
