"""YouTube ingestion, vocal separation, subtitle extraction, and audio segmentation."""

from .pipeline import IngestionConfig, YouTubeIngestionPipeline
from .schemas import (
    DatasetManifest,
    DownloadResult,
    PreparedSegment,
    SeparationResult,
    SubtitleSegment,
)
from .segmenter import (
    AudioSegmenter,
    SegmenterConfig,
    consolidate_segments,
    export_metadata,
    select_reference_segment,
)
from .separator import VocalSeparator, VocalSeparatorConfig
from .subtitles import (
    clean_subtitle_text,
    parse_subtitle_file,
    parse_timestamp,
    transcribe_with_whisper,
)
from .youtube import YouTubeDownloadConfig, YouTubeDownloader

__all__ = [
    "AudioSegmenter",
    "DatasetManifest",
    "DownloadResult",
    "IngestionConfig",
    "PreparedSegment",
    "SegmenterConfig",
    "SeparationResult",
    "SubtitleSegment",
    "VocalSeparator",
    "VocalSeparatorConfig",
    "YouTubeDownloadConfig",
    "YouTubeDownloader",
    "YouTubeIngestionPipeline",
    "clean_subtitle_text",
    "consolidate_segments",
    "export_metadata",
    "parse_subtitle_file",
    "parse_timestamp",
    "select_reference_segment",
    "transcribe_with_whisper",
]
