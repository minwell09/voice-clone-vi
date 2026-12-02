"""Data schemas for YouTube ingestion and dataset preparation."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class SubtitleSegment:
    """A single timestamped transcript segment."""

    start: float
    end: float
    text: str

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)


@dataclass(frozen=True)
class PreparedSegment:
    """A sliced audio segment ready for ASR/MT/Voice Cloning training or inference."""

    segment_id: str
    audio_path: Path
    start: float
    end: float
    duration: float
    text: str
    source_url: str = ""

    def to_dict(self, base_dir: Path | None = None) -> dict[str, Any]:
        rel_audio = (
            str(self.audio_path.relative_to(base_dir))
            if base_dir is not None and self.audio_path.is_relative_to(base_dir)
            else str(self.audio_path)
        )
        return {
            "id": self.segment_id,
            "audio_path": rel_audio,
            "start": round(self.start, 3),
            "end": round(self.end, 3),
            "duration": round(self.duration, 3),
            "text": self.text,
            "source_url": self.source_url,
        }


@dataclass
class DownloadResult:
    """Outputs produced by downloading a YouTube video."""

    url: str
    video_id: str
    title: str
    audio_path: Path
    video_path: Path | None = None
    subtitle_path: Path | None = None
    subtitle_language: str | None = None


@dataclass
class SeparationResult:
    """Outputs produced by vocal separation."""

    vocals_path: Path
    accompaniment_path: Path | None = None
    backend: str = "demucs"


@dataclass
class DatasetManifest:
    """Summary manifest for a prepared YouTube dataset."""

    video_id: str
    title: str
    source_url: str
    output_dir: Path
    vocals_path: Path
    reference_clip_path: Path | None
    metadata_jsonl_path: Path
    metadata_csv_path: Path
    segments: list[PreparedSegment] = field(default_factory=list)

    def to_summary(self) -> dict[str, Any]:
        data = asdict(self)
        data["output_dir"] = str(self.output_dir)
        data["vocals_path"] = str(self.vocals_path)
        data["reference_clip_path"] = (
            str(self.reference_clip_path) if self.reference_clip_path else None
        )
        data["metadata_jsonl_path"] = str(self.metadata_jsonl_path)
        data["metadata_csv_path"] = str(self.metadata_csv_path)
        data["num_segments"] = len(self.segments)
        data["total_duration_seconds"] = round(
            sum(seg.duration for seg in self.segments), 3
        )
        del data["segments"]
        return data
