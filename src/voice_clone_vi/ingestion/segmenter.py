"""Audio segmentation and model-ready dataset export."""

from __future__ import annotations

import csv
import json
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from .schemas import PreparedSegment, SubtitleSegment
from .youtube import resolve_ffmpeg


@dataclass
class SegmenterConfig:
    """Rules for merging, filtering, and slicing audio segments."""

    min_duration: float = 1.5
    max_duration: float = 15.0
    max_merge_gap: float = 0.6
    padding_seconds: float = 0.08
    sample_rate: int = 24000
    channels: int = 1
    reference_min_duration: float = 6.0
    reference_max_duration: float = 12.0
    ffmpeg_location: str | None = None


def consolidate_segments(
    segments: Sequence[SubtitleSegment],
    min_duration: float = 1.5,
    max_duration: float = 15.0,
    max_merge_gap: float = 0.6,
) -> list[SubtitleSegment]:
    """Merge short adjacent segments and filter out segments outside duration bounds.

    This produces natural, sentence-level clips well-suited for ASR, translation,
    and voice cloning TTS models.
    """
    ordered = sorted(
        (s for s in segments if s.text.strip() and s.end > s.start),
        key=lambda s: (s.start, s.end),
    )
    if not ordered:
        return []

    merged: list[SubtitleSegment] = [ordered[0]]
    for seg in ordered[1:]:
        prev = merged[-1]
        gap = seg.start - prev.end
        combined_duration = max(prev.end, seg.end) - prev.start

        should_merge = (
            gap <= max_merge_gap
            and combined_duration <= max_duration
            and (prev.duration < min_duration or seg.duration < min_duration)
        )
        if should_merge:
            merged[-1] = SubtitleSegment(
                start=prev.start,
                end=max(prev.end, seg.end),
                text=f"{prev.text} {seg.text}".strip(),
            )
        else:
            merged.append(seg)

    return [
        seg
        for seg in merged
        if min_duration <= seg.duration <= max_duration
    ]


def select_reference_segment(
    segments: Sequence[PreparedSegment],
    min_duration: float = 6.0,
    max_duration: float = 12.0,
) -> PreparedSegment | None:
    """Pick the best segment to serve as a zero-shot voice cloning reference clip."""
    if not segments:
        return None

    target_mid = (min_duration + max_duration) / 2.0
    in_range = [s for s in segments if min_duration <= s.duration <= max_duration]
    pool = in_range if in_range else list(segments)
    return min(pool, key=lambda s: abs(s.duration - target_mid))


class AudioSegmenter:
    """Slices clean vocal audio into timestamped clips and writes dataset metadata."""

    def __init__(self, config: SegmenterConfig | None = None) -> None:
        self.config = config or SegmenterConfig()

    def _ensure_ffmpeg(self) -> str:
        ffmpeg, _ = resolve_ffmpeg(self.config.ffmpeg_location)
        if not ffmpeg:
            raise RuntimeError(
                "'ffmpeg' was not found on PATH. Install ffmpeg to slice audio segments."
            )
        return ffmpeg

    def _slice_clip(
        self, ffmpeg: str, source_audio: Path, start: float, end: float, dest_path: Path
    ) -> None:
        padded_start = max(0.0, start - self.config.padding_seconds)
        duration = max(0.1, (end - start) + 2 * self.config.padding_seconds)
        cmd = [
            ffmpeg,
            "-y",
            "-ss",
            f"{padded_start:.3f}",
            "-t",
            f"{duration:.3f}",
            "-i",
            str(source_audio),
            "-ar",
            str(self.config.sample_rate),
            "-ac",
            str(self.config.channels),
            "-c:a",
            "pcm_s16le",
            str(dest_path),
        ]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    def segment(
        self,
        vocals_path: Path | str,
        subtitle_segments: Sequence[SubtitleSegment],
        output_dir: Path | str,
        source_url: str = "",
    ) -> tuple[list[PreparedSegment], Path | None, Path, Path]:
        """Slice audio into segments, select a reference clip, and export metadata files."""
        src = Path(vocals_path)
        if not src.exists():
            raise FileNotFoundError(f"Vocals audio file not found: {src}")

        out_dir = Path(output_dir)
        segments_dir = out_dir / "segments"
        segments_dir.mkdir(parents=True, exist_ok=True)

        consolidated = consolidate_segments(
            subtitle_segments,
            min_duration=self.config.min_duration,
            max_duration=self.config.max_duration,
            max_merge_gap=self.config.max_merge_gap,
        )

        ffmpeg = self._ensure_ffmpeg() if consolidated else ""
        prepared: list[PreparedSegment] = []

        for idx, seg in enumerate(consolidated, start=1):
            seg_id = f"seg_{idx:04d}"
            dest = segments_dir / f"{seg_id}.wav"
            self._slice_clip(ffmpeg, src, seg.start, seg.end, dest)
            prepared.append(
                PreparedSegment(
                    segment_id=seg_id,
                    audio_path=dest,
                    start=seg.start,
                    end=seg.end,
                    duration=seg.duration,
                    text=seg.text,
                    source_url=source_url,
                )
            )

        reference_clip_path: Path | None = None
        best_ref = select_reference_segment(
            prepared,
            min_duration=self.config.reference_min_duration,
            max_duration=self.config.reference_max_duration,
        )
        if best_ref is not None and best_ref.audio_path.exists():
            reference_clip_path = out_dir / "reference.wav"
            shutil.copy2(best_ref.audio_path, reference_clip_path)

        metadata_jsonl_path = out_dir / "metadata.jsonl"
        metadata_csv_path = out_dir / "metadata.csv"
        export_metadata(prepared, out_dir, metadata_jsonl_path, metadata_csv_path)

        return prepared, reference_clip_path, metadata_jsonl_path, metadata_csv_path


def export_metadata(
    segments: Sequence[PreparedSegment],
    base_dir: Path,
    jsonl_path: Path,
    csv_path: Path,
) -> None:
    """Write model-ready `metadata.jsonl` and pipe-delimited `metadata.csv`."""
    with jsonl_path.open("w", encoding="utf-8") as f_jsonl:
        for seg in segments:
            f_jsonl.write(json.dumps(seg.to_dict(base_dir=base_dir), ensure_ascii=False) + "\n")

    with csv_path.open("w", encoding="utf-8", newline="") as f_csv:
        writer = csv.writer(f_csv, delimiter="|")
        writer.writerow(["audio_file", "text", "start", "end", "duration"])
        for seg in segments:
            rel_audio = (
                str(seg.audio_path.relative_to(base_dir))
                if seg.audio_path.is_relative_to(base_dir)
                else str(seg.audio_path)
            )
            writer.writerow(
                [
                    rel_audio,
                    seg.text,
                    f"{seg.start:.3f}",
                    f"{seg.end:.3f}",
                    f"{seg.duration:.3f}",
                ]
            )
