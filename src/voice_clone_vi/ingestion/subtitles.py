"""Subtitle parsing (VTT/SRT) and optional ASR fallback for transcript extraction."""

from __future__ import annotations

import re
from pathlib import Path

from .schemas import SubtitleSegment

_TIMESTAMP_RE = re.compile(
    r"(?P<start>(?:\d{1,2}:)?\d{2}:\d{2}[.,]\d{3})\s*-->\s*"
    r"(?P<end>(?:\d{1,2}:)?\d{2}:\d{2}[.,]\d{3})"
)
_TAG_RE = re.compile(r"<[^>]+>")
_WHITESPACE_RE = re.compile(r"\s+")


def parse_timestamp(value: str) -> float:
    """Convert an SRT/VTT timestamp (HH:MM:SS.mmm or MM:SS.mmm) into seconds."""
    cleaned = value.strip().replace(",", ".")
    parts = cleaned.split(":")
    if len(parts) == 3:
        hours, minutes, seconds = int(parts[0]), int(parts[1]), float(parts[2])
        return hours * 3600 + minutes * 60 + seconds
    if len(parts) == 2:
        minutes, seconds = int(parts[0]), float(parts[1])
        return minutes * 60 + seconds
    raise ValueError(f"Invalid subtitle timestamp: {value!r}")


def clean_subtitle_text(text: str) -> str:
    """Strip inline VTT/HTML tags, speaker artifacts, and collapse whitespace."""
    text = _TAG_RE.sub("", text)
    text = text.replace("&nbsp;", " ").replace("&amp;", "&")
    text = text.replace("&lt;", "<").replace("&gt;", ">")
    text = _WHITESPACE_RE.sub(" ", text).strip()
    return text


def _deduplicate_rolling_lines(raw_segments: list[SubtitleSegment]) -> list[SubtitleSegment]:
    """Remove duplicate/overlapping lines common in YouTube auto-generated VTT captions."""
    cleaned: list[SubtitleSegment] = []
    for seg in raw_segments:
        if not seg.text:
            continue
        if not cleaned:
            cleaned.append(seg)
            continue

        prev = cleaned[-1]
        # Exact duplicate text across consecutive rolling cues -> extend previous end.
        if seg.text == prev.text:
            cleaned[-1] = SubtitleSegment(
                start=prev.start,
                end=max(prev.end, seg.end),
                text=prev.text,
            )
            continue

        # YouTube rolling captions often repeat the previous cue's text as a prefix.
        if seg.text.startswith(prev.text + " "):
            delta = seg.text[len(prev.text) :].strip()
            if delta:
                cleaned.append(SubtitleSegment(start=seg.start, end=seg.end, text=delta))
            continue

        cleaned.append(seg)
    return cleaned


def parse_subtitle_file(path: Path | str) -> list[SubtitleSegment]:
    """Parse a `.vtt` or `.srt` file into clean timestamped `SubtitleSegment` items."""
    sub_path = Path(path)
    content = sub_path.read_text(encoding="utf-8", errors="replace")
    lines = content.splitlines()

    raw_segments: list[SubtitleSegment] = []
    i = 0
    total = len(lines)
    while i < total:
        line = lines[i].strip()
        match = _TIMESTAMP_RE.search(line)
        if not match:
            i += 1
            continue

        start = parse_timestamp(match.group("start"))
        end = parse_timestamp(match.group("end"))
        i += 1

        text_lines: list[str] = []
        while i < total and lines[i].strip() != "":
            candidate = lines[i].strip()
            if _TIMESTAMP_RE.search(candidate):
                break
            text_lines.append(candidate)
            i += 1

        # Deduplicate repeated or rolling-prefix lines inside a single cue block.
        unique_lines: list[str] = []
        for tline in text_lines:
            norm = clean_subtitle_text(tline)
            if not norm:
                continue
            if unique_lines and norm == unique_lines[-1]:
                continue
            if unique_lines and norm.startswith(unique_lines[-1] + " "):
                unique_lines[-1] = norm
                continue
            unique_lines.append(norm)

        merged_text = clean_subtitle_text(" ".join(unique_lines))
        if merged_text and end > start:
            raw_segments.append(SubtitleSegment(start=start, end=end, text=merged_text))

    return _deduplicate_rolling_lines(raw_segments)


def transcribe_with_whisper(
    audio_path: Path | str,
    model_size: str = "large-v3",
    language: str | None = None,
    device: str = "auto",
) -> list[SubtitleSegment]:
    """Fallback ASR transcription using `faster-whisper` when subtitles are unavailable."""
    try:
        from faster_whisper import WhisperModel
    except ImportError as exc:
        raise RuntimeError(
            "faster-whisper is required for ASR fallback. "
            "Install it with: pip install faster-whisper"
        ) from exc

    compute_type = "float16" if device == "cuda" else "int8"
    model = WhisperModel(model_size, device=device, compute_type=compute_type)
    segments_iter, _info = model.transcribe(str(audio_path), language=language, vad_filter=True)

    results: list[SubtitleSegment] = []
    for seg in segments_iter:
        text = clean_subtitle_text(seg.text)
        if text and seg.end > seg.start:
            results.append(
                SubtitleSegment(start=float(seg.start), end=float(seg.end), text=text)
            )
    return results
