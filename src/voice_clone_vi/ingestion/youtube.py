"""YouTube video/audio and subtitle downloader powered by yt-dlp."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from .schemas import DownloadResult


def resolve_ffmpeg(ffmpeg_location: str | None = None) -> tuple[str | None, str | None]:
    """Return `(ffmpeg_executable, ffmpeg_directory)` or `(None, None)` if unavailable."""
    if ffmpeg_location:
        loc = Path(ffmpeg_location).expanduser().resolve()
        if loc.is_file():
            return str(loc), str(loc.parent)
        if loc.is_dir():
            for name in ("ffmpeg.exe", "ffmpeg"):
                candidate = loc / name
                if candidate.is_file():
                    return str(candidate), str(loc)
            return None, str(loc)

    found = shutil.which("ffmpeg")
    if not found and os.name == "nt":
        proc = subprocess.run(
            ["where.exe", "ffmpeg"],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0:
            for line in proc.stdout.splitlines():
                candidate = Path(line.strip())
                if candidate.is_file():
                    found = str(candidate)
                    break

    if found:
        resolved = Path(found).resolve()
        return str(resolved), str(resolved.parent)
    return None, None


@dataclass
class YouTubeDownloadConfig:
    """Configuration for YouTube downloads."""

    audio_format: str = "wav"
    sample_rate: int = 24000
    channels: int = 1
    download_video: bool = False
    subtitle_langs: tuple[str, ...] = ("en", "vi")
    include_auto_subtitles: bool = True
    subtitle_format: str = "vtt"
    yt_dlp_bin: str = "yt-dlp"
    ffmpeg_location: str | None = None


class YouTubeDownloader:
    """Downloads audio (and optional video + subtitles) from YouTube using yt-dlp."""

    def __init__(self, config: YouTubeDownloadConfig | None = None) -> None:
        self.config = config or YouTubeDownloadConfig()

    def _ensure_binary(self) -> str:
        resolved = shutil.which(self.config.yt_dlp_bin)
        if not resolved:
            raise RuntimeError(
                f"'{self.config.yt_dlp_bin}' was not found on PATH. "
                "Install it with: pip install yt-dlp"
            )
        return resolved

    def _fetch_metadata(self, yt_dlp: str, url: str) -> dict:
        cmd = [yt_dlp, "--dump-single-json", "--no-playlist", "--skip-download", url]
        proc = subprocess.run(cmd, check=True, capture_output=True, text=True)
        return json.loads(proc.stdout)

    def _build_download_command(
        self, yt_dlp: str, url: str, target_dir: Path, video_id: str
    ) -> list[str]:
        output_template = str(target_dir / f"{video_id}.%(ext)s")
        cmd: list[str] = [
            yt_dlp,
            "--no-playlist",
            "-o",
            output_template,
        ]

        _ffmpeg_exe, ffmpeg_dir = resolve_ffmpeg(self.config.ffmpeg_location)
        if ffmpeg_dir:
            cmd.extend(["--ffmpeg-location", ffmpeg_dir])

        if self.config.download_video:
            cmd.extend(["-f", "bv*+ba/b", "--merge-output-format", "mp4"])
        else:
            cmd.extend(
                [
                    "-x",
                    "--audio-format",
                    self.config.audio_format,
                    "--postprocessor-args",
                    f"ffmpeg:-ar {self.config.sample_rate} -ac {self.config.channels}",
                ]
            )

        if self.config.subtitle_langs:
            cmd.append("--write-subs")
            if self.config.include_auto_subtitles:
                cmd.append("--write-auto-subs")
            cmd.extend(["--sub-langs", ",".join(self.config.subtitle_langs)])
            cmd.extend(["--sub-format", self.config.subtitle_format])

        cmd.append(url)
        return cmd

    def _find_best_subtitle(
        self, target_dir: Path, video_id: str, preferred_langs: Sequence[str]
    ) -> tuple[Path | None, str | None]:
        candidates = sorted(target_dir.glob(f"{video_id}.*.vtt")) + sorted(
            target_dir.glob(f"{video_id}.*.srt")
        )
        if not candidates:
            return None, None

        for lang in preferred_langs:
            for path in candidates:
                parts = path.name.split(".")
                if len(parts) >= 3 and parts[-2].lower().startswith(lang.lower()):
                    return path, parts[-2]

        first = candidates[0]
        parts = first.name.split(".")
        lang = parts[-2] if len(parts) >= 3 else None
        return first, lang

    def download(self, url: str, output_dir: Path | str) -> DownloadResult:
        """Download audio, optional video, and available subtitles for a YouTube URL."""
        yt_dlp = self._ensure_binary()
        out_root = Path(output_dir)
        out_root.mkdir(parents=True, exist_ok=True)

        info = self._fetch_metadata(yt_dlp, url)
        video_id = str(info.get("id", "youtube_video"))
        title = str(info.get("title", video_id))

        target_dir = out_root / video_id
        target_dir.mkdir(parents=True, exist_ok=True)

        cmd = self._build_download_command(yt_dlp, url, target_dir, video_id)
        subprocess.run(cmd, check=True)

        video_path: Path | None = None
        if self.config.download_video:
            candidate_video = target_dir / f"{video_id}.mp4"
            if candidate_video.exists():
                video_path = candidate_video
            audio_path = target_dir / f"{video_id}.{self.config.audio_format}"
            if not audio_path.exists() and video_path is not None:
                self._extract_audio_from_video(video_path, audio_path)
        else:
            audio_path = target_dir / f"{video_id}.{self.config.audio_format}"

        if not audio_path.exists():
            raise FileNotFoundError(
                f"Expected downloaded audio at {audio_path}, but it was not created."
            )

        subtitle_path, subtitle_lang = self._find_best_subtitle(
            target_dir, video_id, self.config.subtitle_langs
        )

        return DownloadResult(
            url=url,
            video_id=video_id,
            title=title,
            audio_path=audio_path,
            video_path=video_path,
            subtitle_path=subtitle_path,
            subtitle_language=subtitle_lang,
        )

    def _extract_audio_from_video(self, video_path: Path, audio_path: Path) -> None:
        ffmpeg, _ = resolve_ffmpeg(self.config.ffmpeg_location)
        if not ffmpeg:
            raise RuntimeError(
                "'ffmpeg' was not found on PATH. Install ffmpeg to extract audio."
            )
        cmd = [
            ffmpeg,
            "-y",
            "-i",
            str(video_path),
            "-vn",
            "-ar",
            str(self.config.sample_rate),
            "-ac",
            str(self.config.channels),
            str(audio_path),
        ]
        subprocess.run(cmd, check=True)
