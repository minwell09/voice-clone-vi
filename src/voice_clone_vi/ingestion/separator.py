"""Vocal separation module for isolating clean speech from background audio."""

from __future__ import annotations

import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

from .schemas import SeparationResult
from .youtube import resolve_ffmpeg


@dataclass
class VocalSeparatorConfig:
    """Configuration for vocal separation."""

    backend: str = "demucs"  # demucs | none
    model_name: str = "htdemucs"
    device: str = "auto"  # auto | cuda | cpu
    sample_rate: int = 24000
    channels: int = 1
    ffmpeg_location: str | None = None


class VocalSeparator:
    """Separates human vocals from background music/noise using Demucs."""

    def __init__(self, config: VocalSeparatorConfig | None = None) -> None:
        self.config = config or VocalSeparatorConfig()

    def separate(self, audio_path: Path | str, output_dir: Path | str) -> SeparationResult:
        """Separate vocals from `audio_path` and write normalized WAV into `output_dir`."""
        src = Path(audio_path)
        if not src.exists():
            raise FileNotFoundError(f"Input audio file not found: {src}")

        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        if self.config.backend == "none":
            return SeparationResult(
                vocals_path=src,
                accompaniment_path=None,
                backend="none",
            )

        if self.config.backend != "demucs":
            raise ValueError(
                f"Unsupported vocal separation backend: {self.config.backend!r}. "
                "Supported backends: 'demucs', 'none'."
            )

        demucs_out = out_dir / "demucs_raw"
        cmd = [
            sys.executable,
            "-m",
            "demucs.separate",
            "--two-stems",
            "vocals",
            "-n",
            self.config.model_name,
            "-o",
            str(demucs_out),
        ]
        if self.config.device in {"cpu", "cuda"}:
            cmd.extend(["-d", self.config.device])
        cmd.append(str(src))

        subprocess.run(cmd, check=True)

        stem_dir = demucs_out / self.config.model_name / src.stem
        raw_vocals = stem_dir / "vocals.wav"
        raw_no_vocals = stem_dir / "no_vocals.wav"
        if not raw_vocals.exists():
            raise FileNotFoundError(
                f"Demucs completed but vocals stem was not found at {raw_vocals}"
            )

        clean_vocals = out_dir / f"{src.stem}_vocals.wav"
        self._normalize_wav(raw_vocals, clean_vocals)

        accompaniment = raw_no_vocals if raw_no_vocals.exists() else None
        return SeparationResult(
            vocals_path=clean_vocals,
            accompaniment_path=accompaniment,
            backend="demucs",
        )

    def _normalize_wav(self, src: Path, dst: Path) -> None:
        ffmpeg, _ = resolve_ffmpeg(self.config.ffmpeg_location)
        if not ffmpeg:
            shutil.copy2(src, dst)
            return

        cmd = [
            ffmpeg,
            "-y",
            "-i",
            str(src),
            "-ar",
            str(self.config.sample_rate),
            "-ac",
            str(self.config.channels),
            "-c:a",
            "pcm_s16le",
            str(dst),
        ]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
