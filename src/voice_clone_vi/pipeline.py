"""End-to-end voice cloning and Vietnamese dubbing pipeline."""

from dataclasses import dataclass
from pathlib import Path


@dataclass
class DubbingResult:
    source_audio: Path
    source_text: str
    vietnamese_text: str
    output_audio: Path


class VoiceCloneViPipeline:
    """Orchestrates ASR -> Vietnamese Translation -> Voice Cloning TTS."""

    def __init__(self, config_path: Path | str = "configs/default.yaml") -> None:
        self.config_path = Path(config_path)

    def run(
        self,
        source_audio: Path | str,
        output_audio: Path | str,
        reference_audio: Path | str | None = None,
    ) -> DubbingResult:
        """Run the end-to-end pipeline.

        Args:
            source_audio: Path to input speech audio.
            output_audio: Path where synthesized Vietnamese audio will be saved.
            reference_audio: Optional clean speaker clip for voice cloning.
                Defaults to `source_audio` if omitted.
        """
        raise NotImplementedError(
            "Wire ASR, Translation, and Voice Cloning TTS backends to run the pipeline."
        )
