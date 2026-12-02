"""Unit tests for the YouTube ingestion, subtitle parsing, and segmentation module."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from voice_clone_vi.ingestion import (  # noqa: E402
    AudioSegmenter,
    DownloadResult,
    IngestionConfig,
    PreparedSegment,
    SegmenterConfig,
    SeparationResult,
    SubtitleSegment,
    VocalSeparatorConfig,
    YouTubeIngestionPipeline,
    consolidate_segments,
    parse_subtitle_file,
    parse_timestamp,
    select_reference_segment,
)


class TestSubtitleParsing(unittest.TestCase):
    def test_parse_timestamp_formats(self) -> None:
        self.assertAlmostEqual(parse_timestamp("00:01:02.500"), 62.5)
        self.assertAlmostEqual(parse_timestamp("01:02,250"), 62.25)
        self.assertAlmostEqual(parse_timestamp("02:00:00.000"), 7200.0)

    def test_parse_vtt_with_rolling_captions(self) -> None:
        vtt_content = """WEBVTT
Kind: captions
Language: en

00:00:01.000 --> 00:00:03.000
Hello <c>world</c>

00:00:03.000 --> 00:00:05.000
Hello world
Hello world welcome to the show

00:00:05.500 --> 00:00:08.000
This is a test &amp; demo.
"""
        with tempfile.TemporaryDirectory() as tmpdir:
            vtt_path = Path(tmpdir) / "sample.en.vtt"
            vtt_path.write_text(vtt_content, encoding="utf-8")
            segments = parse_subtitle_file(vtt_path)

        self.assertEqual(len(segments), 3)
        self.assertEqual(segments[0].text, "Hello world")
        self.assertEqual(segments[1].text, "welcome to the show")
        self.assertEqual(segments[2].text, "This is a test & demo.")

    def test_parse_srt(self) -> None:
        srt_content = """1
00:00:00,500 --> 00:00:03,000
Xin chào các bạn.

2
00:00:03,200 --> 00:00:07,500
Hôm nay chúng ta thử nghiệm clone giọng nói.
"""
        with tempfile.TemporaryDirectory() as tmpdir:
            srt_path = Path(tmpdir) / "sample.vi.srt"
            srt_path.write_text(srt_content, encoding="utf-8")
            segments = parse_subtitle_file(srt_path)

        self.assertEqual(len(segments), 2)
        self.assertAlmostEqual(segments[0].start, 0.5)
        self.assertAlmostEqual(segments[1].end, 7.5)
        self.assertIn("clone giọng nói", segments[1].text)


class TestSegmentation(unittest.TestCase):
    def test_consolidate_merges_short_adjacent_and_filters_bounds(self) -> None:
        raw = [
            SubtitleSegment(0.0, 0.8, "Hi"),
            SubtitleSegment(0.9, 2.2, "everyone here."),
            SubtitleSegment(5.0, 5.5, "Too short alone."),
            SubtitleSegment(10.0, 30.0, "Way too long segment exceeding max duration."),
            SubtitleSegment(35.0, 42.0, "Perfect length segment."),
        ]
        result = consolidate_segments(raw, min_duration=1.5, max_duration=15.0, max_merge_gap=0.5)
        self.assertEqual(len(result), 2)
        self.assertEqual(result[0].text, "Hi everyone here.")
        self.assertAlmostEqual(result[0].start, 0.0)
        self.assertAlmostEqual(result[0].end, 2.2)
        self.assertEqual(result[1].text, "Perfect length segment.")

    def test_select_reference_segment_prefers_target_window(self) -> None:
        segs = [
            PreparedSegment("seg_0001", Path("seg_0001.wav"), 0.0, 2.5, 2.5, "short"),
            PreparedSegment("seg_0002", Path("seg_0002.wav"), 3.0, 11.8, 8.8, "ideal"),
            PreparedSegment("seg_0003", Path("seg_0003.wav"), 12.0, 26.0, 14.0, "long"),
        ]
        best = select_reference_segment(segs, min_duration=6.0, max_duration=12.0)
        self.assertIsNotNone(best)
        assert best is not None
        self.assertEqual(best.segment_id, "seg_0002")


class TestIngestionPipeline(unittest.TestCase):
    def test_end_to_end_pipeline_with_mocks(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            vid_dir = root / "abc123"
            vid_dir.mkdir(parents=True)

            fake_audio = vid_dir / "abc123.wav"
            fake_audio.write_bytes(b"RIFF0000WAVE")
            fake_sub = vid_dir / "abc123.en.vtt"
            fake_sub.write_text(
                "WEBVTT\n\n"
                "00:00:01.000 --> 00:00:04.500\nFirst clean sentence.\n\n"
                "00:00:05.000 --> 00:00:13.500\nSecond longer sentence ideal for voice cloning.\n",
                encoding="utf-8",
            )

            class FakeDownloader:
                def download(self, url: str, output_dir: Path | str) -> DownloadResult:
                    return DownloadResult(
                        url=url,
                        video_id="abc123",
                        title="Demo Talk",
                        audio_path=fake_audio,
                        subtitle_path=fake_sub,
                        subtitle_language="en",
                    )

            class FakeSeparator:
                def separate(self, audio_path: Path | str, output_dir: Path | str) -> SeparationResult:
                    out = Path(output_dir)
                    out.mkdir(parents=True, exist_ok=True)
                    vocals = out / "abc123_vocals.wav"
                    vocals.write_bytes(b"RIFFVOCALS")
                    return SeparationResult(vocals_path=vocals, backend="demucs")

            def fake_slice(
                _self: AudioSegmenter,
                _ffmpeg: str,
                _src: Path,
                _start: float,
                _end: float,
                dest: Path,
            ) -> None:
                dest.write_bytes(b"RIFFCLIP")

            config = IngestionConfig(
                separator=VocalSeparatorConfig(backend="demucs"),
                segmenter=SegmenterConfig(min_duration=1.5, max_duration=15.0),
            )
            segmenter = AudioSegmenter(config.segmenter)

            with (
                patch.object(AudioSegmenter, "_ensure_ffmpeg", return_value="/usr/bin/ffmpeg"),
                patch.object(AudioSegmenter, "_slice_clip", new=fake_slice),
            ):
                pipeline = YouTubeIngestionPipeline(
                    config=config,
                    downloader=FakeDownloader(),  # type: ignore[arg-type]
                    separator=FakeSeparator(),  # type: ignore[arg-type]
                    segmenter=segmenter,
                )
                manifest = pipeline.run("https://www.youtube.com/watch?v=abc123", output_root=root)

            self.assertEqual(len(manifest.segments), 2)
            self.assertTrue(manifest.metadata_jsonl_path.exists())
            self.assertTrue(manifest.metadata_csv_path.exists())
            self.assertIsNotNone(manifest.reference_clip_path)
            assert manifest.reference_clip_path is not None
            self.assertTrue(manifest.reference_clip_path.exists())
            self.assertTrue((manifest.output_dir / "manifest.json").exists())

            rows = [
                json.loads(line)
                for line in manifest.metadata_jsonl_path.read_text(encoding="utf-8").splitlines()
            ]
            self.assertEqual(rows[0]["id"], "seg_0001")
            self.assertEqual(rows[1]["text"], "Second longer sentence ideal for voice cloning.")


if __name__ == "__main__":
    unittest.main()
