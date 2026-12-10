"""convert_recordings_to_pcm16.py must accept the WAV files people really have.

The failing case that motivated it: a 32-bit float WAV. Python's `wave`
module, which microwakeword uses to measure clip durations, rejects it with
"unknown format: 3".
"""

import tempfile
import unittest
import wave
from pathlib import Path

try:
    import numpy
    import soundfile
    from scripts_macos import convert_recordings_to_pcm16 as converter
except ModuleNotFoundError:
    numpy = None
    soundfile = None
    converter = None


def write_tone(path: Path, *, seconds: float, sample_rate: int, subtype: str, channels: int = 1) -> None:
    time = numpy.arange(int(seconds * sample_rate)) / sample_rate
    tone = 0.3 * numpy.sin(2 * numpy.pi * 440 * time)
    data = tone if channels == 1 else numpy.stack([tone] * channels, axis=1)
    soundfile.write(str(path), data, sample_rate, subtype=subtype)


def read_parameters(path: Path) -> tuple[int, int, int, float]:
    with wave.open(str(path), "rb") as source:
        return (
            source.getnchannels(),
            source.getsampwidth(),
            source.getframerate(),
            source.getnframes() / source.getframerate(),
        )


class PieceBoundsTests(unittest.TestCase):
    @unittest.skipIf(converter is None, "soundfile is installed by the trainer environment")
    def test_short_recording_is_one_piece(self) -> None:
        self.assertEqual(converter.piece_bounds(100, 400, 25), [(0, 100)])

    @unittest.skipIf(converter is None, "soundfile is installed by the trainer environment")
    def test_long_recording_is_covered_without_gaps(self) -> None:
        self.assertEqual(
            converter.piece_bounds(1000, 400, 25),
            [(0, 400), (400, 800), (800, 1000)],
        )

    @unittest.skipIf(converter is None, "soundfile is installed by the trainer environment")
    def test_tiny_remainder_is_left_out(self) -> None:
        self.assertEqual(converter.piece_bounds(810, 400, 25), [(0, 400), (400, 800)])


@unittest.skipIf(converter is None, "soundfile and librosa are installed by the trainer environment")
class ConvertTests(unittest.TestCase):
    def test_float_stereo_48k_becomes_16k_mono_pcm16(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "in"
            source.mkdir()
            write_tone(source / "float.wav", seconds=1.0, sample_rate=48000, subtype="FLOAT", channels=2)
            # The exact failure this script exists for.
            with self.assertRaises(wave.Error):
                wave.open(str(source / "float.wav"), "rb")

            result = converter.convert(source, root / "out", None)

            self.assertEqual(result, {"recordings": 1, "files": 1, "split": 0, "too_long": 0})
            channels, width, rate, seconds = read_parameters(root / "out" / "float.wav")
            self.assertEqual((channels, width, rate), (1, 2, 16000))
            self.assertAlmostEqual(seconds, 1.0, places=2)

    def test_mixed_formats_come_out_with_one_format(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "in"
            source.mkdir()
            write_tone(source / "a.wav", seconds=0.5, sample_rate=44100, subtype="PCM_24")
            write_tone(source / "b.wav", seconds=0.5, sample_rate=16000, subtype="PCM_16")
            write_tone(source / "c.wav", seconds=0.5, sample_rate=22050, subtype="DOUBLE")

            converter.convert(source, root / "out", None)

            formats = {read_parameters(path)[:3] for path in (root / "out").glob("*.wav")}
            self.assertEqual(formats, {(1, 2, 16000)})

    def test_long_negative_is_cut_into_pieces_shorter_than_five_seconds(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "in"
            source.mkdir()
            write_tone(source / "long.wav", seconds=9.0, sample_rate=16000, subtype="FLOAT")
            write_tone(source / "short.wav", seconds=2.0, sample_rate=16000, subtype="FLOAT")

            result = converter.convert(source, root / "out", 4.0)

            self.assertEqual(result, {"recordings": 2, "files": 4, "split": 1, "too_long": 0})
            names = sorted(path.name for path in (root / "out").glob("*.wav"))
            self.assertEqual(names, ["long-0000.wav", "long-0001.wav", "long-0002.wav", "short.wav"])
            durations = [read_parameters(root / "out" / name)[3] for name in names]
            self.assertAlmostEqual(sum(durations[:3]), 9.0, places=2)
            self.assertTrue(all(duration < converter.MAX_USED_SECONDS for duration in durations))

    def test_long_positive_is_kept_whole_and_counted(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "in"
            source.mkdir()
            write_tone(source / "long.wav", seconds=6.0, sample_rate=16000, subtype="PCM_16")

            result = converter.convert(source, root / "out", None)

            self.assertEqual(result["too_long"], 1)
            self.assertAlmostEqual(read_parameters(root / "out" / "long.wav")[3], 6.0, places=2)

    def test_only_wav_files_directly_inside_are_read(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "in"
            (source / "nested").mkdir(parents=True)
            write_tone(source / "top.wav", seconds=0.5, sample_rate=16000, subtype="PCM_16")
            write_tone(source / "nested" / "deep.wav", seconds=0.5, sample_rate=16000, subtype="PCM_16")
            (source / "notes.txt").write_text("not audio")

            result = converter.convert(source, root / "out", None)

            self.assertEqual(result["recordings"], 1)
            self.assertEqual([path.name for path in (root / "out").iterdir()], ["top.wav"])


if __name__ == "__main__":
    unittest.main()
