"""convert_recordings_to_pcm16.py must accept the WAV files people really have.

The failing case that motivated it: a 32-bit float WAV. Python's `wave`
module, which microwakeword uses to measure clip durations, rejects it with
"unknown format: 3".

Which recordings are too long to be used is judged apart from the conversion,
by --report-long, on the files as they are once their trailing silence has
been trimmed: those are the files the features are taken from.
"""

import contextlib
import io
import os
import subprocess
import sys
import tempfile
import unittest
import unittest.mock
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

SCRIPT = Path(__file__).resolve().parents[1] / "scripts_macos" / "convert_recordings_to_pcm16.py"


def write_tone(
    path: Path,
    *,
    seconds: float,
    sample_rate: int,
    subtype: str,
    channels: int = 1,
    silence_seconds: float = 0.0,
) -> None:
    """A tone, followed by silence_seconds of silence."""
    time = numpy.arange(int(seconds * sample_rate)) / sample_rate
    tone = 0.3 * numpy.sin(2 * numpy.pi * 440 * time)
    tone = numpy.concatenate([tone, numpy.zeros(int(silence_seconds * sample_rate))])
    data = tone if channels == 1 else numpy.stack([tone] * channels, axis=1)
    soundfile.write(str(path), data, sample_rate, subtype=subtype)


def cut_to(path: Path, seconds: float) -> None:
    """Keep the start of a file, written the way trim_silence.py writes its cut."""
    samples, sample_rate = soundfile.read(str(path))
    soundfile.write(str(path), samples[: int(seconds * sample_rate)], sample_rate, subtype="PCM_16")


def read_parameters(path: Path) -> tuple[int, int, int, float]:
    with wave.open(str(path), "rb") as source:
        return (
            source.getnchannels(),
            source.getsampwidth(),
            source.getframerate(),
            source.getnframes() / source.getframerate(),
        )


def run_script(*arguments: str) -> subprocess.CompletedProcess:
    """Run the script as a stage does: a program whose exit status decides."""
    return subprocess.run(
        [sys.executable, str(SCRIPT), *arguments],
        capture_output=True,
        encoding="utf-8",
        check=False,
        # The messages are not ASCII; the tester's locale must not matter.
        env=dict(os.environ, PYTHONIOENCODING="utf-8"),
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

            self.assertEqual(result, {"recordings": 1, "files": 1, "split": 0})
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

            self.assertEqual(result, {"recordings": 2, "files": 4, "split": 1})
            names = sorted(path.name for path in (root / "out").glob("*.wav"))
            self.assertEqual(names, ["long-0000.wav", "long-0001.wav", "long-0002.wav", "short.wav"])
            durations = [read_parameters(root / "out" / name)[3] for name in names]
            self.assertAlmostEqual(sum(durations[:3]), 9.0, places=2)
            self.assertTrue(all(duration < converter.MAX_USED_SECONDS for duration in durations))

    def test_piece_length_must_be_one_that_is_kept_and_below_five_seconds(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "in"
            source.mkdir()
            write_tone(source / "long.wav", seconds=9.0, sample_rate=16000, subtype="PCM_16")

            # A piece of five seconds is left out like the recording it was cut
            # from, and one below a quarter of a second is too short to keep:
            # below one sample there would be no piece at all.
            for seconds in ("0", "-1", "0.00001", "0.1", "0.2499", "nan", "5", "6"):
                with self.subTest(seconds=seconds):
                    result = run_script(
                        "--input", str(source), "--output", str(root / "out"), "--split-seconds", seconds
                    )

                    self.assertEqual(result.returncode, 2)
                    self.assertIn("--split-seconds must be at least 0.25 and below 5", result.stderr)
                    self.assertFalse((root / "out").exists())

            # The shortest piece that is kept.
            result = run_script(
                "--input", str(source), "--output", str(root / "out"), "--split-seconds", "0.25"
            )

            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(len(list((root / "out").glob("*.wav"))), 36)

    def test_long_positive_is_kept_whole(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "in"
            source.mkdir()
            write_tone(source / "long.wav", seconds=6.0, sample_rate=16000, subtype="PCM_16")

            result = converter.convert(source, root / "out", None)

            self.assertEqual(result, {"recordings": 1, "files": 1, "split": 0})
            self.assertAlmostEqual(read_parameters(root / "out" / "long.wav")[3], 6.0, places=2)

    def test_recording_long_only_by_its_trailing_silence_is_never_named_as_unused(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "in"
            source.mkdir()
            write_tone(
                source / "wake.wav", seconds=1.0, silence_seconds=5.0, sample_rate=16000, subtype="PCM_16"
            )

            converted = run_script("--input", str(source), "--output", str(root / "out"))

            # Six seconds now, but the silence goes before the features are
            # taken, so the conversion has nothing to say about its length.
            self.assertEqual(converted.returncode, 0, converted.stderr)
            self.assertAlmostEqual(read_parameters(root / "out" / "wake.wav")[3], 6.0, places=2)
            self.assertNotIn("wake.wav", converted.stderr)
            self.assertNotIn("will not be used", converted.stderr)
            self.assertEqual(
                converted.stdout, "✅ 1 recording(s) written as 1 16 kHz mono PCM16 file(s); 0 split\n"
            )

            # What trim_silence.py leaves of it is short enough, and is used.
            cut_to(root / "out" / "wake.wav", 1.02)
            reported = run_script("--report-long", str(root / "out"))

            self.assertEqual((reported.returncode, reported.stdout, reported.stderr), (0, "", ""))

    def test_folder_without_a_recording_stops_the_conversion(self) -> None:
        cases = {
            "empty": [],
            "other files": ["notes.txt", "take.flac"],
            "only in a folder": ["takes/one.wav"],
        }
        for name, files in cases.items():
            with self.subTest(name=name), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                source = root / "in"
                source.mkdir()
                for file in files:
                    (source / file).parent.mkdir(parents=True, exist_ok=True)
                    (source / file).write_bytes(b"RIFF")

                with self.assertRaises(SystemExit) as stopped:
                    converter.convert(source, root / "out", None)

                self.assertIn(f"{source} holds no recording", str(stopped.exception))
                self.assertFalse((root / "out").exists())

    def test_conversion_without_a_recording_is_not_reported_as_done(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "in").mkdir()

            for split in ([], ["--split-seconds", "4"]):
                with self.subTest(split=split):
                    result = run_script("--input", str(root / "in"), "--output", str(root / "out"), *split)

                    # A stage is recorded as built when its program exits 0.
                    self.assertEqual(result.returncode, 1)
                    self.assertIn("holds no recording", result.stderr)
                    self.assertEqual(result.stdout, "")

    def test_folder_that_is_not_there_stops_the_conversion(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)

            with self.assertRaises(SystemExit) as stopped:
                converter.convert(root / "missing", root / "out", None)

            self.assertIn(f"{root / 'missing'} is not a folder", str(stopped.exception))
            self.assertFalse((root / "out").exists())

    def test_recording_without_audio_stops_the_conversion(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "in"
            source.mkdir()
            # A WAV file that is complete and holds not one sample.
            soundfile.write(str(source / "empty.wav"), numpy.zeros(0), 16000, subtype="PCM_16")

            for split in (None, 4.0):
                with self.subTest(split=split):
                    with self.assertRaises(SystemExit) as stopped:
                        converter.convert(source, root / "out", split)

                    self.assertIn("empty.wav holds no audio", str(stopped.exception))
                    # Written, it would be a clip of no length among the others.
                    self.assertEqual(list((root / "out").iterdir()), [])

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

    def test_folder_named_like_a_recording_is_not_read_as_one(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "in"
            (source / "takes.wav").mkdir(parents=True)
            write_tone(source / "takes.wav" / "one.wav", seconds=0.5, sample_rate=16000, subtype="PCM_16")

            with self.assertRaises(SystemExit) as stopped:
                converter.convert(source, root / "out", None)

            self.assertIn(f"{source} holds no recording", str(stopped.exception))

            # Beside a recording the folder is passed over.
            write_tone(source / "top.wav", seconds=0.5, sample_rate=16000, subtype="PCM_16")

            result = converter.convert(source, root / "out", None)

            self.assertEqual(result["recordings"], 1)
            self.assertEqual([path.name for path in (root / "out").iterdir()], ["top.wav"])

    def test_extension_in_capitals_is_read_and_written_in_lowercase(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "in"
            source.mkdir()
            write_tone(source / "ZOOM0001.WAV", seconds=0.5, sample_rate=48000, subtype="PCM_24")
            write_tone(source / "long.Wav", seconds=9.0, sample_rate=16000, subtype="PCM_16")

            result = converter.convert(source, root / "out", 4.0)

            self.assertEqual(result["recordings"], 2)
            # Exactly the names feature extraction finds with *.wav.
            self.assertEqual(
                sorted(path.name for path in (root / "out").glob("*.wav")),
                ["ZOOM0001.wav", "long-0000.wav", "long-0001.wav", "long-0002.wav"],
            )
            self.assertEqual(len(list((root / "out").iterdir())), 4)

    def test_two_recordings_are_never_written_to_one_name(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "in"
            source.mkdir()
            # A nine-second recording is cut into take-0000.wav, take-0001.wav, ...
            write_tone(source / "take.wav", seconds=9.0, sample_rate=16000, subtype="PCM_16")
            write_tone(source / "take-0001.wav", seconds=1.0, sample_rate=16000, subtype="PCM_16")

            with self.assertRaises(SystemExit) as stopped:
                converter.convert(source, root / "out", 4.0)

            self.assertIn("would both be written as take-0001.wav", str(stopped.exception))

    def test_names_that_differ_only_in_case_count_as_one_name(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "in"
            source.mkdir()
            # The second piece of Take.wav is Take-0001.wav. A Mac's volume
            # takes that and take-0001.wav for one file, and the recording
            # written last would replace the piece.
            write_tone(source / "Take.wav", seconds=9.0, sample_rate=16000, subtype="PCM_16")
            write_tone(source / "take-0001.wav", seconds=1.0, sample_rate=16000, subtype="PCM_16")

            with self.assertRaises(SystemExit) as stopped:
                converter.convert(source, root / "out", 4.0)

            self.assertIn(
                "Take.wav and take-0001.wav would both be written as take-0001.wav", str(stopped.exception)
            )

    def test_two_recordings_whose_names_differ_only_in_case_are_refused(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            # A Mac's volume cannot hold A.wav beside a.wav, a card from a
            # recorder can: the two are listed from two folders here.
            sources = [root / "one" / "A.wav", root / "two" / "a.wav"]
            for source in sources:
                source.parent.mkdir()
                write_tone(source, seconds=0.5, sample_rate=16000, subtype="PCM_16")

            with unittest.mock.patch.object(converter, "recordings_in", return_value=sources), \
                    self.assertRaises(SystemExit) as stopped:
                converter.convert(root / "one", root / "out", None)

            self.assertIn("A.wav and a.wav would both be written as a.wav", str(stopped.exception))


@unittest.skipIf(converter is None, "soundfile is installed by the trainer environment")
class ReportLongTests(unittest.TestCase):
    """--report-long, on a folder as trim_silence.py leaves it."""

    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.folder = Path(directory.name) / "personal_samples"
        self.folder.mkdir()

    def recording(self, name: str, seconds: float) -> None:
        """A recording in the form the conversion and the trimming write."""
        (self.folder / name).parent.mkdir(parents=True, exist_ok=True)
        write_tone(self.folder / name, seconds=seconds, sample_rate=16000, subtype="PCM_16")

    def report(self) -> list[str]:
        """The names report_long() returns, with what it prints kept off the test output."""
        with contextlib.redirect_stderr(io.StringIO()):
            return converter.report_long(self.folder)

    def test_recordings_that_are_still_long_are_named(self) -> None:
        self.recording("long.wav", 6.0)
        self.recording("longer.wav", 7.5)
        self.recording("short.wav", 1.0)

        result = run_script("--report-long", str(self.folder))

        # A warning, not a failure: the training goes on with short.wav.
        self.assertEqual(result.returncode, 0)
        self.assertEqual(result.stdout, "")
        self.assertEqual(
            result.stderr,
            "⚠️ 2 recording(s) are still 5 s or longer after their trailing silence was trimmed "
            "and will not be used for training: long.wav, longer.wav\n",
        )

    def test_nothing_is_printed_when_every_recording_is_short_enough(self) -> None:
        self.recording("one.wav", 1.0)
        self.recording("two.wav", 4.9)

        result = run_script("--report-long", str(self.folder))

        self.assertEqual((result.returncode, result.stdout, result.stderr), (0, "", ""))

    def test_no_usable_recording_stops_the_stage(self) -> None:
        self.recording("one.wav", 6.0)
        self.recording("two.wav", 5.0)

        result = run_script("--report-long", str(self.folder))

        self.assertEqual(result.returncode, 1)
        self.assertIn("None of the 2 recording(s) can be used for training", result.stderr)
        self.assertIn("one utterance of the wake word", result.stderr)
        self.assertEqual(result.stdout, "")

    def test_folder_without_a_recording_stops_the_stage(self) -> None:
        (self.folder / "notes.txt").write_text("not audio")

        result = run_script("--report-long", str(self.folder))

        self.assertEqual(result.returncode, 1)
        self.assertIn(f"{self.folder} holds no recording", result.stderr)

    def test_five_seconds_is_too_long_and_one_sample_less_is_not(self) -> None:
        samples = int(converter.MAX_USED_SECONDS * 16000)
        soundfile.write(str(self.folder / "exact.wav"), numpy.zeros(samples), 16000, subtype="PCM_16")
        soundfile.write(str(self.folder / "under.wav"), numpy.zeros(samples - 1), 16000, subtype="PCM_16")

        self.assertEqual(self.report(), ["exact.wav"])

    def test_named_recordings_are_the_ones_feature_extraction_leaves_out(self) -> None:
        try:
            from microwakeword.audio.clips import Clips
        except ImportError:
            self.skipTest("microwakeword is installed by the trainer environment")
        samples = int(converter.MAX_USED_SECONDS * 16000)
        for name, count in (("exact.wav", samples), ("under.wav", samples - 1), ("over.wav", samples + 1)):
            soundfile.write(str(self.folder / name), numpy.zeros(count), 16000, subtype="PCM_16")
        self.recording("short.wav", 1.0)
        self.recording("long.wav", 6.0)

        # As make_features.py reads the personal recordings.
        used = Clips(
            input_directory=str(self.folder),
            file_pattern="*.wav",
            max_clip_duration_s=5,
            remove_silence=True,
            random_split_seed=10,
            split_count=0.1,
        ).clips

        left_out = sorted({path.name for path in self.folder.iterdir()} - {Path(clip).name for clip in used})
        self.assertEqual(self.report(), left_out)
        self.assertEqual(left_out, ["exact.wav", "long.wav", "over.wav"])

    def test_length_is_read_from_the_file_in_whatever_format_it_has(self) -> None:
        write_tone(self.folder / "float.wav", seconds=6.0, sample_rate=48000, subtype="FLOAT", channels=2)
        write_tone(self.folder / "cd.wav", seconds=4.0, sample_rate=44100, subtype="PCM_24")

        self.assertEqual(self.report(), ["float.wav"])

    def test_files_are_found_as_the_conversion_finds_them(self) -> None:
        self.recording("ZOOM0001.WAV", 6.0)
        self.recording("short.wav", 1.0)
        self.recording("nested/deep.wav", 6.0)
        (self.folder / "notes.txt").write_text("not audio")

        self.assertEqual(self.report(), ["ZOOM0001.WAV"])

    def test_file_that_cannot_be_read_stops_with_its_name(self) -> None:
        self.recording("short.wav", 1.0)
        (self.folder / "broken.wav").write_bytes(b"RIFF")

        with self.assertRaises(SystemExit) as stopped:
            self.report()

        self.assertIn("Cannot read broken.wav", str(stopped.exception))

    def test_report_and_conversion_are_two_modes(self) -> None:
        self.recording("short.wav", 1.0)
        out = self.folder.parent / "out"
        for others in (
            ["--input", str(self.folder)],
            ["--output", str(out)],
            ["--split-seconds", "4"],
            ["--input", str(self.folder), "--output", str(out)],
        ):
            with self.subTest(others=others):
                result = run_script("--report-long", str(self.folder), *others)

                self.assertEqual(result.returncode, 2)
                self.assertIn("--report-long cannot be combined with", result.stderr)
                self.assertFalse(out.exists())

    def test_conversion_needs_both_folders(self) -> None:
        self.recording("short.wav", 1.0)
        out = self.folder.parent / "out"
        for arguments in ([], ["--input", str(self.folder)], ["--output", str(out)], ["--split-seconds", "4"]):
            with self.subTest(arguments=arguments):
                result = run_script(*arguments)

                self.assertEqual(result.returncode, 2)
                self.assertIn("a conversion needs both --input and --output", result.stderr)
                self.assertFalse(out.exists())


if __name__ == "__main__":
    unittest.main()
