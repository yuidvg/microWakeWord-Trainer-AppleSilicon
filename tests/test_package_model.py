import json
import re
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts_macos import package_model


class PackageModelTests(unittest.TestCase):
    def test_packaging_rejects_calibration_from_another_model(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model = root / "detector.tflite"
            model.write_bytes(b"new model")
            calibration = root / "calibration.json"
            calibration.write_text(json.dumps({"model_sha256": "0" * 64}))
            with self.assertRaisesRegex(SystemExit, "different MicroWakeWord model"):
                package_model.package_model(
                    "Hey Tater", "en", calibration, root / "output",
                    source_model=model, source_boundary_model=model,
                )
            self.assertEqual(list((root / "output").iterdir()), [])

    def test_wake_word_package_contains_tater_and_esphome_json(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source_model = root / "source.tflite"
            source_model.write_bytes(b"model")
            boundary_model = root / "boundary.tflite"
            boundary_model.write_bytes(b"boundary")
            boundary_calibration = root / "boundary-calibration.json"
            boundary_calibration.write_text(
                json.dumps(
                    {
                        "probability_cutoff": 0.77,
                        "selected_metrics": {"recall": 0.98},
                    }
                ),
                encoding="utf-8",
            )
            calibration_path = root / "calibration.json"
            calibration_path.write_text(
                json.dumps(
                    {
                        "probability_cutoff": 0.98,
                        "sliding_window_size": 5,
                        "selected_metrics": {"recall": 0.99},
                    }
                ),
                encoding="utf-8",
            )

            model_path, bundle_path, esphome_path = package_model.package_model(
                "Hey Tater",
                "en",
                calibration_path,
                root / "output",
                name_by_wake_word=True,
                source_model=source_model,
                source_boundary_model=boundary_model,
                boundary_calibration_path=boundary_calibration,
            )

            self.assertEqual(model_path.name, "hey_tater.tflite")
            self.assertEqual(bundle_path.name, "hey_tater.wake-bundle.json")
            self.assertEqual(esphome_path.name, "hey_tater.esphome.json")
            self.assertEqual(model_path.read_bytes(), b"model")

            tater_payload = json.loads(bundle_path.read_text(encoding="utf-8"))
            micro_payload = tater_payload["micro_wake_word"]
            esphome_payload = json.loads(esphome_path.read_text(encoding="utf-8"))
            self.assertEqual(
                set(esphome_payload),
                set(package_model.ESPHOME_MANIFEST_KEYS),
            )
            self.assertEqual(esphome_payload["model"], "hey_tater.tflite")
            self.assertEqual(tater_payload["schema_version"], 4)
            self.assertEqual(tater_payload["wake_boundary"]["model"], "hey_tater.boundary.tflite")
            self.assertEqual(
                (bundle_path.parent / "hey_tater.boundary.tflite").read_bytes(),
                b"boundary",
            )
            self.assertEqual(
                tater_payload["wake_boundary"]["training_strategy"],
                "endpoint_hard_negative_v1",
            )
            self.assertEqual(tater_payload["wake_boundary"]["threshold"], 0.77)
            self.assertEqual(
                tater_payload["wake_boundary"]["quality_summary"]["recall"],
                0.98,
            )
            self.assertEqual(esphome_payload["micro"], micro_payload["micro"])
            self.assertIn("tater_native", micro_payload)
            self.assertIn("calibration", micro_payload)
            self.assertFalse((bundle_path.parent / "hey_tater.json").exists())
            self.assertNotIn("tater_native", esphome_payload)
            self.assertNotIn("calibration", esphome_payload)

    def test_skipping_boundary_publishes_detector_only(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source_model = root / "source.tflite"
            source_model.write_bytes(b"model")

            model_path, bundle_path, esphome_path = package_model.package_model(
                "Hey Tater",
                "en",
                root / "missing-calibration.json",
                root / "output",
                name_by_wake_word=True,
                source_model=source_model,
                source_boundary_model=None,
            )

            self.assertEqual(model_path.read_bytes(), b"model")
            self.assertTrue(esphome_path.is_file())
            payload = json.loads(bundle_path.read_text(encoding="utf-8"))
            self.assertIn("micro_wake_word", payload)
            self.assertNotIn("wake_boundary", payload)
            self.assertFalse(
                (bundle_path.parent / "hey_tater.boundary.tflite").exists()
            )

    def test_skipping_boundary_keeps_previously_published_boundary(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source_model = root / "source.tflite"
            source_model.write_bytes(b"model")
            boundary_model = root / "boundary.tflite"
            boundary_model.write_bytes(b"boundary")
            output = root / "output"

            package_model.package_model(
                "Hey Tater",
                "en",
                root / "missing-calibration.json",
                output,
                name_by_wake_word=True,
                source_model=source_model,
                source_boundary_model=boundary_model,
            )
            bundle_path = output / "hey_tater.wake-bundle.json"
            boundary_before = json.loads(bundle_path.read_text(encoding="utf-8"))[
                "wake_boundary"
            ]

            source_model.write_bytes(b"retrained model")
            package_model.package_model(
                "Hey Tater",
                "en",
                root / "missing-calibration.json",
                output,
                name_by_wake_word=True,
                source_model=source_model,
                source_boundary_model=None,
            )

            payload = json.loads(bundle_path.read_text(encoding="utf-8"))
            self.assertEqual(payload["wake_boundary"], boundary_before)
            self.assertEqual(
                (output / "hey_tater.boundary.tflite").read_bytes(), b"boundary"
            )
            self.assertEqual(
                (output / "hey_tater.tflite").read_bytes(), b"retrained model"
            )

    def test_non_ascii_wake_word_keeps_phrase_and_uses_unique_artifact_slug(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source_model = root / "source.tflite"
            source_model.write_bytes(b"model")
            boundary_model = root / "boundary.tflite"
            boundary_model.write_bytes(b"boundary")

            model_path, bundle_path, esphome_path = package_model.package_model(
                "こんにちは タター",
                "ja",
                root / "missing-calibration.json",
                root / "output",
                name_by_wake_word=True,
                source_model=source_model,
                source_boundary_model=boundary_model,
            )

            expected_slug = package_model.safe_slug("こんにちは タター")
            self.assertRegex(expected_slug, r"^wakeword_[0-9a-f]{8}$")
            self.assertEqual(model_path.name, f"{expected_slug}.tflite")
            self.assertEqual(bundle_path.name, f"{expected_slug}.wake-bundle.json")
            self.assertEqual(esphome_path.name, f"{expected_slug}.esphome.json")
            payload = json.loads(bundle_path.read_text(encoding="utf-8"))["micro_wake_word"]
            self.assertEqual(payload["wake_word"], "こんにちは タター")
            self.assertEqual(payload["trained_languages"], ["ja"])

    def test_comma_separated_languages_and_artifact_slug(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source_model = root / "source.tflite"
            source_model.write_bytes(b"model")

            model_path, bundle_path, esphome_path = package_model.package_model(
                "hey jarvis",
                "en, ja",
                root / "missing-calibration.json",
                root / "output",
                name_by_wake_word=True,
                artifact_slug="hey_jarvis",
                source_model=source_model,
                source_boundary_model=None,
            )

            self.assertEqual(model_path.name, "hey_jarvis.tflite")
            self.assertEqual(esphome_path.name, "hey_jarvis.esphome.json")
            esphome_payload = json.loads(esphome_path.read_text(encoding="utf-8"))
            self.assertEqual(esphome_payload["trained_languages"], ["en", "ja"])
            bundle_payload = json.loads(bundle_path.read_text(encoding="utf-8"))["micro_wake_word"]
            self.assertEqual(bundle_payload["trained_languages"], ["en", "ja"])

    def test_phrase_and_name_that_begin_with_a_dash_are_read_as_values(self) -> None:
        # The call of the package stage (nix/private-stages.nix): the options
        # with their values in one word, then "--", then the three values.
        arguments = [
            "--output-dir=/out", "--artifact-slug=-tater", "--skip-boundary", "--name-by-wake-word",
            "--", "-hey tater", "en,ja", "detection_calibration.json",
        ]
        with patch.object(sys, "argv", ["package_model.py", *arguments]):
            args = package_model.parse_args()
        self.assertEqual(
            (args.wake_word, args.language, args.calibration),
            ("-hey tater", "en,ja", "detection_calibration.json"),
        )
        self.assertEqual((args.output_dir, args.artifact_slug), ("/out", "-tater"))
        self.assertTrue(args.skip_boundary and args.name_by_wake_word)

    def test_what_mktraining_calls_blank_is_what_this_script_reads_as_nothing(self) -> None:
        # nix/training.nix refuses a phrase, a language or a name of white
        # space alone, because this script strips it to nothing when all the
        # training is done. Its list holds the characters Python strips
        # that [[:space:]] of its pattern does not.
        source = (Path(__file__).resolve().parent.parent / "nix" / "training.nix").read_text(encoding="utf-8")
        listed = re.search(r"whiteSpace = map \(code: [^\n]*\) \[(.*?)\];", source, re.DOTALL)
        entries = listed.group(1).split()
        # Every entry is four hexadecimal digits in lower case, a form JSON
        # takes as a character after a backslash and u. Another form fails
        # here: five digits would be another character with a digit after
        # it. Upper case is refused so that each character has one spelling;
        # the numbers below would show a repeat in any spelling.
        for entry in entries:
            self.assertRegex(entry, r'^"[0-9a-f]{4}"$')
        codes = [int(entry.strip('"'), 16) for entry in entries]
        self.assertEqual(len(codes), len(set(codes)))
        stripped = {code for code in range(sys.maxunicode + 1) if chr(code).isspace()}
        self.assertEqual(sorted(codes), sorted(stripped - set(b" \t\n\v\f\r")))
        nothing = package_model.safe_slug("")
        for code in sorted(stripped):
            with self.subTest(code=f"U+{code:04X}"):
                self.assertEqual(package_model.safe_slug(chr(code) * 2), nothing)
                self.assertEqual(package_model.normalize_languages(f"ja,{chr(code)}"), ["ja"])
        # What is not white space is not nothing: a name without a letter
        # of ASCII is named by its digest, a zero-width space too, and a
        # comma that shares each of its bytes with one of the spaces.
        for kept in ("ジャービス", "\u200b", "ねえ\u3000ジャービス", "、"):
            self.assertNotEqual(package_model.safe_slug(kept), nothing, kept)

    def test_empty_name_in_the_stages_call_is_the_default(self) -> None:
        with patch.object(sys, "argv", ["package_model.py", "--artifact-slug=", "--", "hey tater", "en", "c.json"]):
            given = package_model.parse_args()
        with patch.object(sys, "argv", ["package_model.py", "hey tater", "en", "c.json"]):
            left_out = package_model.parse_args()
        self.assertEqual(given.artifact_slug, left_out.artifact_slug)


if __name__ == "__main__":
    unittest.main()
