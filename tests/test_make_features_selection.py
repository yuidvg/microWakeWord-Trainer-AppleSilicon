"""Run make_features.py against stand-in audio libraries.

The real script needs microwakeword and mmap_ninja, which only exist in the
trainer environment. Stand-ins with the same call signatures let the test
observe which feature directories one invocation writes.
"""

import os
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
MAKE_FEATURES = ROOT / "scripts_macos" / "make_features.py"

STAND_INS = {
    "mmap_ninja/__init__.py": "",
    "mmap_ninja/ragged.py": """
        from pathlib import Path

        class RaggedMmap:
            @staticmethod
            def from_generator(*, out_dir, sample_generator, batch_size, verbose):
                for _ in sample_generator:
                    pass
                Path(out_dir).mkdir(parents=True, exist_ok=True)
    """,
    "microwakeword/__init__.py": "",
    "microwakeword/audio/__init__.py": "",
    "microwakeword/audio/augmentation.py": """
        from types import SimpleNamespace

        class Augmentation:
            def __init__(self, **kwargs):
                self.augment = SimpleNamespace(transforms=[])
    """,
    "microwakeword/audio/clips.py": """
        class Clips:
            def __init__(self, *, input_directory, **kwargs):
                self.input_directory = input_directory
                self.split_clips = {"train": [], "validation": [], "test": []}
    """,
    "microwakeword/audio/spectrograms.py": """
        class SpectrogramGeneration:
            def __init__(self, **kwargs):
                pass

            def spectrogram_generator(self, *, split, repeat):
                return iter(())
    """,
}

FEATURE_DIRS = {
    "generated": "generated_augmented_features",
    "personal": "personal_augmented_features",
    "reviewed_negative": "reviewed_negative_features",
    "generated_negative": "generated_negative_features",
    "boundary": "boundary_negative_features",
}
SAMPLE_DIRS = {
    "generated": "generated_samples",
    "personal": "personal_samples",
    "reviewed_negative": "negative_samples",
    "generated_negative": "generated_negative_samples/combined",
    "boundary": "boundary_negative_samples",
}


class MakeFeaturesSelectionTests(unittest.TestCase):
    def setUp(self) -> None:
        self._temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self._temporary.cleanup)
        root = Path(self._temporary.name)
        self.stand_ins = root / "stand_ins"
        for relative, source in STAND_INS.items():
            path = self.stand_ins / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(textwrap.dedent(source), encoding="utf-8")
        self.work = root / "work"
        for name in ("mit_rirs", "chime_16k", "fma_16k", "audioset_16k"):
            (self.work / name).mkdir(parents=True)

    def add_samples(self, *feature_sets: str) -> None:
        for feature_set in feature_sets:
            directory = self.work / SAMPLE_DIRS[feature_set]
            directory.mkdir(parents=True, exist_ok=True)
            (directory / "sample.wav").write_bytes(b"")

    def run_make_features(self, *arguments: str) -> subprocess.CompletedProcess:
        environment = dict(os.environ)
        environment["PYTHONPATH"] = str(self.stand_ins)
        environment["PYTHONDONTWRITEBYTECODE"] = "1"
        return subprocess.run(
            [sys.executable, str(MAKE_FEATURES), *arguments],
            cwd=self.work,
            env=environment,
            capture_output=True,
            text=True,
        )

    def built_feature_sets(self) -> set[str]:
        return {
            feature_set
            for feature_set, directory in FEATURE_DIRS.items()
            if (self.work / directory / "training" / "wakeword_mmap").is_dir()
        }

    def test_default_builds_every_feature_set_with_samples(self) -> None:
        self.add_samples(*FEATURE_DIRS)
        result = self.run_make_features()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.built_feature_sets(), set(FEATURE_DIRS))

    def test_default_still_requires_boundary_samples(self) -> None:
        self.add_samples("generated")
        result = self.run_make_features()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Missing boundary_negative_samples", result.stderr)

    def test_boundary_can_be_left_out_without_boundary_samples(self) -> None:
        self.add_samples("generated", "personal")
        result = self.run_make_features(
            "--feature-set", "generated", "--feature-set", "personal"
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.built_feature_sets(), {"generated", "personal"})

    def test_unselected_feature_sets_are_not_written(self) -> None:
        self.add_samples(*FEATURE_DIRS)
        result = self.run_make_features("--feature-set", "personal")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.built_feature_sets(), {"personal"})
        self.assertFalse((self.work / "generated_augmented_features").exists())
        self.assertFalse((self.work / "boundary_negative_features").exists())


if __name__ == "__main__":
    unittest.main()
