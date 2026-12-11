import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import yaml


REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT / "scripts_macos" / "write_training_yaml.py"


class WriteTrainingYamlTests(unittest.TestCase):
    def test_single_generated_features_dir(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "generated_augmented_features").mkdir()
            subprocess.run([sys.executable, str(SCRIPT)], cwd=root, check=True)
            config = yaml.safe_load((root / "training_parameters.yaml").read_text(encoding="utf-8"))
            self.assertEqual(config["features"][0]["features_dir"], "generated_augmented_features")
            self.assertEqual(config["features"][0]["sampling_weight"], 2.0)

    def test_multi_generated_features_dirs_split_weight_equally(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "generated_augmented_features_00").mkdir()
            (root / "generated_augmented_features_01").mkdir()
            (root / "personal_augmented_features" / "training").mkdir(parents=True)
            (root / "reviewed_negative_features" / "training").mkdir(parents=True)

            subprocess.run([sys.executable, str(SCRIPT)], cwd=root, check=True)
            config = yaml.safe_load((root / "training_parameters.yaml").read_text(encoding="utf-8"))
            dirs = [entry["features_dir"] for entry in config["features"]]
            self.assertEqual(
                dirs[:4],
                [
                    "generated_augmented_features_00",
                    "generated_augmented_features_01",
                    "personal_augmented_features",
                    "reviewed_negative_features",
                ],
            )
            self.assertEqual(config["features"][0]["sampling_weight"], 1.0)
            self.assertEqual(config["features"][1]["sampling_weight"], 1.0)
            self.assertEqual(config["features"][2]["sampling_weight"], 3.0)
            self.assertEqual(config["features"][3]["sampling_weight"], 8.0)


if __name__ == "__main__":
    unittest.main()
