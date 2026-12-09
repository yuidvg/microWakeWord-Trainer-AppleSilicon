"""Exercise scripts_macos/feature_cache.sh in a scratch training directory."""

import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
FEATURE_CACHE = ROOT / "scripts_macos" / "feature_cache.sh"
TRAIN_SCRIPT = ROOT / "train_microwakeword_macos.sh"
# The stock macOS bash is 3.2; prefer it so newer-bash syntax is caught.
BASH = "/bin/bash" if Path("/bin/bash").exists() else shutil.which("bash")

FEATURE_DIRS = {
    "generated": "generated_augmented_features",
    "personal": "personal_augmented_features",
    "reviewed_negative": "reviewed_negative_features",
    "generated_negative": "generated_negative_features",
    "boundary": "boundary_negative_features",
}

# Plans every feature set named in SETS with the input key in KEY_<set>, then
# stands in for make_features.py by creating the planned directories.
DRIVER = r"""
set -euo pipefail
source "$FEATURE_CACHE"
FEATURE_COMMON_KEY="$(compute_feature_common_key)"
for feature_set in $SETS; do
  input_key_variable="KEY_${feature_set}"
  features_dir_variable="DIR_${feature_set}"
  plan_feature_set "$feature_set" "${!features_dir_variable}" "${!input_key_variable}" >/dev/null
done
if [[ ${#PLANNED_FEATURE_SETS[@]} -gt 0 ]]; then
  printf 'PLANNED %s\n' "${PLANNED_FEATURE_SETS[*]}"
  if [[ "${FAIL_BUILD:-0}" == "1" ]]; then
    mkdir -p "${PLANNED_FEATURE_DIRS[0]}/training"
    exit 3
  fi
  for features_dir in "${PLANNED_FEATURE_DIRS[@]}"; do
    mkdir -p "$features_dir/training" "$features_dir/validation" "$features_dir/testing"
  done
  write_planned_feature_cache_keys
else
  printf 'PLANNED\n'
fi
"""


@unittest.skipIf(BASH is None, "bash is required")
class FeatureCacheTests(unittest.TestCase):
    def setUp(self) -> None:
        self._temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self._temporary.cleanup)
        root = Path(self._temporary.name)
        self.source = self.make_source(root / "source")
        self.work = root / "work"
        for name, count in (("mit_rirs", 1), ("audioset_16k", 2), ("fma_16k", 1), ("chime_16k", 1)):
            (self.work / name).mkdir(parents=True)
            for index in range(count):
                (self.work / name / f"{index}.wav").write_bytes(b"")
        self.keys = {
            "generated": "sample-key:stamp",
            "personal": "personal-1",
            "reviewed_negative": "reviewed-1",
            "generated_negative": "none",
            "boundary": "boundary-1",
        }

    @staticmethod
    def make_source(directory: Path) -> Path:
        (directory / "scripts_macos").mkdir(parents=True)
        (directory / "scripts_macos" / "make_features.py").write_text("features v1\n")
        (directory / "voice_mix.py").write_text("splits v1\n")
        return directory

    def plan(self, *, sets=tuple(FEATURE_DIRS), source=None, fail_build=False) -> set[str]:
        environment = dict(os.environ)
        environment.update(
            FEATURE_CACHE=str(FEATURE_CACHE),
            SOURCE_DIR=str(source or self.source),
            SETS=" ".join(sets),
            FAIL_BUILD="1" if fail_build else "0",
        )
        for feature_set, directory in FEATURE_DIRS.items():
            environment[f"KEY_{feature_set}"] = self.keys[feature_set]
            environment[f"DIR_{feature_set}"] = directory
        result = subprocess.run(
            [BASH, "-c", DRIVER],
            cwd=self.work,
            env=environment,
            capture_output=True,
            text=True,
        )
        if not fail_build:
            self.assertEqual(result.returncode, 0, result.stderr)
        planned = [
            line for line in result.stdout.splitlines() if line.startswith("PLANNED")
        ]
        self.assertEqual(len(planned), 1, result.stdout + result.stderr)
        return set(planned[0].split()[1:])

    def mark(self, feature_set: str) -> Path:
        """Drop a file that only survives if the directory is not rebuilt."""
        marker = self.work / FEATURE_DIRS[feature_set] / "training" / "kept"
        marker.write_text("kept")
        return marker

    def test_first_run_builds_every_set_with_input_and_second_run_none(self) -> None:
        with_input = {"generated", "personal", "reviewed_negative", "boundary"}
        self.assertEqual(self.plan(), with_input)
        self.assertFalse((self.work / "generated_negative_features").exists())
        self.assertEqual(self.plan(), set())

    def test_new_personal_samples_rebuild_only_personal_features(self) -> None:
        self.plan()
        kept = [self.mark(name) for name in ("generated", "reviewed_negative", "boundary")]
        rebuilt = self.mark("personal")
        self.keys["personal"] = "personal-2"
        self.assertEqual(self.plan(), {"personal"})
        for marker in kept:
            self.assertTrue(marker.exists(), marker)
        self.assertFalse(rebuilt.exists())

    def test_each_set_is_keyed_by_its_own_input(self) -> None:
        self.plan()
        for feature_set in ("generated", "reviewed_negative", "boundary"):
            self.keys[feature_set] += "-changed"
            self.assertEqual(self.plan(), {feature_set})

    def test_set_added_later_is_built_without_touching_the_rest(self) -> None:
        self.plan()
        marker = self.mark("generated")
        self.keys["generated_negative"] = "near-miss-1"
        self.assertEqual(self.plan(), {"generated_negative"})
        self.assertTrue(marker.exists())

    def test_set_without_input_loses_its_directory(self) -> None:
        self.plan()
        self.keys["personal"] = "none"
        self.assertEqual(self.plan(), set())
        self.assertFalse((self.work / "personal_augmented_features").exists())
        self.assertTrue((self.work / "generated_augmented_features").exists())

    def test_set_left_out_of_the_run_is_not_touched(self) -> None:
        self.plan()
        marker = self.mark("boundary")
        self.keys["boundary"] = "boundary-2"
        without_boundary = tuple(name for name in FEATURE_DIRS if name != "boundary")
        self.assertEqual(self.plan(sets=without_boundary), set())
        self.assertTrue(marker.exists())

    def test_shared_inputs_rebuild_every_set(self) -> None:
        with_input = self.plan()
        (self.source / "scripts_macos" / "make_features.py").write_text("features v2\n")
        self.assertEqual(self.plan(), with_input)
        (self.source / "voice_mix.py").write_text("splits v2\n")
        self.assertEqual(self.plan(), with_input)
        (self.work / "chime_16k" / "new.wav").write_bytes(b"")
        self.assertEqual(self.plan(), with_input)
        (self.work / "generated_samples").mkdir()
        (self.work / "generated_samples" / ".sample_metadata.jsonl").write_text("{}\n")
        self.assertEqual(self.plan(), with_input)
        self.assertEqual(self.plan(), set())

    def test_same_scripts_at_another_path_or_time_keep_the_cache(self) -> None:
        self.plan()
        relocated = self.make_source(Path(self._temporary.name) / "relocated")
        os.utime(relocated / "scripts_macos" / "make_features.py", (1, 1))
        os.utime(relocated / "voice_mix.py", (1, 1))
        self.assertEqual(self.plan(source=relocated), set())

    def test_key_written_by_the_single_combined_scheme_is_rebuilt_once(self) -> None:
        self.plan()
        for feature_set in ("generated", "personal", "reviewed_negative"):
            (self.work / FEATURE_DIRS[feature_set] / ".cache_key").write_text(
                "key-from-the-single-combined-scheme\n"
            )
        (self.work / "boundary_negative_features" / ".cache_key").unlink()
        everything = {"generated", "personal", "reviewed_negative", "boundary"}
        self.assertEqual(self.plan(), everything)
        self.assertEqual(self.plan(), set())

    def test_interrupted_build_is_repeated(self) -> None:
        with_input = {"generated", "personal", "reviewed_negative", "boundary"}
        self.assertEqual(self.plan(fail_build=True), with_input)
        self.assertEqual(self.plan(), with_input)

    def test_training_script_plans_one_feature_set_at_a_time(self) -> None:
        script = TRAIN_SCRIPT.read_text(encoding="utf-8")
        self.assertIn('source "$SOURCE_DIR/scripts_macos/feature_cache.sh"', script)
        for feature_set, directory in FEATURE_DIRS.items():
            self.assertIn(f"plan_feature_set {feature_set} {directory} ", script)
        self.assertNotIn("compute_feature_cache_key", script)
        self.assertNotIn(
            "rm -rf generated_augmented_features personal_augmented_features", script
        )
        boundary_plan = script.index("plan_feature_set boundary ")
        guard = script.rfind('if [[ "$SKIP_BOUNDARY" != "1" ]]; then', 0, boundary_plan)
        self.assertNotEqual(guard, -1)
        self.assertNotIn("\nfi\n", script[guard:boundary_plan])


if __name__ == "__main__":
    unittest.main()
