#!/usr/bin/env python3
"""Check that features built in stages equal the features of one uncut run.

    compare-cut-features.py --python PYTHON --work DIR [--stages 4]
                            [--feature-set generated]

PYTHON is the interpreter of the trainer environment (nix/python-env.nix).
DIR holds what a feature stage has in its working folder: the clips
(generated_samples; boundary_negative_samples for --feature-set boundary)
and the augmentation folders mit_rirs, chime_16k, fma_16k and audioset_16k
(links will do). Use a small corpus; 48 clips take under a minute.

The clips are split into sets by speaker when their folder holds
.sample_metadata.jsonl, and by a seeded shuffle when that file is missing or
empty. One run exercises only the split its corpus leads to, and says at its
start which one that is. So let one run use a corpus with speaker metadata:
the speaker split is exercised only then. A corpus of lib.mkTtsCorpus never
has that file, because its clips are generated with --child-voice-mix off.
For a small corpus the file can be written by hand, one line for every clip,
    {"file": "0.wav", "speaker_id": "s0", "split": "train"}
where split is train, validation or test and each speaker is in one split.

make_features.py narrows the pitch shift when its working folder holds
generated_samples/.sample_metadata.jsonl, whatever set it builds. For the
generated set a corpus with speaker metadata exercises that as well. For the
boundary set no run of this check does: its builds have the boundary clips
and no generated_samples, which is what a boundary stage has under Nix
(nix/private-stages.nix). The narrowed pitch shift is not compared for the
boundary set.

Augmentation draws at random, so two runs never give the same features. For
this check the draws are pinned to the clip: the n-th time a clip's audio is
augmented, the random generators are seeded from that audio and n. The first
and the second pass over the training clips still differ, and what a clip
turns into no longer depends on what was augmented before it.

With the draws pinned, the script builds the features three times:

  uncut  scripts_macos/make_features.py --feature-set SET, unchanged
  uncut  the same again, to show that the pin holds
  cut    scripts_macos/feature_stages.py, one process per stage

and compares the folders file by file. The exit status is 0 if the staged
result equals the uncut one byte for byte, 1 if it differs, and 2 if the two
uncut runs differ, in which case the comparison says nothing.

Run it again when the microwakeword, audiomentations or mmap_ninja pin moves,
and when make_features.py or feature_stages.py changes. feature_stages.py
stops when make_features.py is not the file it names (REFERENCE_SHA256), so
after a change of make_features.py set that line first, then run
tests/test_feature_stages.py with the flake's trainingPython, and this check
for both feature sets, before anything is built in stages.
"""

from __future__ import annotations

import argparse
import filecmp
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = ROOT / "scripts_macos"
AUGMENTATION = ("mit_rirs", "chime_16k", "fma_16k", "audioset_16k")
# The feature sets that feature_stages.py builds: the folder make_features.py
# reads a set's clips from, and the folder it writes the features to.
SAMPLES = {"generated": "generated_samples", "boundary": "boundary_negative_samples"}
FEATURES = {"generated": "generated_augmented_features", "boundary": "boundary_negative_features"}
# voice_mix.py reads the speakers' sets from this file of the clips' folder.
SPEAKER_METADATA = ".sample_metadata.jsonl"

PIN = '''
import hashlib
import os
import random
from pathlib import Path

import numpy as np
from microwakeword.audio.augmentation import Augmentation

state = Path(os.environ["MWW_PIN_STATE"])
state.mkdir(parents=True, exist_ok=True)
original = Augmentation.augment_clip


def augment_clip(self, input_audio):
    digest = hashlib.sha256(np.ascontiguousarray(input_audio).tobytes()).hexdigest()
    counter = state / digest
    seen = int(counter.read_text()) if counter.exists() else 0
    counter.write_text(str(seen + 1))
    seed = int.from_bytes(hashlib.sha256(f"{digest}:{seen}".encode()).digest()[:4], "big")
    random.seed(seed)
    np.random.seed(seed)
    return original(self, input_audio)


Augmentation.augment_clip = augment_clip
'''

RUN = '''
import runpy
import sys
from pathlib import Path

script, *arguments = sys.argv[1:]
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(script).parent))
import pin  # noqa: F401

sys.argv = [script, *arguments]
runpy.run_path(script, run_name="__main__")
'''


def workspace(root: Path, name: str, source: Path, samples: str) -> Path:
    folder = root / name
    folder.mkdir()
    for entry in (samples, *AUGMENTATION):
        (folder / entry).symlink_to((source / entry).resolve())
    return folder


def run(python: str, tools: Path, folder: Path, pin_state: str, script: Path, *arguments) -> None:
    environment = dict(
        os.environ,
        HOME=str(folder / "home"),
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONUNBUFFERED="1",
        MWW_PIN_STATE=str(folder / pin_state),
    )
    (folder / "home").mkdir(exist_ok=True)
    result = subprocess.run(
        [python, str(tools / "run.py"), str(script), *map(str, arguments)],
        cwd=folder,
        env=environment,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    for line in result.stdout.splitlines():
        if not line.startswith("@@trainer-progress"):
            print(f"    {line}", flush=True)
    if result.returncode != 0:
        raise SystemExit(f"{script.name} {' '.join(map(str, arguments))} failed")


def files_of(folder: Path) -> set[str]:
    return {
        str(Path(parent, name).relative_to(folder))
        for parent, directories, files in os.walk(folder)
        for name in [*files, *(d for d in directories if not os.listdir(Path(parent, d)))]
    }


def differences(first: Path, second: Path) -> list[str]:
    ours, theirs = files_of(first), files_of(second)
    result = [f"only in {first.name}: {name}" for name in sorted(ours - theirs)]
    result += [f"only in {second.name}: {name}" for name in sorted(theirs - ours)]
    for name in sorted(ours & theirs):
        if (first / name).is_file() and not filecmp.cmp(first / name, second / name, shallow=False):
            result.append(f"differs: {name}")
    return result


SUMMARY = '''
import sys
from mmap_ninja.ragged import RaggedMmap

for folder in ("training", "validation", "testing"):
    mmap = RaggedMmap(f"{sys.argv[1]}/{folder}/wakeword_mmap")
    print(f"    {folder}: {len(mmap)} features")
training = RaggedMmap(f"{sys.argv[1]}/training/wakeword_mmap")
half = len(training) // 2
if half and (training[0] == training[half]).all():
    raise SystemExit("the two passes over the training clips are the same: the pin is too coarse")
'''


def split_exercised(samples: Path) -> str:
    """Say which split of the clips a run on this corpus exercises.

    voice_mix.py splits by speaker when the metadata file has a line in it.
    An empty file leaves the seeded split in place, as a missing one does.
    """
    metadata = samples / SPEAKER_METADATA
    if not metadata.is_file():
        found, wanted = f"has no {SPEAKER_METADATA}", "that has the file"
    elif not metadata.read_text(encoding="utf-8", errors="replace").strip():
        found, wanted = f"has a {SPEAKER_METADATA} with no line in it", "whose file has a line for every clip"
    else:
        return f"{samples.name} has {SPEAKER_METADATA}: this run exercises the split by speaker."
    return (
        f"{samples.name} {found}: this run exercises the seeded split and not "
        f"the split by speaker. Run the check with a corpus {wanted} as well."
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--python", required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--stages", type=int, default=4)
    parser.add_argument(
        "--feature-set",
        choices=sorted(SAMPLES),
        default="generated",
        help="the feature set to build both ways (default: generated)",
    )
    parser.add_argument(
        "--minimum-size",
        type=int,
        default=1,
        help="clip passes per stage at least (default 1, so that every stage has work)",
    )
    args = parser.parse_args()
    samples = SAMPLES[args.feature_set]
    missing = [entry for entry in (samples, *AUGMENTATION) if not (args.work / entry).exists()]
    if missing:
        raise SystemExit(f"{args.work} has no {', '.join(missing)}")
    print(split_exercised(args.work / samples), flush=True)

    with tempfile.TemporaryDirectory(prefix="mww-cut-features-") as temporary:
        root = Path(temporary).resolve()
        tools = root / "tools"
        tools.mkdir()
        (tools / "pin.py").write_text(PIN)
        (tools / "run.py").write_text(RUN)

        uncut = []
        for name in ("uncut", "uncut-again"):
            print(f"{name}: make_features.py --feature-set {args.feature_set}", flush=True)
            folder = workspace(root, name, args.work, samples)
            run(args.python, tools, folder, "pin", SCRIPTS / "make_features.py", "--feature-set", args.feature_set)
            uncut.append(folder / FEATURES[args.feature_set])

        print(f"cut: feature_stages.py, {args.stages} stages", flush=True)
        folder = workspace(root, "cut", args.work, samples)
        stages = SCRIPTS / "feature_stages.py"
        run(args.python, tools, folder, "pin", stages, "plan", "--feature-set", args.feature_set, "--out", "plan.json")
        previous: list[str] = []
        for index in range(args.stages):
            run(
                args.python, tools, folder, "pin", stages, "stage",
                "--plan", "plan.json", "--index", index, "--count", args.stages,
                "--minimum-size", args.minimum_size, "--out", f"stage-{index}", *previous,
            )
            previous = ["--previous", f"stage-{index}"]
        cut = folder / f"stage-{args.stages - 1}"

        print(f"Comparing ({len(files_of(uncut[0]))} files)", flush=True)
        subprocess.run([args.python, "-c", SUMMARY, str(uncut[0])], check=True)
        unpinned = differences(uncut[0], uncut[1])
        if unpinned:
            print("The two uncut runs differ, so the pin does not hold and nothing can be concluded:")
            print("\n".join(f"  {line}" for line in unpinned))
            return 2
        differing = differences(uncut[0], cut)
        if differing:
            print("The staged features differ from the uncut ones:")
            print("\n".join(f"  {line}" for line in differing))
            return 1
        print("The staged features equal the uncut ones byte for byte.")
        return 0


if __name__ == "__main__":
    sys.exit(main())
