#!/usr/bin/env python3
"""Check that training cut into stretches gives the result of uncut training.

    compare-cut-training.py --python PYTHON --work DIR --cuts 100,200

PYTHON is the interpreter of the trainer environment (nix/python-env.nix).
DIR holds what a training stage has in its working folder: the training
configuration (training_parameters.yaml) and the feature folders it names.
Use a short configuration, a few hundred steps, with every cut on a multiple
of eval_step_interval.

The script trains twice with the same seed, on the CPU with deterministic
operations:

  uncut  microwakeword.model_train_eval, unchanged, in one process
  cut    scripts_macos/train_segment.py, one process per stretch

and compares last_weights, best_weights, the snapshots kept during training
and the exported model. All must be equal byte for byte; the exit status is 1
if anything differs.

Run it again when the microwakeword, TensorFlow or Keras pin moves, and when
scripts_macos/train_segment.py changes.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# What nix/private-stages.nix passes for both models (modelArguments).
MODEL_ARGUMENTS = [
    "--train", "1",
    "--restore_checkpoint", "1",
    "--test_tf_nonstreaming", "0",
    "--test_tflite_nonstreaming", "0",
    "--test_tflite_nonstreaming_quantized", "0",
    "--test_tflite_streaming", "0",
    "--test_tflite_streaming_quantized", "1",
    "--use_weights", "best_weights",
    "mixednet",
    "--pointwise_filters", "128,128,128,128",
    "--repeat_in_block", "1,1,1,1",
    "--mixconv_kernel_sizes", "[5], [7,11], [9,15], [23]",
    "--residual_connection", "0,0,0,0",
    "--first_conv_filters", "64",
    "--first_conv_kernel_size", "5",
    "--stride", "2",
]

UNCUT = """
import random, runpy, sys
import numpy as np, tensorflow as tf
seed = int(sys.argv[1])
random.seed(seed); np.random.seed(seed)
tf.keras.utils.set_random_seed(seed); tf.config.experimental.enable_op_determinism()
sys.argv = ["model_train_eval", *sys.argv[2:]]
runpy.run_module("microwakeword.model_train_eval", run_name="__main__")
"""

COMPARE = """
import hashlib, sys
from pathlib import Path
import h5py, numpy as np, yaml

uncut, cut, config = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
train_dir = yaml.safe_load((uncut / config).read_text())["train_dir"]
same = True

def arrays(path):
    found = {}
    with h5py.File(path, "r") as handle:
        handle.visititems(
            lambda name, item: found.__setitem__(name, item[()]) if isinstance(item, h5py.Dataset) else None
        )
    return found

def report(label, equal, detail=""):
    global same
    same = same and equal
    print(f"{'same     ' if equal else 'DIFFERENT'} {label} {detail}".rstrip())

for name in ("last_weights.weights.h5", "best_weights.weights.h5"):
    a, b = arrays(uncut / train_dir / name), arrays(cut / train_dir / name)
    equal = a.keys() == b.keys() and all(np.array_equal(a[key], b[key]) for key in a)
    report(name, equal, f"({len(a)} arrays)")
kept = [sorted(path.name for path in (run / train_dir / "train").iterdir()) for run in (uncut, cut)]
report("snapshots kept during training", kept[0] == kept[1], str(kept[1]))
exported = [sorted(path.relative_to(run / train_dir) for path in (run / train_dir).rglob("*.tflite")) for run in (uncut, cut)]
report("exported model files", exported[0] == exported[1] and bool(exported[0]), str([str(path) for path in exported[1]]))
for path in exported[0]:
    digests = [hashlib.sha256((run / train_dir / path).read_bytes()).hexdigest() for run in (uncut, cut)]
    report(str(path), digests[0] == digests[1], digests[1][:16])
raise SystemExit(0 if same else 1)
"""


def prepare(run: Path, work: Path) -> None:
    run.mkdir(parents=True)
    for entry in work.iterdir():
        if entry.name != "trained_models":
            (run / entry.name).symlink_to(entry.resolve())


def train(command: list[str], run: Path, log: Path, environment: dict[str, str]) -> None:
    print(f"  {log.name} …", flush=True)
    with log.open("w") as stream:
        result = subprocess.run(command, cwd=run, env=environment, stdout=stream, stderr=subprocess.STDOUT)
    if result.returncode:
        raise SystemExit(f"Training failed (exit {result.returncode}); see {log}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--python", default=sys.executable, help="interpreter of the trainer environment")
    parser.add_argument("--work", type=Path, required=True, help="folder with the configuration and features")
    parser.add_argument("--config", default="training_parameters.yaml")
    parser.add_argument("--cuts", required=True, help="steps to cut at, e.g. 100,200")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--out", type=Path, help="folder for the two runs (default: a new temporary folder)")
    args = parser.parse_args()

    cuts = sorted({int(step) for step in args.cuts.split(",") if step.strip()})
    if not cuts or cuts[0] <= 0:
        raise SystemExit("--cuts needs at least one positive step")
    out = args.out or Path(tempfile.mkdtemp(prefix="mww-compare-cut-"))
    uncut, cut = out / "uncut", out / "cut"
    for run in (uncut, cut):
        prepare(run, args.work.resolve())
    model_arguments = [f"--training_config={args.config}", *MODEL_ARGUMENTS]
    environment = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONDONTWRITEBYTECODE="1")

    print(f"Uncut and cut training in {out}")
    train([args.python, "-c", UNCUT, str(args.seed), *model_arguments], uncut, uncut / "log.txt", environment)
    # The last stretch asks for more steps than any configuration has;
    # train_segment.py stops at the configured total.
    stretches = list(zip([0, *cuts], [*cuts, 10**9]))
    for start, stop in stretches:
        train(
            [
                args.python, str(ROOT / "scripts_macos" / "train_segment.py"),
                "--start-step", str(start), "--stop-step", str(stop), "--", *model_arguments,
            ],
            cut, cut / f"log.from-{start}.txt", dict(environment, MWW_TRAIN_SEED=str(args.seed)),
        )
    print(f"Comparing ({len(stretches)} stretches against one)", flush=True)
    return subprocess.run([args.python, "-c", COMPARE, str(uncut), str(cut), args.config]).returncode


if __name__ == "__main__":
    raise SystemExit(main())
