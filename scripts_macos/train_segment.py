#!/usr/bin/env python3
"""Run one stretch of microwakeword's training and stop.

    train_segment.py --start-step 5000 --stop-step 10000 -- <model_train_eval arguments>

`python -m microwakeword.model_train_eval` trains from step 1 to the last step
in one process; killed at step 39,000 of 40,000 it has to start over. Its
--restore_checkpoint reloads the weights but counts from step 1 again and
forgets which weights were best so far.

This script runs the same program for steps start+1 … stop only. What the
training loop keeps in memory is written to <train_dir>/segment_state at the
end and read back at the start of the next stretch:

  - the step reached
  - the optimizer's variables (Adam's step count and moment estimates)
  - the best validation result so far, which decides when best_weights is
    overwritten
  - the state of Python's and NumPy's random generators, which pick the
    training batches

The model weights are read from last_weights.weights.h5, which the loop
itself writes.

With MWW_TRAIN_SEED set, a run cut into stretches performs the same sequence
of updates as an uncut run and ends in the same weights and the same exported
model (nix/compare-cut-training.py runs that comparison). Without it the
batches after a cut are not the ones an uncut run would have drawn:
microwakeword's data handler shuffles its sample lists when it is built, and
that happens once per process. They come from the same distribution.

The loop is not copied here. The source of microwakeword.train.train is taken
from the installed package and changed in three places (see `segmented`). It
must be exactly the source this script was written for (UPSTREAM_TRAIN_SHA256);
otherwise the script stops instead of training something different.
Everything around the loop (arguments, configuration, model construction,
training_config.yaml) is model_train_eval itself.

A stretch that ends before the last step stops there. The stretch that
reaches the last step returns into model_train_eval, which goes on to export
and evaluate the model as its --test_* arguments say, in the same process
as an uncut run does.

MWW_TRAIN_SEED seeds the generators at the start of every stretch. It exists
to compare a cut run with an uncut one; leave it unset for real training.
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import os
import pickle
import random
import runpy
import sys
from pathlib import Path

import numpy as np


STATE_DIRECTORY = "segment_state"

# sha256 of inspect.getsource(microwakeword.train.train) at the revision
# nix/python-env.nix pins. The loop was read at that revision for what it
# carries from one step to the next (see the module text) and for ways to
# leave early; it has no early exit. A different source has to be read again
# before this value is changed, and nix/compare-cut-training.py run again.
UPSTREAM_TRAIN_SHA256 = "0d9d6af2ae674812227e833c1fd3c2110a5b87d82c153697e625197b64541c96"

LOOP_HEADER = "    for training_step in range(1, training_steps_max + 1):\n"
BEST_SO_FAR = (
    "    best_minimization_quantity = 10000\n"
    "    best_maximization_quantity = 0.0\n"
    "    best_no_faph_cutoff = 1.0\n"
)


class SegmentDone(Exception):
    """Raised after the stretch is saved, to leave model_train_eval before export."""


class Segment:
    def __init__(self, start_step: int, stop_step: int, expected_total: int | None = None):
        self.start_step = start_step
        self.stop_step = stop_step
        self.expected_total = expected_total
        self.trained = False
        self.best_minimization_quantity = 10000
        self.best_maximization_quantity = 0.0
        self.best_no_faph_cutoff = 1.0

    def begin(self, config, model, optimizer) -> int:
        """Check the range and put back what the previous stretch saved."""
        total = int(np.sum(config.get("training_steps") or [20000]))
        interval = int(config["eval_step_interval"])
        if self.expected_total is not None and total != self.expected_total:
            raise SystemExit(
                f"The training configuration has {total} steps, but the stretches were laid out "
                f"for {self.expected_total}. Pass the configured step count to whoever cuts the "
                "training into stretches."
            )
        self.total = total
        self.stop_step = min(self.stop_step, total)
        if not 0 <= self.start_step < self.stop_step:
            raise SystemExit(
                f"Nothing to train: start {self.start_step}, stop {self.stop_step}, total {total}"
            )
        # The loop validates, resets its running metrics and saves weights every
        # `interval` steps. A stretch has to end on such a step, or the next
        # one would start from weights that were never saved.
        if self.stop_step != total and self.stop_step % interval:
            raise SystemExit(
                f"--stop-step {self.stop_step} must be a multiple of eval_step_interval ({interval})"
            )
        state_directory = Path(config["train_dir"]) / STATE_DIRECTORY
        if self.start_step == 0:
            if state_directory.exists():
                raise SystemExit(f"{state_directory} exists, but --start-step is 0")
            return self.stop_step

        state = json.loads((state_directory / "state.json").read_text())
        if state["step"] != self.start_step:
            raise SystemExit(
                f"The saved training is at step {state['step']}, not at --start-step {self.start_step}"
            )
        self.best_minimization_quantity = state["best_minimization_quantity"]
        self.best_maximization_quantity = state["best_maximization_quantity"]
        self.best_no_faph_cutoff = state["best_no_faph_cutoff"]

        # The optimizer's variables are created first. Keras then finds them
        # in the weights file too, instead of warning that it skips them.
        optimizer.build(model.trainable_variables)
        model.load_weights(os.path.join(config["train_dir"], "last_weights.weights.h5"))
        with np.load(state_directory / "optimizer.npz") as saved:
            values = [saved[f"variable_{index}"] for index in range(len(saved.files))]
        if len(values) != len(optimizer.variables):
            raise SystemExit(
                f"The saved optimizer has {len(values)} variables, this one {len(optimizer.variables)}"
            )
        for variable, value in zip(optimizer.variables, values):
            variable.assign(value)
        if int(optimizer.iterations.numpy()) != self.start_step:
            raise SystemExit(
                f"The saved optimizer took {int(optimizer.iterations.numpy())} steps, "
                f"expected {self.start_step}"
            )
        with (state_directory / "random.pickle").open("rb") as stream:
            generators = pickle.load(stream)
        random.setstate(generators["python"])
        np.random.set_state(generators["numpy"])
        print(f"Resuming training after step {self.start_step}", flush=True)
        return self.stop_step

    def end(self, config, optimizer, best_minimization, best_maximization, best_cutoff):
        # One optimizer step per training step. A loop that left early must
        # not be recorded as a finished stretch.
        taken = int(optimizer.iterations.numpy())
        if taken != self.stop_step:
            raise SystemExit(
                f"The training loop ended at optimizer step {taken}, not at step {self.stop_step}; "
                "nothing was saved for the next stretch."
            )
        state_directory = Path(config["train_dir"]) / STATE_DIRECTORY
        state_directory.mkdir(exist_ok=True)
        np.savez(
            state_directory / "optimizer.npz",
            **{
                f"variable_{index}": variable.numpy()
                for index, variable in enumerate(optimizer.variables)
            },
        )
        with (state_directory / "random.pickle").open("wb") as stream:
            pickle.dump({"python": random.getstate(), "numpy": np.random.get_state()}, stream)
        (state_directory / "state.json").write_text(
            json.dumps(
                {
                    "step": self.stop_step,
                    "best_minimization_quantity": float(best_minimization),
                    "best_maximization_quantity": float(best_maximization),
                    "best_no_faph_cutoff": float(best_cutoff),
                },
                indent=2,
            )
            + "\n"
        )
        print(f"Saved training state at step {self.stop_step}", flush=True)
        self.trained = True
        if self.stop_step < self.total:
            raise SegmentDone


def replace_once(source: str, old: str, new: str) -> str:
    if source.count(old) != 1:
        raise SystemExit(
            "microwakeword.train.train no longer has the shape train_segment.py was written "
            f"for; expected exactly one occurrence of:\n{old}"
        )
    return source.replace(old, new)


def segmented(upstream, segment: Segment, source_sha256: str = UPSTREAM_TRAIN_SHA256):
    """Return microwakeword.train.train limited to the segment's steps."""
    source = inspect.getsource(upstream.train)
    digest = hashlib.sha256(source.encode()).hexdigest()
    if digest != source_sha256:
        raise SystemExit(
            "microwakeword.train.train is not the source train_segment.py was written for "
            f"(sha256 {digest}, expected {source_sha256}). Read the new loop for state it "
            "carries between steps and for early exits, adapt train_segment.py, and only "
            "then change UPSTREAM_TRAIN_SHA256."
        )
    # 1. Start from the saved best result, weights, optimizer and generators.
    source = replace_once(
        source,
        BEST_SO_FAR,
        "    _segment_stop = _segment.begin(config, model, optimizer)\n"
        "    best_minimization_quantity = _segment.best_minimization_quantity\n"
        "    best_maximization_quantity = _segment.best_maximization_quantity\n"
        "    best_no_faph_cutoff = _segment.best_no_faph_cutoff\n",
    )
    # 2. Walk only this stretch's steps. training_steps_max stays the full
    #    count, so the settings chosen per step are those of an uncut run.
    source = replace_once(
        source,
        LOOP_HEADER,
        "    for training_step in range(_segment.start_step + 1, _segment_stop + 1):\n",
    )
    # 3. After the loop's own final checkpoint and weights, save the rest.
    source = source.rstrip("\n") + (
        "\n    _segment.end(config, optimizer, best_minimization_quantity,"
        " best_maximization_quantity, best_no_faph_cutoff)\n"
    )
    namespace = dict(vars(upstream))
    namespace["_segment"] = segment
    exec(compile(source, f"{upstream.__file__} (segmented)", "exec"), namespace)
    return namespace["train"]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--start-step", type=int, required=True)
    parser.add_argument("--stop-step", type=int, required=True)
    parser.add_argument(
        "--expect-total-steps",
        type=int,
        default=None,
        help="Fail unless the training configuration has this many steps in total.",
    )
    parser.add_argument("model_train_eval_arguments", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    forwarded = args.model_train_eval_arguments
    if forwarded[:1] == ["--"]:
        forwarded = forwarded[1:]

    seed = os.environ.get("MWW_TRAIN_SEED", "").strip()
    if seed:
        import tensorflow as tf

        random.seed(int(seed))
        np.random.seed(int(seed))
        tf.keras.utils.set_random_seed(int(seed))
        tf.config.experimental.enable_op_determinism()

    import microwakeword.train as upstream

    segment = Segment(args.start_step, args.stop_step, args.expect_total_steps)
    upstream.train = segmented(upstream, segment)
    sys.argv = ["model_train_eval", *forwarded]
    try:
        runpy.run_module("microwakeword.model_train_eval", run_name="__main__")
    except SegmentDone:
        return 0
    if not segment.trained:
        raise SystemExit("model_train_eval returned without training; pass --train 1")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
