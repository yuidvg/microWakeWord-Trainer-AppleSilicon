#!/usr/bin/env python3
"""Build a large feature set in stages that follow one another.

    feature_stages.py plan  [--feature-set generated] --out PLAN.json
    feature_stages.py stage --plan PLAN.json --index N --count K --out DIR
                            [--previous DIR] [--minimum-size 500]

make_features.py builds one corpus's features in a single run: 5 h 40 min for
50,000 clips, all of it lost when the run is interrupted. Here the same work
is cut into K stages. Stage N starts from what stage N-1 wrote and adds its
own share, so the folder of the last stage is the finished feature set, laid
out as make_features.py lays it out: the same clips in the same sets, in the
same order.

Two of make_features.py's feature sets grow with the corpus and are built
this way: `generated`, the generated speech, and `boundary`, the clips the
wake-end boundary model is trained on (two for every clip of speech). The
plan says which one it is for, and the stages read it there.

Run both commands in a working folder like make_features.py's, with the
set's clips (generated_samples, or boundary_negative_samples) and mit_rirs,
chime_16k, fma_16k and audioset_16k.

plan   decides once which clip belongs to which set (training, validation,
       testing) and in which order the clips are augmented. Every stage reads
       that one decision.
stage  augments its share of the clips and appends the result. --index counts
       from 0; every stage but the first is given the folder of the one
       before it as --previous. --out names a folder that does not exist yet.

What happens to a clip is not written in this file. make_features.py stays
the reference, unchanged: `plan` reads from its source how it lists and
splits the clips, and `stage` runs it for a feature set that has nothing to
build and then calls its own write_feature_mmap. make_features.py was not
split into functions for this because its bytes are an input of every feature
set built so far, and changing them would rebuild all of those.

Both commands stop when make_features.py is not the file the stages were
compared with: REFERENCE_SHA256 below names it. What is neither read nor run
here (the folder the speakers' sets are read from, the loop that writes the
sets, when the boundary set counts as missing, which file narrows the pitch
shift) is known to agree for that file and for no other. After a change of
make_features.py, set REFERENCE_SHA256 to the new file's digest, then run
tests/test_feature_stages.py with the flake's trainingPython, and
nix/compare-cut-features.py for both feature sets, before anything is built
in stages: the comparison shows the first two, and tests ask
make_features.py itself for the other two. Tests also hold the source of
make_features.py: every statement of the script that names one of the
things below, whole, with what stands under it, and as Python reads it.
Comments and spacing are no part of that, and are not held. For the
speakers' sets: every statement that names apply_speaker_splits, the clips
of a set built in stages or the folder of the boundary clips; a test reads
from them that each such set is handed over in one place, with the folder
its clips are listed from, so that a plan, which divides the clips by the
speaker metadata in their folder, divides them as one run does. For the
pitch shift: every statement that names the augmenter, the pitch shift, its
range or the list of transforms. And every statement that names exec, eval
or compile, of which make_features.py has none: a text that is run is a
script of its own, and can name any of these in ways the tests do not
read. A change of those is looked at by hand, and the test brought in line
with it, before the tests pass again.

A stage's folder holds everything up to that stage. On APFS the part taken
over from the stage before is a clone that shares its blocks, so the chain
takes the room of the last stage, although each folder's size counts it all.
Where the files cannot be cloned (the stage before is on another volume, or
the file system makes no clones) the stage copies them and says so once. The
result is the same, but the chain then needs room for every stage's folder.

A stage writes features into --out and nowhere else. Those of the part it is
working on wait in a hidden folder there (.training-XXXXXXXX for the training
set) until they are appended, and a stage that ends has removed it. When the
Mac goes down in the middle of a stage, Nix discards the unfinished --out
before it runs the stage again, but never the stage's working folder; this
way no features are left behind. A stage does not continue from a --previous
that still holds such a folder, because the stage that wrote it did not end.

A stage that ends, and is not the last, leaves a record in its folder,
.stage.json: the SHA-256 of the plan file it was built from and the number of
clip passes the folder holds. The stage after it continues only from a folder
whose record names its own plan file and ends where it starts. So it
continues neither a folder of another plan file (the plan of the other
feature set, of another corpus, of the same corpus listed in another order or
with other speaker metadata, of another make_features.py), nor one whose
stage did not end: the record is the last thing a stage writes, and it is
not taken over with the features. The last stage leaves none, so its folder
holds what make_features.py's holds and nothing else.

What the record names is the bytes of the plan file. Run again in the same
folder, where neither the clips nor the speaker metadata have changed, in
either of its two places (see below), and make_features.py is the same, the
plan command writes the same bytes, so a plan that is made again there
continues the stages of the first, as a copy of the file does. The same plan
in other bytes is another plan file: written out again with other spacing,
or in the plan format of another feature_stages.py.

The plan names the clips of each set in the order in which make_features.py
takes them: as their folder lists them where speaker metadata divides them
into the sets, and in a seeded shuffle of that listing where it does not. It
holds a SHA-256 over the clips' names and their bytes. Clips are named by
their number, so a corpus that is generated again has the names of the one
before it; the digest tells the two apart. A stage that has work reads the
whole corpus once before it creates its folder (seconds for 50,000 clips),
and builds only from the corpus its plan was made from. The same clips give
another plan on a volume that lists them in another order (APFS and HFS+
do), without speaker metadata one with other clips in each set: stages are
continued with the plan they were begun with, not with one that is made
again on another volume.

The speaker metadata is the file .sample_metadata.jsonl that a generator
leaves beside its clips. make_features.py looks for it in two places: in the
folder of the set's clips, where it divides them into the sets by their
speakers, and in generated_samples, where its being there narrows the pitch
shift of every set that is built. The plan holds, for both places, whether
the file was there and the SHA-256 of its bytes. A stage that has work
builds only where both are as the plan found them. It looks before it runs
make_features.py and again after that: run by a stage, make_features.py
divides no clips, and looks itself for the file in generated_samples alone,
which sets the pitch shift of that run.

A stage hands the library only the settings, and creates only the folders,
that make_features.py names: it reads only a plan that holds how
make_features.py lists the clips of its set, the sets with their folders, and
the two places of the speaker metadata. So a plan whose settings or sets
were changed by hand is refused, and no folder is created outside --out.
Which clip stands in which set, and in which order, is the plan's own
decision. A stage that has work holds the plan's clips, all of them
together, to the corpus (their names, and the digest above) and takes their
places as the plan has them: a plan that was changed by hand in that is
built as it says.

What a stage can refuse beforehand it refuses before it creates --out: a
plan, a folder before it, a make_features.py, a corpus or speaker metadata
that is not what it needs. A stage that stops later, in its work, leaves its
--out behind; that folder has no record, and no stage continues from it.

nix/compare-cut-features.py checks that the result equals make_features.py's.
"""

from __future__ import annotations

import argparse
import ast
import codecs
import copy
import ctypes
import hashlib
import io
import json
import os
import runpy
import shutil
import sys
import tempfile
import wave
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent
REFERENCE = SCRIPTS / "make_features.py"
# The make_features.py the stages were compared with; see the header. A test
# holds this line to the file of the checkout.
REFERENCE_SHA256 = "f94a05907844b7cde39f469a5ac67cf4e3decc15d8d169cc01d53c7cc5df271b"
# The feature sets that are built in stages. For each: the variable
# make_features.py keeps the set's clips in, and the name it gives the set in
# its progress lines. make_features.py stops when the boundary set is asked
# for and has no clips; `needed` is what it says then.
FEATURE_SETS = {
    "generated": {"clips": "clips_tts", "label": "TTS", "needed": None},
    "boundary": {
        "clips": "clips_boundary_negative",
        "label": "Wake endpoint negatives",
        "needed": "Missing boundary_negative_samples; endpoint model cannot be trained",
    },
}
MMAP_NAME = "wakeword_mmap"
# The speaker metadata a generator leaves beside its clips, and the folder
# where make_features.py takes the file's being there as its sign to narrow
# the pitch shift; see the header. Tests hold both lines to make_features.py.
SPEAKERS = ".sample_metadata.jsonl"
PITCH_FOLDER = Path("generated_samples")
# The format of the plan file. A stage reads no other. 2 added "reference",
# 3 "corpus", 4 "speaker_metadata" in place of "speaker_splits".
PLAN_VERSION = 4
# What a stage that ends leaves for the stage after it; see the header. The
# name has no hyphen, so it is never taken for a scratch folder (.SET-XXXXXXXX).
RECORD = ".stage.json"
# RaggedMmap.from_generator's batch size in make_features.py. The files come
# out the same whatever the batches are; this only keeps the writes alike.
BATCH_SIZE = 100


def stop(message: str):
    raise SystemExit(f"❌ {message}")


# ── What make_features.py does for a feature set ──────────────────────────


def check_reference() -> None:
    """Stop unless make_features.py is the file the stages were compared with."""
    found = hashlib.sha256(REFERENCE.read_bytes()).hexdigest()
    if found != REFERENCE_SHA256:
        stop(
            f"{REFERENCE.name} is not the file the stages were compared with: its SHA-256 is {found}, "
            f"and feature_stages.py names {REFERENCE_SHA256}. That the stages build what one run of "
            f"{REFERENCE.name} builds is known for that file only. After a change of {REFERENCE.name}, "
            "set REFERENCE_SHA256 in feature_stages.py to the new digest, then run "
            "tests/test_feature_stages.py with the flake's trainingPython, and "
            "nix/compare-cut-features.py for both feature sets, before anything is built in stages."
        )


def read_reference(script: Path = REFERENCE, feature_set: str = "generated") -> tuple[dict, dict]:
    """Return (arguments of Clips for the feature set, split_cfg).

    Both are written out in make_features.py and are read from its source, so
    they are not written a second time here. An argument is a literal, or
    str(NAME) of a folder the script names with NAME = Path("…").

    This reads the make_features.py that check_reference() admits, which
    assigns each of the two in one place. It is not a reader for any script:
    one that assigned them in several places would be read at one of them,
    whatever condition it stands under, and what else a script does with a
    set is not looked at.
    """
    variable = FEATURE_SETS[feature_set]["clips"]
    # To Python, a file that starts with a byte order mark is the script of
    # the file without it, and utf-8-sig reads it so. A text that still
    # begins with the mark is no script to ast.parse().
    tree = ast.parse(script.read_text(encoding="utf-8-sig"), filename=str(script))
    # Python asks more of such a file than of its text. Where an encoding is
    # named behind the mark, and the name is not utf-8, the file is no script
    # to Python, and a stage could not run it (run_reference). In the text
    # the name of an encoding counts for nothing. So Python is handed the
    # bytes of a file with the mark as well, and no plan is made of a file
    # that it refuses.
    data = script.read_bytes()
    if data.startswith(codecs.BOM_UTF8):
        ast.parse(data, filename=str(script))
    clips = split_cfg = None
    applies_speaker_splits = False
    folders = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and getattr(node.func, "id", None) == "apply_speaker_splits":
            first = node.args[0] if node.args else None
            applies_speaker_splits |= getattr(first, "id", None) == variable
        if not (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
        ):
            continue
        name = node.targets[0].id
        if name == variable and isinstance(node.value, ast.Call):
            if node.value.args or getattr(node.value.func, "id", None) != "Clips":
                stop(f"{script.name}: {variable} is no longer Clips(name=value, …)")
            clips = {keyword.arg: keyword.value for keyword in node.value.keywords}
        elif name == "split_cfg":
            try:
                split_cfg = ast.literal_eval(node.value)
            except ValueError:
                stop(f"{script.name}: split_cfg is no longer written out; feature_stages.py has to follow it")
        elif (
            isinstance(node.value, ast.Call)
            and getattr(node.value.func, "id", None) == "Path"
            and len(node.value.args) == 1
            and not node.value.keywords
            and isinstance(node.value.args[0], ast.Constant)
            and isinstance(node.value.args[0].value, str)
        ):
            folders[name] = str(Path(node.value.args[0].value))
    if clips is None or split_cfg is None or not applies_speaker_splits:
        stop(
            f"{script.name} no longer has {variable} = Clips(…), split_cfg = {{…}} and "
            f"apply_speaker_splits({variable}, …); feature_stages.py has to follow it"
        )

    def written(value: ast.expr):
        if (
            isinstance(value, ast.Call)
            and getattr(value.func, "id", None) == "str"
            and len(value.args) == 1
            and not value.keywords
            and getattr(value.args[0], "id", None) in folders
        ):
            return folders[value.args[0].id]
        try:
            return ast.literal_eval(value)
        except ValueError:
            stop(
                f"{script.name}: an argument of {variable} = Clips(…) is no longer written out "
                f"({ast.unparse(value)}); feature_stages.py has to follow it"
            )

    return {name: written(value) for name, value in clips.items()}, split_cfg


def run_reference(script: Path = REFERENCE) -> dict:
    """Run make_features.py with nothing to build and return what it defined.

    `--feature-set personal` builds only the personal set, and none when the
    working folder has no personal_samples. What is left is the augmentation
    pipeline, set up as for any run, and write_feature_mmap.
    """
    if Path("personal_samples").exists() or Path("personal_augmented_features").exists():
        stop("a feature stage's working folder must not hold personal samples")
    argv, stdout = sys.argv, sys.stdout
    sys.argv = [str(script), "--feature-set", "personal"]
    sys.stdout = io.StringIO()
    try:
        recipe = runpy.run_path(str(script), run_name="make_features")
    finally:
        sys.argv, sys.stdout = argv, stdout
    if Path("personal_augmented_features").exists():
        stop(f"{script.name} built a feature set while it was only asked for its settings")
    missing = [
        name
        for name in ("Clips", "augmenter", "split_cfg", "write_feature_mmap")
        if name not in recipe
    ]
    if missing:
        stop(f"{script.name} no longer defines {', '.join(missing)}")
    return recipe


# ── The plan ──────────────────────────────────────────────────────────────


def make_plan(feature_set: str = "generated") -> dict:
    settings, split_cfg = read_reference(feature_set=feature_set)
    directory = Path(settings["input_directory"])
    needed = FEATURE_SETS[feature_set]["needed"]
    if not (directory.exists() and any(directory.glob(settings["file_pattern"]))):
        # Where make_features.py has no sentence for it, it fails in the
        # library, which opens the first clip it finds.
        stop(needed or f"{directory} holds no clip ({settings['file_pattern']}): there is nothing to plan")

    from microwakeword.audio.clips import Clips

    sys.path.insert(0, str(SCRIPTS.parent))
    from voice_mix import apply_speaker_splits

    metadata = speaker_metadata(directory)
    clips = listing(Clips, settings)
    apply_speaker_splits(clips, directory)
    # A list, so the order of the sets survives any JSON reader.
    feature_sets = [
        {"folder": folder, **cfg, "clips": [Path(path).name for path in clips.split_clips[cfg["name"]]]}
        for folder, cfg in split_cfg.items()
    ]
    return {
        "version": PLAN_VERSION,
        # The make_features.py the settings below were read from. A stage of
        # a feature_stages.py that names another file refuses the plan.
        "reference": REFERENCE_SHA256,
        "source": feature_set,
        "clips": settings,
        # What the sets below and the pitch shift follow from: a stage builds
        # only where the speaker metadata is the same.
        "speaker_metadata": metadata,
        # The clips themselves: a stage builds only from the corpus that
        # gives this digest.
        "corpus": corpus_digest(directory, {name for s in feature_sets for name in s["clips"]}),
        "feature_sets": feature_sets,
    }


def listing(make, settings: dict):
    """Return the library's Clips for these settings; `make` is its class.

    The library opens the first clip its folder lists and takes the size of
    every clip. It has no sentence for one it cannot read, and the commands
    would end in its traceback. From that first clip come EOFError and
    wave.Error, RuntimeError where a chunk's size in the header runs past the
    file (Python's reader says no more), and ZeroDivisionError where the
    header gives a sample rate of 0, by which the library divides.
    """
    try:
        return make(**settings)
    except OSError as error:
        if error.filename is None:
            stop(f"a clip in {settings['input_directory']} cannot be read ({error})")
        stop(f"the clip {error.filename} cannot be read ({error.strerror})")
    except (EOFError, wave.Error, RuntimeError, ZeroDivisionError) as error:
        first = next(Path(settings["input_directory"]).glob(settings["file_pattern"]), None)
        stop(
            f"the clip {first}, which the library opens as the first of its folder, is not a WAV file "
            f"it can read ({error!r})"
        )


def speaker_files(directory: Path) -> list[Path]:
    """Where make_features.py looks for speaker metadata when the set's clips are in `directory`.

    In generated_samples, for the pitch shift, and in the set's own folder,
    for the sets. For the generated speech the two are one.
    """
    return sorted({PITCH_FOLDER / SPEAKERS, directory / SPEAKERS})


def speaker_metadata(directory: Path) -> dict:
    """{each of speaker_files(directory): the SHA-256 of its bytes, or None where it is no file}."""
    found = {}
    for path in speaker_files(directory):
        try:
            found[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None
        except OSError as error:
            stop(f"the speaker metadata {path} cannot be read ({error.strerror})")
    return found


def corpus_digest(directory: Path, names) -> str:
    """SHA-256 over the names and the bytes of these clips: what a plan knows its corpus by.

    The names alone do not tell two corpora apart: clips are named by their
    number, so a corpus that is generated again has the names of the one
    before it. The clips are taken in the order of their names, whatever
    order their folder lists them in. Reading 50,000 clips (1.2 GB) this way
    took between two and five seconds.
    """
    whole = hashlib.sha256()
    for name in sorted(names):
        clip = hashlib.sha256()
        try:
            with open(directory / name, "rb") as stream:
                while block := stream.read(1 << 20):
                    clip.update(block)
        except OSError as error:
            stop(f"the clip {directory / name} cannot be read ({error.strerror})")
        whole.update(name.encode("utf-8", "surrogateescape") + b"\0" + clip.digest())
    return whole.hexdigest()


def is_plan(plan) -> bool:
    """Whether `plan` has the form make_plan() gives a plan."""
    try:
        return (
            type(plan["version"]) is int
            and plan["version"] == PLAN_VERSION
            and isinstance(plan["reference"], str)
            and isinstance(plan["corpus"], str)
            and isinstance(plan["speaker_metadata"], dict)
            and all(digest is None or isinstance(digest, str) for digest in plan["speaker_metadata"].values())
            and isinstance(plan["source"], str)
            and isinstance(plan["clips"], dict)
            and isinstance(plan["clips"]["input_directory"], str)
            and isinstance(plan["clips"]["file_pattern"], str)
            and isinstance(plan["feature_sets"], list)
            and all(
                isinstance(feature_set["folder"], str)
                and isinstance(feature_set["name"], str)
                and type(feature_set["repetition"]) is int
                and type(feature_set["slide_frames"]) is int
                and isinstance(feature_set["clips"], list)
                and all(isinstance(name, str) for name in feature_set["clips"])
                for feature_set in plan["feature_sets"]
            )
            # No clip is named twice, in one set or in two.
            and len({name for feature_set in plan["feature_sets"] for name in feature_set["clips"]})
            == sum(len(feature_set["clips"]) for feature_set in plan["feature_sets"])
        )
    except (KeyError, TypeError):
        return False


def read_plan(path: Path) -> tuple[dict, str]:
    """Return (the plan, the SHA-256 of its file), or stop: every stage reads the plan this way.

    The caller has asked check_reference(), so REFERENCE_SHA256 is the
    make_features.py beside this file.
    """
    try:
        content = path.read_bytes()
    except OSError as error:
        stop(f"the plan {path} cannot be read ({error.strerror})")
    try:
        plan = json.loads(content)
    except (ValueError, RecursionError):
        # RecursionError: brackets nested deeper than the reader follows.
        plan = None
    again = "Make the plan again with the plan command, and build every stage from it."
    if not is_plan(plan):
        stop(f"{path} is not a plan as this feature_stages.py writes it. {again}")
    if plan["source"] not in FEATURE_SETS:
        stop(f"the plan is for the feature set {plan['source']!r}, which is not built in stages")
    if plan["reference"] != REFERENCE_SHA256:
        stop(
            f"{path} was read from another make_features.py (SHA-256 {plan['reference']}) than the one "
            f"the stages build from now ({REFERENCE_SHA256}). {again}"
        )
    # A plan holds what make_plan() read in that make_features.py, the
    # settings and the sets, and the places of the speaker metadata, which
    # speaker_files() names and tests hold to make_features.py. One that
    # holds something else there was written or changed by other hands; its
    # settings would be handed to the library, and its folders created.
    # Which clip it puts into which set is the plan's to say; see the header.
    settings, split_cfg = read_reference(feature_set=plan["source"])
    if plan["clips"] != settings:
        stop(f"{path} lists its clips otherwise than make_features.py does. {again}")
    sets = [
        (feature_set["folder"], {key: value for key, value in feature_set.items() if key not in ("folder", "clips")})
        for feature_set in plan["feature_sets"]
    ]
    if sets != list(split_cfg.items()):
        stop(f"{path} was made for other feature sets than make_features.py builds. {again}")
    if set(plan["speaker_metadata"]) != {str(file) for file in speaker_files(Path(settings["input_directory"]))}:
        stop(f"{path} holds the speaker metadata of other places than make_features.py looks in. {again}")
    return plan, hashlib.sha256(content).hexdigest()


def passes(plan: dict) -> list[tuple[dict, int]]:
    """(feature set, number of clips augmented before it) in writing order.

    The unit of the plan is one clip augmented once. A set with repetition 2
    is every clip of it once, then every clip again.
    """
    result, before = [], 0
    for feature_set in plan["feature_sets"]:
        result.append((feature_set, before))
        before += len(feature_set["clips"]) * feature_set["repetition"]
    return result


def total_size(plan: dict) -> int:
    return sum(len(s["clips"]) * s["repetition"] for s in plan["feature_sets"])


def stage_range(total: int, count: int, minimum: int, index: int) -> tuple[int, int]:
    """The half-open range of clip passes that stage `index` of `count` adds.

    The work is spread evenly, over fewer stages when the corpus is too small
    to give each `minimum`; the stages left over add nothing.
    """
    working = max(1, min(count, total // minimum))
    if index >= working:
        return total, total
    return index * total // working, (index + 1) * total // working


def segments(plan: dict, start: int, end: int) -> list[dict]:
    """Cut [start, end) where a set or one of its repetitions ends."""
    result = []
    for feature_set, before in passes(plan):
        size = len(feature_set["clips"])
        for repetition in range(feature_set["repetition"]):
            first = before + repetition * size
            low, high = max(start, first), min(end, first + size)
            if low < high:
                result.append({
                    "feature_set": feature_set,
                    "repetition": repetition,
                    "clips": feature_set["clips"][low - first:high - first],
                })
    return result


def features_after(plan: dict, done: int) -> dict[str, int]:
    """How many features each set's folder holds after `done` clip passes."""
    return {
        feature_set["folder"]: feature_set["slide_frames"]
        * max(0, min(done - before, len(feature_set["clips"]) * feature_set["repetition"]))
        for feature_set, before in passes(plan)
    }


# ── Files ─────────────────────────────────────────────────────────────────


def cloner():
    """Return clone(source, destination): None, or why the file was not cloned.

    A clone shares the source's blocks, and what is appended to it later gets
    blocks of its own. macOS makes clones on APFS, within one volume.
    """
    try:
        clonefile = ctypes.CDLL(None, use_errno=True).clonefile
    except (AttributeError, OSError):
        return lambda source, destination: "this system has no clonefile"
    clonefile.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint32]

    def clone(source: Path, destination: Path) -> str | None:
        if clonefile(str(source).encode(), str(destination).encode(), 0) == 0:
            return None
        return f"clonefile: {os.strerror(ctypes.get_errno())}"

    return clone


def take_over(previous: Path, out: Path) -> None:
    """Start `out` as a writable clone of the stage before, without its record.

    A file that cannot be cloned is copied. The files are the same either
    way, but a copy takes its own room, so the first one is reported.
    """
    clone = cloner()
    reported = False
    for folder, _, files in os.walk(previous):
        target = out / Path(folder).relative_to(previous)
        target.mkdir(parents=True, exist_ok=True)
        for name in files:
            if name == RECORD and Path(folder) == previous:
                # It says where the stage before ended. This stage writes its own.
                continue
            source, destination = Path(folder) / name, target / name
            refusal = clone(source, destination)
            if refusal is not None:
                if not reported:
                    print(
                        "⚠️ Copying the folder of the stage before: clones are not available here "
                        f"({refusal}). A copy takes its full size, so the chain needs room for every "
                        "stage's folder and not only for the last one. Stages share their blocks when "
                        "all of them are on one APFS volume.",
                        file=sys.stderr,
                    )
                    reported = True
                shutil.copyfile(source, destination)
            destination.chmod(0o644)


def scratch_prefix(folder: str) -> str:
    """How the name of a set's scratch folder starts; see augment()."""
    return f".{folder}-"


def scratch_folders(plan: dict, stage_folder: Path) -> list[str]:
    """The scratch folders `stage_folder` holds. A stage that ended left none."""
    prefixes = tuple(scratch_prefix(feature_set["folder"]) for feature_set in plan["feature_sets"])
    return sorted(name for name in os.listdir(stage_folder) if name.startswith(prefixes))


def feature_count(folder: Path) -> int:
    from mmap_ninja.ragged import RaggedMmap

    mmap_dir = folder / MMAP_NAME
    if not (mmap_dir / "shapes_are_flat.ninja").exists():
        return 0
    return len(RaggedMmap(mmap_dir))


def check_counts(plan: dict, out: Path, done: int, what: str) -> None:
    for folder, expected in features_after(plan, done).items():
        found = feature_count(out / folder)
        if found != expected:
            stop(f"{what}: {folder} holds {found} features, {expected} expected")


def check_previous(plan: dict, digest: str, previous: Path, start: int) -> None:
    """Stop unless `previous` is what a stage of this plan left when it ended at `start`."""
    if not previous.is_dir():
        stop(f"--previous {previous} is not a folder")
    left = scratch_folders(plan, previous)
    if left:
        stop(
            f"{previous} still holds {left[0]}, which a stage removes before it ends: "
            "the stage that wrote this folder was interrupted. Build that stage again, "
            "into a new folder, before this one."
        )
    again = "Build the stage before this one again, into a new folder."
    try:
        record = json.loads((previous / RECORD).read_bytes())
    except FileNotFoundError:
        stop(
            f"{previous} holds no {RECORD}, which a stage leaves when it ends and another one follows it: "
            f"the stage that wrote this folder did not end, or it was a last stage, or no stage wrote it. {again}"
        )
    except OSError as error:
        stop(f"{previous / RECORD} cannot be read ({error.strerror}). {again}")
    except ValueError:
        record = None
    if not (isinstance(record, dict) and isinstance(record.get("plan"), str) and type(record.get("done")) is int):
        stop(f"{previous / RECORD} is not the record a stage leaves when it ends. {again}")
    if record["plan"] != digest:
        stop(
            f"{previous} was built from another plan than this stage is given: its record names a plan "
            "file of other bytes. That is the plan of the other feature set, of another corpus, of the same "
            "corpus listed in another order or with other speaker metadata, or of another make_features.py; "
            "or the same plan in other bytes: written out again with other spacing, or in the plan format of "
            "another feature_stages.py. A stage continues only the stages of its own plan file."
        )
    if record["done"] != start:
        stop(
            f"{previous} ends after {record['done']} clip passes, and this stage starts at {start}: "
            "it is not the folder of the stage before this one."
        )
    check_counts(plan, previous, start, "the stage before this one")


def append_features(target: Path, written) -> None:
    """Append `written` to the mmap in `target`.

    The calls are those RaggedMmap.from_generator makes while it goes on
    writing: from_lists for the first batch of a new mmap, extend after that.
    """
    from mmap_ninja.ragged import RaggedMmap

    target.parent.mkdir(parents=True, exist_ok=True)
    mmap = RaggedMmap(target, mode="r+") if (target / "shapes_are_flat.ninja").exists() else None
    for first in range(0, len(written), BATCH_SIZE):
        batch = [written[index] for index in range(first, min(first + BATCH_SIZE, len(written)))]
        if mmap is None:
            mmap = RaggedMmap.from_lists(target, batch)
        else:
            mmap.extend(batch)


# ── A stage ───────────────────────────────────────────────────────────────


def recipe_for(plan: dict) -> tuple[dict, object]:
    """Return (what make_features.py defines, its Clips of the plan's corpus).

    Stops when the corpus is not the one the plan was made from: the clips
    are compared by their names, then by the digest of their bytes that the
    plan holds, and the speaker metadata by what the plan holds of it.
    read_plan() has held the plan to what is read in this make_features.py;
    here the sets it builds when it is run are held to the plan. A stage asks
    before it creates its folder.
    """
    # Run by a stage, make_features.py looks for one of these files itself,
    # the one in generated_samples, and has no sentence for one it cannot
    # reach: so they are read before it runs. They are read again after it
    # has run, and the stage is held to the plan by both. Had that file come
    # or gone before make_features.py looked for it, the run had another
    # pitch range than the plan stands for. Had it come or gone after that,
    # the run had the plan's, and the stage is refused all the same: two
    # looks do not show which of the two it was. What they cannot show at
    # all is a file that came and went again between them. The file in the
    # set's own folder is read by the stage alone, at both looks with the
    # other.
    directory = Path(plan["clips"]["input_directory"])
    before = speaker_metadata(directory)
    recipe = run_reference()
    described = {s["folder"]: {k: v for k, v in s.items() if k not in ("folder", "clips")} for s in plan["feature_sets"]}
    if recipe["split_cfg"] != described or list(recipe["split_cfg"]) != list(described):
        stop(
            "make_features.py builds other feature sets when it is run than were read in its source "
            "for the plan; feature_stages.py has to follow it"
        )

    # The library opens the first file it finds, so a folder without one is
    # not handed to it.
    if any(directory.glob(plan["clips"]["file_pattern"])):
        clips = listing(recipe["Clips"], plan["clips"])
        listed = {Path(path).name for path in clips.clips}
    else:
        clips, listed = None, set()
    planned = {name for s in plan["feature_sets"] for name in s["clips"]}
    if listed != planned:
        stop(
            f"{plan['clips']['input_directory']} does not hold the clips the plan names (of the plan's "
            f"{len(planned)} clips, missing there or not usable: {len(planned - listed)}; usable there and "
            f"not in the plan: {len(listed - planned)}). The plan was made from another corpus."
        )
    if corpus_digest(directory, planned) != plan["corpus"]:
        stop(
            f"the clips in {plan['clips']['input_directory']} have the names the plan lists and are not the "
            "clips the plan was made from: their bytes give another SHA-256 than the plan holds. The plan "
            "was made from another corpus."
        )
    for speakers in (before, speaker_metadata(directory)):
        for file, found in speakers.items():
            held = plan["speaker_metadata"][file]
            if found != held:
                change = (
                    "is there, and was not when the plan was made" if held is None
                    else "is gone, and was there when the plan was made" if found is None
                    else "has other bytes than when the plan was made"
                )
                stop(
                    f"the speaker metadata {file} {change}. make_features.py divides the clips into the sets by "
                    "the file in their folder, and narrows the pitch shift where generated_samples has one. The "
                    "plan was made from another corpus."
                )
    return recipe, clips


def augment(plan: dict, recipe: dict, clips, todo: list[dict], out: Path) -> None:
    from mmap_ninja.ragged import RaggedMmap

    source = FEATURE_SETS[plan["source"]]
    directory = Path(plan["clips"]["input_directory"])
    for segment in todo:
        feature_set = segment["feature_set"]
        folder, split = feature_set["folder"], feature_set["name"]
        mine = copy.copy(clips)
        mine.split_clips = {split: [str(directory / name) for name in segment["clips"]]}
        print(
            f"🧪 {folder}, pass {segment['repetition'] + 1} of {feature_set['repetition']}: "
            f"{len(segment['clips'])} clips"
        )
        # write_feature_mmap starts a new mmap, so the segment's features go
        # to a scratch folder first and are appended from there. The scratch
        # folder is inside `out`: when the Mac goes down during a stage, Nix
        # discards the unfinished output before it runs the stage again, but
        # never the stage's working folder.
        with tempfile.TemporaryDirectory(prefix=scratch_prefix(folder), dir=out) as scratch:
            recipe["write_feature_mmap"](
                clips=mine,
                split=folder,
                cfg={**recipe["split_cfg"][folder], "repetition": 1},
                out_dir=Path(scratch),
                source_label=source["label"],
            )
            written = RaggedMmap(Path(scratch) / MMAP_NAME)
            expected = len(segment["clips"]) * feature_set["slide_frames"]
            if len(written) != expected:
                stop(
                    f"make_features.py wrote {len(written)} features for {len(segment['clips'])} clips; "
                    f"the stages count on {feature_set['slide_frames']} per clip"
                )
            append_features(out / folder / MMAP_NAME, written)
            # Let go of the scratch files before their folder is removed.
            del written


def run_stage(args: argparse.Namespace) -> None:
    if not 0 <= args.index < args.count:
        stop(f"--index {args.index} is not a stage of {args.count}")
    if args.minimum_size < 1:
        stop("--minimum-size must be at least 1")
    if (args.index == 0) != (args.previous is None):
        stop("every stage but the first takes --previous, and the first does not")
    last = args.index == args.count - 1

    # Up to the line that creates the folder, a stage only asks whether it
    # can do its work. One that is refused here leaves nothing behind.
    check_reference()
    plan, digest = read_plan(args.plan)
    total = total_size(plan)
    start, end = stage_range(total, args.count, args.minimum_size, args.index)
    if last and end != total:
        stop(f"the last stage ends at {end} of {total} clip passes")
    # The folder is this run's alone. In one that exists, what an earlier run
    # left would stay among the features, its scratch folders included.
    if os.path.lexists(args.out):
        stop(
            f"{args.out} exists already, and a stage writes a new folder. "
            "Remove it, or name another folder with --out."
        )
    if args.previous is not None:
        check_previous(plan, digest, args.previous, start)
    print(f"Stage {args.index + 1} of {args.count}: clip passes {start} to {end} of {total}")
    todo = segments(plan, start, end)
    recipe, clips = recipe_for(plan) if todo else (None, None)

    if args.previous is None:
        args.out.mkdir(parents=True)
    else:
        take_over(args.previous, args.out)
    if todo:
        augment(plan, recipe, clips, todo, args.out)
    # Also where the stage added nothing: then this counts what it took over.
    check_counts(plan, args.out, end, "this stage")

    if last:
        # make_features.py leaves a folder for a set without clips, too.
        for feature_set in plan["feature_sets"]:
            (args.out / feature_set["folder"] / MMAP_NAME).mkdir(parents=True, exist_ok=True)
        print("✅ Features ready.")
    else:
        # The last thing a stage writes: a folder that has it was finished.
        (args.out / RECORD).write_text(json.dumps({"plan": digest, "done": end}) + "\n", encoding="utf-8")


def run_plan(args: argparse.Namespace) -> None:
    check_reference()
    plan = make_plan(args.feature_set)
    args.out.write_text(json.dumps(plan, ensure_ascii=False) + "\n", encoding="utf-8")
    sizes = ", ".join(f"{s['folder']} {len(s['clips'])}" for s in plan["feature_sets"])
    print(f"Planned {total_size(plan)} clip passes ({sizes} clips).")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)

    plan = commands.add_parser("plan", help="decide the sets and the order once")
    plan.add_argument(
        "--feature-set",
        choices=sorted(FEATURE_SETS),
        default="generated",
        help="the feature set of make_features.py to build (default: generated)",
    )
    plan.add_argument("--out", type=Path, required=True)
    plan.set_defaults(run=run_plan)

    stage = commands.add_parser("stage", help="add one stage's share of the features")
    stage.add_argument("--plan", type=Path, required=True)
    stage.add_argument("--index", type=int, required=True, help="0 for the first stage")
    stage.add_argument("--count", type=int, required=True, help="number of stages")
    stage.add_argument("--previous", type=Path, help="folder of the stage before this one")
    stage.add_argument("--out", type=Path, required=True, help="folder of this stage; it must not exist yet")
    stage.add_argument(
        "--minimum-size",
        type=int,
        default=500,
        help="clip passes a stage adds at least; a smaller corpus uses fewer stages (default 500)",
    )
    stage.set_defaults(run=run_stage)

    args = parser.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    args.run(args)


if __name__ == "__main__":
    main()
