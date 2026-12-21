"""scripts_macos/feature_stages.py: the feature sets that are built in stages,
which are the generated speech and the boundary model's clips.

The tests that write feature files need NumPy and mmap_ninja, and the ones
that make a plan or run make_features.py need microwakeword. They are skipped
where those are missing, so run them with the interpreter of the trainer
environment (the flake's trainingPython; docs/nix.md has the command).
nix/compare-cut-features.py compares the stages with make_features.py itself.
Of that script, what it says about the corpus it is given and which uncut
command it runs are tested here.
"""

from __future__ import annotations

import argparse
import array
import ast
import codecs
import contextlib
import ctypes
import errno
import fcntl
import filecmp
import hashlib
import importlib
import importlib.util
import io
import json
import math
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import tokenize
import types
import unicodedata
import unittest
import warnings
import wave
import zlib
from pathlib import Path
from unittest.mock import patch

# `python tests/test_feature_stages.py` has this file's folder on sys.path
# and not the checkout, which the tests import from.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
stages = importlib.import_module("scripts_macos.feature_stages")

try:
    import numpy as np
    from mmap_ninja.ragged import RaggedMmap
except ModuleNotFoundError:
    np = None
    RaggedMmap = None

try:
    from microwakeword.audio.clips import Clips
except ImportError:
    Clips = None

FEATURE_SETS = {
    "training": {"name": "train", "repetition": 2, "slide_frames": 3},
    "validation": {"name": "validation", "repetition": 1, "slide_frames": 3},
    "testing": {"name": "test", "repetition": 1, "slide_frames": 1},
}
# The set of Clips.split_clips that make_features.py's split_cfg writes into
# each folder.
SET_OF_FOLDER = {"training": "train", "validation": "validation", "testing": "test"}


def digest_of(clips: dict[str, bytes]) -> str:
    """The digest a plan holds of its corpus, worked out here on its own:
    for each clip in the order of the names, the name, a zero byte and the
    SHA-256 of its bytes."""
    whole = hashlib.sha256()
    for name in sorted(clips):
        whole.update(name.encode() + b"\0" + hashlib.sha256(clips[name]).digest())
    return whole.hexdigest()


# The speaker metadata a generator leaves beside its clips.
SPEAKERS = ".sample_metadata.jsonl"
# What make_features.py's sentence for the file says in every refusal.
SPEAKERS_MATTER = (
    "make_features.py divides the clips into the sets by the file in their folder, and narrows the pitch "
    "shift where generated_samples has one. The plan was made from another corpus."
)


def no_speaker_metadata(source: str) -> dict:
    """What a plan holds of the speaker metadata where there is none: the
    places make_features.py looks in, written out here on their own."""
    return {
        "generated": {f"generated_samples/{SPEAKERS}": None},
        "boundary": {f"boundary_negative_samples/{SPEAKERS}": None, f"generated_samples/{SPEAKERS}": None},
    }[source]


def for_set(plan: dict, source: str) -> dict:
    """`plan` as it is for another of the feature sets that are built in stages."""
    return {
        **plan,
        "source": source,
        "clips": stages.read_reference(feature_set=source)[0],
        "speaker_metadata": no_speaker_metadata(source),
    }


def plan_of(train: int, validation: int, test: int) -> dict:
    """A plan of the stand-in sets (FEATURE_SETS) for clips that are empty files.

    A stage reads it only where read_reference() gives these sets, as
    StageTests arranges.
    """
    counts = {"train": train, "validation": validation, "test": test}
    feature_sets = [
        {"folder": folder, **cfg, "clips": [f"{cfg['name']}-{n}.wav" for n in range(counts[cfg["name"]])]}
        for folder, cfg in FEATURE_SETS.items()
    ]
    return {
        "version": 4,
        "reference": stages.REFERENCE_SHA256,
        "source": "generated",
        # The settings make_features.py lists the set's clips with.
        "clips": stages.read_reference()[0],
        "speaker_metadata": no_speaker_metadata("generated"),
        "corpus": digest_of({name: b"" for s in feature_sets for name in s["clips"]}),
        "feature_sets": feature_sets,
    }


def same_tree(first: Path, second: Path) -> bool:
    def files(folder: Path) -> list[str]:
        return sorted(
            str(Path(parent, name).relative_to(folder))
            for parent, _, names in os.walk(folder)
            for name in names
        )

    return files(first) == files(second) and all(
        filecmp.cmp(first / name, second / name, shallow=False) for name in files(first)
    )


def set_modes(folder: Path, *, folders: int, files: int) -> None:
    for path in [folder, *folder.rglob("*")]:
        path.chmod(folders if path.is_dir() else files)


def write_tone(path: Path, seconds: float, frequency: float) -> None:
    """Write a 16 kHz mono PCM16 WAV file, the format of the generated clips."""
    samples = array.array(
        "h",
        (int(8000 * math.sin(2 * math.pi * frequency * n / 16000)) for n in range(int(16000 * seconds))),
    )
    if sys.byteorder == "big":
        samples.byteswap()
    with wave.open(str(path), "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(16000)
        out.writeframes(samples.tobytes())


def working_folder(test: unittest.TestCase) -> Path:
    """Run `test` in a new, empty working folder, as Nix runs a stage."""
    temporary = tempfile.TemporaryDirectory()
    test.addCleanup(temporary.cleanup)
    work = Path(temporary.name).resolve()
    test.addCleanup(os.chdir, os.getcwd())
    os.chdir(work)
    # make_plan() and make_features.py put the repository on sys.path.
    test.addCleanup(sys.path.__setitem__, slice(None), list(sys.path))
    return work


def load_file(path: Path):
    """Load a Python file of the repository by its path, whatever its name."""
    spec = importlib.util.spec_from_file_location(path.stem.replace("-", "_"), path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def held_text() -> str:
    """The text of make_features.py, for the tests that hold text of it.

    They read it as UTF-8, and without the byte order mark where the file
    starts with one. Python can read the file otherwise, and Python 3.11,
    which the trainer environment has, reads a file in two ways.

    One is compile(). It ends the lines, follows an encoding that one of
    the first two names, and decodes after that. runpy reads a file through
    it, which is how a stage and nix/compare-cut-features.py run
    make_features.py, and so does import. This reader is asked here: the
    script it builds from the file has to be the script it builds from the
    text that is read here. Where it is another, what runs is not what the
    tests hold, nor what a plan is read from, and the file is refused.

    The other is the reader of `python make_features.py`, which builds a
    set in one run. It hands its script to nothing but the run it starts,
    and is not asked here. Where a file names an encoding other than UTF-8,
    it decodes the file first and ends the lines afterwards. A carriage
    return that only the decoding brings forth (\\u000d under an escape
    codec) then ends a comment, and what stands behind it is code to this
    reader alone: the comparison above does not see it. So such a file is
    refused, whatever it holds. The name is looked for as Python looks for
    it: in the first two lines, where a line ends at \\n, \\r\\n or a bare
    \\r. UTF-8 under any of its names is no other encoding: from a file
    that names it, or none, the two readers do not build two scripts.

    A newer Python can read alike in both ways: to compile() of 3.14 such a
    carriage return ends the comment as well, and there the comparison
    refuses the file already. Between the two, compile() of 3.13.9 builds
    no script from such a file and ends in a SyntaxError, which is a
    refusal too. The rule does no harm in either.

    Comments are no part of a script, so of them this says nothing.
    """
    data = stages.REFERENCE.read_bytes()
    text = data.decode("utf-8-sig")
    if ast.dump(ast.parse(data)) != ast.dump(ast.parse(text)):
        raise AssertionError("Python builds another script from make_features.py than from its text read as UTF-8")
    # tokenize.detect_encoding looks for the name as compile() does, in the
    # lines that its caller ends. So the line ends are made \n first, as
    # compile() makes them. For a file that starts with a byte order mark it
    # answers utf-8-sig.
    lines = io.BytesIO(data.replace(b"\r\n", b"\n").replace(b"\r", b"\n"))
    named = tokenize.detect_encoding(lines.readline)[0]
    if codecs.lookup(named).name not in ("utf-8", "utf-8-sig"):
        raise AssertionError(
            f"make_features.py names the encoding {named}: `python make_features.py` decodes such a file before "
            "it ends the lines, and can run as code what the tests read as a comment"
        )
    return text


def statements_naming(script: ast.Module, *words: str) -> list[str]:
    """The statements of a script that name one of `words`, in their order.

    Each is a statement of the script itself, whole, with everything that
    stands under it, and written out as Python reads it (ast.unparse): a
    name in the form NFKC, so that `ａugmenter`, written with a fullwidth
    letter, is `augmenter`, and a text without its escapes, so that
    "\\x61ugmenter" is 'augmenter'. Where a line ends, how far it is
    indented beyond what its block needs, and what a comment says are no
    part of it.

    The letters of a text stay as they are written. A text that the script
    hands to exec() or eval() is a script again, though, and in it Python
    reads `ａugmenter` as `augmenter` once more. So a word is looked for in
    the form NFKC of each statement as well, and a statement that names it
    only there is listed like any other, as it is written.

    That finds a word in a text whose letters are written out. A text that
    is run can hold a word in more ways: as bytes, or in a text of its own
    with an escape, which only the script that is built from the text
    reads. Those are not read here. For them, a test of its own holds every
    statement that names exec, eval or compile
    (test_no_statement_of_make_features_runs_a_text_as_a_script).
    """
    return [
        text
        for text in map(ast.unparse, script.body)
        if any(word in form for form in (text, unicodedata.normalize("NFKC", text)) for word in words)
    ]


class ReferenceTests(unittest.TestCase):
    def test_settings_are_read_from_make_features_itself(self):
        clips, split_cfg = stages.read_reference()
        self.assertEqual(clips["input_directory"], "./generated_samples")
        self.assertEqual(clips["file_pattern"], "*.wav")
        self.assertIn("random_split_seed", clips)
        self.assertEqual(list(split_cfg), ["training", "validation", "testing"])
        for cfg in split_cfg.values():
            self.assertLessEqual({"name", "repetition", "slide_frames"}, set(cfg))

    def test_settings_of_the_boundary_set_are_read_from_make_features_too(self):
        clips, split_cfg = stages.read_reference(feature_set="boundary")
        # The folder is written there as str(boundary_negative_dir).
        self.assertEqual(clips["input_directory"], "boundary_negative_samples")
        self.assertEqual(clips["file_pattern"], "*.wav")
        self.assertIs(clips["remove_silence"], False)
        self.assertEqual(split_cfg, stages.read_reference()[1])
        # The two sets are not read from each other's lines.
        self.assertIs(stages.read_reference()[0]["remove_silence"], True)

    def test_reference_is_the_file_the_stages_were_compared_with(self):
        # After a change of make_features.py: read the change as a whole,
        # then set REFERENCE_SHA256, run these tests with the flake's
        # trainingPython, and nix/compare-cut-features.py for both feature
        # sets. The reading is the first step, and nothing checks it. The
        # sentence that feature_stages.py prints where the digest is
        # another names the three steps behind it and not the reading
        # itself; what the reading alone can find is said in
        # test_no_statement_of_make_features_runs_a_text_as_a_script.
        self.assertEqual(
            hashlib.sha256(stages.REFERENCE.read_bytes()).hexdigest(), stages.REFERENCE_SHA256
        )

    def test_commands_stop_where_make_features_is_another_file(self):
        # Before anything is read or written: no plan, no stage folder. The
        # plan command stops ahead of the modules it would import.
        work = working_folder(self)
        (work / "plan.json").write_text(json.dumps(plan_of(train=3, validation=1, test=1)))
        commands = (
            (stages.run_plan, argparse.Namespace(feature_set="generated", out=work / "new-plan.json")),
            (stages.run_stage, argparse.Namespace(
                plan=work / "plan.json", index=0, count=1, previous=None, out=work / "stage", minimum_size=1,
            )),
        )
        other = "0" * 64
        for command, arguments in commands:
            with self.subTest(command=command.__name__), patch.object(stages, "REFERENCE_SHA256", other), \
                    self.assertRaises(SystemExit) as raised:
                command(arguments)
            said = str(raised.exception)
            self.assertIn("make_features.py is not the file the stages were compared with", said)
            self.assertIn(f"its SHA-256 is {stages.REFERENCE_SHA256}, and feature_stages.py names {other}", said)
            self.assertIn(
                "then run tests/test_feature_stages.py with the flake's trainingPython, and "
                "nix/compare-cut-features.py for both feature sets, before anything is built in stages.",
                said,
            )
        self.assertEqual(os.listdir(work), ["plan.json"])

    def test_what_is_said_of_a_set_without_clips_is_what_make_features_says(self):
        # Both are looked for in the script that Python builds, where a
        # comment says nothing: the label is the one of the only call that
        # is handed the set's clips together with a label, and the sentence
        # is one that the script raises.
        tree = ast.parse(held_text())
        calls = [
            {keyword.arg: ast.unparse(keyword.value) for keyword in node.keywords}
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
        ]
        raised = [ast.unparse(node) for node in ast.walk(tree) if isinstance(node, ast.Raise)]
        for name, feature_set in stages.FEATURE_SETS.items():
            with self.subTest(name=name):
                self.assertEqual(
                    [
                        call["source_label"]
                        for call in calls
                        if call.get("clips") == feature_set["clips"] and "source_label" in call
                    ],
                    [repr(feature_set["label"])],
                )
                if feature_set["needed"]:
                    self.assertIn(f"raise SystemExit({('❌ ' + feature_set['needed'])!r})", raised)

    def reference(self, source: str, feature_set: str = "generated"):
        with tempfile.TemporaryDirectory() as folder:
            script = Path(folder) / "make_features.py"
            script.write_text(source)
            return stages.read_reference(script, feature_set)

    def test_reference_that_changed_shape_is_refused(self):
        whole = (
            'clips_tts = None\n'
            'clips_tts = Clips(input_directory="./generated_samples", split_count=0.1)\n'
            'apply_speaker_splits(clips_tts, Path("generated_samples"))\n'
            'split_cfg = {"training": {"name": "train", "repetition": 2, "slide_frames": 10}}\n'
        )
        clips, split_cfg = self.reference(whole)
        self.assertEqual(clips, {"input_directory": "./generated_samples", "split_count": 0.1})
        self.assertEqual(split_cfg["training"]["repetition"], 2)
        for changed in (
            whole.replace("split_cfg = ", "other_cfg = "),
            whole.replace("clips_tts = Clips(", "clips_tts = Clips('./generated_samples', "),
            whole.replace("apply_speaker_splits(clips_tts", "apply_speaker_splits(clips_personal"),
            whole.replace("clips_tts = Clips(", "clips_tts = OtherClips("),
        ):
            with self.subTest(changed=changed), self.assertRaises(SystemExit):
                self.reference(changed)
        # Feature sets that are worked out when the script runs cannot be
        # read from its text either.
        with self.assertRaises(SystemExit) as raised:
            self.reference(whole.replace("split_cfg = {", "split_cfg = dict(more) | {"))
        self.assertEqual(
            str(raised.exception),
            "❌ make_features.py: split_cfg is no longer written out; feature_stages.py has to follow it",
        )

    def test_folder_a_set_is_read_from_may_be_named_once_and_used_by_name(self):
        whole = (
            'boundary_negative_dir = Path("./boundary_negative_samples")\n'
            'clips_boundary_negative = Clips(input_directory=str(boundary_negative_dir), split_count=0.1)\n'
            'apply_speaker_splits(clips_boundary_negative, boundary_negative_dir)\n'
            'clips_tts = Clips(input_directory="./generated_samples")\n'
            'apply_speaker_splits(clips_tts, Path("generated_samples"))\n'
            'split_cfg = {"training": {"name": "train", "repetition": 2, "slide_frames": 10}}\n'
        )
        clips, _ = self.reference(whole, "boundary")
        self.assertEqual(clips, {"input_directory": "boundary_negative_samples", "split_count": 0.1})
        for changed, said in (
            # A folder that is worked out when the script runs cannot be read from its text.
            (whole.replace('Path("./boundary_negative_samples")', "Path(folder_of_the_day())"), "no longer written out"),
            (whole.replace("str(boundary_negative_dir)", "boundary_negative_dir.name"), "no longer written out"),
            # Only str(NAME) is the folder's name. Another call of it is not,
            # and neither is str() with more than the name.
            (whole.replace("str(boundary_negative_dir)", "sorted(boundary_negative_dir)"), "no longer written out"),
            (whole.replace("str(boundary_negative_dir)", 'str(boundary_negative_dir, "utf-8")'), "no longer written out"),
            (whole.replace("str(boundary_negative_dir)", 'str(boundary_negative_dir, errors="strict")'),
             "no longer written out"),
            # Only Path("…") with the one name is a folder that can be read.
            (whole.replace('Path("./boundary_negative_samples")', 'Path("./boundary_negative_samples", "today")'),
             "no longer written out"),
            (whole.replace('Path("./boundary_negative_samples")', 'Path("./boundary_negative_samples", today=True)'),
             "no longer written out"),
            (whole.replace("split_count=0.1", "split_count=tenth"), "no longer written out"),
            (whole.replace("apply_speaker_splits(clips_boundary_negative", "apply_speaker_splits(clips_tts"),
             "apply_speaker_splits(clips_boundary_negative, …)"),
        ):
            with self.subTest(changed=changed), self.assertRaises(SystemExit) as raised:
                self.reference(changed, "boundary")
            self.assertIn(said, str(raised.exception))

    def test_reference_that_starts_with_a_byte_order_mark_is_the_script_without_it(self):
        # An editor may save a UTF-8 file with a byte order mark at its
        # start. Both readers of Python drop the mark and build the script
        # of the file without it. So the settings are read from such a file
        # as from the file without the mark, a stage runs it, and the tests
        # hold its text without the mark. To ast.parse() a text that begins
        # with the mark is no script at all. One of the settings holds a
        # letter outside ASCII: from either file it is read as UTF-8, as
        # Python reads it, and not with other letters in its place. And it
        # holds a mark of its own, which is a letter of the setting: the
        # mark is dropped at the start of the file alone.
        working_folder(self)
        whole = (
            "Clips = Path = apply_speaker_splits = lambda *given, **named: None\n"
            'clips_tts = Clips(input_directory="./generated_samples", file_pattern="é\ufeff*.wav", split_count=0.1)\n'
            'apply_speaker_splits(clips_tts, Path("generated_samples"))\n'
            'split_cfg = {"training": {"name": "train", "repetition": 2, "slide_frames": 10}}\n'
            'augmenter = write_feature_mmap = "é"\n'
        )
        with tempfile.TemporaryDirectory() as folder:
            script = Path(folder) / "make_features.py"
            script.write_bytes(whole.encode())
            plain = stages.read_reference(script)
            self.assertEqual(
                plain[0],
                {"input_directory": "./generated_samples", "file_pattern": "é\ufeff*.wav", "split_count": 0.1},
            )
            script.write_bytes(codecs.BOM_UTF8 + whole.encode())
            self.assertEqual(stages.read_reference(script), plain)
            self.assertEqual(stages.run_reference(script)["augmenter"], "é")
            with patch.object(stages, "REFERENCE", script):
                self.assertEqual(held_text(), whole)

    def test_reference_that_names_another_encoding_behind_a_byte_order_mark_is_refused(self):
        # A file that starts with a byte order mark is UTF-8 to Python.
        # Where it names an encoding as well, and the name is not utf-8
        # (utf8, without the hyphen, is another name to Python here), it is
        # no script to Python, and no stage can run it. read_reference()
        # hands Python the bytes of a file with the mark, so it ends in that
        # refusal, and no plan is made of a file that nothing can run. In a
        # text without the mark the name of an encoding counts for nothing,
        # and the settings would be read from such a file.
        working_folder(self)
        whole = (
            "Clips = Path = apply_speaker_splits = lambda *given, **named: None\n"
            'clips_tts = Clips(input_directory="./generated_samples", split_count=0.1)\n'
            'apply_speaker_splits(clips_tts, Path("generated_samples"))\n'
            'split_cfg = {"training": {"name": "train", "repetition": 2, "slide_frames": 10}}\n'
            "augmenter = write_feature_mmap = None\n"
        )
        with tempfile.TemporaryDirectory() as folder:
            script = Path(folder) / "make_features.py"
            script.write_bytes(codecs.BOM_UTF8 + b"# coding: utf-8\n" + whole.encode())
            self.assertEqual(stages.read_reference(script)[0]["input_directory"], "./generated_samples")
            self.assertIn("augmenter", stages.run_reference(script))
            for named in ("utf8", "latin-1"):
                script.write_bytes(codecs.BOM_UTF8 + f"# coding: {named}\n".encode() + whole.encode())
                with self.subTest(named=named):
                    with self.assertRaises(SyntaxError):
                        stages.run_reference(script)
                    with self.assertRaises(SyntaxError):
                        stages.read_reference(script)

    def test_reference_that_is_not_utf_8_is_refused(self):
        # A file that is not UTF-8 is not read with another letter in the
        # place of the broken one: a setting that held such a letter would
        # name other clips than make_features.py lists. The file is refused
        # wherever the letter stands, in a comment too, where compile() of
        # Python 3.11 reads past it. A byte order mark before the file
        # changes nothing about that.
        in_a_setting = (
            b"Clips = Path = apply_speaker_splits = lambda *given, **named: None\n"
            b'clips_tts = Clips(input_directory="./generated_samples", file_pattern="caf\xe9*.wav")\n'
            b'apply_speaker_splits(clips_tts, Path("generated_samples"))\n'
            b'split_cfg = {"training": {"name": "train", "repetition": 2, "slide_frames": 10}}\n'
        )
        in_a_comment = in_a_setting.replace(b"caf\xe9*.wav", b"*.wav") + b"# caf\xe9\n"
        with tempfile.TemporaryDirectory() as folder:
            script = Path(folder) / "make_features.py"
            for data in (in_a_setting, in_a_comment, codecs.BOM_UTF8 + in_a_setting, codecs.BOM_UTF8 + in_a_comment):
                script.write_bytes(data)
                with self.subTest(data=data), self.assertRaises(UnicodeDecodeError):
                    stages.read_reference(script)

    def test_helpers_that_hold_the_text_read_it_as_python_does(self):
        # make_features.py is UTF-8, names no encoding and writes its names
        # in plain letters, so on it neither helper shows what it is for.
        # Here each is given scripts of its own.
        script = ast.parse(
            "\uff41ugmenter = 1\n"
            "other = 2\n"
            "if other:\n"
            "    def narrowed():\n"
            "        return [augmenter]\n"
            'named = vars()["\\x61ugmenter"]\n'
            "# augmenter\n"
        )
        naming = statements_naming(script, "augmenter")
        self.assertEqual(
            [text.splitlines()[0] for text in naming], ["augmenter = 1", "if other:", "named = vars()['augmenter']"]
        )
        # A statement is listed whole, with what stands under it.
        self.assertEqual(naming[1].splitlines()[-1], "        return [augmenter]")
        self.assertEqual(statements_naming(script, "narrowed", "other"), [ast.unparse(node) for node in script.body[1:3]])
        # A statement of every kind is listed, and not only of the kinds
        # that name these words in make_features.py today. Each is written
        # here as ast.unparse writes it.
        kinds = [
            "augmenter.narrow()",
            "augmenter += 1",
            "augmenter: object = None",
            "for each in augmenter:\n    pass",
            "while augmenter:\n    pass",
            "with augmenter:\n    pass",
            "try:\n    augmenter\nfinally:\n    pass",
            "del augmenter",
            "assert augmenter",
            "raise augmenter",
            "global augmenter",
            "import augmenter",
            "from audio import augmenter",
            "def narrowed():\n    return augmenter",
            "async def narrowed():\n    return augmenter",
            "class Narrowed(augmenter):\n    pass",
        ]
        # `match` is a statement from Python 3.10 on and `except*` from 3.11
        # on, which is the Python of the trainer environment. An older one
        # runs this test without them.
        if sys.version_info >= (3, 10):
            kinds.append("match augmenter:\n    case _:\n        pass")
        if sys.version_info >= (3, 11):
            kinds.append("try:\n    augmenter\nexcept* OSError:\n    pass")
        self.assertEqual(statements_naming(ast.parse("\n".join(kinds)), "augmenter"), kinds)
        # The word is found wherever it stands in a statement, and not only
        # where make_features.py has it today. Each statement below names
        # the augmenter in one place, and is written as ast.unparse writes
        # it. First in each part that can stand under a statement:
        places = [
            "if other:\n    pass\nelif augmenter:\n    pass",
            "if other:\n    pass\nelse:\n    augmenter",
            "for each in other:\n    pass\nelse:\n    augmenter",
            "while other:\n    pass\nelse:\n    augmenter",
            "try:\n    pass\nexcept augmenter:\n    pass",
            "try:\n    pass\nexcept OSError as augmenter:\n    pass",
            "try:\n    pass\nexcept OSError:\n    augmenter",
            "try:\n    pass\nexcept OSError:\n    pass\nelse:\n    augmenter",
            "try:\n    pass\nfinally:\n    augmenter",
            "with other as augmenter:\n    pass",
            "with other:\n    augmenter",
            "for augmenter in other:\n    pass",
            "class Narrowed:\n    augmenter = None",
            # Then in the head of a function or of a class. Python runs a
            # default, an annotation and a decorator where it comes to the
            # definition, and not where the function is called.
            "def augmenter():\n    pass",
            # An `async def` is a statement of another kind than a `def`,
            # and holds its name in a place of its own.
            "async def augmenter():\n    pass",
            "def narrowed(augmenter):\n    pass",
            "def narrowed(given=augmenter):\n    pass",
            "def narrowed(*, given=augmenter):\n    pass",
            "def narrowed(given: augmenter):\n    pass",
            "def narrowed() -> augmenter:\n    pass",
            "@augmenter\ndef narrowed():\n    pass",
            "class augmenter:\n    pass",
            "class Narrowed(metaclass=augmenter):\n    pass",
            "@augmenter\nclass Narrowed:\n    pass",
            # In an expression that is a statement by itself and is no call:
            # a list that is built this way runs what stands in it.
            "augmenter",
            "augmenter.narrowed",
            "other[augmenter]",
            "[each.narrow() for each in augmenter]",
            "other if augmenter else narrowed",
            "'augmenter'",
            # And where the word is no name of its own to Python: a part of
            # a name that is looked up, a name that a call, a lambda or an
            # import gives, the module of an import, and bytes.
            "other.augmenter = 1",
            "other(augmenter=1)",
            "other = lambda augmenter: None",
            "import other as augmenter",
            "import augmenter.narrowed",
            "from augmenter import other",
            "from other import narrowed as augmenter",
            "other = b'augmenter'",
        ]
        if sys.version_info >= (3, 10):
            places += [
                "match other:\n    case augmenter:\n        pass",
                "match other:\n    case _ if augmenter:\n        pass",
                "match other:\n    case _:\n        augmenter",
                # A pattern names the word in three more ways in which it
                # is no name of its own: as the attribute that a class
                # pattern asks for, as the name that takes the rest of a
                # mapping, and as the name behind a star, which takes the
                # rest of a sequence. In the tree that Python builds of the
                # script these three stand in places of their own, which a
                # search through the tree would have to know. The statement
                # as it is written out holds the word wherever it stands.
                "match other:\n    case Narrowed(augmenter=found):\n        pass",
                "match other:\n    case {**augmenter}:\n        pass",
                "match other:\n    case [*augmenter]:\n        pass",
                # A pattern has other shapes as well, and such a search
                # would have to follow each: a name among others in a
                # sequence, a class pattern in a sequence, a name behind
                # `as` with a pattern before it, a dotted name whose value
                # is compared, and the class of a class pattern.
                "match other:\n    case [augmenter, narrowed]:\n        pass",
                "match other:\n    case [Narrowed(augmenter=found)]:\n        pass",
                "match other:\n    case [narrowed] as augmenter:\n        pass",
                "match other:\n    case augmenter.narrowed:\n        pass",
                "match other:\n    case augmenter.Narrowed():\n        pass",
            ]
        if sys.version_info >= (3, 11):
            places.append("try:\n    pass\nexcept* OSError:\n    augmenter")
        self.assertEqual(statements_naming(ast.parse("\n".join(places)), "augmenter"), places)
        # A statement that stands in the script twice is listed twice: a
        # second `clips = None` further down would leave a set unwritten.
        twice = ast.parse("clips = None\nclips = Clips()\nclips = None\n")
        self.assertEqual(statements_naming(twice, "clips"), ["clips = None", "clips = Clips()", "clips = None"])
        # A word is looked for as a piece of text, in the letters it is
        # asked for in: a longer name that ends or begins with it names it,
        # whatever stands before or behind the word (a low line, a small
        # letter, a capital, a digit), and the same letters in other
        # capitals do not.
        longer = ast.parse(
            "min_semitones = -1.0\n"
            "semitones_wide = 3\n"
            "demisemitonesful = 0.5\n"
            "MINsemitonesMAX = 6\n"
            "x2semitones2 = 4\n"
            "Semitones = 12\n"
            "PitchShift.apply = None\n"
            "pitchshift = None\n"
        )
        self.assertEqual(
            statements_naming(longer, "semitones"),
            [
                "min_semitones = -1.0",
                "semitones_wide = 3",
                "demisemitonesful = 0.5",
                "MINsemitonesMAX = 6",
                "x2semitones2 = 4",
            ],
        )
        self.assertEqual(statements_naming(longer, "PitchShift"), ["PitchShift.apply = None"])
        # The word may stand in the last of a statement's many lines, and
        # the statement behind many others: here in more lines, and behind
        # more statements, than the whole of make_features.py has.
        last = "if other:\n" + "".join(f"    step_{n} = {n}\n" for n in range(500)) + "    named = augmenter"
        far = ast.parse("".join(f"step_{n} = {n}\n" for n in range(500)) + last + "\n")
        self.assertEqual(statements_naming(far, "augmenter"), [last])
        # A text that is handed to exec() or eval() is a script again, in
        # which Python reads the fullwidth letter as the plain one. The
        # first text holds the letter itself and the second its escape; both
        # statements are listed as ast.unparse writes them, with the letter.
        handed = ast.parse('exec("\uff41ugmenter = 3")\neval("\\uff41ugmenter")\nother = 2\n')
        self.assertEqual(
            statements_naming(handed, "augmenter"), ["exec('\uff41ugmenter = 3')", "eval('\uff41ugmenter')"]
        )
        # Such a text need not stand in the call that runs it, nor at the
        # top of the script: here it is bound to a name, stands under an
        # `if` and in the head of a function. And the letter need not be a
        # fullwidth one. Python reads every letter of a name in the form
        # NFKC: the feminine ordinal and the mathematical bold a as a, the
        # long s as s. A letter that the form NFKC leaves as it is stays
        # another letter, here the r with an acute accent, and the
        # statement that holds it is not listed.
        texts = [
            "later = '\uff41ugmenter = 3'",
            "if other:\n    exec('\uff41ugmenter = 3')",
            "def narrowed(given=eval('\uff41ugmenter')):\n    pass",
            "later = '\u00aaugmenter = 3'",
            "later = '\U0001d41augmenter = 3'",
            "later = 'min_\u017femitones = 3'",
            "later = 'augmente\u0155 = 3'",
        ]
        self.assertEqual(statements_naming(ast.parse("\n".join(texts)), "augmenter"), texts[:5])
        self.assertEqual(statements_naming(ast.parse("\n".join(texts)), "semitones"), texts[5:6])
        # The form NFKC is searched in a statement of every kind, as a word
        # is looked for in every kind. Above, a text with such a letter
        # stands in a call, an assignment, an `if` and a function. Here
        # each other kind of the list `kinds` has a statement that holds
        # one, in it or under it. Three kinds of that list have none:
        # `global` and the two imports hold names and nothing else, and
        # Python hands a name over in the form NFKC.
        of_kinds = [
            "later += '\uff41ugmenter'",
            "later: str = '\uff41ugmenter'",
            "for each in other:\n    later = '\uff41ugmenter'",
            "while other:\n    later = '\uff41ugmenter'",
            "with other:\n    later = '\uff41ugmenter'",
            "try:\n    later = '\uff41ugmenter'\nfinally:\n    pass",
            "del other['\uff41ugmenter']",
            "assert other, '\uff41ugmenter'",
            "raise OSError('\uff41ugmenter')",
            "async def narrowed():\n    return '\uff41ugmenter'",
            "class Narrowed:\n    later = '\uff41ugmenter'",
        ]
        if sys.version_info >= (3, 10):
            of_kinds.append("match other:\n    case _:\n        later = '\uff41ugmenter'")
        if sys.version_info >= (3, 11):
            of_kinds.append("try:\n    later = '\uff41ugmenter'\nexcept* OSError:\n    pass")
        self.assertEqual(statements_naming(ast.parse("\n".join(of_kinds)), "augmenter"), of_kinds)
        # The tests that hold the text ask for three or four words at
        # once, and every one of the words is looked for in the form NFKC
        # too, wherever it stands among them: first, last or in between.
        # Here statements_naming() is asked as each of the three tests
        # asks it, with that test's words in their order. Every statement
        # names one of the words and no other: in a text, and with the
        # fullwidth letter for its first letter.
        for words, one_for_each in (
            (
                ("apply_speaker_splits", "clips_tts", "clips_boundary_negative", "boundary_negative_dir"),
                [
                    "later = '\uff41pply_speaker_splits'",
                    "later = '\uff43lips_tts'",
                    "later = '\uff43lips_boundary_negative'",
                    "later = '\uff42oundary_negative_dir'",
                ],
            ),
            (
                ("augmenter", "PitchShift", "semitones", "transforms"),
                [
                    "later = '\uff41ugmenter'",
                    "later = '\uff30itchShift'",
                    "later = '\uff53emitones'",
                    "later = '\uff54ransforms'",
                ],
            ),
            (
                ("exec", "eval", "compile"),
                [
                    "later = '\uff45xec'",
                    "later = '\uff45val'",
                    "later = '\uff43ompile'",
                ],
            ),
        ):
            with self.subTest(words=words):
                self.assertEqual(statements_naming(ast.parse("\n".join(one_for_each)), *words), one_for_each)
        # The form NFKC is searched besides the text as it is written, and
        # not in its place. A text that goes on behind the word with a mark
        # for its last letter begins with the word, letter for letter,
        # although the form NFKC joins the two to one letter.
        marked = ast.parse("later = 'augmenter\u0301 = 3'\nother = 2\n")
        self.assertEqual(statements_naming(marked, "augmenter"), ["later = 'augmenter\u0301 = 3'"])
        # Nor is the form NFKC a second try, for a script in which the
        # text as it is written names none of the words. It is searched in
        # every statement, whatever the others hold. make_features.py
        # names the augmenter as it is written, so for that word a second
        # try would never come to the form NFKC of the file. Here the
        # first statement names the word as it is written and the second
        # in the form NFKC alone, and both are listed.
        beside = ast.parse("augmenter = 1\nlater = '\uff41ugmenter'\nother = 2\n")
        self.assertEqual(statements_naming(beside, "augmenter"), ["augmenter = 1", "later = '\uff41ugmenter'"])
        # The letter that is written otherwise need not be the first of
        # its word. Here it stands in the middle of the word, and at its
        # end.
        inside = ["later = 'au\uff47menter'", "later = 'augmente\uff52'"]
        self.assertEqual(statements_naming(ast.parse("\n".join(inside)), "augmenter"), inside)
        # Nor need the text stand where it does above: in a statement of
        # one line, in the first line of a `def`, or under the first line
        # of a statement. Here it stands in the first line of a statement
        # that has others under it: of a loop, a `with`, a class, an `if`
        # and an `async def`. Then in and under the further parts of a
        # statement: in what an `except` catches and in the condition of
        # an `elif`, and under `else`, `except` and `finally`. Last in
        # what a `match` looks at, where Python has that statement.
        parts = [
            "for each in other['\uff41ugmenter']:\n    pass",
            "while other['\uff41ugmenter']:\n    pass",
            "with other['\uff41ugmenter']:\n    pass",
            "class Narrowed(other['\uff41ugmenter']):\n    pass",
            "if other['\uff41ugmenter']:\n    pass",
            "async def narrowed(given='\uff41ugmenter'):\n    pass",
            "try:\n    pass\nexcept other['\uff41ugmenter']:\n    pass",
            "if other:\n    pass\nelif other['\uff41ugmenter']:\n    pass",
            "if other:\n    pass\nelse:\n    later = '\uff41ugmenter'",
            "for each in other:\n    pass\nelse:\n    later = '\uff41ugmenter'",
            "while other:\n    pass\nelse:\n    later = '\uff41ugmenter'",
            "try:\n    pass\nexcept OSError:\n    later = '\uff41ugmenter'",
            "try:\n    pass\nexcept OSError:\n    pass\nelse:\n    later = '\uff41ugmenter'",
            "try:\n    pass\nfinally:\n    later = '\uff41ugmenter'",
        ]
        if sys.version_info >= (3, 10):
            parts.append("match other['\uff41ugmenter']:\n    case _:\n        pass")
        self.assertEqual(statements_naming(ast.parse("\n".join(parts)), "augmenter"), parts)
        # The text may stand as deep as it likes: here three statements
        # deep, under an `if`, a `for` and a `with`.
        deep = "if other:\n    for each in other:\n        with each:\n            later = '\uff41ugmenter'"
        self.assertEqual(statements_naming(ast.parse(deep), "augmenter"), [deep])
        # And as far down as the word itself above: the script `far` once
        # more, with the word in a text and in the other letter. So the
        # form NFKC is searched in the last of a statement's many lines,
        # and behind many statements, too.
        last_text = (
            "if other:\n" + "".join(f"    step_{n} = {n}\n" for n in range(500)) + "    named = '\uff41ugmenter'"
        )
        far_text = ast.parse("".join(f"step_{n} = {n}\n" for n in range(500)) + last_text + "\n")
        self.assertEqual(statements_naming(far_text, "augmenter"), [last_text])
        # A docstring is a text like any other, and a script can hand it
        # on to be run (narrowed.__doc__). Here it is the only text of its
        # function. ast.unparse writes it in three double quotes.
        docstring = 'def narrowed():\n    """\uff41ugmenter"""'
        self.assertEqual(statements_naming(ast.parse(docstring), "augmenter"), [docstring])
        # Last, the kinds and the number of words together. Above, the
        # statements of the kinds are asked with one word, and the several
        # words with assignments alone. So the list `of_kinds` is asked
        # once more, with the four words of the pitch test.
        self.assertEqual(
            statements_naming(ast.parse("\n".join(of_kinds)), "augmenter", "PitchShift", "semitones", "transforms"),
            of_kinds,
        )

        def read(data: bytes) -> str:
            with tempfile.TemporaryDirectory() as folder:
                file = Path(folder) / "make_features.py"
                file.write_bytes(data)
                with patch.object(stages, "REFERENCE", file):
                    return held_text()

        for data in (
            'name = "é"\n'.encode(),
            # UTF-8 under another spelling is UTF-8, and so it is under
            # another of the names Python knows it by.
            '# coding: utf8\nname = "é"\n'.encode(),
            '# -*- coding: UTF-8 -*-\nname = "é"\n'.encode(),
            '# coding: utf-8-sig\nname = "é"\n'.encode(),
            '# coding: U8\nname = "é"\n'.encode(),
            # Python looks for an encoding in the first two lines, and here
            # it is named in the third.
            '#!/usr/bin/env python3\n#\n# coding: latin-1\nname = "é"\n'.encode(),
            # It looks in a line that holds a comment and nothing else, and
            # in the second line only where the first holds no code.
            'name = "é"  # coding: latin-1\n# coding: latin-1\n'.encode(),
            # A byte order mark is dropped at the start of the file alone:
            # inside a text it is a letter of the text.
            'name = "\ufeffé"\n'.encode(),
        ):
            with self.subTest(read=data):
                self.assertEqual(read(data), data.decode("utf-8"))
        # A file that compile() reads otherwise than the tests read it is
        # refused as another script.
        for data in (
            # Python reads the two bytes of the é as two letters.
            '# -*- coding: latin-1 -*-\nname = "é"\n'.encode(),
            # The same, with the encoding named in the second line.
            '#!/usr/bin/env python3\n# -*- coding: latin-1 -*-\nname = "é"\n'.encode(),
            # The encoding is named behind a first line that ends in a bare
            # carriage return. With it, the comment is a comment, a line
            # break and a statement.
            b"\r# -*- coding: raw_unicode_escape -*-\n# \\u000aname = 1\n",
            # The same line break in a comment, where the script Python
            # builds has as many statements as the text and differs from it
            # in the last one alone: in a number that is written out,
            b"# coding: raw_unicode_escape\none = 1\ntwo = 2\nthree = 3\n"
            b'shifts = {\n    "PitchShift": 0.15,  # \\u000a    "PitchShift": 1.0,\n}\n',
            # or under an `if`, in a statement that holds neither a text
            # nor a number.
            b"# coding: raw_unicode_escape\none = two = three = None\n"
            b"if one:\n    two = three  # \\u000a    three = two\n",
        ):
            with self.subTest(refused=data), self.assertRaises(AssertionError) as raised:
                read(data)
            self.assertIn("Python builds another script from make_features.py", str(raised.exception))
        # A file that compile() reads as the tests read it is refused for
        # the encoding it names, because `python make_features.py` is
        # another reader. What the file holds is not looked at: under
        # latin-1 these bytes are what they are under UTF-8, to both
        # readers.
        for data in (
            b"# coding: latin-1\nname = 1\n",
            # The encoding is named as a line for an editor names it, with
            # `=`,
            b"# vim: set fileencoding=latin-1 :\nname = 1\n",
            # behind a first line that ends in a bare carriage return,
            b"\r# coding: latin-1\nname = 1\n",
            # in the second line of a file whose lines end in \r\n,
            b"#!/usr/bin/env python3\r\n# coding: latin-1\r\nname = 1\r\n",
            # and behind other comments in the first line: a form feed is
            # a blank to Python and ends no line.
            b"# a\x0c# b\x0c# coding: latin-1\nname = 1\n",
            # Being a blank, a form feed may stand before the comment that
            # names the encoding, and a first line that holds nothing but
            # a form feed is an empty one: the second line is looked at.
            b"\x0c# coding: latin-1\nname = 1\n",
            b"\x0c\n# coding: latin-1\nname = 1\n",
            # The blank itself and the tab are taken as the form feed is,
            # the three in any number and order. Here they are a first
            # line that holds nothing else, and stand before the comment
            # in the second.
            b" \t\x0c \t\x0c\n \t\x0c# coding: latin-1\nname = 1\n",
            # And the second line is looked at behind a first line that is
            # a comment, whether or not that comment starts with `#!`.
            b"# first\n# coding: latin-1\nname = 1\n",
            # ASCII is the nearest of the other encodings: UTF-8 reads every
            # file that it reads, and reads it alike. It is no name of UTF-8.
            b"# coding: ascii\nname = 1\n",
        ):
            with self.subTest(named=data), self.assertRaises(AssertionError) as raised:
                read(data)
            self.assertIn("make_features.py names the encoding", str(raised.exception))
        # What the rule is for: to compile() of Python 3.11 the last line of
        # these files is a comment, and `python FILE` decodes it first: a
        # comment, the end of a line and a statement. The encoding is named
        # in the first line, and behind a first line that ends in a bare
        # carriage return. Three codecs write a carriage return in other
        # bytes, and each has a file here.
        for data in (
            b"# coding: raw_unicode_escape\nname = 1\n# \\u000dname = 2\n",
            b"\r# coding: raw_unicode_escape\nname = 1\n# \\u000dname = 2\n",
            b"# coding: unicode_escape\nname = 1\n# \\x0dname = 2\n",
            b"# coding: utf-7\nname = 1\n# +AA0-name = 2\n",
        ):
            with self.subTest(code_in_a_comment=data):
                # Where compile() reads a comment, nothing but the name of
                # the encoding refuses the file, and that sentence is held.
                # A newer Python reads the line in compile() as well as
                # `python FILE` does, and refuses the file as another
                # script (3.14), or builds no script from it at all and
                # ends in a SyntaxError (3.13.9). Both are refusals.
                try:
                    a_comment = len(ast.parse(data).body) == 1
                except SyntaxError:
                    a_comment = False
                with self.assertRaises((AssertionError, SyntaxError)) as raised:
                    read(data)
                if a_comment:
                    self.assertIn("make_features.py names the encoding", str(raised.exception))
        # A file that is not UTF-8 is not read with another letter in the
        # place of the broken one. compile() of Python 3.11 takes such a
        # letter in a comment and `python make_features.py` does not; the
        # tests have no text of the file to hold.
        with self.assertRaises(UnicodeDecodeError):
            read(b"name = 1\n# caf\xe9\n")

    def test_speakers_of_a_set_are_read_from_the_folder_of_its_clips(self):
        # A plan divides the clips of a set by the speaker metadata in their
        # folder (make_plan, speaker_files). From make_features.py it reads
        # the folder the clips are listed from, and not the one their
        # speakers are read from. So the source is held here: each set that
        # is built in stages is handed to apply_speaker_splits in one place,
        # with a folder that is written out, and that folder is the one its
        # clips are listed from. A make_features.py that read the speakers
        # elsewhere would give other sets in one run than the stages give,
        # and nothing but the comparison (nix/compare-cut-features.py), run
        # with a corpus that has speaker metadata, would show it.
        source = held_text()
        tree = ast.parse(source)
        assigned: dict[str, list[ast.expr]] = {}
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Name):
                        assigned.setdefault(target.id, []).append(node.value)
        for feature_set, described in stages.FEATURE_SETS.items():
            with self.subTest(feature_set=feature_set):
                handed = [
                    ast.unparse(node)
                    for node in ast.walk(tree)
                    if isinstance(node, ast.Call)
                    and getattr(node.func, "id", None) == "apply_speaker_splits"
                    and any(getattr(given, "id", None) == described["clips"] for given in node.args)
                ]
                self.assertEqual(len(handed), 1, handed)
                call = ast.parse(handed[0]).body[0].value
                self.assertEqual((len(call.args), call.keywords), (2, []), handed)
                self.assertEqual(call.args[0].id, described["clips"], handed)
                folder = call.args[1]
                if isinstance(folder, ast.Name):
                    # A name that stands for one folder in the whole script.
                    self.assertEqual(len(assigned[folder.id]), 1, folder.id)
                    folder = assigned[folder.id][0]
                self.assertRegex(ast.unparse(folder), r"^Path\('[^']+'\)$")
                listed = stages.read_reference(feature_set=feature_set)[0]["input_directory"]
                self.assertEqual(Path(folder.args[0].value), Path(listed))
                # That is where the plan looks for the file.
                self.assertIn(Path(listed) / stages.SPEAKERS, stages.speaker_files(Path(listed)))
        # What was read above is one way to write the call and one way to
        # give a name its folder. A script has others: a name that a loop,
        # a function or an import binds, the function under another name,
        # the clips under another name, a call that is never reached, the
        # loop that writes a set moved under another condition. So the
        # source is held too, as for the pitch shift: every statement of
        # the script that names the function, the clips of such a set or
        # the folder of the boundary clips, whole, with everything that
        # stands under it, and as Python reads it (statements_naming).
        # Where one of them changes, or another statement names one of
        # these, the change is looked at by hand: are the speakers of each
        # set still read from the folder of its clips, and from nowhere
        # else, and is each set still written once, from all of its clips?
        # Then the text below follows. Like the test of the pitch shift,
        # this holds the text. It does not hold a name that is not written
        # out in one piece (one that is joined from pieces, or looked up),
        # nor what a statement that names none of these makes of a name in
        # them (Path bound again for a while, a star import that brings
        # another apply_speaker_splits): for those the comparison is left.
        staged = [described["clips"] for described in stages.FEATURE_SETS.values()]
        held = '''
from voice_mix import apply_speaker_splits

clips_tts = None

if "generated" in selected_feature_sets:
    tts_wav_count = len(list(Path("./generated_samples").glob("*.wav")))
    print(f"🎤 Generated sample count: {tts_wav_count}")
    clips_tts = Clips(
        input_directory="./generated_samples",
        file_pattern="*.wav",
        max_clip_duration_s=5,
        remove_silence=True,
        random_split_seed=10,
        split_count=0.1,
    )
    if apply_speaker_splits(clips_tts, Path("generated_samples")):
        print("✅ Generated voices use speaker-disjoint training, validation, and test sets")

if "generated_negative" not in selected_feature_sets:
    pass
elif generated_negative_dir.exists() and any(generated_negative_dir.glob("*.wav")):
    clips_generated_negative = Clips(
        input_directory=str(generated_negative_dir),
        file_pattern="*.wav",
        max_clip_duration_s=5,
        remove_silence=True,
        random_split_seed=10,
        split_count=0.1,
    )
    apply_speaker_splits(clips_generated_negative, generated_negative_dir)
    print("✅ Found generated near-miss samples, will create a separate hard-negative feature set")
else:
    print("ℹ️ No generated near-miss samples selected")

clips_boundary_negative = None

boundary_negative_dir = Path("./boundary_negative_samples")

if "boundary" not in selected_feature_sets:
    pass
elif boundary_negative_dir.exists() and any(boundary_negative_dir.glob("*.wav")):
    clips_boundary_negative = Clips(
        input_directory=str(boundary_negative_dir),
        file_pattern="*.wav",
        max_clip_duration_s=5,
        remove_silence=False,
        random_split_seed=10,
        split_count=0.1,
    )
    apply_speaker_splits(clips_boundary_negative, boundary_negative_dir)
    print("✅ Found wake+speech endpoint hard negatives")
else:
    raise SystemExit("❌ Missing boundary_negative_samples; endpoint model cannot be trained")

if clips_tts is not None:
    out_root = Path("generated_augmented_features")
    out_root.mkdir(exist_ok=True)
    for split, cfg in split_cfg.items():
        out_dir = out_root / split
        out_dir.mkdir(parents=True, exist_ok=True)
        print(f"🧪 Processing {split} (TTS) …")
        print("⏳ Building spectrogram mmap; first progress update can take a moment…")
        write_feature_mmap(
            clips=clips_tts, split=split, cfg=cfg, out_dir=out_dir, source_label="TTS"
        )

if clips_boundary_negative is not None:
    out_root_boundary = Path("boundary_negative_features")
    out_root_boundary.mkdir(exist_ok=True)
    for split, cfg in split_cfg.items():
        out_dir = out_root_boundary / split
        out_dir.mkdir(parents=True, exist_ok=True)
        print(f"🧪 Processing {split} (wake endpoint hard negatives) …")
        write_feature_mmap(
            clips=clips_boundary_negative,
            split=split,
            cfg=cfg,
            out_dir=out_dir,
            source_label="Wake endpoint negatives",
        )
'''
        self.assertEqual(
            statements_naming(tree, "apply_speaker_splits", *staged, "boundary_negative_dir"),
            [ast.unparse(node) for node in ast.parse(held).body],
        )

    def test_no_statement_of_make_features_runs_a_text_as_a_script(self):
        # The test above and the one of the pitch shift hold the statements
        # that name certain things, and statements_naming() finds a name
        # where its letters are written out. A text that is handed to
        # exec(), eval() or compile() is a script of its own, and it can
        # name the augmenter or the clips of a set so that they are not
        # found: the text written as bytes, or a text within the text that
        # holds an escape. So every statement that names one of the three
        # is held as well, and make_features.py has none. Where one comes,
        # the text it runs is looked at by hand, however it is written,
        # with the questions of both tests, and then the statement is
        # listed here. A longer name that holds one of the three is listed
        # too (re.compile, ast.literal_eval), and is looked at once.
        # Python has other ways to run a text: a module that does it
        # (timeit, pdb), or one of the three under a name that is joined
        # from pieces. Those are not held here, and what is left for them
        # depends on what the text names. For the clips of a set the
        # comparison (nix/compare-cut-features.py) is left, as the test
        # above says of the names it holds. For the augmenter it is left
        # only in part. A stage runs make_features.py too, asked for the
        # personal set. So a text under a condition on the set that is
        # built can run in the one run alone, and the comparison can then
        # show what it changes. But a text that every run executes can
        # change the augmenter alike in both, the stages and the one run,
        # and the comparison then finds their features equal: neither the
        # tests nor the comparison show such a change. What is left for it
        # is the reading of the change. REFERENCE_SHA256 makes every
        # change of make_features.py a deliberate one, and whoever sets
        # that line reads the change as a whole: that reading is left to
        # them, and nothing checks it.
        self.assertEqual(statements_naming(ast.parse(held_text()), "exec", "eval", "compile"), [])

    def test_reference_run_that_builds_a_feature_set_is_refused(self):
        # Asked for the personal set, make_features.py builds nothing because
        # a stage's working folder has no personal samples. The second source
        # stands for a make_features.py that builds a set all the same.
        working_folder(self)
        whole = "Clips = augmenter = write_feature_mmap = None\nsplit_cfg = {}\n"
        builds = whole + 'import os\nos.mkdir("personal_augmented_features")\n'
        with tempfile.TemporaryDirectory() as folder:
            script = Path(folder) / "make_features.py"
            script.write_text(whole)
            self.assertIn("write_feature_mmap", stages.run_reference(script))
            script.write_text(builds)
            with self.assertRaises(SystemExit) as raised:
                stages.run_reference(script)
        self.assertIn("built a feature set", str(raised.exception))

    def test_reference_run_is_refused_where_personal_samples_or_their_features_are(self):
        # There make_features.py would build the personal set, or find one
        # built. It is not run at all.
        whole = "Clips = augmenter = write_feature_mmap = None\nsplit_cfg = {}\n"
        for there in ("personal_samples", "personal_augmented_features"):
            with self.subTest(there=there):
                work = working_folder(self)
                (work / there).mkdir()
                with tempfile.TemporaryDirectory() as folder:
                    script = Path(folder) / "make_features.py"
                    script.write_text(whole + 'open("was run", "w").close()\n')
                    with self.assertRaises(SystemExit) as raised:
                        stages.run_reference(script)
                self.assertIn("must not hold personal samples", str(raised.exception))
                self.assertFalse((work / "was run").exists())

    def test_reference_that_no_longer_defines_what_the_stages_use_is_refused(self):
        working_folder(self)
        names = ("Clips", "augmenter", "split_cfg", "write_feature_mmap")
        for gone in names:
            with self.subTest(gone=gone), tempfile.TemporaryDirectory() as folder:
                script = Path(folder) / "make_features.py"
                script.write_text("".join(f"{name} = None\n" for name in names if name != gone))
                with self.assertRaises(SystemExit) as raised:
                    stages.run_reference(script)
            self.assertIn(f"make_features.py no longer defines {gone}", str(raised.exception))


class LayoutTests(unittest.TestCase):
    def test_stages_tile_the_work_without_a_gap_or_an_overlap(self):
        for total in (0, 1, 7, 86, 499, 500, 1000, 1001, 90000):
            for count in (1, 2, 3, 20):
                for minimum in (1, 10, 500):
                    ranges = [stages.stage_range(total, count, minimum, i) for i in range(count)]
                    with self.subTest(total=total, count=count, minimum=minimum):
                        self.assertEqual(ranges[0][0], 0)
                        self.assertEqual(ranges[-1][1], total)
                        for (_, end), (start, _) in zip(ranges, ranges[1:]):
                            self.assertEqual(end, start)
                        working = [end - start for start, end in ranges if end > start]
                        if total >= minimum:
                            self.assertGreaterEqual(min(working), minimum)
                        self.assertLessEqual(len(working), max(1, total // minimum))

    def test_large_corpus_is_spread_evenly_and_a_small_one_uses_one_stage(self):
        self.assertEqual(
            [stages.stage_range(90000, 20, 500, i) for i in (0, 1, 19)],
            [(0, 4500), (4500, 9000), (85500, 90000)],
        )
        self.assertEqual(
            [stages.stage_range(86, 20, 500, i) for i in (0, 1, 19)],
            [(0, 86), (86, 86), (86, 86)],
        )

    def test_stages_together_augment_every_clip_in_the_order_of_one_run(self):
        plan = plan_of(train=7, validation=2, test=3)
        uncut = [
            (s["folder"], repetition, name)
            for s in plan["feature_sets"]
            for repetition in range(s["repetition"])
            for name in s["clips"]
        ]
        total = stages.total_size(plan)
        self.assertEqual(total, len(uncut))
        for count in (1, 2, 5, 19):
            staged = []
            for index in range(count):
                start, end = stages.stage_range(total, count, 1, index)
                for segment in stages.segments(plan, start, end):
                    staged += [
                        (segment["feature_set"]["folder"], segment["repetition"], name)
                        for name in segment["clips"]
                    ]
            self.assertEqual(staged, uncut, count)

    def test_expected_features_follow_the_passes(self):
        plan = plan_of(train=7, validation=2, test=3)
        self.assertEqual(stages.features_after(plan, 0), {"training": 0, "validation": 0, "testing": 0})
        self.assertEqual(stages.features_after(plan, 9), {"training": 27, "validation": 0, "testing": 0})
        self.assertEqual(stages.features_after(plan, 15), {"training": 42, "validation": 3, "testing": 0})
        self.assertEqual(
            stages.features_after(plan, stages.total_size(plan)),
            {"training": 42, "validation": 6, "testing": 3},
        )


class FakeClips:
    def __init__(self, **settings):
        self.clips = sorted(
            str(path) for path in Path(settings["input_directory"]).glob(settings["file_pattern"])
        )
        if not self.clips:
            # As the library, which opens the first file it finds.
            raise IndexError("list index out of range")
        self.split_clips = {}


def fake_recipe(written: list, labels: list | None = None):
    """A stand-in for what make_features.py defines: one array per slide of a clip."""

    def write_feature_mmap(*, clips, split, cfg, out_dir, source_label):
        written.append((split, cfg["repetition"], list(clips.split_clips[cfg["name"]])))
        if labels is not None:
            labels.append(source_label)
        arrays = [
            np.full(
                (2 + len(Path(path).name), 4),
                zlib.crc32(f"{Path(path).name}:{slide}".encode()) % 1000,
                dtype=np.float32,
            )
            for _ in range(cfg["repetition"])
            for path in clips.split_clips[cfg["name"]]
            for slide in range(cfg["slide_frames"])
        ]
        RaggedMmap.from_generator(
            # As make_features.py has it: out_dir must be a Path.
            out_dir=str(out_dir / "wakeword_mmap"),
            sample_generator=iter(arrays),
            batch_size=100,
            verbose=False,
        )

    return {
        "Clips": FakeClips,
        "augmenter": None,
        "split_cfg": FEATURE_SETS,
        "write_feature_mmap": write_feature_mmap,
    }


@unittest.skipIf(RaggedMmap is None, "needs NumPy and mmap_ninja (trainer environment)")
class StageTests(unittest.TestCase):
    def setUp(self):
        self.work = working_folder(self)
        self.plan = plan_of(train=23, validation=4, test=5)
        samples = self.work / "generated_samples"
        samples.mkdir()
        for feature_set in self.plan["feature_sets"]:
            for name in feature_set["clips"]:
                (samples / name).write_bytes(b"")
        (self.work / "plan.json").write_text(json.dumps(self.plan))
        self.written: list = []
        # read_plan holds a plan to the sets that are read in make_features.py.
        # The plans of this class have the sets of the stand-in recipe.
        settings_of = stages.read_reference
        self.enterContext(patch.object(
            stages, "read_reference",
            lambda feature_set="generated": (settings_of(feature_set=feature_set)[0], FEATURE_SETS),
        ))

    def stage(self, index: int, count: int, minimum: int = 1, out: str | None = None, previous=...,
              recipe: dict | None = None, plan: str = "plan.json", meanwhile=None):
        if previous is ...:
            previous = None if index == 0 else self.work / f"stage-{index - 1}"
        arguments = argparse.Namespace(
            plan=self.work / plan, index=index, count=count, previous=previous,
            out=self.work / (out or f"stage-{index}"), minimum_size=minimum,
        )

        def reference():
            # `meanwhile` is what happens in the working folder while
            # make_features.py is run.
            if meanwhile is not None:
                meanwhile()
            return recipe or fake_recipe(self.written)

        with patch.object(stages, "run_reference", reference), contextlib.redirect_stdout(io.StringIO()):
            stages.run_stage(arguments)
        return arguments.out

    def uncut(self) -> Path:
        """The folder make_features.py's loop leaves: one write per feature set."""
        out = self.work / "uncut"
        recipe = fake_recipe([])
        clips = FakeClips(**self.plan["clips"])
        clips.split_clips = {
            s["name"]: [str(Path("generated_samples") / name) for name in s["clips"]]
            for s in self.plan["feature_sets"]
        }
        for folder, cfg in FEATURE_SETS.items():
            (out / folder).mkdir(parents=True)
            recipe["write_feature_mmap"](
                clips=clips, split=folder, cfg=cfg, out_dir=out / folder, source_label="TTS"
            )
        return out

    def test_staged_folder_equals_the_folder_of_one_run(self):
        uncut = self.uncut()
        for count in (1, 2, 3, 7):
            with self.subTest(count=count):
                for index in range(count):
                    last = self.stage(index, count, out=f"of-{count}-{index}",
                                      previous=None if index == 0 else self.work / f"of-{count}-{index - 1}")
                self.assertTrue(same_tree(uncut, last))

    def test_each_stage_asks_only_for_its_own_clips_once(self):
        for index in range(3):
            self.stage(index, 3)
        self.assertTrue(all(repetition == 1 for _, repetition, _ in self.written))
        asked = [(folder, Path(path).name) for folder, _, paths in self.written for path in paths]
        expected = [
            (s["folder"], name)
            for s in self.plan["feature_sets"]
            for _ in range(s["repetition"])
            for name in s["clips"]
        ]
        self.assertEqual(asked, expected)

    def test_features_are_written_under_the_name_make_features_gives_the_set(self):
        for source, label in (("generated", "TTS"), ("boundary", "Wake endpoint negatives")):
            with self.subTest(source=source):
                plan = for_set(self.plan, source)
                if not Path(plan["clips"]["input_directory"]).exists():
                    shutil.copytree(self.work / "generated_samples", plan["clips"]["input_directory"])
                (self.work / "plan.json").write_text(json.dumps(plan))
                labels: list = []
                self.stage(0, 1, out=f"labelled-{source}", recipe=fake_recipe([], labels))
                self.assertEqual(set(labels), {label})

    def test_stage_lists_the_clips_with_the_settings_of_the_plan(self):
        # The plan holds how make_features.py lists the clips of its set:
        # for the boundary set, for one, without removing silence. A stage
        # that listed them otherwise would augment other audio.
        self.plan = for_set(self.plan, "boundary")
        self.assertIs(self.plan["clips"]["remove_silence"], False)
        self.assertNotEqual(self.plan["clips"], stages.read_reference()[0])
        shutil.copytree(self.work / "generated_samples", self.plan["clips"]["input_directory"])
        (self.work / "plan.json").write_text(json.dumps(self.plan))
        listed = []

        class Recorded(FakeClips):
            def __init__(self, **settings):
                listed.append(settings)
                super().__init__(**settings)

        self.stage(0, 1, recipe={**fake_recipe(self.written), "Clips": Recorded})
        self.assertEqual(listed, [self.plan["clips"]])

    def test_plan_for_a_set_that_is_not_built_in_stages_is_refused(self):
        self.refused_plans(
            ((json.dumps({**self.plan, "source": "personal"}), "the feature set 'personal', which is not built in stages"),)
        )

    def test_file_that_is_not_a_plan_of_this_program_is_refused(self):
        # A plan of an earlier or a later form, a plan that lacks one of its
        # parts, one whose part is of another kind, and what is no plan.
        def without(key: str) -> dict:
            return {name: value for name, value in self.plan.items() if name != key}

        def with_set(**changes) -> dict:
            first, *others = self.plan["feature_sets"]
            return {**self.plan, "feature_sets": [{**first, **changes}, *others]}

        training, validation = (feature_set["clips"] for feature_set in self.plan["feature_sets"][:2])
        self.refused_plans(
            (json.dumps(content) if not isinstance(content, str) else content,
             "is not a plan as this feature_stages.py writes it")
            for content in (
                {**self.plan, "version": 3},
                {**self.plan, "version": 5},
                {**self.plan, "version": 4.0},
                {**self.plan, "version": "4"},
                *(without(key) for key in self.plan),
                {**self.plan, "speaker_metadata": None},
                {**self.plan, "speaker_metadata": [f"generated_samples/{SPEAKERS}"]},
                {**self.plan, "speaker_metadata": {f"generated_samples/{SPEAKERS}": 0}},
                {**self.plan, "speaker_metadata": {f"generated_samples/{SPEAKERS}": False}},
                # A clip that is named twice: in one set, and in two.
                with_set(clips=[*training, training[0]]),
                with_set(clips=[*training, validation[0]]),
                # Brackets nested deeper than the JSON reader follows.
                "[" * 100000,
                {**self.plan, "source": ["generated"]},
                {**self.plan, "reference": None},
                {**self.plan, "corpus": None},
                {**self.plan, "clips": "./generated_samples"},
                {**self.plan, "clips": {"file_pattern": "*.wav"}},
                {**self.plan, "clips": {"input_directory": "./generated_samples"}},
                {**self.plan, "clips": {**self.plan["clips"], "file_pattern": None}},
                {**self.plan, "feature_sets": {"training": self.plan["feature_sets"][0]}},
                {**self.plan, "feature_sets": ["training"]},
                with_set(clips="train-0.wav"),
                # No list, and all the same names of which none comes twice: a
                # text without a letter twice, and names with something to each.
                with_set(clips="clip"),
                with_set(clips={training[0]: None}),
                with_set(clips=[0, 1]),
                with_set(repetition="2"),
                with_set(repetition=True),
                with_set(slide_frames=None),
                with_set(folder=None),
                {**self.plan, "feature_sets": [
                    {key: value for key, value in self.plan["feature_sets"][0].items() if key != "name"},
                    *self.plan["feature_sets"][1:],
                ]},
                [self.plan],
                "the plan",
                "",
            )
        )

    def test_plan_that_holds_something_else_than_make_features_says_is_refused(self):
        # A plan that was written or changed by hand. Its settings would be
        # handed to the library and its folders created: those of the last
        # two plans outside --out, by a stage that has no work.
        outside = self.work / "outside"

        def with_set(**changes) -> dict:
            first, *others = self.plan["feature_sets"]
            return {**self.plan, "feature_sets": [{**first, **changes}, *others]}

        def without_work(folder: str) -> dict:
            return {**self.plan, "corpus": digest_of({}), "feature_sets": [
                {**feature_set, "clips": [], **({} if n else {"folder": folder})}
                for n, feature_set in enumerate(self.plan["feature_sets"])
            ]}

        clips, sets, metadata = self.plan["clips"], self.plan["feature_sets"], self.plan["speaker_metadata"]
        self.refused_plans((
            *(
                (json.dumps({**self.plan, "clips": changed}), "lists its clips otherwise than make_features.py does")
                for changed in (
                    {**clips, "file_pattern": ""},
                    {**clips, "file_pattern": "/tmp/*.wav"},
                    {**clips, "input_directory": "generated_samples"},
                    {**clips, "remove_silence": not clips["remove_silence"]},
                    {**clips, "split_count": None},
                    {**clips, "extra": 1},
                    {key: clips[key] for key in ("input_directory", "file_pattern")},
                    stages.read_reference(feature_set="boundary")[0],
                )
            ),
            *(
                (json.dumps(changed), "was made for other feature sets than make_features.py builds")
                for changed in (
                    with_set(repetition=-1),
                    with_set(repetition=0),
                    with_set(slide_frames=0),
                    with_set(name="training"),
                    with_set(folder="train"),
                    with_set(extra=1),
                    {**self.plan, "feature_sets": []},
                    {**self.plan, "feature_sets": sets[::-1]},
                    {**self.plan, "feature_sets": sets[:2]},
                    # A set a second time, without clips: no clip is named twice.
                    {**self.plan, "feature_sets": [*sets, {**sets[0], "clips": []}]},
                    without_work(str(outside)),
                    without_work("../outside-by-a-relative-name"),
                )
            ),
            *(
                (
                    json.dumps({**self.plan, "speaker_metadata": changed}),
                    "holds the speaker metadata of other places than make_features.py looks in",
                )
                for changed in (
                    {},
                    {**metadata, f"boundary_negative_samples/{SPEAKERS}": None},
                    {f"./generated_samples/{SPEAKERS}": None},
                    {f"boundary_negative_samples/{SPEAKERS}": None},
                )
            ),
        ))
        self.assertFalse(outside.exists())
        self.assertFalse((self.work / "outside-by-a-relative-name").exists())
        # The plan of the boundary set holds two places, and that of the
        # generated speech one.
        self.refused_plans((
            (
                json.dumps({**for_set(self.plan, "boundary"), "speaker_metadata": metadata}),
                "holds the speaker metadata of other places than make_features.py looks in",
            ),
        ), built=True)

    def test_plan_read_from_another_make_features_is_refused(self):
        # The plan holds how that make_features.py lists and splits the
        # clips. A stage would list them so, and augment them as this one does.
        other = "0" * 64
        self.refused_plans((
            (
                json.dumps({**self.plan, "reference": other}),
                f"was read from another make_features.py (SHA-256 {other}) than the one "
                f"the stages build from now ({stages.REFERENCE_SHA256})",
            ),
        ))

    def test_plan_file_that_cannot_be_read_is_refused(self):
        (self.work / "a-folder.json").mkdir()
        self.stage(0, 2, minimum=500, out="whole")
        for plan, why in (("missing.json", "No such file or directory"), ("a-folder.json", "Is a directory")):
            for name, stage in (
                ("with work", lambda: self.stage(0, 1, out="refused", plan=plan)),
                ("without work", lambda: self.stage(
                    1, 2, minimum=500, out="refused", previous=self.work / "whole", plan=plan)),
            ):
                with self.subTest(plan=plan, stage=name):
                    with self.assertRaises(SystemExit) as raised:
                        stage()
                    self.assertEqual(str(raised.exception), f"❌ the plan {self.work / plan} cannot be read ({why})")
                    self.assertFalse((self.work / "refused").exists())

    def test_stage_that_adds_nothing_stops_where_make_features_is_another_file(self):
        # It builds nothing with make_features.py, and it is one of the
        # stages all the same: what the chain holds is known for that file.
        self.stage(0, 2, minimum=500, out="whole")
        changed = self.work / "make_features.py"
        changed.write_bytes(stages.REFERENCE.read_bytes() + b"\n")
        with patch.object(stages, "REFERENCE", changed), self.assertRaises(SystemExit) as raised:
            self.stage(1, 2, minimum=500, out="carried", previous=self.work / "whole")
        self.assertIn("make_features.py is not the file the stages were compared with", str(raised.exception))
        self.assertFalse((self.work / "carried").exists())

    def refused_plans(self, plans, built: bool = False):
        """Each plan stops a stage that has work and one that has none, and neither leaves a folder."""
        # With a minimum of 500 the first stage does all the work.
        if not built:
            self.stage(0, 2, minimum=500, out="whole")
        for content, refusal in plans:
            (self.work / "other.json").write_text(content)
            for name, stage in (
                ("with work", lambda: self.stage(0, 1, out="refused", plan="other.json")),
                ("without work", lambda: self.stage(
                    1, 2, minimum=500, out="refused", previous=self.work / "whole", plan="other.json")),
            ):
                with self.subTest(content=content[:60], stage=name):
                    with self.assertRaises(SystemExit) as raised:
                        stage()
                    self.assertIn(refusal, str(raised.exception))
                    self.assertFalse((self.work / "refused").exists())

    def test_stage_that_ends_leaves_a_record_of_its_plan_and_the_last_one_leaves_none(self):
        plan = hashlib.sha256((self.work / "plan.json").read_bytes()).hexdigest()
        total = stages.total_size(self.plan)
        for index in range(3):
            out = self.stage(index, 3)
            with self.subTest(index=index):
                if index == 2:
                    self.assertCountEqual(os.listdir(out), FEATURE_SETS)
                else:
                    # A stage has the folders of the sets it has reached.
                    self.assertLessEqual({stages.RECORD, "training"}, set(os.listdir(out)))
                    self.assertLessEqual(set(os.listdir(out)), {stages.RECORD, *FEATURE_SETS})
                    self.assertEqual(
                        json.loads((out / stages.RECORD).read_text()),
                        {"plan": plan, "done": stages.stage_range(total, 3, 1, index)[1]},
                    )

    def test_places_of_the_clips_are_taken_as_the_plan_has_them(self):
        # Which clip stands in which set is the plan's decision, and a stage
        # does not hold it to make_features.py: two clips that changed their
        # sets by hand are built where the plan now has them. The corpus is
        # the same, and so is its digest.
        changed = json.loads(json.dumps(self.plan))
        first, second = changed["feature_sets"][:2]
        first["clips"][0], second["clips"][0] = second["clips"][0], first["clips"][0]
        self.assertNotEqual(changed["feature_sets"], self.plan["feature_sets"])
        (self.work / "changed.json").write_text(json.dumps(changed))

        self.stage(0, 1, plan="changed.json")

        asked = {}
        for folder, _, paths in self.written:
            asked.setdefault(folder, [Path(path).name for path in paths])
        self.assertEqual(asked[first["folder"]], first["clips"])
        self.assertEqual(asked[second["folder"]], second["clips"])

    def test_folder_of_another_plan_is_not_continued(self):
        # The plans count the same features at the cut, so the features of
        # the folder do not tell them apart: one for the other feature set,
        # one whose corpus has another clip of the same name pattern, one
        # whose corpus has the same names and other bytes, one whose corpus
        # had speaker metadata, and the folder's own plan written out again
        # with other spacing. The record holds the digest of the plan file.
        first = self.stage(0, 2)
        calls = len(self.written)
        other_set = for_set(self.plan, "boundary")
        other_corpus = json.loads(json.dumps(self.plan))
        other_corpus["feature_sets"][0]["clips"][0] = "another.wav"
        (self.work / "generated_samples" / "another.wav").write_bytes(b"")
        other_bytes = {
            **self.plan,
            "corpus": digest_of({name: b"other" for s in self.plan["feature_sets"] for name in s["clips"]}),
        }
        other_metadata = {
            **self.plan, "speaker_metadata": {f"generated_samples/{SPEAKERS}": hashlib.sha256(b"").hexdigest()},
        }
        for name, content in (
            ("other set", json.dumps(other_set)),
            ("other corpus", json.dumps(other_corpus)),
            ("other bytes", json.dumps(other_bytes)),
            ("other speaker metadata", json.dumps(other_metadata)),
            ("written out again", json.dumps(self.plan, indent=2)),
        ):
            (self.work / "other.json").write_text(content)
            with self.subTest(plan=name):
                with self.assertRaises(SystemExit) as raised:
                    self.stage(1, 2, out="mixed", previous=first, plan="other.json")
                self.assertEqual(
                    str(raised.exception),
                    f"❌ {first} was built from another plan than this stage is given: its record names a plan "
                    "file of other bytes. That is the plan of the other feature set, of another corpus, of the "
                    "same corpus listed in another order or with other speaker metadata, or of another "
                    "make_features.py; or the same plan in other bytes: written out again with other spacing, "
                    "or in the plan format of another feature_stages.py. A stage continues only the stages of "
                    "its own plan file.",
                )
                self.assertFalse((self.work / "mixed").exists())
        self.assertEqual(len(self.written), calls)
        # The plan it was built from continues it, from the corpus of that plan.
        (self.work / "generated_samples" / "another.wav").unlink()
        self.stage(1, 2, out="whole", previous=first)
        # So does a file of the same bytes under another name: a copy, as a
        # plan is that was made again where nothing had changed.
        shutil.copyfile(self.work / "plan.json", self.work / "copy.json")
        self.stage(1, 2, out="from a copy", previous=first, plan="copy.json")

    def test_folder_without_a_record_is_not_continued(self):
        # The folder of a last stage, which is the finished feature set, and
        # the folder of a stage whose record was taken away.
        whole = self.stage(0, 1, out="whole")
        first = self.stage(0, 2)
        (first / stages.RECORD).unlink()
        for previous in (whole, first):
            with self.subTest(previous=previous.name):
                with self.assertRaises(SystemExit) as raised:
                    self.stage(1, 2, minimum=500 if previous == whole else 1, out="after", previous=previous)
                self.assertIn(f"{previous} holds no .stage.json", str(raised.exception))
                self.assertFalse((self.work / "after").exists())

    def test_record_that_no_stage_wrote_is_refused(self):
        first = self.stage(0, 2)
        written = json.loads((first / stages.RECORD).read_text())
        for content in (
            "", "ended", "[]", '"ended"', "{}",
            json.dumps({"plan": written["plan"]}),
            json.dumps({"done": written["done"]}),
            # The right values, each as another kind of value.
            json.dumps({**written, "done": str(written["done"])}),
            json.dumps({**written, "done": float(written["done"])}),
            json.dumps({**written, "done": True}),
            json.dumps({**written, "plan": [written["plan"]]}),
            json.dumps({**written, "plan": None}),
        ):
            (first / stages.RECORD).write_text(content)
            with self.subTest(content=content):
                with self.assertRaises(SystemExit) as raised:
                    self.stage(1, 2)
                self.assertIn(
                    f"{first / stages.RECORD} is not the record a stage leaves when it ends", str(raised.exception)
                )
                self.assertFalse((self.work / "stage-1").exists())

    def test_record_that_cannot_be_read_is_refused(self):
        first = self.stage(0, 2)
        (first / stages.RECORD).unlink()
        (first / stages.RECORD).mkdir()
        with self.assertRaises(SystemExit) as raised:
            self.stage(1, 2)
        self.assertIn(f"{first / stages.RECORD} cannot be read (Is a directory)", str(raised.exception))
        self.assertFalse((self.work / "stage-1").exists())

    def test_stage_that_stops_in_its_work_leaves_no_record(self):
        # Its folder stays, with what it took over and without the record of
        # the stage before: the stage after it would read that record as its own.
        recipe = fake_recipe(self.written)

        def full(**arguments):
            raise OSError(errno.ENOSPC, os.strerror(errno.ENOSPC))

        self.stage(0, 3)
        with self.assertRaises(OSError):
            self.stage(1, 3, recipe={**recipe, "write_feature_mmap": full})
        self.assertEqual(os.listdir(self.work / "stage-1"), ["training"])
        with self.assertRaises(SystemExit) as raised:
            self.stage(2, 3)
        self.assertIn(f"{self.work / 'stage-1'} holds no .stage.json", str(raised.exception))
        self.assertFalse((self.work / "stage-2").exists())

    def test_stage_that_adds_nothing_counts_what_it_took_over(self):
        # With a minimum of 500 the second stage has no work. It still is
        # the last one to look at the folder.
        take_over = stages.take_over

        def lossy(previous, out):
            take_over(previous, out)
            shutil.rmtree(out / "validation")

        self.stage(0, 2, minimum=500)
        with patch.object(stages, "take_over", lossy), self.assertRaises(SystemExit) as raised:
            self.stage(1, 2, minimum=500)
        self.assertIn("this stage: validation holds 0 features, 12 expected", str(raised.exception))

    def test_stage_command_reads_its_options(self):
        # Through the command line, where a stage adds 500 clip passes at
        # least unless --minimum-size says otherwise: this plan has 55.
        def command(*arguments: str) -> str:
            with patch.object(sys, "argv", ["feature_stages.py", "stage", "--plan", "plan.json", *arguments]), \
                    patch.object(stages, "run_reference", lambda: fake_recipe(self.written)), \
                    contextlib.redirect_stdout(io.StringIO()) as printed:
                stages.main()
            return printed.getvalue()

        self.assertIn(
            "Stage 1 of 2: clip passes 0 to 55 of 55", command("--index", "0", "--count", "2", "--out", "whole")
        )
        self.assertIn(
            "Stage 2 of 2: clip passes 55 to 55 of 55",
            command("--index", "1", "--count", "2", "--previous", "whole", "--out", "carried"),
        )
        self.assertTrue(same_tree(self.uncut(), self.work / "carried"))
        self.assertIn(
            "Stage 1 of 2: clip passes 0 to 27 of 55",
            command("--index", "0", "--count", "2", "--minimum-size", "1", "--out", "half"),
        )

    def test_stage_keeps_the_folder_before_it_untouched(self):
        first = self.stage(0, 2)
        before = {path: path.read_bytes() for path in first.rglob("*") if path.is_file()}
        self.stage(1, 2)
        self.assertEqual(before, {path: path.read_bytes() for path in before})

    def test_stage_takes_over_a_folder_that_cannot_be_written_to(self):
        # A finished stage in /nix/store: files 0444, folders 0555.
        first = self.stage(0, 2)
        set_modes(first, folders=0o555, files=0o444)
        self.addCleanup(set_modes, first, folders=0o755, files=0o644)
        last = self.stage(1, 2)
        self.assertTrue(same_tree(self.uncut(), last))

    def test_folder_that_cannot_be_cloned_is_copied_and_each_stage_says_so_once(self):
        uncut = self.uncut()
        notes = []
        with patch.object(stages, "cloner", lambda: lambda source, destination: "clonefile: no clones today"):
            for index in range(3):
                with contextlib.redirect_stderr(io.StringIO()) as stderr:
                    last = self.stage(index, 3)
                notes.append(stderr.getvalue())
        self.assertTrue(same_tree(uncut, last))
        # The first stage takes no folder over.
        self.assertEqual(notes[0], "")
        for note in notes[1:]:
            self.assertEqual(note.count("\n"), 1, note)
            self.assertIn("clones are not available here (clonefile: no clones today)", note)
            self.assertIn("room for every stage's folder", note)

    def test_folder_that_is_cloned_is_taken_over_without_a_note(self):
        if not self.volume_makes_clones():
            self.skipTest("the temporary folder is on a volume that makes no clones")
        with contextlib.redirect_stderr(io.StringIO()) as stderr:
            for index in range(2):
                self.stage(index, 2)
        self.assertEqual(stderr.getvalue(), "")

    def test_features_in_progress_are_kept_inside_the_stage_folder(self):
        # Nix discards the folder of a stage that did not end and leaves its
        # working folder, so at any moment all a stage has written must be
        # inside the stage's folder.
        recipe = fake_recipe(self.written)
        write = recipe["write_feature_mmap"]
        seen = []

        def watched(**arguments):
            write(**arguments)
            seen.append((arguments["out_dir"], arguments["split"], os.listdir(self.work)))

        recipe["write_feature_mmap"] = watched
        expected = os.listdir(self.work)
        for index in range(2):
            seen.clear()
            out = self.stage(index, 2, recipe=recipe)
            expected.append(out.name)
            self.assertTrue(seen)
            for scratch, folder, working_folder_then in seen:
                self.assertEqual(scratch.parent, out)
                self.assertTrue(scratch.name.startswith(f".{folder}-"), scratch.name)
                self.assertCountEqual(working_folder_then, expected)
            # A stage that ended has removed them.
            self.assertLessEqual(set(os.listdir(out)), {*FEATURE_SETS, stages.RECORD})

    def test_finished_stage_holds_the_feature_sets_and_nothing_else(self):
        # With a minimum of 500 the first stage does all the work, and the
        # other two only take its folder over. Each that another stage
        # follows holds its record besides.
        for index in range(3):
            out = self.stage(index, 3, minimum=500)
            with self.subTest(index=index):
                self.assertCountEqual(os.listdir(out), [*FEATURE_SETS, *([] if index == 2 else [stages.RECORD])])

    def plan_folder(self) -> Path:
        """The plan as nix/generated-features.nix builds it: a folder that
        holds plan.json and `corpus`, a link to the clips."""
        folder = self.work / "plan"
        folder.mkdir()
        shutil.copyfile(self.work / "plan.json", folder / "plan.json")
        (folder / "corpus").symlink_to(self.work / "generated_samples")
        return folder

    @staticmethod
    def entries(folder: Path) -> list[tuple[str, str]]:
        """Every entry below `folder`, and what it is. same_tree() compares
        the files, and a link to a folder is not among them. Here it is
        listed, as a link, and what it leads to is not."""
        return sorted(
            (str(Path(parent, name).relative_to(folder)), "link" if Path(parent, name).is_symlink() else kind)
            for parent, folders, files in os.walk(folder)
            for kind, names in (("folder", folders), ("file", files))
            for name in names
        )

    def volume_makes_clones(self) -> bool:
        """Whether the volume of the temporary folder makes clones. This is
        asked of clonefile itself and not of the tool: its cloner is what
        the tests look at, and a cloner that refuses every file would pass
        for a volume that makes no clones."""
        probe = self.work / "probe-of-the-volume"
        probe.write_bytes(b"probe")
        try:
            made = ctypes.CDLL(None, use_errno=True).clonefile(
                os.fsencode(probe), os.fsencode(probe.with_name("clone-of-the-probe")), 0) == 0
        except (AttributeError, OSError):
            made = False
        for file in (probe, probe.with_name("clone-of-the-probe")):
            file.unlink(missing_ok=True)
        return made

    @staticmethod
    def contents(folder: Path) -> dict[str, bytes]:
        """The bytes of every file below `folder`, by its place there. What
        a link to a folder leads to is not read."""
        return {
            str(Path(parent, name).relative_to(folder)): Path(parent, name).read_bytes()
            for parent, _, files in os.walk(folder)
            for name in files
        }

    @staticmethod
    def first_block(file: Path) -> int:
        """Where the first byte of `file` lies on its device: fcntl
        F_LOG2PHYS_EXT (65), which fills struct log2phys with flags, a count
        of bytes and the place. The file is flushed first, this one alone,
        so that its bytes lie on the device. The answer is -1 for a byte
        that lies nowhere there, as in a hole. An empty file has no first
        byte, and the question fails for it."""
        with open(file, "rb") as stream:
            os.fsync(stream.fileno())
            return struct.unpack("=Iqq", fcntl.fcntl(stream.fileno(), 65, struct.pack("=Iqq", 0, 1, 0)))[2]

    def assert_cloned(self, taken: Path, before: Path) -> None:
        """Every file of `taken` that has the bytes of the same file in
        `before` is a clone of it: it shares that file's blocks, so its
        first byte lies at the same place on the device. A copy lies
        elsewhere and takes its own room, and no note would say so here.
        The record is left out: a stage does not take it over, and each
        that another one follows writes its own. A file the
        stage has added to has other bytes and is not compared, so whether
        it was cloned before the stage added to it is not looked at. Nor
        is an empty file compared, which has no first byte. Of a file that
        is compared only the first byte is asked for. A hard link is not
        told from a clone: it is the file before under a second name, and
        lies where that file lies.

        The files whose places were compared are counted, and a call that
        compared none fails: it would have shown nothing. A file that
        begins with a hole is not counted: it lies nowhere, and two such
        answers show nothing."""
        compared = 0
        for parent, _, files in os.walk(taken):
            for name in files:
                mine = Path(parent, name)
                theirs = before / mine.relative_to(taken)
                if mine == taken / stages.RECORD:
                    continue
                if theirs.is_file() and mine.stat().st_size and mine.read_bytes() == theirs.read_bytes():
                    place = self.first_block(mine)
                    self.assertEqual(place, self.first_block(theirs), mine)
                    if place != -1:
                        compared += 1
        self.assertTrue(compared, f"no file of {taken} was compared with the same file of {before}")

    # The two ways a stage takes over the folder before it; see taking_over().
    WAYS = ("cloned", "copied")

    @contextlib.contextmanager
    def taking_over(self, way: str, folders: int):
        """Run stages so that they take the folder before them over in one
        of the two ways. `folders` is how many of them take a folder over:
        every stage but a first one. The two tests that use this run one
        stage at a time in it, so what is looked at here is looked at for
        each stage by itself.

        "cloned" arranges nothing: the files are cloned where the volume of
        the temporary folder makes clones. What is looked at here is that
        no stage says that it copies: one that does fails the test. Where
        the bytes of a stage's files lie is not looked at here but by
        assert_cloned(), for the files the stage left as it took them: the
        tests call it after each stage that took a folder over. Where the
        volume makes no clones, the subtest is skipped before a stage
        runs: volume_makes_clones() asks clonefile itself for that, and
        not the tool. On such a volume the line "OK (skipped=N)" at the
        end of a run does not say that stages clone: the subtests of this
        way are among the N that were left out, and only the way "copied"
        was run. On a volume that makes clones this way skips nothing.

        "copied" refuses every clone, the way
        test_folder_that_cannot_be_cloned_is_copied_and_each_stage_says_so_once
        does. That is what a stage meets in a store on a volume that makes
        no clones, and with --out on another volume than the folder before
        it. A stage that copies says so once. What is looked at here is
        the notes: they are counted, one for each of the `folders`, so a
        stage that is run as copied has said once that it copies, and a
        first stage has not said it. Where the bytes of its files lie is
        not looked at. This way skips nothing.
        """
        if way == "cloned":
            if not self.volume_makes_clones():
                self.skipTest("the temporary folder is on a volume that makes no clones")
            with contextlib.redirect_stderr(io.StringIO()) as said:
                yield
            # Where clones are made, no stage says that it copies.
            self.assertNotIn("clones are not available here", said.getvalue())
            return
        with patch.object(stages, "cloner", lambda: lambda source, destination: "clonefile: no clones today"), \
                contextlib.redirect_stderr(io.StringIO()) as said:
            yield
        # Each stage that takes a folder over says once that it copies.
        self.assertEqual(said.getvalue().count("clones are not available here (clonefile: no clones today)"), folders)

    def test_folder_that_links_its_plan_is_continued_from_and_the_link_is_left_behind(self):
        # Nix gives every stage that another one follows .plan, a link to
        # the folder of its plan, once the program has ended
        # (nix/generated-features.nix says why). The next stage continues
        # from such a folder as from one without the link, and does not
        # take the link over: Nix gives each stage its own. That is so
        # whether the stage clones the folder or copies it.
        plan = self.plan_folder()
        first = self.stage(0, 3, plan="plan/plan.json")
        without = self.stage(1, 3, plan="plan/plan.json", out="without-the-link")
        (first / ".plan").symlink_to(plan)
        self.assertTrue((first / ".plan" / "corpus" / "train-0.wav").is_file())
        before = self.entries(first), self.contents(first)
        for way in self.WAYS:
            with self.subTest(way=way):
                with self.taking_over(way, 1):
                    second = self.stage(1, 3, plan="plan/plan.json", out=f"{way}-from-the-link")
                if way == "cloned":
                    self.assert_cloned(second, first)
                self.assertFalse(os.path.lexists(second / ".plan"))
                self.assertEqual(self.entries(second), self.entries(without))
                self.assertTrue(same_tree(second, without))
                # The folder it continued from has its link as before, the
                # entries it had, and in every file the bytes it had: the
                # stage left nothing there and changed no byte.
                self.assertEqual(os.readlink(first / ".plan"), str(plan))
                self.assertEqual((self.entries(first), self.contents(first)), before)

    def test_last_stage_after_folders_that_link_their_plan_holds_what_one_run_holds_and_nothing_else(self):
        # The chain as Nix builds it: every stage is given plan.json in the
        # plan's folder, and each that another one follows gets its link
        # (as `ln -s` makes it, which needs the name to be free). Before it
        # gets the link, such a stage holds what its program left: at its
        # top feature sets and its record and nothing else, and no link
        # anywhere below. Each chain is built in the two ways of
        # taking_over(): with every folder cloned, where the volume makes
        # clones, and with every folder copied. Every stage runs in a
        # taking_over() of its own: one that copies has to say its one
        # note, and one that clones must not say it, and the files it left
        # as it took them have to share their blocks with the folder
        # before it, which assert_cloned() looks at. The chains, by the
        # number of their stages and the minimum of a stage:
        #   2, 1    the last stage follows the first one directly.
        #   3, 1    a stage that another one follows continues from the
        #           first, and the last stage from it.
        #   3, 500  with a minimum of 500 the first stage does all the
        #           work, and the others only take a folder over.
        #   2, 500  the two together: the last stage follows the first one
        #           directly and only takes its folder over.
        #   4, 1    a stage that another one follows continues from a stage
        #           that has itself continued from one, which takes four
        #           stages, and the last stage continues from that one.
        #   4, 20   two stages do the work, and the two after them only take
        #           a folder over: one that another stage follows, and the last.
        # No chain has five stages or more: what a stage does only in a
        # chain that long is not run here.
        plan = self.plan_folder()
        uncut = self.uncut()
        for way in self.WAYS:
            for count, minimum in ((2, 1), (3, 1), (3, 500), (2, 500), (4, 1), (4, 20)):
                with self.subTest(way=way, count=count, minimum=minimum):
                    for index in range(count):
                        # Each stage for itself: the first takes no folder over.
                        with self.taking_over(way, 0 if index == 0 else 1):
                            last = self.stage(
                                index, count, minimum=minimum, plan="plan/plan.json",
                                out=f"{way}-of-{count}-{minimum}-{index}",
                                previous=None if index == 0 else self.work / f"{way}-of-{count}-{minimum}-{index - 1}",
                            )
                        if way == "cloned" and index:
                            self.assert_cloned(last, self.work / f"{way}-of-{count}-{minimum}-{index - 1}")
                        if index < count - 1:
                            # What the program left, before Nix adds its link.
                            self.assertLessEqual(set(os.listdir(last)), {*FEATURE_SETS, stages.RECORD})
                            self.assertNotIn("link", [kind for _, kind in self.entries(last)])
                            (last / ".plan").symlink_to(plan)
                    self.assertTrue(same_tree(uncut, last))
                    # Besides the files: the same folders, and no link.
                    self.assertEqual(self.entries(last), self.entries(uncut))
                    self.assertNotIn("link", [kind for _, kind in self.entries(last)])

    def test_folder_that_exists_is_refused(self):
        self.stage(0, 2)
        left = self.work / "left" / ".training-0a1b2c3d"
        left.mkdir(parents=True)
        for index in (0, 1):
            with self.subTest(index=index):
                with self.assertRaises(SystemExit) as raised:
                    self.stage(index, 2, out="left")
                self.assertIn("exists already", str(raised.exception))
        self.assertEqual(os.listdir(left.parent), [left.name])

    def test_folder_of_a_stage_that_did_not_end_is_not_continued(self):
        # Whichever feature set the stage before was working on when it stopped.
        first = self.stage(0, 2)
        for folder in FEATURE_SETS:
            left = first / f".{folder}-9z8y7x6w"
            left.mkdir()
            with self.subTest(folder=folder):
                with self.assertRaises(SystemExit) as raised:
                    self.stage(1, 2)
                self.assertIn(left.name, str(raised.exception))
                self.assertIn("interrupted", str(raised.exception))
                self.assertFalse((self.work / "stage-1").exists())
            left.rmdir()

    def test_small_corpus_is_built_by_the_first_stage_and_carried_on(self):
        first = self.stage(0, 3, minimum=500)
        calls = len(self.written)
        self.stage(1, 3, minimum=500)
        last = self.stage(2, 3, minimum=500)
        self.assertEqual(len(self.written), calls)
        self.assertTrue(same_tree(self.uncut(), last))
        # The first stage's folder holds the same features, and its record.
        (first / stages.RECORD).unlink()
        self.assertTrue(same_tree(first, last))

    def test_set_without_clips_still_gets_its_folder(self):
        self.plan = plan_of(train=3, validation=0, test=1)
        (self.work / "plan.json").write_text(json.dumps(self.plan))
        for path in (self.work / "generated_samples").iterdir():
            path.unlink()
        for feature_set in self.plan["feature_sets"]:
            for name in feature_set["clips"]:
                (self.work / "generated_samples" / name).write_bytes(b"")
        last = self.stage(0, 1)
        self.assertEqual(os.listdir(last / "validation" / "wakeword_mmap"), [])
        self.assertTrue(same_tree(self.uncut(), last))

    def test_previous_folder_that_ends_elsewhere_is_refused(self):
        first = self.stage(0, 3)
        with self.assertRaises(SystemExit) as raised:
            self.stage(2, 3, previous=first)
        self.assertIn(
            f"{first} ends after 18 clip passes, and this stage starts at 36", str(raised.exception)
        )
        self.assertFalse((self.work / "stage-2").exists())

    def test_previous_folder_that_holds_other_features_than_its_record_says_is_refused(self):
        # The record is right for the stage that follows, and the folder
        # holds the features of fewer clip passes. Nothing is taken over.
        first = self.stage(0, 3)
        record = json.loads((first / stages.RECORD).read_text())
        (first / stages.RECORD).write_text(json.dumps({**record, "done": 36}))
        with self.assertRaises(SystemExit) as raised:
            self.stage(2, 3, previous=first)
        self.assertIn(
            "the stage before this one: training holds 54 features, 108 expected", str(raised.exception)
        )
        self.assertFalse((self.work / "stage-2").exists())

    def test_plan_of_another_corpus_is_refused(self):
        # A clip more. As many clips, one of them under another name, so that
        # only the names tell. A folder without a clip, and no folder: the
        # library fails there, and is not asked. Each is refused before the
        # stage's folder is created.
        samples = self.work / "generated_samples"
        total = sum(len(feature_set["clips"]) for feature_set in self.plan["feature_sets"])

        def one_more():
            (samples / "stray.wav").write_bytes(b"")

        def as_many_under_other_names():
            (samples / "stray.wav").unlink()
            os.rename(samples / "train-0.wav", samples / "renamed.wav")

        def no_clip():
            for clip in samples.glob("*.wav"):
                clip.unlink()
            (samples / "notes.txt").write_text("no clip")

        for change, lacking, unnamed in (
            (one_more, 0, 1),
            (as_many_under_other_names, 1, 1),
            (no_clip, total, 0),
            (lambda: shutil.rmtree(samples), total, 0),
        ):
            change()
            with self.subTest(corpus=change.__name__):
                with self.assertRaises(SystemExit) as raised:
                    self.stage(0, 1)
                self.assertEqual(
                    str(raised.exception),
                    f"❌ ./generated_samples does not hold the clips the plan names (of the plan's {total} clips, "
                    f"missing there or not usable: {lacking}; usable there and not in the plan: {unnamed}). "
                    "The plan was made from another corpus.",
                )
                self.assertFalse((self.work / "stage-0").exists())

    def test_stage_is_refused_where_the_speaker_metadata_is_not_what_the_plan_found(self):
        # make_features.py divides the clips by the file, and narrows the
        # pitch shift where generated_samples has one. So a stage builds only
        # where the file is as it was for the plan: there or not, and with
        # the same bytes.
        name = f"generated_samples/{SPEAKERS}"
        metadata = self.work / name
        with_file = {**self.plan, "speaker_metadata": {name: hashlib.sha256(b"one\n").hexdigest()}}
        (self.work / "with-file.json").write_text(json.dumps(with_file))
        for plan, content, change in (
            ("plan.json", b"", "is there, and was not when the plan was made"),
            ("plan.json", b"one\n", "is there, and was not when the plan was made"),
            ("with-file.json", None, "is gone, and was there when the plan was made"),
            ("with-file.json", b"two\n", "has other bytes than when the plan was made"),
            ("with-file.json", b"", "has other bytes than when the plan was made"),
            # The bytes as they are: another end of line is another file.
            ("with-file.json", b"one\r\n", "has other bytes than when the plan was made"),
        ):
            if content is None:
                metadata.unlink()
            else:
                metadata.write_bytes(content)
            with self.subTest(plan=plan, content=content):
                with self.assertRaises(SystemExit) as raised:
                    self.stage(0, 1, plan=plan)
                self.assertEqual(str(raised.exception), f"❌ the speaker metadata {name} {change}. {SPEAKERS_MATTER}")
                self.assertFalse((self.work / "stage-0").exists())
        self.assertEqual(self.written, [])
        # As the plan found it, a stage builds: with the file and without.
        metadata.write_bytes(b"one\n")
        self.stage(0, 1, out="with-file", plan="with-file.json")
        metadata.unlink()
        self.stage(0, 1, out="without-file")
        self.assertTrue(same_tree(self.work / "with-file", self.work / "without-file"))

    def test_stage_is_refused_where_the_speaker_metadata_changes_while_make_features_is_run(self):
        # make_features.py looks for the file itself when it is run, at a
        # moment of its own. A stage that looked only before that run would
        # build where the file came or went after its look, and one that
        # looked only after it where the file came or went before. Either
        # way make_features.py may have found the file otherwise than the
        # plan did, and have run with another pitch range than the plan
        # stands for. So what the stage finds before the run and what it
        # finds after it are both held to the plan. Each case builds into a
        # folder of its own: one that built by mistake does not fail the
        # cases after it.
        name = f"generated_samples/{SPEAKERS}"
        metadata = self.work / name
        with_file = {**self.plan, "speaker_metadata": {name: hashlib.sha256(b"one\n").hexdigest()}}
        (self.work / "with-file.json").write_text(json.dumps(with_file))

        def put(content: bytes | None) -> None:
            if content is None:
                metadata.unlink(missing_ok=True)
            else:
                metadata.write_bytes(content)

        for case, (plan, before, after, change) in enumerate((
            # As the plan found it before the run, and not after it.
            ("plan.json", None, b"", "is there, and was not when the plan was made"),
            ("with-file.json", b"one\n", None, "is gone, and was there when the plan was made"),
            ("with-file.json", b"one\n", b"two\n", "has other bytes than when the plan was made"),
            # Not as the plan found it before the run, and so after it.
            ("plan.json", b"", None, "is there, and was not when the plan was made"),
            ("with-file.json", None, b"one\n", "is gone, and was there when the plan was made"),
            ("with-file.json", b"two\n", b"one\n", "has other bytes than when the plan was made"),
        )):
            put(before)
            runs = []

            def meanwhile():
                runs.append(metadata.read_bytes() if metadata.is_file() else None)
                put(after)

            with self.subTest(plan=plan, before=before, after=after):
                with self.assertRaises(SystemExit) as raised:
                    self.stage(0, 1, out=f"case-{case}", plan=plan, meanwhile=meanwhile)
                self.assertEqual(str(raised.exception), f"❌ the speaker metadata {name} {change}. {SPEAKERS_MATTER}")
                # make_features.py was run once, and the file changed then.
                self.assertEqual(runs, [before])
                self.assertFalse((self.work / f"case-{case}").exists())
        self.assertEqual(self.written, [])

    def test_stage_of_the_boundary_set_holds_the_speaker_metadata_of_both_folders(self):
        # In the folder of its clips the file divides them into the sets,
        # and in generated_samples it narrows the pitch shift of this set too.
        # For this set the two are two files, and the stage holds each of
        # them to its own entry of the plan, at both of its looks: the plan
        # with files holds other bytes for the one than for the other. So
        # each file is tried in every way it can differ from what the plan
        # holds: there where the plan holds none, and gone or with other
        # bytes where the plan holds one. And each of these in three ways:
        # differing before the stage
        # and after it; as the plan holds it before the stage, and changed
        # while make_features.py is run, which only the look after the run
        # finds; and differing before the stage, and made as the plan holds
        # it while make_features.py is run, which only the look before the
        # run finds. The file of the other folder is as the plan holds it
        # all the while. Each case is given a folder of its own to build
        # into, and none of them is made.
        shutil.copytree(self.work / "generated_samples", self.work / "boundary_negative_samples")
        folders = ("generated_samples", "boundary_negative_samples")
        without = for_set(self.plan, "boundary")
        self.assertEqual(sorted(without["speaker_metadata"]), sorted(f"{folder}/{SPEAKERS}" for folder in folders))
        contents = {"generated_samples": b"one\n", "boundary_negative_samples": b"three\n"}
        with_files = {
            **without,
            "speaker_metadata": {
                f"{folder}/{SPEAKERS}": hashlib.sha256(contents[folder]).hexdigest() for folder in folders
            },
        }
        (self.work / "plan.json").write_text(json.dumps(without))
        (self.work / "with-files.json").write_text(json.dumps(with_files))

        def put(folder: str, content: bytes | None) -> None:
            if content is None:
                (self.work / folder / SPEAKERS).unlink(missing_ok=True)
            else:
                (self.work / folder / SPEAKERS).write_bytes(content)

        case = 0
        for folder in folders:
            (other,) = (name for name in folders if name != folder)
            metadata = self.work / folder / SPEAKERS
            for plan, with_file, differing, change in (
                ("plan.json", False, b"", "is there, and was not when the plan was made"),
                ("with-files.json", True, None, "is gone, and was there when the plan was made"),
                ("with-files.json", True, b"two\n", "has other bytes than when the plan was made"),
            ):
                held = contents[folder] if with_file else None
                for before, after in ((True, True), (False, True), (True, False)):
                    case += 1
                    runs = []

                    def meanwhile():
                        runs.append(metadata.read_bytes() if metadata.is_file() else None)
                        put(folder, differing if after else held)

                    put(other, contents[other] if with_file else None)
                    put(folder, differing if before else held)
                    with self.subTest(folder=folder, plan=plan, differing=differing, before=before, after=after):
                        with self.assertRaises(SystemExit) as raised:
                            self.stage(0, 1, out=f"case-{case}", plan=plan, meanwhile=meanwhile)
                        self.assertEqual(
                            str(raised.exception),
                            f"❌ the speaker metadata {folder}/{SPEAKERS} {change}. {SPEAKERS_MATTER}",
                        )
                        # make_features.py was run once, and found the file
                        # as the case has it before the run.
                        self.assertEqual(runs, [differing if before else held])
                        self.assertFalse((self.work / f"case-{case}").exists())
        self.assertEqual(case, 18)
        self.assertEqual(self.written, [])
        # As a plan found the two files, a stage builds: without them, and
        # with both.
        for folder in folders:
            put(folder, None)
        self.stage(0, 1, out="without-files")
        for folder in folders:
            put(folder, contents[folder])
        self.stage(0, 1, out="with-files", plan="with-files.json")
        self.assertTrue(same_tree(self.work / "without-files", self.work / "with-files"))

        # In all of the above the file of the other folder is as the plan
        # holds it, a plan holds a file for both folders or for neither, a
        # file that came is empty, other bytes are always the same ones, and
        # the stage is the first of its build. What follows leaves each of
        # these in turn.
        came = "is there, and was not when the plan was made"
        gone = "is gone, and was there when the plan was made"
        other_bytes = "has other bytes than when the plan was made"
        generated, boundary = folders

        def refused(out: str, plan: str, named: str, change: str, index: int = 0, count: int = 1, **more) -> None:
            """A stage of `plan` is refused for the file in `named`, and writes nothing."""
            written = list(self.written)
            with self.assertRaises(SystemExit) as raised:
                self.stage(index, count, out=out, plan=plan, **more)
            self.assertEqual(
                str(raised.exception), f"❌ the speaker metadata {named}/{SPEAKERS} {change}. {SPEAKERS_MATTER}"
            )
            self.assertFalse((self.work / out).exists())
            self.assertEqual(self.written, written)

        # Plans that hold a file for one of the folders alone.
        for folder in folders:
            file = f"{folder}/{SPEAKERS}"
            only = {**without["speaker_metadata"], file: with_files["speaker_metadata"][file]}
            (self.work / f"only-{folder}.json").write_text(json.dumps({**without, "speaker_metadata": only}))
        # A file that has the bytes the plan holds, and stands in the other
        # folder: a plan holds each file for its own folder. And both files
        # differing at once: the file that is named is the first of the two
        # in the order of their names.
        for number, (plan, found, named, change) in enumerate((
            ("with-files.json", {generated: contents[boundary], boundary: contents[generated]}, boundary, other_bytes),
            (f"only-{boundary}.json", {generated: contents[boundary], boundary: None}, boundary, gone),
            (f"only-{generated}.json", {generated: None, boundary: contents[generated]}, boundary, came),
            (f"only-{boundary}.json", {generated: None, boundary: None}, boundary, gone),
            (f"only-{generated}.json", {generated: None, boundary: None}, generated, gone),
            ("plan.json", {generated: b"", boundary: b""}, boundary, came),
            ("with-files.json", {generated: None, boundary: None}, boundary, gone),
            ("with-files.json", {generated: b"two\n", boundary: b"two\n"}, boundary, other_bytes),
        )):
            for folder in folders:
                put(folder, found[folder])
            with self.subTest(plan=plan, found=found):
                refused(f"both-{number}", plan, named, change)
        # As such a plan found the files, a stage builds.
        for folder in folders:
            (other,) = (name for name in folders if name != folder)
            put(folder, contents[folder])
            put(other, None)
            self.stage(0, 1, out=f"only-{folder}", plan=f"only-{folder}.json")
            self.assertTrue(same_tree(self.work / "without-files", self.work / f"only-{folder}"))

        # Other contents than above, and a file that differs at the two looks
        # in two ways: what is said is what the look before the run found.
        for folder in folders:
            (other,) = (name for name in folders if name != folder)
            for number, (plan, with_file, first, second, change) in enumerate((
                ("plan.json", False, b"lines\n", b"lines\n", came),
                ("plan.json", False, b"", b"lines\n", came),
                ("with-files.json", True, b"", b"", other_bytes),
                ("with-files.json", True, b"two\n", b"four\n", other_bytes),
                ("with-files.json", True, b"two\n", None, other_bytes),
                ("with-files.json", True, None, b"two\n", gone),
            )):
                put(other, contents[other] if with_file else None)
                put(folder, first)
                with self.subTest(folder=folder, plan=plan, first=first, second=second):
                    refused(f"looks-{folder}-{number}", plan, folder, change, meanwhile=lambda: put(folder, second))

        # A stage that continues another holds the files to the plan as the
        # first stage does: a build that is taken up again later is where
        # such a file is most likely to have changed.
        for folder in folders:
            put(folder, None)
        first_of_two = self.stage(0, 2, out="first-of-two")
        for folder in folders:
            put(folder, b"")
            with self.subTest(continued=folder):
                refused(f"second-of-two-{folder}", "plan.json", folder, came, index=1, count=2, previous=first_of_two)
            put(folder, None)
        self.stage(1, 2, out="second-of-two", previous=first_of_two)
        self.assertTrue(same_tree(self.work / "without-files", self.work / "second-of-two"))

    def test_clip_that_the_library_cannot_read_is_refused_in_a_sentence(self):
        # The library has no sentence of its own for it, and a stage would
        # end in its traceback: a clip that cannot be opened or sized, with
        # and without its name in the error, and a first clip that is no WAV.
        def failing(error: Exception) -> dict:
            class Failing(FakeClips):
                def __init__(self, **settings):
                    raise error

            return {**fake_recipe(self.written), "Clips": Failing}

        clip = "generated_samples/train-0.wav"
        first = next(Path("./generated_samples").glob("*.wav"))
        no_wav = f"the clip {first}, which the library opens as the first of its folder, is not a WAV file it can read"
        for error, said in (
            (PermissionError(errno.EACCES, os.strerror(errno.EACCES), clip),
             f"the clip {clip} cannot be read (Permission denied)"),
            (OSError(errno.EIO, os.strerror(errno.EIO)),
             "a clip in ./generated_samples cannot be read ([Errno 5] Input/output error)"),
            (EOFError(), f"{no_wav} (EOFError())"),
            (wave.Error("file does not start with RIFF id"), f"{no_wav} (Error('file does not start with RIFF id'))"),
        ):
            with self.subTest(error=repr(error)):
                with self.assertRaises(SystemExit) as raised:
                    self.stage(0, 1, recipe=failing(error))
                self.assertEqual(str(raised.exception), f"❌ {said}")
                self.assertFalse((self.work / "stage-0").exists())
        self.assertEqual(self.written, [])

    def test_corpus_with_the_same_names_and_other_clips_is_refused(self):
        # Clips are named by their number, so a corpus that is generated
        # again has the names of the one before it. One clip with other
        # bytes of the same length is enough, and it need not be a clip
        # that this stage augments: the first stage has done train-0.wav.
        samples = self.work / "generated_samples"
        (samples / "train-0.wav").write_bytes(b"a")
        clips = {path.name: path.read_bytes() for path in samples.iterdir()}
        (self.work / "plan.json").write_text(json.dumps({**self.plan, "corpus": digest_of(clips)}))
        first = self.stage(0, 2)
        calls = len(self.written)
        (samples / "train-0.wav").write_bytes(b"b")
        with self.assertRaises(SystemExit) as raised:
            self.stage(1, 2, out="mixed", previous=first)
        self.assertEqual(
            str(raised.exception),
            "❌ the clips in ./generated_samples have the names the plan lists and are not the clips the plan "
            "was made from: their bytes give another SHA-256 than the plan holds. The plan was made from "
            "another corpus.",
        )
        self.assertFalse((self.work / "mixed").exists())
        self.assertEqual(len(self.written), calls)
        # With the clip it was planned from, the stage is built, and does
        # not ask for that clip.
        (samples / "train-0.wav").write_bytes(b"a")
        self.stage(1, 2, out="whole", previous=first)
        asked = {Path(path).name for _, _, paths in self.written[calls:] for path in paths}
        self.assertTrue(asked)
        self.assertNotIn("train-0.wav", asked)

    def test_reference_with_other_feature_sets_is_refused(self):
        # The plan holds the sets that are read in make_features.py's source.
        # These are the ones it has when it is run.
        changed = {**FEATURE_SETS, "training": {**FEATURE_SETS["training"], "repetition": 3}}
        with patch.object(stages, "run_reference", lambda: {**fake_recipe([]), "split_cfg": changed}), \
                contextlib.redirect_stdout(io.StringIO()), self.assertRaises(SystemExit) as raised:
            stages.run_stage(argparse.Namespace(
                plan=self.work / "plan.json", index=0, count=1, previous=None,
                out=self.work / "refused", minimum_size=1,
            ))
        self.assertEqual(
            str(raised.exception),
            "❌ make_features.py builds other feature sets when it is run than were read in its source for the "
            "plan; feature_stages.py has to follow it",
        )
        self.assertFalse((self.work / "refused").exists())

    def test_reference_with_the_same_feature_sets_in_another_order_is_refused(self):
        # A make_features.py that changed the order of its sets after the
        # plan was made: one run of it augments them in another order than
        # the stages would. Dicts are equal whatever the order of their keys.
        reordered = {folder: FEATURE_SETS[folder] for folder in ("validation", "training", "testing")}
        self.assertEqual(reordered, FEATURE_SETS)
        with self.assertRaises(SystemExit) as raised:
            self.stage(0, 1, recipe={**fake_recipe(self.written), "split_cfg": reordered})
        self.assertIn("make_features.py builds other feature sets when it is run", str(raised.exception))
        self.assertFalse((self.work / "stage-0").exists())

    def test_writer_that_yields_another_count_is_refused(self):
        recipe = fake_recipe([])
        write = recipe["write_feature_mmap"]

        def short(**arguments):
            arguments["cfg"] = {**arguments["cfg"], "slide_frames": arguments["cfg"]["slide_frames"] + 1}
            write(**arguments)

        with patch.object(stages, "run_reference", lambda: {**recipe, "write_feature_mmap": short}), \
                contextlib.redirect_stdout(io.StringIO()), self.assertRaises(SystemExit) as raised:
            stages.run_stage(argparse.Namespace(
                plan=self.work / "plan.json", index=0, count=1, previous=None,
                out=self.work / "refused", minimum_size=1,
            ))
        self.assertIn("per clip", str(raised.exception))
        # The features that were refused do not stay in the stage's folder.
        self.assertEqual(os.listdir(self.work / "refused"), [])

    def test_stage_whose_folder_holds_another_count_at_its_end_is_refused(self):
        # Every part has its count when it is written. Here mmap_ninja loses
        # an array while the stage extends the mmap it took over, and after
        # the last stage no other stage counts the folder.
        extend = RaggedMmap.extend

        def lossy(mmap, arrays):
            # Only where the stage appends. mmap_ninja extends the shapes of
            # the arrays through this method as well.
            extend(mmap, arrays[:-1] if mmap.out_dir.parent.name in FEATURE_SETS else arrays)

        self.stage(0, 2)
        with patch.object(RaggedMmap, "extend", lossy), self.assertRaises(SystemExit) as raised:
            self.stage(1, 2)
        self.assertIn("this stage: training holds 137 features, 138 expected", str(raised.exception))

    def test_stage_whose_folder_holds_too_many_features_in_a_later_set_is_refused(self):
        # The writer keeps to its count. Besides that it leaves one array
        # more in the validation set of the stage's folder.
        recipe = fake_recipe(self.written)
        write = recipe["write_feature_mmap"]

        def surplus(**arguments):
            write(**arguments)
            if arguments["split"] == "testing":
                validation = arguments["out_dir"].parent / "validation" / "wakeword_mmap"
                RaggedMmap(validation, mode="r+").extend([np.zeros((3, 4), dtype=np.float32)])

        self.stage(0, 2)
        with self.assertRaises(SystemExit) as raised:
            self.stage(1, 2, recipe={**recipe, "write_feature_mmap": surplus})
        self.assertIn("this stage: validation holds 13 features, 12 expected", str(raised.exception))

    def test_stage_whose_folder_holds_features_of_a_set_it_has_not_reached_is_refused(self):
        # The first of three stages ends inside the training set. Its writer
        # leaves an array in the testing set, where none is expected yet.
        recipe = fake_recipe(self.written)
        write = recipe["write_feature_mmap"]

        def early(**arguments):
            write(**arguments)
            stages.append_features(
                arguments["out_dir"].parent / "testing" / "wakeword_mmap", [np.zeros((1, 4), dtype=np.float32)]
            )

        with self.assertRaises(SystemExit) as raised:
            self.stage(0, 3, recipe={**recipe, "write_feature_mmap": early})
        self.assertIn("this stage: testing holds 1 features, 0 expected", str(raised.exception))
        # The count comes before the record: no stage continues this folder.
        self.assertCountEqual(os.listdir(self.work / "stage-0"), ["training", "testing"])
        with self.assertRaises(SystemExit) as raised:
            self.stage(1, 3)
        self.assertIn(f"{self.work / 'stage-0'} holds no .stage.json", str(raised.exception))

    def test_last_stage_that_ends_before_the_plan_does_is_refused(self):
        # For a plan of whole clip passes, which is all the plan command
        # writes, no --index, --count or --minimum-size ends the last stage
        # early. So the cut itself is replaced by one that stops a clip pass
        # before the end. The folder would hold all the stage was asked for,
        # and not all the plan; the stage does not start.
        total = stages.total_size(self.plan)
        with patch.object(stages, "stage_range", lambda *arguments: (0, total - 1)), \
                self.assertRaises(SystemExit) as raised:
            self.stage(0, 1)
        self.assertIn(f"the last stage ends at {total - 1} of {total} clip passes", str(raised.exception))
        self.assertFalse((self.work / "stage-0").exists())

    def test_arguments_that_do_not_describe_a_stage_are_refused(self):
        # Some of these are stopped further on as well, for another reason,
        # so the message is what tells that the argument itself was refused.
        for index, count, minimum, previous, refusal in (
            (3, 3, 1, self.work, "--index 3 is not a stage of 3"),
            (-1, 3, 1, None, "--index -1 is not a stage of 3"),
            (0, 3, 1, self.work, "takes --previous"),
            (1, 3, 1, None, "takes --previous"),
            (1, 3, 1, self.work / "missing", "is not a folder"),
            (0, 3, 0, None, "--minimum-size must be at least 1"),
            (0, 3, -1, None, "--minimum-size must be at least 1"),
        ):
            with self.subTest(index=index, minimum=minimum, previous=previous):
                with self.assertRaises(SystemExit) as raised:
                    self.stage(index, count, minimum=minimum, previous=previous)
                self.assertIn(refusal, str(raised.exception))

    def test_stage_after_the_last_one_is_refused(self):
        # The index is refused first. The folder before it is the finished
        # last stage, which has no record, so no stage would take it over.
        for index in range(2):
            self.stage(index, 2)
        with self.assertRaises(SystemExit) as raised:
            self.stage(2, 2)
        self.assertIn("--index 2 is not a stage of 2", str(raised.exception))
        self.assertFalse((self.work / "stage-2").exists())


class CorpusDigestTests(unittest.TestCase):
    def test_digest_is_of_the_names_and_the_bytes_of_the_clips_that_are_named(self):
        work = working_folder(self)
        # One clip is longer than a block that is read at a time.
        clips = {"b.wav": b"second", "a.wav": b"first", "c.wav": b"", "d.wav": bytes(range(251)) * 9000}
        for name, content in clips.items():
            (work / name).write_bytes(content)
        expected = digest_of(clips)
        # In whatever order the names are given.
        self.assertEqual(stages.corpus_digest(work, ["d.wav", "b.wav", "c.wav", "a.wav"]), expected)
        self.assertEqual(stages.corpus_digest(work, iter(sorted(clips))), expected)
        self.assertEqual(stages.corpus_digest(work, set(clips)), expected)
        # Of no other file of the folder.
        self.assertEqual(stages.corpus_digest(work, ["a.wav", "c.wav"]), digest_of({"a.wav": b"first", "c.wav": b""}))
        # Two clips that change places, and other bytes of the same length.
        (work / "a.wav").write_bytes(b"second")
        (work / "b.wav").write_bytes(b"first")
        swapped = {**clips, "a.wav": b"second", "b.wav": b"first"}
        self.assertEqual(stages.corpus_digest(work, clips), digest_of(swapped))
        self.assertNotEqual(digest_of(swapped), expected)
        (work / "a.wav").write_bytes(b"SECOND")
        self.assertEqual(stages.corpus_digest(work, clips), digest_of({**swapped, "a.wav": b"SECOND"}))
        self.assertNotEqual(digest_of({**swapped, "a.wav": b"SECOND"}), digest_of(swapped))

    def test_clip_that_cannot_be_read_is_refused_in_a_sentence(self):
        work = working_folder(self)
        with self.assertRaises(SystemExit) as raised:
            stages.corpus_digest(work, ["missing.wav"])
        self.assertEqual(
            str(raised.exception),
            f"❌ the clip {work / 'missing.wav'} cannot be read (No such file or directory)",
        )


class CloneTests(unittest.TestCase):
    def test_cloner_says_why_a_file_was_not_cloned(self):
        work = working_folder(self)
        reason = stages.cloner()(work / "missing", work / "clone")
        if sys.platform == "darwin":
            self.assertEqual(reason, f"clonefile: {os.strerror(errno.ENOENT)}")
        else:
            self.assertEqual(reason, "this system has no clonefile")
        self.assertEqual(os.listdir(work), [])


@unittest.skipIf(Clips is None, "needs microwakeword (trainer environment)")
class PlanTests(unittest.TestCase):
    """make_plan() itself, on a folder of WAV files."""

    SHORT = [f"clip-{n:02d}.wav" for n in range(24)]
    # Six seconds, over make_features.py's max_clip_duration_s of five.
    LONG = "long.wav"

    def setUp(self):
        self.work = working_folder(self)
        self.samples = self.work / "generated_samples"
        self.samples.mkdir()
        for n, name in enumerate(self.SHORT):
            write_tone(self.samples / name, 0.5, 200 + 25 * n)
        write_tone(self.samples / self.LONG, 6.0, 150)

    def test_plan_without_speaker_metadata_is_the_seeded_split_of_make_features(self):
        settings, split_cfg = stages.read_reference()
        plan = stages.make_plan()
        expected = Clips(**settings).split_clips

        self.assertEqual(plan["clips"], settings)
        self.assertEqual(plan["source"], "generated")
        self.assertEqual(plan["version"], 4)
        self.assertEqual(plan["reference"], stages.REFERENCE_SHA256)
        # Of the clips the plan names, and not of the one that is too long.
        self.assertEqual(
            plan["corpus"], digest_of({name: (self.samples / name).read_bytes() for name in self.SHORT})
        )
        self.assertEqual(plan["speaker_metadata"], no_speaker_metadata("generated"))
        self.assertEqual([feature_set["folder"] for feature_set in plan["feature_sets"]], list(SET_OF_FOLDER))
        for feature_set in plan["feature_sets"]:
            folder = feature_set["folder"]
            with self.subTest(folder=folder):
                self.assertEqual(
                    feature_set["clips"],
                    [Path(path).name for path in expected[SET_OF_FOLDER[folder]]],
                )
                self.assertEqual(
                    {key: value for key, value in feature_set.items() if key not in ("folder", "clips")},
                    split_cfg[folder],
                )
        planned = [name for feature_set in plan["feature_sets"] for name in feature_set["clips"]]
        self.assertNotIn(self.LONG, planned)
        self.assertCountEqual(planned, self.SHORT)
        # What makes the comparison above tell a wrong plan from the right
        # one: no set is empty, and the seeded order is not the sorted one.
        training, validation, testing = (feature_set["clips"] for feature_set in plan["feature_sets"])
        self.assertTrue(validation and testing)
        self.assertNotEqual(training, sorted(training))

    def test_generated_set_without_clips_is_refused_in_a_sentence(self):
        # make_features.py has no sentence for it: the library fails at the
        # first clip it would open.
        for clip in self.samples.glob("*.wav"):
            clip.unlink()
        (self.samples / "notes.txt").write_text("no clip")
        for made in (True, False):
            if not made:
                shutil.rmtree(self.samples)
            with self.subTest(folder_made=made), self.assertRaises(SystemExit) as raised:
                stages.make_plan()
            self.assertEqual(
                str(raised.exception), "❌ generated_samples holds no clip (*.wav): there is nothing to plan"
            )

    def test_plan_with_speaker_metadata_keeps_each_speaker_in_one_set(self):
        # Six speakers with four clips each and every speaker in one set, in
        # the three fields voice_mix.py reads. The sets get 12, 8 and 4
        # clips, which the seeded split of 24 clips (19, 2 and 3) cannot
        # give. The long clip is listed too: the generator lists every clip.
        set_of_speaker = {
            "s0": "train", "s1": "validation", "s2": "train", "s3": "test", "s4": "validation", "s5": "train",
        }
        rows = [
            {"file": name, "speaker_id": f"s{n % 6}", "split": set_of_speaker[f"s{n % 6}"]}
            for n, name in enumerate([*self.SHORT, self.LONG])
        ]
        (self.samples / ".sample_metadata.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
        )
        assigned = {row["file"]: row["split"] for row in rows}
        plan = stages.make_plan()

        self.assertEqual(
            plan["speaker_metadata"],
            {f"generated_samples/{SPEAKERS}": hashlib.sha256((self.samples / SPEAKERS).read_bytes()).hexdigest()},
        )
        # Within a set the clips keep the order in which Clips lists them.
        listed = [Path(path).name for path in Clips(**stages.read_reference()[0]).clips]
        for feature_set in plan["feature_sets"]:
            split = SET_OF_FOLDER[feature_set["folder"]]
            with self.subTest(folder=feature_set["folder"]):
                self.assertEqual(
                    set(feature_set["clips"]),
                    {name for name in self.SHORT if assigned[name] == split},
                )
                self.assertEqual(feature_set["clips"], [name for name in listed if assigned[name] == split])
        self.assertEqual([len(feature_set["clips"]) for feature_set in plan["feature_sets"]], [12, 8, 4])

    def test_plan_holds_speaker_metadata_that_divides_no_clip(self):
        # An empty file leaves the seeded split, and make_features.py still
        # narrows the pitch shift where it is. The plan holds that it was there.
        without = stages.make_plan()
        (self.samples / SPEAKERS).write_bytes(b"")
        plan = stages.make_plan()
        self.assertEqual(plan["speaker_metadata"], {f"generated_samples/{SPEAKERS}": hashlib.sha256(b"").hexdigest()})
        self.assertEqual(plan["feature_sets"], without["feature_sets"])
        self.assertEqual(
            {key: value for key, value in plan.items() if key != "speaker_metadata"},
            {key: value for key, value in without.items() if key != "speaker_metadata"},
        )

    def test_speaker_metadata_that_is_no_file_is_none_to_the_plan(self):
        # make_features.py asks whether the name is a file, for the sets and
        # for the pitch shift. A folder of that name, and a link that leads
        # nowhere, are no speaker metadata to it, and none to the plan.
        without = stages.make_plan()
        self.assertEqual(without["speaker_metadata"], no_speaker_metadata("generated"))
        metadata = self.samples / SPEAKERS
        metadata.mkdir()
        self.assertEqual(stages.make_plan(), without)
        metadata.rmdir()
        metadata.symlink_to("nowhere")
        self.assertEqual(stages.make_plan(), without)

    def test_speaker_metadata_that_is_a_link_to_a_file_is_that_file_to_the_plan(self):
        # make_features.py follows a link to a file, for the sets and for the
        # pitch shift, and so does the plan.
        rows = "".join(
            json.dumps({"file": name, "speaker_id": f"s{n % 6}", "split": ("train", "validation", "test")[n % 3]})
            + "\n"
            for n, name in enumerate([*self.SHORT, self.LONG])
        )
        (self.work / "elsewhere.jsonl").write_text(rows, encoding="utf-8")
        (self.samples / SPEAKERS).symlink_to(self.work / "elsewhere.jsonl")
        plan = stages.make_plan()
        self.assertEqual(
            plan["speaker_metadata"], {f"generated_samples/{SPEAKERS}": hashlib.sha256(rows.encode()).hexdigest()}
        )
        self.assertEqual([len(feature_set["clips"]) for feature_set in plan["feature_sets"]], [8, 8, 8])

    def test_speaker_metadata_that_cannot_be_read_is_refused_in_a_sentence(self):
        metadata = self.samples / SPEAKERS
        metadata.write_bytes(b"")
        metadata.chmod(0)
        self.addCleanup(metadata.chmod, 0o644)
        with self.assertRaises(SystemExit) as raised:
            stages.make_plan()
        self.assertEqual(
            str(raised.exception),
            f"❌ the speaker metadata generated_samples/{SPEAKERS} cannot be read (Permission denied)",
        )

    def test_first_clip_that_is_no_wav_file_is_refused_in_a_sentence(self):
        # The library opens the first clip its folder lists, and no other.
        first = next(Path("./generated_samples").glob("*.wav"))
        whole = first.read_bytes()
        # One wrong byte in the size of the fmt chunk, which then runs past
        # the file, and a sample rate of 0.
        long_chunk = whole[:19] + b"\x10" + whole[20:]
        no_rate = whole[:24] + bytes(4) + whole[28:]
        for content, error in (
            (b"", "EOFError()"),
            (b"not a recording", "Error('file does not start with RIFF id')"),
            (long_chunk, "RuntimeError()"),
            (no_rate, "ZeroDivisionError('division by zero')"),
        ):
            first.write_bytes(content)
            with self.subTest(content=content), self.assertRaises(SystemExit) as raised:
                stages.make_plan()
            self.assertEqual(
                str(raised.exception),
                f"❌ the clip {first}, which the library opens as the first of its folder, is not a WAV file "
                f"it can read ({error})",
            )


@unittest.skipIf(Clips is None, "needs microwakeword (trainer environment)")
class BoundaryPlanTests(unittest.TestCase):
    """make_plan("boundary"): the clips of the wake-end boundary model."""

    def setUp(self):
        self.work = working_folder(self)
        # The generated clips are in the folder of an app's run, and are not
        # in the folder of a stage. The plan must not read them either way.
        (self.work / "generated_samples").mkdir()
        write_tone(self.work / "generated_samples" / "not-a-boundary-clip.wav", 0.5, 150)

    def samples(self, count: int) -> list[str]:
        folder = self.work / "boundary_negative_samples"
        folder.mkdir()
        names = [f"wake-then-speech-{n:02d}.wav" for n in range(count)]
        for n, name in enumerate(names):
            write_tone(folder / name, 0.5, 200 + 25 * n)
        return names

    def test_plan_is_the_split_make_features_makes_of_the_boundary_clips(self):
        names = self.samples(24)
        settings, split_cfg = stages.read_reference(feature_set="boundary")
        plan = stages.make_plan("boundary")
        expected = Clips(**settings).split_clips

        self.assertEqual(plan["source"], "boundary")
        self.assertEqual(plan["clips"], settings)
        self.assertEqual(plan["speaker_metadata"], no_speaker_metadata("boundary"))
        # The record of a stage names the plan file by its bytes, so the two
        # places come in one order whenever the plan is made.
        self.assertEqual(
            list(plan["speaker_metadata"]),
            [f"boundary_negative_samples/{SPEAKERS}", f"generated_samples/{SPEAKERS}"],
        )
        self.assertEqual(
            {s["folder"]: s["clips"] for s in plan["feature_sets"]},
            {folder: [Path(path).name for path in expected[split]] for folder, split in SET_OF_FOLDER.items()},
        )
        self.assertCountEqual([name for s in plan["feature_sets"] for name in s["clips"]], names)
        self.assertEqual(
            [{key: value for key, value in s.items() if key not in ("folder", "clips")} for s in plan["feature_sets"]],
            list(split_cfg.values()),
        )

    def test_plan_keeps_each_speaker_of_the_boundary_clips_in_one_set(self):
        names = self.samples(12)
        split_of = {name: ("train", "validation", "test")[n % 3] for n, name in enumerate(names)}
        (self.work / "boundary_negative_samples" / ".sample_metadata.jsonl").write_text(
            "".join(
                json.dumps({"file": name, "speaker_id": f"s{n % 3}", "split": split}) + "\n"
                for n, (name, split) in enumerate(split_of.items())
            ),
            encoding="utf-8",
        )
        plan = stages.make_plan("boundary")

        self.assertEqual(
            plan["speaker_metadata"],
            {
                f"boundary_negative_samples/{SPEAKERS}": hashlib.sha256(
                    (self.work / "boundary_negative_samples" / SPEAKERS).read_bytes()
                ).hexdigest(),
                f"generated_samples/{SPEAKERS}": None,
            },
        )
        self.assertEqual(
            {s["folder"]: sorted(s["clips"]) for s in plan["feature_sets"]},
            {
                folder: sorted(name for name in names if split_of[name] == split)
                for folder, split in SET_OF_FOLDER.items()
            },
        )

    def test_plan_holds_the_speaker_metadata_beside_the_generated_clips_too(self):
        # There it divides no boundary clip, and it narrows the pitch shift
        # of the boundary set as of every other.
        self.samples(24)
        without = stages.make_plan("boundary")
        content = json.dumps({"file": "not-a-boundary-clip.wav", "speaker_id": "s0", "split": "train"}) + "\n"
        (self.work / "generated_samples" / SPEAKERS).write_text(content, encoding="utf-8")
        plan = stages.make_plan("boundary")
        self.assertEqual(
            plan["speaker_metadata"],
            {
                f"boundary_negative_samples/{SPEAKERS}": None,
                f"generated_samples/{SPEAKERS}": hashlib.sha256(content.encode()).hexdigest(),
            },
        )
        self.assertEqual(plan["feature_sets"], without["feature_sets"])

    def test_boundary_set_counts_as_missing_where_make_features_itself_says_so(self):
        # When the set counts as missing is written in feature_stages.py a
        # second time, and the comparison of the features never runs a corpus
        # that does. So make_features.py is run here, in the same folder: it
        # comes to this question before it sets up the augmentation, for
        # which the four folders only have to be there. Without a folder of
        # clips and with a folder that holds no clip it stops with its
        # sentence, and so does the plan. With one clip, and with enough for
        # the three sets, neither says that the set is missing.
        for corpus in ("mit_rirs", "chime_16k", "fma_16k", "audioset_16k"):
            (self.work / corpus).mkdir()
        folder = self.work / "boundary_negative_samples"
        missing = f"❌ {stages.FEATURE_SETS['boundary']['needed']}"

        def no_clip():
            folder.mkdir()
            (folder / "notes.txt").write_text("no clip")

        def one_clip():
            write_tone(folder / "wake-then-speech-00.wav", 0.5, 200)

        def clips_for_every_set():
            for n in range(1, 24):
                write_tone(folder / f"wake-then-speech-{n:02d}.wav", 0.5, 200 + 25 * n)

        for prepare, counts_as_missing in (
            (lambda: None, True), (no_clip, True), (one_clip, False), (clips_for_every_set, False),
        ):
            prepare()
            with self.subTest(corpus=prepare.__name__):
                # make_features.py prints signs that a locale other than
                # UTF-8 cannot write, and would end there, before it comes
                # to the question. The locale of the shell is not what is
                # asked about. So make_features.py runs in Python's UTF-8
                # mode, as it does in a build under Nix, which sets no
                # locale, and its output is read as UTF-8. A shell can also
                # name the encoding of Python's output by itself
                # (PYTHONIOENCODING), and that name counts for more than the
                # UTF-8 mode, so it is set here as well.
                reference = subprocess.run(
                    [sys.executable, str(stages.REFERENCE), "--feature-set", "boundary"],
                    cwd=self.work, capture_output=True, encoding="utf-8", check=False, timeout=600,
                    env={**os.environ, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"},
                )
                said = reference.stderr.strip().splitlines()[-1:]
                self.assertEqual(said == [missing], counts_as_missing, reference.stderr[-2000:])
                # Where the set does not count as missing, make_features.py
                # has gone on past the question and says so, and a plan is
                # made: another refusal of either is not taken for agreement.
                self.assertEqual(
                    "✅ Found wake+speech endpoint hard negatives" in reference.stdout, not counts_as_missing,
                    reference.stdout[-2000:],
                )
                try:
                    stages.make_plan("boundary")
                    planned = "a plan"
                except SystemExit as stopped:
                    planned = str(stopped)
                self.assertEqual(planned, missing if counts_as_missing else "a plan")


# Prints which of the two paths it is given comes first out of a set of them.
ORDER_OF_A_SET = (
    "import sys; from pathlib import Path; "
    "print(list({Path(sys.argv[1]), Path(sys.argv[2])})[0], end='')"
)


@unittest.skipIf(Clips is None, "needs microwakeword (trainer environment)")
class PlanCommandTests(unittest.TestCase):
    """The plan command, through the command line."""

    def setUp(self):
        self.work = working_folder(self)
        for folder, count in (("generated_samples", 12), ("boundary_negative_samples", 14)):
            (self.work / folder).mkdir()
            for n in range(count):
                write_tone(self.work / folder / f"clip-{n:02d}.wav", 0.5, 200 + 25 * n)

    def plan(self, *arguments: str):
        with patch.object(sys, "argv", ["feature_stages.py", "plan", *arguments, "--out", "plan.json"]), \
                contextlib.redirect_stdout(io.StringIO()) as printed, \
                contextlib.redirect_stderr(io.StringIO()) as refused:
            try:
                stages.main()
            except SystemExit as stopped:
                return stopped.code, refused.getvalue()
        return json.loads((self.work / "plan.json").read_text()), printed.getvalue()

    def test_plan_is_for_the_generated_set_unless_another_is_named(self):
        for arguments, source, clips in (
            ((), "generated", 12),
            (("--feature-set", "generated"), "generated", 12),
            (("--feature-set", "boundary"), "boundary", 14),
        ):
            with self.subTest(arguments=arguments):
                plan, printed = self.plan(*arguments)
                self.assertEqual(plan["source"], source)
                self.assertEqual(plan["version"], stages.PLAN_VERSION)
                self.assertEqual(sum(len(s["clips"]) for s in plan["feature_sets"]), clips)
                self.assertIn(f"Planned {stages.total_size(plan)} clip passes", printed)
                # What a stage reads is what the command wrote.
                self.assertEqual(stages.read_plan(self.work / "plan.json")[0], plan)
                (self.work / "plan.json").unlink()

    def test_plan_is_the_same_file_whenever_it_is_made(self):
        # The record of a stage names the plan file by its bytes, and a plan
        # that is made again has to continue the stages. The two places of
        # the boundary set's speaker metadata come out of a set, and the
        # order of a set of strings follows Python's hashing, which differs
        # from one process to the next: so the plan is made by processes
        # with different seeds for it. Which seed gives which order differs
        # from one interpreter to the next, so processes are asked first
        # until both orders of such a set have been seen.
        script = stages.SCRIPTS / "feature_stages.py"
        places = [str(stages.PITCH_FOLDER / stages.SPEAKERS), str(Path("boundary_negative_samples") / stages.SPEAKERS)]
        seed_of = {}
        for seed in map(str, range(32)):
            first = subprocess.run(
                [sys.executable, "-c", ORDER_OF_A_SET, *places],
                check=True, capture_output=True, text=True, env={**os.environ, "PYTHONHASHSEED": seed},
            ).stdout
            seed_of.setdefault(first, seed)
            if len(seed_of) == 2:
                break
        self.assertEqual(sorted(seed_of), sorted(places))
        seeds = [seed_of[places[0]], seed_of[places[1]], seed_of[places[0]]]
        for feature_set in sorted(stages.FEATURE_SETS):
            made = []
            for seed in seeds:
                out = self.work / f"{feature_set}-{len(made)}.json"
                subprocess.run(
                    [sys.executable, str(script), "plan", "--feature-set", feature_set, "--out", str(out)],
                    cwd=self.work, check=True, capture_output=True, env={**os.environ, "PYTHONHASHSEED": seed},
                )
                made.append(out.read_bytes())
            with self.subTest(feature_set=feature_set):
                self.assertEqual(json.loads(made[0])["source"], feature_set)
                self.assertEqual(made, [made[0]] * 3)

    def test_set_that_is_not_built_in_stages_is_refused_by_name(self):
        status, said = self.plan("--feature-set", "personal")
        self.assertEqual(status, 2)
        self.assertIn("argument --feature-set: invalid choice: 'personal'", said)
        self.assertFalse((self.work / "plan.json").exists())


@unittest.skipIf(Clips is None or RaggedMmap is None, "needs microwakeword (trainer environment)")
class RecipeTests(unittest.TestCase):
    """run_reference() itself: make_features.py, run where each augmentation corpus is one tone."""

    def setUp(self):
        self.work = working_folder(self)
        # make_features.py imports training_progress from its own folder,
        # which is on sys.path when feature_stages.py is started as a program.
        sys.path.insert(0, str(stages.SCRIPTS))
        # audioread, which reads the clips, imports modules that Python 3.11
        # calls deprecated; unittest would print that among the results.
        self.enterContext(warnings.catch_warnings())
        warnings.filterwarnings("ignore", category=DeprecationWarning, module="audioread")
        for corpus in ("mit_rirs", "chime_16k", "fma_16k", "audioset_16k"):
            (self.work / corpus).mkdir()
            write_tone(self.work / corpus / "tone.wav", 1.0, 300)
        (self.work / "generated_samples").mkdir()
        for n in range(8):
            write_tone(self.work / "generated_samples" / f"clip-{n}.wav", 0.5, 200 + 50 * n)

    def test_reference_run_builds_nothing_and_returns_the_recipe(self):
        before = sorted(os.listdir(self.work))
        argv, stdout = list(sys.argv), sys.stdout
        recipe = stages.run_reference()
        self.assertEqual(sorted(os.listdir(self.work)), before)
        self.assertEqual(sys.argv, argv)
        self.assertIs(sys.stdout, stdout)
        self.assertIs(recipe["Clips"], Clips)
        self.assertEqual(recipe["split_cfg"], stages.read_reference()[1])
        self.assertTrue(callable(recipe["write_feature_mmap"]))

    def test_working_folder_with_personal_samples_is_refused(self):
        (self.work / "personal_samples").mkdir()
        with self.assertRaises(SystemExit) as raised:
            stages.run_reference()
        self.assertIn("personal samples", str(raised.exception))

    def test_stage_without_its_corpus_is_refused_and_the_library_is_not_asked(self):
        # The library opens the first clip it finds, and fails where none is.
        with contextlib.redirect_stdout(io.StringIO()):
            plan = stages.make_plan()
        (self.work / "plan.json").write_text(json.dumps(plan))
        shutil.rmtree(self.work / "generated_samples")
        for made in (False, True):
            if made:
                (self.work / "generated_samples").mkdir()
            with self.subTest(folder_made=made), contextlib.redirect_stdout(io.StringIO()), \
                    self.assertRaises(SystemExit) as raised:
                stages.run_stage(argparse.Namespace(
                    plan=self.work / "plan.json", index=0, count=1, minimum_size=1, previous=None,
                    out=self.work / "stage-0",
                ))
            self.assertIn(
                "./generated_samples does not hold the clips the plan names (of the plan's 8 clips, "
                "missing there or not usable: 8; usable there and not in the plan: 0)",
                str(raised.exception),
            )
            self.assertFalse((self.work / "stage-0").exists())

    def test_clip_that_the_library_cannot_read_ends_both_commands_in_a_sentence(self):
        # The library opens the first clip its folder lists and takes the
        # size of every clip, before the digest of the corpus is worked out.
        with contextlib.redirect_stdout(io.StringIO()):
            plan = stages.make_plan()
        (self.work / "plan.json").write_text(json.dumps(plan))
        listed = list(Path("./generated_samples").glob("*.wav"))
        first, other = listed[0], listed[3]

        def link_to_nothing():
            other.unlink()
            other.symlink_to("nothing.wav")

        def no_wav_file():
            first.write_bytes(b"not a recording")

        for change, said in (
            (link_to_nothing, f"the clip {other} cannot be read (No such file or directory)"),
            (no_wav_file, f"the clip {first}, which the library opens as the first of its folder, is not a WAV "
                          "file it can read (Error('file does not start with RIFF id'))"),
        ):
            change()
            with self.subTest(change=change.__name__):
                with self.assertRaises(SystemExit) as raised:
                    stages.make_plan()
                self.assertEqual(str(raised.exception), f"❌ {said}")
                with contextlib.redirect_stdout(io.StringIO()), self.assertRaises(SystemExit) as raised:
                    stages.run_stage(argparse.Namespace(
                        plan=self.work / "plan.json", index=0, count=1, minimum_size=1, previous=None,
                        out=self.work / "stage-0",
                    ))
                self.assertEqual(str(raised.exception), f"❌ {said}")
                self.assertFalse((self.work / "stage-0").exists())

    def test_pitch_shift_is_narrowed_by_the_file_the_plan_holds(self):
        # Which file narrows the pitch shift is written in feature_stages.py
        # a second time (PITCH_FOLDER, SPEAKERS), so make_features.py is
        # asked itself: its augmenter where that file is, where it is not,
        # and where only the boundary clips have one.
        def pitch_shift() -> tuple:
            shifts = [
                transform for transform in stages.run_reference()["augmenter"].augment.transforms
                if type(transform).__name__ == "PitchShift"
            ]
            self.assertEqual(len(shifts), 1)
            return shifts[0].min_semitones, shifts[0].max_semitones

        self.assertEqual(stages.PITCH_FOLDER / stages.SPEAKERS, Path("generated_samples") / SPEAKERS)
        wide = pitch_shift()
        (self.work / "boundary_negative_samples").mkdir()
        (self.work / "boundary_negative_samples" / SPEAKERS).write_bytes(b"")
        self.assertEqual(pitch_shift(), wide)
        # It asks for a file: a folder of that name narrows nothing.
        (stages.PITCH_FOLDER / stages.SPEAKERS).mkdir()
        self.assertEqual(pitch_shift(), wide)
        (stages.PITCH_FOLDER / stages.SPEAKERS).rmdir()
        (stages.PITCH_FOLDER / stages.SPEAKERS).write_bytes(b"")
        narrow = pitch_shift()
        self.assertEqual(narrow, (-1.0, 1.0))
        self.assertLess(wide[0], narrow[0])
        self.assertGreater(wide[1], narrow[1])

    def test_pitch_shift_is_narrowed_under_the_one_condition_the_plan_holds(self):
        # The test above tries the files the plan holds. A make_features.py
        # that narrowed the pitch shift where another file is there as well
        # would pass it, so the source is held too. First the statement that
        # sets the range, whole: its condition, and everything that is asked
        # or done below it. No other statement names the range.
        source = held_text()
        self.assertEqual(
            [ast.unparse(node) for node in ast.parse(source).body if "semitones" in ast.unparse(node)],
            [
                f"if (Path({str(stages.PITCH_FOLDER)!r}) / {stages.SPEAKERS!r}).is_file():\n"
                "    for transform in augmenter.augment.transforms:\n"
                "        if type(transform).__name__ == 'PitchShift':\n"
                "            transform.min_semitones = -1.0\n"
                "            transform.max_semitones = 1.0"
            ],
        )
        # Then every statement that names the augmenter, the pitch shift,
        # its range or the list of transforms, whole and as Python reads it
        # (statements_naming): so that the range is not set a second time in
        # a way of its own (through setattr, or from another name for the
        # augmenter), and so that the augmenter which is narrowed is the one
        # every set is built with. Where one of them changes, or another
        # statement names one of these, the change is looked at by hand:
        # does anything but the file the plan holds decide about the range
        # now, and is that range the one of every feature that is built?
        # Then the text below follows.
        held = '''
augmenter = Augmentation(
    augmentation_duration_s=3.2,
    augmentation_probabilities={
        "SevenBandParametricEQ": 0.1,
        "TanhDistortion": 0.05,
        "PitchShift": 0.15,
        "BandStopFilter": 0.1,
        "AddColorNoise": 0.1,
        "AddBackgroundNoise": 0.7,
        "Gain": 0.8,
        "RIR": 0.7,
    },
    impulse_paths=impulse_paths,
    background_paths=background_paths,
    background_min_snr_db=5,
    background_max_snr_db=10,
    min_jitter_s=0.2,
    max_jitter_s=0.3,
)

if (Path("generated_samples") / ".sample_metadata.jsonl").is_file():
    for transform in augmenter.augment.transforms:
        if type(transform).__name__ == "PitchShift":
            transform.min_semitones = -1.0
            transform.max_semitones = 1.0

def write_feature_mmap(*, clips, split, cfg, out_dir, source_label):
    """Build one mmap with an exact, UI-readable feature total."""
    spectros = SpectrogramGeneration(
        clips=clips,
        augmenter=augmenter,
        slide_frames=cfg["slide_frames"],
        step_ms=10,
    )
    clip_count = len(clips.split_clips[cfg["name"]])
    total = clip_count * cfg["repetition"] * cfg["slide_frames"]
    generator = tracked_generator(
        spectros.spectrogram_generator(
            split=cfg["name"],
            repeat=cfg["repetition"],
        ),
        total=total,
        stage=f"features:{source_label.lower().replace(' ', '-')}:{split}",
        label=f"{source_label} · {split.title()} features",
        unit="features",
    )
    RaggedMmap.from_generator(
        out_dir=str(out_dir / "wakeword_mmap"),
        sample_generator=generator,
        batch_size=100,
        verbose=False,
    )
'''
        self.assertEqual(
            statements_naming(ast.parse(source), "augmenter", "PitchShift", "semitones", "transforms"),
            [ast.unparse(node) for node in ast.parse(held).body],
        )

    @unittest.skipIf(os.geteuid() == 0, "the administrator can search every folder")
    def test_stage_says_in_a_sentence_that_speaker_metadata_cannot_be_looked_at(self):
        # A boundary set whose generated_samples, where make_features.py
        # looks for the file that narrows the pitch shift, cannot be
        # searched. make_features.py has no sentence for that, so the stage
        # asks before it runs it.
        os.rename(self.work / "generated_samples", self.work / "boundary_negative_samples")
        with contextlib.redirect_stdout(io.StringIO()):
            plan = stages.make_plan("boundary")
        (self.work / "plan.json").write_text(json.dumps(plan))
        closed = self.work / "generated_samples"
        closed.mkdir()
        closed.chmod(0)
        self.addCleanup(closed.chmod, 0o755)
        with contextlib.redirect_stdout(io.StringIO()), self.assertRaises(SystemExit) as raised:
            stages.run_stage(argparse.Namespace(
                plan=self.work / "plan.json", index=0, count=1, minimum_size=1, previous=None,
                out=self.work / "stage-0",
            ))
        self.assertEqual(
            str(raised.exception),
            f"❌ the speaker metadata generated_samples/{SPEAKERS} cannot be read (Permission denied)",
        )
        self.assertFalse((self.work / "stage-0").exists())

    def test_stage_is_refused_where_speaker_metadata_came_after_the_plan(self):
        # With the real recipe: one run of make_features.py in this folder
        # would now shift the pitch less than the stages before this one did.
        with contextlib.redirect_stdout(io.StringIO()):
            plan = stages.make_plan()
        (self.work / "plan.json").write_text(json.dumps(plan))
        (self.work / "generated_samples" / SPEAKERS).write_bytes(b"")
        with contextlib.redirect_stdout(io.StringIO()), self.assertRaises(SystemExit) as raised:
            stages.run_stage(argparse.Namespace(
                plan=self.work / "plan.json", index=0, count=1, minimum_size=1, previous=None,
                out=self.work / "stage-0",
            ))
        self.assertEqual(
            str(raised.exception),
            f"❌ the speaker metadata generated_samples/{SPEAKERS} is there, and was not when the plan was made. "
            f"{SPEAKERS_MATTER}",
        )
        self.assertFalse((self.work / "stage-0").exists())

    def test_stage_is_refused_a_corpus_with_the_same_names_and_other_sound(self):
        with contextlib.redirect_stdout(io.StringIO()):
            plan = stages.make_plan()
        (self.work / "plan.json").write_text(json.dumps(plan))
        # Another tone of the same length under the name of a clip.
        clip = self.work / "generated_samples" / "clip-3.wav"
        size = clip.stat().st_size
        write_tone(clip, 0.5, 990)
        self.assertEqual(clip.stat().st_size, size)
        with contextlib.redirect_stdout(io.StringIO()), self.assertRaises(SystemExit) as raised:
            stages.run_stage(argparse.Namespace(
                plan=self.work / "plan.json", index=0, count=1, minimum_size=1, previous=None,
                out=self.work / "stage-0",
            ))
        self.assertIn(
            "the clips in ./generated_samples have the names the plan lists and are not the clips the plan "
            "was made from",
            str(raised.exception),
        )
        self.assertFalse((self.work / "stage-0").exists())

    def test_stages_of_the_real_recipe_hold_the_features_of_every_clip(self):
        self.features_of_every_clip("generated")

    def test_stages_of_the_real_recipe_hold_the_features_of_every_boundary_clip(self):
        # A stage of the boundary set has these clips and no generated ones.
        os.rename(self.work / "generated_samples", self.work / "boundary_negative_samples")
        self.features_of_every_clip("boundary")

    def features_of_every_clip(self, feature_set: str):
        # The draws of the augmentation differ from run to run, so this
        # counts the features; nix/compare-cut-features.py compares them.
        with contextlib.redirect_stdout(io.StringIO()):
            plan = stages.make_plan(feature_set)
            (self.work / "plan.json").write_text(json.dumps(plan))
            expected = os.listdir(self.work)
            for index in range(2):
                out = self.work / f"stage-{index}"
                stages.run_stage(argparse.Namespace(
                    plan=self.work / "plan.json", index=index, count=2, minimum_size=1,
                    previous=None if index == 0 else self.work / "stage-0", out=out,
                ))
                expected.append(out.name)
                with self.subTest(index=index):
                    # The first stage has its record besides the sets it has
                    # reached, and the last one all the sets and nothing else.
                    self.assertLessEqual(set(os.listdir(out)), {*SET_OF_FOLDER, *([] if index else [stages.RECORD])})
                    self.assertEqual(stages.RECORD in os.listdir(out), index == 0)
                    self.assertCountEqual(os.listdir(self.work), expected)
        features = {
            s["folder"]: len(s["clips"]) * s["repetition"] * s["slide_frames"] for s in plan["feature_sets"]
        }
        self.assertTrue(all(features.values()), features)
        self.assertEqual(
            {folder: len(RaggedMmap(out / folder / "wakeword_mmap")) for folder in features},
            features,
        )


class CompareScriptTests(unittest.TestCase):
    """nix/compare-cut-features.py: what it says about the corpus it is given."""

    def test_split_named_at_the_start_is_the_one_voice_mix_leads_to(self):
        root = stages.SCRIPTS.parent
        compare = load_file(root / "nix" / "compare-cut-features.py")
        voice_mix = load_file(root / "voice_mix.py")
        self.assertEqual(compare.SPEAKER_METADATA, voice_mix.SAMPLE_METADATA_NAME)
        samples = working_folder(self)
        self.assertEqual(sorted(compare.SAMPLES), sorted(stages.FEATURE_SETS))
        row = json.dumps({"file": "0.wav", "speaker_id": "s0", "split": "train"}) + "\n"
        for content, found in (
            (None, "has no .sample_metadata.jsonl"),
            ("", "with no line in it"),
            (" \n\n", "with no line in it"),
            (row, "has .sample_metadata.jsonl"),
        ):
            with self.subTest(content=content):
                if content is not None:
                    (samples / voice_mix.SAMPLE_METADATA_NAME).write_text(content, encoding="utf-8")
                said = compare.split_exercised(samples)
                self.assertIn(found, said)
                # What make_features.py and the stages go by.
                clips = types.SimpleNamespace(clips=[str(samples / "0.wav")])
                by_speaker = voice_mix.apply_speaker_splits(clips, samples)
                self.assertEqual("exercises the split by speaker" in said, by_speaker)
                self.assertEqual("exercises the seeded split" in said, not by_speaker)

    def test_line_about_the_corpus_is_the_first_thing_a_run_prints(self):
        compare = load_file(stages.SCRIPTS.parent / "nix" / "compare-cut-features.py")
        work = working_folder(self)
        for entry in (*compare.AUGMENTATION, *compare.SAMPLES.values()):
            (work / entry).mkdir()
        (work / "generated_samples" / compare.SPEAKER_METADATA).write_text(
            json.dumps({"file": "0.wav", "speaker_id": "s0", "split": "train"}) + "\n", encoding="utf-8")

        class Reached(Exception):
            pass

        ran: list = []

        def first_run(*arguments):
            ran.append(arguments[4:])
            raise Reached

        for chosen, first_line in (
            ([], "generated_samples has .sample_metadata.jsonl: this run exercises the split by speaker."),
            (["--feature-set", "boundary"],
             "boundary_negative_samples has no .sample_metadata.jsonl: this run exercises the seeded split and "
             "not the split by speaker. Run the check with a corpus that has the file as well."),
        ):
            with self.subTest(chosen=chosen), \
                    patch.object(sys, "argv", ["compare-cut-features.py", "--python", "unused", "--work", str(work), *chosen]), \
                    patch.object(compare, "run", first_run), \
                    contextlib.redirect_stdout(io.StringIO()) as printed, self.assertRaises(Reached):
                compare.main()
            self.assertEqual(printed.getvalue().splitlines()[0], first_line)
        # The uncut run is make_features.py for the set that was asked for.
        self.assertEqual(
            [(script.name, *arguments) for script, *arguments in ran],
            [("make_features.py", "--feature-set", "generated"), ("make_features.py", "--feature-set", "boundary")],
        )


if __name__ == "__main__":
    unittest.main()
