"""Scripts behind the Nix build stages: corpus pieces and training stretches.

The training tests need NumPy, and one of them microwakeword itself; run them
with the interpreter of the trainer environment, as "Check it yourself" in
docs/nix.md shows.
"""

from __future__ import annotations

import argparse
import contextlib
import fcntl
import hashlib
import importlib
import importlib.util
import io
import json
import os
import random
import stat
import subprocess
import sys
import tempfile
import types
import unittest
import wave
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
piper = importlib.import_module("scripts_macos.tts_piper_worker")
generator = importlib.import_module("scripts_macos.tts_generate_samples")
merge = importlib.import_module("scripts_macos.merge_tts_chunks")
reference_qa = importlib.import_module("scripts_macos.tts_reference_qa")

try:
    import numpy as np

    train_segment = importlib.import_module("scripts_macos.train_segment")
except ModuleNotFoundError:
    np = None
    train_segment = None


def load_script(name: str) -> types.ModuleType:
    """Import a script whose file name is not a module name."""
    spec = importlib.util.spec_from_file_location(name.replace("-", "_"), ROOT / "nix" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def write_wav(path: Path, payload: bytes) -> None:
    with wave.open(str(path), "wb") as stream:
        stream.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        stream.writeframes(payload)


def generator_arguments(data_dir: Path, **overrides) -> argparse.Namespace:
    values = dict(
        phrase="hey tater",
        language="en",
        tts_mode="hybrid",
        samples=8,
        batch_size=4,
        voice_count=8,
        data_dir=data_dir,
        output_dir=data_dir / "work" / "samples",
        ffmpeg="ffmpeg",
        dry_run=False,
        piper_models=[],
        child_voice_mix="off",
    )
    values.update(overrides)
    return argparse.Namespace(**values)


def run_generator(*arguments: str, environment: dict[str, str] | None = None) -> tuple[int, str]:
    """Run the generator's main(); returns (exit status, standard output)."""
    output = io.StringIO()
    # Without MWW_TTS_LOCK_FILE a run that is not a dry run takes a lock in its
    # own data folder, not the one a generation on this machine may hold.
    cleared = {
        name: "" for name in ("MWW_PIPER_ROOT", "MWW_PIPER_PYTHON", "MWW_TTS_ENGINES", "MWW_TTS_LOCK_FILE")
    }
    with patch.object(sys, "argv", ["tts_generate_samples.py", *arguments]), \
            patch.dict(os.environ, {**cleared, **(environment or {})}), \
            contextlib.redirect_stdout(output):
        status = generator.main()
    return status, output.getvalue()


class StandInEngine(generator.Generator):
    """generate() with stand-ins for what needs an engine, a model or FFmpeg.

    Replaced are speech generation (no clip is written), the clip check
    (candidate number N passes when `passes(N)` says so) and normalisation
    (every clip that passed is kept). The size of every pass, its candidate
    numbers and their bookkeeping are the generator's own; `reserved` lists
    them as (prefix, first number, count), and `commands` holds what each
    pass would have started its engine with. generate() starts no program:
    what has no stand-in here ends in `run_program`, and fails the run. The
    balanced voice mix, which fetches its reference voices and starts FFmpeg
    by other ways, is refused before anything runs.
    """

    passes = staticmethod(lambda number: True)
    # Passes, by prefix, whose engine command fails.
    failing: frozenset[str] = frozenset()

    def __init__(self, args: argparse.Namespace):
        super().__init__(args)
        self.reserved: list[tuple[str, int, int]] = []
        self.commands: list[list[str]] = []

    def take_candidates(self, engine: str, count: int, prefix: str = "") -> int:
        start = super().take_candidates(engine, count, prefix)
        self.reserved.append((prefix, start, count))
        return start

    def run_balanced_command(self, command, *, batch_flag=None, omni=False):
        self.commands.append(list(command))
        if self.reserved[-1][0] in self.failing:
            raise subprocess.CalledProcessError(1, command)

    def qualify_direct_candidates(self, engine, entries, paths, prefix="", **options):
        _, start, count = self.reserved[-1]
        return [number for number in range(start, start + count) if self.passes(number)]

    def normalize(self, paths, start_index, limit):
        return list(paths)[:limit]

    def run_program(self, command, env=None):
        self.refused.append(" ".join(command[:2]))
        raise AssertionError("StandInEngine has no stand-in for: " + self.refused[-1])

    def generate(self):
        # The clip check would load its models, so a program without a
        # stand-in is not started. Inside a pass the generator takes that
        # for a failure of the engine and goes on, so what was refused fails
        # the run when it is over, however it ended.
        self.refused: list[str] = []
        if self.balanced_enabled:
            # The mix fetches its reference voices and starts FFmpeg without
            # generator.run, so neither would end in run_program.
            raise AssertionError("StandInEngine has no stand-in for the balanced voice mix")
        try:
            with patch.object(generator, "run", self.run_program):
                super().generate()
        finally:
            if self.refused:
                raise AssertionError("StandInEngine has no stand-in for: " + "; ".join(self.refused))


class CorpusPieceTests(unittest.TestCase):
    def piper_arguments(self, root: Path, suffix: str = ".pt", **overrides) -> SimpleNamespace:
        model = root / f"voice{suffix}"
        model.write_bytes(b"model fixture")
        Path(str(model) + ".json").write_text(json.dumps({"num_speakers": 4}))
        source = root / "generator.py"
        source.write_text("# fixture")
        values = dict(model=[model], generator=source, text="hey tater", max_samples=12,
                      max_speakers=None, sampling_batch_size=4, batch_size=4)
        values.update(overrides)
        return SimpleNamespace(**values)

    def test_piper_piece_is_a_slice_of_the_whole_plan(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            whole, _ = piper.sample_plan(self.piper_arguments(root, max_samples=12))
            piece, _ = piper.sample_plan(self.piper_arguments(root, max_samples=4, start_index=8))
        self.assertEqual(piece, whole[8:])
        self.assertEqual([entry["id"] for entry in piece], ["8", "9", "10", "11"])

    def test_onnx_plan_skips_to_a_far_start_without_walking_there(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            arguments = self.piper_arguments(root, suffix=".onnx", max_samples=3)
            repeat = 4 * len(piper.LENGTH_SCALES) * len(piper.NOISE_SCALES)
            near, _ = piper.sample_plan(self.piper_arguments(root, suffix=".onnx", max_samples=3, start_index=5))
            arguments.start_index = generator.PIECE_REFILL_FIRST - generator.PIECE_REFILL_FIRST % repeat + 5
            far, _ = piper.sample_plan(arguments)
        self.assertEqual([entry["id"] for entry in far], [str(arguments.start_index + offset) for offset in range(3)])
        # The plan repeats, so a start a whole number of repetitions later has the same voices.
        self.assertEqual([{**entry, "id": ""} for entry in far], [{**entry, "id": ""} for entry in near])

    def test_piece_ranges_adjoin_without_a_gap_or_an_overlap(self):
        for engine in ("qwen3", "piper"):
            span = generator.main_pass_candidates(engine, 1000)
            ranges = [generator.candidate_ranges(engine, index, 1000) for index in range(50)]
            self.assertEqual(ranges[0][0][0], 0)
            for (main, _), (following, _) in zip(ranges, ranges[1:]):
                self.assertEqual(main[1], following[0])  # no gap, no overlap
            self.assertEqual(ranges[-1][0][1], 50 * span)
            replacements = [refill for _, refill in ranges]
            for refill, following in zip(replacements, replacements[1:]):
                self.assertEqual(refill[1], following[0])
            self.assertGreater(replacements[0][0], ranges[-1][0][1])

    def test_main_passes_of_pieces_of_1000_draw_the_numbers_of_an_unsplit_run_of_25000_or_50000_clips(self):
        with tempfile.TemporaryDirectory() as temporary:
            data_dir = Path(temporary)
            for engine in ("qwen3", "piper"):
                for clips in (25000, 50000):
                    with self.subTest(engine=engine, clips=clips):
                        # The main pass of a run that is not split draws 0 up to its request.
                        unsplit = generator.Generator(generator_arguments(data_dir, samples=clips))
                        request = unsplit.pass_candidates(engine, clips)
                        self.assertEqual(unsplit.take_candidates(engine, request), 0)
                        # The pieces adjoin, and the main pass of the last one ends there.
                        last = generator.Generator(generator_arguments(
                            data_dir, samples=1000, piece_index=clips // 1000 - 1, piece_size=1000
                        ))
                        count = last.pass_candidates(engine, 1000)
                        self.assertEqual(last.take_candidates(engine, count) + count, request)
        # Not at every size: each piece rounds its own count of candidates up.
        # Four Piper pieces of 250 draw two numbers more than one run of 1000.
        (_, end), _ = generator.candidate_ranges("piper", 3, 250)
        self.assertEqual((end, generator.main_pass_candidates("piper", 1000)), (1052, 1050))

    def test_piece_draws_the_voices_an_unsplit_run_has_at_those_numbers(self):
        with tempfile.TemporaryDirectory() as temporary:
            data_dir = Path(temporary)
            span = generator.main_pass_candidates("qwen3", 4)
            whole = generator.Generator(generator_arguments(data_dir)).make_direct_entries(
                "qwen3", 3 * span, data_dir, []
            )
            piece = generator.Generator(
                generator_arguments(data_dir, samples=4, piece_index=2, piece_size=4)
            ).make_direct_entries("qwen3", span, data_dir, [])
        self.assertEqual([entry["id"] for entry in piece], [entry["id"] for entry in whole[2 * span:]])
        self.assertEqual(
            [entry["instruct"] for entry in piece], [entry["instruct"] for entry in whole[2 * span:]]
        )

    def test_only_the_main_pass_of_the_first_piece_has_the_seeds_of_an_unsplit_run(self):
        # Qwen3's seeds are drawn anew in every pass, by a generator that the
        # first number of the pass seeds. So the main pass of a later piece
        # has other seeds than an unsplit run has at its numbers, and other
        # seeds than the main pass of another piece.
        with tempfile.TemporaryDirectory() as temporary:
            data_dir = Path(temporary)
            span = generator.main_pass_candidates("qwen3", 4)
            whole = generator.Generator(generator_arguments(data_dir)).make_direct_entries(
                "qwen3", 2 * span, data_dir, []
            )
            first, second = (
                generator.Generator(
                    generator_arguments(data_dir, samples=4, piece_index=index, piece_size=4)
                ).make_direct_entries("qwen3", span, data_dir, [])
                for index in (0, 1)
            )
        whole, first, second = ([entry["seed"] for entry in entries] for entries in (whole, first, second))
        self.assertEqual(first, whole[:span])
        self.assertNotEqual(second, whole[span:])
        self.assertNotEqual(second, first)

    def test_piece_stops_instead_of_using_another_pieces_numbers(self):
        with tempfile.TemporaryDirectory() as temporary:
            instance = generator.Generator(
                generator_arguments(Path(temporary), samples=4, piece_index=1, piece_size=4)
            )
            (main_first, main_end), (refill_first, refill_end) = generator.candidate_ranges("qwen3", 1, 4)
            self.assertEqual(instance.take_candidates("qwen3", main_end - main_first), main_first)
            with self.assertRaises(generator.GenerationStopped) as stopped:
                instance.take_candidates("qwen3", 1)
            self.assertIn("used up its main candidates", str(stopped.exception))
            self.assertEqual(instance.take_candidates("qwen3", refill_end - refill_first, "r1_"), refill_first)
            with self.assertRaises(generator.GenerationStopped) as stopped:
                instance.take_candidates("qwen3", 1, "r2_")
            self.assertIn("used up its replacement candidates", str(stopped.exception))

    def test_hopeless_main_pass_is_stopped_and_a_normal_one_is_not(self):
        with tempfile.TemporaryDirectory() as temporary:
            instance = generator.Generator(
                generator_arguments(Path(temporary), samples=1000, piece_index=0, piece_size=1000)
            )
            self.assertIsNone(instance.cannot_finish("qwen3", 1080, 950, 50))
            self.assertIsNone(instance.cannot_finish("qwen3", 1080, 1000, 0))
            reason = instance.cannot_finish("qwen3", 1080, 0, 1000)
        self.assertIn("0 of 1080 candidate(s) passed", reason)

    def test_piece_is_stopped_early_only_when_its_replacement_candidates_cannot_fill_it(self):
        with tempfile.TemporaryDirectory() as temporary:
            data_dir = Path(temporary)
            piece = generator.Generator(
                generator_arguments(data_dir, samples=1000, piece_index=0, piece_size=1000)
            )
            unsplit = generator.Generator(generator_arguments(data_dir, samples=1000))
            # 200 of 1080 accepted. An unsplit run requests a fixed share in
            # each of its 18 passes and would end about seven clips short.
            self.assertIn("in the 18 passes that follow", unsplit.cannot_finish("qwen3", 1080, 200, 800))
            # A piece sizes its passes by the rate, so its 4000 replacement
            # candidates count: at the generous 21.5% they give 860 clips.
            self.assertIsNone(piece.cannot_finish("qwen3", 1080, 200, 800))
            # 150 of 1080: at the generous 16.5% they give 661 of the 850.
            reason = piece.cannot_finish("qwen3", 1080, 150, 850)
            self.assertIn("150 of 1080 candidate(s) passed the checks in the main pass", reason)
            self.assertIn("not expected to be reached with the 4000 replacement candidates of this piece", reason)
            self.assertNotIn("passes that follow", reason)
            # What counts is what the range has left.
            piece.take_candidates("qwen3", 3000, "fallback0_")
            reason = piece.cannot_finish("qwen3", 1080, 200, 800)
            self.assertIn("with the 1000 replacement candidates of this piece", reason)

    def test_replacement_pass_of_a_piece_is_sized_by_the_acceptance_rate(self):
        with tempfile.TemporaryDirectory() as temporary:
            data_dir = Path(temporary)
            piece = generator.Generator(
                generator_arguments(data_dir, samples=1000, piece_index=0, piece_size=1000)
            )
            unsplit = generator.Generator(generator_arguments(data_dir, samples=1000))
            for instance in (piece, unsplit):
                instance.take_candidates("qwen3", 1080)  # a main pass, of which a quarter is accepted
                instance.actual_counts["qwen3"] = 270
            # 730 clips at 270 of 1080 take 2920 candidates; a tenth more are requested.
            self.assertEqual(piece.pass_candidates("qwen3", 730, "fallback0_"), 3212)
            # An unsplit run, and the main pass of a piece, request the fixed share.
            self.assertEqual(unsplit.pass_candidates("qwen3", 730, "fallback0_"), 789)
            self.assertEqual(piece.pass_candidates("qwen3", 730), 789)
            # Before a clip was accepted there is no rate to go by.
            piece.actual_counts["qwen3"] = 0
            self.assertEqual(piece.pass_candidates("qwen3", 730, "fallback0_"), 789)
            # Never fewer than the fixed share: Pocket's is 20%, and at 119 of
            # 120 accepted the rate asks for 111 candidates.
            piece.take_candidates("pocket", 120)
            piece.actual_counts["pocket"] = 119
            self.assertEqual(piece.pass_candidates("pocket", 100, "fallback0_"), 120)

            # Never more than the range has left: 1000 of its 4000 here.
            piece.take_candidates("qwen3", 3000, "fallback0_")
            piece.actual_counts["qwen3"] = 1020  # of 4080
            self.assertEqual(piece.pass_candidates("qwen3", 500, "fallback1_"), 1000)
            # All that is left is requested as long as it could fill what is
            # missing, even below the fixed share (11 for 10 clips).
            piece.take_candidates("qwen3", 990, "fallback1_")
            self.assertEqual(piece.pass_candidates("qwen3", 10, "fallback2_"), 10)
            # Fewer left than clips are missing: the request no longer fits,
            # and reserving it stops the piece.
            request = piece.pass_candidates("qwen3", 11, "fallback2_")
            self.assertGreater(request, 10)
            with self.assertRaises(generator.GenerationStopped) as stopped:
                piece.take_candidates("qwen3", request, "fallback2_")
            self.assertIn("used up its replacement candidates", str(stopped.exception))
            self.assertEqual(piece.replacements_left("qwen3"), 10)  # the refused request reserved nothing
            self.assertIsNone(unsplit.replacements_left("qwen3"))

    def generate_with_stand_ins(self, passes, **overrides) -> SimpleNamespace:
        """Run generate() with StandInEngine, for a Piper corpus unless
        `engines` names others (None: all that the install provides).

        `passes(number)` says whether a candidate passes the clip check.
        Returns what the run reserved, started and printed, the error it
        ended with, and the manifest of the corpus when it finished.
        `environment` adds variables to those the stand-ins are given.
        Not for `verify_phrase`: the check that is tried before the first
        pass has no stand-in in StandInEngine. Where an interpreter for the
        check is found, StandInEngine refuses to start it; where none is,
        the generator stops the run itself. For that check there is
        PhraseCheckTests.generate_with_clips. Not for the balanced voice mix
        (`child_voice_mix`) either, which StandInEngine refuses.
        """
        with tempfile.TemporaryDirectory() as temporary:
            data_dir = Path(temporary)
            output = io.StringIO()
            ended = manifest = None
            # Qwen3 with an interpreter that is there. Without one the
            # generator would set an environment up by itself, with pip.
            environment = {**self.stand_in_piper(data_dir), "MWW_QWEN_PYTHON": sys.executable}
            environment.update(overrides.pop("environment", {}))
            with patch.dict(os.environ, environment), contextlib.redirect_stdout(output):
                failing = overrides.pop("failing", frozenset())
                kind = overrides.pop("kind", StandInEngine)
                engines = overrides.pop("engines", "piper")
                if engines is not None:
                    overrides["engines"] = engines
                instance = kind(generator_arguments(data_dir, **overrides))
                instance.passes = passes
                instance.failing = failing
                try:
                    instance.generate()
                    manifest = json.loads((instance.output_dir / ".generation_manifest.json").read_text())
                except RuntimeError as error:
                    ended = error
        return SimpleNamespace(
            reserved=instance.reserved, commands=instance.commands, log=output.getvalue(), ended=ended,
            manifest=manifest,
        )

    def test_piece_that_ran_out_of_passes_now_finishes(self):
        # One candidate in four passes. With the fixed share of an unsplit run
        # this piece ended two clips short after its 18 replacement passes,
        # with a quarter of its 4000 replacement candidates unused.
        run = self.generate_with_stand_ins(
            lambda number: number % 4 == 0, samples=1000, piece_index=0, piece_size=1000
        )
        self.assertIsNone(run.ended)
        self.assertEqual(run.manifest["actual_counts"], {"piper": 1000})
        # 263 of the 1050 main candidates pass. The 737 missing clips take
        # 737 * 1050 / 263 = 2942.4 candidates at that rate, and a tenth more.
        self.assertEqual(run.reserved, [("", 0, 1050), ("fallback0_", generator.PIECE_REFILL_FIRST, 3237)])
        self.assertIn(
            "→ piper: 3237 candidate(s) for 737 clip(s): 263 of 1050 were accepted so far, "
            "and this piece has 4000 replacement candidate(s) left",
            run.log,
        )

    def test_piece_whose_main_pass_accepted_nothing_still_draws_its_replacements(self):
        # A piece of a few clips: that none of its first 7 candidates passes
        # can be chance, and the stop rule leaves the piece to try. Here every
        # replacement candidate passes. Piper always filled what was missing;
        # a Qwen3 piece ended after its main pass, the same way on every run.
        for engine in ("qwen3", "piper"):
            with self.subTest(engine=engine):
                run = self.generate_with_stand_ins(
                    lambda number: number >= generator.PIECE_REFILL_FIRST,
                    engines=engine, samples=6, piece_index=0, piece_size=1000,
                )
                self.assertIsNone(run.ended)
                self.assertEqual(run.manifest["actual_counts"], {engine: 6})
                self.assertEqual(
                    [(prefix, first) for prefix, first, _ in run.reserved],
                    [("", 0), ("fallback0_", generator.PIECE_REFILL_FIRST)],
                )

    def test_unsplit_run_of_one_engine_tries_again_after_a_main_pass_without_a_clip(self):
        # None of the 7 candidates for 6 clips passes; every later one does.
        run = self.generate_with_stand_ins(lambda number: number >= 7, engines="qwen3", samples=6)
        self.assertIsNone(run.ended)
        self.assertEqual(run.manifest["actual_counts"], {"qwen3": 6})
        self.assertEqual(run.reserved, [("", 0, 7), ("fallback0_", 7, 7)])

    def test_one_engine_whose_main_pass_shows_no_chance_is_not_asked_again(self):
        # None of 1080 candidates for 1000 clips: the stop rule ends the run
        # before it generates replacements for hours.
        run = self.generate_with_stand_ins(lambda number: False, engines="qwen3", samples=1000)
        self.assertIsInstance(run.ended, generator.GenerationStopped)
        self.assertIn("qwen3: 0 of 1080 candidate(s) passed the checks in the main pass", str(run.ended))
        self.assertEqual(run.reserved, [("", 0, 1080)])

    def test_among_several_engines_one_without_a_clip_leaves_its_share_to_the_others(self):
        # Qwen3 has nothing accepted, Piper everything. Piper fills Qwen3's
        # share; Qwen3 is not asked again, as before.
        class NothingFromQwen3(StandInEngine):
            def qualify_direct_candidates(self, engine, entries, paths, prefix="", **options):
                kept = super().qualify_direct_candidates(engine, entries, paths, prefix, **options)
                return [] if engine == "qwen3" else kept

        run = self.generate_with_stand_ins(lambda number: True, kind=NothingFromQwen3, engines=None, samples=8)
        self.assertIsNone(run.ended)
        self.assertEqual(run.manifest["actual_counts"]["qwen3"], 0)
        self.assertEqual(sum(run.manifest["actual_counts"].values()), 8)
        self.assertRegex(run.log, r"→ Filling \d+ rejected/missing sample\(s\) with piper")
        self.assertNotIn("sample(s) with qwen3", run.log)

    def test_piece_whose_main_pass_shows_no_chance_stops_before_its_replacements(self):
        # One candidate in twenty passes: 53 of the 1050 main candidates. At
        # that rate, taken generously, the 4000 replacement candidates give
        # some 270 of the 947 clips that are missing, so none is generated.
        run = self.generate_with_stand_ins(
            lambda number: number % 20 == 0, samples=1000, piece_index=0, piece_size=1000
        )
        self.assertIsInstance(run.ended, generator.GenerationStopped)
        self.assertIn(
            "piper: 53 of 1050 candidate(s) passed the checks in the main pass. At that rate the "
            "remaining 947 clip(s) are not expected to be reached with the 4000 replacement "
            "candidates of this piece. 53 of 1050 candidate(s) were accepted.",
            str(run.ended),
        )
        self.assertEqual(run.reserved, [("", 0, 1050)])

    def test_piece_stops_when_its_replacement_candidates_are_used_up(self):
        # One candidate in six passes: 4 of the 21 main candidates. The pass
        # that follows wants 93 candidates for the 16 missing clips and gets
        # the 80 this piece of 20 has, of which 13 pass. Three clips stay
        # missing with nothing left to request.
        run = self.generate_with_stand_ins(
            lambda number: number % 6 == 0, samples=20, piece_index=0, piece_size=20
        )
        self.assertIsInstance(run.ended, generator.GenerationStopped)
        self.assertIn(
            "piper: piece 0 has used up its replacement candidates. 17 of 101 candidate(s) were accepted.",
            str(run.ended),
        )
        # Every pass reserved its numbers once; the refused one reserved none.
        self.assertEqual(run.reserved, [("", 0, 21), ("fallback0_", generator.PIECE_REFILL_FIRST, 80)])

    def test_replacement_pass_whose_engine_fails_gives_its_candidates_back(self):
        # One candidate in three passes: 350 of the 1050 main candidates. The
        # pass for the 650 missing clips is sized by that rate, 2145 of the
        # piece's 4000 replacement candidates, and its engine fails. Kept as
        # used, the 1855 that are left would give 618 clips and the piece
        # would stop; given back, the next pass draws the same 2145.
        first = generator.PIECE_REFILL_FIRST
        run = self.generate_with_stand_ins(
            lambda number: number % 3 == 0, samples=1000, piece_index=0, piece_size=1000,
            failing=frozenset({"fallback0_"}),
        )
        self.assertIsNone(run.ended)
        self.assertEqual(run.manifest["actual_counts"], {"piper": 1000})
        self.assertEqual(
            run.reserved, [("", 0, 1050), ("fallback0_", first, 2145), ("fallback1_", first, 2145)]
        )
        # The failure the stand-in was told to make, and no other.
        self.assertIn("piper fallback failed: Command", run.log)
        self.assertIn("returned non-zero exit status 1", run.log)
        # The candidates that were never checked do not count in the rate.
        self.assertIn("2145 candidate(s) for 650 clip(s): 350 of 1050 were accepted so far", run.log)
        self.assertNotIn("350 of 3195", run.log)

    def test_main_pass_of_a_piece_whose_engine_fails_does_not_count_in_the_rate(self):
        # Every second candidate passes, and the engine fails in the main
        # pass: none of its 1050 candidates was checked. The first pass that
        # follows has no rate to go by and requests the fixed share. The
        # second is sized by that pass alone: 475 clips at 525 of 1050 take
        # 950 candidates, and a tenth more. Counted in, the main pass would
        # halve the rate and double the request.
        first = generator.PIECE_REFILL_FIRST
        run = self.generate_with_stand_ins(
            lambda number: number % 2 == 0, samples=1000, piece_index=0, piece_size=1000,
            failing=frozenset({""}),
        )
        self.assertIsNone(run.ended)
        self.assertEqual(run.manifest["actual_counts"], {"piper": 1000})
        self.assertEqual(
            run.reserved, [("", 0, 1050), ("fallback0_", first, 1050), ("fallback1_", first + 1050, 1045)]
        )
        self.assertIn("1045 candidate(s) for 475 clip(s): 525 of 1050 were accepted so far", run.log)
        self.assertNotIn("525 of 2100", run.log)

    def test_piece_whose_engine_failed_in_the_main_pass_reports_only_checked_candidates(self):
        # A Qwen3 piece has nothing to fill it after such a failure, and no
        # pass is added for it: the stage fails and is built again. It ends
        # without counting the 1080 candidates no check saw as not accepted.
        run = self.generate_with_stand_ins(
            lambda number: True, engines="qwen3", samples=1000, piece_index=0, piece_size=1000,
            failing=frozenset({""}),
        )
        self.assertEqual(
            str(run.ended),
            "Only 0 of 1000 samples passed normalization and QA. qwen3: no candidate reached the checks.",
        )
        self.assertEqual(run.reserved, [("", 0, 1080)])
        # Piper fills the piece itself. One candidate in six passes, and the
        # piece uses up its 80 replacement candidates: those are the ones
        # that were checked, not the 21 of the main pass as well.
        run = self.generate_with_stand_ins(
            lambda number: number % 6 == 0, samples=20, piece_index=0, piece_size=20, failing=frozenset({""})
        )
        self.assertIsInstance(run.ended, generator.GenerationStopped)
        self.assertIn(
            "piper: piece 0 has used up its replacement candidates. 13 of 80 candidate(s) were accepted.",
            str(run.ended),
        )

    def test_unsplit_run_whose_engine_failed_reports_only_checked_candidates(self):
        # As in a piece: what no check saw is not counted as not accepted.
        run = self.generate_with_stand_ins(
            lambda number: True, engines="qwen3", samples=1000, failing=frozenset({""})
        )
        self.assertEqual(
            str(run.ended),
            "Only 0 of 1000 samples passed normalization and QA. qwen3: no candidate reached the checks.",
        )
        self.assertEqual(run.reserved, [("", 0, 1080)])
        # Piper fills what is missing itself. No candidate passes, so the run
        # ends short, and it has counted the passes that were checked: the
        # 42 candidates of the main pass are not among them.
        run = self.generate_with_stand_ins(lambda number: False, samples=40, failing=frozenset({""}))
        checked = sum(count for prefix, _, count in run.reserved if prefix)
        self.assertEqual(run.reserved[0], ("", 0, 42))
        self.assertGreater(checked, 0)
        self.assertIn(f"piper: 0 of {checked} candidate(s) were accepted", str(run.ended))

    def test_failed_replacement_pass_of_an_unsplit_run_is_not_counted_in_the_report(self):
        # The give-back is the same in every run. Candidates 0 to 29 pass, the
        # first replacement pass fails, and the run ends short: the report
        # counts the candidates of the passes that reached the check.
        run = self.generate_with_stand_ins(lambda number: number < 30, samples=40, failing=frozenset({"fallback0_"}))
        checked = sum(count for prefix, _, count in run.reserved if prefix != "fallback0_")
        failed = sum(count for prefix, _, count in run.reserved if prefix == "fallback0_")
        self.assertGreater(failed, 0)
        self.assertIn(f"piper: 30 of {checked} candidate(s) were accepted", str(run.ended))

    def test_failed_replacement_pass_of_a_piece_gives_back_its_own_numbers_only(self):
        # Every second candidate of the main pass is accepted, and every
        # fourth of the replacement candidates. The first replacement pass
        # is checked; the second fails and gives its numbers back; the third
        # starts where the second did, not where the first did.
        first = generator.PIECE_REFILL_FIRST
        run = self.generate_with_stand_ins(
            lambda number: number % 2 == 0 if number < first else number % 4 == 0,
            samples=1000, piece_index=0, piece_size=1000, failing=frozenset({"fallback1_"}),
        )
        self.assertEqual(run.reserved[:2], [("", 0, 1050), ("fallback0_", first, 1045)])
        prefix, start, count = run.reserved[2]
        self.assertEqual((prefix, start), ("fallback1_", first + 1045))
        self.assertEqual(run.reserved[3], ("fallback2_", first + 1045, count))

    def test_program_without_a_stand_in_fails_the_run_however_it_ends(self):
        # Inside a pass the generator takes any failure for one of the
        # engine, and the run can go on and even finish.
        class StartsAProgram(StandInEngine):
            def run_balanced_command(self, command, *, batch_flag=None, omni=False):
                if self.reserved[-1][0] == "":
                    generator.run(["a-program", "without-a-stand-in"])

        # Piper fills its share in a later pass and the run finishes. Qwen3
        # alone is not asked again: its run ends short, with an error of the
        # generator's own.
        for engine in ("piper", "qwen3"):
            with self.subTest(engine=engine):
                with self.assertRaises(AssertionError) as raised:
                    self.generate_with_stand_ins(lambda number: True, kind=StartsAProgram, engines=engine, samples=8)
                self.assertIn("no stand-in for: a-program without-a-stand-in", str(raised.exception))

    def test_stand_ins_refuse_the_balanced_mix_before_it_fetches_anything(self):
        from scripts_macos import child_voice_data

        with patch.object(child_voice_data, "download", side_effect=RuntimeError("a download was reached")) as download, \
                self.assertRaises(AssertionError) as raised:
            self.generate_with_stand_ins(lambda number: True, engines=None, samples=40, child_voice_mix="balanced")
        self.assertIn("no stand-in for the balanced voice mix", str(raised.exception))
        download.assert_not_called()

    def test_engine_that_fails_without_a_failed_command_gives_its_candidates_back_too(self):
        # Qwen3's interpreter is not there. Its candidates were reserved
        # before that was found out, and no check saw them.
        with tempfile.TemporaryDirectory() as temporary:
            missing = str(Path(temporary) / "no-python")
            for piece in (dict(piece_index=0, piece_size=8), {}):
                with self.subTest(piece=piece):
                    run = self.generate_with_stand_ins(
                        lambda number: True, engines="qwen3", samples=8,
                        environment={"MWW_QWEN_PYTHON": missing}, **piece
                    )
                    self.assertIn(f"⚠️ qwen3 generation failed: Missing qwen3 Python environment: {missing}", run.log)
                    self.assertEqual(run.reserved, [("", 0, 9)])
                    self.assertEqual(
                        str(run.ended),
                        "Only 0 of 8 samples passed normalization and QA. qwen3: no candidate reached the checks.",
                    )

    def test_engine_whose_program_cannot_be_started_gives_its_candidates_back_too(self):
        # The interpreter is a file and cannot be executed: no command
        # failed, the start itself did (an OSError).
        class CannotBeStarted(StandInEngine):
            def run_balanced_command(self, command, *, batch_flag=None, omni=False):
                raise PermissionError(13, "Permission denied", command[0])

        for piece in (dict(piece_index=0, piece_size=8), {}):
            with self.subTest(piece=piece):
                run = self.generate_with_stand_ins(
                    lambda number: True, kind=CannotBeStarted, engines="qwen3", samples=8, **piece
                )
                self.assertIn("⚠️ qwen3 generation failed: [Errno 13] Permission denied", run.log)
                self.assertEqual(run.reserved, [("", 0, 9)])
                self.assertEqual(
                    str(run.ended),
                    "Only 0 of 8 samples passed normalization and QA. qwen3: no candidate reached the checks.",
                )

    def test_failed_main_pass_in_a_run_with_pocket_is_logged_without_a_promise(self):
        class PiperMainFails(StandInEngine):
            def run_balanced_command(self, command, *, batch_flag=None, omni=False):
                # The cloning check of piper_pocket comes before any pass.
                if "--check-cloning" in command:
                    return
                if "tts_piper_worker.py" in command[1] and self.reserved[-1][0] == "":
                    raise subprocess.CalledProcessError(1, command)

        class Qwen3Fails(StandInEngine):
            def run_balanced_command(self, command, *, batch_flag=None, omni=False):
                if "tts_qwen_mlx_worker.py" in command[1]:
                    raise subprocess.CalledProcessError(1, command)

        pocket = {"MWW_TTS_ENGINES": "qwen3,piper,pocket", "MWW_POCKET_PYTHON": sys.executable}
        # Three engines: Pocket clones the clips of Qwen3, and Qwen3 fills
        # the share of Piper.
        run = self.generate_with_stand_ins(
            lambda number: True, kind=PiperMainFails, engines=None, samples=9, environment=pocket
        )
        self.assertEqual(run.manifest["actual_counts"], {"qwen3": 6, "piper": 0, "pocket": 3})
        self.assertIn("⚠️ piper generation failed: Command", run.log)
        self.assertNotIn("another engine", run.log)
        self.assertNotIn("will fill", run.log)
        # Piper and Pocket: Pocket has no clip to clone, and Piper is asked
        # again for all of it.
        run = self.generate_with_stand_ins(
            lambda number: True, kind=PiperMainFails, engines=None, samples=8, tts_mode="piper_pocket",
            environment=pocket,
        )
        self.assertEqual(run.manifest["actual_counts"], {"piper": 8, "pocket": 0})
        self.assertIn("⚠️ piper generation failed: Command", run.log)
        self.assertIn("→ Filling 8 rejected/missing sample(s) with piper\n", run.log)
        self.assertNotIn("another engine", run.log)
        self.assertIn("⚠️ pocket has only 0 unique accepted carrier(s) for 4 requested take(s).\n", run.log)
        self.assertNotIn("will fill", run.log)
        # Qwen3 and Pocket, and Qwen3 fails: Pocket has no clip to clone
        # and nobody is asked again. No line of the log says otherwise.
        run = self.generate_with_stand_ins(
            lambda number: True, kind=Qwen3Fails, engines="qwen3,pocket", samples=8, environment=pocket
        )
        self.assertIn("Only 0 of 8 samples passed", str(run.ended))
        self.assertEqual(run.reserved, [("", 0, 5), ("", 0, 0)])
        self.assertIn("⚠️ pocket has only 0 unique accepted carrier(s) for 4 requested take(s).\n", run.log)
        self.assertNotIn("will fill", run.log)
        # The other ways Pocket is short of carriers: as a piece, with some
        # carriers, among three engines, and alone (in every later pass too).
        class Qwen3AndPiperMainFail(PiperMainFails):
            def run_balanced_command(self, command, *, batch_flag=None, omni=False):
                if "tts_qwen_mlx_worker.py" in command[1]:
                    raise subprocess.CalledProcessError(1, command)
                super().run_balanced_command(command, batch_flag=batch_flag, omni=omni)

        for line, passes, options in (
            ("0 unique accepted carrier(s) for 4", lambda number: True,
             dict(kind=Qwen3Fails, engines="qwen3,pocket", samples=8, piece_index=0, piece_size=8)),
            ("2 unique accepted carrier(s) for 4", lambda number: number < 2,
             dict(engines="qwen3,pocket", samples=8)),
            ("0 unique accepted carrier(s) for 3", lambda number: True,
             dict(kind=Qwen3AndPiperMainFail, engines=None, samples=9)),
            ("0 unique accepted carrier(s) for 4", lambda number: True,
             dict(engines="pocket", samples=4)),
        ):
            with self.subTest(line=line, options=options):
                run = self.generate_with_stand_ins(passes, environment=pocket, **options)
                self.assertIn(f"⚠️ pocket has only {line} requested take(s).\n", run.log)
                self.assertNotIn("will fill", run.log)
        # Alone, Pocket is asked in all 19 passes and lacks carriers in each.
        self.assertEqual(run.log.count("⚠️ pocket has only 0 unique accepted carrier(s) for 4 requested take(s).\n"), 19)

    def test_failed_main_pass_is_logged_without_a_promise_that_another_engine_fills_it(self):
        class Qwen3Fails(StandInEngine):
            def run_balanced_command(self, command, *, batch_flag=None, omni=False):
                if "tts_qwen_mlx_worker.py" in command[1]:
                    raise subprocess.CalledProcessError(1, command)

        # Among two engines Piper fills the share of Qwen3, and the pass
        # that does it says so.
        run = self.generate_with_stand_ins(lambda number: True, kind=Qwen3Fails, engines=None, samples=8)
        self.assertEqual(run.manifest["actual_counts"], {"qwen3": 0, "piper": 8})
        self.assertIn("⚠️ qwen3 generation failed: Command", run.log)
        self.assertRegex(run.log, r"→ Filling \d+ rejected/missing sample\(s\) with piper\n")
        # Where the main pass of each fails, neither fills the other's
        # share: Piper is asked again for all of it.
        run = self.generate_with_stand_ins(lambda number: True, engines=None, samples=8, failing=frozenset({""}))
        self.assertEqual(run.manifest["actual_counts"], {"qwen3": 0, "piper": 8})
        self.assertIn("⚠️ qwen3 generation failed: Command", run.log)
        self.assertIn("⚠️ piper generation failed: Command", run.log)
        self.assertIn("→ Filling 8 rejected/missing sample(s) with piper\n", run.log)
        self.assertNotIn("another engine", run.log)
        # Alone, Qwen3 has nobody to fill it, and Piper fills its own share,
        # in a piece as in a run that is not split.
        for engine, filled in (("qwen3", False), ("piper", True)):
            for piece in (dict(piece_index=0, piece_size=8), {}):
                with self.subTest(engine=engine, piece=piece):
                    run = self.generate_with_stand_ins(
                        lambda number: True, engines=engine, samples=8, failing=frozenset({""}), **piece
                    )
                    self.assertIn(f"⚠️ {engine} generation failed: Command", run.log)
                    self.assertNotIn("another engine", run.log)
                    self.assertEqual(run.ended is None, filled)

    def test_failed_pass_of_an_unsplit_run_keeps_its_numbers_as_before(self):
        # An unsplit run has no range to use up, and the passes after a
        # failed one go on from the next number.
        run = self.generate_with_stand_ins(
            lambda number: number % 2 == 0, samples=40, failing=frozenset({"fallback0_"})
        )
        self.assertIsNone(run.ended)
        self.assertIn("returned non-zero exit status 1", run.log)
        self.assertEqual(run.reserved[:3], [("", 0, 42), ("fallback0_", 42, 20), ("fallback1_", 62, 20)])

    def test_unsplit_run_requests_the_fixed_share_as_before(self):
        # Every second candidate passes. Each pass requests 5% more than is
        # missing (Piper) and counts on from where the pass before stopped:
        # 42 for 40 clips, 20 for 19, 10 for 9, 5 for 4, 2 for 1.
        run = self.generate_with_stand_ins(lambda number: number % 2 == 0, samples=40)
        self.assertIsNone(run.ended)
        self.assertEqual(run.manifest["actual_counts"], {"piper": 40})
        self.assertEqual(
            run.reserved,
            [("", 0, 42), ("fallback0_", 42, 20), ("fallback1_", 62, 10), ("fallback2_", 72, 5), ("fallback3_", 77, 2)],
        )
        self.assertNotIn("accepted so far", run.log)  # the line a piece prints for a pass it sized

    def test_piper_is_started_at_the_numbers_its_pass_reserved(self):
        # Piper's worker picks speakers and settings by the position in its
        # plan. Started at 0 in every pass, all pieces and all replacement
        # passes would draw the same ones.
        def asked(command: list[str]) -> tuple[int, ...]:
            return tuple(int(command[command.index(option) + 1]) for option in ("--start-index", "--max-samples"))

        replacements = generator.PIECE_REFILL_FIRST + 2 * 4000
        cases = [
            # Piece 2 of a corpus in pieces of 1000: its main range, then its replacement range.
            (dict(samples=1000, piece_index=2, piece_size=1000),
             [("", 2100, 1050), ("fallback0_", replacements, 1045)]),
            # A run that is not split counts on.
            (dict(samples=40), [("", 0, 42), ("fallback0_", 42, 20), ("fallback1_", 62, 10)]),
        ]
        for options, reserved in cases:
            with self.subTest(options=options):
                run = self.generate_with_stand_ins(lambda number: number % 2 == 0, **options)
                self.assertEqual(run.reserved[:len(reserved)], reserved)
                self.assertEqual(
                    [asked(command) for command in run.commands],
                    [(first, count) for _, first, count in run.reserved],
                )

    def test_stop_in_any_pass_ends_the_run_in_that_pass(self):
        # No candidate passes, and a run of a few clips is left to try every
        # pass it has: the main pass, six that fill and twelve that recover.
        # A stop, here of the clip check, ends it in the pass that raised it.
        # Taken for a failure of the engine it would be logged, and the next
        # pass would start.
        class CheckStops(StandInEngine):
            stops_in = ""

            def qualify_direct_candidates(self, engine, entries, paths, prefix="", **options):
                if prefix == self.stops_in:
                    raise generator.GenerationStopped(f"the check cannot run in {prefix or 'the main pass'}")
                return super().qualify_direct_candidates(engine, entries, paths, prefix, **options)

        for stops_in, earlier in (("", 0), ("fallback0_", 1), ("recovery0_", 7)):
            with self.subTest(stops_in=stops_in):
                CheckStops.stops_in = stops_in
                run = self.generate_with_stand_ins(lambda number: False, kind=CheckStops, samples=6)
                self.assertIsInstance(run.ended, generator.GenerationStopped)
                self.assertEqual(str(run.ended), f"the check cannot run in {stops_in or 'the main pass'}")
                self.assertEqual([prefix for prefix, _, _ in run.reserved[earlier:]], [stops_in])
                self.assertNotIn("failed", run.log)

    def test_engine_restriction_filters_the_modes_engines(self):
        with tempfile.TemporaryDirectory() as temporary:
            data_dir = Path(temporary)
            instance = generator.Generator(generator_arguments(data_dir, engines="qwen3"))
            self.assertEqual(instance.engines(), ["qwen3"])
            with patch.dict(os.environ, {"MWW_TTS_ENGINES": "qwen3,piper"}):
                packaged = generator.Generator(generator_arguments(data_dir))
                self.assertEqual(packaged.engines(), ["qwen3"])  # no Piper model here
                message, fatal = packaged.engine_selection_message()
                self.assertIn("pocket not used", message)
                self.assertFalse(fatal)

    def test_mode_that_needs_a_missing_engine_is_fatal(self):
        with tempfile.TemporaryDirectory() as temporary:
            with patch.dict(os.environ, {"MWW_TTS_ENGINES": "qwen3,piper"}):
                instance = generator.Generator(generator_arguments(Path(temporary), tts_mode="piper_pocket"))
                message, fatal = instance.engine_selection_message()
        self.assertTrue(fatal)
        self.assertIn("needs Pocket TTS", message)

    def test_signature_holds_the_piece_not_a_running_counter(self):
        with tempfile.TemporaryDirectory() as temporary:
            data_dir = Path(temporary)
            plain = generator.Generator(generator_arguments(data_dir)).signature()
            instance = generator.Generator(
                generator_arguments(data_dir, samples=4, piece_index=3, piece_size=4, verify_phrase=True)
            )
            before = instance.signature()
            instance.take_candidates("qwen3", 4)
            instance.take_candidates("qwen3", 2, "r1_")
            after = instance.signature()
        self.assertNotIn("piece", plain)
        self.assertNotIn("phrase_verified", plain)
        self.assertNotIn("candidate_offset", before)
        self.assertEqual(before["piece"], {"index": 3, "size": 4})
        self.assertTrue(before["phrase_verified"])
        self.assertEqual(before, after)

    def test_finished_corpus_is_recognised_by_a_later_run(self):
        with tempfile.TemporaryDirectory() as temporary:
            data_dir = Path(temporary)
            model = data_dir / "elsewhere" / "voice.pt"
            model.parent.mkdir()
            model.write_bytes(b"model fixture")
            first = generator.Generator(generator_arguments(data_dir, samples=2, piper_models=[str(model)]))
            first.take_candidates("piper", 5)  # what a real run does before it writes the manifest
            first.output_dir.mkdir(parents=True)
            for index in range(2):
                write_wav(first.output_dir / f"{index}.wav", bytes([index + 1, 0]) * 80)
            manifest = first.output_dir / ".generation_manifest.json"
            manifest.write_text(json.dumps({"signature": first.signature()}))

            later = generator.Generator(generator_arguments(data_dir, samples=2, piper_models=[str(model)]))
            self.assertTrue(later.cache_hit())
            self.assertEqual(later.signature()["models"]["piper"], ["voice.pt"])

            # A manifest written when the model was recorded by its full path.
            recorded = first.signature()
            recorded["models"]["piper"] = ["/nix/store/00000000000000000000000000000000-piper/models/voice.pt"]
            manifest.write_text(json.dumps({"signature": recorded}))
            self.assertTrue(later.cache_hit())

            other = generator.Generator(generator_arguments(data_dir, samples=3, piper_models=[str(model)]))
            self.assertFalse(other.cache_hit())

    def test_dry_run_without_engines_reports_instead_of_raising(self):
        with tempfile.TemporaryDirectory() as temporary:
            data_dir = Path(temporary)
            status, output = run_generator(
                "hey tater", "--tts-mode", "piper", "--child-voice-mix", "off",
                "--data-dir", str(data_dir), "--output-dir", str(data_dir / "samples"), "--dry-run",
            )
        report = json.loads(output)
        self.assertEqual(status, 1)
        self.assertEqual(report["plan"], {})
        self.assertFalse(report["piper_available"])
        self.assertIn("No TTS engine is available", report["error"])

    def test_dry_run_names_engines_the_install_lacks_and_stays_json(self):
        with tempfile.TemporaryDirectory() as temporary:
            data_dir = Path(temporary)
            status, output = run_generator(
                "hey tater", "--child-voice-mix", "off", "--samples", "8", "--data-dir", str(data_dir),
                "--output-dir", str(data_dir / "samples"), "--dry-run",
                environment={"MWW_TTS_ENGINES": "qwen3,piper"},
            )
        report = json.loads(output)
        self.assertEqual(status, 0)
        self.assertEqual(report["engines_not_provided"], ["pocket"])
        self.assertIn("pocket not used", report["warning"])
        self.assertEqual(report["plan"], {"qwen3": 8})

    def stand_in_piper(self, folder: Path) -> dict[str, str]:
        """Environment in which Piper counts as installed and Qwen3 as provided."""
        root = folder / "piper"
        (root / "models").mkdir(parents=True)
        (root / "models" / "en_US-libritts_r-medium.pt").touch()
        (root / "generate_samples.py").touch()
        return {
            "MWW_PIPER_ROOT": str(root),
            "MWW_PIPER_PYTHON": sys.executable,
            "MWW_TTS_ENGINES": "qwen3,piper",
        }

    def test_dry_run_reports_a_mix_the_selected_engines_cannot_make(self):
        with tempfile.TemporaryDirectory() as temporary:
            data_dir = Path(temporary)
            arguments = (
                "hey tater", "--samples", "10", "--engines", "piper", "--data-dir", str(data_dir),
                "--output-dir", str(data_dir / "samples"), "--dry-run",
            )
            environment = self.stand_in_piper(data_dir)
            status, output = run_generator(*arguments, "--child-voice-mix", "balanced", environment=environment)
            off_status, off_output = run_generator(*arguments, "--child-voice-mix", "off", environment=environment)
        report = json.loads(output)
        self.assertEqual(status, 1)
        self.assertEqual(report["plan"], {})
        self.assertTrue(report["piper_available"])
        self.assertIn("needs Qwen3 or Pocket TTS", report["error"])
        self.assertIn("--child-voice-mix off", report["error"])
        self.assertEqual(off_status, 0)
        self.assertEqual(json.loads(off_output)["plan"], {"piper": 10})

    def test_dry_run_and_real_run_refuse_piper_pocket_without_pocket_alike(self):
        cases = [
            # What leaves Pocket out: --engines, the install, the language.
            (["--engines", "piper"], "", "but --engines piper leaves it out. Add pocket to --engines"),
            ([], "qwen3,piper", "but this install provides only piper, qwen3 (MWW_TTS_ENGINES)"),
            (["--engines", "piper"], "qwen3,piper", "but this install provides only piper, qwen3 (MWW_TTS_ENGINES)"),
            (["--language", "ja"], "", "which is not available for language=ja"),
            # With the balanced mix only the question generate() asks first gives this sentence.
            (["--engines", "piper", "--child-voice-mix", "balanced"], "", "but --engines piper leaves it out"),
        ]
        for extra, provided, cause in cases:
            with self.subTest(extra=extra, provided=provided), tempfile.TemporaryDirectory() as temporary:
                data_dir = Path(temporary)
                arguments = (
                    "hey tater", "--tts-mode", "piper_pocket", "--child-voice-mix", "off", "--samples", "10",
                    "--data-dir", str(data_dir), "--output-dir", str(data_dir / "samples"), *extra,
                )
                environment = {**self.stand_in_piper(data_dir), "MWW_TTS_ENGINES": provided}
                status, output = run_generator(*arguments, "--dry-run", environment=environment)
                report = json.loads(output)
                self.assertEqual(status, 1)
                self.assertEqual(report["plan"], {})
                self.assertIn(f"--tts-mode piper_pocket needs Pocket TTS, {cause}", report["error"])
                # The real run stops with the same sentence, and starts nothing before it does.
                with patch.object(generator, "run") as started, \
                        patch.object(generator.subprocess, "run") as started_directly, \
                        self.assertRaises(SystemExit) as stopped:
                    run_generator(*arguments, environment=environment)
                self.assertEqual(str(stopped.exception), f"❌ {report['error']}")
                started.assert_not_called()
                started_directly.assert_not_called()

        # A caller that starts at the Pocket check is refused there too, before Pocket is set up.
        with tempfile.TemporaryDirectory() as temporary:
            data_dir = Path(temporary)
            with patch.dict(os.environ, {**self.stand_in_piper(data_dir), "MWW_TTS_ENGINES": ""}), \
                    patch.object(generator, "run") as started, \
                    self.assertRaises(generator.GenerationStopped) as stopped:
                generator.Generator(
                    generator_arguments(data_dir, tts_mode="piper_pocket", engines="piper")
                ).preflight_pocket_cloning()
            self.assertIn("but --engines piper leaves it out", str(stopped.exception))
            started.assert_not_called()

        # With Pocket among the engines in use the mode is planned as before.
        with tempfile.TemporaryDirectory() as temporary:
            data_dir = Path(temporary)
            status, output = run_generator(
                "hey tater", "--tts-mode", "piper_pocket", "--child-voice-mix", "off", "--samples", "10",
                "--engines", "piper,pocket", "--data-dir", str(data_dir),
                "--output-dir", str(data_dir / "samples"), "--dry-run",
                environment={**self.stand_in_piper(data_dir), "MWW_TTS_ENGINES": ""},
            )
        report = json.loads(output)
        self.assertEqual(status, 0)
        self.assertEqual(report["plan"], {"piper": 5, "pocket": 5})
        self.assertNotIn("error", report)

    def test_dry_run_and_real_run_say_alike_that_no_engine_is_left(self):
        # Piper is the only engine of this mode, and --engines leaves it out.
        with tempfile.TemporaryDirectory() as temporary:
            data_dir = Path(temporary)
            arguments = (
                "hey tater", "--tts-mode", "piper", "--engines", "pocket", "--child-voice-mix", "off",
                "--samples", "10", "--data-dir", str(data_dir), "--output-dir", str(data_dir / "samples"),
            )
            environment = {**self.stand_in_piper(data_dir), "MWW_TTS_ENGINES": ""}
            status, output = run_generator(*arguments, "--dry-run", environment=environment)
            report = json.loads(output)
            self.assertEqual(status, 1)
            self.assertEqual(report["plan"], {})
            sentence = "No TTS engine is available for language=en mode=piper."
            self.assertIn(sentence, report["error"])
            # One line and no traceback, as for every expected way to stop.
            with patch.object(generator, "run") as started, self.assertRaises(SystemExit) as stopped:
                run_generator(*arguments, environment=environment)
            self.assertEqual(str(stopped.exception), f"❌ {sentence}")
            started.assert_not_called()

    def test_mix_the_engines_cannot_make_stops_before_anything_is_fetched(self):
        balanced = importlib.import_module("scripts_macos.tts_balanced")
        with tempfile.TemporaryDirectory() as temporary:
            data_dir = Path(temporary)
            with patch.dict(os.environ, self.stand_in_piper(data_dir)), \
                    patch.object(balanced, "prepare_pool") as prepare_pool, \
                    contextlib.redirect_stdout(io.StringIO()), \
                    self.assertRaises(generator.GenerationStopped) as stopped:
                instance = generator.Generator(
                    generator_arguments(data_dir, engines="piper", child_voice_mix="balanced")
                )
                self.assertEqual(instance.engines(), ["piper"])
                instance.generate()
        self.assertIn("needs Qwen3 or Pocket TTS", str(stopped.exception))
        prepare_pool.assert_not_called()

    def test_run_that_would_just_finish_is_not_stopped_early(self):
        with tempfile.TemporaryDirectory() as temporary:
            instance = generator.Generator(generator_arguments(Path(temporary), samples=50000))
            # 40% of a 50,000-clip Piper pass accepted: the 18 passes that
            # follow are projected to end about one clip short. Simulated,
            # two such runs in five finish, so the run is left to try.
            self.assertIsNone(instance.cannot_finish("piper", 52500, 21000, 29000))
            # 34% accepted: projected to end about ten clips short.
            reason = instance.cannot_finish("piper", 52500, 17850, 32150)
        self.assertIn("are not expected to be reached in the 18 passes that follow", reason)
        self.assertIn("would still be missing", reason)

    def test_arguments_that_cannot_work_are_refused_before_anything_runs(self):
        with tempfile.TemporaryDirectory() as temporary:
            common = ["hey tater", "--child-voice-mix", "off", "--data-dir", temporary,
                      "--output-dir", str(Path(temporary) / "samples"), "--dry-run"]
            cases = [
                (["--piece-index", "1"], {}, "go together"),
                (["--piece-index", "-1", "--piece-size", "4", "--samples", "4"], {}, "must not be negative"),
                (["--piece-index", "0", "--piece-size", "0", "--samples", "1"], {}, "--piece-size must be positive"),
                (["--piece-index", "0", "--piece-size", "4", "--samples", "5"], {}, "must not exceed --piece-size"),
                (["--piece-index", "0", "--piece-size", "4", "--samples", "4", "--child-voice-mix", "balanced"], {},
                 "A piece is generated with --child-voice-mix off"),
                (["--engines", "sing"], {}, "comma-separated list"),
                (["--engines", "pocket"], {"MWW_TTS_ENGINES": "qwen3,piper"}, "this install provides only"),
            ]
            for extra, environment, expected in cases:
                with self.subTest(extra=extra), self.assertRaises(SystemExit) as stopped:
                    run_generator(*common, *extra, environment=environment)
                self.assertIn(expected, str(stopped.exception))

    def write_piece(self, piece: Path, payloads: list[bytes], requested: int | None = None) -> None:
        piece.mkdir()
        for index, payload in enumerate(payloads):
            write_wav(piece / f"{index}.wav", payload)
        signature = {"engines": ["piper"], "samples": len(payloads) if requested is None else requested}
        (piece / ".generation_manifest.json").write_text(json.dumps({"signature": signature}))

    def join(self, *arguments: str) -> tuple[int, str]:
        errors = io.StringIO()
        with patch.object(sys, "argv", ["merge_tts_chunks.py", *arguments]), \
                contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(errors):
            return merge.main(), errors.getvalue()

    def test_pieces_join_in_order_without_repeated_audio(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.write_piece(root / "first", [b"\x01\x00" * 80, b"\x02\x00" * 80])
            self.write_piece(root / "second", [b"\x02\x00" * 80, b"\x03\x00" * 80])
            status, _ = self.join("--output", str(root / "joined"), str(root / "first"), str(root / "second"))
            self.assertEqual(status, 0)
            joined = root / "joined"
            self.assertEqual(sorted(path.name for path in joined.glob("*.wav")),
                             ["0.wav", "1.wav", "2.wav"])
            self.assertEqual((joined / "2.wav").read_bytes(), (root / "second" / "1.wav").read_bytes())
            manifest = json.loads((joined / ".generation_manifest.json").read_text())
        self.assertEqual(manifest["samples"], 3)
        self.assertEqual(manifest["duplicates_left_out"], 1)
        self.assertEqual([piece["clips"] for piece in manifest["pieces"]], [[0, 2], [2, 3]])

    def test_join_fails_when_the_count_is_not_the_one_asked_for(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.write_piece(root / "full", [b"\x01\x00" * 80, b"\x02\x00" * 80])
            self.write_piece(root / "short", [b"\x03\x00" * 80], requested=2)
            self.write_piece(root / "repeating", [b"\x01\x00" * 80, b"\x04\x00" * 80])
            pieces = [str(root / name) for name in ("full", "short", "repeating")]
            status, errors = self.join("--output", str(root / "joined"), "--expect", "6", *pieces)
            self.assertEqual(status, 1)
            self.assertIn("Expected 6 clip(s), joined 4.", errors)
            self.assertIn("short: 1 clip(s) of 2 requested", errors)
            self.assertIn("repeating: 2 clip(s) of 2 requested, 1 of them already in an earlier piece", errors)
            self.assertNotIn("full:", errors)
            self.assertFalse((root / "joined" / ".generation_manifest.json").exists())
            status, _ = self.join("--output", str(root / "counted"), "--expect", "4", *pieces)
            self.assertEqual(status, 0)

    def test_joined_folder_does_not_name_a_store_path(self):
        store_hash = "0123456789abcdfghijklmnpqrsvwxyz"
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            piece = root / f"{store_hash}-tts-hey-tater-piper-0"
            self.write_piece(piece, [b"\x01\x00" * 80])
            status, _ = self.join("--output", str(root / "joined"), "--expect", "1", str(piece))
            manifest = (root / "joined" / ".generation_manifest.json").read_text()
        self.assertEqual(status, 0)
        self.assertNotIn(store_hash, manifest)
        self.assertEqual(json.loads(manifest)["pieces"][0]["source"], "tts-hey-tater-piper-0")

    def test_clips_of_a_piece_are_joined_in_the_order_of_their_numbers(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            # Twelve clips, each ending in its own number. By name, 10.wav and
            # 11.wav come before 2.wav.
            self.write_piece(root / "piece", [bytes([number]) * 160 for number in range(12)])
            status, _ = self.join("--output", str(root / "joined"), str(root / "piece"))
            self.assertEqual(status, 0)
            order = [(root / "joined" / f"{number}.wav").read_bytes()[-1] for number in range(12)]
        self.assertEqual(order, list(range(12)))

    def test_join_fails_when_the_pieces_hold_no_clip(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.write_piece(root / "first", [])
            self.write_piece(root / "second", [])
            status, errors = self.join("--output", str(root / "joined"), str(root / "first"), str(root / "second"))
            # The stage passes --expect and fails there. Called by hand without
            # it, the join must still not end with status 0, and must not leave
            # what looks like the record of a finished join.
            self.assertEqual(status, 1)
            self.assertIn("No clips to join.", errors)
            self.assertEqual(list((root / "joined").iterdir()), [])

    def test_join_does_not_write_into_a_folder_that_is_already_there(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.write_piece(root / "piece", [b"\x01\x00" * 80])
            # Clips an earlier join left there would pass for clips of this one.
            (root / "joined").mkdir()
            write_wav(root / "joined" / "5.wav", b"\x05\x00" * 80)
            status, errors = self.join("--output", str(root / "joined"), str(root / "piece"))
            self.assertEqual(status, 1)
            self.assertIn(f"{root / 'joined'} is already there", errors)
            self.assertEqual([path.name for path in (root / "joined").iterdir()], ["5.wav"])
            # An empty folder is there as well, and so is a link that leads
            # nowhere: neither is written into or through.
            (root / "empty").mkdir()
            (root / "link").symlink_to(root / "nowhere")
            # A file is there too, and a link to a folder that is.
            (root / "file").write_text("no folder")
            (root / "to-folder").symlink_to(root / "empty")
            for name in ("empty", "link", "file", "to-folder"):
                with self.subTest(name=name):
                    status, errors = self.join("--output", str(root / name), str(root / "piece"))
                    self.assertEqual(status, 1)
                    self.assertIn(f"{root / name} is already there", errors)
            self.assertEqual(list((root / "empty").iterdir()), [])
            self.assertFalse((root / "nowhere").exists())
            self.assertEqual((root / "file").read_text(), "no folder")

    def test_join_says_what_is_in_the_way_of_a_folder_it_cannot_make(self):
        # The output is not there; a name above it is, and is no folder.
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.write_piece(root / "piece", [b"\x01\x00" * 80])
            (root / "link").symlink_to(root / "nowhere")
            (root / "file").write_text("no folder")
            # Directly above the output, and further up.
            for name, below in ((name, below) for name in ("link", "file") for below in ("joined", "below/joined")):
                with self.subTest(name=name, below=below):
                    output = root / name / below
                    status, errors = self.join("--output", str(output), str(root / "piece"))
                    self.assertEqual(status, 1)
                    self.assertIn(f"{output} cannot be made: {root / name} is there and is no folder.", errors)
                    self.assertNotIn("already there", errors)
            self.assertFalse((root / "nowhere").exists())

    @unittest.skipIf(os.geteuid() == 0, "root may write into every folder")
    def test_join_leaves_an_error_that_means_something_else_as_it_is(self):
        # A folder above the output is there and is a folder; it cannot be
        # written to. Neither message of the join is true of it.
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.write_piece(root / "piece", [b"\x01\x00" * 80])
            (root / "closed").mkdir()
            (root / "closed").chmod(0o555)
            try:
                with self.assertRaises(PermissionError):
                    self.join("--output", str(root / "closed" / "joined"), str(root / "piece"))
                self.assertEqual(sorted(path.name for path in root.iterdir()), ["closed", "piece"])
            finally:
                (root / "closed").chmod(0o755)


class PhraseCheckTests(unittest.TestCase):
    def run_qa(self, root: Path, *extra: str, language: str = "en", transcriber=None) -> None:
        (root / "in.jsonl").write_text("")
        argv = ["tts_reference_qa.py", "--input-jsonl", str(root / "in.jsonl"),
                "--output-jsonl", str(root / "out.jsonl"), "--phrase", "hey tater",
                "--language", language, "--download-root", str(root / "models"), *extra]
        silero = types.ModuleType("silero_vad")
        silero.load_silero_vad = lambda **_: None
        # None in sys.modules makes the import fail, as on a machine without the package.
        modules = {"silero_vad": silero, "faster_whisper": transcriber,
                   "faster_whisper.tokenizer": transcriber and transcriber.tokenizer}
        with patch.object(sys, "argv", argv), patch.dict(sys.modules, modules), \
                contextlib.redirect_stdout(io.StringIO()):
            reference_qa.main()

    def test_requested_phrase_check_stops_when_it_cannot_run(self):
        with tempfile.TemporaryDirectory() as temporary:
            with self.assertRaises(SystemExit) as stopped:
                self.run_qa(Path(temporary))
        self.assertIn("faster-whisper cannot be imported", str(stopped.exception))

    def test_speech_only_does_not_need_the_transcriber(self):
        with tempfile.TemporaryDirectory() as temporary:
            self.run_qa(Path(temporary), "--speech-only")

    def test_required_phrase_check_stops_for_a_language_the_transcriber_lacks(self):
        transcriber = types.ModuleType("faster_whisper")
        transcriber.tokenizer = types.ModuleType("faster_whisper.tokenizer")
        transcriber.tokenizer._LANGUAGE_CODES = ("en", "ja")
        with tempfile.TemporaryDirectory() as temporary:
            with self.assertRaises(SystemExit) as stopped:
                self.run_qa(Path(temporary), "--require-phrase-check", language="xx", transcriber=transcriber)
        self.assertIn("Whisper has no language 'xx'", str(stopped.exception))

    def test_japanese_phrase_is_the_same_in_either_kana(self):
        # Whisper writes one clip in hiragana, in katakana or in both.
        for heard in ("はい、じゃーびす", "ハイ、ジャービス", "はい、ジャービス!", "はい!じゃーびす!", "ﾊｲ､ｼﾞｬｰﾋﾞｽ"):
            for phrase in ("ハイ、ジャービス", "はい、じゃーびす"):
                with self.subTest(heard=heard, phrase=phrase):
                    self.assertTrue(reference_qa.transcript_matches_phrase(heard, phrase))
                    self.assertEqual(reference_qa.phrase_similarity(heard, phrase), 1.0)
        self.assertTrue(reference_qa.transcript_matches_phrase("じゃーびす", "ジャービス"))
        # The phrase's letters do not reach the ends of KATAKANA_OF_HIRAGANA.
        # These do: its first and last letter, ぁ and ゖ, and the two iteration
        # marks. ん is the last letter in common use.
        self.assertEqual(reference_qa.normalize_text("ぁんゖゝゞ"), "ァンヶヽヾ")
        # Another word is still another word.
        for heard in ("サービス", "じゃーじ", "こんにちは", ""):
            with self.subTest(heard=heard):
                self.assertFalse(reference_qa.transcript_matches_phrase(heard, "ジャービス"))
        self.assertFalse(reference_qa.transcript_matches_phrase("はい、こんにちは", "ハイ、ジャービス"))
        # Nothing changes for a phrase in Latin letters.
        self.assertTrue(reference_qa.transcript_matches_phrase("Hey, Tater.", "hey tater"))
        self.assertFalse(reference_qa.transcript_matches_phrase("Hater.", "hey tater"))

    def test_generation_stops_when_the_check_cannot_run(self):
        with tempfile.TemporaryDirectory() as temporary:
            instance = generator.Generator(generator_arguments(Path(temporary), verify_phrase=True))
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()), \
                    self.assertRaises(generator.GenerationStopped) as stopped:
                instance.run_speech_check(["/usr/bin/false"], Path(temporary) / "none.jsonl")
        self.assertIn("The speech check could not run", str(stopped.exception))

    class EngineWithClips(StandInEngine):
        """StandInEngine whose clips go to the generator's own clip check.

        Every pass leaves a file per candidate (Piper's are named by number),
        so the check has clips to ask about. The program it would start is
        not started: `run_program` answers in its place, accepts the clips
        `passes` lets through, and is listed in `commands` among the
        commands of the engine, in the order of the run.
        """

        def run_balanced_command(self, command, *, batch_flag=None, omni=False):
            super().run_balanced_command(command, batch_flag=batch_flag, omni=omni)
            _, start, count = self.reserved[-1]
            for number in range(start, start + count):
                (Path(command[command.index("--output-dir") + 1]) / f"{number}.wav").touch()

        qualify_direct_candidates = generator.Generator.qualify_direct_candidates

        def run_program(self, command, env=None):
            self.commands.append(list(command))
            asked = Path(command[command.index("--input-jsonl") + 1]).read_text().splitlines()
            results = [
                {"id": clip["id"], "accepted": self.passes(int(clip["id"])),
                 "semantic_checked": "--speech-only" not in command}
                for clip in map(json.loads, asked)
            ]
            Path(command[command.index("--output-jsonl") + 1]).write_text(
                "".join(json.dumps(result) + "\n" for result in results)
            )

    def generate_with_clips(self, passes=lambda number: True, **options) -> SimpleNamespace:
        """generate() as the corpus tests run it, for a Piper corpus that
        EngineWithClips makes. The check finds an interpreter, this one,
        unless `environment` says otherwise.
        """
        options.setdefault("kind", self.EngineWithClips)
        options.setdefault("environment", {"MWW_TTS_QA_PYTHON": sys.executable})
        return CorpusPieceTests().generate_with_stand_ins(passes, **options)

    def test_generation_stops_when_the_checks_interpreter_is_missing(self):
        with tempfile.TemporaryDirectory() as temporary:
            absent = {
                "MWW_TTS_QA_PYTHON": "",
                "REC_VENV_DIR": str(Path(temporary) / "no-recorder"),
                "WAKEWORD_TRAINER_SUPPORT_DIR": str(Path(temporary) / "no-support"),
            }
            run = self.generate_with_clips(environment=absent)
        # GenerationStopped is what generate() passes on instead of logging
        # a failure of the engine and filling its share in another pass.
        self.assertIsInstance(run.ended, generator.GenerationStopped)
        self.assertIn("Reference QA requires", str(run.ended))
        self.assertEqual(run.reserved, [("", 0, 9)])
        self.assertNotIn("failed", run.log)

    def test_generation_stops_at_the_first_check_that_cannot_run(self):
        def fails(self, command, env=None):
            raise subprocess.CalledProcessError(1, command)

        def cannot_be_started(self, command, env=None):
            raise PermissionError(13, "Permission denied", command[0])

        def leaves_no_results(self, command, env=None):
            pass

        def leaves_results_that_cannot_be_read(self, command, env=None):
            Path(command[command.index("--output-jsonl") + 1]).write_text("Traceback (most recent call last):\n")

        for way in (fails, cannot_be_started, leaves_no_results, leaves_results_that_cannot_be_read):
            class Engine(self.EngineWithClips):
                run_program = way

            # With the phrase check that is the one before the first clip;
            # without it, the check of the first pass. No pass follows.
            for verify_phrase, reserved in ((True, []), (False, [("", 0, 9)])):
                with self.subTest(way=way.__name__, verify_phrase=verify_phrase):
                    run = self.generate_with_clips(kind=Engine, verify_phrase=verify_phrase)
                    self.assertIsInstance(run.ended, generator.GenerationStopped)
                    self.assertIn("The speech check could not run", str(run.ended))
                    self.assertEqual(run.reserved, reserved)
                    self.assertNotIn("failed", run.log)

    def test_phrase_check_is_tried_before_the_first_pass_and_asked_of_every_pass(self):
        # Candidates 0 to 48 are rejected: the main pass, the six passes that
        # fill in and the first recovery pass each have their clips checked.
        for verify_phrase in (True, False):
            with self.subTest(verify_phrase=verify_phrase):
                run = self.generate_with_clips(lambda number: number >= 49, samples=6, verify_phrase=verify_phrase)
                self.assertIsNone(run.ended)
                self.assertEqual(run.manifest["qa"]["phrase_verified"], verify_phrase)
                programs = [Path(command[1]).name for command in run.commands]
                checks = [command for command in run.commands if command[1].endswith("tts_reference_qa.py")]
                if verify_phrase:
                    # Tried on no clips, before the first clip is made.
                    self.assertEqual(programs.pop(0), "tts_reference_qa.py")
                    self.assertIn("--require-phrase-check", checks.pop(0))
                self.assertEqual(programs, ["tts_piper_worker.py", "tts_reference_qa.py"] * 8)
                # Without the phrase check a clip is checked for speech only.
                self.assertEqual(["--speech-only" in check for check in checks], [not verify_phrase] * 8)

    def test_clips_whose_words_were_not_checked_are_refused(self):
        with tempfile.TemporaryDirectory() as temporary:
            data_dir = Path(temporary)
            instance = generator.Generator(generator_arguments(data_dir, verify_phrase=True))
            instance.build_dir.mkdir(parents=True)
            clip = data_dir / "qwen3_0000000.wav"
            write_wav(clip, b"\x01\x00" * 80)
            unchecked = [{"id": clip.stem, "accepted": True, "semantic_checked": False}]
            with patch.object(instance, "run_speech_check", return_value=unchecked), \
                    patch.object(instance, "_reference_qa_python", return_value=Path(sys.executable)), \
                    self.assertRaises(generator.GenerationStopped) as stopped:
                instance.qualify_direct_candidates("qwen3", [{"id": clip.stem}], [clip], semantic=True)
        self.assertIn("Phrase verification is unavailable", str(stopped.exception))


class AcceleratorLockTests(unittest.TestCase):
    def open_lock(self, path: Path):
        with patch.dict(os.environ, {"MWW_TTS_LOCK_FILE": str(path)}):
            return generator.open_accelerator_lock(path.parent)

    def test_shared_lock_is_created_usable_by_every_user(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "accelerator.lock"
            with self.open_lock(path):
                self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o666)

    def test_existing_lock_keeps_its_mode(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "accelerator.lock"
            path.write_text("")
            path.chmod(0o600)
            with self.open_lock(path):
                self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o600)

    def test_link_in_place_of_the_lock_is_refused(self):
        with tempfile.TemporaryDirectory() as temporary:
            target = Path(temporary) / "someone-elses-file"
            target.write_text("keep")
            target.chmod(0o600)
            link = Path(temporary) / "accelerator.lock"
            link.symlink_to(target)
            with self.assertRaises(SystemExit) as stopped:
                self.open_lock(link)
            self.assertIn("Cannot open the accelerator lock", str(stopped.exception))
            self.assertEqual(stat.S_IMODE(target.stat().st_mode), 0o600)
            self.assertEqual(target.read_text(), "keep")

    def test_waiting_run_says_that_it_waits(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "accelerator.lock"
            with self.open_lock(path) as holder, self.open_lock(path) as waiter:
                fcntl.flock(holder.fileno(), fcntl.LOCK_EX)
                seconds = iter(range(100))

                def release_after_three_checks(_):
                    if next(seconds) == 2:
                        fcntl.flock(holder.fileno(), fcntl.LOCK_UN)

                output = io.StringIO()
                with patch.object(generator.time, "sleep", release_after_three_checks), \
                        contextlib.redirect_stdout(output), contextlib.redirect_stderr(output):
                    generator.wait_for_accelerator(waiter, interval=2.0)
        self.assertIn("Waiting for the Apple accelerator", output.getvalue())
        self.assertIn("Still waiting", output.getvalue())


LOOP_FIXTURE = '''
def train(model, config, data_processor):
    optimizer = config["optimizer"]
    training_steps_max = sum(config["training_steps"])

    best_minimization_quantity = 10000
    best_maximization_quantity = 0.0
    best_no_faph_cutoff = 1.0

    for training_step in range(1, training_steps_max + 1):
        config["steps"].append((training_step, best_maximization_quantity))
        best_maximization_quantity = float(training_step)
    config["after_loop"] = True
'''


class Variable:
    """What train_segment.py uses of a Keras variable."""

    def __init__(self, value):
        self.value = np.array(value)

    def numpy(self):
        return self.value

    def assign(self, value):
        self.value = np.array(value)


class Optimizer:
    """An optimizer whose slot variables exist only once it is built, like Keras's."""

    def __init__(self, steps: int = 0, slots=None):
        self.iterations = Variable(steps)
        self.learning_rate = Variable(0.001)
        self.slots = slots
        self.variables = [self.iterations, self.learning_rate]

    def build(self, trainable):
        slots = self.slots if self.slots is not None else [np.zeros(2) for _ in trainable]
        self.variables = [self.iterations, self.learning_rate, *(Variable(slot) for slot in slots)]


class Model:
    trainable_variables = ["kernel", "bias"]

    def __init__(self):
        self.loaded = None

    def load_weights(self, path):
        self.loaded = path


# The loop as main() meets it. Like the real one it makes its own optimizer,
# which is built with the first batch and takes one step with every training
# step: Segment.end() holds that count against the stretch.
STEPPING_LOOP_FIXTURE = '''
def train(model, config, data_processor):
    optimizer = Optimizer()
    training_steps_max = sum(config["training_steps"])

    best_minimization_quantity = 10000
    best_maximization_quantity = 0.0
    best_no_faph_cutoff = 1.0

    for training_step in range(1, training_steps_max + 1):
        if training_step == 1:
            optimizer.build(model.trainable_variables)
        optimizer.iterations.assign(optimizer.iterations.numpy() + 1)
'''

# What model_train_eval does around the loop: it trains unless it is told
# --train 0, and then it exports the model. Here the export is an empty file.
MODEL_TRAIN_EVAL_FIXTURE = '''
import argparse
import json
from pathlib import Path

import microwakeword.train as train

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--training_config")
    parser.add_argument("--train", type=int, default=1)
    flags = parser.parse_args()
    config = json.loads(Path(flags.training_config).read_text())
    if flags.train:
        train.train(train.Model(), config, None)
    (Path(config["train_dir"]) / "exported").write_text("")
'''


@unittest.skipIf(train_segment is None, "NumPy is installed by the trainer environment")
class TrainingStretchTests(unittest.TestCase):
    def upstream(self, source: str) -> types.ModuleType:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        path = Path(directory.name) / "fake_upstream_train.py"
        path.write_text(source)
        spec = importlib.util.spec_from_file_location("fake_upstream_train", path)
        module = importlib.util.module_from_spec(spec)
        sys.modules["fake_upstream_train"] = module
        self.addCleanup(sys.modules.pop, "fake_upstream_train", None)
        spec.loader.exec_module(module)
        return module

    def segmented(self, source: str, segment):
        """`segmented` on a fixture, accepted as the source it was written for."""
        upstream = self.upstream(source)
        digest = hashlib.sha256(train_segment.inspect.getsource(upstream.train).encode()).hexdigest()
        return train_segment.segmented(upstream, segment, source_sha256=digest)

    def segment(self, start: int, stop: int, best: float = 0.0):
        segment = train_segment.Segment(start, stop)
        segment.best_maximization_quantity = best
        segment.begin = lambda config, model, optimizer: segment.stop_step
        segment.saved = None

        def end(config, optimizer, minimum, maximum, cutoff):
            segment.saved = (minimum, maximum, cutoff)

        segment.end = end
        return segment

    def config(self, train_dir: str, total: int = 2000) -> dict:
        return {"training_steps": [total], "eval_step_interval": 500, "train_dir": train_dir}

    def test_stretch_runs_only_its_steps_and_carries_the_best_result(self):
        segment = self.segment(4, 6, best=4.0)
        train = self.segmented(LOOP_FIXTURE, segment)
        config = {"optimizer": object(), "training_steps": [10], "steps": []}
        train(None, config, None)
        self.assertEqual(config["steps"], [(5, 4.0), (6, 5.0)])
        self.assertTrue(config["after_loop"])
        self.assertEqual(segment.saved, (10000, 6.0, 1.0))

    def test_source_other_than_the_one_read_is_refused(self):
        with self.assertRaises(SystemExit) as stopped:
            train_segment.segmented(self.upstream(LOOP_FIXTURE), self.segment(0, 5))
        self.assertIn("is not the source train_segment.py was written for", str(stopped.exception))

    def test_loop_of_another_shape_is_refused_even_when_accepted_as_read(self):
        changed = LOOP_FIXTURE.replace("range(1, training_steps_max + 1)", "range(training_steps_max)")
        with self.assertRaises(SystemExit) as stopped:
            self.segmented(changed, self.segment(0, 5))
        self.assertIn("no longer has the shape", str(stopped.exception))

    def test_installed_microwakeword_is_the_source_that_was_read(self):
        try:
            upstream = importlib.import_module("microwakeword.train")
        except ModuleNotFoundError:
            self.skipTest("microwakeword is installed by the trainer environment")
        train = train_segment.segmented(upstream, train_segment.Segment(0, 500))
        self.assertTrue(callable(train))

    def test_stretch_must_end_on_an_evaluation_step(self):
        segment = train_segment.Segment(0, 750)
        with tempfile.TemporaryDirectory() as temporary:
            with self.assertRaises(SystemExit) as stopped:
                segment.begin(self.config(temporary), None, None)
        self.assertIn("multiple of eval_step_interval", str(stopped.exception))

    def test_step_count_must_match_the_layout_of_the_stretches(self):
        segment = train_segment.Segment(0, 500, expected_total=40000)
        with tempfile.TemporaryDirectory() as temporary:
            with self.assertRaises(SystemExit) as stopped:
                segment.begin(self.config(temporary, total=30000), None, None)
        self.assertIn("30000 steps", str(stopped.exception))

    def finish_stretch(self, config: dict, start: int, stop: int, best=(0.4, 0.7, 0.9)) -> Optimizer:
        """Run begin() and end() of a first stretch around a stand-in for the loop."""
        segment = train_segment.Segment(start, stop)
        optimizer = Optimizer()
        segment.begin(config, Model(), optimizer)
        optimizer.build(Model.trainable_variables)
        optimizer.iterations.assign(segment.stop_step)
        optimizer.variables[2].assign([1.5, -2.5])
        optimizer.variables[3].assign([0.25, 0.75])
        with contextlib.redirect_stdout(io.StringIO()):
            try:
                segment.end(config, optimizer, *best)
            except train_segment.SegmentDone:
                self.left_before_export = True
            else:
                self.left_before_export = False
        return optimizer

    def test_next_stretch_continues_from_what_the_previous_one_saved(self):
        with tempfile.TemporaryDirectory() as temporary:
            config = self.config(temporary)
            random.seed(11)
            np.random.seed(11)
            self.finish_stretch(config, 0, 500)
            self.assertTrue(self.left_before_export)
            expected = (random.random(), float(np.random.random()))

            random.seed(99)  # a new process starts with other generator states
            np.random.seed(99)
            segment = train_segment.Segment(500, 1000)
            model, optimizer = Model(), Optimizer()
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(segment.begin(config, model, optimizer), 1000)
            self.assertEqual((random.random(), float(np.random.random())), expected)
        self.assertEqual(model.loaded, os.path.join(temporary, "last_weights.weights.h5"))
        self.assertEqual(int(optimizer.iterations.numpy()), 500)
        self.assertEqual(optimizer.variables[2].numpy().tolist(), [1.5, -2.5])
        self.assertEqual(optimizer.variables[3].numpy().tolist(), [0.25, 0.75])
        self.assertEqual(
            (segment.best_minimization_quantity, segment.best_maximization_quantity, segment.best_no_faph_cutoff),
            (0.4, 0.7, 0.9),
        )

    def test_last_stretch_stops_at_the_total_and_returns_to_export(self):
        with tempfile.TemporaryDirectory() as temporary:
            config = self.config(temporary, total=1250)
            self.finish_stretch(config, 0, 5000)
            state = json.loads((Path(temporary) / "segment_state" / "state.json").read_text())
        self.assertEqual(state["step"], 1250)
        self.assertFalse(self.left_before_export)

    def test_saved_state_that_does_not_fit_is_refused(self):
        def begin(start, optimizer=None, config=None):
            with contextlib.redirect_stdout(io.StringIO()), self.assertRaises(SystemExit) as stopped:
                train_segment.Segment(start, start + 500).begin(config or self.config(temporary), Model(),
                                                                optimizer or Optimizer())
            return str(stopped.exception)

        with tempfile.TemporaryDirectory() as temporary:
            self.finish_stretch(self.config(temporary), 0, 500)
            self.assertIn("exists, but --start-step is 0", begin(0))
            self.assertIn("is at step 500, not at --start-step 1000", begin(1000))
            self.assertIn("has 4 variables, this one 5", begin(500, Optimizer(slots=[np.zeros(2)] * 3)))
            state = Path(temporary) / "segment_state" / "state.json"
            state.write_text(state.read_text().replace('"step": 500', '"step": 1000'))
            self.assertIn("took 500 steps, expected 1000", begin(1000))

    def test_stretch_must_start_before_it_stops(self):
        with tempfile.TemporaryDirectory() as temporary:
            config = self.config(temporary)
            # What is saved fits a start at step 500, so only the range is wrong.
            self.finish_stretch(config, 0, 500)
            for start, stop in ((500, 500), (1000, 500), (-500, 500)):
                with self.subTest(start=start, stop=stop), contextlib.redirect_stdout(io.StringIO()), \
                        self.assertRaises(SystemExit) as stopped:
                    train_segment.Segment(start, stop).begin(config, Model(), Optimizer())
                self.assertIn(f"Nothing to train: start {start}, stop {stop}, total 2000", str(stopped.exception))

    def test_loop_that_left_early_is_not_recorded_as_a_finished_stretch(self):
        with tempfile.TemporaryDirectory() as temporary:
            config = self.config(temporary)
            segment = train_segment.Segment(0, 500)
            optimizer = Optimizer()
            segment.begin(config, Model(), optimizer)
            optimizer.iterations.assign(350)
            with self.assertRaises(SystemExit) as stopped:
                segment.end(config, optimizer, 0.4, 0.7, 0.9)
            self.assertIn("ended at optimizer step 350, not at step 500", str(stopped.exception))
            self.assertFalse((Path(temporary) / "segment_state").exists())

    def run_stretch(self, train_dir: str, start: int, stop: int, train: int = 1, laid_out_for: int = 2000) -> int:
        """Run main() for one stretch the way a training stage does; returns its exit status.

        Two stand-ins take the place of microwakeword: STEPPING_LOOP_FIXTURE
        is its train module and MODEL_TRAIN_EVAL_FIXTURE its model_train_eval.
        """
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        folder = Path(directory.name)
        (folder / "model_train_eval.py").write_text(MODEL_TRAIN_EVAL_FIXTURE)
        config = folder / "training_parameters.json"
        config.write_text(json.dumps(self.config(train_dir)))
        package = types.ModuleType("microwakeword")
        package.__path__ = [str(folder)]  # where the program is looked for
        package.train = self.upstream(STEPPING_LOOP_FIXTURE)
        package.train.Optimizer = Optimizer  # what the loop makes its optimizer from
        package.train.Model = Model  # what the program hands to the loop
        digest = hashlib.sha256(train_segment.inspect.getsource(package.train.train).encode()).hexdigest()
        segmented = train_segment.segmented
        argv = ["train_segment.py", "--start-step", str(start), "--stop-step", str(stop),
                "--expect-total-steps", str(laid_out_for), "--",
                f"--training_config={config}", "--train", str(train)]
        # With MWW_TRAIN_SEED set main() would load TensorFlow. The loop
        # fixture is accepted as the source train_segment.py was written for.
        with patch.object(sys, "argv", argv), \
                patch.dict(sys.modules, {"microwakeword": package, "microwakeword.train": package.train}), \
                patch.dict(os.environ, {"MWW_TRAIN_SEED": ""}), \
                patch.object(train_segment, "segmented",
                             lambda upstream, segment: segmented(upstream, segment, source_sha256=digest)), \
                contextlib.redirect_stdout(io.StringIO()):
            return train_segment.main()

    def test_stretch_before_the_last_ends_with_status_0_and_without_an_export(self):
        with tempfile.TemporaryDirectory() as temporary:
            status = self.run_stretch(temporary, 0, 500)
            state = json.loads((Path(temporary) / "segment_state" / "state.json").read_text())
            exported = (Path(temporary) / "exported").exists()
        # A stage is recorded as built when its program exits 0.
        self.assertEqual(status, 0)
        self.assertEqual(state["step"], 500)
        self.assertFalse(exported)

    def test_stretch_in_the_middle_goes_on_from_the_saved_step(self):
        with tempfile.TemporaryDirectory() as temporary:
            self.run_stretch(temporary, 0, 500)
            status = self.run_stretch(temporary, 500, 1000)
            state = json.loads((Path(temporary) / "segment_state" / "state.json").read_text())
            exported = (Path(temporary) / "exported").exists()
        self.assertEqual(status, 0)
        self.assertEqual(state["step"], 1000)
        self.assertFalse(exported)

    def test_last_stretch_ends_with_status_0_once_the_program_has_exported(self):
        with tempfile.TemporaryDirectory() as temporary:
            self.run_stretch(temporary, 0, 1500)
            status = self.run_stretch(temporary, 1500, 2000)
            exported = (Path(temporary) / "exported").exists()
        self.assertEqual(status, 0)
        self.assertTrue(exported)

    def test_program_that_returns_without_training_is_not_a_finished_stretch(self):
        with tempfile.TemporaryDirectory() as temporary:
            # Told --train 0, model_train_eval only evaluates what is there.
            with self.assertRaises(SystemExit) as stopped:
                self.run_stretch(temporary, 0, 500, train=0)
        self.assertIn("returned without training; pass --train 1", str(stopped.exception))

    def test_stage_laid_out_for_another_step_count_saves_nothing(self):
        with tempfile.TemporaryDirectory() as temporary:
            with self.assertRaises(SystemExit) as stopped:
                self.run_stretch(temporary, 0, 500, laid_out_for=40000)
            self.assertFalse((Path(temporary) / "segment_state").exists())
        self.assertIn("has 2000 steps, but the stretches were laid out for 40000", str(stopped.exception))

    def test_comparison_trains_with_the_arguments_of_the_stages(self):
        stages = (ROOT / "nix" / "private-stages.nix").read_text()
        block = stages[stages.index("modelArguments = config:"):stages.index("# Training as a chain of stages")]
        for argument in load_script("compare-cut-training").MODEL_ARGUMENTS:
            with self.subTest(argument=argument):
                self.assertIn(argument, block)


class OfflineCheckTests(unittest.TestCase):
    """nix/check-fetched.py on a hand-made derivation graph."""

    def derivation(self, name: str, inputs=(), fixed=False, local=True) -> dict:
        output = {"hash": "sha256-x", "method": "nar"} if fixed else {"path": f"{name}-out"}
        environment = {"out": f"/nix/store/{name}-out"}
        if local:
            environment["allowSubstitutes"] = ""
        return {
            "name": name,
            "env": environment,
            "outputs": {"out": output},
            "inputs": {"drvs": {f"{dependency}.drv": {"outputs": ["out"]} for dependency in inputs}, "srcs": []},
        }

    def program(self, name: str, inputs=()) -> dict:
        """A program as nix/train-program.nix makes it with writeShellApplication.

        Its attributes are JSON, and there it says allowSubstitutes = false.
        """
        found = self.derivation(name, inputs, local=False)
        found["structuredAttrs"] = {"allowSubstitutes": False, "name": name}
        return found

    def test_stages_are_expected_and_downloads_and_packages_are_reported(self):
        check = load_script("check-fetched")
        drvs = {
            "train.drv": self.program("train", ["features", "shellcheck", "python"]),
            "features.drv": self.derivation("features", ["corpus", "python"]),
            "corpus.drv": self.derivation("corpus", ["model", "python"]),
            "model.drv": self.derivation("model", fixed=True, local=False),
            "shellcheck.drv": self.derivation("shellcheck", ["ghc"], local=False),
            "ghc.drv": self.derivation("ghc", ["ghc-source"], local=False),
            "ghc-source.drv": self.derivation("ghc-source", fixed=True, local=False),
            "python.drv": self.derivation("python", local=False),
        }
        present = {"/nix/store/python-out"}
        # The package is named once, at its top, not by every source below it.
        self.assertEqual(
            check.missing(drvs, "train.drv", present),
            (["corpus", "features", "train"], ["model"], ["shellcheck"], []),
        )
        # With the model and the tool in the bundle, only stages are left, the program among them.
        present |= {"/nix/store/model-out", "/nix/store/shellcheck-out"}
        self.assertEqual(check.missing(drvs, "train.drv", present), (["corpus", "features", "train"], [], [], []))
        # What the bundle holds needs nothing.
        self.assertEqual(check.missing(drvs, "shellcheck.drv", present), ([], [], [], []))
        # A program that depends on no stage is built here when its tools are present.
        drvs["speech.drv"] = self.program("speech", ["shellcheck"])
        self.assertEqual(check.missing(drvs, "speech.drv", present), (["speech"], [], [], []))
        self.assertEqual(
            check.missing(drvs, "speech.drv", {"/nix/store/python-out"}), (["speech"], [], ["shellcheck"], [])
        )

    def test_stages_a_program_builds_when_it_runs_are_examined_too(self):
        check = load_script("check-fetched")
        drvs = {
            # mww-speech: the piece is not an input, its derivation is a file
            # the program carries.
            "speech.drv": self.program("speech", ["shellcheck"]),
            "piece.drv": self.derivation("piece", ["model", "python"]),
            "model.drv": self.derivation("model", fixed=True, local=False),
            "shellcheck.drv": self.derivation("shellcheck", local=False),
            "python.drv": self.derivation("python", local=False),
        }
        drvs["speech.drv"]["inputs"]["srcs"] = ["/nix/store/piece.drv", "/nix/store/builder.sh"]
        present = {"/nix/store/python-out", "/nix/store/shellcheck-out"}
        self.assertEqual(check.missing(drvs, "speech.drv", present), (["piece", "speech"], ["model"], [], []))
        present.add("/nix/store/model-out")
        self.assertEqual(check.missing(drvs, "speech.drv", present), (["piece", "speech"], [], [], []))

    def test_derivation_a_binary_cache_is_asked_for_is_not_a_stage_to_build(self):
        check = load_script("check-fetched")
        drvs = {
            # A program whose derivation says nothing about binary caches.
            # Everything it is built with is in the bundle, and Nix still asks
            # the caches for it before it builds it.
            "program.drv": self.derivation("program", ["shellcheck"], local=False),
            # The same between two stages: recordings made with pkgs.runCommand
            # from a corpus, for a feature stage.
            "features.drv": self.derivation("features", ["recordings", "python"]),
            "recordings.drv": self.derivation("recordings", ["corpus", "python"], local=False),
            "corpus.drv": self.derivation("corpus", ["model", "python"]),
            "model.drv": self.derivation("model", fixed=True, local=False),
            "shellcheck.drv": self.derivation("shellcheck", ["shellcheck-source"], local=False),
            "shellcheck-source.drv": self.derivation("shellcheck-source", fixed=True, local=False),
            "python.drv": self.derivation("python", local=False),
        }
        present = {"/nix/store/python-out", "/nix/store/shellcheck-out", "/nix/store/model-out"}
        self.assertEqual(check.missing(drvs, "program.drv", present), ([], [], [], ["program"]))
        # The stages on either side of it are listed all the same.
        self.assertEqual(
            check.missing(drvs, "features.drv", present), (["corpus", "features"], [], [], ["recordings"])
        )
        # A derivation that says outright that a cache may be asked is no different.
        drvs["program.drv"]["structuredAttrs"] = {"allowSubstitutes": True, "name": "program"}
        drvs["recordings.drv"]["env"]["allowSubstitutes"] = "1"
        self.assertEqual(check.missing(drvs, "program.drv", present), ([], [], [], ["program"]))
        self.assertEqual(
            check.missing(drvs, "features.drv", present), (["corpus", "features"], [], [], ["recordings"])
        )
        # What the program lacks besides is still named.
        self.assertEqual(
            check.missing(drvs, "program.drv", {"/nix/store/python-out"}), ([], [], ["shellcheck"], ["program"])
        )
        # Below the root, one that cannot be built from what is there is a
        # package to fetch: allowSubstitutes = false would not make it buildable.
        self.assertEqual(
            check.missing(drvs, "features.drv", {"/nix/store/python-out"}), (["features"], [], ["recordings"], [])
        )

    def two_corpora(self) -> dict:
        """A training with two corpora: what belongs to one has a namesake in the other.

        The store tells namesakes apart by the hash in <hash>-<name>.drv. Here
        the corpus stands for the hash.
        """
        drvs = {
            "train.drv": self.program("train", ["en-features", "ja-features", "python"]),
            # The noise both corpora are mixed with: a third download named
            # `source`, and one derivation however often it is reached.
            "noise-source.drv": {**self.derivation("noise-source", fixed=True, local=False), "name": "source"},
            "ffmpeg-source.drv": self.derivation("ffmpeg-source", fixed=True, local=False),
            "python.drv": self.derivation("python", local=False),
        }
        for corpus in ("en", "ja"):
            own = {
                "features": self.derivation(
                    f"{corpus}-features", [f"{corpus}-corpus", f"{corpus}-recordings", "noise-source", "python"]
                ),
                "corpus": self.derivation(f"{corpus}-corpus", [f"{corpus}-source", f"{corpus}-ffmpeg", "python"]),
                # fetchFromGitHub names every download `source`.
                "source": self.derivation(f"{corpus}-source", fixed=True, local=False),
                # Built from a source the bundle lacks: a package.
                "ffmpeg": self.derivation(f"{corpus}-ffmpeg", ["ffmpeg-source"], local=False),
                # Built from what is there, without ruling out a binary cache.
                "recordings": self.derivation(f"{corpus}-recordings", ["python"], local=False),
            }
            for name, found in own.items():
                drvs[f"{corpus}-{name}.drv"] = {**found, "name": name}
        return drvs

    def test_derivations_that_carry_the_same_name_are_each_counted(self):
        check = load_script("check-fetched")
        drvs = self.two_corpora()
        present = {"/nix/store/python-out"}
        self.assertEqual(
            check.missing(drvs, "train.drv", present),
            (
                ["corpus", "corpus", "features", "features", "train"],
                ["source", "source", "source"],
                ["ffmpeg", "ffmpeg"],
                ["recordings", "recordings"],
            ),
        )
        # Counted are the derivations that are missing, not all that carry the name.
        present |= {"/nix/store/en-source-out", "/nix/store/en-ffmpeg-out", "/nix/store/en-recordings-out"}
        self.assertEqual(
            check.missing(drvs, "train.drv", present),
            (["corpus", "corpus", "features", "features", "train"], ["source", "source"], ["ffmpeg"], ["recordings"]),
        )
        # A corpus that is built leaves its namesake to build.
        present.add("/nix/store/en-corpus-out")
        self.assertEqual(
            check.missing(drvs, "train.drv", present),
            (["corpus", "features", "features", "train"], ["source", "source"], ["ffmpeg"], ["recordings"]),
        )
        # One corpus by itself has no namesakes.
        self.assertEqual(
            check.missing(drvs, "ja-features.drv", {"/nix/store/python-out", "/nix/store/noise-source-out"}),
            (["corpus", "features"], ["source"], ["ffmpeg"], ["recordings"]),
        )

    def test_derivation_wanted_for_different_outputs_is_counted_once(self):
        check = load_script("check-fetched")
        drvs = {
            "features.drv": self.derivation("features", ["corpus", "ffmpeg"]),
            "corpus.drv": self.derivation("corpus", ["ffmpeg"]),
            "ffmpeg.drv": self.derivation("ffmpeg", ["ffmpeg-source"], local=False),
            "ffmpeg-source.drv": self.derivation("ffmpeg-source", fixed=True, local=False),
        }
        # A package with two outputs, as many in nixpkgs have: one stage takes
        # its programs, the other its libraries.
        drvs["ffmpeg.drv"]["outputs"]["lib"] = {"path": "ffmpeg-lib"}
        drvs["corpus.drv"]["inputs"]["drvs"]["ffmpeg.drv"] = {"outputs": ["lib"]}
        self.assertEqual(check.missing(drvs, "features.drv", set()), (["corpus", "features"], [], ["ffmpeg"], []))
        # The same for one that a binary cache is asked for, and for a stage.
        present = {"/nix/store/ffmpeg-source-out"}
        self.assertEqual(check.missing(drvs, "features.drv", present), (["corpus", "features"], [], [], ["ffmpeg"]))
        drvs["ffmpeg.drv"]["env"]["allowSubstitutes"] = ""
        self.assertEqual(check.missing(drvs, "features.drv", present), (["corpus", "features", "ffmpeg"], [], [], []))

    def test_what_a_derivation_says_about_binary_caches_is_read_as_nix_reads_it(self):
        check = load_script("check-fetched")
        cases = [
            # As environment strings: "1" is true, anything else is false, and
            # a derivation that does not say is asked for.
            ({"env": {"allowSubstitutes": ""}}, True),
            ({"env": {"allowSubstitutes": "0"}}, True),
            ({"env": {"allowSubstitutes": "1"}}, False),
            ({"env": {}}, False),
            ({}, False),
            # As JSON, in the two places a Nix shows it.
            ({"env": {}, "structuredAttrs": {"allowSubstitutes": False}}, True),
            ({"env": {}, "structuredAttrs": {"allowSubstitutes": True}}, False),
            ({"env": {}, "structuredAttrs": {"name": "program"}}, False),
            ({"env": {"__json": '{"allowSubstitutes": false}'}}, True),
            ({"env": {"__json": '{"name": "program"}'}}, False),
        ]
        for found, expected in cases:
            with self.subTest(found=found):
                self.assertIs(check.local_only(found), expected)

    def run_check(self, check: types.ModuleType, drvs: dict, present: set[str], *roots: str) -> tuple[int, str]:
        """main() on a hand-made graph; returns (exit status, what it printed)."""
        output = io.StringIO()
        requisites = SimpleNamespace(stdout="\n".join(sorted(present)))
        with patch.object(sys, "argv", ["check-fetched.py", "/nix/store/bundle", *roots]), \
                patch.object(check, "subprocess", SimpleNamespace(run=lambda *_, **__: requisites)), \
                patch.object(check, "graph", return_value=drvs), \
                contextlib.redirect_stdout(output):
            status = check.main()
        return status, output.getvalue()

    def test_check_fails_for_a_derivation_a_binary_cache_is_asked_for(self):
        check = load_script("check-fetched")
        drvs = {
            "features.drv": self.derivation("features", ["recordings", "python"]),
            "recordings.drv": self.derivation("recordings", ["corpus", "python"], local=False),
            "corpus.drv": self.derivation("corpus", ["python"]),
            "python.drv": self.derivation("python", local=False),
        }
        present = {"/nix/store/python-out"}
        status, printed = self.run_check(check, drvs, present, "/nix/store/corpus.drv")
        self.assertEqual(status, 0)
        self.assertIn("/nix/store/corpus.drv\n  stages to build: 1\n    corpus\n  nothing else is needed\n", printed)

        status, printed = self.run_check(check, drvs, present, "/nix/store/corpus.drv", "/nix/store/features.drv")
        self.assertEqual(status, 1)
        # The derivation that is complete is still reported as complete.
        self.assertIn("/nix/store/corpus.drv\n  stages to build: 1\n    corpus\n  nothing else is needed\n", printed)
        self.assertTrue(
            printed.endswith(
                "/nix/store/features.drv\n  stages to build: 2\n    corpus\n    features\n"
                "  NOT BUILT OFFLINE AS IT IS: recordings (Nix asks a binary cache for it first and stops "
                "when none can be reached: give it allowSubstitutes = false, as runCommandLocal does, "
                "or build with --offline)\n"
            ),
            printed,
        )

        # A root that does not rule out a binary cache is reported like any other.
        status, printed = self.run_check(check, drvs, present, "/nix/store/recordings.drv")
        self.assertEqual(status, 1)
        self.assertIn("  stages to build: 1\n    corpus\n  NOT BUILT OFFLINE AS IT IS: recordings (", printed)
        self.assertNotIn("nothing else is needed", printed)

    def test_check_fails_for_a_download_the_bundle_lacks(self):
        check = load_script("check-fetched")
        drvs = {
            "corpus.drv": self.derivation("corpus", ["model", "python"]),
            "model.drv": self.derivation("model", fixed=True, local=False),
            "python.drv": self.derivation("python", local=False),
        }
        present = {"/nix/store/python-out"}
        status, printed = self.run_check(check, drvs, present, "/nix/store/corpus.drv")
        self.assertEqual(status, 1)
        self.assertTrue(
            printed.endswith(
                "/nix/store/corpus.drv\n  stages to build: 1\n    corpus\n  NOT IN THE BUNDLE: model (a download)\n"
            ),
            printed,
        )
        self.assertNotIn("nothing else is needed", printed)

        # A complete derivation later on the command line does not make the check pass.
        status, printed = self.run_check(check, drvs, present, "/nix/store/corpus.drv", "/nix/store/python.drv")
        self.assertEqual(status, 1)
        self.assertIn("  NOT IN THE BUNDLE: model (a download)\n", printed)
        self.assertTrue(
            printed.endswith("/nix/store/python.drv\n  stages to build: 0\n  nothing else is needed\n"), printed
        )

        # With the model in the bundle the same corpus is complete.
        status, printed = self.run_check(check, drvs, present | {"/nix/store/model-out"}, "/nix/store/corpus.drv")
        self.assertEqual(status, 0)
        self.assertIn("/nix/store/corpus.drv\n  stages to build: 1\n    corpus\n  nothing else is needed\n", printed)
        self.assertNotIn("NOT IN THE BUNDLE", printed)

    def test_check_fails_for_a_package_the_bundle_lacks(self):
        check = load_script("check-fetched")
        drvs = {
            "train.drv": self.program("train", ["shellcheck", "python"]),
            "shellcheck.drv": self.derivation("shellcheck", ["shellcheck-source"], local=False),
            "shellcheck-source.drv": self.derivation("shellcheck-source", fixed=True, local=False),
            "python.drv": self.derivation("python", local=False),
        }
        present = {"/nix/store/python-out"}
        status, printed = self.run_check(check, drvs, present, "/nix/store/train.drv")
        self.assertEqual(status, 1)
        # Its source is missing as well, and is not what the line names.
        self.assertTrue(
            printed.endswith(
                "/nix/store/train.drv\n  stages to build: 1\n    train\n"
                "  NOT IN THE BUNDLE: shellcheck (from a binary cache, or built from sources that are missing too)\n"
            ),
            printed,
        )
        self.assertNotIn("nothing else is needed", printed)

        # With the tool in the bundle the same program is complete, without its source.
        status, printed = self.run_check(check, drvs, present | {"/nix/store/shellcheck-out"}, "/nix/store/train.drv")
        self.assertEqual(status, 0)
        self.assertIn("/nix/store/train.drv\n  stages to build: 1\n    train\n  nothing else is needed\n", printed)
        self.assertNotIn("NOT IN THE BUNDLE", printed)

    def test_name_of_several_derivations_is_printed_once_with_their_number(self):
        check = load_script("check-fetched")
        drvs = self.two_corpora()
        present = {"/nix/store/python-out"}
        status, printed = self.run_check(check, drvs, present, "/nix/store/train.drv")
        self.assertEqual(status, 1)
        # Five derivations under three names; `train` is one, and reads as before.
        self.assertTrue(
            printed.endswith(
                "/nix/store/train.drv\n  stages to build: 5\n"
                "    corpus (2 derivations)\n    features (2 derivations)\n    train\n"
                "  NOT IN THE BUNDLE: source (3 downloads)\n"
                "  NOT IN THE BUNDLE: ffmpeg (2 derivations, each from a binary cache, "
                "or built from sources that are missing too)\n"
                "  NOT BUILT OFFLINE AS IT IS: recordings (2 derivations; Nix asks a binary cache for them first "
                "and stops when none can be reached: give them allowSubstitutes = false, as runCommandLocal does, "
                "or build with --offline)\n"
            ),
            printed,
        )

        # Where one of the namesakes is left, its line is the one a single derivation gets.
        present |= {"/nix/store/en-corpus-out", "/nix/store/en-recordings-out", "/nix/store/noise-source-out"}
        status, printed = self.run_check(check, drvs, present, "/nix/store/train.drv")
        self.assertEqual(status, 1)
        self.assertTrue(
            printed.endswith(
                "/nix/store/train.drv\n  stages to build: 4\n    corpus\n    features (2 derivations)\n    train\n"
                "  NOT IN THE BUNDLE: source (a download)\n"
                "  NOT IN THE BUNDLE: ffmpeg (from a binary cache, or built from sources that are missing too)\n"
                "  NOT BUILT OFFLINE AS IT IS: recordings (Nix asks a binary cache for it first and stops "
                "when none can be reached: give it allowSubstitutes = false, as runCommandLocal does, "
                "or build with --offline)\n"
            ),
            printed,
        )

        # Stages that share a name do not fail the check.
        present |= {"/nix/store/ja-source-out", "/nix/store/ja-ffmpeg-out", "/nix/store/ja-recordings-out"}
        status, printed = self.run_check(check, drvs, present, "/nix/store/train.drv")
        self.assertEqual(status, 0)
        self.assertTrue(
            printed.endswith(
                "/nix/store/train.drv\n  stages to build: 4\n    corpus\n    features (2 derivations)\n    train\n"
                "  nothing else is needed\n"
            ),
            printed,
        )

    def test_number_on_a_line_is_that_of_its_name_in_its_own_list(self):
        # In every list one name of three derivations and one of two, and a
        # name that another list has too. A number taken from the largest of
        # the list, from all lists together or from the namesake elsewhere
        # prints another line.
        check = load_script("check-fetched")
        drvs = {
            "python.drv": self.derivation("python", local=False),
            "lost-source.drv": self.derivation("lost-source", fixed=True, local=False),
        }
        inputs = ["python"]

        def add(key: str, name: str, count: int = 1, **options) -> None:
            for index in range(count):
                drvs[f"{key}{index}.drv"] = {**self.derivation(f"{key}{index}", **options), "name": name}
                inputs.append(f"{key}{index}")

        # Stages.
        add("features", "features", 3, inputs=["python"])
        add("corpus", "corpus", 2, inputs=["python"])
        # Downloads, one of them named like a stage.
        add("source", "source", 3, fixed=True, local=False)
        add("model", "model", 2, fixed=True, local=False)
        add("corpus-download", "corpus", fixed=True, local=False)
        # Packages a source of which is lacking, one named like a download.
        add("ffmpeg", "ffmpeg", 3, inputs=["lost-source"], local=False)
        add("curl", "curl", 2, inputs=["lost-source"], local=False)
        add("model-package", "model", inputs=["lost-source"], local=False)
        # Derivations a binary cache is asked for, one named like a package.
        add("recordings", "recordings", 3, inputs=["python"], local=False)
        add("notes", "notes", 2, inputs=["python"], local=False)
        add("curl-asked", "curl", inputs=["python"], local=False)
        drvs["train.drv"] = self.program("train", inputs)

        status, printed = self.run_check(check, drvs, {"/nix/store/python-out"}, "/nix/store/train.drv")

        self.assertEqual(status, 1)
        cache = "from a binary cache, or built from sources that are missing too)"
        asks = (
            "Nix asks a binary cache for {it} first and stops when none can be reached: "
            "give {it} allowSubstitutes = false, as runCommandLocal does, or build with --offline)"
        )
        self.assertTrue(
            printed.endswith(
                "/nix/store/train.drv\n  stages to build: 6\n"
                "    corpus (2 derivations)\n    features (3 derivations)\n    train\n"
                "  NOT IN THE BUNDLE: corpus (a download)\n"
                "  NOT IN THE BUNDLE: model (2 downloads)\n"
                "  NOT IN THE BUNDLE: source (3 downloads)\n"
                f"  NOT IN THE BUNDLE: curl (2 derivations, each {cache}\n"
                f"  NOT IN THE BUNDLE: ffmpeg (3 derivations, each {cache}\n"
                f"  NOT IN THE BUNDLE: model ({cache}\n"
                f"  NOT BUILT OFFLINE AS IT IS: curl ({asks.format(it='it')}\n"
                f"  NOT BUILT OFFLINE AS IT IS: notes (2 derivations; {asks.format(it='them')}\n"
                f"  NOT BUILT OFFLINE AS IT IS: recordings (3 derivations; {asks.format(it='them')}\n"
            ),
            printed,
        )

    def test_number_on_a_line_is_that_of_its_name(self):
        check = load_script("check-fetched")
        drvs = self.two_corpora()
        # Beside the namesakes, one of each kind with a name of its own.
        drvs["train.drv"]["inputs"]["drvs"].update(
            {f"{name}.drv": {"outputs": ["out"]} for name in ("model", "curl", "notes")}
        )
        drvs["model.drv"] = self.derivation("model", fixed=True, local=False)
        drvs["curl.drv"] = self.derivation("curl", ["ffmpeg-source"], local=False)
        drvs["notes.drv"] = self.derivation("notes", ["python"], local=False)
        present = {"/nix/store/python-out", "/nix/store/noise-source-out"}
        status, printed = self.run_check(check, drvs, present, "/nix/store/train.drv")
        self.assertEqual(status, 1)
        self.assertTrue(
            printed.endswith(
                "    train\n"
                "  NOT IN THE BUNDLE: model (a download)\n"
                "  NOT IN THE BUNDLE: source (2 downloads)\n"
                "  NOT IN THE BUNDLE: curl (from a binary cache, or built from sources that are missing too)\n"
                "  NOT IN THE BUNDLE: ffmpeg (2 derivations, each from a binary cache, "
                "or built from sources that are missing too)\n"
                "  NOT BUILT OFFLINE AS IT IS: notes (Nix asks a binary cache for it first and stops "
                "when none can be reached: give it allowSubstitutes = false, as runCommandLocal does, "
                "or build with --offline)\n"
                "  NOT BUILT OFFLINE AS IT IS: recordings (2 derivations; Nix asks a binary cache for them first "
                "and stops when none can be reached: give them allowSubstitutes = false, as runCommandLocal does, "
                "or build with --offline)\n"
            ),
            printed,
        )


class ReplayTests(unittest.TestCase):
    """nix/replay-stage-offline.py: where a replay of private stages writes."""

    def test_store_address_is_read_the_way_nix_reads_it(self):
        replay = load_script("replay-stage-offline")
        folder = "/Users/x/Voice+AI/R&D 録"
        encoded = "/Users/x/Voice+AI/R%26D%20%E9%8C%B2"
        address = f"local?store={encoded}/store&state={encoded}/state&log={encoded}/log"
        self.assertEqual(
            replay.store_parameters(address),
            {"store": f"{folder}/store", "state": f"{folder}/state", "log": f"{folder}/log"},
        )
        # The scratch folder of a replay stays inside the private store's folder.
        self.assertEqual(replay.scratch_parent(address, None), Path(f"{folder}/state/replay"))
        self.assertEqual(replay.store_parameters("daemon"), {})
        self.assertEqual(replay.store_parameters(None), {})


if __name__ == "__main__":
    unittest.main()
