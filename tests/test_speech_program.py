"""nix/speech.sh, the body of mww-speech, run with a stand-in for `nix`.

The stand-in records how it was called and, where Nix would build, makes the
out-link it was asked for lead to a folder that stands for the output in
/nix/store. So these tests cover what the program does around Nix: the order
of the builds, the links it leaves in --roots, what it prints, and what it
refuses.

The program is put together the way nix/tts-corpus.nix does it (`build`), so
what runs is nix/speech.sh itself.

Needs bash 4.4 or later on PATH (the program itself always runs with the bash
of nixpkgs); macOS's own /bin/bash 3.2 is skipped.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPEECH_SH = ROOT / "nix" / "speech.sh"

STAND_IN = """#!{python}
import json, os, sys

arguments = sys.argv[1:]
link = arguments[arguments.index("--out-link") + 1] if "--out-link" in arguments else None
# What the folder of links holds while Nix would be building: all that an
# interruption at this moment leaves.
present = sorted(os.listdir(os.path.dirname(link))) if link else []
with open(os.environ["STAND_IN_LOG"], "a") as stream:
    stream.write(json.dumps({"arguments": arguments, "present": present}) + "\\n")
if arguments[:1] != ["build"] or link is None or not arguments[1].endswith(".drv^out"):
    sys.exit(64)
name = os.path.basename(arguments[1])[: -len(".drv^out")]
if name == os.environ.get("STAND_IN_FAILS"):
    print(f"error: builder for '{arguments[1]}' failed with exit code 1", file=sys.stderr)
    sys.exit(1)
# The output is a folder in the store under another hash than the
# derivation's (here: the same one backwards). The out-link leads to it, in
# place of the link an earlier build left.
digest, _, rest = name.partition("-")
output = os.path.join(os.environ["STAND_IN_STORE"], f"{digest[::-1]}-{rest}")
os.makedirs(output, exist_ok=True)
if os.path.islink(link):
    os.unlink(link)
os.symlink(output, link)
# A folder that somebody else makes while the build runs.
if "STAND_IN_APPEARS" in os.environ:
    os.makedirs(os.environ["STAND_IN_APPEARS"], exist_ok=True)
"""


def derivation(digest: str, name: str) -> str:
    return f"/nix/store/{digest * 16}-{name}.drv"


# In the order they are joined, which is not the order of their names.
PIECES = [
    derivation("3c", "tts-hey-tater-piper-0"),
    derivation("1a", "tts-hey-tater-piper-1"),
    derivation("2b", "tts-hey-tater-qwen3-0"),
]
CORPUS = derivation("4d", "tts-hey-tater-2500")
OTHER_PIECES = [derivation("5f", "tts-hey-jarvis-piper-0")]
OTHER_CORPUS = derivation("6g", "tts-hey-jarvis-1000")


def name_of(derivation_file: str) -> str:
    """The name the program gives a derivation's link."""
    return Path(derivation_file).name[: -len(".drv")]


def escape_shell_arg(word: str) -> str:
    """lib.escapeShellArg of nixpkgs: quoted only when it has to be."""
    if re.fullmatch(r"[A-Za-z0-9,._+:@%/-]+", word):
        return word
    return "'" + word.replace("'", "'\\''") + "'"


def usable_bash() -> str | None:
    bash = shutil.which("bash")
    if bash is None:
        return None
    version = subprocess.run(
        [bash, "-c", 'echo "${BASH_VERSINFO[0]} ${BASH_VERSINFO[1]}"'],
        capture_output=True,
        text=True,
        check=False,
    ).stdout.split()
    if len(version) != 2 or (int(version[0]), int(version[1])) < (4, 4):
        return None
    return bash


BASH = usable_bash()


def program_text(pieces: list[str], corpus: str) -> str:
    """mww-speech as nix/tts-corpus.nix builds it.

    `text` there is the two variables followed by nix/speech.sh.
    writeShellApplication writes the interpreter line and the three settings
    in front of it. Its line that puts coreutils first on PATH is left out,
    so the program runs with the tools of whoever runs the tests.
    """
    text = (
        f"pieces=({' '.join(escape_shell_arg(piece) for piece in pieces)})\n"
        f"corpus={escape_shell_arg(corpus)}\n"
        f"{SPEECH_SH.read_text()}\n"
    )
    return f"#!{BASH}\nset -o errexit\nset -o nounset\nset -o pipefail\n\n{text}\n"


@unittest.skipIf(BASH is None, "needs bash 4.4 or later on PATH")
class SpeechProgramTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        # Resolved, because the program resolves the folder it is given.
        self.folder = Path(folder.name).resolve()

        tools = self.folder / "tools"
        tools.mkdir()
        stand_in = tools / "nix"
        stand_in.write_text(STAND_IN.replace("{python}", sys.executable))
        stand_in.chmod(0o755)

        self.log = self.folder / "nix-calls.jsonl"
        self.store = self.folder / "store"
        self.store.mkdir()
        self.roots = self.folder / "roots"
        self.program = self.write_program("mww-speech", PIECES, CORPUS)
        self.environment = dict(
            os.environ,
            PATH=f"{tools}{os.pathsep}{os.environ['PATH']}",
            STAND_IN_LOG=str(self.log),
            STAND_IN_STORE=str(self.store),
        )

    def write_program(self, name: str, pieces: list[str], corpus: str) -> Path:
        program = self.folder / name
        program.write_text(program_text(pieces, corpus))
        program.chmod(0o755)
        return program

    def run_program(
        self, *arguments: str, program: Path | None = None, cwd: Path | None = None, **environment: str
    ) -> subprocess.CompletedProcess:
        return subprocess.run(
            [str(program or self.program), *arguments],
            capture_output=True,
            encoding="utf-8",
            check=False,
            cwd=cwd,
            env={**self.environment, **environment},
        )

    def speech(self, **environment: str) -> subprocess.CompletedProcess:
        return self.run_program("--roots", str(self.roots), **environment)

    def records(self) -> list[dict]:
        if not self.log.exists():
            return []
        return [json.loads(line) for line in self.log.read_text().splitlines()]

    def calls(self) -> list[list[str]]:
        return [record["arguments"] for record in self.records()]

    def built(self, derivation_file: str) -> Path:
        """Where the stand-in puts the output of a derivation."""
        digest, _, rest = name_of(derivation_file).partition("-")
        return self.store / f"{digest[::-1]}-{rest}"

    def links(self, roots: Path | None = None) -> dict[str, str]:
        """Every link in the folder and what it holds."""
        folder = roots or self.roots
        return {path.name: os.readlink(path) for path in folder.iterdir() if path.is_symlink()}

    def expected_links(self, pieces: list[str], corpus: str) -> dict[str, str]:
        links = {name_of(file): str(self.built(file)) for file in [*pieces, corpus]}
        # "corpus" holds the name of the corpus link beside it, not a path.
        links["corpus"] = name_of(corpus)
        return links

    # ── What is handed to Nix ────────────────────────────────────────────────

    def test_pieces_are_built_one_by_one_in_order_and_then_the_corpus(self):
        result = self.speech()

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(
            self.calls(),
            [
                ["build", f"{file}^out", "--out-link", f"{self.roots}/{name_of(file)}", "-L"]
                for file in [*PIECES, CORPUS]
            ],
        )
        # Each piece has its link before the next one is started, and the link
        # "corpus" is not there before the corpus is built.
        names = [name_of(piece) for piece in PIECES]
        self.assertEqual(
            [record["present"] for record in self.records()],
            [sorted(names[:count]) for count in range(len(PIECES) + 1)],
        )

    def test_every_link_is_named_after_its_derivation_and_corpus_leads_to_the_corpus(self):
        result = self.speech()

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.links(), self.expected_links(PIECES, CORPUS))
        self.assertEqual(sorted(path.name for path in self.roots.iterdir()), sorted(self.links()))
        self.assertEqual((self.roots / "corpus").resolve(), self.built(CORPUS))

    def test_store_path_of_the_corpus_is_all_that_is_printed(self):
        result = self.speech()

        self.assertEqual(result.returncode, 0, result.stderr)
        # corpus="$(mww-speech --roots DIR)" takes the path; progress is on the other stream.
        self.assertEqual(result.stdout, f"{self.built(CORPUS)}\n")
        self.assertIn("piece 1 of 3: tts-hey-tater-piper-0", result.stderr)
        self.assertIn("piece 3 of 3: tts-hey-tater-qwen3-0", result.stderr)
        self.assertNotIn("Note:", result.stderr)

    def test_roots_is_made_and_resolved_before_nix_is_given_a_link(self):
        real = self.folder / "real place"
        real.mkdir()
        (self.folder / "link").symlink_to(real)

        result = self.run_program("--roots", "link/speech roots", cwd=self.folder)

        self.assertEqual(result.returncode, 0, result.stderr)
        roots = real / "speech roots"
        self.assertEqual(
            [call[call.index("--out-link") + 1] for call in self.calls()],
            [f"{roots}/{name_of(file)}" for file in [*PIECES, CORPUS]],
        )
        self.assertEqual(self.links(roots), self.expected_links(PIECES, CORPUS))

    def test_relative_roots_is_the_folder_here_whatever_cdpath_names(self):
        here = self.folder / "here"
        here.mkdir()
        # Where a shell exports CDPATH, `cd speech-roots` goes to this one.
        other = self.folder / "other place"
        (other / "speech-roots").mkdir(parents=True)

        result = self.run_program("--roots", "speech-roots", cwd=here, CDPATH=str(other))

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.links(here / "speech-roots"), self.expected_links(PIECES, CORPUS))
        self.assertEqual(list((other / "speech-roots").iterdir()), [])

    def test_folder_named_with_a_dash_is_the_folder_of_that_name(self):
        # For cd, "-" is the folder the shell was in before; for mkdir and cd,
        # a name that starts with a dash is an option.
        for name in ("-", "-x", "-p"):
            with self.subTest(name=name):
                here = self.folder / f"here {name}"
                here.mkdir()
                previous = self.folder / f"previous {name}"
                previous.mkdir()
                self.log.unlink(missing_ok=True)

                result = self.run_program("--roots", name, cwd=here, OLDPWD=str(previous))

                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(self.links(here / name), self.expected_links(PIECES, CORPUS))
                self.assertEqual(list(previous.iterdir()), [])
                self.assertEqual(result.stdout, f"{self.built(CORPUS)}\n")

    def test_folder_whose_name_ends_in_a_line_break_is_not_taken_for_another(self):
        beside = self.folder / "named"
        beside.mkdir()

        result = self.run_program("--roots", f"{self.folder}/named\n")

        self.assertEqual(result.returncode, 1)
        self.assertIn("cannot be used", result.stderr)
        self.assertEqual(list(beside.iterdir()), [])
        self.assertEqual(self.calls(), [])

    def test_names_nix_can_give_a_derivation_are_taken_as_they_are(self):
        # A store path name may hold + - . _ ? = besides letters and digits.
        # The phrase "what's up?" puts a "?" into every name of its corpus.
        pieces = [
            derivation("7h", "tts-what-s-up?-piper-0"),
            derivation("8i", "tts-what-s-up?-qwen3-0"),
        ]
        corpus = derivation("9j", "tts-a+b=c.d_e?-2000")
        program = self.write_program("odd names", pieces, corpus)
        # A link of another corpus whose name the "?" would match as a pattern.
        self.roots.mkdir()
        (self.roots / name_of(pieces[0]).replace("?", "x")).symlink_to(self.store)

        for run in ("first", "second"):
            with self.subTest(run=run):
                self.log.unlink(missing_ok=True)

                result = self.run_program("--roots", str(self.roots), program=program)

                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(
                    self.calls(),
                    [
                        ["build", f"{file}^out", "--out-link", f"{self.roots}/{name_of(file)}", "-L"]
                        for file in [*pieces, corpus]
                    ],
                )
                self.assertEqual(result.stdout, f"{self.built(corpus)}\n")
                self.assertIn("Note: 1 link(s)", result.stderr)

    # ── The links of earlier runs ────────────────────────────────────────────

    def test_second_run_replaces_the_corpus_link_and_has_nothing_to_note(self):
        self.assertEqual(self.speech().returncode, 0)

        result = self.speech()

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertNotIn("Note:", result.stderr)
        self.assertEqual(self.links(), self.expected_links(PIECES, CORPUS))
        # "corpus" led to a folder. The new link took its place and was not
        # put inside that folder.
        self.assertEqual(list(self.built(CORPUS).iterdir()), [])

    def test_links_of_another_corpus_are_kept_and_counted_in_a_note(self):
        self.assertEqual(self.speech().returncode, 0)
        (self.roots / "notes.txt").write_text("not a link")
        (self.roots / "folder").mkdir()
        other = self.write_program("other corpus", OTHER_PIECES, OTHER_CORPUS)

        result = self.run_program("--roots", str(self.roots), program=other)

        self.assertEqual(result.returncode, 0, result.stderr)
        # The three pieces and the corpus of the first run. What is not a
        # link is not counted.
        self.assertIn(f"Note: 4 link(s) in {self.roots} are not part of this corpus", result.stderr)
        self.assertEqual(result.stdout, f"{self.built(OTHER_CORPUS)}\n")
        self.assertEqual(
            self.links(),
            {**self.expected_links(PIECES, CORPUS), **self.expected_links(OTHER_PIECES, OTHER_CORPUS)},
        )

    def test_link_named_corpus_is_replaced_whatever_it_leads_to(self):
        elsewhere = self.folder / "elsewhere"
        elsewhere.mkdir()
        (elsewhere / "file").write_text("mine")
        targets = {
            "a folder": elsewhere,
            "a file": elsewhere / "file",
            "nothing": self.folder / "not there",
        }
        for leads_to, target in targets.items():
            with self.subTest(leads_to=leads_to):
                roots = self.folder / f"roots, corpus leads to {leads_to}"
                roots.mkdir()
                (roots / "corpus").symlink_to(target)

                result = self.run_program("--roots", str(roots))

                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(self.links(roots), self.expected_links(PIECES, CORPUS))
        self.assertEqual([path.name for path in elsewhere.iterdir()], ["file"])
        self.assertEqual((elsewhere / "file").read_text(), "mine")

    # ── A build that fails ───────────────────────────────────────────────────

    def test_piece_that_fails_stops_the_run_and_finished_pieces_keep_their_links(self):
        result = self.speech(STAND_IN_FAILS=name_of(PIECES[1]))

        self.assertEqual(result.returncode, 1)
        self.assertEqual(result.stdout, "")
        # The piece after it and the corpus were not started.
        self.assertEqual([call[1] for call in self.calls()], [f"{piece}^out" for piece in PIECES[:2]])
        self.assertEqual(self.links(), {name_of(PIECES[0]): str(self.built(PIECES[0]))})

        # The same command again finishes the corpus.
        result = self.speech()

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.links(), self.expected_links(PIECES, CORPUS))

    def test_corpus_that_fails_leaves_the_corpus_link_of_the_last_finished_run(self):
        self.assertEqual(self.speech().returncode, 0)
        other = self.write_program("other corpus", OTHER_PIECES, OTHER_CORPUS)

        result = self.run_program(
            "--roots", str(self.roots), program=other, STAND_IN_FAILS=name_of(OTHER_CORPUS)
        )

        self.assertEqual(result.returncode, 1)
        self.assertEqual(result.stdout, "")
        self.assertEqual(
            self.links(),
            {
                **self.expected_links(PIECES, CORPUS),
                name_of(OTHER_PIECES[0]): str(self.built(OTHER_PIECES[0])),
            },
        )

    # ── What is refused ──────────────────────────────────────────────────────

    def test_roots_missing_empty_or_without_its_folder_is_refused(self):
        elsewhere = self.folder / "elsewhere"
        elsewhere.mkdir()
        cases = (
            ([], "--roots is required."),
            (["--roots"], "--roots needs a folder, and none was given."),
            (["--roots", ""], "--roots needs a folder, and none was given."),
            # Not a folder of that name, and not what mkdir says about it.
            (["--roots", "--help"], "the next word is the option --help"),
            (["--roots", "one", "--roots", "two"], "--roots was given twice"),
        )
        for arguments, message in cases:
            with self.subTest(arguments=arguments):
                result = self.run_program(*arguments, cwd=elsewhere)

                self.assertEqual(result.returncode, 2)
                self.assertIn(message, result.stderr)
                # bash's own words for a "$2" that is not there.
                self.assertNotIn("unbound variable", result.stderr)
                self.assertEqual(result.stdout, "")
        self.assertEqual(self.calls(), [])
        self.assertEqual(list(elsewhere.iterdir()), [])

    def test_help_is_printed_and_an_unknown_argument_is_refused(self):
        result = self.run_program("--help")

        self.assertEqual(result.returncode, 0)
        self.assertIn("Usage: mww-speech --roots DIR", result.stdout)

        result = self.run_program("--roots", str(self.roots), "--frobnicate")

        self.assertEqual(result.returncode, 2)
        self.assertIn("Unknown argument: --frobnicate", result.stderr)
        self.assertEqual(self.calls(), [])
        self.assertFalse(self.roots.exists())

    def test_file_or_folder_named_corpus_stops_the_program_before_anything_is_built(self):
        for kind in ("folder", "file"):
            with self.subTest(kind=kind):
                roots = self.folder / f"roots with a {kind}"
                roots.mkdir()
                mine = roots / "corpus"
                if kind == "folder":
                    mine.mkdir()
                else:
                    mine.write_text("mine")

                result = self.run_program("--roots", str(roots))

                self.assertEqual(result.returncode, 2)
                self.assertIn(f"{mine} exists and is not a link", result.stderr)
                self.assertEqual(result.stdout, "")
                self.assertEqual(self.calls(), [])
                # No link was put inside the folder, and the file is still the file.
                self.assertEqual([path.name for path in roots.iterdir()], ["corpus"])
                self.assertFalse(mine.is_symlink())
                if kind == "folder":
                    self.assertEqual(list(mine.iterdir()), [])
                else:
                    self.assertEqual(mine.read_text(), "mine")

    def test_folder_named_corpus_that_appears_during_the_builds_is_not_written_into(self):
        mine = self.roots / "corpus"

        result = self.speech(STAND_IN_APPEARS=str(mine))

        self.assertEqual(result.returncode, 2)
        self.assertIn(f"{mine} exists and is not a link", result.stderr)
        self.assertEqual(result.stdout, "")
        # Everything is built and has its link; only the name "corpus" was not taken.
        self.assertEqual(len(self.calls()), len(PIECES) + 1)
        links = self.expected_links(PIECES, CORPUS)
        del links["corpus"]
        self.assertEqual(self.links(), links)
        self.assertFalse(mine.is_symlink())
        self.assertEqual(list(mine.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
