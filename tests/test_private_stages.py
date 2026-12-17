"""nix/private-stages.nix, evaluated by the real nix against a store that is thrown away.

Nothing is trained. The arguments are names only, as in a training's check,
and the "recordings" are text files named .wav in a temporary folder, so a
refusal that failed would put nothing confidential anywhere. Where a stage's
script is run, the interpreter is a stand-in.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import stat
import subprocess
import tempfile
import time
import unittest
import uuid
from pathlib import Path
from urllib.parse import quote

STAGES = Path(__file__).resolve().parents[1] / "nix" / "private-stages.nix"
NIX = shutil.which("nix")
COMMAND = [NIX, "--extra-experimental-features", "nix-command"]
# Arguments the stages read as numbers. Every other one is only a name here.
NUMBERS = {
    "trainingSteps": "", "boundaryTrainingSteps": "20000", "trainingSegmentSteps": "5000", "targetFaph": "0.25",
    "boundaryFeatureStages": "20", "featureStageMinimum": "500",
}
DAEMON = Path("/nix/var/nix/daemon-socket/socket")


def as_nix_text(path: Path) -> str:
    """A Nix expression for the path's name as text, whatever characters it holds."""
    # Nix reads every character as it is, but for these: a backslash starts
    # an escape, a quotation mark ends the text, ${ fills something in, and
    # a carriage return is read as a line feed.
    name = str(path).replace("\\", "\\\\").replace('"', '\\"').replace("${", "\\${").replace("\r", "\\r")
    return f'"{name}"'


def as_nix_path(path: Path) -> str:
    """A Nix expression for the path."""
    return f"(/. + {as_nix_text(path)})"


def in_address(path: Path | str) -> str:
    """The path as part of a store address, which Nix reads as a URL."""
    return quote(str(path), safe="/")


@unittest.skipUnless(NIX, "needs nix on PATH")
class PrivateStagesCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        names = json.loads(
            subprocess.run(
                [*COMMAND, "eval", "--impure", "--json", "--expr",
                 f"builtins.attrNames (builtins.functionArgs (import {as_nix_path(STAGES)}))"],
                check=True, capture_output=True, text=True,
            ).stdout
        )
        cls.stand_ins = {
            name: NUMBERS.get(name, f"/stand-in/{name}")
            for name in names
            if name not in ("system", "personalDir", "negativeDir")
        }

    def setUp(self) -> None:
        # Resolved: Nix does not open a store below a link, and the system's
        # temporary folder is reached through one.
        self.work = Path(tempfile.mkdtemp()).resolve()
        self.addCleanup(self.remove, self.work)
        self.private = self.work / "private"
        self.stages_file = STAGES

    @staticmethod
    def remove(folder: Path) -> None:
        # A store's files and folders are read-only.
        for parent, folders, _ in os.walk(folder):
            for name in folders:
                path = Path(parent, name)
                if not path.is_symlink():
                    path.chmod(path.stat().st_mode | stat.S_IWUSR | stat.S_IXUSR)
        shutil.rmtree(folder)

    def private_store(self) -> list[str]:
        private = in_address(self.private)
        return ["--store", f"local?store={private}/store&state={private}/state&log={private}/log"]

    def arguments(self, *words: str, **changed: str) -> list[str]:
        """Every argument of the stages as text, each once; `words` may give one in another way."""
        named = {words[index + 1] for index, word in enumerate(words) if word in ("--arg", "--argstr")}
        values = {**self.stand_ins, "personalDir": "", "negativeDir": "", **changed}
        return [
            word for name, value in values.items() if name not in named for word in ("--argstr", name, value)
        ] + list(words)

    def evaluate(self, attribute: str, *words: str, **changed: str) -> subprocess.CompletedProcess:
        return subprocess.run(
            [*COMMAND, "eval", "--impure", "--raw", "-f", str(self.stages_file), attribute,
             *self.arguments(*words, **changed)],
            capture_output=True, text=True,
        )

    def folder(self, name: str, *files: str) -> Path:
        """A folder of stand-ins for recordings."""
        folder = self.work / name
        folder.mkdir()
        for file in files:
            (folder / file).parent.mkdir(parents=True, exist_ok=True)
            (folder / file).write_text("stand-in, no audio\n")
        return folder


class RecordingsStayOutOfTheSharedStoreTests(PrivateStagesCase):
    def setUp(self) -> None:
        super().setUp()
        self.mark = f"stand-in-{uuid.uuid4().hex}"
        self.recordings = self.folder(self.mark, f"{self.mark}.wav")

    def in_shared_store(self) -> list[str]:
        """Entries of /nix/store that hold the stand-in recording or its folder."""
        found = []
        for entry in Path("/nix/store").iterdir():
            if entry.name.endswith(f"-{self.mark}"):
                found.append(entry.name)
            elif entry.name.endswith(("-personal-samples", "-reviewed-negative-samples")):
                if (entry / f"{self.mark}.wav").exists():
                    found.append(entry.name)
        return found

    def test_recordings_are_imported_into_a_private_store(self):
        result = self.evaluate(
            "personalSamples.drvPath", "--argstr", "personalDir", str(self.recordings), *self.private_store()
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue(result.stdout.startswith(f"{self.private}/store/"), result.stdout)
        imported = [entry for entry in (self.private / "store").iterdir() if entry.name.endswith("-personal-samples")]
        self.assertEqual([sorted(path.name for path in entry.iterdir()) for entry in imported], [[f"{self.mark}.wav"]])
        self.assertEqual(self.in_shared_store(), [])

    def test_evaluation_without_a_private_store_stops_before_it_copies(self):
        for attribute, argument in (
            ("personalSamples.drvPath", "personalDir"),
            ("reviewedNegativeFeatures.drvPath", "negativeDir"),
        ):
            with self.subTest(argument=argument):
                result = self.evaluate(attribute, "--argstr", argument, str(self.recordings))
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(
                    f"{argument} {self.recordings}: recordings are imported into a private store only", result.stderr
                )
                self.assertEqual(self.in_shared_store(), [])

    def test_folder_given_as_a_nix_path_is_refused_without_being_copied(self):
        # Nix copies a path into the store when it is written into text, so
        # the refusal itself must not name the folder.
        for store in ([], self.private_store()):
            for attribute, argument in (
                ("personalSamples.drvPath", "personalDir"),
                ("reviewedNegativeFeatures.drvPath", "negativeDir"),
            ):
                with self.subTest(argument=argument, private=bool(store)):
                    result = self.evaluate(attribute, "--arg", argument, as_nix_path(self.recordings), *store)
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn(
                        f"{argument} must be text (--argstr), and what was given is of the type path. "
                        "A Nix path (--arg) is not read",
                        result.stderr,
                    )
                    self.assertNotIn(self.mark, result.stderr)
                    self.assertEqual(self.in_shared_store(), [])
        if (self.private / "store").exists():
            # Nothing but what Nix keeps there for itself (.links).
            kept = [entry.name for entry in (self.private / "store").iterdir() if not entry.name.startswith(".")]
            self.assertEqual(kept, [])

    def test_value_that_is_not_text_is_refused_as_what_it_is(self):
        for value, kind in (("null", "null"), ("5", "int"), ('[ "/folder" ]', "list")):
            with self.subTest(value=value):
                result = self.evaluate("personalSamples.drvPath", "--arg", "personalDir", value, *self.private_store())
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(
                    f"personalDir must be text (--argstr), and what was given is of the type {kind}.", result.stderr
                )

    def test_text_that_nix_made_from_a_path_is_refused_and_its_copy_is_named(self):
        # Nix copies the folder when it makes the text, which is when the
        # stages first look at the argument: they cannot prevent the copy,
        # only say where it is. Here it goes into the private store, which is
        # thrown away.
        made = f'"${{{as_nix_path(self.recordings)}}}"'
        result = self.evaluate("personalSamples.drvPath", "--arg", "personalDir", made, *self.private_store())
        self.assertNotEqual(result.returncode, 0)
        copies = [entry for entry in (self.private / "store").iterdir() if entry.name.endswith(f"-{self.mark}")]
        self.assertEqual(len(copies), 1)
        self.assertIn(
            f"personalDir is text that depends on what Nix has put into the store of this evaluation: {copies[0]}. "
            "If the text was made from a path, that is a copy of what the path named.",
            result.stderr,
        )
        self.assertEqual(self.in_shared_store(), [])

    def test_folder_below_a_path_that_nix_copied_is_refused_and_the_copy_is_named(self):
        # The copy is what the text depends on, not what the text names.
        made = f'"${{{as_nix_path(self.recordings)}}}/below"'
        result = self.evaluate("personalSamples.drvPath", "--arg", "personalDir", made, *self.private_store())
        self.assertNotEqual(result.returncode, 0)
        copies = [entry for entry in (self.private / "store").iterdir() if entry.name.endswith(f"-{self.mark}")]
        self.assertEqual(len(copies), 1)
        self.assertIn(f"has put into the store of this evaluation: {copies[0]}. ", result.stderr)

    def test_text_that_names_a_derivation_or_what_one_builds_is_refused_as_that(self):
        # Nothing was copied for it: what the derivation builds is not there,
        # and its own file is no copy of anything.
        made = 'derivation { name = "' + self.mark + '"; system = builtins.currentSystem; builder = "/bin/sh"; }'
        for text, ending in (
            (f'"${{{made}}}"', ""),
            (f'"${{({made}).drvPath}}"', r"\.drv"),
            (f"builtins.addDrvOutputDependencies ({made}).drvPath", r"\.drv"),
        ):
            with self.subTest(text=text):
                result = self.evaluate("personalSamples.drvPath", "--arg", "personalDir", text, *self.private_store())
                self.assertNotEqual(result.returncode, 0)
                self.assertRegex(
                    result.stderr,
                    rf"personalDir is text that names a derivation or what one builds "
                    rf"\({re.escape(str(self.private))}/store/[0-9a-z]{{32}}-{self.mark}{ending}\), "
                    r"and recordings are read from a folder of this Mac only\.",
                )
                self.assertNotIn("has put into the store", result.stderr)
        self.assertEqual(self.in_shared_store(), [])

    def test_text_of_a_file_that_nix_wrote_itself_is_not_called_a_copy(self):
        # builtins.toFile writes a file from text: the text Nix answers with
        # depends on that file, and no path was copied for it.
        made = f'builtins.toFile "{self.mark}" "no folder"'
        result = self.evaluate("personalSamples.drvPath", "--arg", "personalDir", made, *self.private_store())
        self.assertNotEqual(result.returncode, 0)
        files = [entry for entry in (self.private / "store").iterdir() if entry.name.endswith(f"-{self.mark}")]
        self.assertEqual(len(files), 1)
        self.assertIn(
            f"personalDir is text that depends on what Nix has put into the store of this evaluation: {files[0]}. "
            "If the text was made from a path, that is a copy",
            result.stderr,
        )
        self.assertEqual(self.in_shared_store(), [])

    @unittest.skipUnless(DAEMON.exists(), "needs a Nix daemon")
    def test_store_address_that_reaches_the_daemon_stops_before_a_recording_is_read(self):
        # The daemon keeps what it is given in /nix/store, whatever directory
        # the address names. What it is given here is the empty file the
        # stages write first; that one stays in /nix/store. The directory of
        # the test is made first: a newer Nix (2.35) refuses an address whose
        # directory is not there before it evaluates anything.
        (self.private / "store").mkdir(parents=True)
        for directory in (f"{self.private}/store", "/Nix/store"):
            with self.subTest(directory=directory):
                result = self.evaluate(
                    "personalSamples.drvPath", "--argstr", "personalDir", str(self.recordings),
                    "--store", f"daemon?store={in_address(directory)}",
                )
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("before a recording is read", result.stderr)
                self.assertIn("-mww-train-store-probe\" is not in the Nix store", result.stderr)
                self.assertEqual(self.in_shared_store(), [])

    @unittest.skipIf(os.geteuid() == 0, "root writes into every folder")
    def test_first_file_the_stages_write_is_the_empty_one(self):
        # A store address that reaches the daemon hands the daemon the first
        # file the stages write, and the daemon keeps it in /nix/store. So
        # that must be the file that is the same every time, not the one
        # that holds the time. A store that cannot write shows which is
        # first: Nix names the file it could not lock.
        named = self.work / "named" / "store"
        asked = ("personalSamples.drvPath", "--argstr", "personalDir", str(self.recordings))
        writable = self.work / "writable"
        result = self.evaluate(*asked, *self.keeping_its_files_in(writable, named, "database-of-the-first"))
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(len(self.probes(writable)), 2)
        empty = [name for name in self.probes(writable) if (writable / name).stat().st_size == 0]
        self.assertEqual(len(empty), 1)
        # Nix asks for .links in a store's folder before anything else.
        closed = self.work / "closed"
        (closed / ".links").mkdir(parents=True)
        closed.chmod(0o555)
        try:
            result = self.evaluate(*asked, *self.keeping_its_files_in(closed, named, "database-of-the-second"))
        finally:
            closed.chmod(0o755)

        self.assertNotEqual(result.returncode, 0)
        self.assertIn(f'"{closed / empty[0]}.lock": Permission denied', result.stderr)
        self.assertEqual([entry.name for entry in closed.iterdir()], [".links"])
        self.assertEqual(self.in_shared_store(), [])

    def looking_into(self, shared: Path) -> None:
        """Let a copy of the stages look into `shared` where the stages look
        into /nix/store. Only an account that may write /nix/store can write
        through a store that keeps its files there, so a folder of the test
        stands in for it: here, and as the place the store keeps its files in."""
        text = STAGES.read_text()
        looked_at = 'shared = "/nix/store";'
        self.assertEqual(text.count(looked_at), 1)
        self.stages_file = self.work / "private-stages.nix"
        self.stages_file.write_text(text.replace(looked_at, f"shared = {as_nix_text(shared)};"))

    def keeping_its_files_in(self, shared: Path, named: Path, database: str = "elsewhere") -> list[str]:
        """The address of a store that is named `named` and keeps its files in `shared`."""
        state = in_address(self.work / database)
        return [
            "--store",
            f"local?store={in_address(named)}&real={in_address(shared)}&state={state}/state&log={state}/log",
        ]

    @staticmethod
    def probes(folder: Path) -> list[str]:
        return sorted(entry.name for entry in folder.iterdir() if entry.name.endswith("-mww-train-store-probe"))

    @staticmethod
    def kept_in(folder: Path) -> list[str]:
        """What a store keeps in `folder`, by the names without their digests."""
        return sorted(entry.name.split("-", 1)[1] for entry in folder.iterdir() if not entry.name.startswith("."))

    @staticmethod
    def next_second() -> None:
        # The guard's second file holds the time in whole seconds.
        second = int(time.time())
        while int(time.time()) == second:
            time.sleep(0.05)

    def test_store_that_keeps_its_files_in_the_shared_store_under_another_name_is_refused(self):
        shared = self.work / "shared"
        self.looking_into(shared)
        named = self.work / "named" / "store"
        asked = ("personalSamples.drvPath", "--argstr", "personalDir", str(self.recordings))
        result = self.evaluate(*asked, *self.keeping_its_files_in(shared, named))
        self.assertNotEqual(result.returncode, 0)
        self.assertIn(f"the store of this evaluation is named {named} and keeps its files in /nix/store", result.stderr)
        # The empty file, and the one that holds the time: no recording.
        self.assertEqual(self.kept_in(shared), ["mww-train-store-probe", "mww-train-store-probe"])
        written = [name for name in self.probes(shared) if (shared / name).read_text() != ""]
        self.assertEqual(len(written), 1)
        self.assertIn(f"{shared / written[0]} is the file it has just written there", result.stderr)
        # The copy is as strict as the stages and no stricter. A private
        # store writes both files as well, into its own folder.
        result = self.evaluate(*asked, *self.private_store())
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(len(self.probes(self.private / "store")), 2)
        self.assertEqual(self.in_shared_store(), [])

    def test_store_whose_database_knows_the_empty_file_is_refused_all_the_same(self):
        # A store does not write a file again that its database knows. One
        # that has served as a private store, and then keeps its files in
        # /nix/store under the same name and with the same database, writes
        # the file that holds the time and nothing else; that file shows it.
        shared = self.work / "shared"
        self.looking_into(shared)
        asked = ("personalSamples.drvPath", "--argstr", "personalDir", str(self.recordings))
        result = self.evaluate(*asked, *self.private_store())
        self.assertEqual(result.returncode, 0, result.stderr)
        self.next_second()

        private = in_address(self.private)
        result = self.evaluate(
            *asked, "--store",
            f"local?store={private}/store&real={in_address(shared)}&state={private}/state&log={private}/log",
        )

        self.assertNotEqual(result.returncode, 0)
        self.assertIn(
            f"the store of this evaluation is named {self.private}/store and keeps its files in /nix/store",
            result.stderr,
        )
        self.assertEqual(self.kept_in(shared), ["mww-train-store-probe"])
        self.assertEqual([(shared / name).read_text() == "" for name in self.probes(shared)], [False])
        self.assertEqual(self.in_shared_store(), [])

    def test_store_is_refused_again_after_its_files_were_removed_from_the_shared_store(self):
        # The refusal names a file, and somebody removes what the store left
        # in /nix/store. The store's database still knows both files; the
        # next evaluation writes one for its own time.
        shared = self.work / "shared"
        self.looking_into(shared)
        named = self.work / "named" / "store"
        asked = ("personalSamples.drvPath", "--argstr", "personalDir", str(self.recordings))
        result = self.evaluate(*asked, *self.keeping_its_files_in(shared, named))
        self.assertNotEqual(result.returncode, 0)
        left = self.probes(shared)
        self.assertEqual(len(left), 2)
        for name in left:
            (shared / name).unlink()
        self.next_second()

        result = self.evaluate(*asked, *self.keeping_its_files_in(shared, named))

        self.assertNotEqual(result.returncode, 0)
        self.assertIn(f"the store of this evaluation is named {named} and keeps its files in /nix/store", result.stderr)
        self.assertEqual(self.kept_in(shared), ["mww-train-store-probe"])
        self.assertEqual(set(self.probes(shared)) & set(left), set())
        self.assertEqual(self.in_shared_store(), [])

    def test_private_store_is_refused_in_the_second_in_which_a_store_of_its_name_was_refused(self):
        # An evaluation is told the time in whole seconds, so two stores of
        # one name that are evaluated within a second write a file of the
        # same name. Here both are told the same time. The private one is
        # refused, which is the safe side, and the message says what to do.
        shared = self.work / "shared"
        self.looking_into(shared)
        text = self.stages_file.read_text()
        told = "toString builtins.currentTime"
        self.assertEqual(text.count(told), 1)
        self.stages_file.write_text(text.replace(told, '"1700000000"'))
        named = self.work / "named"
        asked = ("personalSamples.drvPath", "--argstr", "personalDir", str(self.recordings))
        result = self.evaluate(*asked, *self.keeping_its_files_in(shared, named / "store"))
        self.assertNotEqual(result.returncode, 0)
        left = self.probes(shared)

        private = in_address(named)
        result = self.evaluate(
            *asked, "--store", f"local?store={private}/store&state={private}/state&log={private}/log"
        )

        self.assertNotEqual(result.returncode, 0)
        self.assertIn(
            "(A private store meets this message only when another store of its name was refused within the same "
            "second; run it again then.)",
            result.stderr,
        )
        # It wrote into its own folder, and the same two names.
        self.assertEqual(self.probes(named / "store"), left)
        self.assertEqual(self.kept_in(named / "store"), ["mww-train-store-probe", "mww-train-store-probe"])
        self.assertEqual(self.probes(shared), left)
        self.assertEqual(self.in_shared_store(), [])

    def test_file_that_an_earlier_evaluation_left_does_not_refuse_a_private_store_of_that_name(self):
        # The empty file's name is made from the directory a store is named
        # by, so the one a refused store left in /nix/store has the name of
        # the one a private store of that name writes. The stages do not
        # decide on it.
        shared = self.work / "shared"
        self.looking_into(shared)
        named = self.work / "named"
        asked = ("personalSamples.drvPath", "--argstr", "personalDir", str(self.recordings))
        result = self.evaluate(*asked, *self.keeping_its_files_in(shared, named / "store"))
        self.assertNotEqual(result.returncode, 0)
        left = self.probes(shared)
        self.assertEqual(len(left), 2)
        self.next_second()

        private = in_address(named)
        result = self.evaluate(
            *asked, "--store", f"local?store={private}/store&state={private}/state&log={private}/log"
        )

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue(result.stdout.startswith(f"{named}/store/"), result.stdout)
        # It wrote both files into its own folder. The empty one has the
        # name of the one that was left, the one that holds the time has not.
        own = self.probes(named / "store")
        self.assertEqual(len(own), 2)
        self.assertEqual(len(set(own) & set(left)), 1)
        self.assertEqual(self.probes(shared), left)
        self.assertEqual(self.in_shared_store(), [])

    def test_restricted_evaluation_is_stopped_before_it_takes_every_store_for_a_private_one(self):
        # A restricted evaluation is answered that a file it may not read is
        # not there. This one may read the stages and the recordings; the
        # second time also one thing in the stand-in for /nix/store, which
        # shows it that folder and still not the file the store writes there.
        # Nothing is looked up or fetched: no search path but the three, and
        # no network.
        shared = self.work / "shared"
        self.looking_into(shared)
        (shared / "seen").mkdir(parents=True)
        named = self.work / "named" / "store"
        for seen in ([], ["-I", f"seen={shared / 'seen'}"]):
            with self.subTest(seen=bool(seen)):
                result = subprocess.run(
                    [*COMMAND, "eval", "--impure", "--raw", "--offline", "--option", "nix-path", "", "--restrict-eval",
                     "-I", f"stages={self.stages_file}", "-I", f"recordings={self.recordings}", *seen,
                     "-f", str(self.stages_file), "personalSamples.drvPath",
                     *self.arguments("--argstr", "personalDir", str(self.recordings)),
                     *self.keeping_its_files_in(shared, named)],
                    capture_output=True, text=True,
                    env={name: value for name, value in os.environ.items() if name != "NIX_PATH"},
                )
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("this evaluation is restricted (--restrict-eval), or it runs without PATH", result.stderr)
                self.assertIn(f"whether the store named {named} keeps its files in /nix/store", result.stderr)
                # Stopped before anything was written, a recording least of all.
                self.assertEqual(
                    [entry.name for entry in shared.iterdir() if not entry.name.startswith(".")], ["seen"]
                )
        self.assertEqual(self.in_shared_store(), [])

    def test_evaluation_that_is_told_of_its_environment_is_not_taken_for_a_restricted_one(self):
        # Nix tells a restricted evaluation of no variable at all. One that
        # is told of PATH or of HOME is not restricted; one that has neither
        # cannot be told apart, and is stopped like one. The test gives both
        # variables itself, so that it does not rest on what its runner has.
        told = {
            **os.environ,
            "PATH": os.environ.get("PATH") or os.defpath,
            "HOME": os.environ.get("HOME") or str(self.work),
        }
        for missing, restricted in ((("HOME",), False), (("PATH",), False), (("HOME", "PATH"), True)):
            with self.subTest(missing=missing):
                result = subprocess.run(
                    [*COMMAND, "eval", "--impure", "--raw", "-f", str(self.stages_file), "personalSamples.drvPath",
                     *self.arguments("--argstr", "personalDir", str(self.recordings)), *self.private_store()],
                    capture_output=True, text=True,
                    env={name: value for name, value in told.items() if name not in missing},
                )
                if restricted:
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn("or it runs without PATH and HOME in its environment", result.stderr)
                else:
                    self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.in_shared_store(), [])

    def test_training_without_recordings_asks_nothing_of_the_store(self):
        result = self.evaluate("package.drvPath", *self.private_store())
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(
            [entry.name for entry in (self.private / "store").iterdir() if "store-probe" in entry.name], []
        )


class RecordingsOfAFolderTests(PrivateStagesCase):
    def imported(self, ending: str) -> list[list[str]]:
        """The files of every folder of the private store whose name ends in `ending`."""
        return [
            sorted(path.name for path in entry.iterdir())
            for entry in (self.private / "store").iterdir()
            if entry.name.endswith(ending)
        ]

    def test_only_the_recordings_directly_inside_the_folder_are_imported(self):
        folder = self.folder(
            "mixed", "one.wav", "TWO.WAV", "._one.wav", ".hidden.wav", "notes.txt", "wav", "inner/three.wav",
            "folder.wav/four.wav",
        )
        # A link that is not named as a recording is left out like any other file.
        (folder / "notes").symlink_to(folder / "notes.txt")
        for attribute, argument, ending in (
            ("personalSamples.drvPath", "personalDir", "-personal-samples"),
            ("reviewedNegativeFeatures.drvPath", "negativeDir", "-reviewed-negative-samples"),
        ):
            with self.subTest(argument=argument):
                result = self.evaluate(attribute, *self.private_store(), **{argument: str(folder)})
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(self.imported(ending), [["TWO.WAV", "one.wav"]])

    def test_folder_that_would_train_without_its_recordings_is_refused(self):
        empty = self.folder("empty", "notes.txt", "inner/three.wav", ".hidden.wav")
        linked = self.folder("linked", "one.wav")
        (linked / "two.wav").symlink_to(linked / "one.wav")
        for folder, message in (
            (empty, "holds no recording: no file directly inside it ends in .wav"),
            (linked, "these are links, not recordings: two.wav."),
        ):
            for attribute, argument in (
                ("personalSamples.drvPath", "personalDir"),
                ("reviewedNegativeFeatures.drvPath", "negativeDir"),
            ):
                with self.subTest(folder=folder.name, argument=argument):
                    result = self.evaluate(attribute, *self.private_store(), **{argument: str(folder)})
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn(f"{argument} {folder}", result.stderr)
                    self.assertIn(message, result.stderr)


class StagesOfATrainingTests(PrivateStagesCase):
    def stages(self, attribute: str, **changed: str) -> dict[str, dict]:
        """Every stage Nix would build for `attribute`, by name, as `nix derivation show` describes it."""
        shown = subprocess.run(
            [*COMMAND, "derivation", "show", "--recursive", "--impure", *self.private_store(),
             "-f", str(STAGES), attribute, *self.arguments(**changed)],
            capture_output=True, text=True,
        )
        self.assertEqual(shown.returncode, 0, shown.stderr)
        described = json.loads(shown.stdout)
        described = described.get("derivations", described)  # Nix 2.33 and later wrap them
        stages = {stage["name"]: stage for stage in described.values()}
        self.assertEqual(len(stages), len(described))
        return stages

    def chain(self, stages: dict[str, dict], name: str) -> list[dict]:
        """The stretches of training that lead to the stage `name`, first to last, and that stage."""
        by_output = {stage["env"]["out"]: stage for stage in stages.values()}
        chain = [stages[name]]
        while chain[0]["env"]["previous"]:
            chain.insert(0, by_output[chain[0]["env"]["previous"]])
        # No stretch is built that the chain does not lead through.
        self.assertEqual(
            sorted(stage for stage in stages if stage.startswith(f"{name}-steps-")),
            sorted(stage["name"] for stage in chain[:-1]),
        )
        return chain

    @staticmethod
    def steps(stage: dict) -> tuple[int, int, int]:
        found = re.search(
            r"train_segment\.py\" \\\n\s*--start-step (\d+) --stop-step (\d+) \\\n\s*--expect-total-steps (\d+) -- \\\n",
            stage["args"][1],
        )
        assert found, stage["args"][1]
        return tuple(int(number) for number in found.groups())

    def layout(self, attribute: str, name: str, **changed: str) -> list[tuple[str, int, int, int]]:
        return [(stage["name"], *self.steps(stage)) for stage in self.chain(self.stages(attribute, **changed), name)]

    def test_training_is_laid_out_in_stretches_that_follow_each_other(self):
        self.assertEqual(
            self.layout("detector", "detector"),
            [(f"detector-steps-{stop}", stop - 5000, stop, 40000) for stop in range(5000, 40000, 5000)]
            + [("detector", 35000, 40000, 40000)],
        )
        for steps, stretch, expected in (
            # The last stretch is the rest.
            ("12000", "5000", [("detector-steps-5000", 0, 5000), ("detector-steps-10000", 5000, 10000),
                               ("detector", 10000, 12000)]),
            ("1250", "500", [("detector-steps-500", 0, 500), ("detector-steps-1000", 500, 1000),
                             ("detector", 1000, 1250)]),
            # A training that ends where a stretch ends has no empty stage after it.
            ("10000", "5000", [("detector-steps-5000", 0, 5000), ("detector", 5000, 10000)]),
            # One that fits into a stretch is a single stage.
            ("3000", "5000", [("detector", 0, 3000)]),
            ("5000", "5000", [("detector", 0, 5000)]),
        ):
            with self.subTest(steps=steps, stretch=stretch):
                self.assertEqual(
                    self.layout("detector", "detector", trainingSteps=steps, trainingSegmentSteps=stretch),
                    [(*entry, int(steps)) for entry in expected],
                )

    def test_every_stage_sees_the_scripts_of_its_kind_and_no_others(self):
        # Editing a script builds again the stages that see it, so a stage
        # that sees another kind's scripts is built again for nothing.
        folder = self.folder("recordings", "one.wav")
        stages = self.stages(
            "packageWithBoundary", personalDir=str(folder), negativeDir=str(folder),
            trainingSteps="1000", boundaryTrainingSteps="1000", trainingSegmentSteps="500",
            boundaryFeatureStages="2",
        )
        self.assertEqual(
            {name: stage["env"]["scripts"].removeprefix("/stand-in/") for name, stage in stages.items()},
            {
                "personal-samples-trimmed": "recordingScripts",
                "reviewed-negative-samples-pcm16": "conversionScripts",
                "personal-features": "featureScripts",
                "reviewed-negative-features": "featureScripts",
                "detector-steps-500": "detectorTrainingScripts",
                "detector": "detectorScripts",
                "boundary-negative-samples": "boundarySampleScripts",
                "boundary-negative-features-plan": "featureStageScripts",
                "boundary-negative-features-1-of-2": "featureStageScripts",
                "boundary-negative-features": "featureStageScripts",
                "boundary-model-steps-500": "boundaryTrainingScripts",
                "boundary-model": "boundaryScripts",
                "wake-word-package-with-boundary": "packageScripts",
            },
        )

    def test_calibration_is_seen_by_the_last_stage_of_a_chain_only(self):
        stages = self.stages(
            "boundaryModel", trainingSteps="1500", boundaryTrainingSteps="1500", trainingSegmentSteps="500"
        )
        for name, stretch_scripts, last_scripts in (
            ("detector", "detectorTrainingScripts", "detectorScripts"),
            ("boundary-model", "boundaryTrainingScripts", "boundaryScripts"),
        ):
            with self.subTest(name=name):
                chain = self.chain(stages, name)
                self.assertEqual(
                    [stage["env"]["scripts"] for stage in chain],
                    [f"/stand-in/{stretch_scripts}"] * 2 + [f"/stand-in/{last_scripts}"],
                )
                self.assertEqual(
                    ["calibrate_detector.py" in stage["args"][1] for stage in chain], [False, False, True]
                )

    def test_uncut_training_is_the_trainers_own_program(self):
        stages = self.stages("boundaryModel", trainingSegmentSteps="0")
        for name in ("detector", "boundary-model"):
            with self.subTest(name=name):
                (stage,) = self.chain(stages, name)
                self.assertIn('"$python/bin/python" -m microwakeword.model_train_eval \\\n', stage["args"][1])
                self.assertNotIn("train_segment.py", stage["args"][1])

    def test_boundary_model_is_laid_out_for_the_steps_its_configuration_gets(self):
        # write_boundary_training_yaml.py trains at least 1000 steps.
        for asked, expected in (
            ("300", [("boundary-model-steps-500", 0, 500, 1000), ("boundary-model", 500, 1000, 1000)]),
            ("1250", [("boundary-model-steps-500", 0, 500, 1250), ("boundary-model-steps-1000", 500, 1000, 1250),
                      ("boundary-model", 1000, 1250, 1250)]),
        ):
            with self.subTest(asked=asked):
                self.assertEqual(
                    self.layout(
                        "boundaryModel", "boundary-model",
                        trainingSteps="500", boundaryTrainingSteps=asked, trainingSegmentSteps="500",
                    ),
                    expected,
                )

    def boundary_features(self, **changed: str) -> tuple[dict[str, dict], list[dict]]:
        """All stages of the boundary model, and those of its features from the first to the finished set."""
        stages = self.stages("boundaryModel", trainingSteps="500", boundaryTrainingSteps="1000", **changed)
        by_output = {stage["env"]["out"]: stage for stage in stages.values()}
        chain = [by_output[stages["boundary-model"]["env"]["boundaryFeatures"]]]
        while chain[0]["env"].get("previous"):
            chain.insert(0, by_output[chain[0]["env"]["previous"]])
        return stages, chain

    def test_boundary_features_are_built_in_stages_that_follow_each_other(self):
        stages, chain = self.boundary_features(boundaryFeatureStages="3", featureStageMinimum="40")
        plan = stages["boundary-negative-features-plan"]
        samples = stages["boundary-negative-samples"]["env"]["out"]

        self.assertEqual(
            [stage["name"] for stage in chain],
            ["boundary-negative-features-1-of-3", "boundary-negative-features-2-of-3", "boundary-negative-features"],
        )
        # No stage of the set is built that the chain does not lead through.
        self.assertEqual(
            sorted(name for name in stages if name.startswith("boundary-negative-features")),
            sorted([plan["name"], *(stage["name"] for stage in chain)]),
        )
        self.assertEqual(plan["env"]["samples"], samples)
        # The plan finds the clips under the name make_features.py reads them by.
        self.assertIn(
            'ln -s "$samples" boundary_negative_samples\n'
            '"$python/bin/python" "$scripts/scripts_macos/feature_stages.py" plan --feature-set boundary --out "$out"\n',
            plan["args"][1],
        )
        for index, stage in enumerate(chain):
            with self.subTest(stage=stage["name"]):
                self.assertEqual(stage["env"]["plan"], plan["env"]["out"])
                self.assertEqual(stage["env"]["samples"], samples)
                self.assertIn(
                    'feature_stages.py" stage --plan "$plan" \\\n'
                    f'  --index {index} --count 3 \\\n'
                    '  --minimum-size 40 --out "$out" "$@"\n',
                    stage["args"][1],
                )
                self.assertNotIn("make_features.py", stage["args"][1])

    def test_stage_of_the_boundary_features_is_given_the_stage_before_it(self):
        # The stage's own script, with a stand-in that writes down what it was asked.
        said = "#!/bin/sh\n" 'for word in "$@"; do printf \'%s\\n\' "$word"; done > "$TMPDIR/said"\n'
        _, chain = self.boundary_features(boundaryFeatureStages="2", featureStageMinimum="40")
        for index, stage in enumerate(chain):
            with self.subTest(stage=stage["name"]):
                result, work = self.run_stage(stage, said)
                self.assertEqual(result.returncode, 0, result.stderr)
                asked = (work / "tmp" / "said").read_text().splitlines()
                self.assertEqual(
                    asked,
                    [
                        "/stand-in/featureStageScripts/scripts_macos/feature_stages.py", "stage",
                        "--plan", stage["env"]["plan"],
                        "--index", str(index), "--count", "2", "--minimum-size", "40",
                        "--out", str(work / "out"),
                        *([] if index == 0 else ["--previous", chain[index - 1]["env"]["out"]]),
                    ],
                )
                # What the stage finds in its folder, and where each name
                # leads: the clips of this set and the augmentation
                # corpora, and no generated clips.
                self.assertEqual(
                    {path.name: os.readlink(path) for path in (work / "tmp").iterdir() if path.is_symlink()},
                    {
                        "audioset_16k": "/stand-in/audioset",
                        "boundary_negative_samples": stage["env"]["samples"],
                        "chime_16k": "/stand-in/chime",
                        "fma_16k": "/stand-in/fma",
                        "mit_rirs": "/stand-in/mitRirs",
                    },
                )

    def test_boundary_features_in_one_stage_are_the_stage_of_make_features(self):
        for count in ("0", "1"):
            with self.subTest(count=count):
                stages, chain = self.boundary_features(boundaryFeatureStages=count)
                (stage,) = chain
                self.assertEqual(stage["name"], "boundary-negative-features")
                self.assertEqual(stage["env"]["scripts"], "/stand-in/featureScripts")
                self.assertIn(
                    '"$python/bin/python" "$scripts/scripts_macos/make_features.py" --feature-set boundary\n',
                    stage["args"][1],
                )
                self.assertNotIn("boundary-negative-features-plan", stages)

    def test_values_that_cannot_be_trained_with_are_refused_by_name(self):
        for changed, message in (
            ({"trainingSegmentSteps": "750"}, "trainingSegmentSteps must be 0 or a multiple of 500"),
            ({"trainingSegmentSteps": "-500"}, 'trainingSegmentSteps must be a whole number, zero or more, not "-500"'),
            ({"trainingSteps": "0"}, "trainingSteps must be 1 or more"),
            ({"trainingSteps": "4e4"}, 'trainingSteps must be a whole number, zero or more, not "4e4"'),
            ({"boundaryTrainingSteps": "-1"}, 'boundaryTrainingSteps must be a whole number, zero or more, not "-1"'),
            ({"boundaryTrainingSteps": ""}, 'boundaryTrainingSteps must be a whole number, zero or more, not ""'),
            ({"targetFaph": "0"}, 'targetFaph must be a number above 0, not "0"'),
            ({"targetFaph": "-0.25"}, 'targetFaph must be a number above 0, not "-0.25"'),
            ({"targetFaph": "0.25; rm"}, 'targetFaph must be a number above 0, not "0.25; rm"'),
            ({"targetFaph": ""}, 'targetFaph must be a number above 0, not ""'),
            ({"boundaryFeatureStages": "-1"}, 'boundaryFeatureStages must be a whole number, zero or more, not "-1"'),
            ({"boundaryFeatureStages": "2.5"}, 'boundaryFeatureStages must be a whole number, zero or more, not "2.5"'),
            ({"featureStageMinimum": "0"}, "featureStageMinimum must be 1 or more"),
            ({"featureStageMinimum": "many"}, 'featureStageMinimum must be a whole number, zero or more, not "many"'),
        ):
            with self.subTest(changed=changed):
                result = self.evaluate("packageWithBoundary.drvPath", *self.private_store(), **changed)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(message, result.stderr)

    def test_false_accept_target_reaches_the_calibration_as_it_was_written(self):
        for written in ("0.25", "1", "1.5e-06", "1E+2"):
            with self.subTest(written=written):
                result = self.evaluate("detector.targetFaph", *self.private_store(), targetFaph=written)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(result.stdout, written)

    def run_stage(self, stage: dict, interpreter: str, **environment: str):
        """A stage's builder as Nix would start it, with stand-ins for the interpreter, the folder and $out."""
        work = Path(tempfile.mkdtemp(dir=self.work))
        python = work / "python" / "bin" / "python"
        python.parent.mkdir(parents=True)
        python.write_text(interpreter)
        python.chmod(0o755)
        (work / "tmp").mkdir()
        result = subprocess.run(
            [stage["builder"], *stage["args"]],
            env={
                **stage["env"],
                "TMPDIR": str(work / "tmp"), "out": str(work / "out"), "python": str(work / "python"),
                **environment,
            },
            capture_output=True, text=True,
        )
        return result, work

    def run_detector(self, calibration_status: int, steps: str):
        (*_, before, stage) = [None, *self.chain(self.stages("detector", trainingSteps=steps), "detector")]
        environment = {}
        if before is not None:
            previous = self.work / f"previous-{calibration_status}"
            (previous / "train_dir").mkdir(parents=True)
            self.assertEqual(stage["env"]["previous"], before["env"]["out"])
            environment["previous"] = str(previous)
        return self.run_stage(
            stage,
            "#!/bin/sh\n"
            'case "$*" in\n'
            "  *write_training_yaml.py*) : > training_parameters.yaml ;;\n"
            "  *train_segment.py*) mkdir -p trained_models/wakeword/tflite_stream_state_internal_quant ;;\n"
            f"  *calibrate_detector.py*) exit {calibration_status} ;;\n"
            "esac\n",
            **environment,
        )

    def test_failed_calibration_does_not_finish_the_stage(self):
        for steps, rerun in (
            ("3000", "This stage holds the whole training of the detector, which runs again with it."),
            ("12000", "The stretches of training before this stage are kept; only its own stretch runs again."),
        ):
            with self.subTest(steps=steps):
                result, work = self.run_detector(3, steps)
                self.assertEqual(result.returncode, 3, result.stderr)
                self.assertIn(
                    "The calibration of the detector failed (exit status 3), so this stage is not finished",
                    result.stderr,
                )
                self.assertIn(f"{rerun} Remove the cause", result.stderr)
                self.assertFalse((work / "out").exists())

                result, work = self.run_detector(0, steps)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertNotIn("calibration of the detector failed", result.stderr)
                self.assertTrue((work / "out" / "wakeword" / "tflite_stream_state_internal_quant").is_dir())
                self.assertTrue((work / "out" / "training_parameters.yaml").is_file())

    def test_package_stage_hands_the_phrase_and_the_name_over_as_values(self):
        # A phrase or a name that begins with "-" must not be read as an option.
        said = "#!/bin/sh\n" 'for word in "$@"; do printf \'%s\\n\' "$word"; done > "$TMPDIR/said"\n'
        for attribute, name, boundary in (
            ("package", "wake-word-package", ["--skip-boundary"]),
            ("packageWithBoundary", "wake-word-package-with-boundary", []),
        ):
            with self.subTest(attribute=attribute):
                stage = self.stages(attribute, phrase="-hey tater", language="en,ja", artifactSlug="-tater")[name]
                result, work = self.run_stage(stage, said)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(
                    (work / "tmp" / "said").read_text().splitlines(),
                    [
                        "/stand-in/packageScripts/scripts_macos/package_model.py",
                        f"--output-dir={work / 'out'}",
                        "--artifact-slug=-tater",
                        *boundary,
                        "--name-by-wake-word",
                        "--",
                        "-hey tater",
                        "en,ja",
                        "trained_models/wakeword/tflite_stream_state_internal_quant/detection_calibration.json",
                    ],
                )
                self.assertEqual(bool(stage["env"]["boundaryModel"]), not boundary)


if __name__ == "__main__":
    unittest.main()
