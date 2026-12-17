"""nix/train.sh, the body of mww-train, run with a stand-in for `nix`.

The stand-in records how it was called and builds nothing, so these tests
cover what the program does around Nix: its arguments, the address of the
private store, the recordings it accepts, the folders it refuses because Nix
would copy them into /nix/store, cleaning up after an interrupted stage, and
deleting the store.

The tests run the text with the tools on PATH. On a Mac those are the system's
own unless PATH says otherwise, and the built program puts the coreutils of
nixpkgs first (nix/train-program.nix). So the text may only use what both
understand. One test needs the chmod of coreutils and is skipped where PATH
has none; docs/nix.md has the command that brings one.

Needs bash 4.4 or later on PATH (the program itself always runs with the bash
of nixpkgs); macOS's own /bin/bash 3.2 is skipped.
"""

from __future__ import annotations

import json
import os
import pty
import pwd
import re
import shlex
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import time
import unittest
import urllib.parse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TRAIN_SH = ROOT / "nix" / "train.sh"

STAND_IN = """#!{python}
import json, os, sys

arguments = sys.argv[1:]
# The folders named in the call, as they are while Nix would read them.
folders = {word: sorted(os.listdir(word)) for word in arguments if os.path.isdir(word)}
with open(os.environ["STAND_IN_LOG"], "a") as stream:
    stream.write(json.dumps({"arguments": arguments, "folders": folders}) + "\\n")
if arguments[:2] == ["config", "show"]:
    sys.exit(int(os.environ.get("STAND_IN_CONFIG_STATUS", "0")))
if arguments[:1] == ["--version"]:
    print(os.environ.get("STAND_IN_VERSION", "nix (Nix) 2.34.8"))
    sys.exit(0)
if arguments[:1] == ["build"]:
    if "--dry-run" in arguments:
        print("these 3 derivations will be built", file=sys.stderr)
        sys.exit(int(os.environ.get("STAND_IN_DRY_RUN_STATUS", "0")))
    status = int(os.environ.get("STAND_IN_BUILD_STATUS", "0"))
    if status == 0:
        print(os.environ["STAND_IN_PACKAGE"])
    sys.exit(status)
sys.exit(64)
"""


# A stand-in for a stage. It says "up" once it works in its folder. Asked to
# end (TERM), it takes its time, writes its note and ends; or it does not
# listen; or it starts one more process first, as a stage that is busy
# starting its tools, and notes which; or it starts itself again every time,
# as a stage that cannot be stopped. "with one below" is a stage of two
# processes, as a real one is (the shell Nix starts, and the program that
# shell runs): the first ends at once when asked, the one below it takes the
# time and writes a note of its own. "leave, one below stays" is such a pair
# as well: asked to end, the first leaves the folder and runs on, and the one
# below it does not listen and stays.
STAGE = """
import os, shutil, signal, subprocess, sys, time

note, seconds, asked = sys.argv[1], float(sys.argv[2]), sys.argv[3]
quiet = dict(stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def end(*_):
    time.sleep(seconds)
    with open(note, "w") as stream:
        if asked == "start another":
            another = subprocess.Popen(
                [sys.executable, "-c", "import time; time.sleep(120)"], start_new_session=True, **quiet
            )
            stream.write(str(another.pid))
        elif asked == "start again":
            again = subprocess.Popen([sys.executable, "-c", os.environ["STAGE"], *sys.argv[1:]], **quiet)
            stream.write(str(again.pid))
        else:
            stream.write("ended when asked")
    os._exit(0)


def stay(*_):
    # Asked to end, it goes to another folder, or takes its own away, and
    # runs on: as the program it is, or as another one.
    if asked == "remove the folder":
        shutil.rmtree(os.getcwd())
    else:
        os.chdir(sys.argv[4])
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    with open(note, "w") as stream:
        stream.write("went on")
    if asked == "become another program":
        os.execv("/bin/sleep", ["sleep", "120"])


if asked in ("with one below", "leave, one below stays"):
    below = subprocess.Popen(
        [
            sys.executable, "-c", os.environ["STAGE"], note + " below", sys.argv[2],
            "end" if asked == "with one below" else "ignore",
        ],
        stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
    )
    assert below.stdout.readline() == b"up\\n"
    with open(note + " id", "w") as stream:
        stream.write(str(below.pid))
    seconds = 0
if asked in ("leave the folder", "remove the folder", "become another program", "leave, one below stays"):
    signal.signal(signal.SIGTERM, stay)
else:
    signal.signal(signal.SIGTERM, signal.SIG_IGN if asked == "ignore" else end)
print("up", flush=True)
time.sleep(120)
"""

# A script that stands in a folder and runs a command from another one, as a
# job does that an agent or a scheduler started. It notes what the command
# said, and that it went on afterwards.
CALLER = """
import subprocess, sys

note, said, elsewhere, *command = sys.argv[1:]
print("up", flush=True)
done = subprocess.run(command, cwd=elsewhere, capture_output=True, text=True)
with open(said, "w") as stream:
    stream.write(f"status {done.returncode}\\n{done.stdout}{done.stderr}")
with open(note, "w") as stream:
    stream.write("went on")
"""

# What a Nix does that is killed outright: it starts a process in a folder
# and is gone, so that the system's first process is the one above it from
# then on. Prints which process it left. With a terminal's number, the process
# takes that terminal as its own, which Nix never gives a stage.
LEAVE = """
import fcntl, subprocess, sys, termios

folder, terminal, *command = sys.argv[1:]
if terminal == "none":
    streams = dict(stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
else:
    streams = dict(
        stdin=int(terminal), stdout=int(terminal), stderr=int(terminal),
        preexec_fn=lambda: fcntl.ioctl(0, termios.TIOCSCTTY, 0),
    )
left = subprocess.Popen(command, cwd=folder, start_new_session=True, **streams)
if terminal == "none":
    assert left.stdout.readline() == b"up\\n"
print(left.pid)
"""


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
GIT = shutil.which("git")
# What the program asks which processes run: macOS's own lsof and pgrep.
LSOF = Path("/usr/sbin/lsof")
PGREP = Path("/usr/bin/pgrep")
ASKS_PROCESSES = LSOF.exists() and PGREP.exists()
SANDBOX = Path("/usr/bin/sandbox-exec")


def coreutils_folder() -> str | None:
    """The folder of a chmod that is the one of coreutils, where PATH has one."""
    for folder in os.environ.get("PATH", "").split(os.pathsep):
        chmod = Path(folder) / "chmod"
        if not folder or not chmod.is_file():
            continue
        said = subprocess.run([str(chmod), "--version"], capture_output=True, text=True, check=False)
        if said.returncode == 0 and "GNU coreutils" in said.stdout:
            return folder
    return None


COREUTILS = coreutils_folder()
# The profile of the guide's command for training with the network blocked.
NO_NETWORK = "(version 1)(allow default)(deny network* (remote ip))(deny network* (local ip))"
# A sandbox in which nothing below /dev/fd can be opened: bash opens a
# process substitution, < <(...), there.
NO_DEV_FD = '(version 1)(allow default)(deny file-read* (subpath "/dev/fd"))'


def sandbox_starts(profile: str) -> bool:
    """Whether a program can be started in a sandbox here; not inside one."""
    if not SANDBOX.exists():
        return False
    return subprocess.run(
        [str(SANDBOX), "-p", profile, "/usr/bin/true"], capture_output=True, check=False
    ).returncode == 0


@unittest.skipIf(BASH is None, "needs bash 4.4 or later on PATH")
class TrainProgramTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        # Resolved, because the program resolves the folders it is given.
        self.folder = Path(folder.name).resolve()
        self.addCleanup(self.make_removable)

        tools = self.folder / "tools"
        tools.mkdir()
        stand_in = tools / "nix"
        stand_in.write_text(STAND_IN.replace("{python}", sys.executable))
        stand_in.chmod(0o755)

        self.log = self.folder / "nix-calls.jsonl"
        self.package = self.folder / "package"
        self.package.mkdir()
        for name in ("hey_tater.tflite", "hey_tater.esphome.json"):
            (self.package / name).write_text(name)
            (self.package / name).chmod(0o444)

        self.arguments = self.folder / "stage-arguments"
        self.arguments.write_text("phrase=hey tater\nlanguage=en\n")

        self.program = self.folder / "mww-train"
        # What writeShellApplication puts around the text, and the line that
        # nix/train-program.nix prepends.
        self.program.write_text(
            f"#!{BASH}\nset -o errexit\nset -o nounset\nset -o pipefail\n"
            "private_stages=/nix/store/stand-in-private-stages.nix\n" + TRAIN_SH.read_text()
        )
        self.program.chmod(0o755)

        self.environment = dict(
            os.environ,
            PATH=f"{tools}{os.pathsep}{os.environ['PATH']}",
            STAND_IN_LOG=str(self.log),
            STAND_IN_PACKAGE=str(self.package),
        )
        self.store = self.folder / "private"
        self.out = self.folder / "out"

    def make_removable(self):
        for path in [self.folder, *self.folder.rglob("*")]:
            if not path.is_symlink() and path.is_dir():
                path.chmod(0o755)

    # Put in front of the program: a sandbox to run it in.
    inside: tuple[str, ...] = ()
    # The folder the program is started in, where a test names one.
    started_in: Path | None = None

    def no_temporary_file(self) -> str:
        """The profile of a sandbox in which bash can make no file of its
        own: nothing can be written but in the test's folder and under /dev.
        bash writes a here-string of 64 KB or more to a file before a command
        reads it: in a temporary folder (TMPDIR, or one of the system's), and
        where it can write to none of them, in the folder it was started in.
        The test's folder is none of those as long as the program is not
        started in it, so a test that uses this profile starts the program
        in "/" (started_in), and asks lines_read_inside whether the two
        together keep a here-string from being read."""
        return (
            "(version 1)(allow default)(deny file-write*)"
            f'(allow file-write* (subpath "{self.folder}") (subpath "/dev"))'
        )

    @staticmethod
    def lines_read_inside(profile: str, how: str) -> int:
        """How many lines a loop of bash reads inside that sandbox, started
        in "/", from 70,000 bytes that reach it through a here-string or a
        process substitution. 0 says that bash could not hand them over: a
        reader of the program's that took its answer that way would read
        nothing of it there."""
        source = {
            "here-string": '<<< "$text"',
            "process substitution": "< <(printf '%s\\n' \"$text\")",
        }[how]
        result = subprocess.run(
            [
                str(SANDBOX), "-p", profile, BASH, "-c",
                "text=\"$(printf '%*s' 70000 '')\"; lines=0; "
                f"while IFS= read -r line; do lines=$((lines + 1)); done {source}; "
                'echo "$lines"',
            ],
            capture_output=True,
            text=True,
            check=False,
            cwd="/",
        )
        return int(result.stdout)

    def run_program(
        self, *arguments: str, cwd: Path | None = None, **environment: str
    ) -> subprocess.CompletedProcess:
        return subprocess.run(
            [*self.inside, str(self.program), *arguments],
            capture_output=True,
            text=True,
            check=False,
            cwd=self.started_in if cwd is None else cwd,
            env={**self.environment, **environment},
        )

    def train(self, *arguments: str, **environment: str) -> subprocess.CompletedProcess:
        return self.run_program(
            "--stage-arguments", str(self.arguments),
            "--private-store", str(self.store),
            "--out", str(self.out),
            *arguments,
            **environment,
        )

    def records(self) -> list[dict]:
        if not self.log.exists():
            return []
        return [json.loads(line) for line in self.log.read_text().splitlines()]

    def calls(self) -> list[list[str]]:
        return [record["arguments"] for record in self.records()]

    def store_folder(self, call: list[str]) -> Path:
        """The folder of the store a call addresses, read the way Nix reads it."""
        query = call[call.index("--store") + 1].partition("?")[2]
        parts = dict(part.split("=", 1) for part in query.split("&"))
        return Path(urllib.parse.unquote(parts["store"])).parent

    def build_call(self) -> list[str]:
        builds = [call for call in self.calls() if call[:1] == ["build"]]
        self.assertEqual(len(builds), 1, builds)
        return builds[0]

    def options(self, call: list[str]) -> dict[str, str]:
        return {call[i + 1]: call[i + 2] for i, word in enumerate(call) if word == "--option"}

    def stage_arguments(self, call: list[str]) -> dict[str, str]:
        return {call[i + 1]: call[i + 2] for i, word in enumerate(call) if word == "--argstr"}

    def recordings(self, name: str, *files: str) -> Path:
        folder = self.folder / name
        folder.mkdir()
        for file in files:
            (folder / file).parent.mkdir(parents=True, exist_ok=True)
            (folder / file).write_bytes(b"RIFF")
        return folder

    def private_store(
        self, folder: Path, *others: str, parts: tuple[str, ...] = ("store", "state", "log")
    ) -> None:
        """A folder that looks like a used private store, read-only like one."""
        for part in parts:
            (folder / part / "inside").mkdir(parents=True)
            (folder / part / "inside" / "file").write_text(part)
            (folder / part / "inside" / "file").chmod(0o444)
            (folder / part / "inside").chmod(0o555)
        for other in others:
            (folder / other).parent.mkdir(parents=True, exist_ok=True)
            (folder / other).write_text(other)

    # ── What is handed to Nix ────────────────────────────────────────────────

    def test_stages_are_built_in_the_private_store_and_nowhere_else(self):
        result = self.train()

        self.assertEqual(result.returncode, 0, result.stderr)
        call = self.build_call()
        store = str(self.store)
        # The temporary folder's name may hold what a URL writes otherwise.
        self.assertEqual(
            call[call.index("--store") + 1],
            "local?" + "&".join(
                f"{part}={urllib.parse.quote(f'{store}/{part}', safe='/._~-')}" for part in ("store", "state", "log")
            ),
        )
        self.assertEqual(
            self.options(call),
            {
                "builders": "",
                "substitute": "false",
                "post-build-hook": "",
                "pre-build-hook": "",
                "run-diff-hook": "false",
                "sync-before-registering": "true",
                "build-dir": f"{store}/state/builds",
                "min-free": "0",
            },
        )
        self.assertEqual(
            call[call.index("-f") + 1 : call.index("-f") + 3],
            ["/nix/store/stand-in-private-stages.nix", "package"],
        )
        self.assertIn("--no-link", call)
        self.assertIn("--print-out-paths", call)
        self.assertEqual(stat.S_IMODE(self.store.stat().st_mode), 0o700)

    def test_nix_is_told_not_to_collect_the_private_store_in_a_training_and_in_a_dry_run(self):
        # Where nix.conf sets min-free and the disk is below it, Nix collects
        # garbage as soon as it writes a new file into a store. No link leads
        # to a stage of the private store, so every finished stage would go,
        # and a dry run writes such files too.
        for arguments in ((), ("--dry-run",)):
            with self.subTest(arguments=arguments):
                self.log.unlink(missing_ok=True)

                result = self.train(*arguments)

                self.assertEqual(result.returncode, 0, result.stderr)
                call = self.build_call()
                self.assertEqual("--dry-run" in call, bool(arguments))
                self.assertEqual(self.options(call)["min-free"], "0")

    def test_values_reach_the_stages_as_they_are_written(self):
        values = {
            "phrase": "hey tater's (new) $HOME `word`",
            "language": "en,ja",
            "artifactSlug": "",
            "generatedFeatures": "/nix/store/a-features:/nix/store/b-features",
            "equation": "a=b=c",
            "glob": "* ? [x]",
            "quotes": "\"double\" 'single' \\back",
        }
        self.arguments.write_text("".join(f"{name}={value}\n" for name, value in values.items()))

        result = self.train()

        self.assertEqual(result.returncode, 0, result.stderr)
        # The stages take both recording folders by name; "" is none.
        self.assertEqual(
            self.stage_arguments(self.build_call()), {**values, "personalDir": "", "negativeDir": ""}
        )

    def test_last_line_without_a_line_end_is_not_dropped(self):
        self.arguments.write_text("phrase=hey tater\nlanguage=en,ja")

        self.train()

        self.assertEqual(self.stage_arguments(self.build_call())["language"], "en,ja")

    def test_line_that_is_not_a_value_stops_the_program(self):
        self.arguments.write_text("phrase=hey tater\nnot a value\n")

        result = self.train()

        self.assertEqual(result.returncode, 2)
        self.assertIn("not a name=value line", result.stderr)
        self.assertEqual([call for call in self.calls() if call[:1] == ["build"]], [])

    def test_boundary_model_is_another_attribute(self):
        self.train("--with-boundary")

        call = self.build_call()
        self.assertEqual(call[call.index("-f") + 2], "packageWithBoundary")

    def test_store_address_survives_names_that_mean_something_in_a_url(self):
        for name in ("R&D", "a+b", "x%41y", "録音 メモ", "a#b?c=d", "plain-name_1.2~"):
            with self.subTest(name=name):
                self.log.unlink(missing_ok=True)
                self.store = self.folder / name / "store folder"

                result = self.train()

                self.assertEqual(result.returncode, 0, result.stderr)
                call = self.build_call()
                address = call[call.index("--store") + 1]
                kind, _, query = address.partition("?")
                self.assertEqual(kind, "local")
                # Read the way Nix reads it: split at "&", then decode %XX.
                decoded = {
                    part.partition("=")[0]: urllib.parse.unquote(part.partition("=")[2])
                    for part in query.split("&")
                }
                store = str(self.store)
                self.assertEqual(
                    decoded,
                    {"store": f"{store}/store", "state": f"{store}/state", "log": f"{store}/log"},
                )
                self.assertEqual(
                    address,
                    "local?"
                    + "&".join(
                        f"{part}={urllib.parse.quote(f'{store}/{part}', safe='/._~-')}"
                        for part in ("store", "state", "log")
                    ),
                )
                # The working folders are a plain setting, not part of a URL.
                self.assertEqual(self.options(call)["build-dir"], f"{store}/state/builds")

    def test_store_reached_through_a_link_is_addressed_where_it_is(self):
        real = self.folder / "real store"
        real.mkdir()
        link = self.folder / "link"
        link.symlink_to(real)
        self.store = link

        result = self.train()

        self.assertEqual(result.returncode, 0, result.stderr)
        call = self.build_call()
        self.assertIn(urllib.parse.quote(f"{real}/store", safe="/._~-"), call[call.index("--store") + 1])

    def test_store_on_the_nix_volume_is_refused(self):
        self.store = Path("/nix/var/mww-private-test")

        result = self.train()

        self.assertEqual(result.returncode, 2)
        self.assertIn("outside /nix", result.stderr)
        self.assertEqual(self.calls(), [])

    @unittest.skipIf(os.access("/nix", os.W_OK), "here a mistake of the program could change /nix")
    def test_store_that_is_the_nix_volume_or_leads_into_it_is_refused(self):
        link = self.folder / "link"
        link.symlink_to("/nix")
        names = ["/nix", "/nix/"]
        if Path("/nix/var").is_dir():
            # Only reading where the link leads tells that this is /nix.
            names += [str(link), f"{link}/var/mww-private-test"]
        for given in names:
            with self.subTest(given=given):
                result = self.run_program(
                    "--stage-arguments", str(self.arguments), "--private-store", given, "--out", str(self.out)
                )

                self.assertEqual(result.returncode, 2)
                self.assertIn("--private-store must be outside /nix.", result.stderr)
        self.assertFalse(Path("/nix/var/mww-private-test").exists())
        self.assertEqual(self.calls(), [])

    def test_nix_without_the_build_dir_setting_is_refused_before_building(self):
        result = self.train(STAND_IN_CONFIG_STATUS="1")

        self.assertEqual(result.returncode, 1)
        self.assertIn("build-dir", result.stderr)
        self.assertEqual([call for call in self.calls() if call[:1] == ["build"]], [])

    def test_program_without_a_training_says_so(self):
        result = self.run_program("--private-store", str(self.store), "--out", str(self.out))

        self.assertEqual(result.returncode, 2)
        self.assertIn("--stage-arguments is missing", result.stderr)
        self.assertEqual(self.calls(), [])

    def test_missing_and_unknown_arguments_are_refused(self):
        for arguments, message in (
            (["--out", str(self.out)], "--private-store is required"),
            (["--private-store", str(self.store)], "--out is required"),
            (["--delete-private-store"], "--private-store is required"),
            (["--dry-run", "--delete-private-store"], "--private-store is required"),
            (["--private-store", str(self.store), "--out", str(self.out), "--frobnicate"], "Unknown argument"),
        ):
            with self.subTest(arguments=arguments):
                result = self.run_program("--stage-arguments", str(self.arguments), *arguments)

                self.assertEqual(result.returncode, 2)
                self.assertIn(message, result.stderr)
        self.assertEqual(self.calls(), [])

    def test_option_without_its_value_is_refused(self):
        personal = self.recordings("personal", "one.wav")
        cases = {
            "empty": (["--personal", ""], "--personal needs a value"),
            "empty negative": (["--negative", ""], "--negative needs a value"),
            "last word": (["--negative"], "--negative needs a value"),
            "an option follows": (["--personal", "--with-boundary"], "the next word is the option --with-boundary"),
            "twice": (["--personal", str(personal), "--personal", str(personal)], "--personal was given twice"),
            "store twice": (["--private-store", str(self.store)], "--private-store was given twice"),
            "arguments twice": (["--stage-arguments", str(self.arguments)], "--stage-arguments was given twice"),
        }
        for name, (arguments, message) in cases.items():
            with self.subTest(name=name):
                result = self.train(*arguments)

                self.assertEqual(result.returncode, 2)
                self.assertIn(message, result.stderr)
        self.assertEqual(self.calls(), [])
        self.assertFalse(self.store.exists())

    def test_folders_are_found_whatever_cdpath_says(self):
        work = self.folder / "work"
        (work / "rec").mkdir(parents=True)
        (work / "rec" / "one.wav").write_bytes(b"RIFF")
        # Folders of the same names that an exported CDPATH would find first.
        elsewhere = self.folder / "elsewhere"
        (elsewhere / "rec").mkdir(parents=True)
        (elsewhere / "private").mkdir()

        for cdpath in (f"{elsewhere}:.", "."):
            with self.subTest(cdpath=cdpath):
                self.log.unlink(missing_ok=True)

                result = self.run_program(
                    "--stage-arguments", str(self.arguments),
                    "--private-store", "private", "--out", "out", "--personal", "rec",
                    cwd=work, CDPATH=cdpath,
                )

                self.assertEqual(result.returncode, 0, result.stderr)
                call = self.build_call()
                self.assertEqual(self.store_folder(call), work / "private")
                self.assertEqual(self.options(call)["build-dir"], f"{work}/private/state/builds")
                self.assertEqual(self.stage_arguments(call)["personalDir"], str(work / "rec"))
        self.assertEqual(list((elsewhere / "private").iterdir()), [])

    def test_store_is_addressed_by_the_name_the_volume_keeps(self):
        stored = self.folder / "CaseDir" / "Private"
        stored.mkdir(parents=True)
        typed = self.folder / "casedir" / "private"
        if not typed.is_dir():
            self.skipTest("this volume tells names apart by the case of their letters")
        self.store = typed

        result = self.train()

        self.assertEqual(result.returncode, 0, result.stderr)
        # One folder is one store: another spelling would be another address,
        # and every private stage would be built a second time.
        self.assertEqual(str(self.store_folder(self.build_call())), str(stored))

    def test_slashes_after_the_store_name_the_same_store(self):
        result = self.run_program(
            "--stage-arguments", str(self.arguments),
            "--private-store", f"{self.store}//", "--out", str(self.out),
        )

        self.assertEqual(result.returncode, 0, result.stderr)
        call = self.build_call()
        self.assertEqual(self.store_folder(call), self.store)
        self.assertEqual(self.options(call)["build-dir"], f"{self.store}/state/builds")

    def test_store_link_that_leads_nowhere_stops_the_training(self):
        link = self.folder / "link"
        link.symlink_to(self.folder / "volume that is not mounted")

        for given in (str(link), f"{link}/"):
            with self.subTest(given=given):
                result = self.run_program(
                    "--stage-arguments", str(self.arguments), "--private-store", given, "--out", str(self.out)
                )

                self.assertEqual(result.returncode, 1, result.stdout)
                self.assertEqual(result.stdout, "")
                self.assertEqual(
                    result.stderr,
                    f"--private-store {link} is a link to a folder that is not there or cannot be reached (a "
                    "volume that is not mounted? a folder that cannot be entered?).\n",
                )
        self.assertEqual(self.calls(), [])

    @unittest.skipIf(os.geteuid() == 0, "the administrator can enter every folder")
    def test_store_at_or_below_a_link_that_cannot_be_followed_stops_the_training(self):
        # The name is, or leads through, a link that leads nowhere, as one
        # to a volume that is not mounted, or into a folder that is closed.
        # The link does not say where the store would be, and the folder
        # that holds the link is not that place. It is said in the program's
        # own sentence: mkdir, which would fail there, is not asked.
        closed = self.folder / "closed"
        (closed / "inner").mkdir(parents=True)
        self.addCleanup(self.open_again, closed)
        into = self.folder / "link into the closed folder"
        into.symlink_to(closed / "inner")
        nowhere = self.folder / "link that leads nowhere"
        nowhere.symlink_to(self.folder / "volume that is not mounted")
        closed.chmod(0o000)
        cannot = (
            "is a link to a folder that is not there or cannot be reached (a volume that is not mounted? a folder "
            "that cannot be entered?)"
        )

        cases = (
            # The store's own name is such a link, with a slash at its end too.
            *(
                (store, f"--private-store {link} {cannot}.\n")
                for link in (into, nowhere)
                for store in (link, f"{link}/")
            ),
            # The name leads through one.
            *(
                (store, f"--private-store {store}: {link} {cannot}, so mww-train cannot tell where the store is.\n")
                for link, store in (
                    (into, into / "private"),
                    (nowhere, nowhere / "private"),
                    (nowhere, nowhere / "not there" / "private"),
                )
            ),
        )
        for store, said in cases:
            for arguments in ((), ("--dry-run",)):
                with self.subTest(store=str(store), arguments=arguments):
                    self.store = store
                    result = self.train(*arguments)

                    self.assertEqual(result.returncode, 1, result.stdout)
                    self.assertEqual(result.stdout, "")
                    self.assertEqual(result.stderr, said)
        self.assertEqual(self.calls(), [])
        closed.chmod(0o755)
        self.assertEqual(self.tree(closed), ["inner"])

    def test_folder_named_with_a_dash_is_the_folder_of_that_name(self):
        # For cd, "-" is the folder the shell was in before.
        work = self.folder / "work"
        (work / "-").mkdir(parents=True)
        (work / "-" / "dash.wav").write_bytes(b"RIFF")
        previous = self.recordings("previous", "previous.wav")

        result = self.run_program(
            "--stage-arguments", str(self.arguments),
            "--private-store", "private", "--out", "out", "--personal", "-",
            cwd=work, OLDPWD=str(previous),
        )

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.stage_arguments(self.build_call())["personalDir"], str(work / "-"))

        self.log.unlink()
        (work / "-" / "dash.wav").unlink()
        result = self.run_program(
            "--stage-arguments", str(self.arguments), "--private-store", "-", "--out", "out",
            cwd=work, OLDPWD=str(previous),
        )

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.store_folder(self.build_call()), work / "-")
        self.assertEqual([path.name for path in previous.iterdir()], ["previous.wav"])

    def test_folders_whose_names_start_with_a_dash_are_folders(self):
        work = self.folder / "work"
        (work / "-rec").mkdir(parents=True)
        (work / "-rec" / "one.wav").write_bytes(b"RIFF")

        result = self.run_program(
            "--stage-arguments", str(self.arguments),
            "--private-store", "-private", "--out", "-out", "--personal", "-rec",
            cwd=work,
        )

        self.assertEqual(result.returncode, 0, result.stderr)
        call = self.build_call()
        self.assertEqual(self.store_folder(call), work / "-private")
        self.assertEqual(self.stage_arguments(call)["personalDir"], str(work / "-rec"))
        self.assertEqual(stat.S_IMODE((work / "-private").stat().st_mode), 0o700)
        self.assertEqual(
            sorted(path.name for path in (work / "-out").iterdir()),
            ["hey_tater.esphome.json", "hey_tater.tflite"],
        )
        self.assertIn("hey_tater.tflite", result.stdout)

    def test_folder_whose_name_ends_in_a_line_break_is_not_taken_for_another(self):
        # The answer of pwd is read without the line break at its end, which
        # is the name of the folder beside it.
        named = self.folder / "named\n"
        named.mkdir()
        (named / "meant.wav").write_bytes(b"RIFF")
        beside = self.recordings("named", "beside.wav")

        result = self.train("--personal", str(named))

        self.assertNotEqual(result.returncode, 0)
        self.assertIn("cannot be used", result.stderr)
        self.assertEqual(self.calls(), [])

        self.private_store(named)
        self.private_store(beside)
        before = self.tree(beside)

        result = self.delete(str(named))

        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(self.tree(beside), before)
        self.assertTrue((named / "store").is_dir())

    def test_store_name_that_is_a_file_is_refused(self):
        self.store.write_text("a file")

        result = self.train()

        self.assertEqual(result.returncode, 2)
        self.assertIn(f"--private-store {self.store} is not a folder", result.stderr)
        self.assertEqual(self.store.read_text(), "a file")
        self.assertEqual(self.calls(), [])

    def store_folders_are_made_private(self, tools: str) -> None:
        for mode in (0o755, 0o2755, 0o1777, 0o6770):
            with self.subTest(tools=tools, mode=oct(mode)):
                self.log.unlink(missing_ok=True)
                self.store = self.folder / f"private {mode:o}"
                self.store.mkdir()
                # A folder takes the set-group-id bit only with a group that
                # its owner is in.
                os.chown(self.store, -1, os.getegid())
                self.store.chmod(mode)
                if stat.S_IMODE(self.store.stat().st_mode) != mode:
                    self.skipTest(f"a folder does not take the mode {mode:o} here")

                result = self.train()

                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(stat.S_IMODE(self.store.stat().st_mode), 0o700)
                self.assertEqual(self.store_folder(self.build_call()), self.store)

    def test_store_folder_that_was_there_is_made_private(self):
        # Mode 700 and nothing else: the set-id bits and the sticky bit go
        # too. With the tools on PATH, whichever they are.
        self.store_folders_are_made_private("on PATH")

    @unittest.skipIf(
        COREUTILS is None,
        "no chmod of coreutils on PATH, which the built program uses: docs/nix.md has the command that brings one",
    )
    def test_store_folder_that_was_there_is_made_private_by_the_chmod_of_the_built_program(self):
        # The built program puts coreutils first on PATH. Their chmod leaves
        # the set-id bits of a folder as they are when the mode it is given
        # has fewer than five digits. The system's own chmod clears them
        # either way, and cannot show why the program writes five.
        self.environment["PATH"] = os.pathsep.join([str(self.folder / "tools"), COREUTILS, os.environ["PATH"]])
        self.store_folders_are_made_private("of coreutils")

    @unittest.skipIf(os.geteuid() == 0, "the administrator can enter every folder")
    def test_store_that_its_owner_cannot_enter_is_opened(self):
        work = self.folder / "work"
        work.mkdir()
        for mode in (0o000, 0o600):
            # Named from the root, and from the folder the command is run in:
            # there also with a name that a tool takes for options.
            for given in (str(work / f"private {mode:o}"), f"relative {mode:o}", f"-dash {mode:o}"):
                with self.subTest(mode=oct(mode), given=given):
                    self.log.unlink(missing_ok=True)
                    store = work / given
                    store.mkdir()
                    store.chmod(mode)

                    result = self.run_program(
                        "--stage-arguments", str(self.arguments), "--private-store", given, "--out", str(self.out),
                        cwd=work,
                    )

                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertEqual(stat.S_IMODE(store.stat().st_mode), 0o700)
                    self.assertEqual(self.store_folder(self.build_call()), store)

    @unittest.skipIf(os.geteuid() == 0, "the administrator can enter every folder")
    def test_store_that_cannot_be_entered_is_left_as_found_when_it_is_refused(self):
        flake = self.flake_folder("project")
        for mode in (0o000, 0o600):
            with self.subTest(mode=oct(mode)):
                self.store = flake / f"private {mode:o}"
                self.store.mkdir()
                self.store.chmod(mode)

                result = self.train()

                self.assertEqual(result.returncode, 2)
                self.assertIn(f"--private-store {self.store} is inside {flake}, which holds a flake.nix", result.stderr)
                # Only a folder that is accepted is opened.
                self.assertEqual(stat.S_IMODE(self.store.stat().st_mode), mode)
        self.assertEqual(self.calls(), [])

    @unittest.skipIf(os.geteuid() == 0, "the administrator can enter every folder")
    def test_store_that_cannot_be_entered_is_asked_again_once_it_is_open(self):
        # What a folder holds cannot be seen before it is opened: the note of
        # a deletion, a flake.nix of its own. A folder that is refused then
        # gets back the mode it was found with.
        for mode in (0o000, 0o600):
            with self.subTest(holds="the note of a deletion", mode=oct(mode)):
                self.store = self.folder / f"being deleted {mode:o}"
                self.store.mkdir()
                self.private_store(self.store, ".mww-train-deleting", parts=("state", "log"))
                self.store.chmod(mode)

                result = self.train()

                self.assertEqual(result.returncode, 1)
                self.assertIn(
                    f"--private-store {self.store}: this store is being deleted, or a deletion of it was interrupted",
                    result.stderr,
                )
                self.assertEqual(stat.S_IMODE(self.store.stat().st_mode), mode)
            with self.subTest(holds="a flake.nix", mode=oct(mode)):
                self.store = self.flake_folder(f"flake {mode:o}")
                self.store.chmod(mode)

                result = self.train()

                self.assertEqual(result.returncode, 2)
                self.assertIn(
                    f"--private-store {self.store} is inside {self.store}, which holds a flake.nix", result.stderr
                )
                self.assertEqual(stat.S_IMODE(self.store.stat().st_mode), mode)
        self.assertEqual(self.calls(), [])

    @unittest.skipIf(GIT is None, "needs git on PATH")
    @unittest.skipIf(os.geteuid() == 0, "the administrator can enter every folder")
    def test_store_that_cannot_be_entered_and_is_a_repository_with_a_flake_is_refused(self):
        self.store = self.repository("store repository", "flake.nix", "store/kept/file")
        self.git(self.store, "add", "flake.nix", "store")
        self.store.chmod(0o000)

        result = self.train()

        self.assertEqual(result.returncode, 2)
        self.assertIn(f"--private-store {self.store} holds files that Git tracks (store/kept/file)", result.stderr)
        self.assertEqual(stat.S_IMODE(self.store.stat().st_mode), 0o000)
        self.assertEqual(self.calls(), [])

    @unittest.skipIf(os.geteuid() == 0, "the administrator can enter every folder")
    def test_store_that_is_refused_once_it_is_open_gets_back_all_of_its_mode(self):
        # The mode it was found with is all of it, not only who may read,
        # write and enter: the sticky bit and the set-id bits too, also where
        # the rest is written with fewer than three digits.
        for mode in (0o1600, 0o1000, 0o2600, 0o2000, 0o4600, 0o6000, 0o020, 0o007):
            with self.subTest(mode=oct(mode)):
                self.store = self.folder / f"being deleted {mode:o}"
                self.store.mkdir()
                self.private_store(self.store, ".mww-train-deleting", parts=("state", "log"))
                # A folder takes the set-group-id bit only with a group that
                # its owner is in.
                os.chown(self.store, -1, os.getegid())
                self.store.chmod(mode)
                if stat.S_IMODE(self.store.stat().st_mode) != mode:
                    self.skipTest(f"a folder does not take the mode {mode:o} here")

                result = self.train()

                self.assertEqual(result.returncode, 1)
                self.assertIn(f"--private-store {self.store}: this store is being deleted", result.stderr)
                self.assertEqual(stat.S_IMODE(self.store.stat().st_mode), mode)
        self.assertEqual(self.calls(), [])

    def kept_out_by_an_access_list(self, folder: Path, *flags: str) -> bool:
        """Give the folder an access list entry that keeps this user from
        entering it, whatever its mode says. With flags, the entry is for
        what is made in the folder. False where no such entry can be made."""
        chmod = Path("/bin/chmod")
        if not chmod.exists():
            return False
        entry = ",".join((f"{pwd.getpwuid(os.geteuid()).pw_name} deny search", *flags))
        self.addCleanup(subprocess.run, [str(chmod), "-N", str(folder)], capture_output=True, check=False)
        return subprocess.run([str(chmod), "+a", entry, str(folder)], capture_output=True, check=False).returncode == 0

    @unittest.skipIf(os.geteuid() == 0, "the administrator can enter every folder")
    def test_store_that_something_else_than_its_mode_closes_is_left_to_the_user(self):
        # chmod 700 does not open a folder that an access list entry closes.
        # The program says so itself, where the shell's "cd: ...: Permission
        # denied" would be all, and the folder gets back the mode it had.
        for mode in (0o755, 0o000):
            with self.subTest(mode=oct(mode)):
                self.store = self.folder / f"closed by a list {mode:o}"
                self.store.mkdir()
                if not self.kept_out_by_an_access_list(self.store) or os.access(self.store, os.X_OK):
                    self.skipTest("no access list entry closes a folder here")
                self.store.chmod(mode)

                result = self.train()

                self.assertEqual(result.returncode, 1)
                self.assertEqual(
                    result.stderr,
                    f"--private-store {self.store} cannot be entered, although its mode allows it now: something "
                    "else keeps its owner out (an access list entry? ls -lde shows them). mww-train changes the "
                    "mode only.\nThe folder has the mode it was found with again.\n",
                )
                self.assertEqual(stat.S_IMODE(self.store.stat().st_mode), mode)

        # A folder that is made takes such an entry from the one above it.
        # There is no mode to give back: the new folder keeps the one it got.
        with self.subTest(mode="of a new folder"):
            above = self.folder / "hands a list down"
            above.mkdir()
            self.store = above / "private"
            # Registered first, so that it is done after the store's own.
            self.addCleanup(subprocess.run, ["/bin/chmod", "-N", str(self.store)], capture_output=True, check=False)
            if not self.kept_out_by_an_access_list(above, "directory_inherit", "only_inherit"):
                self.skipTest("no access list entry is handed down here")

            result = self.train()

            self.assertEqual(result.returncode, 1)
            self.assertEqual(
                result.stderr,
                f"--private-store {self.store} cannot be entered, although its mode allows it now: something "
                "else keeps its owner out (an access list entry? ls -lde shows them). mww-train changes the "
                "mode only.\n",
            )
            self.assertEqual(stat.S_IMODE(self.store.stat().st_mode), 0o700)
        self.assertEqual(self.calls(), [])

    @unittest.skipIf(os.geteuid() == 0, "the administrator can enter every folder")
    def test_store_whose_place_cannot_be_learnt_is_left_to_the_user(self):
        # The folder the command is run in, named ".", and a folder above the
        # store: where they cannot be entered, nothing says where the store
        # is, and their mode is not mww-train's to change.
        work = self.folder / "work"
        closed = work / "closed"
        (closed / "sub").mkdir(parents=True)
        # The command is started in the folder, which is closed only then.
        close = ("/bin/sh", "-c", 'chmod 000 "$0" && exec "$@"')
        cases = (
            (".", closed, ".", "--private-store .: the folder . cannot be entered"),
            # The name is shown as the program reads it, without the "/" at its end.
            ("./", closed, ".", "--private-store .: the folder . cannot be entered"),
            ("..", closed / "sub", "..", "--private-store .. cannot be entered"),
            (str(closed / "new" / "private"), work, "closed",
             f"--private-store {closed}/new/private: the folder {closed} cannot be entered"),
        )
        for given, cwd, closes, message in cases:
            with self.subTest(given=given):
                closed.chmod(0o755)
                inside = self.inside
                self.inside = (*inside, *close, closes)
                try:
                    result = self.run_program(
                        "--stage-arguments", str(self.arguments), "--private-store", given, "--out", str(self.out),
                        cwd=cwd,
                    )
                finally:
                    self.inside = inside

                self.assertEqual(result.returncode, 1, result.stderr)
                self.assertIn(message, result.stderr)
                self.assertIn("Set its mode yourself (chmod 700", result.stderr)
                self.assertEqual(stat.S_IMODE(closed.stat().st_mode), 0o000)
        closed.chmod(0o755)
        self.assertEqual(self.tree(work), ["closed", "closed/sub"])
        self.assertEqual(self.calls(), [])

    def test_store_below_a_file_is_refused(self):
        (self.folder / "a file").write_text("a file")
        self.store = self.folder / "a file" / "private"

        result = self.train()

        self.assertEqual(result.returncode, 2)
        self.assertIn(f"--private-store {self.store}: {self.folder}/a file is not a folder", result.stderr)
        self.assertEqual(self.calls(), [])

    @unittest.skipIf(os.geteuid() == 0, "the administrator can enter every folder")
    def test_store_that_cannot_be_entered_through_a_link_is_left_to_the_user(self):
        # The link does not say where the folder is, and the folder cannot be
        # asked. Its mode is not changed before its place is known.
        real = self.folder / "real store"
        real.mkdir()
        real.chmod(0o000)
        link = self.folder / "link"
        link.symlink_to(real)
        self.store = link

        result = self.train()

        self.assertEqual(result.returncode, 1)
        self.assertIn(f"--private-store {link} cannot be entered", result.stderr)
        self.assertIn("chmod 700", result.stderr)
        self.assertEqual(stat.S_IMODE(real.stat().st_mode), 0o000)
        self.assertEqual(self.calls(), [])

    @unittest.skipIf(os.geteuid() == 0, "the administrator can enter every folder")
    def test_folder_that_something_else_than_its_mode_closes_is_not_said_to_be_closed_by_its_mode(self):
        # An access list entry keeps the user out of a folder whose mode lets
        # them in. chmod 700 does not open it, so the program does not say
        # that it would: through a link, and for a folder above the store.
        real = self.folder / "real store"
        real.mkdir()
        # Set, and not left to the umask the tests are run with.
        real.chmod(0o755)
        if not self.kept_out_by_an_access_list(real) or os.access(real, os.X_OK):
            self.skipTest("no access list entry closes a folder here")
        link = self.folder / "link"
        link.symlink_to(real)
        self.store = link

        result = self.train()

        self.assertEqual(result.returncode, 1)
        self.assertEqual(
            result.stderr,
            f"--private-store {link} cannot be entered, although its mode allows it: something else keeps its "
            "owner out (an access list entry? ls -lde shows them). mww-train changes the mode only.\n",
        )
        self.assertEqual(stat.S_IMODE(real.stat().st_mode), 0o755)

        above = self.folder / "above"
        (above / "private").mkdir(parents=True)
        above.chmod(0o755)
        self.assertTrue(self.kept_out_by_an_access_list(above))
        self.store = above / "private"

        result = self.train()

        self.assertEqual(result.returncode, 1)
        self.assertEqual(
            result.stderr,
            f"--private-store {self.store}: the folder {above} cannot be entered, although its mode allows it: "
            "something else keeps its owner out (an access list entry? ls -lde shows them). So mww-train cannot "
            "tell where the store is.\n",
        )
        self.assertEqual(stat.S_IMODE(above.stat().st_mode), 0o755)
        self.assertEqual(self.calls(), [])

    @unittest.skipIf(os.geteuid() == 0, "the administrator can enter every folder")
    def test_folder_of_another_account_is_said_to_be_closed_by_its_mode(self):
        # Its mode lets its owner in, and this user is not its owner. What
        # keeps this user out is the mode, and no access list is suspected.
        above = Path("/var/root")
        found = above.stat() if above.is_dir() else None
        if found is None or found.st_uid == os.geteuid() or not found.st_mode & 0o100 or os.access(above, os.X_OK):
            self.skipTest("no folder of another account here that its mode closes to this one")
        self.store = above / "a store of the test" / "private"

        result = self.train()

        self.assertEqual(result.returncode, 1)
        self.assertIn("cannot be entered (its mode does not allow it), so mww-train cannot tell", result.stderr)
        self.assertNotIn("although its mode allows it", result.stderr)
        self.assertEqual(self.calls(), [])

    @unittest.skipIf(os.geteuid() == 0, "the administrator can enter every folder")
    def test_store_that_cannot_be_made_all_the_way_says_what_was_left(self):
        # mkdir can stop half way to a new store. Here the first folder it
        # makes takes an access list entry from the one above it, and cannot
        # be entered to make the second.
        above = self.folder / "hands a list down"
        above.mkdir()
        first = above / "new"
        self.store = first / "private"
        # Registered first, so that it is done after the entry above is gone.
        self.addCleanup(subprocess.run, ["/bin/chmod", "-N", str(first)], capture_output=True, check=False)
        if not self.kept_out_by_an_access_list(above, "directory_inherit", "only_inherit"):
            self.skipTest("no access list entry is handed down here")

        result = self.train()

        self.assertEqual(result.returncode, 1)
        self.assertIn("mkdir: ", result.stderr)
        self.assertTrue(
            result.stderr.endswith(
                f"--private-store {self.store} could not be made; mkdir says why above.\n"
                f"On the way to it {first} was made, and is left in place.\n"
            ),
            result.stderr,
        )
        self.assertTrue(first.is_dir())
        self.assertEqual(self.calls(), [])

    @unittest.skipIf(os.geteuid() == 0, "the administrator can write into every folder")
    def test_store_that_cannot_be_made_at_all_names_no_folder_that_was_left(self):
        # mkdir stops at the first folder it would make: the one above it
        # takes nothing new. No folder was made, and none is said to be left.
        above = self.folder / "takes nothing new"
        above.mkdir()
        above.chmod(0o555)
        self.addCleanup(above.chmod, 0o755)
        self.store = above / "new" / "private"

        result = self.train()

        self.assertEqual(result.returncode, 1)
        self.assertIn("mkdir: ", result.stderr)
        self.assertTrue(
            result.stderr.endswith(f"--private-store {self.store} could not be made; mkdir says why above.\n"),
            result.stderr,
        )
        self.assertNotIn("is left in place", result.stderr)
        self.assertEqual(os.listdir(above), [])
        self.assertEqual(self.calls(), [])

    def test_new_store_whose_name_ends_in_a_line_break_leaves_nothing_behind(self):
        work = self.folder / "work"
        work.mkdir()
        self.store = work / "x" / "y" / "new\n"

        result = self.train()

        self.assertEqual(result.returncode, 1)
        self.assertIn("cannot be used", result.stderr)
        self.assertEqual(self.tree(work), [])
        self.assertEqual(self.calls(), [])

    def test_no_nix_on_path_is_said(self):
        (self.folder / "tools" / "nix").unlink()

        result = self.train(PATH=f"{self.folder / 'tools'}:/usr/bin:/bin")

        self.assertEqual(result.returncode, 1)
        self.assertIn("none answered", result.stderr)

    def test_nix_before_2_32_is_refused_before_building(self):
        for version in (
            "nix (Nix) 2.31.2",
            "nix (Nix) 2.24.9",
            "nix (Nix) 2.4",
            "nix (Nix) 1.11.16",
            "nix (Determinate Nix 3.0.0) 2.26.3",
        ):
            with self.subTest(version=version):
                result = self.train(STAND_IN_VERSION=version)

                self.assertEqual(result.returncode, 1)
                self.assertIn(f"mww-train needs Nix 2.32 or later; the nix on PATH is: {version}", result.stderr)
        self.assertEqual([call for call in self.calls() if call[:1] == ["build"]], [])

    def test_nix_from_2_32_on_is_accepted(self):
        for version in (
            "nix (Nix) 2.32.0",
            "nix (Nix) 2.34.8",
            "nix (Nix) 2.100.1",
            "nix (Nix) 3.0.0",
            "nix (Nix) 2.33.0pre20260101_0123abc",
            "nix (Determinate Nix 3.13.2) 2.33.1",
        ):
            with self.subTest(version=version):
                self.log.unlink(missing_ok=True)

                result = self.train(STAND_IN_VERSION=version)

                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(result.stderr, "")
                self.build_call()

    def test_version_that_is_not_a_number_is_noted_and_the_run_goes_on(self):
        result = self.train(STAND_IN_VERSION="nix (Some Nix) unstable")

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("does not give its version as a number (nix (Some Nix) unstable)", result.stderr)
        self.build_call()

    # ── The model files ──────────────────────────────────────────────────────

    def test_model_files_are_copied_and_can_be_replaced(self):
        result = self.train()

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(
            sorted(path.name for path in self.out.iterdir()),
            ["hey_tater.esphome.json", "hey_tater.tflite"],
        )
        for path in self.out.iterdir():
            self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o644)
        self.assertEqual(stat.S_IMODE((self.package / "hey_tater.tflite").stat().st_mode), 0o444)

    def test_last_line_says_which_recordings_the_model_was_trained_on(self):
        # The files in --out are replaced without a question, and a model
        # trained without the recordings looks the same from outside.
        personal = self.recordings("personal", "a.wav")
        negative = self.recordings("negative", "b.wav")
        # Named through a link, the folder is still said by the name it has.
        link = self.folder / "link to the recordings"
        link.symlink_to(personal)
        cases = {
            (): "The model was trained on generated speech alone (no --personal, no --negative).",
            ("--personal", str(link)): (
                f"The model was trained on generated speech, the recordings in --personal {personal.resolve()}."
            ),
            ("--personal", str(personal)): (
                f"The model was trained on generated speech, the recordings in --personal {personal.resolve()}."
            ),
            ("--negative", str(negative)): (
                f"The model was trained on generated speech, the recordings in --negative {negative.resolve()}."
            ),
            ("--personal", str(personal), "--negative", str(negative)): (
                f"The model was trained on generated speech, the recordings in --personal {personal.resolve()}, "
                f"the recordings in --negative {negative.resolve()}."
            ),
        }
        for arguments, line in cases.items():
            with self.subTest(arguments=arguments):
                result = self.train(*arguments)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(result.stdout.splitlines()[-1], line)

    def test_read_only_files_left_by_a_killed_run_are_replaced(self):
        self.out.mkdir()
        left = self.out / "hey_tater.tflite"
        left.write_text("half a file")
        left.chmod(0o444)

        result = self.train()

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(left.read_text(), "hey_tater.tflite")

    def test_failed_build_copies_nothing(self):
        result = self.train(STAND_IN_BUILD_STATUS="1")

        self.assertEqual(result.returncode, 1)
        # The folder is made before the build, to know that it can be.
        self.assertEqual(list(self.out.iterdir()), [])

    def test_output_that_is_a_file_is_refused_before_anything_is_made(self):
        self.out.write_text("a file")

        result = self.train()

        self.assertEqual(result.returncode, 2)
        self.assertIn(f"--out {self.out} is not a folder", result.stderr)
        self.assertEqual(self.calls(), [])
        self.assertFalse(self.store.exists())

    def test_output_folder_that_cannot_be_written_to_is_refused_before_building(self):
        self.out.mkdir()
        self.out.chmod(0o555)

        result = self.train()

        self.assertEqual(result.returncode, 2)
        self.assertIn(f"--out {self.out} cannot be written to", result.stderr)
        self.assertEqual([call for call in self.calls() if call[:1] == ["build"]], [])

    # ── Dry run ──────────────────────────────────────────────────────────────

    def test_dry_run_builds_nothing_and_needs_no_output_folder(self):
        left = self.store / "state" / "builds" / "nix-999999999-1"
        left.mkdir(parents=True)

        result = self.run_program(
            "--stage-arguments", str(self.arguments), "--private-store", str(self.store), "--dry-run"
        )

        self.assertEqual(result.returncode, 0, result.stderr)
        call = self.build_call()
        self.assertIn("--dry-run", call)
        self.assertNotIn("--print-out-paths", call)
        self.assertIn("these 3 derivations will be built", result.stderr)
        self.assertIn("nothing was built", result.stdout)
        self.assertFalse(self.out.exists())
        # A dry run builds nothing and removes nothing, so what a crash left
        # is still there.
        self.assertTrue(left.is_dir())

    def test_dry_run_with_an_output_folder_does_not_make_it(self):
        result = self.train("--dry-run")

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertFalse(self.out.exists())

    def assemble(self, *arguments: str, **environment: str) -> subprocess.CompletedProcess:
        """A dry run without a private store."""
        scratch = self.folder / "temporary"
        scratch.mkdir(exist_ok=True)
        return self.run_program(
            "--stage-arguments", str(self.arguments), "--dry-run", *arguments,
            **{"TMPDIR": str(scratch), **environment},
        )

    def test_dry_run_without_a_store_evaluates_in_one_that_is_thrown_away(self):
        result = self.assemble()

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("can be assembled", result.stdout)
        call = self.build_call()
        self.assertIn("--dry-run", call)
        store = self.store_folder(call)
        self.assertEqual(store.parent.parent, self.folder / "temporary")
        self.assertEqual(self.options(call)["build-dir"], f"{store}/state/builds")
        # Nothing of it is left, and no private store was made anywhere.
        self.assertEqual(list((self.folder / "temporary").iterdir()), [])
        self.assertFalse(self.store.exists())

    def test_dry_run_without_a_store_reads_and_copies_no_recording(self):
        personal = self.recordings("personal", "one.wav", "two.wav")
        negative = self.recordings("negative", "ZOOM0001.WAV")

        result = self.assemble("--personal", str(personal), "--negative", str(negative), "--with-boundary")

        self.assertEqual(result.returncode, 0, result.stderr)
        record = [record for record in self.records() if record["arguments"][:1] == ["build"]][0]
        call = record["arguments"]
        self.assertEqual(call[call.index("-f") + 2], "packageWithBoundary")
        passed = self.stage_arguments(call)
        # What Nix would copy into the store are stand-ins, not the recordings.
        for name, real in (("personalDir", personal), ("negativeDir", negative)):
            self.assertNotEqual(passed[name], str(real))
            self.assertEqual(record["folders"][passed[name]], ["stand-in.wav"])
            self.assertFalse(Path(passed[name]).exists())
        self.assertEqual(sorted(path.name for path in personal.iterdir()), ["one.wav", "two.wav"])

    def test_dry_run_without_a_store_still_refuses_a_folder_without_recordings(self):
        empty = self.recordings("personal")

        result = self.assemble("--personal", str(empty))

        self.assertEqual(result.returncode, 2)
        self.assertIn("holds no recording", result.stderr)
        self.assertEqual(list((self.folder / "temporary").iterdir()), [])

    def test_thrown_away_store_is_removed_when_evaluation_fails(self):
        result = self.assemble(STAND_IN_DRY_RUN_STATUS="1")

        self.assertEqual(result.returncode, 1)
        self.assertNotIn("can be assembled", result.stdout)
        self.assertEqual(list((self.folder / "temporary").iterdir()), [])

    # ── Recordings ───────────────────────────────────────────────────────────

    def test_recordings_are_passed_as_resolved_folders(self):
        personal = self.recordings("personal", "one.wav")
        negative = self.recordings("negative", "ZOOM0001.WAV")
        link = self.folder / "personal link"
        link.symlink_to(personal)

        result = self.train("--personal", str(link), "--negative", str(negative))

        self.assertEqual(result.returncode, 0, result.stderr)
        passed = self.stage_arguments(self.build_call())
        self.assertEqual(passed["personalDir"], str(personal))
        self.assertEqual(passed["negativeDir"], str(negative))

    def test_no_recordings_are_passed_as_none_by_name(self):
        # The stages have no default for the two folders: a name that is not
        # passed stops the evaluation, so a renamed argument cannot train
        # without the recordings.
        self.train()

        passed = self.stage_arguments(self.build_call())
        self.assertEqual(passed["personalDir"], "")
        self.assertEqual(passed["negativeDir"], "")

    def test_one_kind_of_recordings_leaves_the_other_as_none(self):
        negative = self.recordings("negative", "ZOOM0001.WAV")

        self.train("--negative", str(negative))

        passed = self.stage_arguments(self.build_call())
        self.assertEqual(passed["personalDir"], "")
        self.assertEqual(passed["negativeDir"], str(negative))

    def test_folder_without_recordings_stops_instead_of_training_without_them(self):
        cases = {
            "empty": [],
            "other files": ["notes.txt", "take.flac"],
            "only in a folder": ["takes/one.wav"],
        }
        for name, files in cases.items():
            for option in ("--personal", "--negative"):
                with self.subTest(name=name, option=option):
                    self.log.unlink(missing_ok=True)
                    folder = self.recordings(f"{name} {option}", *files)

                    result = self.train(option, str(folder))

                    self.assertEqual(result.returncode, 2)
                    self.assertIn(f"{option} {folder} holds no recording", result.stderr)
                    self.assertEqual([call for call in self.calls() if call[:1] == ["build"]], [])
        self.assertIn("takes", result.stderr)

    def test_recordings_in_a_folder_inside_are_named_as_not_read(self):
        folder = self.recordings("personal", "one.wav", "takes/two.wav", "notes/readme.txt")

        result = self.train("--personal", str(folder))

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Not read: takes", result.stderr)
        self.assertNotIn("notes", result.stderr)

    def test_recordings_folder_that_is_not_there_is_refused(self):
        for option in ("--personal", "--negative"):
            with self.subTest(option=option):
                missing = self.folder / "not there"

                result = self.train(option, str(missing))

                self.assertEqual(result.returncode, 2)
                self.assertIn(f"{option} {missing} is not a folder", result.stderr)
        self.assertEqual(self.calls(), [])

    def test_recording_that_is_a_link_is_refused(self):
        # Nix would copy the link, not the audio: in the store a relative one
        # leads nowhere, and what an absolute one leads to can change without
        # a stage running again.
        kept = self.recordings("kept elsewhere", "take.wav")
        targets = {"relative": Path("..") / kept.name / "take.wav", "absolute": kept / "take.wav"}
        for kind, target in targets.items():
            for option in ("--personal", "--negative"):
                with self.subTest(kind=kind, option=option):
                    folder = self.recordings(f"{kind} {option}", "own.wav")
                    (folder / "linked.WAV").symlink_to(target)

                    for result in (self.train(option, str(folder)), self.assemble(option, str(folder))):
                        self.assertEqual(result.returncode, 2)
                        self.assertIn(f"{option} {folder}: these are links, not recordings: linked.WAV.", result.stderr)
        self.assertEqual(self.calls(), [])

    def test_folder_of_links_only_is_refused_as_links(self):
        kept = self.recordings("kept elsewhere", "take.wav")
        folder = self.recordings("personal")
        (folder / "one.wav").symlink_to(kept / "take.wav")
        (folder / "two.wav").symlink_to(kept / "take.wav")

        result = self.train("--personal", str(folder))

        self.assertEqual(result.returncode, 2)
        self.assertIn("these are links, not recordings: one.wav, two.wav.", result.stderr)

    def test_link_that_is_not_a_recording_is_no_obstacle(self):
        folder = self.recordings("personal", "one.wav")
        (folder / "notes.txt").symlink_to(self.arguments)
        (folder / "more").symlink_to(self.recordings("more takes", "two.wav"))

        result = self.train("--personal", str(folder))

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Not read: more", result.stderr)

    def test_names_that_differ_only_in_case_are_refused(self):
        folder = self.recordings("personal", "Take.wav", "single.wav", "other.wav")
        if (folder / "take.wav").exists():
            self.skipTest("this volume does not tell names apart by the case of their letters")
        (folder / "take.wav").write_bytes(b"RIFF")
        (folder / "other.WAV").write_bytes(b"RIFF")

        result = self.train("--personal", str(folder))

        self.assertEqual(result.returncode, 2)
        self.assertIn("names differ only in the case of their letters", result.stderr)
        # The shell lists names in the order of the user's language, so
        # either name of a pair may come first.
        self.assertRegex(result.stderr, "Take.wav and take.wav|take.wav and Take.wav")
        self.assertRegex(result.stderr, "other.WAV and other.wav|other.wav and other.WAV")
        self.assertEqual(self.calls(), [])

    def test_hidden_files_are_not_recordings(self):
        # What macOS writes beside a file on a volume that keeps no extended
        # attributes, such as a recorder's card.
        folder = self.recordings("card", "._ZOOM0001.WAV", ".hidden.wav")

        result = self.train("--negative", str(folder))

        self.assertEqual(result.returncode, 2)
        self.assertIn("holds no recording", result.stderr)

    # ── Folders that Nix would copy into /nix/store ──────────────────────────

    def flake_folder(self, name: str) -> Path:
        folder = self.folder / name
        folder.mkdir()
        (folder / "flake.nix").write_text("{ outputs = _: { }; }\n")
        return folder

    def test_recordings_in_a_flake_folder_outside_git_are_refused(self):
        flake = self.flake_folder("project")
        for option in ("--personal", "--negative"):
            with self.subTest(option=option):
                folder = flake / "data" / option.strip("-")
                folder.mkdir(parents=True)
                (folder / "one.wav").write_bytes(b"RIFF")

                for result in (self.train(option, str(folder)), self.assemble(option, str(folder))):
                    self.assertEqual(result.returncode, 2)
                    self.assertIn(
                        f"{option} {folder} is inside {flake}, which holds a flake.nix and is not in a Git repository",
                        result.stderr,
                    )
        self.assertEqual(self.calls(), [])
        self.assertFalse(self.store.exists())

    def test_recordings_folder_that_is_the_flake_folder_is_refused(self):
        flake = self.flake_folder("project")
        (flake / "one.wav").write_bytes(b"RIFF")

        result = self.train("--personal", str(flake))

        self.assertEqual(result.returncode, 2)
        self.assertIn(f"--personal {flake} is inside {flake}", result.stderr)

    def test_store_in_a_flake_folder_outside_git_is_refused_and_not_left_behind(self):
        flake = self.flake_folder("project")
        self.store = flake / "private"

        result = self.train()

        self.assertEqual(result.returncode, 2)
        self.assertIn(f"--private-store {self.store} is inside {flake}, which holds a flake.nix", result.stderr)
        self.assertFalse(self.store.exists())
        self.assertEqual(self.calls(), [])

    def test_store_that_was_there_is_kept_when_it_is_refused(self):
        flake = self.flake_folder("project")
        self.store = flake / "private"
        self.store.mkdir()

        self.store.chmod(0o755)
        (self.store / "notes.txt").write_text("mine")

        result = self.train()

        self.assertEqual(result.returncode, 2)
        # As it was found: only a folder that is accepted is made private.
        self.assertEqual(stat.S_IMODE(self.store.stat().st_mode), 0o755)
        self.assertEqual(self.tree(self.store), ["notes.txt"])

    def test_refused_store_leaves_none_of_the_folders_it_needed(self):
        flake = self.flake_folder("project")
        self.store = flake / "a" / "b" / "private"

        for result in (self.train(), self.train("--dry-run")):
            self.assertEqual(result.returncode, 2)
            self.assertIn(f"--private-store {self.store} is inside {flake}, which holds a flake.nix", result.stderr)
            self.assertEqual(self.tree(flake), ["flake.nix"])
        self.assertEqual(self.calls(), [])

    def test_store_is_asked_about_where_its_name_leads(self):
        # "new" is not there, so only reading the name tells that the store
        # would be made inside the flake's folder.
        flake = self.flake_folder("project")
        work = self.folder / "work"
        work.mkdir()

        result = self.run_program(
            "--stage-arguments", str(self.arguments),
            "--private-store", "new/../../project/private", "--out", str(self.out),
            cwd=work,
        )

        self.assertEqual(result.returncode, 2)
        self.assertIn(f"--private-store {flake}/private is inside {flake}", result.stderr)
        self.assertEqual(self.tree(work), [])
        self.assertEqual(self.tree(flake), ["flake.nix"])

    def test_flake_that_is_a_link_to_nowhere_is_still_a_flake(self):
        # Nix copies the folder as soon as the link leads somewhere again.
        project = self.folder / "project"
        project.mkdir()
        (project / "flake.nix").symlink_to(self.folder / "shared" / "flake.nix")
        folder = project / "rec"
        folder.mkdir()
        (folder / "one.wav").write_bytes(b"RIFF")

        result = self.train("--personal", str(folder))

        self.assertEqual(result.returncode, 2)
        self.assertIn(f"is inside {project}, which holds a flake.nix", result.stderr)

    def test_flake_beside_the_folders_is_no_obstacle(self):
        self.flake_folder("project")
        personal = self.recordings("personal", "one.wav")

        result = self.train("--personal", str(personal))

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stderr, "")

    def git(self, folder: Path, *arguments: str) -> None:
        subprocess.run(
            [
                GIT, "-C", str(folder),
                "-c", "user.name=test", "-c", "user.email=test@example.invalid",
                # A submodule is added from a repository in a folder.
                "-c", "protocol.file.allow=always",
                *arguments,
            ],
            check=True,
            capture_output=True,
            env={**os.environ, "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_SYSTEM": os.devnull},
        )

    def repository(self, name: str, *files: str) -> Path:
        """A Git repository with these files, none of them tracked yet."""
        folder = self.folder / name
        folder.mkdir()
        self.git(folder, "init", "--quiet")
        for file in files:
            (folder / file).parent.mkdir(parents=True, exist_ok=True)
            (folder / file).write_bytes(b"RIFF")
        return folder

    @unittest.skipIf(GIT is None, "needs git on PATH")
    def test_tracked_recordings_in_a_repository_with_a_flake_are_refused(self):
        for flake in ("flake.nix", "nix/dev/flake.nix"):
            for option in ("--personal", "--negative"):
                with self.subTest(flake=flake, option=option):
                    repository = self.repository(
                        f"repository {option} {flake.count('/')}",
                        flake, "rec/one.wav", "rec/Two.WAV", "rec/takes/three.wav", "rec/four.wav", "rec/notes.txt",
                    )
                    # Added and not committed: Nix copies such files too.
                    self.git(repository, "add", flake, "rec")
                    folder = repository / "rec"

                    for result in (self.train(option, str(folder)), self.assemble(option, str(folder))):
                        self.assertEqual(result.returncode, 2)
                        self.assertIn(
                            f"{option} {folder} holds files that Git tracks (rec/Two.WAV, rec/four.wav, rec/one.wav and 1 more)",
                            result.stderr,
                        )
                        self.assertIn(f"the repository {repository} has a flake.nix ({flake})", result.stderr)
                        self.assertNotIn("notes.txt", result.stderr)
        self.assertEqual(self.calls(), [])

    @unittest.skipIf(GIT is None, "needs git on PATH")
    def test_tracked_recordings_are_named_where_the_shell_can_make_no_file_for_their_names(self):
        # 64 KB of names or more. Read from a here-string, bash would write
        # them to a temporary file first, and where it cannot, the refusal
        # would name no file.
        profile = self.no_temporary_file()
        if not sandbox_starts(profile):
            self.skipTest("no sandbox can be started here")
        self.assertEqual(self.lines_read_inside(profile, "here-string"), 0)
        names = [f"rec/{index:04d}{'y' * 90}.wav" for index in range(700)]
        self.assertGreater(sum(len(name) + 1 for name in names), 65536)
        repository = self.repository("repository", "flake.nix", *names)
        self.git(repository, "add", "flake.nix", "rec")
        folder = repository / "rec"
        self.inside = (str(SANDBOX), "-p", profile)
        self.started_in = Path("/")

        result = self.train("--personal", str(folder))

        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertIn(
            f"--personal {folder} holds files that Git tracks ({', '.join(names[:3])} and 697 more)", result.stderr
        )
        self.assertEqual(self.calls(), [])

    @unittest.skipIf(GIT is None, "needs git on PATH")
    def test_recordings_that_git_does_not_track_are_accepted(self):
        repository = self.repository("repository", "flake.nix", "rec/one.wav", "rec/README.md")
        (repository / ".gitignore").write_text("rec/*.wav\n")
        self.git(repository, "add", "flake.nix", ".gitignore", "rec/README.md")

        result = self.train("--personal", str(repository / "rec"))

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stderr, "")

    @unittest.skipIf(GIT is None, "needs git on PATH")
    def test_tracked_recordings_in_a_repository_without_a_flake_are_accepted(self):
        # flake.nix is there and not tracked: Nix cannot evaluate it as a
        # flake of the repository, so nothing is copied.
        repository = self.repository("repository", "flake.nix", "rec/one.wav")
        self.git(repository, "add", "rec")

        result = self.train("--personal", str(repository / "rec"))

        self.assertEqual(result.returncode, 0, result.stderr)

    @unittest.skipIf(GIT is None, "needs git on PATH")
    def test_git_settings_of_the_caller_do_not_decide(self):
        repository = self.repository("repository", "flake.nix", "rec/one.wav")
        self.git(repository, "add", "flake.nix", "rec")
        other = self.repository("other repository")

        (other / "readme").write_text("other")
        self.git(other, "add", "readme")
        settings = {
            "another repository": {"GIT_DIR": str(other / ".git"), "GIT_WORK_TREE": str(other)},
            "the list of another repository": {"GIT_INDEX_FILE": str(other / ".git" / "index")},
            # With this Git reads "**/flake.nix" as the name of one file.
            "names as they are written": {"GIT_LITERAL_PATHSPECS": "1"},
        }
        for name, environment in settings.items():
            with self.subTest(name=name):
                result = self.train("--personal", str(repository / "rec"), **environment)

                self.assertEqual(result.returncode, 2)
                self.assertIn("holds files that Git tracks (rec/one.wav)", result.stderr)

    @unittest.skipIf(GIT is None, "needs git on PATH")
    def test_ceiling_of_the_caller_does_not_decide(self):
        # A folder with an empty .git below a repository: Git answers for the
        # repository above, unless a ceiling of the caller's stops it there.
        repository = self.repository("repository", "flake.nix", "sub/rec/one.wav")
        self.git(repository, "add", "flake.nix")
        (repository / "sub" / ".git").mkdir()

        result = self.train("--personal", str(repository / "sub" / "rec"), GIT_CEILING_DIRECTORIES=str(repository))

        self.assertEqual(result.returncode, 0, result.stderr)

    @unittest.skipIf(GIT is None, "needs git on PATH")
    def test_git_settings_of_the_caller_do_not_refuse_what_is_not_tracked(self):
        repository = self.repository("repository", "flake.nix", "rec/one.wav")
        self.git(repository, "add", "flake.nix")
        settings = {
            # What Git says beside its answer is not the name of a file.
            "a trace": {"GIT_TRACE": "1"},
            "a second trace": {"GIT_TRACE2": "1"},
            # With this Git cannot read any repository.
            "a folder of another repository that is not there": {"GIT_COMMON_DIR": str(self.folder / "missing")},
        }
        for name, environment in settings.items():
            with self.subTest(name=name):
                result = self.train("--personal", str(repository / "rec"), **environment)

                self.assertEqual(result.returncode, 0, result.stderr)

    @unittest.skipIf(GIT is None, "needs git on PATH")
    def test_flake_is_looked_for_under_its_own_name_whatever_the_caller_set(self):
        # Nix reads flake.nix under that name. With this setting Git would
        # take a file of another spelling for it.
        repository = self.repository("repository", "notes/FLAKE.NIX.txt", "rec/one.wav")
        (repository / "notes" / "FLAKE.NIX.txt").rename(repository / "notes" / "FLAKE.NIX")
        self.git(repository, "add", "notes", "rec")

        for environment in ({}, {"GIT_ICASE_PATHSPECS": "1"}):
            with self.subTest(environment=environment):
                result = self.train("--personal", str(repository / "rec"), **environment)

                self.assertEqual(result.returncode, 0, result.stderr)

    def submodule(self, name: str, *, flake: bool = True, at: str = "rec") -> tuple[Path, Path]:
        """A repository, and in it a submodule with one tracked recording."""
        source = self.repository(f"{name} source", "one.wav")
        self.git(source, "add", "one.wav")
        self.git(source, "commit", "--quiet", "-m", "recordings")
        above = self.repository(name, "flake.nix")
        if flake:
            self.git(above, "add", "flake.nix")
        self.git(above, "submodule", "--quiet", "add", str(source), at)
        return above, above / at

    @unittest.skipIf(GIT is None, "needs git on PATH")
    def test_recordings_of_a_submodule_are_refused_when_the_repository_above_has_a_flake(self):
        # Nix copies a submodule's files with the repository when the flake
        # says inputs.self.submodules = true or is named with ?submodules=1.
        above, folder = self.submodule("project")

        for result in (self.train("--personal", str(folder)), self.assemble("--personal", str(folder))):
            self.assertEqual(result.returncode, 2)
            self.assertIn(f"--personal {folder} holds files that Git tracks (rec/one.wav)", result.stderr)
            self.assertIn(f"the repository {above} has a flake.nix (flake.nix)", result.stderr)
            self.assertIn("Files of a submodule are copied with it", result.stderr)
        self.assertEqual(self.calls(), [])

    @unittest.skipIf(GIT is None, "needs git on PATH")
    def test_submodule_that_git_does_not_list_is_still_asked(self):
        # Git lists a submodule's files only when its settings name the
        # submodule. Nix goes by .gitmodules and copies them without that.
        above, folder = self.submodule("project")
        self.git(above, "config", "--remove-section", "submodule.rec")

        result = self.train("--personal", str(folder))

        self.assertEqual(result.returncode, 2)
        self.assertIn(f"--personal {folder} holds files that Git tracks (one.wav)", result.stderr)
        self.assertIn(f"the repository {above} has a flake.nix (flake.nix)", result.stderr)

    @unittest.skipIf(GIT is None, "needs git on PATH")
    def test_submodule_is_asked_where_nothing_under_dev_fd_can_be_opened(self):
        # The entry that says a folder is a submodule is read without a
        # process substitution, which bash opens under /dev/fd. Unread, the
        # submodule would pass for a repository the one above does not know,
        # and its recordings for files that no flake reaches.
        if not sandbox_starts(NO_DEV_FD):
            self.skipTest("no sandbox can be started here")
        self.assertEqual(self.lines_read_inside(NO_DEV_FD, "process substitution"), 0)
        above, folder = self.submodule("project")
        self.git(above, "config", "--remove-section", "submodule.rec")
        self.inside = (str(SANDBOX), "-p", NO_DEV_FD)

        result = self.train("--personal", str(folder))

        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertIn(f"--personal {folder} holds files that Git tracks (one.wav)", result.stderr)
        self.assertIn(f"the repository {above} has a flake.nix (flake.nix)", result.stderr)
        self.assertEqual(self.calls(), [])

    @unittest.skipIf(GIT is None, "needs git on PATH")
    def test_submodule_is_asked_where_its_folder_name_ends_in_a_line_break(self):
        # $(...) drops a line break at the end of what it reads. Read that
        # way, the folder's name is another folder's, and the entry that
        # says it is a submodule is not found under it.
        at = "sub\n"
        source = self.repository("source", "kept/one.wav")
        self.git(source, "add", "kept/one.wav")
        self.git(source, "commit", "--quiet", "-m", "recordings")
        above = self.repository("project", "flake.nix")
        self.git(above, "add", "flake.nix")
        self.git(above, "clone", "--quiet", str(source), at)
        head = subprocess.run(
            [GIT, "-C", str(above / at), "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
        self.git(above, "update-index", "--add", "--cacheinfo", f"160000,{head},{at}")

        result = self.train("--personal", str(above / at / "kept"))

        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertIn("holds files that Git tracks (kept/one.wav)", result.stderr)
        self.assertIn(f"the repository {above} has a flake.nix (flake.nix)", result.stderr)
        self.assertEqual(self.calls(), [])

    @unittest.skipIf(GIT is None, "needs git on PATH")
    def test_submodule_inside_a_submodule_is_asked_too(self):
        inner, _ = self.submodule("inner", flake=False)
        self.git(inner, "commit", "--quiet", "-m", "submodule")
        above = self.repository("project", "flake.nix")
        self.git(above, "add", "flake.nix")
        self.git(above, "submodule", "--quiet", "add", str(inner), "voice")
        self.git(above / "voice", "submodule", "--quiet", "update", "--init")
        folder = above / "voice" / "rec"
        self.assertTrue((folder / "one.wav").is_file())

        result = self.train("--personal", str(folder))

        self.assertEqual(result.returncode, 2)
        self.assertIn("holds files that Git tracks (voice/rec/one.wav)", result.stderr)
        self.assertIn(f"the repository {above} has a flake.nix (flake.nix)", result.stderr)

    @unittest.skipIf(GIT is None, "needs git on PATH")
    def test_submodule_inside_a_submodule_is_asked_itself(self):
        inner, _ = self.submodule("inner", flake=False)
        self.git(inner, "commit", "--quiet", "-m", "submodule")
        above = self.repository("project", "flake.nix")
        self.git(above, "add", "flake.nix")
        self.git(above, "submodule", "--quiet", "add", str(inner), "voice")
        self.git(above / "voice", "submodule", "--quiet", "update", "--init")
        # Git's settings name neither, so the repository above does not list
        # their files: each has to be asked itself.
        self.git(above / "voice", "config", "--remove-section", "submodule.rec")
        self.git(above, "config", "--remove-section", "submodule.voice")
        folder = above / "voice" / "rec"
        self.assertTrue((folder / "one.wav").is_file())

        result = self.train("--personal", str(folder))

        self.assertEqual(result.returncode, 2)
        self.assertIn(f"--personal {folder} holds files that Git tracks (one.wav)", result.stderr)
        self.assertIn(f"the repository {above} has a flake.nix (flake.nix)", result.stderr)

    @unittest.skipIf(GIT is None, "needs git on PATH")
    def test_submodule_is_asked_whatever_its_folder_is_called(self):
        # Git lists a name in quotes when it holds a quote, a backslash or a
        # tab, and a name outside ASCII unless it is told not to.
        for number, at in enumerate(('my"rec', "a\\b", "tab\there", "録音")):
            with self.subTest(at=at):
                source = self.repository(f"source {number}", "one.wav")
                self.git(source, "add", "one.wav")
                self.git(source, "commit", "--quiet", "-m", "recordings")
                above = self.repository(f"project {number}", "flake.nix")
                self.git(above, "add", "flake.nix")
                self.git(above, "submodule", "--quiet", "add", "--name", "sub", str(source), at)
                self.git(above, "config", "--remove-section", "submodule.sub")

                result = self.train("--personal", str(above / at))

                self.assertEqual(result.returncode, 2)
                self.assertIn("holds files that Git tracks (one.wav)", result.stderr)
                self.assertIn(f"the repository {above} has a flake.nix (flake.nix)", result.stderr)

    @unittest.skipIf(GIT is None, "needs git on PATH")
    def test_tracked_files_are_named_as_they_are_written(self):
        repository = self.repository("repository", "flake.nix", "録音/メモ.wav")
        self.git(repository, "add", "flake.nix", "録音")

        result = self.train("--personal", str(repository / "録音"))

        self.assertEqual(result.returncode, 2)
        self.assertIn("holds files that Git tracks (録音/メモ.wav)", result.stderr)

    @unittest.skipIf(GIT is None, "needs git on PATH")
    def test_repository_of_its_own_above_a_submodule_is_not_taken_for_one(self):
        # project tracks a flake.nix and holds the submodule voice/deep; voice
        # is a repository of its own that tracks voice/rec. Nix copies what
        # project tracks and the submodule's files, not what only voice tracks.
        above, _ = self.submodule("project", at="voice/deep")
        voice = above / "voice"
        self.git(voice, "init", "--quiet")
        (voice / "rec").mkdir()
        (voice / "rec" / "two.wav").write_bytes(b"RIFF")
        self.git(voice, "add", "rec")

        result = self.train("--personal", str(voice / "rec"))

        self.assertEqual(result.returncode, 0, result.stderr)

    @unittest.skipIf(GIT is None, "needs git on PATH")
    def test_submodule_below_a_repository_of_its_own_is_still_asked(self):
        # voice/ holds a .git that the repository above does not know, and
        # voice/deep is a submodule of the repository above all the same. Git
        # does not list its files, because its settings do not name it; Nix
        # copies them.
        above, folder = self.submodule("project", at="voice/deep")
        self.git(above, "config", "--remove-section", "submodule.voice/deep")
        self.git(above / "voice", "init", "--quiet")

        result = self.train("--personal", str(folder))

        self.assertEqual(result.returncode, 2)
        self.assertIn(f"--personal {folder} holds files that Git tracks (one.wav)", result.stderr)
        self.assertIn(f"the repository {above} has a flake.nix (flake.nix)", result.stderr)

    @unittest.skipIf(GIT is None, "needs git on PATH")
    def test_submodule_of_a_repository_that_the_one_above_does_not_know_is_accepted(self):
        # voice/ is a repository of its own inside the one with the flake,
        # and voice/rec is a submodule of voice/. Nix copies nothing of either.
        above = self.repository("project", "flake.nix")
        self.git(above, "add", "flake.nix")
        _, folder = self.submodule("project/voice", flake=False)

        result = self.train("--personal", str(folder))

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stderr, "")

    @unittest.skipIf(GIT is None, "needs git on PATH")
    def test_flake_of_a_repository_inside_another_repository_counts(self):
        # Every repository above the folder is asked, not only the topmost.
        above = self.repository("project", "readme")
        self.git(above, "add", "readme")
        inside = above / "voice"
        inside.mkdir()
        self.git(inside, "init", "--quiet")
        (inside / "flake.nix").write_text("{ outputs = _: { }; }\n")
        (inside / "rec").mkdir()
        (inside / "rec" / "one.wav").write_bytes(b"RIFF")
        self.git(inside, "add", "flake.nix", "rec")

        result = self.train("--personal", str(inside / "rec"))

        self.assertEqual(result.returncode, 2)
        self.assertIn(
            f"holds files that Git tracks (rec/one.wav), and the repository {inside} has a flake.nix (flake.nix)",
            result.stderr,
        )

    @unittest.skipIf(GIT is None, "needs git on PATH")
    def test_recordings_of_a_submodule_are_accepted_when_no_repository_has_a_flake(self):
        # flake.nix is there and not tracked, as in the test for one repository.
        _, folder = self.submodule("project", flake=False)

        result = self.train("--personal", str(folder))

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stderr, "")

    @unittest.skipIf(GIT is None, "needs git on PATH")
    def test_files_the_repository_above_tracked_before_a_repository_was_made_are_refused(self):
        above = self.repository("project", "flake.nix", "rec/one.wav")
        self.git(above, "add", "flake.nix", "rec")
        folder = above / "rec"
        # The repository above still tracks rec/one.wav, and Nix copies it.
        self.git(folder, "init", "--quiet")

        result = self.train("--personal", str(folder))

        self.assertEqual(result.returncode, 2)
        self.assertIn(f"--personal {folder} holds files that Git tracks (rec/one.wav)", result.stderr)
        self.assertIn(f"the repository {above} has a flake.nix (flake.nix)", result.stderr)

    @unittest.skipIf(GIT is None, "needs git on PATH")
    def test_repository_of_its_own_inside_a_repository_with_a_flake_is_accepted(self):
        # The repository above does not know the one inside, so Nix copies
        # nothing of it.
        above = self.repository("project", "flake.nix")
        self.git(above, "add", "flake.nix")
        inside = above / "voice"
        inside.mkdir()
        self.git(inside, "init", "--quiet")
        (inside / "rec").mkdir()
        (inside / "rec" / "one.wav").write_bytes(b"RIFF")
        self.git(inside, "add", "rec")

        result = self.train("--personal", str(inside / "rec"))

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stderr, "")

    @unittest.skipIf(GIT is None, "needs git on PATH")
    def test_folder_names_with_pattern_characters_are_read_as_they_are_written(self):
        # The recordings folder, and a folder beside it that its name would
        # match if Git read the name as a pattern.
        folders = (("takes [1]*", "takes 1x"), ("takes*", "takes-old"), ("take?", "takes"), ("a\\b", "ab"))
        for number, (name, beside) in enumerate(folders):
            with self.subTest(name=name):
                repository = self.repository(
                    f"repository {number}", "flake.nix", f"{name}/one.wav", f"{name}/notes.txt", f"{beside}/two.wav"
                )
                # Only the folder beside it is tracked.
                self.git(repository, "add", "flake.nix", f":(literal){beside}", f":(literal){name}/notes.txt")

                result = self.train("--personal", str(repository / name))

                self.assertEqual(result.returncode, 0, result.stderr)

                self.git(repository, "add", f":(literal){name}/one.wav")
                result = self.train("--personal", str(repository / name))

                self.assertEqual(result.returncode, 2)
                self.assertIn("holds files that Git tracks (", result.stderr)
                if "\\" not in name:
                    # Git writes a name with a backslash in its own quotes.
                    self.assertIn(f"holds files that Git tracks ({name}/one.wav)", result.stderr)

    @unittest.skipIf(GIT is None, "needs git on PATH")
    def test_store_in_a_repository_is_refused_only_when_its_files_are_tracked(self):
        for part in ("store", "state", "log"):
            with self.subTest(part=part):
                self.log.unlink(missing_ok=True)
                repository = self.repository(f"repository {part}", "flake.nix", "private/notes.txt")
                self.git(repository, "add", "flake.nix", "private/notes.txt")
                self.store = repository / "private"

                result = self.train()

                # Files of the user's own in that folder are theirs to track.
                self.assertEqual(result.returncode, 0, result.stderr)

                self.log.unlink()
                (self.store / part / "kept").mkdir(parents=True)
                (self.store / part / "kept" / "file").write_text("kept")
                self.git(repository, "add", f"private/{part}")

                result = self.train()

                self.assertEqual(result.returncode, 2)
                self.assertIn(
                    f"--private-store {self.store} holds files that Git tracks (private/{part}/kept/file)",
                    result.stderr,
                )
                self.assertEqual(self.calls(), [])

    @unittest.skipIf(GIT is None, "needs git on PATH")
    def test_flake_folder_above_a_repository_is_refused(self):
        flake = self.flake_folder("project")
        repository = flake / "repository"
        repository.mkdir()
        self.git(repository, "init", "--quiet")
        folder = repository / "rec"
        folder.mkdir()
        (folder / "one.wav").write_bytes(b"RIFF")

        result = self.train("--personal", str(folder))

        self.assertEqual(result.returncode, 2)
        self.assertIn(f"is inside {flake}, which holds a flake.nix and is not in a Git repository", result.stderr)

    def test_repository_that_git_cannot_read_is_refused(self):
        folder = self.folder / "project"
        (folder / ".git").mkdir(parents=True)
        (folder / "flake.nix").write_text("{ }\n")
        (folder / "rec").mkdir()
        (folder / "rec" / "one.wav").write_bytes(b"RIFF")

        result = self.train("--personal", str(folder / "rec"))

        self.assertEqual(result.returncode, 2)
        self.assertIn("Git could not say which files it tracks there", result.stderr)

    # ── After an interrupted stage ───────────────────────────────────────────

    def builds_folder(self) -> Path:
        builds = self.store / "state" / "builds"
        builds.mkdir(parents=True, exist_ok=True)
        return builds

    @unittest.skipUnless(ASKS_PROCESSES, "needs lsof and pgrep")
    def test_working_folder_of_a_dead_build_is_removed(self):
        finished = subprocess.Popen([sys.executable, "-c", "pass"])
        finished.wait()
        left = self.builds_folder() / f"nix-{finished.pid}-1234"
        (left / "build" / "training").mkdir(parents=True)
        (left / "build" / "training" / "weights").write_text("weights")
        (left / "build" / "training").chmod(0o555)

        result = self.train()

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertFalse(left.exists())
        self.assertIn("Removed the working folder", result.stdout)

    def running_nix(self) -> subprocess.Popen:
        """A process that ps lists as nix, as the Nix that builds in a store
        is: this interpreter, started through a link of that name."""
        link = self.folder / "running" / "nix"
        link.parent.mkdir()
        link.symlink_to(os.path.realpath(sys.executable))
        running = subprocess.Popen(
            [str(link), "-c", "import sys, time; print('up', flush=True); time.sleep(60)"],
            stdout=subprocess.PIPE,
        )
        self.addCleanup(running.wait)
        self.addCleanup(running.kill)
        self.addCleanup(running.stdout.close)
        self.assertEqual(running.stdout.readline(), b"up\n")
        return running

    def left_folder(self) -> Path:
        """The working folder of a build whose Nix is gone."""
        finished = subprocess.Popen([sys.executable, "-c", "pass"])
        finished.wait()
        left = self.builds_folder() / f"nix-{finished.pid}-1234"
        left.mkdir()
        return left

    def seen(self, process: int) -> dict[str, str]:
        """What lsof says of a process: "R" the process above it and "c" its
        program. Empty when it is gone, or has ended and only waits for its
        parent."""
        said = subprocess.run(
            [str(LSOF), "-a", "-p", str(process), "-d", "cwd", "-FpRc"], capture_output=True, text=True, check=False
        ).stdout
        return {line[0]: line[1:] for line in said.splitlines() if line}

    def without_terminal(self, process: int) -> bool:
        listed = subprocess.run(
            [str(PGREP), "-a", "-t", "-"], capture_output=True, text=True, check=False
        ).stdout.split()
        return str(process) in listed

    def gone(self, process: int, seconds: float = 10) -> bool:
        """Whether the process ends within that time."""
        until = time.monotonic() + seconds
        while self.seen(process):
            if time.monotonic() > until:
                return False
            time.sleep(0.1)
        return True

    def end(self, process: int) -> None:
        try:
            os.kill(process, signal.SIGKILL)
        except ProcessLookupError:
            pass

    def end_with_what_it_started(self, left: int) -> None:
        """End a process that LEAVE started, and everything it has started
        since: LEAVE gives it a session of its own, and what it starts stays
        in its group. A test that fails half way leaves nothing running."""
        try:
            os.killpg(left, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass

    def stage_left_running(
        self, folder: Path, *, seconds: float = 0, asked: str = "end", terminal: int | None = None,
        elsewhere: Path | None = None,
    ) -> tuple[int, Path]:
        """A process as a stage is after its Nix was killed: it works in the
        folder, has no terminal, and the program that started it is gone, so
        that the system's first process is the one above it.

        Returns the process, and the note it writes when it ends because it
        was asked to."""
        self.stages = getattr(self, "stages", 0) + 1
        note = self.folder / f"note of stage {self.stages}"
        left = subprocess.run(
            [
                sys.executable, "-c", LEAVE, str(folder), "none" if terminal is None else str(terminal),
                sys.executable, "-c", STAGE, str(note), str(seconds), asked,
                *([] if elsewhere is None else [str(elsewhere)]),
            ],
            capture_output=True,
            text=True,
            check=True,
            pass_fds=() if terminal is None else (terminal,),
            env={**os.environ, "STAGE": STAGE},
        )
        stage = int(left.stdout)
        self.addCleanup(self.end_with_what_it_started, stage)
        self.assertEqual(self.seen(stage)["R"], "1")
        return stage, note

    def started_by_a_running_program(self, folder: Path) -> tuple[subprocess.Popen, Path]:
        """A process without a terminal that works in the folder, and that a
        program which is still running started (this test): a script that
        saves what the stage had written. Returns it, and the note it writes
        when it ends because it was asked to."""
        note = self.folder / "note of what a running program started"
        saving = subprocess.Popen(
            [sys.executable, "-c", STAGE, str(note), "0", "end"],
            cwd=folder,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
        self.addCleanup(saving.wait)
        self.addCleanup(saving.kill)
        self.addCleanup(saving.stdout.close)
        self.assertEqual(saving.stdout.readline(), b"up\n")
        self.assertTrue(self.without_terminal(saving.pid))
        return saving, note

    # What an lsof of the test's says of the program itself where it is
    # asked about processes by their ids (sh; "$3" is the list of them). The
    # program names itself last in that list, and takes an answer that does
    # not show it for none.
    SHOWS_THE_PROGRAM = 'echo "p${3##*,}"'

    def asked_by_id(self, noted: str, fields: str, *processes: int) -> int:
        """The questions by id that an lsof of the test's has noted: each
        about these processes and, last, about one more, which is the same
        in all of them: the program itself. Returns how many there are."""
        questions = noted.splitlines()
        own = set()
        for question in questions:
            said = re.fullmatch(rf"-a -p {','.join(map(str, processes))},([0-9]+) -d cwd {fields}", question)
            self.assertIsNotNone(said, noted)
            own.add(int(said[1]))
        self.assertEqual(len(own), 1, noted)
        self.assertFalse(own & set(processes), noted)
        return len(questions)

    def asks_this_lsof(self, about: int, answer: str) -> None:
        """The program is given an lsof of the test's. Asked by their ids
        which of a few processes run, `about` among them, it does what
        `answer` says (sh; "$@" is the question). Every other question goes
        to the real lsof: also the one that tests whether lsof answers at
        all, which names every process the user has under the system's
        first one."""
        answering = self.folder / "lsof of the test"
        answering.write_text(
            "#!/bin/sh\n"
            'if [ "$#" = 6 ] && [ "$1 $2 $4 $5 $6" = "-a -p -d cwd -Fp" ]; then\n'
            '  case ",$3," in\n'
            "    *,*,*,*,*,*,*,*) ;;\n"
            f"    *,{about},*)\n{answer}\n      ;;\n"
            "  esac\n"
            "fi\n"
            f'exec {LSOF} "$@"\n'
        )
        answering.chmod(0o755)
        program = self.program.read_text()
        self.assertIn(f"{LSOF} ", program)
        self.program.write_text(program.replace(f"{LSOF} ", f"{shlex.quote(str(answering))} "))

    def lsof_that_misses_once(self, process: int) -> Path:
        """The program is given an lsof that leaves this process out of one
        answer, as if it had ended: the first time it is asked which of a
        few processes run. Returns the file in which that question is
        noted."""
        missed = self.folder / "missed once"
        self.asks_this_lsof(
            process,
            f"      if [ ! -e {shlex.quote(str(missed))} ]; then\n"
            f'        echo "$*" > {shlex.quote(str(missed))}\n'
            f'        {LSOF} "$@" | grep -v -x p{process}\n'
            "        exit 0\n"
            "      fi",
        )
        return missed

    def lsof_that_leaves_out(self, process: int) -> Path:
        """The program is given an lsof that leaves this process out of every
        answer to the question which of a few processes run, as if it had
        ended. Returns the file in which those questions are noted."""
        asked = self.folder / "asked and left out"
        self.asks_this_lsof(
            process,
            f'      echo "$*" >> {shlex.quote(str(asked))}\n'
            f'      {LSOF} "$@" | grep -v -x p{process}\n'
            "      exit 0",
        )
        return asked

    def stopped_part(self, result: subprocess.CompletedProcess) -> list[int]:
        """The processes a run names as the part it stopped of a stage that
        it could not stop."""
        lines = [line for line in result.stdout.splitlines() if line.startswith("Stopped")]
        self.assertEqual(len(lines), 1, result.stdout)
        found = re.fullmatch(
            r"Stopped a part of the stage that an interrupted run had left running "
            r"\(process (\d+ \S+(?:, \d+ \S+)*)\)\.",
            lines[0],
        )
        self.assertIsNotNone(found, lines[0])
        return [int(named.split(" ")[0]) for named in found[1].split(", ")]

    @unittest.skipUnless(ASKS_PROCESSES, "needs lsof and pgrep")
    def test_working_folder_of_a_running_build_is_kept(self):
        running = self.running_nix()
        kept = self.builds_folder() / f"nix-{running.pid}-1234"
        kept.mkdir()

        result = self.train()

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue(kept.is_dir())

    @unittest.skipUnless(ASKS_PROCESSES, "needs lsof and pgrep")
    def test_folder_whose_process_id_was_reused_by_another_program_is_removed(self):
        left = self.builds_folder() / f"nix-{os.getpid()}-1234"
        left.mkdir()

        result = self.train()

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertFalse(left.exists())

    def test_folder_named_without_a_process_id_is_left_and_reported(self):
        left = self.builds_folder() / "nix-build-detector-steps-5000.drv-0"
        left.mkdir()

        result = self.train()

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue(left.is_dir())
        self.assertIn(f"Left in place, because its name does not say which Nix process made it: {left}", result.stderr)

    @unittest.skipUnless(ASKS_PROCESSES, "needs lsof and pgrep")
    def test_stage_that_outlived_its_nix_is_stopped_before_its_folder_goes(self):
        # A Nix that is killed outright leaves its stage running, and the
        # next build of the same stage would write into the same output.
        # Nix 2.34 starts a stage in the working folder itself; a stage can
        # have gone on into a folder below it.
        for inside in (".", "build/training"):
            with self.subTest(inside=inside):
                self.log.unlink(missing_ok=True)
                left = self.left_folder()
                (left / inside).mkdir(parents=True, exist_ok=True)
                stage, note = self.stage_left_running(left / inside)
                program = self.seen(stage)["c"]

                result = self.train()

                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertTrue(self.gone(stage))
                self.assertEqual(note.read_text(), "ended when asked")
                self.assertFalse(left.exists())
                stopped = (
                    f"Stopped the stage that an interrupted run had left running (process {stage} {program})."
                )
                self.assertIn(stopped, result.stdout)
                self.assertLess(result.stdout.index(stopped), result.stdout.index("Removed the working folder"))
                self.assertEqual(len([call for call in self.calls() if call[:1] == ["build"]]), 1)

    @unittest.skipUnless(ASKS_PROCESSES, "needs lsof and pgrep")
    def test_dry_run_says_what_a_training_would_clear_away_and_leaves_it(self):
        left = self.left_folder()
        stage, note = self.stage_left_running(left)
        running = self.running_nix()
        kept = self.builds_folder() / f"nix-{running.pid}-1234"
        kept.mkdir()

        result = self.train("--dry-run")

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn(
            "A training first stops the stage that an interrupted run left running "
            f"(process {stage} {self.seen(stage)['c']}).\n"
            f"A training first removes the working folder an interrupted stage left behind: {left}\n"
            "Dry run: nothing was built.",
            result.stdout,
        )
        # The folder of a build that is running is not named.
        self.assertNotIn(str(kept), result.stdout)
        self.assertTrue(self.seen(stage))
        self.assertFalse(note.exists())
        self.assertTrue(left.is_dir())

    @staticmethod
    def open_again(folder: Path) -> None:
        if folder.is_dir():
            folder.chmod(0o700)

    def stage_out_of_reach(self, left: Path, how: str, *, terminal: int | None = None) -> tuple[int, Path]:
        """A process as stage_left_running starts it, in a folder that lsof
        does not reach from `left` any more: the folder was removed under
        the process, or lies below one that is closed with that mode. With
        "made again" the process works in `left` itself, which was removed
        and made again: the name is the same, the folder is another."""
        closed = left / "closed"
        if how == "made again":
            stage, note = self.stage_left_running(left, terminal=terminal)
            shutil.rmtree(left)
            left.mkdir()
        else:
            (closed / "work").mkdir(parents=True)
            stage, note = self.stage_left_running(closed / "work", terminal=terminal)
        if how == "removed":
            shutil.rmtree(closed)
        elif how != "made again":
            self.addCleanup(self.open_again, closed)
            closed.chmod(int(how, 8))
        reached = subprocess.run(
            [str(LSOF), "-a", "-d", "cwd", "-Fp", "+D", str(left)], capture_output=True, text=True, check=False
        ).stdout
        self.assertNotIn(f"p{stage}\n", reached)
        return stage, note

    @unittest.skipUnless(ASKS_PROCESSES, "needs lsof and pgrep")
    def test_stage_that_the_folder_does_not_lead_to_stops_the_training_and_is_named(self):
        # From the folder, lsof does not find a process whose working
        # directory was removed under it, or lies below a folder that cannot
        # be read; it still prints the directory's name. The next build of
        # the stage must not start beside such a process, and a name is no
        # ground for stopping it.
        for how in ("removed", "0o000", "0o300", "made again"):
            with self.subTest(how=how):
                self.log.unlink(missing_ok=True)
                left = self.left_folder()
                stage, note = self.stage_out_of_reach(left, how)
                named = f"process {stage} {self.seen(stage)['c']}"

                result = self.train("--dry-run")

                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn(
                    f"A training would stop with an error at {left}: {named} works in a folder there that has "
                    "been removed, or that cannot be read. Stop that process first.\nDry run: nothing was built.",
                    result.stdout,
                )
                self.assertNotIn("first stops the stage", result.stdout)
                self.assertNotIn("first removes the working folder", result.stdout)

                result = self.train()

                self.assertEqual(result.returncode, 1)
                self.assertIn(
                    f"A process works in a folder that was in {left} and has been removed, or that cannot be "
                    f"read: {named}. mww-train stops only what it finds from the folder itself",
                    result.stderr,
                )
                self.assertTrue(self.seen(stage))
                self.assertFalse(note.exists())
                self.assertTrue(left.is_dir())
                self.assertEqual(
                    [call for call in self.calls() if call[:1] == ["build"] and "--dry-run" not in call], []
                )

                # Once the process is stopped, the same command goes on. It
                # clears away a folder that could not be read as well.
                self.end(stage)
                self.assertTrue(self.gone(stage))

                result = self.train()

                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn(f"Removed the working folder an interrupted stage left behind: {left}", result.stdout)
                self.assertFalse(left.exists())

    @unittest.skipUnless(ASKS_PROCESSES, "needs lsof and pgrep")
    def test_stage_that_the_folder_does_not_lead_to_is_named_whatever_the_locale_is(self):
        # lsof writes a character outside ASCII as it is only in a UTF-8
        # locale, and a job that launchd or cron starts has none. So the
        # program gives lsof one when it asks for names.
        for locale in ("C", "ja_JP.UTF-8"):
            with self.subTest(locale=locale):
                self.log.unlink(missing_ok=True)
                self.store = self.folder / "録音 メモ" / locale / "private"
                left = self.left_folder()
                stage, note = self.stage_out_of_reach(left, "removed")
                named = f"process {stage} {self.seen(stage)['c']}"

                result = self.train("--dry-run", LC_ALL=locale)

                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn(
                    f"A training would stop with an error at {left}: {named} works in a folder there that has "
                    "been removed, or that cannot be read. Stop that process first.\n",
                    result.stdout,
                )

                result = self.train(LC_ALL=locale)

                self.assertEqual(result.returncode, 1)
                self.assertIn(
                    f"A process works in a folder that was in {left} and has been removed, or that cannot be "
                    f"read: {named}.",
                    result.stderr,
                )
                self.assertTrue(self.seen(stage))
                self.assertFalse(note.exists())
                self.assertTrue(left.is_dir())
                self.assertEqual(
                    [call for call in self.calls() if call[:1] == ["build"] and "--dry-run" not in call], []
                )
                self.end(stage)

    @unittest.skipUnless(ASKS_PROCESSES, "needs lsof and pgrep")
    def test_folders_before_the_one_that_stops_the_training_are_cleared(self):
        # An interrupted run can leave several folders. They are cleared one
        # after the other, so the ones before an error are gone by then. A
        # dry run says which.
        first = self.left_folder()
        second = first.with_name(first.name.removesuffix("1234") + "5678")
        second.mkdir()
        found, found_note = self.stage_left_running(first)
        apart, apart_note = self.stage_out_of_reach(second, "removed")
        named = f"process {apart} {self.seen(apart)['c']}"

        result = self.train("--dry-run")

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn(
            f"A training first stops the stage that an interrupted run left running (process {found} "
            f"{self.seen(found)['c']}).\n"
            f"A training first removes the working folder an interrupted stage left behind: {first}\n"
            f"A training would stop with an error at {second}: {named} works in a folder there that has been "
            "removed, or that cannot be read. Stop that process first.\n",
            result.stdout,
        )
        self.assertTrue(self.seen(found))
        self.assertTrue(first.is_dir())

        result = self.train()

        self.assertEqual(result.returncode, 1)
        self.assertIn(f"Stopped the stage that an interrupted run had left running (process {found} ", result.stdout)
        self.assertIn(f"Removed the working folder an interrupted stage left behind: {first}\n", result.stdout)
        self.assertIn(f"A process works in a folder that was in {second} and has been removed", result.stderr)
        self.assertTrue(self.gone(found, 0))
        self.assertTrue(found_note.exists())
        self.assertFalse(first.exists())
        self.assertTrue(self.seen(apart))
        self.assertFalse(apart_note.exists())
        self.assertTrue(second.is_dir())
        self.assertEqual([call for call in self.calls() if call[:1] == ["build"] and "--dry-run" not in call], [])

    @unittest.skipUnless(ASKS_PROCESSES, "needs lsof and pgrep")
    def test_process_that_ended_while_the_folder_was_gone_through_is_not_named(self):
        # Between the question for the names and the question for the folder
        # a process can end, or go elsewhere, and is then missing in the
        # second answer for that reason alone. So it is asked about once more,
        # by its id. Here lsof answers that one question as if the process had
        # ended; every other question goes to the real lsof.
        left = self.left_folder()
        stage, _ = self.stage_out_of_reach(left, "removed")
        asked = self.folder / "asked by id"
        answering = self.folder / "lsof"
        answering.write_text(
            "#!/bin/sh\n"
            f'case " $* " in *" -p "*" -Fpn "*)\n'
            f'  echo "$*" >> {shlex.quote(str(asked))}; {self.SHOWS_THE_PROGRAM}; exit 1 ;;\n'
            "esac\n"
            f'exec {LSOF} "$@"\n'
        )
        answering.chmod(0o755)
        program = self.program.read_text()
        self.assertIn(f"{LSOF} ", program)
        self.program.write_text(program.replace(f"{LSOF} ", f"{shlex.quote(str(answering))} "))

        result = self.train()

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.asked_by_id(asked.read_text(), "-Fpn", stage), 1)
        self.assertNotIn("A process works in a folder", result.stderr)
        self.assertIn(f"Removed the working folder an interrupted stage left behind: {left}", result.stdout)
        self.assertTrue(self.seen(stage))

    @unittest.skipUnless(ASKS_PROCESSES, "needs lsof and pgrep")
    def test_stage_that_runs_on_elsewhere_when_asked_is_stopped_where_it_works(self):
        # Asked to end, the process goes to another folder, or takes its own
        # away, and runs on, as the program it is or as another one. The
        # folder that was left does not lead to it any more, and the next
        # build of the stage would write beside it. So the harder signal
        # reaches it where it works now, and only then is it called stopped.
        # Nix starts a stage in the working folder itself, so a stage that
        # takes its own folder away takes that one: nothing is left to remove.
        for asked, inside in (
            ("leave the folder", "work"),
            ("remove the folder", "work"),
            ("remove the folder", "."),
            ("become another program", "work"),
        ):
            with self.subTest(asked=asked, inside=inside):
                self.log.unlink(missing_ok=True)
                left = self.left_folder()
                (left / inside).mkdir(exist_ok=True)
                elsewhere = self.folder / f"elsewhere, {asked}, from {inside}"
                elsewhere.mkdir()
                stage, note = self.stage_left_running(left / inside, asked=asked, elsewhere=elsewhere)
                named = f"process {stage} {self.seen(stage)['c']}"

                result = self.train()

                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(note.read_text(), "went on")
                self.assertTrue(self.gone(stage, 0))
                self.assertIn(
                    f"Stopped the stage that an interrupted run had left running ({named}).\n", result.stdout
                )
                self.assertNotIn("still running", result.stderr)
                self.assertNotIn("A process works in a folder", result.stderr)
                self.assertFalse(left.exists())
                cleared = [line for line in result.stdout.splitlines() if "working folder" in line]
                if inside == ".":
                    self.assertEqual(
                        cleared,
                        [f"The working folder an interrupted stage left behind was gone before mww-train removed it: {left}"],
                    )
                else:
                    self.assertEqual(cleared, [f"Removed the working folder an interrupted stage left behind: {left}"])
                self.assertEqual(len([call for call in self.calls() if call[:1] == ["build"]]), 1)

    @unittest.skipUnless(ASKS_PROCESSES, "needs lsof and pgrep")
    def test_stage_whose_first_process_leaves_while_the_one_below_stays_is_stopped_whole(self):
        # Asked to end, the first process leaves the folder and runs on; the
        # one below it does not listen and stays. With the first out of the
        # folder, nothing that counts is above the second there any more.
        # Both were asked, so both get the harder signal, and neither is
        # named as left alone.
        left = self.left_folder()
        elsewhere = self.folder / "elsewhere"
        elsewhere.mkdir()
        stage, note = self.stage_left_running(left, asked="leave, one below stays", elsewhere=elsewhere)
        below = int(Path(f"{note} id").read_text())
        self.addCleanup(self.end, below)
        self.assertEqual(self.seen(below)["R"], str(stage))
        both = rf"\(process (?:{stage} \S+, {below} \S+|{below} \S+, {stage} \S+)\)\."

        result = self.train()

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertRegex(result.stdout, rf"Stopped the stage that an interrupted run had left running {both}\n")
        self.assertNotIn("Not stopped", result.stdout)
        self.assertTrue(self.gone(stage, 0))
        self.assertTrue(self.gone(below, 0))
        self.assertEqual(note.read_text(), "went on")
        self.assertFalse(left.exists())
        self.assertEqual(len([call for call in self.calls() if call[:1] == ["build"]]), 1)

    @unittest.skipUnless(ASKS_PROCESSES, "needs lsof and pgrep")
    def test_process_that_was_not_seen_at_every_look_is_not_killed_and_not_called_stopped(self):
        # The harder signal goes to a process that was seen running at every
        # look since it was asked: the id of a process that has ended passes
        # to another one in time. Three processes of one stage. The first
        # ends when asked. The second leaves the folder and runs on, and
        # lsof leaves it out of one answer, as if it had ended; the folder
        # does not lead to it again. The third does not listen, so that a
        # harder signal is sent. It reaches the third alone. The second runs
        # on and may still write into the stage's output: it is named, the
        # line that names what was stopped names the two that are gone and
        # no other, nothing is removed, and nothing is built beside it.
        left = self.left_folder()
        elsewhere = self.folder / "elsewhere"
        elsewhere.mkdir()
        ending, _ = self.stage_left_running(left)
        staying, note = self.stage_left_running(left, asked="leave the folder", elsewhere=elsewhere)
        ignoring, _ = self.stage_left_running(left, asked="ignore")
        program = self.seen(ending)["c"]
        missed = self.lsof_that_misses_once(staying)

        result = self.train()

        self.assertEqual(result.returncode, 1, result.stdout)
        # The three in whatever order, and the program itself last.
        asked = re.fullmatch(r"-a -p ([0-9,]+),([0-9]+) -d cwd -Fp\n", missed.read_text())
        self.assertIsNotNone(asked, missed.read_text())
        self.assertEqual(sorted(asked[1].split(",")), sorted(str(process) for process in (ending, staying, ignoring)))
        self.assertNotIn(int(asked[2]), (ending, staying, ignoring))
        self.assertIn(
            [line for line in result.stdout.splitlines() if line.startswith("Stopped the stage")],
            [
                [
                    "Stopped the stage that an interrupted run had left running "
                    f"(process {first} {program}, {second} {program})."
                ]
                for first, second in ((ending, ignoring), (ignoring, ending))
            ],
        )
        self.assertIn(
            f"Asked to end and still running: process {staying} {program}. mww-train sends the harder signal only "
            "to a process that it saw running at every look since it asked. This one it did not, so it has not "
            f"stopped it, and has left {left} as it is.",
            result.stderr,
        )
        self.assertNotIn("could not be stopped", result.stderr)
        self.assertTrue(self.gone(ending, 0))
        self.assertTrue(self.gone(ignoring, 0))
        self.assertEqual(note.read_text(), "went on")
        self.assertTrue(self.seen(staying))
        self.assertTrue(left.is_dir())
        self.assertEqual([call for call in self.calls() if call[:1] == ["build"]], [])

    @unittest.skipUnless(ASKS_PROCESSES, "needs lsof and pgrep")
    def test_harder_signal_goes_to_no_process_that_was_not_asked_whatever_lsof_says(self):
        # Asked which of the processes that were asked to end still run, lsof
        # here names one more for as long as the stage runs: a process of
        # this test's that works elsewhere.
        left = self.left_folder()
        elsewhere = self.folder / "elsewhere"
        elsewhere.mkdir()
        stage, _ = self.stage_left_running(left, asked="ignore")
        beside, _ = self.started_by_a_running_program(elsewhere)
        self.asks_this_lsof(
            stage,
            f'      said="$({LSOF} "$@")"\n'
            '      if [ -n "$said" ]; then\n'
            "        printf '%s\\n' \"$said\"\n"
            f"        echo p{beside.pid}\n"
            "      fi\n"
            "      exit 0",
        )

        result = self.train()

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue(self.gone(stage, 0))
        self.assertIsNone(beside.poll())
        self.assertTrue(self.seen(beside.pid))
        self.assertIn(f"(process {stage} ", result.stdout)
        self.assertFalse(left.exists())

    @unittest.skipUnless(ASKS_PROCESSES, "needs lsof and pgrep")
    def test_stage_is_stopped_and_named_before_the_training_stops_at_a_process_out_of_reach(self):
        # One folder holds a stage that is found from it, a process that it
        # does not lead to, and a script that a running program started. The
        # first is stopped and named. The training then stops at the second,
        # as it does when that process is alone there: the stage that was
        # stopped is no ground for building beside it. The third is named
        # only once the folder goes.
        for how in ("removed", "0o000"):
            with self.subTest(how=how):
                self.log.unlink(missing_ok=True)
                left = self.left_folder()
                apart, apart_note = self.stage_out_of_reach(left, how)
                stage, note = self.stage_left_running(left)
                saving, _ = self.started_by_a_running_program(left)
                program = self.seen(stage)["c"]

                result = self.train("--dry-run")

                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn(
                    "A training first stops the stage that an interrupted run left running "
                    f"(process {stage} {program}).\n"
                    f"A training would stop with an error at {left}: process {apart} {program} works in a folder "
                    "there that has been removed, or that cannot be read. Stop that process first.\n"
                    "Dry run: nothing was built.",
                    result.stdout,
                )
                self.assertNotIn("A training does not stop what", result.stdout)
                self.assertNotIn("first removes the working folder", result.stdout)
                self.assertTrue(self.seen(stage))

                result = self.train()

                self.assertEqual(result.returncode, 1, result.stdout)
                self.assertIn(
                    f"Stopped the stage that an interrupted run had left running (process {stage} {program}).\n",
                    result.stdout,
                )
                self.assertIn(
                    f"A process works in a folder that was in {left} and has been removed, or that cannot be "
                    f"read: process {apart} {program}. mww-train stops only what it finds from the folder itself",
                    result.stderr,
                )
                self.assertNotIn("Not stopped", result.stdout)
                self.assertTrue(self.gone(stage, 0))
                self.assertEqual(note.read_text(), "ended when asked")
                self.assertTrue(self.seen(apart))
                self.assertFalse(apart_note.exists())
                self.assertTrue(left.is_dir())
                self.assertEqual(
                    [call for call in self.calls() if call[:1] == ["build"] and "--dry-run" not in call], []
                )

                self.end(apart)
                self.assertTrue(self.gone(apart))

                result = self.train()

                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn(
                    f"Not stopped, because the program that started it is still running: process {saving.pid} "
                    f"{program}. It works in {left} too.\n"
                    f"Removed the working folder an interrupted stage left behind: {left}\n",
                    result.stdout,
                )
                self.assertIsNone(saving.poll())
                self.assertFalse(left.exists())

                # For the next way.
                saving.kill()

    @unittest.skipUnless(ASKS_PROCESSES, "needs lsof and pgrep")
    def test_what_a_stand_in_started_is_ended_with_it(self):
        # The clean-up of this module's own stand-ins: a test that fails half
        # way must not leave the command running that its script had started.
        left = self.left_folder()
        started = subprocess.run(
            [
                sys.executable, "-c", LEAVE, str(left), "none",
                sys.executable, "-c", CALLER, str(self.folder / "note"), str(self.folder / "said"),
                str(self.folder), "/bin/sleep", "300",
            ],
            capture_output=True, text=True, check=True,
        )
        script = int(started.stdout)
        self.addCleanup(self.end_with_what_it_started, script)
        until = time.monotonic() + 30
        command: list[str] = []
        while not command and time.monotonic() < until:
            command = subprocess.run(
                [str(PGREP), "-P", str(script)], capture_output=True, text=True, check=False
            ).stdout.split()
            time.sleep(0.05)
        self.assertEqual(len(command), 1, command)

        self.end_with_what_it_started(script)

        self.assertTrue(self.gone(script))
        self.assertTrue(self.gone(int(command[0])))

    @unittest.skipUnless(ASKS_PROCESSES, "needs lsof and pgrep")
    def test_shell_in_a_folder_out_of_reach_is_left_alone_and_named(self):
        # A shell of the user's that was left standing there, as in
        # test_process_with_a_terminal_in_the_folder_is_left_alone, in a
        # folder that the left one does not lead to any more. It is no ground
        # to stop over, and it is named as one in the folder itself is: the
        # user is told what goes on working where the folder was.
        for how in ("removed", "0o000"):
            with self.subTest(how=how):
                self.log.unlink(missing_ok=True)
                left = self.left_folder()
                terminal, line = os.openpty()
                self.addCleanup(os.close, terminal)
                self.addCleanup(os.close, line)
                standing, _ = self.stage_out_of_reach(left, how, terminal=line)
                self.assertIn(b"up", os.read(terminal, 100))
                self.assertFalse(self.without_terminal(standing))
                named = f"process {standing} {self.seen(standing)['c']}"

                result = self.train("--dry-run")

                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn(
                    f"A training does not stop what has a terminal, or runs this command, there ({named}).\n"
                    f"A training first removes the working folder an interrupted stage left behind: {left}\n",
                    result.stdout,
                )
                self.assertNotIn("would stop with an error", result.stdout)
                self.assertTrue(left.is_dir())
                self.log.unlink(missing_ok=True)

                result = self.train()

                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertNotIn("Stopped the stage", result.stdout)
                self.assertIn(
                    f"Not stopped, because it has a terminal or is what runs this command: {named}. "
                    f"It works in {left} too.\n",
                    result.stdout,
                )
                self.assertTrue(self.seen(standing))
                self.assertFalse(left.exists())
                self.assertEqual(len([call for call in self.calls() if call[:1] == ["build"]]), 1)

    @unittest.skipUnless(ASKS_PROCESSES, "needs lsof and pgrep")
    def test_shell_out_of_reach_that_ended_since_the_names_were_asked_is_not_named(self):
        # It is asked about once more by its id, as a process without a
        # terminal is: here that question answers as if it had ended.
        left = self.left_folder()
        terminal, line = os.openpty()
        self.addCleanup(os.close, terminal)
        self.addCleanup(os.close, line)
        standing, _ = self.stage_out_of_reach(left, "removed", terminal=line)
        self.assertIn(b"up", os.read(terminal, 100))
        asked = self.folder / "asked by id"
        answering = self.folder / "lsof"
        answering.write_text(
            "#!/bin/sh\n"
            f'case " $* " in *" -p "*" -Fpn "*)\n'
            f'  echo "$*" >> {shlex.quote(str(asked))}; {self.SHOWS_THE_PROGRAM}; exit 1 ;;\n'
            "esac\n"
            f'exec {LSOF} "$@"\n'
        )
        answering.chmod(0o755)
        program = self.program.read_text()
        self.assertIn(f"{LSOF} ", program)
        self.program.write_text(program.replace(f"{LSOF} ", f"{shlex.quote(str(answering))} "))

        result = self.train("--dry-run")

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.asked_by_id(asked.read_text(), "-Fpn", standing), 1)
        self.assertNotIn("has a terminal", result.stdout)
        self.assertNotIn("would stop with an error", result.stdout)
        self.assertIn(f"A training first removes the working folder an interrupted stage left behind: {left}\n", result.stdout)

    @unittest.skipUnless(ASKS_PROCESSES, "needs lsof and pgrep")
    def test_program_stops_where_it_cannot_see_the_processes(self):
        # Without an answer it would take a build that is running for one
        # that was interrupted, and remove its folder under it.
        # With this rule lsof is given no list of the processes.
        hidden = "(version 1)(allow default)(deny process-info-listpids)"
        if not sandbox_starts(hidden):
            self.skipTest("no sandbox can be started here")
        running = self.running_nix()
        kept = self.builds_folder() / f"nix-{running.pid}-1234"
        kept.mkdir()
        self.inside = (str(SANDBOX), "-p", hidden)

        for arguments in ((), ("--dry-run",)):
            with self.subTest(arguments=arguments):
                result = self.train(*arguments)

                self.assertEqual(result.returncode, 1)
                self.assertIn("mww-train cannot see which processes run on this Mac", result.stderr)
                self.assertTrue(kept.is_dir())
        self.assertEqual([call for call in self.calls() if call[:1] == ["build"] and "--dry-run" not in call], [])

        (self.store / "store").mkdir()
        (self.store / "state" / "temproots").mkdir()
        (self.store / "state" / "temproots" / str(running.pid)).write_text("")
        before = self.tree(self.store)

        result = self.delete(self.store)

        self.assertEqual(result.returncode, 1)
        self.assertIn("mww-train cannot see which processes run on this Mac", result.stderr)
        self.assertEqual(self.tree(self.store), before)

    @unittest.skipUnless(ASKS_PROCESSES, "needs lsof and pgrep")
    def test_program_stops_where_pgrep_cannot_be_started(self):
        # Under the rule of the test above pgrep still answers. Here it is the
        # one that gives no answer, and it is what says that a Nix is running.
        hidden = '(version 1)(allow default)(deny process-exec (literal "/usr/bin/pgrep"))'
        if not sandbox_starts(hidden):
            self.skipTest("no sandbox can be started here")
        running = self.running_nix()
        kept = self.builds_folder() / f"nix-{running.pid}-1234"
        kept.mkdir()
        self.inside = (str(SANDBOX), "-p", hidden)

        for arguments in ((), ("--dry-run",)):
            with self.subTest(arguments=arguments):
                result = self.train(*arguments)

                self.assertEqual(result.returncode, 1)
                self.assertIn("mww-train cannot see which processes run on this Mac", result.stderr)
                self.assertTrue(kept.is_dir())
        self.assertEqual([call for call in self.calls() if call[:1] == ["build"] and "--dry-run" not in call], [])

    @unittest.skipUnless(ASKS_PROCESSES, "needs lsof and pgrep")
    def test_program_stops_where_it_sees_only_itself(self):
        # With this rule pgrep answers, and lsof answers for the program
        # itself and for nothing outside its sandbox: a stage that was left
        # running would look as if it were not there.
        own = "(version 1)(allow default)(deny process-info-pidinfo)(allow process-info-pidinfo (target same-sandbox))"
        if not sandbox_starts(own):
            self.skipTest("no sandbox can be started here")
        others = subprocess.run(
            [str(PGREP), "-u", str(os.geteuid()), "-P", "1"], capture_output=True, text=True, check=False
        ).stdout.split()
        if not others:
            self.skipTest("no process of this user that the program could ask about")
        left = self.left_folder()
        stage, note = self.stage_left_running(left)
        self.inside = (str(SANDBOX), "-p", own)

        for arguments in ((), ("--dry-run",)):
            with self.subTest(arguments=arguments):
                result = self.train(*arguments)

                self.assertEqual(result.returncode, 1)
                self.assertIn("mww-train cannot see which processes run on this Mac", result.stderr)
                self.assertTrue(self.seen(stage))
                self.assertFalse(note.exists())
                self.assertTrue(left.is_dir())
        self.assertEqual([call for call in self.calls() if call[:1] == ["build"] and "--dry-run" not in call], [])

        # The same where the sandbox holds one more process that the system's
        # first process is above: lsof answers for that one, and for no other.
        orphan = self.folder / "orphan"
        leave = '(/bin/sleep 120 </dev/null >/dev/null 2>&1 & echo "$!" > "$0"); '
        self.addCleanup(lambda: orphan.exists() and self.end(int(orphan.read_text())))
        answered = subprocess.run(
            [str(SANDBOX), "-p", own, "/bin/sh", "-c",
             leave + f'sleep 0.5; {PGREP} -u "$(id -u)" -P 1 | grep -cx "$(cat "$0")"; '
             f'{LSOF} -a -p "$(cat "$0")" -d cwd -Fp',
             str(orphan)],
            capture_output=True, text=True, check=False,
        ).stdout.split()
        self.end(int(orphan.read_text()))
        if answered != ["1", f"p{orphan.read_text().strip()}", "fcwd"]:
            self.skipTest(f"lsof does not answer for a process of its own sandbox here: {answered}")
        self.inside = (str(SANDBOX), "-p", own, "/bin/sh", "-c", leave + 'exec "$@"', str(orphan))

        for arguments in ((), ("--dry-run",)):
            with self.subTest(arguments=arguments, orphan=True):
                result = self.train(*arguments)
                self.end(int(orphan.read_text()))

                self.assertEqual(result.returncode, 1)
                self.assertIn("mww-train cannot see which processes run on this Mac", result.stderr)
                self.assertTrue(self.seen(stage))
                self.assertTrue(left.is_dir())
        self.assertEqual([call for call in self.calls() if call[:1] == ["build"] and "--dry-run" not in call], [])

    def asks_this_pgrep(self, first: list[int], later: list[int]) -> Path:
        """The program is given a pgrep of the test's. Asked which processes
        of this user the system's first process is above, it names `first`
        the first time and `later` from then on. Every other question goes
        to the real pgrep. Returns the file that gets one line for every
        time that question was asked."""
        answering = self.folder / "pgrep of the test"
        asked = self.folder / "asked for the processes of this user"
        answers = {name: self.folder / f"{name} answer of pgrep" for name in ("first", "later")}
        for name, processes in (("first", first), ("later", later)):
            answers[name].write_text("".join(f"{process}\n" for process in processes))
        asked.unlink(missing_ok=True)
        if not answering.exists():
            answering.write_text(
                "#!/bin/sh\n"
                f'if [ "$#" = 4 ] && [ "$1 $2 $3 $4" = "-u {os.geteuid()} -P 1" ]; then\n'
                f"  if [ -e {shlex.quote(str(asked))} ]; then\n"
                f"    cat {shlex.quote(str(answers['later']))}\n"
                "  else\n"
                f"    cat {shlex.quote(str(answers['first']))}\n"
                "  fi\n"
                f"  echo asked >> {shlex.quote(str(asked))}\n"
                "  exit 0\n"
                "fi\n"
                f'exec {PGREP} "$@"\n'
            )
            answering.chmod(0o755)
            program = self.program.read_text()
            self.assertIn(f"{PGREP} ", program)
            self.program.write_text(program.replace(f"{PGREP} ", f"{shlex.quote(str(answering))} "))
        return asked

    @unittest.skipUnless(ASKS_PROCESSES, "needs lsof and pgrep")
    def test_program_stops_where_lsof_answers_for_no_more_processes_than_it_is_kept_from(self):
        # The rule of the test above, for a user who runs little beside this
        # command: the program's pgrep names a few processes of the test's
        # choosing. lsof answers this user for a process of their own, and
        # not for the system's first process, which stands here for one that
        # a sandbox keeps lsof from. A process that has ended gives no answer
        # either, and is no ground to stop: pgrep is asked which still run.
        own = os.getpid()
        other = subprocess.Popen(["/bin/sleep", "600"])
        self.addCleanup(other.wait)
        self.addCleanup(other.kill)
        ended = subprocess.Popen([sys.executable, "-c", "pass"])
        ended.wait()
        if not self.seen(own) or not self.seen(other.pid) or self.seen(1) or self.seen(ended.pid):
            self.skipTest("lsof does not answer here as for a user who is not the administrator")
        cases = (
            # what pgrep names first, what it names later, whether the
            # program goes on, how often pgrep is asked
            ("one that answers", [own], [own], True, 1),
            ("one that answers, one that is kept back", [own, 1], [own, 1], False, 2),
            ("two that answer, one that is kept back", [own, other.pid, 1], [own, other.pid, 1], True, 2),
            ("one that answers, one that has ended", [own, ended.pid], [own], True, 2),
            ("one that answers, one that has ended, one that came since", [own, ended.pid], [own, 1], True, 2),
            ("one that is kept back", [1], [1], False, 2),
            ("one that has ended", [ended.pid], [], False, 2),
        )
        for name, first, later, goes_on, times in cases:
            with self.subTest(name=name):
                self.log.unlink(missing_ok=True)
                left = self.left_folder()
                stage, _ = self.stage_left_running(left)
                asked = self.asks_this_pgrep(first, later)

                result = self.train()

                if goes_on:
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertTrue(self.gone(stage, 0))
                    self.assertFalse(left.exists())
                else:
                    self.assertEqual(result.returncode, 1)
                    self.assertIn("mww-train cannot see which processes run on this Mac", result.stderr)
                    self.assertTrue(self.seen(stage))
                    self.assertTrue(left.is_dir())
                    self.assertEqual([call for call in self.calls() if call[:1] == ["build"]], [])
                    # For the next case.
                    self.end(stage)
                    self.assertTrue(self.gone(stage))
                    shutil.rmtree(left)
                self.assertEqual(len(asked.read_text().splitlines()), times)

    def gives_no_answer(
        self, original: str, tool: Path, question: str, answered: int = 0, saying: str | None = None,
        status: int = 126,
    ) -> None:
        """The program, whose text is `original`, is given a pgrep or an
        lsof of the test's. Asked `question` (these words among its
        arguments) it ends with `status` and says nothing: with 126 as a
        tool that cannot be started, with 2 or 3 as a pgrep that fails by
        itself, with 1 as an lsof that does. But for the first `answered`
        times: those it passes on to the real tool, or answers with
        `saying`. Every other question goes to the real tool."""
        answering = self.folder / f"{tool.name} that gives no answer"
        times = self.folder / f"times {tool.name} was asked"
        times.unlink(missing_ok=True)
        answer = f'exec {tool} "$@"' if saying is None else f"printf '%s\\n' {saying}; exit 0"
        answering.write_text(
            "#!/bin/sh\n"
            f'case " $* " in *" {question} "*)\n'
            f"  echo asked >> {shlex.quote(str(times))}\n"
            f'  if [ "$(grep -c asked {shlex.quote(str(times))})" -gt {answered} ]; then\n'
            f"    exit {status}\n"
            "  fi\n"
            f"  {answer}\n"
            "  ;;\n"
            "esac\n"
            f'exec {tool} "$@"\n'
        )
        answering.chmod(0o755)
        self.assertIn(f"{tool} ", original)
        self.program.write_text(original.replace(f"{tool} ", f"{shlex.quote(str(answering))} "))

    @staticmethod
    def no_answer(tool: Path, status: int = 126, signalled: str | None = None, shown: bool = True) -> str:
        """What the program says where a question gets no answer, and of
        which processes when it had sent them a signal before. Not `shown`:
        the tool ended as one that has answered, and its answer does not show
        the program itself. Of the status 1 the program says then that lsof
        fails by itself with it; of 0 it says no such thing."""
        if shown:
            how = "(a sandbox that keeps it back?)"
        else:
            how = "and did not show mww-train itself, which runs"
            if status == 1:
                how += " (lsof ends with 1 where it fails by itself, as where nothing matched)"
        return (
            f"mww-train asked {tool.name} which processes run on this Mac and got no answer: {tool.name} "
            f"ended with status {status} {how}.\n"
            "It cannot tell a build that is running from one that was interrupted, so it stops here, and "
            "stops or removes nothing more.\n"
            + (
                ""
                if signalled is None
                else "Before that it had sent these a signal to end, and cannot say whether they have ended: "
                f"process {signalled}.\n"
            )
        )

    @unittest.skipUnless(ASKS_PROCESSES, "needs lsof and pgrep")
    def test_program_stops_at_a_question_that_gets_no_answer(self):
        # pgrep and lsof answered when the program began. At a later question
        # one of them cannot be started, is stopped, or fails by itself. No
        # answer must not read as "no such process": a Nix that is running
        # would be taken for one that is gone, and a stage for one that has
        # ended. The program stops, names the tool and its status, and stops
        # or removes nothing more. A process it had sent a signal by then is
        # named too: the program's report of it will not come.
        original = self.program.read_text()
        user = os.geteuid()
        own = os.getpid()
        cases = [
            # what is asked, of which tool, in which words, how often it is
            # answered first, with what instead of the real answer, and the
            # status the tool ends with when it gives none
            ("which processes the user has", PGREP, f"-u {user} -P 1", 0, None, 126),
            ("whether the folder's Nix runs", PGREP, "-a -x nix", 0, None, 126),
            ("who works under the folder's name", LSOF, "-Fpcn", 0, None, 126),
            ("who works in the folder", LSOF, "+D", 0, None, 126),
            ("who has no terminal", PGREP, "-t -", 0, None, 126),
            # pgrep ends with 2 or 3 when it fails by itself. That is no
            # answer either, and no status of a tool that was not started.
            ("whether the folder's Nix runs, of a pgrep that fails", PGREP, "-a -x nix", 0, None, 2),
            ("who has no terminal, of a pgrep that fails", PGREP, "-t -", 0, None, 3),
            # The first two times are the program's own test of lsof. The
            # third comes when the stage has been asked to end.
            ("who still runs", LSOF, "-d cwd -Fp", 2, None, 126),
        ]
        if self.seen(own) and not self.seen(1):
            # lsof answers for this test and not for the system's first
            # process, so pgrep is asked which of the two still run.
            cases.append(("which of the user's processes still run", PGREP, f"-u {user} -P 1", 1, f"{own} 1", 126))
        for name, tool, question, answered, saying, status in cases:
            with self.subTest(name=name):
                self.log.unlink(missing_ok=True)
                left = self.left_folder()
                stage, _ = self.stage_left_running(left, asked="ignore")
                signalled = f"{stage} {self.seen(stage)['c']}" if name == "who still runs" else None
                self.gives_no_answer(original, tool, question, answered, saying, status)

                result = self.train()

                self.assertEqual(result.returncode, 1, result.stdout)
                self.assertEqual(result.stderr, self.no_answer(tool, status, signalled))
                self.assertNotIn("Stopped the stage", result.stdout)
                self.assertTrue(self.seen(stage))
                self.assertTrue(left.is_dir())
                self.assertEqual([call for call in self.calls() if call[:1] == ["build"]], [])
                # For the next case.
                self.end(stage)
                self.assertTrue(self.gone(stage))
                shutil.rmtree(left)

    @unittest.skipUnless(ASKS_PROCESSES, "needs lsof and pgrep")
    def test_program_stops_where_lsof_ends_as_if_nothing_matched_and_does_not_show_the_program(self):
        # lsof has no status of its own for a failure: it ends with 1, as
        # where nothing matched, and says nothing. Read as an answer, that
        # says that no stage works in the folder, or that the stage has
        # ended. So the program is among what lsof is asked about, and an
        # answer without it is none: the program stops, says how lsof ended,
        # and stops or removes nothing more.
        original = self.program.read_text()
        cases = [
            # what is asked, in which words, how often it is answered first,
            # and the status lsof ends with when it says nothing
            ("who works under the folder's name", "-Fpcn", 0, 1),
            ("who works under the folder's name, of an lsof that ends with 0", "-Fpcn", 0, 0),
            # The first two times are the program's own test of lsof. The
            # third comes when the stage has been asked to end.
            ("who still runs", "-d cwd -Fp", 2, 1),
            ("who still runs, of an lsof that ends with 0", "-d cwd -Fp", 2, 0),
        ]
        for name, question, answered, status in cases:
            with self.subTest(name=name):
                self.log.unlink(missing_ok=True)
                left = self.left_folder()
                stage, _ = self.stage_left_running(left, asked="ignore")
                signalled = f"{stage} {self.seen(stage)['c']}" if name.startswith("who still runs") else None
                self.gives_no_answer(original, LSOF, question, answered, status=status)

                result = self.train()

                self.assertEqual(result.returncode, 1, result.stdout)
                self.assertEqual(result.stderr, self.no_answer(LSOF, status, signalled, shown=False))
                self.assertEqual(result.stdout, "")
                self.assertTrue(self.seen(stage))
                self.assertTrue(left.is_dir())
                self.assertEqual([call for call in self.calls() if call[:1] == ["build"]], [])
                # For the next case.
                self.end(stage)
                self.assertTrue(self.gone(stage))
                shutil.rmtree(left)

    @unittest.skipUnless(ASKS_PROCESSES, "needs lsof and pgrep")
    def test_answer_of_lsof_that_shows_a_stage_and_not_the_program_is_no_answer(self):
        # Asked which of the processes that were asked to end still run, lsof
        # here names the stage and leaves out the program, which it is asked
        # about with it. Whatever went wrong there, that is not the answer
        # to the question: the program says so and stops, and takes the
        # stage neither for running nor for stopped.
        left = self.left_folder()
        stage, _ = self.stage_left_running(left, asked="ignore")
        program = self.seen(stage)["c"]
        self.asks_this_lsof(stage, f"      echo p{stage}\n      exit 0")

        result = self.train()

        self.assertEqual(result.returncode, 1, result.stdout)
        self.assertEqual(result.stderr, self.no_answer(LSOF, 0, f"{stage} {program}", shown=False))
        self.assertEqual(result.stdout, "")
        self.assertTrue(self.seen(stage))
        self.assertTrue(left.is_dir())
        self.assertEqual([call for call in self.calls() if call[:1] == ["build"]], [])

    @unittest.skipUnless(ASKS_PROCESSES, "needs lsof and pgrep")
    def test_program_stops_where_lsof_fails_at_the_question_by_id_with_the_names(self):
        # A process that the folder does not lead to is asked about once more
        # by its id. An lsof that fails there, and ends as if nothing
        # matched, must not read as "it has ended".
        original = self.program.read_text()
        left = self.left_folder()
        stage, _ = self.stage_out_of_reach(left, "removed")
        self.gives_no_answer(original, LSOF, "-Fpn", status=1)

        # A dry run has asked Nix what would be built by then.
        for dry, before in (((), ""), (("--dry-run",), "these 3 derivations will be built\n")):
            with self.subTest(dry=dry):
                self.log.unlink(missing_ok=True)

                result = self.train(*dry)

                self.assertEqual(result.returncode, 1, result.stdout)
                self.assertEqual(result.stderr, before + self.no_answer(LSOF, 1, shown=False))
                self.assertTrue(self.seen(stage))
                self.assertTrue(left.is_dir())
                self.assertEqual(
                    [call for call in self.calls() if call[:1] == ["build"] and "--dry-run" not in call], []
                )

    @unittest.skipUnless(ASKS_PROCESSES, "needs lsof and pgrep")
    def test_stage_is_found_by_its_name_where_lsof_fails_at_the_question_for_the_folder(self):
        # The question for the folder cannot hold the program itself. Where
        # lsof fails at it, and ends as if nothing matched, the stage is
        # missing from the answer like a process that the folder does not
        # lead to. The names still show it: the program stops over it, in
        # the words for such a process, and neither stops it nor removes the
        # folder. A dry run says so beforehand.
        original = self.program.read_text()
        left = self.left_folder()
        stage, note = self.stage_left_running(left)
        named = f"process {stage} {self.seen(stage)['c']}"
        self.gives_no_answer(original, LSOF, "+D", status=1)

        result = self.train("--dry-run")

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn(
            f"A training would stop with an error at {left}: {named} works in a folder there that has been "
            "removed, or that cannot be read. Stop that process first.\nDry run: nothing was built.",
            result.stdout,
        )
        self.assertNotIn("first stops the stage", result.stdout)
        self.assertNotIn("first removes the working folder", result.stdout)

        result = self.train()

        self.assertEqual(result.returncode, 1, result.stdout)
        self.assertEqual(
            result.stderr,
            f"A process works in a folder that was in {left} and has been removed, or that cannot be read: "
            f"{named}. mww-train stops only what it finds from the folder itself, so it has not stopped this "
            "process and has left the folder as it is. Stop the process, then run the same command again.\n",
        )
        self.assertNotIn("Stopped", result.stdout)
        self.assertTrue(self.seen(stage))
        # It was sent no signal.
        self.assertFalse(note.exists())
        self.assertTrue(left.is_dir())
        self.assertEqual([call for call in self.calls() if call[:1] == ["build"] and "--dry-run" not in call], [])

    @unittest.skipUnless(ASKS_PROCESSES, "needs lsof and pgrep")
    def test_program_stops_where_whether_an_asked_process_still_runs_gets_no_answer(self):
        # A stage that leaves the folder when asked and runs on. The first
        # question about its id is answered as if it had ended; the next one,
        # which decides whether it is called stopped, gets no answer.
        original = self.program.read_text()
        left = self.left_folder()
        (left / "work").mkdir()
        elsewhere = self.folder / "elsewhere"
        elsewhere.mkdir()
        stage, _ = self.stage_left_running(left / "work", asked="leave the folder", elsewhere=elsewhere)
        program = self.seen(stage)["c"]
        answering = self.folder / "lsof of the test"
        times = self.folder / "times asked"
        answering.write_text(
            "#!/bin/sh\n"
            f'if [ "$#" = 6 ] && [ "$1 $2 ${{3%,*}} $4 $5 $6" = "-a -p {stage} -d cwd -Fp" ]; then\n'
            f"  echo asked >> {shlex.quote(str(times))}\n"
            f'  if [ "$(grep -c asked {shlex.quote(str(times))})" -gt 1 ]; then exit 126; fi\n'
            f"  {self.SHOWS_THE_PROGRAM}\n"
            "  exit 1\n"
            "fi\n"
            f'exec {LSOF} "$@"\n'
        )
        answering.chmod(0o755)
        self.program.write_text(original.replace(f"{LSOF} ", f"{shlex.quote(str(answering))} "))

        result = self.train()

        self.assertEqual(result.returncode, 1, result.stdout)
        self.assertEqual(result.stderr, self.no_answer(LSOF, 126, f"{stage} {program}"))
        self.assertEqual(len(times.read_text().splitlines()), 2)
        self.assertNotIn("Stopped the stage", result.stdout)
        self.assertTrue(self.seen(stage))
        self.assertTrue(left.is_dir())
        self.assertEqual([call for call in self.calls() if call[:1] == ["build"]], [])

    @unittest.skipUnless(ASKS_PROCESSES, "needs lsof and pgrep")
    def test_program_stops_where_the_question_by_id_with_the_names_gets_no_answer(self):
        # A process that the folder does not lead to is asked about once more
        # by its id. No answer to that must not read as "it has ended".
        original = self.program.read_text()
        left = self.left_folder()
        stage, _ = self.stage_out_of_reach(left, "removed")
        self.gives_no_answer(original, LSOF, "-Fpn")

        result = self.train()

        self.assertEqual(result.returncode, 1, result.stdout)
        self.assertEqual(result.stderr, self.no_answer(LSOF))
        self.assertTrue(self.seen(stage))
        self.assertTrue(left.is_dir())
        self.assertEqual([call for call in self.calls() if call[:1] == ["build"]], [])

    @unittest.skipUnless(ASKS_PROCESSES, "needs lsof and pgrep")
    def test_process_that_was_reported_is_not_named_again_where_a_later_question_gets_no_answer(self):
        # Two folders were left, each with a stage. The stage of the first is
        # stopped and reported. Then lsof gives no answer about the second
        # folder: by then nothing was sent a signal that is not reported.
        original = self.program.read_text()
        folders = {}
        for _ in range(2):
            left = self.left_folder()
            stage, _ = self.stage_left_running(left)
            folders[stage] = left
        programs = {stage: self.seen(stage)["c"] for stage in folders}
        # A folder is asked about twice while its stage is stopped: before
        # the stage is asked to end, and when it has ended.
        self.gives_no_answer(original, LSOF, "+D", 2)

        result = self.train()

        self.assertEqual(result.returncode, 1, result.stdout)
        self.assertEqual(result.stderr, self.no_answer(LSOF))
        stopped = [stage for stage in folders if self.gone(stage, 1)]
        self.assertEqual(len(stopped), 1, result.stdout)
        (other,) = [stage for stage in folders if stage not in stopped]
        self.assertIn(
            "Stopped the stage that an interrupted run had left running "
            f"(process {stopped[0]} {programs[stopped[0]]}).",
            result.stdout,
        )
        self.assertFalse(folders[stopped[0]].exists())
        self.assertTrue(self.seen(other))
        self.assertTrue(folders[other].is_dir())
        self.assertEqual([call for call in self.calls() if call[:1] == ["build"]], [])

    @unittest.skipUnless(ASKS_PROCESSES, "needs lsof and pgrep")
    def test_every_process_that_was_sent_a_signal_is_named_where_a_later_question_gets_no_answer(self):
        # A stage that starts itself again when it is asked to end. The
        # second one is asked too, and then lsof gives no answer: both were
        # sent a signal, and of neither has the program said how it ended.
        original = self.program.read_text()
        left = self.left_folder()
        stage, _ = self.stage_left_running(left, asked="start again")
        program = self.seen(stage)["c"]
        # The first two questions are the program's own test of lsof, the
        # third is whether the first stage still runs.
        self.gives_no_answer(original, LSOF, "-d cwd -Fp", 3)

        result = self.train()

        self.assertEqual(result.returncode, 1, result.stdout)
        # The second stage's id is its own to say.
        before = self.no_answer(LSOF, 126, f"{stage} {program}, ")[: -len(".\n")]
        said = re.fullmatch(re.escape(before) + rf"([0-9]+) {re.escape(program)}\.\n", result.stderr)
        self.assertIsNotNone(said, result.stderr)
        self.assertNotEqual(int(said[1]), stage)
        self.assertNotIn("Stopped the stage", result.stdout)
        self.assertTrue(left.is_dir())
        self.assertEqual([call for call in self.calls() if call[:1] == ["build"]], [])

    @unittest.skipUnless(ASKS_PROCESSES, "needs lsof and pgrep")
    def test_process_that_got_the_harder_signal_is_named_where_the_next_question_gets_no_answer(self):
        # A stage that does not listen. The first two questions with these
        # words are the program's own test of lsof, ten follow the request to
        # end, and the thirteenth is the first after the harder signal.
        original = self.program.read_text()
        left = self.left_folder()
        stage, _ = self.stage_left_running(left, asked="ignore")
        program = self.seen(stage)["c"]
        self.gives_no_answer(original, LSOF, "-d cwd -Fp", 12)

        result = self.train()

        self.assertEqual(result.returncode, 1, result.stdout)
        self.assertEqual(result.stderr, self.no_answer(LSOF, 126, f"{stage} {program}"))
        self.assertEqual(result.stdout, "")
        # The harder signal was sent: the stage that did not listen is gone.
        self.assertTrue(self.gone(stage, 3))
        self.assertTrue(left.is_dir())
        self.assertEqual([call for call in self.calls() if call[:1] == ["build"]], [])

    @unittest.skipUnless(ASKS_PROCESSES, "needs lsof and pgrep")
    def test_every_process_that_was_sent_a_signal_is_named_where_the_last_question_gets_no_answer(self):
        # A stage that starts itself again every time it is asked to end.
        # The program looks into the folder six times, and asks lsof for the
        # folder once at each look. After the sixth it has given the stage
        # up, and asks whether the first process it asked has ended: that
        # question gets no answer here. Five were sent a signal by then, and
        # of none has the program said how it ended. The looks are counted,
        # not the questions by id: how many of those a look needs depends
        # on how fast a process ends.
        original = self.program.read_text()
        left = self.left_folder()
        stage, note = self.stage_left_running(left, asked="start again")
        program = self.seen(stage)["c"]
        looks = self.folder / "looks"
        looks.write_text("")
        answering = self.folder / "lsof that gives the last questions no answer"
        answering.write_text(
            "#!/bin/sh\n"
            'case " $* " in\n'
            f'  *" +D "*) echo look >> {shlex.quote(str(looks))} ;;\n'
            '  *" -d cwd -Fp "*)\n'
            f'    if [ "$(grep -c look {shlex.quote(str(looks))})" -ge 6 ]; then exit 126; fi ;;\n'
            "esac\n"
            f'exec {LSOF} "$@"\n'
        )
        answering.chmod(0o755)
        self.assertIn(f"{LSOF} ", original)
        self.program.write_text(original.replace(f"{LSOF} ", f"{shlex.quote(str(answering))} "))

        result = self.train()

        last = int(note.read_text())
        self.addCleanup(self.end, last)
        self.assertEqual(looks.read_text(), "look\n" * 6)
        self.assertEqual(result.returncode, 1, result.stdout)
        before = self.no_answer(LSOF, 126, f"{stage} {program}")[: -len(".\n")]
        said = re.fullmatch(
            re.escape(before) + rf"((?:, [0-9]+ {re.escape(program)}){{4}})\.\n", result.stderr
        )
        self.assertIsNotNone(said, result.stderr)
        # The one that runs at the end was not asked.
        self.assertNotIn(f" {last} ", said[1])
        self.assertEqual(result.stdout, "")
        self.assertTrue(self.seen(last))
        self.assertTrue(left.is_dir())
        self.assertEqual([call for call in self.calls() if call[:1] == ["build"]], [])

    @unittest.skipUnless(ASKS_PROCESSES, "needs lsof and pgrep")
    def test_line_of_an_answer_is_not_taken_for_a_pattern(self):
        # The shell splits an answer into its lines, and a line stays what it
        # is. The store here has a "*" in its name, and the folder the
        # command is run in holds, below "n", a path that the line lsof
        # prints for the stage matches when it is read as a pattern.
        self.store = self.folder / "st*re"
        left = self.left_folder()
        stage, _ = self.stage_out_of_reach(left, "removed")
        named = f"process {stage} {self.seen(stage)['c']}"
        here = self.folder / "run here"
        matched = self.folder / "st matched re" / left.relative_to(self.store) / "closed" / "work"
        (here / "n" / matched.relative_to("/")).mkdir(parents=True)

        result = self.run_program(
            "--stage-arguments", str(self.arguments), "--private-store", str(self.store), "--out", str(self.out),
            "--dry-run", cwd=here,
        )

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn(
            f"A training would stop with an error at {left}: {named} works in a folder there that has been "
            "removed, or that cannot be read. Stop that process first.",
            result.stdout,
        )

    @unittest.skipUnless(ASKS_PROCESSES, "needs lsof and pgrep")
    def test_what_the_harder_signal_ended_is_not_said_to_be_unstoppable(self):
        # Two processes that do not listen. Both get the harder signal and
        # both end; lsof goes on naming the second, as of one that hangs in
        # the kernel. The first was ended by the harder signal: it is not
        # named with the second, and is named as stopped.
        left = self.left_folder()
        first, _ = self.stage_left_running(left, asked="ignore")
        second, _ = self.stage_left_running(left, asked="ignore")
        program = self.seen(first)["c"]
        self.asks_this_lsof(
            second,
            f'      {LSOF} "$@" | grep -v -x p{second}\n'
            f"      echo p{second}\n"
            "      exit 0",
        )

        result = self.train()

        self.assertEqual(result.returncode, 1, result.stdout)
        self.assertEqual(
            [line for line in result.stderr.splitlines() if "could not be stopped" in line],
            [
                f"The stage that an interrupted run left running could not be stopped (process {second} {program}). "
                "Stop it, then run the same command again."
            ],
        )
        self.assertEqual(
            result.stdout,
            f"Stopped a part of the stage that an interrupted run had left running (process {first} {program}).\n",
        )
        self.assertTrue(self.gone(first, 0))
        self.assertTrue(left.is_dir())
        self.assertEqual([call for call in self.calls() if call[:1] == ["build"]], [])

    def lsof_that_says_more(self) -> None:
        """The program is given an lsof whose answers about working
        directories are longer than 64 KB, as its list of all of them is on
        a Mac that runs more processes: lines that name no process follow
        the real answer."""
        more = self.folder / "more lines"
        more.write_text(("x" + "y" * 98 + "\n") * 700)
        answering = self.folder / "lsof that says more"
        answering.write_text(
            "#!/bin/sh\n"
            'case " $* " in\n'
            f'  *" -Fpcn "*|*" +D "*) {LSOF} "$@"; status=$?; /bin/cat {shlex.quote(str(more))}; exit $status ;;\n'
            "esac\n"
            f'exec {LSOF} "$@"\n'
        )
        answering.chmod(0o755)
        program = self.program.read_text()
        self.assertIn(f"{LSOF} ", program)
        self.program.write_text(program.replace(f"{LSOF} ", f"{shlex.quote(str(answering))} "))

    @unittest.skipUnless(ASKS_PROCESSES, "needs lsof and pgrep")
    def test_long_answer_is_read_where_the_shell_can_make_no_file_for_it(self):
        # An answer of 64 KB or more. Read from a here-string, bash would
        # write it to a temporary file first; read from a process
        # substitution, it would open it under /dev/fd. Where it can do
        # neither, the answer that came is read all the same: taken for
        # empty, it would leave the stage running beside the next build.
        cases = (
            ("no temporary file can be written", self.no_temporary_file(), "here-string"),
            ("nothing under /dev/fd can be opened", NO_DEV_FD, "process substitution"),
        )
        self.lsof_that_says_more()
        for name, profile, how in cases:
            with self.subTest(name=name):
                if not sandbox_starts(profile):
                    self.skipTest("no sandbox can be started here")
                # The sandbox does keep bash from reading an answer that way.
                self.assertEqual(self.lines_read_inside(profile, how), 0)
                self.log.unlink(missing_ok=True)
                self.inside = (str(SANDBOX), "-p", profile)
                self.started_in = Path("/")

                # Found by lsof's list of every working directory.
                left = self.left_folder()
                stage, _ = self.stage_out_of_reach(left, "removed")
                named = f"process {stage} {self.seen(stage)['c']}"

                result = self.train()

                self.assertEqual(result.returncode, 1, result.stdout)
                self.assertIn(
                    f"A process works in a folder that was in {left} and has been removed, or that cannot be "
                    f"read: {named}.",
                    result.stderr,
                )
                self.assertTrue(self.seen(stage))
                self.assertTrue(left.is_dir())
                self.assertEqual([call for call in self.calls() if call[:1] == ["build"]], [])
                self.end(stage)
                self.assertTrue(self.gone(stage))
                shutil.rmtree(left)

                # Found from the folder itself.
                left = self.left_folder()
                stage, note = self.stage_left_running(left)
                program = self.seen(stage)["c"]

                result = self.train()

                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn(
                    f"Stopped the stage that an interrupted run had left running (process {stage} {program}).",
                    result.stdout,
                )
                self.assertTrue(self.gone(stage))
                self.assertEqual(note.read_text(), "ended when asked")
                self.assertFalse(left.exists())
                self.assertEqual(len([call for call in self.calls() if call[:1] == ["build"]]), 1)

    @unittest.skipUnless(ASKS_PROCESSES, "needs lsof and pgrep")
    def test_stage_is_found_whatever_its_folder_is_called(self):
        # lsof prints names in a spelling of its own: a character outside
        # ASCII where no locale is set, and a backslash, a tab or a line
        # break everywhere. Looked for by name, such a folder is never found.
        for name in ("録音 メモ", "back\\slash", "tab\there", "line\nbreak"):
            for locale in ("C", "ja_JP.UTF-8"):
                with self.subTest(name=name, locale=locale):
                    self.store = self.folder / name / locale / "private"
                    left = self.left_folder()
                    stage, _ = self.stage_left_running(left)

                    result = self.train(LC_ALL=locale)

                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertTrue(self.gone(stage, 0))
                    self.assertIn(
                        f"Stopped the stage that an interrupted run had left running (process {stage} ",
                        result.stdout,
                    )
                    self.assertFalse(left.exists())

    @unittest.skipUnless(ASKS_PROCESSES, "needs lsof and pgrep")
    def test_stage_is_given_time_to_end_by_itself(self):
        left = self.left_folder()
        stage, note = self.stage_left_running(left, seconds=1.5)

        result = self.train()

        self.assertEqual(result.returncode, 0, result.stderr)
        # Killed at once, it would not have come to write its note.
        self.assertTrue(note.exists())
        self.assertIn(f"(process {stage} ", result.stdout)
        self.assertFalse(left.exists())

    @unittest.skipUnless(ASKS_PROCESSES, "needs lsof and pgrep")
    def test_stage_that_does_not_end_when_asked_is_killed(self):
        left = self.left_folder()
        stage, note = self.stage_left_running(left, asked="ignore")

        result = self.train()

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue(self.gone(stage, 0))
        self.assertFalse(note.exists())
        self.assertFalse(left.exists())
        self.assertIn(f"(process {stage} ", result.stdout)

    @unittest.skipUnless(ASKS_PROCESSES, "needs lsof and pgrep")
    def test_process_that_a_stage_starts_while_it_is_stopped_is_stopped_too(self):
        left = self.left_folder()
        stage, note = self.stage_left_running(left, asked="start another")

        result = self.train()

        # Ended by the test whatever the result is.
        another = int(note.read_text())
        self.addCleanup(self.end, another)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue(self.gone(another, 0))
        self.assertRegex(
            result.stdout,
            rf"Stopped the stage that an interrupted run had left running \(process {stage} \S+, {another} \S+\)\.",
        )
        self.assertFalse(left.exists())

    @unittest.skipUnless(ASKS_PROCESSES, "needs lsof and pgrep")
    def test_every_process_of_a_stage_is_named_and_stopped(self):
        # The first process has the system's first process above it; the one
        # below it counts because the first does. The first ends at once when
        # asked, and the second is still given its time.
        left = self.left_folder()
        stage, note = self.stage_left_running(left, seconds=1.5, asked="with one below")
        below = int(Path(f"{note} id").read_text())
        self.addCleanup(self.end, below)
        self.assertEqual(self.seen(below)["R"], str(stage))
        both = rf"\(process (?:{stage} \S+, {below} \S+|{below} \S+, {stage} \S+)\)\."

        result = self.train("--dry-run")

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertRegex(
            result.stdout, rf"A training first stops the stage that an interrupted run left running {both}\n"
        )
        self.assertTrue(self.seen(stage) and self.seen(below))

        result = self.train()

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertRegex(result.stdout, rf"Stopped the stage that an interrupted run had left running {both}\n")
        self.assertTrue(self.gone(stage, 0))
        self.assertTrue(self.gone(below, 0))
        self.assertEqual(note.read_text(), "ended when asked")
        # Killed as soon as the first had ended, it would not have written this.
        self.assertTrue(Path(f"{note} below").exists(), "the second process was not given its time")
        self.assertEqual(Path(f"{note} below").read_text(), "ended when asked")
        self.assertFalse(left.exists())

    @unittest.skipUnless(ASKS_PROCESSES, "needs lsof and pgrep")
    def test_stage_that_cannot_be_stopped_keeps_its_folder_and_stops_the_training(self):
        # Every time it is asked to end, the stage starts itself again.
        left = self.left_folder()
        stage, note = self.stage_left_running(left, asked="start again")

        result = self.train()

        last = int(note.read_text())
        self.addCleanup(self.end, last)
        self.assertEqual(result.returncode, 1)
        self.assertIn(
            f"The stage that an interrupted run left running could not be stopped (process {last} ", result.stderr
        )
        self.assertIn("Stop it, then run the same command again.", result.stderr)
        self.assertNotEqual(last, stage)
        self.assertTrue(self.seen(last))
        self.assertTrue(left.is_dir())
        self.assertNotIn("Removed the working folder", result.stdout)
        # What mww-train did end is named as well: the process the folder led
        # to at each of the five looks at which it asks.
        ended = self.stopped_part(result)
        self.assertEqual(len(ended), 5, result.stdout)
        self.assertEqual(ended[0], stage)
        self.assertNotIn(last, ended)
        self.assertEqual([process for process in ended if self.seen(process)], [])
        self.assertEqual([call for call in self.calls() if call[:1] == ["build"]], [])

    @unittest.skipUnless(ASKS_PROCESSES, "needs lsof and pgrep")
    def test_stage_that_cannot_be_stopped_is_reported_with_one_that_runs_on_elsewhere(self):
        # Two processes of one stage. The first starts itself again every
        # time. The second leaves the folder when it is asked, and is missed
        # at one look, so that it gets no harder signal. The folder leads to
        # the first to the end, and never again to the second: both are named.
        left = self.left_folder()
        elsewhere = self.folder / "elsewhere"
        elsewhere.mkdir()
        first, note = self.stage_left_running(left, asked="start again")
        staying, _ = self.stage_left_running(left, asked="leave the folder", elsewhere=elsewhere)
        program = self.seen(staying)["c"]
        self.lsof_that_misses_once(staying)

        result = self.train()

        last = int(note.read_text())
        self.assertEqual(result.returncode, 1)
        self.assertIn(
            f"The stage that an interrupted run left running could not be stopped (process {last} {program}, "
            f"{staying} {program}). Stop it, then run the same command again.",
            result.stderr,
        )
        self.assertNotIn("Stopped the stage", result.stdout)
        # Named as stopped: what ended, and neither of the two that run.
        ended = self.stopped_part(result)
        self.assertEqual(len(ended), 5, result.stdout)
        self.assertEqual(ended[0], first)
        self.assertNotIn(last, ended)
        self.assertNotIn(staying, ended)
        self.assertEqual([process for process in ended if self.seen(process)], [])
        self.assertNotIn("Asked to end and still running", result.stderr)
        self.assertTrue(self.seen(last))
        self.assertTrue(self.seen(staying))
        self.assertTrue(left.is_dir())
        self.assertEqual([call for call in self.calls() if call[:1] == ["build"]], [])

    @unittest.skipUnless(ASKS_PROCESSES, "needs lsof and pgrep")
    def test_what_ended_when_it_was_asked_is_not_said_to_be_unstoppable(self):
        # Two processes of one stage: the first ends when it is asked, the
        # second does not listen. A process that the harder signal does not
        # end hangs in the kernel; here lsof goes on naming the second after
        # it was killed. The first has ended: it is not named with the
        # second, and is named as stopped.
        left = self.left_folder()
        ending, _ = self.stage_left_running(left)
        ignoring, _ = self.stage_left_running(left, asked="ignore")
        program = self.seen(ending)["c"]
        self.asks_this_lsof(
            ignoring,
            f'      {LSOF} "$@" | grep -v -x p{ignoring}\n'
            f"      echo p{ignoring}\n"
            "      exit 0",
        )

        result = self.train()

        self.assertEqual(result.returncode, 1, result.stdout)
        self.assertIn(
            f"The stage that an interrupted run left running could not be stopped (process {ignoring} {program}). "
            "Stop it, then run the same command again.",
            result.stderr,
        )
        self.assertEqual(
            result.stdout,
            f"Stopped a part of the stage that an interrupted run had left running (process {ending} {program}).\n",
        )
        self.assertTrue(self.gone(ending, 0))
        self.assertTrue(left.is_dir())
        self.assertEqual([call for call in self.calls() if call[:1] == ["build"]], [])

    @unittest.skipUnless(ASKS_PROCESSES, "needs lsof and pgrep")
    def test_what_could_not_be_stopped_is_named_from_the_answer_that_said_so(self):
        # The harder signal has not ended the process within five seconds, and
        # it is gone a moment later: lsof names it at the eleven questions up
        # to the one that decides, and at none after that. The line names it
        # all the same. Built from a new question it would name no process.
        left = self.left_folder()
        ignoring, _ = self.stage_left_running(left, asked="ignore")
        program = self.seen(ignoring)["c"]
        counted = self.folder / "questions since it was killed"
        self.asks_this_lsof(
            ignoring,
            f'      if {LSOF} "$@" | grep -q -x p{ignoring}; then exec {LSOF} "$@"; fi\n'
            f"      echo asked >> {shlex.quote(str(counted))}\n"
            f'      {LSOF} "$@"\n'
            f'      if [ "$(wc -l < {shlex.quote(str(counted))})" -le 11 ]; then echo p{ignoring}; fi\n'
            "      exit 0",
        )

        result = self.train()

        self.assertEqual(result.returncode, 1, result.stdout)
        self.assertEqual(
            [line for line in result.stderr.splitlines() if "could not be stopped" in line],
            [
                f"The stage that an interrupted run left running could not be stopped (process {ignoring} "
                f"{program}). Stop it, then run the same command again."
            ],
        )
        self.assertNotIn("Stopped", result.stdout)
        # Eleven questions follow the harder signal; at the first of them the
        # process may still be there, and the real answer is given.
        self.assertIn(len(counted.read_text().splitlines()), (10, 11))
        self.assertTrue(left.is_dir())
        self.assertEqual([call for call in self.calls() if call[:1] == ["build"]], [])

    @unittest.skipUnless(ASKS_PROCESSES, "needs lsof and pgrep")
    def test_process_that_is_asked_at_two_looks_is_called_stopped_once(self):
        # The stage does not listen and stays in the folder, and lsof leaves
        # it out of one answer. It gets no harder signal at that look, the
        # folder leads to it again at the next, and it is asked a second
        # time. It is one process all the same.
        left = self.left_folder()
        stage, _ = self.stage_left_running(left, asked="ignore")
        program = self.seen(stage)["c"]
        missed = self.lsof_that_misses_once(stage)

        result = self.train()

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.asked_by_id(missed.read_text(), "-Fp", stage), 1)
        self.assertEqual(
            [line for line in result.stdout.splitlines() if line.startswith("Stopped the stage")],
            [f"Stopped the stage that an interrupted run had left running (process {stage} {program})."],
        )
        self.assertTrue(self.gone(stage, 0))
        self.assertFalse(left.exists())

    @unittest.skipUnless(ASKS_PROCESSES, "needs lsof and pgrep")
    def test_process_that_is_asked_at_every_look_is_named_once_where_it_could_not_be_stopped(self):
        # The stage does not listen and stays in the folder, and lsof leaves
        # it out of every answer about its id. So it gets no harder signal,
        # and the folder leads to it at each look: at the five where it is
        # asked to end, and at the last, where nothing is asked any more. It
        # is one process all the same.
        left = self.left_folder()
        stage, _ = self.stage_left_running(left, asked="ignore")
        program = self.seen(stage)["c"]
        asked = self.lsof_that_leaves_out(stage)

        result = self.train()

        self.assertEqual(result.returncode, 1, result.stdout)
        self.assertEqual(
            [line for line in result.stderr.splitlines() if "could not be stopped" in line],
            [
                f"The stage that an interrupted run left running could not be stopped (process {stage} "
                f"{program}). Stop it, then run the same command again."
            ],
        )
        self.assertNotIn("Stopped", result.stdout)
        # One question about its id at each of the five looks, and none after
        # the last: what the folder leads to then needs no second answer.
        self.assertEqual(self.asked_by_id(asked.read_text(), "-Fp", stage), 5)
        self.assertTrue(self.seen(stage))
        self.assertTrue(left.is_dir())
        self.assertEqual([call for call in self.calls() if call[:1] == ["build"]], [])

    @unittest.skipUnless(ASKS_PROCESSES, "needs lsof and pgrep")
    def test_script_that_runs_the_training_is_not_taken_for_the_stage(self):
        # It stands in the folder that was left, has no terminal and has lost
        # the program that started it, as a stage has. But what started this
        # program is nothing that a Nix left behind.
        left = self.left_folder()
        note, said = self.folder / "note of the script", self.folder / "what the training said"
        started = subprocess.run(
            [
                sys.executable, "-c", LEAVE, str(left), "none",
                sys.executable, "-c", CALLER, str(note), str(said), str(self.folder),
                *self.inside, str(self.program),
                "--stage-arguments", str(self.arguments), "--private-store", str(self.store), "--out", str(self.out),
            ],
            capture_output=True, text=True, check=True, env=self.environment,
        )
        script = int(started.stdout)
        self.addCleanup(self.end_with_what_it_started, script)
        program = self.seen(script)["c"]
        until = time.monotonic() + 60
        while not note.exists() and self.seen(script) and time.monotonic() < until:
            time.sleep(0.1)

        told = said.read_text() if said.exists() else "(the script did not come to note anything)"
        self.assertTrue(note.exists(), told)
        self.assertTrue(told.startswith("status 0\n"), told)
        self.assertNotIn("Stopped the stage", told)
        # It is told that the folder went from under it.
        self.assertIn(
            f"Not stopped, because it has a terminal or is what runs this command: process {script} {program}. "
            f"It works in {left} too.\n"
            f"Removed the working folder an interrupted stage left behind: {left}",
            told,
        )

    @unittest.skipUnless(ASKS_PROCESSES, "needs lsof and pgrep")
    def test_process_with_a_terminal_in_the_folder_is_left_alone(self):
        # A shell that was left standing in the folder, with nothing above it
        # either. Nix gives a stage no terminal.
        left = self.left_folder()
        terminal, line = os.openpty()
        self.addCleanup(os.close, terminal)
        self.addCleanup(os.close, line)
        standing, _ = self.stage_left_running(left, terminal=line)
        self.assertIn(b"up", os.read(terminal, 100))
        self.assertFalse(self.without_terminal(standing))
        named = f"process {standing} {self.seen(standing)['c']}"

        result = self.train("--dry-run")

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn(
            f"A training does not stop what has a terminal, or runs this command, there ({named}).\n"
            f"A training first removes the working folder an interrupted stage left behind: {left}\n",
            result.stdout,
        )
        self.assertNotIn("A training first stops", result.stdout)
        self.assertNotIn("a program that is still running started", result.stdout)

        result = self.train()

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertNotIn("Stopped the stage", result.stdout)
        self.assertNotIn("the program that started it is still running", result.stdout)
        # The user is told what goes on working where the folder was.
        self.assertIn(
            f"Not stopped, because it has a terminal or is what runs this command: {named}. "
            f"It works in {left} too.\n"
            f"Removed the working folder an interrupted stage left behind: {left}\n",
            result.stdout,
        )
        self.assertTrue(self.seen(standing))
        self.assertFalse(left.exists())

    @unittest.skipUnless(ASKS_PROCESSES, "needs lsof and pgrep")
    def test_process_that_ended_since_the_folder_was_gone_through_is_not_said_to_have_a_terminal(self):
        # pgrep lists the processes without a terminal. One that ended after
        # the folder was gone through is missing from that list as one with a
        # terminal is, so what is missing is asked about once more, by its
        # id. Here lsof answers that question as if the process had ended;
        # it is a process with a terminal, which the real lsof still shows.
        left = self.left_folder()
        terminal, line = os.openpty()
        self.addCleanup(os.close, terminal)
        self.addCleanup(os.close, line)
        standing, _ = self.stage_left_running(left, terminal=line)
        self.assertIn(b"up", os.read(terminal, 100))
        asked = self.folder / "asked by id"
        self.asks_this_lsof(
            standing, f'      echo "$*" >> {shlex.quote(str(asked))}\n      {self.SHOWS_THE_PROGRAM}\n      exit 1'
        )

        result = self.train("--dry-run")

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.asked_by_id(asked.read_text(), "-Fp", standing), 1)
        self.assertNotIn("has a terminal", result.stdout)
        self.assertIn(
            f"A training first removes the working folder an interrupted stage left behind: {left}\n", result.stdout
        )

        result = self.train()

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertNotIn("Not stopped", result.stdout)
        self.assertIn(f"Removed the working folder an interrupted stage left behind: {left}\n", result.stdout)
        self.assertTrue(self.seen(standing))

    @unittest.skipUnless(ASKS_PROCESSES, "needs lsof and pgrep")
    def test_process_that_a_running_program_started_is_left_alone(self):
        # A script that saves what the stage had written. The program that
        # started it is still running (here, this test), so it is nothing
        # that a Nix left behind.
        left = self.left_folder()
        note = self.folder / "note"
        saving = subprocess.Popen(
            [sys.executable, "-c", STAGE, str(note), "0", "end"],
            cwd=left,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
        self.addCleanup(saving.wait)
        self.addCleanup(saving.kill)
        self.addCleanup(saving.stdout.close)
        self.assertEqual(saving.stdout.readline(), b"up\n")
        self.assertTrue(self.without_terminal(saving.pid))

        named = f"(process {saving.pid} {self.seen(saving.pid)['c']})"

        result = self.train("--dry-run")

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn(
            f"A training does not stop what a program that is still running started there {named}.\n"
            f"A training first removes the working folder an interrupted stage left behind: {left}\n",
            result.stdout,
        )
        self.assertNotIn("A training first stops", result.stdout)
        self.assertNotIn("has a terminal", result.stdout)

        result = self.train()

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertNotIn("Stopped the stage", result.stdout)
        self.assertNotIn("has a terminal", result.stdout)
        # The user is told what goes on working where the folder was.
        self.assertIn(
            f"Not stopped, because the program that started it is still running: process {saving.pid} "
            f"{self.seen(saving.pid)['c']}. It works in {left} too.\n"
            f"Removed the working folder an interrupted stage left behind: {left}\n",
            result.stdout,
        )
        self.assertIsNone(saving.poll())
        self.assertFalse(note.exists())

    @unittest.skipUnless(ASKS_PROCESSES, "needs lsof and pgrep")
    def test_process_in_a_folder_that_the_builds_only_link_to_is_left_alone(self):
        # Nix makes its working folders itself. A link of that name leads to
        # a folder that is somebody else's, and so is what runs there.
        outside = self.folder / "outside"
        outside.mkdir()
        finished = subprocess.Popen([sys.executable, "-c", "pass"])
        finished.wait()
        link = self.builds_folder() / f"nix-{finished.pid}-1234"
        link.symlink_to(outside)
        standing, note = self.stage_left_running(outside)
        (self.store / "store").mkdir()
        (self.store / "log").mkdir()

        for result in (self.train("--dry-run"), self.train(), self.delete(self.store, "--dry-run")):
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertNotIn("stage that an interrupted run", result.stdout)
            self.assertTrue(self.seen(standing))
            self.assertTrue(link.is_symlink())

        result = self.delete(self.store)

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertNotIn("Stopped the stage", result.stdout)
        self.assertTrue(self.seen(standing))
        self.assertFalse(note.exists())
        self.assertTrue(outside.is_dir())

    @unittest.skipUnless(ASKS_PROCESSES, "needs lsof and pgrep")
    def test_run_from_inside_the_folder_that_was_left_is_refused(self):
        for inside in (".", "build"):
            with self.subTest(inside=inside):
                self.log.unlink(missing_ok=True)
                left = self.left_folder()
                (left / inside).mkdir(exist_ok=True)

                result = self.run_program(
                    "--stage-arguments", str(self.arguments),
                    "--private-store", str(self.store), "--out", str(self.out),
                    cwd=left / inside,
                )

                self.assertEqual(result.returncode, 1)
                self.assertIn(f"This command is run from inside {left}", result.stderr)
                self.assertTrue(left.is_dir())
                self.assertEqual([call for call in self.calls() if call[:1] == ["build"]], [])

                # A dry run says what the training does from here, and does
                # not take itself for the stage.
                result = self.run_program(
                    "--stage-arguments", str(self.arguments),
                    "--private-store", str(self.store), "--dry-run",
                    cwd=left / inside,
                )

                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn(
                    f"Run from this folder, a training would stop: the command is run from inside {left}, "
                    "the working folder an interrupted stage left behind.\n",
                    result.stdout,
                )
                self.assertNotIn("A training first", result.stdout)
                self.assertTrue(left.is_dir())

                # For the next way. Left in place, this folder would be
                # removed there, or named by the dry run, depending on which
                # of the two names sorts first.
                shutil.rmtree(left)

    # ── Deleting the store ───────────────────────────────────────────────────

    def delete(self, store: Path | str, *arguments: str, **environment: str) -> subprocess.CompletedProcess:
        # A string reaches the program as it is written, with a slash at its
        # end if it has one.
        return self.run_program("--private-store", str(store), "--delete-private-store", *arguments, **environment)

    def tree(self, folder: Path) -> list[str]:
        return sorted(str(path.relative_to(folder)) for path in folder.rglob("*"))

    def test_delete_removes_the_store_and_needs_no_training(self):
        self.store.mkdir()
        self.private_store(self.store)

        result = self.delete(self.store)

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertFalse(self.store.exists())
        self.assertIn(f"Deleted {self.store}", result.stdout)
        self.assertEqual(self.calls(), [])

    def test_delete_keeps_what_is_not_the_store(self):
        self.store.mkdir()
        self.private_store(self.store, "recordings/original.wav", "notes.txt")

        result = self.delete(self.store)

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(sorted(path.name for path in self.store.iterdir()), ["notes.txt", "recordings"])
        self.assertTrue((self.store / "recordings" / "original.wav").is_file())
        self.assertIn("which were kept", result.stdout)
        self.assertIn("notes.txt", result.stdout)

    def test_delete_through_a_link_empties_the_folder_it_leads_to(self):
        real = self.folder / "real store"
        real.mkdir()
        self.private_store(real)
        link = self.folder / "link"
        link.symlink_to(real)

        # "link/." names the folder for the system, and still the link for
        # whoever wrote it.
        for given in (str(link), f"{link}/", f"{link}//", f"{link}/.", f"{link}/./"):
            with self.subTest(given=given):
                if not (real / "store").exists():
                    self.private_store(real)

                result = self.delete(given)

                self.assertEqual(result.returncode, 0, result.stderr)
                # The folder stays, empty. Without it the link would lead
                # nowhere and stop the next training at this name.
                self.assertEqual(list(real.iterdir()), [])
                self.assertTrue(link.is_symlink())
                self.assertIn(f"Deleted the store in {real}.", result.stdout)
                self.assertIn(f"{link} is a link to that folder. The link and the folder were kept", result.stdout)

    def test_store_deleted_through_a_link_can_be_used_again(self):
        real = self.folder / "real store"
        real.mkdir()
        self.private_store(real)
        link = self.folder / "link"
        link.symlink_to(real)
        self.delete(link)
        self.store = link

        result = self.train()

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.store_folder(self.build_call()), real)

    def test_delete_says_so_when_the_link_leads_nowhere(self):
        link = self.folder / "link"
        link.symlink_to(self.folder / "volume that is not mounted")

        for given in (str(link), f"{link}/"):
            with self.subTest(given=given):
                result = self.delete(given)

                self.assertEqual(result.returncode, 1)
                self.assertIn("Nothing was deleted", result.stderr)
                self.assertTrue(link.is_symlink())

    def test_dry_run_of_a_deletion_says_what_would_go_and_deletes_nothing(self):
        self.store.mkdir()
        self.private_store(self.store, "recordings/original.wav", "notes.txt")
        before = self.tree(self.store)

        for arguments in (["--dry-run"], ["--dry-run", "--stage-arguments", str(self.arguments)]):
            with self.subTest(arguments=arguments):
                result = self.delete(self.store, *arguments)

                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn("nothing was deleted", result.stdout)
                listed = result.stdout.splitlines()
                for line in ("  store/", "  state/", "  log/", "  notes.txt", "  recordings"):
                    self.assertIn(line, listed)
                self.assertEqual(self.tree(self.store), before)
        self.assertEqual(self.calls(), [])

    def test_dry_run_of_a_deletion_still_refuses_a_folder_that_is_not_a_store(self):
        self.store.mkdir()
        (self.store / "documents.txt").write_text("mine")

        result = self.delete(self.store, "--dry-run")

        self.assertEqual(result.returncode, 1)
        self.assertIn("does not look like a private store", result.stderr)

    def test_interrupted_deletion_is_finished_by_the_next_call(self):
        # As a deletion leaves the folder when it is stopped after its first
        # part: store/ is gone, and without the note the rest would no longer
        # look like a store and would stay.
        self.store.mkdir()
        self.private_store(self.store, "notes.txt", parts=("state", "log"))
        (self.store / ".mww-train-deleting").write_text("")

        result = self.delete(self.store)

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual([path.name for path in self.store.iterdir()], ["notes.txt"])
        self.assertNotIn(".mww-train-deleting", result.stdout)

    def test_deletion_that_stops_part_of_the_way_leaves_the_note_and_is_finished(self):
        self.store.mkdir()
        self.private_store(self.store, "notes.txt")
        failing = self.folder / "tools" / "chmod"
        failing.write_text("#!/bin/sh\nexit 1\n")
        failing.chmod(0o755)

        result = self.delete(self.store)

        self.assertNotEqual(result.returncode, 0)
        self.assertTrue((self.store / ".mww-train-deleting").exists())
        self.assertTrue((self.store / "store").is_dir())

        failing.unlink()
        result = self.delete(self.store)

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual([path.name for path in self.store.iterdir()], ["notes.txt"])

    def test_training_stops_at_a_store_whose_deletion_was_not_finished(self):
        # Nix goes by its records: it would list the stages as built and
        # train on what the deletion left of them.
        self.store.mkdir()
        self.private_store(self.store, parts=("state", "log"))
        (self.store / ".mww-train-deleting").write_text("")
        before = self.tree(self.store)

        for arguments in ((), ("--dry-run",)):
            with self.subTest(arguments=arguments):
                result = self.train(*arguments)

                self.assertEqual(result.returncode, 1)
                self.assertIn("a deletion of it was interrupted", result.stderr)
                self.assertIn("--delete-private-store", result.stderr)
        self.assertEqual(self.calls(), [])
        self.assertEqual(self.tree(self.store), before)

        self.assertEqual(self.delete(self.store).returncode, 0)
        result = self.train()

        self.assertEqual(result.returncode, 0, result.stderr)

    @unittest.skipUnless(ASKS_PROCESSES, "needs lsof and pgrep")
    def test_delete_is_refused_while_a_nix_process_uses_the_store(self):
        # A stage that is being built would write the folder back.
        self.store.mkdir()
        self.private_store(self.store)
        running = self.running_nix()
        users = self.store / "state" / "temproots"
        users.mkdir()
        (users / str(running.pid)).write_text("")
        # Left by a Nix that is gone; the number now belongs to another program.
        (users / str(os.getpid())).write_text("")
        before = self.tree(self.store)

        for arguments in ((), ("--dry-run",)):
            with self.subTest(arguments=arguments):
                result = self.delete(self.store, *arguments)

                self.assertEqual(result.returncode, 1)
                self.assertIn(f"A Nix process ({running.pid}) is using the store in {self.store}", result.stderr)
                self.assertIn("Nothing was deleted", result.stderr)
                self.assertEqual(self.tree(self.store), before)

        running.kill()
        running.wait()
        result = self.delete(self.store)

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertFalse(self.store.exists())

    @unittest.skipUnless(ASKS_PROCESSES, "needs lsof and pgrep")
    def test_delete_stops_the_stage_that_outlived_its_nix(self):
        self.store.mkdir()
        self.private_store(self.store)
        left = self.left_folder()
        stage, note = self.stage_left_running(left)
        named = f"(process {stage} {self.seen(stage)['c']})"

        result = self.delete(self.store, "--dry-run")

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn(f"It first stops the stage that an interrupted run left running {named}.", result.stdout)
        self.assertTrue(self.seen(stage))
        self.assertFalse(note.exists())
        self.assertTrue(left.is_dir())

        result = self.delete(self.store)

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue(self.gone(stage, 0))
        self.assertEqual(note.read_text(), "ended when asked")
        self.assertIn(f"Stopped the stage that an interrupted run had left running {named}.", result.stdout)
        self.assertFalse(self.store.exists())

    @unittest.skipUnless(ASKS_PROCESSES, "needs lsof and pgrep")
    def test_delete_leaves_alone_what_a_running_program_started_and_says_so(self):
        # As a training does: test_process_that_a_running_program_started_is_left_alone.
        self.store.mkdir()
        self.private_store(self.store)
        left = self.left_folder()
        note = self.folder / "note"
        saving = subprocess.Popen(
            [sys.executable, "-c", STAGE, str(note), "0", "end"],
            cwd=left,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
        self.addCleanup(saving.wait)
        self.addCleanup(saving.kill)
        self.addCleanup(saving.stdout.close)
        self.assertEqual(saving.stdout.readline(), b"up\n")
        named = f"process {saving.pid} {self.seen(saving.pid)['c']}"

        result = self.delete(self.store, "--dry-run")

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn(
            f"It does not stop what a program that is still running started in {left} ({named}).\n", result.stdout
        )
        self.assertNotIn("It first stops the stage", result.stdout)
        self.assertNotIn("has a terminal", result.stdout)
        self.assertTrue(left.is_dir())

        result = self.delete(self.store)

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertNotIn("Stopped the stage", result.stdout)
        self.assertNotIn("has a terminal", result.stdout)
        self.assertIn(
            f"Not stopped, because the program that started it is still running: {named}. It works in {left} too.\n",
            result.stdout,
        )
        self.assertIsNone(saving.poll())
        self.assertFalse(note.exists())
        self.assertFalse(self.store.exists())

    @unittest.skipUnless(ASKS_PROCESSES, "needs lsof and pgrep")
    def test_delete_names_a_process_with_a_terminal_and_leaves_it_alone(self):
        # As a training does: test_process_with_a_terminal_in_the_folder_is_left_alone.
        self.store.mkdir()
        self.private_store(self.store)
        left = self.left_folder()
        terminal, line = os.openpty()
        self.addCleanup(os.close, terminal)
        self.addCleanup(os.close, line)
        standing, note = self.stage_left_running(left, terminal=line)
        self.assertIn(b"up", os.read(terminal, 100))
        named = f"process {standing} {self.seen(standing)['c']}"

        result = self.delete(self.store, "--dry-run")

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn(
            f"It does not stop what has a terminal, or runs this command, in {left} ({named}).\n", result.stdout
        )
        self.assertNotIn("It first stops the stage", result.stdout)
        self.assertNotIn("a program that is still running started", result.stdout)

        result = self.delete(self.store)

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertNotIn("Stopped the stage", result.stdout)
        self.assertNotIn("the program that started it is still running", result.stdout)
        self.assertIn(
            f"Not stopped, because it has a terminal or is what runs this command: {named}. "
            f"It works in {left} too.\n",
            result.stdout,
        )
        self.assertTrue(self.seen(standing))
        self.assertFalse(note.exists())
        self.assertFalse(self.store.exists())

    @unittest.skipUnless(ASKS_PROCESSES, "needs lsof and pgrep")
    def test_delete_names_a_process_with_a_terminal_in_a_folder_out_of_reach(self):
        # As a training does: test_shell_in_a_folder_out_of_reach_is_left_alone_and_named.
        self.store.mkdir()
        self.private_store(self.store)
        left = self.left_folder()
        terminal, line = os.openpty()
        self.addCleanup(os.close, terminal)
        self.addCleanup(os.close, line)
        standing, _ = self.stage_out_of_reach(left, "removed", terminal=line)
        self.assertIn(b"up", os.read(terminal, 100))
        named = f"process {standing} {self.seen(standing)['c']}"

        result = self.delete(self.store, "--dry-run")

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn(
            f"It does not stop what has a terminal, or runs this command, in {left} ({named}).\n", result.stdout
        )
        self.assertNotIn("would stop with an error", result.stdout)

        result = self.delete(self.store)

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn(
            f"Not stopped, because it has a terminal or is what runs this command: {named}. "
            f"It works in {left} too.\n",
            result.stdout,
        )
        self.assertTrue(self.seen(standing))
        self.assertFalse(self.store.exists())

    @unittest.skipUnless(ASKS_PROCESSES, "needs lsof and pgrep")
    def test_delete_stops_a_stage_that_runs_on_elsewhere_when_asked(self):
        # As a training does. Deleted beside it, the store would be written
        # into again.
        self.store.mkdir()
        self.private_store(self.store)
        left = self.left_folder()
        elsewhere = self.folder / "elsewhere"
        elsewhere.mkdir()
        stage, note = self.stage_left_running(left, asked="leave the folder", elsewhere=elsewhere)
        named = f"process {stage} {self.seen(stage)['c']}"

        result = self.delete(self.store)

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn(f"Stopped the stage that an interrupted run had left running ({named}).\n", result.stdout)
        self.assertEqual(note.read_text(), "went on")
        self.assertTrue(self.gone(stage, 0))
        self.assertFalse(self.store.exists())

    @unittest.skipUnless(ASKS_PROCESSES, "needs lsof and pgrep")
    def test_delete_stops_at_a_process_that_was_asked_to_end_and_still_runs(self):
        # As a training does:
        # test_process_that_was_not_seen_at_every_look_is_not_killed_and_not_called_stopped.
        self.store.mkdir()
        self.private_store(self.store)
        left = self.left_folder()
        elsewhere = self.folder / "elsewhere"
        elsewhere.mkdir()
        stage, note = self.stage_left_running(left, asked="leave the folder", elsewhere=elsewhere)
        named = f"process {stage} {self.seen(stage)['c']}"
        self.lsof_that_misses_once(stage)

        result = self.delete(self.store)

        self.assertEqual(result.returncode, 1, result.stdout)
        self.assertIn(f"Asked to end and still running: {named}.", result.stderr)
        self.assertNotIn("Stopped the stage", result.stdout)
        self.assertEqual(note.read_text(), "went on")
        self.assertTrue(self.seen(stage))
        for part in ("store", "state", "log"):
            self.assertEqual((self.store / part / "inside" / "file").read_text(), part)
        self.assertFalse((self.store / ".mww-train-deleting").exists())

    @unittest.skipUnless(ASKS_PROCESSES, "needs lsof and pgrep")
    def test_delete_stops_and_names_a_stage_before_it_stops_at_a_process_out_of_reach(self):
        # As a training does:
        # test_stage_is_stopped_and_named_before_the_training_stops_at_a_process_out_of_reach.
        self.store.mkdir()
        self.private_store(self.store)
        left = self.left_folder()
        apart, apart_note = self.stage_out_of_reach(left, "removed")
        stage, note = self.stage_left_running(left)
        saving, _ = self.started_by_a_running_program(left)
        program = self.seen(stage)["c"]

        result = self.delete(self.store, "--dry-run")

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn(
            f"It first stops the stage that an interrupted run left running (process {stage} {program}).\n"
            f"The deletion would stop with an error at {left}: process {apart} {program} works in a folder there "
            "that has been removed, or that cannot be read. Stop that process first.\n",
            result.stdout,
        )
        self.assertNotIn("It does not stop what", result.stdout)
        self.assertTrue(self.seen(stage))

        result = self.delete(self.store)

        self.assertEqual(result.returncode, 1, result.stdout)
        self.assertIn(
            f"Stopped the stage that an interrupted run had left running (process {stage} {program}).\n",
            result.stdout,
        )
        self.assertIn(
            f"A process works in a folder that was in {left} and has been removed, or that cannot be read: "
            f"process {apart} {program}. mww-train stops only what it finds from the folder itself",
            result.stderr,
        )
        self.assertNotIn("Not stopped", result.stdout)
        self.assertTrue(self.gone(stage, 0))
        self.assertEqual(note.read_text(), "ended when asked")
        self.assertTrue(self.seen(apart))
        self.assertFalse(apart_note.exists())
        for part in ("store", "state", "log"):
            self.assertEqual((self.store / part / "inside" / "file").read_text(), part)
        self.assertFalse((self.store / ".mww-train-deleting").exists())

        self.end(apart)
        self.assertTrue(self.gone(apart))

        result = self.delete(self.store)

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn(
            f"Not stopped, because the program that started it is still running: process {saving.pid} {program}. "
            f"It works in {left} too.\n",
            result.stdout,
        )
        self.assertIsNone(saving.poll())
        self.assertFalse(self.store.exists())

    def test_delete_run_from_inside_a_folder_that_was_left_is_refused(self):
        self.store.mkdir()
        self.private_store(self.store)
        left = self.left_folder()
        before = self.tree(self.store)

        # A dry run says what the deletion does from here.
        result = self.run_program(
            "--private-store", str(self.store), "--delete-private-store", "--dry-run", cwd=left
        )

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn(
            f"Run from this folder, the deletion would stop: the command is run from inside {left}, "
            "the working folder an interrupted stage left behind.\n",
            result.stdout,
        )
        self.assertNotIn("It first stops the stage", result.stdout)

        result = self.run_program("--private-store", str(self.store), "--delete-private-store", cwd=left)

        self.assertEqual(result.returncode, 1)
        self.assertIn(f"This command is run from inside {left}", result.stderr)
        self.assertEqual(self.tree(self.store), before)

    @unittest.skipUnless(ASKS_PROCESSES, "needs lsof and pgrep")
    def test_delete_stops_where_it_cannot_see_the_stage_that_was_left(self):
        # No Nix has left its name in state/temproots, so the stage in the
        # folder that was left is the first thing the deletion asks about.
        hidden = "(version 1)(allow default)(deny process-info-listpids)"
        if not sandbox_starts(hidden):
            self.skipTest("no sandbox can be started here")
        self.store.mkdir()
        self.private_store(self.store)
        left = self.left_folder()
        stage, _ = self.stage_left_running(left)
        before = self.tree(self.store)
        self.inside = (str(SANDBOX), "-p", hidden)

        for arguments in (("--dry-run",), ()):
            with self.subTest(arguments=arguments):
                result = self.delete(self.store, *arguments)

                self.assertEqual(result.returncode, 1)
                self.assertIn("mww-train cannot see which processes run on this Mac", result.stderr)
                self.assertEqual(self.tree(self.store), before)
                self.assertTrue(self.seen(stage))

    @unittest.skipUnless(ASKS_PROCESSES, "needs lsof and pgrep")
    def test_delete_stops_at_a_stage_that_the_folder_does_not_lead_to(self):
        # Deleted beside it, the store would be written into again.
        for how in ("removed", "0o000"):
            with self.subTest(how=how):
                self.store = self.folder / how / "private"
                self.store.mkdir(parents=True)
                self.private_store(self.store)
                left = self.left_folder()
                stage, note = self.stage_out_of_reach(left, how)
                named = f"process {stage} {self.seen(stage)['c']}"

                result = self.delete(self.store, "--dry-run")

                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn(
                    f"The deletion would stop with an error at {left}: {named} works in a folder there that has "
                    "been removed, or that cannot be read. Stop that process first.\n",
                    result.stdout,
                )

                result = self.delete(self.store)

                self.assertEqual(result.returncode, 1)
                self.assertIn(
                    f"A process works in a folder that was in {left} and has been removed, or that cannot be "
                    f"read: {named}.",
                    result.stderr,
                )
                self.assertTrue(self.seen(stage))
                self.assertFalse(note.exists())
                for part in ("store", "state", "log"):
                    self.assertEqual((self.store / part / "inside" / "file").read_text(), part)
                self.assertFalse((self.store / ".mww-train-deleting").exists())

                self.end(stage)
                self.assertTrue(self.gone(stage))

                result = self.delete(self.store)

                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertFalse(self.store.exists())

    @unittest.skipUnless(ASKS_PROCESSES, "needs lsof and pgrep")
    def test_delete_finds_the_stage_whatever_the_store_is_called(self):
        # Not found, the stage would go on writing after "Deleted".
        for name in ("録音 メモ", "back\\slash"):
            for locale in ("C", "ja_JP.UTF-8"):
                with self.subTest(name=name, locale=locale):
                    self.store = self.folder / name / locale / "private"
                    self.store.mkdir(parents=True)
                    self.private_store(self.store)
                    left = self.left_folder()
                    stage, _ = self.stage_left_running(left)

                    result = self.delete(self.store, "--dry-run", LC_ALL=locale)

                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertIn(
                        f"It first stops the stage that an interrupted run left running (process {stage} ",
                        result.stdout,
                    )

                    result = self.delete(self.store, LC_ALL=locale)

                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertTrue(self.gone(stage, 0))
                    self.assertIn(
                        f"Stopped the stage that an interrupted run had left running (process {stage} ",
                        result.stdout,
                    )
                    self.assertFalse(self.store.exists())

    def test_note_of_a_deletion_that_is_a_link_stops_the_deletion(self):
        # Written through the link, the note would empty the file it leads to.
        self.store.mkdir()
        self.private_store(self.store)
        outside = self.folder / "important.txt"
        outside.write_text("important")
        (self.store / ".mww-train-deleting").symlink_to(outside)
        before = self.tree(self.store)

        for arguments in ((), ("--dry-run",)):
            with self.subTest(arguments=arguments):
                result = self.delete(self.store, *arguments)

                self.assertEqual(result.returncode, 1)
                self.assertIn(f"{self.store}/.mww-train-deleting is a link", result.stderr)
                self.assertIn("Nothing was deleted", result.stderr)
                self.assertEqual(outside.read_text(), "important")
                self.assertEqual(self.tree(self.store), before)

        # Whatever has that name, a training does not go on in the store:
        # also a link that leads nowhere.
        for leads_to in ("a file", "nothing"):
            with self.subTest(leads_to=leads_to):
                if leads_to == "nothing":
                    outside.unlink()

                result = self.train()

                self.assertEqual(result.returncode, 1)
                self.assertIn("a deletion of it was interrupted", result.stderr)
        self.assertEqual(self.calls(), [])

    def test_delete_leaves_no_note_of_itself(self):
        self.store.mkdir()
        self.private_store(self.store, "notes.txt")

        self.delete(self.store)

        self.assertEqual([path.name for path in self.store.iterdir()], ["notes.txt"])

    def test_part_of_the_store_that_is_a_link_stops_the_deletion(self):
        elsewhere = self.folder / "elsewhere"
        elsewhere.mkdir()
        (elsewhere / "build.log").write_text("log")
        for part in ("store", "state", "log"):
            with self.subTest(part=part):
                store = self.folder / f"private with {part} as a link"
                store.mkdir()
                self.private_store(store, parts=tuple(name for name in ("store", "state", "log") if name != part))
                (store / part).symlink_to(elsewhere)
                before = self.tree(store)

                result = self.delete(store)

                self.assertEqual(result.returncode, 1)
                self.assertIn(f"{store}/{part} is a link", result.stderr)
                self.assertEqual(self.tree(store), before)
                self.assertTrue((elsewhere / "build.log").is_file())

    def test_delete_refuses_a_folder_that_is_not_a_store(self):
        # A store has store/ and state/; one of the two is not enough.
        for part in ("store", "state"):
            with self.subTest(part=part):
                folder = self.folder / f"folder with {part}"
                (folder / part).mkdir(parents=True)
                (folder / "documents.txt").write_text("mine")

                result = self.delete(folder)

                self.assertEqual(result.returncode, 1)
                self.assertIn("does not look like a private store", result.stderr)
                self.assertTrue((folder / "documents.txt").is_file())
                self.assertTrue((folder / part).is_dir())

    @unittest.skipIf(os.geteuid() == 0, "the administrator can enter every folder")
    def test_delete_of_a_store_that_cannot_be_entered_says_what_closes_it(self):
        # The shell's "cd: ...: Permission denied" would be all otherwise.
        self.store.mkdir()
        self.private_store(self.store)
        before = self.tree(self.store)
        self.addCleanup(self.open_again, self.store)

        # 055 keeps the owner out as 000 does, and lets everyone else in.
        for mode in (0o000, 0o055):
            self.store.chmod(mode)
            for arguments in ((), ("--dry-run",)):
                with self.subTest(mode=oct(mode), arguments=arguments):
                    result = self.delete(self.store, *arguments)

                    self.assertEqual(result.returncode, 1)
                    self.assertEqual(
                        result.stderr,
                        f"{self.store} cannot be entered: its mode does not allow it. Nothing was deleted. Set "
                        "its mode yourself (chmod 700), then run the same command again.\n",
                    )
                    self.assertEqual(stat.S_IMODE(self.store.stat().st_mode), mode)
        # The mode mww-train gives a store: it lets the owner in, and no one else.
        self.store.chmod(0o700)
        self.assertEqual(self.tree(self.store), before)

        # An access list entry closes a folder whose mode lets its owner in.
        if not self.kept_out_by_an_access_list(self.store) or os.access(self.store, os.X_OK):
            self.skipTest("no access list entry closes a folder here")

        result = self.delete(self.store)

        self.assertEqual(result.returncode, 1)
        self.assertEqual(
            result.stderr,
            f"{self.store} cannot be entered, although its mode allows it: something else keeps its owner out "
            "(an access list entry? ls -lde shows them). Nothing was deleted.\n",
        )
        subprocess.run(["/bin/chmod", "-N", str(self.store)], capture_output=True, check=True)
        self.assertEqual(self.tree(self.store), before)

    def test_delete_of_a_store_that_is_not_there_is_not_an_error(self):
        # Also where the folders above it are not there either, and below a
        # file: every folder the name leads through can be asked, and none
        # holds a store. A link that can be followed is asked as what it
        # leads to.
        (self.folder / "a file").write_text("a file")
        (self.folder / "a folder").mkdir()
        (self.folder / "link to a folder").symlink_to(self.folder / "a folder")
        (self.folder / "link to a file").symlink_to(self.folder / "a file")
        for store in (
            self.store,
            self.folder / "not" / "there" / "private",
            self.folder / "a file" / "private",
            "not there/private",
            self.folder / "link to a folder" / "private",
            self.folder / "link to a folder" / "not there" / "private",
            self.folder / "link to a file" / "private",
        ):
            with self.subTest(store=str(store)):
                result = self.delete(store)

                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(result.stdout, f"Nothing to delete: {store} does not exist.\n")
                self.assertEqual(result.stderr, "")

    @unittest.skipIf(os.geteuid() == 0, "the administrator can enter every folder")
    def test_delete_of_a_store_below_a_folder_that_cannot_be_entered_is_not_called_missing(self):
        # The store is there, whole, below a folder that is closed. Through
        # that folder nothing says so, and "Nothing to delete" with status 0
        # would be taken for "it is gone".
        above = self.folder / "above"
        self.store = above / "between" / "private"
        self.store.mkdir(parents=True)
        self.private_store(self.store)
        before = self.tree(above)
        self.addCleanup(self.open_again, above)

        # 055 keeps the owner out as 000 does, and lets everyone else in.
        for mode in (0o000, 0o055):
            above.chmod(mode)
            for arguments in ((), ("--dry-run",)):
                with self.subTest(mode=oct(mode), arguments=arguments):
                    result = self.delete(self.store, *arguments)

                    self.assertEqual(result.returncode, 1, result.stdout)
                    self.assertEqual(result.stdout, "")
                    self.assertEqual(
                        result.stderr,
                        f"{self.store}: the folder {above} cannot be entered (its mode does not allow it), so "
                        "mww-train cannot tell whether a store is there. Nothing was deleted.\n",
                    )
                    self.assertEqual(stat.S_IMODE(above.stat().st_mode), mode)
        above.chmod(0o755)
        self.assertEqual(self.tree(above), before)

    @unittest.skipIf(os.geteuid() == 0, "the administrator can enter every folder")
    def test_delete_of_a_store_below_a_link_that_cannot_be_followed_is_not_called_missing(self):
        # A link into a folder that is closed, with the store there, whole,
        # below what the link leads to; and a link that leads nowhere, as one
        # to a volume that is not mounted. Neither says whether a store is
        # below it, and the folder that holds the link says nothing of that.
        closed = self.folder / "closed"
        real = closed / "inner" / "private"
        real.mkdir(parents=True)
        self.private_store(real)
        before = self.tree(closed)
        self.addCleanup(self.open_again, closed)
        into = self.folder / "link into the closed folder"
        into.symlink_to(closed / "inner")
        nowhere = self.folder / "link that leads nowhere"
        nowhere.symlink_to(self.folder / "volume that is not mounted")
        to_the_store = self.folder / "link to the store"
        to_the_store.symlink_to(real)
        closed.chmod(0o000)
        cannot = (
            "is a link to a folder that is not there or cannot be reached (a volume that is not mounted? a folder "
            "that cannot be entered?)"
        )

        cases = (
            # The store's own name is such a link, with a slash at its end too.
            *(
                (store, f"{link} {cannot}. Nothing was deleted.\n")
                for link in (to_the_store, nowhere)
                for store in (link, f"{link}/")
            ),
            # The name leads through one.
            *(
                (
                    store,
                    f"{store}: {link} {cannot}, so mww-train cannot tell whether a store is there. Nothing was "
                    "deleted.\n",
                )
                for link, store in (
                    (into, into / "private"),
                    (nowhere, nowhere / "private"),
                    (nowhere, nowhere / "not there" / "private"),
                )
            ),
        )
        for store, said in cases:
            for arguments in ((), ("--dry-run",)):
                with self.subTest(store=str(store), arguments=arguments):
                    result = self.delete(store, *arguments)

                    self.assertEqual(result.returncode, 1, result.stdout)
                    self.assertEqual(result.stdout, "")
                    self.assertEqual(result.stderr, said)
        closed.chmod(0o755)
        self.assertEqual(self.tree(closed), before)

    @unittest.skipIf(os.geteuid() == 0, "the administrator can enter every folder")
    def test_delete_of_a_store_below_a_folder_that_an_access_list_closes_does_not_blame_its_mode(self):
        above = self.folder / "above"
        self.store = above / "private"
        self.store.mkdir(parents=True)
        self.private_store(self.store)
        before = self.tree(above)
        above.chmod(0o755)
        if not self.kept_out_by_an_access_list(above) or os.access(above, os.X_OK):
            self.skipTest("no access list entry closes a folder here")
        said = (
            f"{self.store}: the folder {above} cannot be entered, although its mode allows it: something else "
            "keeps its owner out (an access list entry? ls -lde shows them). So mww-train cannot tell whether a "
            "store is there. Nothing was deleted.\n"
        )

        result = self.delete(self.store)

        self.assertEqual(result.returncode, 1, result.stdout)
        self.assertEqual(result.stderr, said)

        # The folder's owner and mode are read without a process
        # substitution, which bash opens under /dev/fd: unread, the mode
        # would be blamed.
        if sandbox_starts(NO_DEV_FD):
            self.assertEqual(self.lines_read_inside(NO_DEV_FD, "process substitution"), 0)
            self.inside = (str(SANDBOX), "-p", NO_DEV_FD)

            result = self.delete(self.store)

            self.assertEqual(result.returncode, 1, result.stdout)
            self.assertEqual(result.stderr, said)
        subprocess.run(["/bin/chmod", "-N", str(above)], capture_output=True, check=True)
        self.assertEqual(self.tree(above), before)


# What the program asks about processes, it asks the same way inside the
# sandbox in which the guide trains with the network blocked. macOS does not
# start /bin/ps there; asked through ps, every one of these read as "no such
# process".
ABOUT_PROCESSES = {
    "test_working_folder_of_a_dead_build_is_removed",
    "test_working_folder_of_a_running_build_is_kept",
    "test_folder_whose_process_id_was_reused_by_another_program_is_removed",
    "test_stage_that_outlived_its_nix_is_stopped_before_its_folder_goes",
    "test_stage_is_given_time_to_end_by_itself",
    "test_stage_that_does_not_end_when_asked_is_killed",
    "test_process_with_a_terminal_in_the_folder_is_left_alone",
    "test_process_that_a_running_program_started_is_left_alone",
    "test_dry_run_says_what_a_training_would_clear_away_and_leaves_it",
    "test_stage_that_the_folder_does_not_lead_to_stops_the_training_and_is_named",
    "test_stage_that_the_folder_does_not_lead_to_is_named_whatever_the_locale_is",
    "test_delete_is_refused_while_a_nix_process_uses_the_store",
    "test_delete_stops_the_stage_that_outlived_its_nix",
}


@unittest.skipUnless(ASKS_PROCESSES, "needs lsof and pgrep")
class SandboxedTrainProgramTests(TrainProgramTests):
    inside = (str(SANDBOX), "-p", NO_NETWORK)

    def setUp(self):
        if not sandbox_starts(NO_NETWORK):
            self.skipTest("no sandbox can be started here")
        super().setUp()


for name in dir(TrainProgramTests):
    if name.startswith("test_") and name not in ABOUT_PROCESSES:
        setattr(SandboxedTrainProgramTests, name, None)
assert all(hasattr(TrainProgramTests, name) for name in ABOUT_PROCESSES)


if __name__ == "__main__":
    unittest.main()
