"""nix/features.py, the program mww-features.

FeaturesProgramTests runs it with a stand-in for `nix` and `nix-store`. The
stand-in keeps its own list of what is built, and writes down every call
together with the links that are in --roots at that moment, and every signal
that reaches it: one record, in the order of what happened. It writes a link
the way Nix does, and builds the chains it is asked for: it can fail at a
stage, wait at one, and end on a signal. So these tests cover what the
program does around Nix: which links exist before the build and where they
lead, what Nix is asked, what is printed, what is refused, and what a signal
does. Where a signal has to arrive at a moment that nobody can choose from
outside (while a command is being started, between two commands, or while
the program is dealing with another signal), a few lines are put in front
of the program, in the same Python, and send it from inside. They also
write down what the program sends each command that it started: a stand-in
that ends by its first signal cannot say that it was sent a second. What
the two steps of a link send their Nix does not pass through the program,
so for that the stand-in can take a moment to end (STAND_IN_ENDS_SLOWLY):
what reaches it in that moment is in its record too.

What only Nix can show is in FeaturesWithNixTests: that a link which is made
before its stage is built keeps the stage through a garbage collection, also
where the program and its Nix are both killed. Those tests run the `nix` on
PATH with a store of their own in a temporary folder, and stand-in stages
that take no time and are held, released and made to fail from outside.
Nothing is written to /nix/store, and only the temporary store is ever
collected, deleted from or asked for its roots: each such command names it
with --store, and the helper refuses any other address.

The tests with Nix are skipped where no nix is on PATH, and nowhere else. A
nix that cannot write a store in a temporary folder and a daemon that does
not come up are failures, which say what Nix said. So a run was complete when
its result line is "OK" and names no skipped test: "OK (skipped=N)" is a run
without Nix, which shows nothing of what only Nix can show.

Four things that surround a test run do not decide it: its locale, the
nix.conf of the machine and of the user, the name of its temporary folder,
and the way it is ended. Every program of a test is started in a locale that
the tests name, and what it writes is read as UTF-8, whatever the locale of
the run. The Nix of a test reads no nix.conf, neither the machine's nor the
user's, and the settings that the tests depend on are pinned on top of that;
it is given no binary cache, so it keeps no file about one below HOME. The
name of the temporary folder is never a part of a text that a shell reads.
Two characters in it are failures that name the character: below a double
quote Nix does not read back the derivations of its store, and below a colon
PATH cannot name the folder of the stand-ins. And what a test started is
ended also where the run is ended early, by Ctrl-C, by a hangup or by
SIGTERM (EndsWhatItStarted). What a run of these tests does in such
surroundings is in TestRunTests and TestRunWithNixTests, which start runs of
their own.

GuideTests reads docs/nix.md beside the program, both as text: the sentences
that the guide quotes from the program, the command it searches for and the
statuses it names have to be the program's. It starts no process. For the
sentence of a stage that refuses its corpus it reads
scripts_macos/feature_stages.py as well: a copy of these tests needs that
file beside nix/ and docs/.
"""

from __future__ import annotations

import ast
import atexit
import codecs
import contextlib
import errno
import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.parse
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
PROGRAM = ROOT / "nix" / "features.py"
FEATURE_SETS_NIX = ROOT / "nix" / "feature-sets.nix"

# The locale of everything that a test starts, whatever the locale of the
# test run. The program writes its messages as its locale writes them, and
# the tests pin them with their dashes and dots and read them as UTF-8: in
# the C locale Python writes UTF-8 (since 3.7). The stand-in is Python too,
# and writes the name of a path byte for byte, as Nix does, in whatever
# locale the program hands on to it: that is PYTHONUTF8, and no
# PYTHONIOENCODING of the caller, which would go before it (an empty one is
# none). The program's own Python reads neither: it is started with -I.
KNOWN_LOCALE = {"LC_ALL": "C", "PYTHONUTF8": "1", "PYTHONIOENCODING": ""}
# A locale in which Python can write none of the dashes and dots of the
# program's messages. macOS has it.
POOR_LOCALE = "en_US.US-ASCII"

STAND_IN = r'''#!{python}
"""A stand-in for `nix` and `nix-store`: the name it is called by decides."""
import atexit
import json
import os
import signal
import sys
import time

HOME = os.environ["STAND_IN_HOME"]
STORE = os.environ["STAND_IN_STORE"]
ROOTS = os.environ["STAND_IN_ROOTS"]
name = os.path.basename(sys.argv[0])
arguments = sys.argv[1:]
# The Nix that builds: nix build [--keep-going] -L --out-link PREFIX DRV^out ...
building = name == "nix" and any(word.endswith("^out") for word in arguments)
# What the caller had made of Ctrl-C, before the stand-in takes the signals.
sigint = "ignored" if signal.getsignal(signal.SIGINT) is signal.SIG_IGN else "default"
# The signals on which Nix ends by itself, between two steps of its own.
ENDING = (signal.SIGHUP, signal.SIGINT, signal.SIGTERM)


def valid():
    with open(os.path.join(HOME, "valid")) as stream:
        return [line for line in stream.read().splitlines() if line]


def write_down(entry):
    """One line of the record, written in one piece: the line of a signal
    never lands inside the line of a call."""
    descriptor = os.open(os.path.join(HOME, "calls.jsonl"), os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
    try:
        os.write(descriptor, (json.dumps(entry) + "\n").encode())
    finally:
        os.close(descriptor)


def record(**more):
    links = {}
    for parent, folders, files in os.walk(ROOTS):
        for entry in folders + files:
            path = os.path.join(parent, entry)
            try:
                links[os.path.relpath(path, ROOTS)] = os.readlink(path)
            except OSError:
                # No link, or one that another run has renamed by now.
                pass
    try:
        stdin = "nothing" if os.path.samestat(os.fstat(0), os.stat(os.devnull)) else "something"
    except OSError:
        stdin = "closed"
    closed = []
    for descriptor in (1, 2):
        try:
            os.fstat(descriptor)
        except OSError:
            closed.append(descriptor)
    write_down(
        {
            "program": name, "arguments": arguments, "links": links, "stdin": stdin, "closed": closed,
            "pid": os.getpid(), "session": os.getsid(0), **more,
        }
    )


def say(text):
    # Whoever read the messages may be gone.
    try:
        print(text, file=sys.stderr, flush=True)
    except OSError:
        pass


def fail():
    """End as a Nix that was told to fail: with a line on stderr, or with
    the bytes that STAND_IN_FAILS_SAYING names in hex, which can be none.
    Before that it prints on stdout the line that STAND_IN_FAILS_PRINTING
    names, as a Nix that had begun its answer."""
    printed = os.environ.get("STAND_IN_FAILS_PRINTING")
    if printed is not None:
        os.write(1, (printed + "\n").encode())
    told = os.environ.get("STAND_IN_FAILS_SAYING")
    if told is None:
        say("error: the stand-in was told to fail")
    else:
        os.write(2, bytes.fromhex(told))
    sys.exit(1)


def wait_for(marker, release, unless=lambda: False):
    open(os.path.join(HOME, marker), "w").close()
    while not os.path.exists(os.path.join(HOME, release)) and not unless():
        if not os.path.isdir(HOME):
            # The test is over and its folder is gone: nobody releases this.
            sys.exit(70)
        time.sleep(0.01)


def write_link(link, target):
    """As Nix does: in place of a link into the store, and of nothing else.

    Under another name first, which is then renamed. A signal on which Nix
    ends by itself ends it behind those two steps, and not between them.
    """
    if os.path.lexists(link) and not (os.path.islink(link) and os.readlink(link).startswith(STORE + "/")):
        say(f"error: cannot create symlink '{link}'; already exists")
        sys.exit(1)
    fresh = f"{link}.tmp-{os.getpid()}"
    before = signal.pthread_sigmask(signal.SIG_BLOCK, ENDING)
    os.symlink(target, fresh)
    if os.path.basename(link) == os.environ.get("STAND_IN_WAITS_WITHIN_LINK") and os.path.exists(os.path.join(HOME, "armed")):
        # Until it is released, or until such a signal waits for it.
        wait_for("waiting-within-link", "release-link", unless=lambda: signal.sigpending() & set(ENDING))
    os.replace(fresh, link)
    signal.pthread_sigmask(signal.SIG_SETMASK, before)


def arrived(number):
    """The line of a signal in the record: which call it reached."""
    try:
        write_down({"signal": number, "program": name, "arguments": arguments, "pid": os.getpid()})
    except OSError:
        # The test is over and its folder is gone.
        pass


# Whether a stand-in that takes a moment to end has begun to.
ending = []


def on_signal(number, _frame):
    arrived(number)
    if building and os.environ.get("STAND_IN_IS_PAST_STOPPING"):
        # A Nix that the signal reaches when it has nothing left to stop.
        return
    if not building and os.environ.get("STAND_IN_ENDS_SLOWLY"):
        # A Nix that takes a moment to end. What reaches it in that moment
        # is in the record as well, and it says its line once.
        if ending:
            return
        ending.append(True)
        until = time.monotonic() + 0.05
        while time.monotonic() < until:
            time.sleep(0.001)
    # From here the stand-in ends, and takes no further signal, as Nix takes
    # its signals one after the other. Python would handle the next one
    # right behind the write below, and the stand-in would say its line a
    # second time, where Nix says it once.
    signal.pthread_sigmask(signal.SIG_BLOCK, ENDING)
    # Said with a write of its own, and not through Python's stream for
    # stderr (say()). The signal may have arrived while the stand-in was in
    # the middle of a line that it says through that stream, and Python
    # refuses a second write to a stream from inside the first: with a
    # traceback, and this line would not be said at all.
    try:
        os.write(2, b"error: interrupted by the user\n")
    except OSError:
        # Whoever read the messages may be gone.
        pass
    # Ended here, where the signal found it, and not by an exception that
    # Python carries out of this function: that one would go on through
    # whatever the stand-in was doing, also through a line that it had
    # said half of, and through what it does at its end.
    os._exit(1)


def on_quit(number, _frame):
    """SIGQUIT ends Nix wherever it is. The stand-in ends there too, but by
    itself: macOS writes a crash report of every process that the signal
    ends."""
    arrived(number)
    os._exit(128 + number)


def on_resize(number, _frame):
    arrived(number)


# As Nix on macOS, which sets these signals back to their default when it
# starts: the stand-in takes them whatever its caller had ignored.
for number in ENDING:
    signal.signal(number, on_signal)
signal.signal(signal.SIGQUIT, on_quit)
signal.signal(signal.SIGWINCH, on_resize)
# Python takes the handlers away while it ends. A signal in those moments
# would end the stand-in in place of the status it chose, and SIGQUIT with a
# crash report: from the end on they are ignored.
atexit.register(lambda: [signal.signal(number, signal.SIG_IGN) for number in (*ENDING, signal.SIGQUIT)])

if name == "nix-store":
    record()
    if arguments[:2] == ["--query", "--binding"]:
        # nix-store --query --binding NAME DRV: what a derivation hands its
        # builder under one name, for the two names that the program asks
        # about. graph.json says of a derivation whether a hash fixes its
        # output (`fixed`: it then has the binding outputHash) and whether
        # it has structured attributes (`structured`: Nix then shows neither
        # `name` nor `outputHash`, whatever fixes its output).
        binding, derivation = arguments[2:4]
        if binding == os.environ.get("STAND_IN_WAITS_AT_BINDING"):
            wait_for("waiting-at-binding", "release-binding")
        if binding == os.environ.get("STAND_IN_FAILS_AT_BINDING"):
            # With a status that is neither Nix's yes nor its no.
            say("error: the stand-in was told to fail")
            sys.exit(2)
        with open(os.path.join(HOME, "graph.json")) as stream:
            entry = json.load(stream).get(derivation)
        if entry is None:
            say(f"error: path '{derivation}' is required, but there is no substituter that can build it")
            sys.exit(1)
        shown = {}
        if not entry.get("structured"):
            shown["name"] = entry["key"]
            if entry.get("fixed"):
                shown["outputHash"] = "0" * 64
        if binding not in shown:
            say(f"error: derivation '{derivation}' has no environment binding named '{binding}'")
            sys.exit(1)
        print(shown[binding])
        sys.exit(0)
    if arguments[:2] == ["--query", "--outputs"]:
        # nix-store --query --outputs DRV: the places of what a derivation
        # builds. The stand-in answers with the place that the file of the
        # feature sets names for the corpus of that derivation (the file is
        # read through the link sets.json), so a corpus is where its
        # derivation builds it. For a derivation whose key is among those
        # that STAND_IN_BUILDS_ELSEWHERE names, the answer is another path
        # of the same name: the file then names a place that its derivation
        # does not build. STAND_IN_SAYS_AT_OUTPUTS is said in place of every
        # answer, and can be nothing: no failure, and no answer either.
        derivation = arguments[2]
        with open(os.path.join(HOME, "graph.json")) as stream:
            key = json.load(stream).get(derivation, {}).get("key")
        if key is not None and key == os.environ.get("STAND_IN_WAITS_AT_OUTPUTS"):
            wait_for("waiting-at-outputs", "release-outputs")
        if key is not None and key == os.environ.get("STAND_IN_FAILS_AT_OUTPUTS"):
            fail()
        if "STAND_IN_SAYS_AT_OUTPUTS" in os.environ:
            if os.environ["STAND_IN_SAYS_AT_OUTPUTS"]:
                print(os.environ["STAND_IN_SAYS_AT_OUTPUTS"])
            sys.exit(0)
        with open(os.path.join(ROOTS, "sets.json")) as stream:
            corpora = [one["corpus"] for one in json.load(stream)["sets"] if one["corpus"]]
        for place in dict.fromkeys(corpus["out"] for corpus in corpora if corpus.get("derivation") == derivation):
            if key in os.environ.get("STAND_IN_BUILDS_ELSEWHERE", "").split():
                place = os.path.join(STORE, "0" * 32 + os.path.basename(place)[32:])
            print(place)
        sys.exit(0)
    if arguments[:2] != ["--check-validity", "--print-invalid"]:
        sys.exit(64)
    if os.path.exists(os.path.join(HOME, "validity-waits")):
        wait_for("waiting-at-question", "release-question")
    if os.path.exists(os.path.join(HOME, "validity-fails")):
        fail()
    if "STAND_IN_ANSWERS" in os.environ:
        # A line of its own in place of the answer, and no failure.
        print(os.environ["STAND_IN_ANSWERS"])
        sys.exit(0)
    there = set(valid())
    for path in arguments[2:]:
        if path not in there:
            print(path)
    sys.exit(0)

if arguments == ["config", "show", "max-jobs"]:
    record()
    print(os.environ.get("STAND_IN_MAX_JOBS", "12"))
    sys.exit(0)

if arguments[:1] != ["build"] or "--out-link" not in arguments:
    record()
    sys.exit(64)
link = arguments[arguments.index("--out-link") + 1]

if not building:
    # nix build PATH --out-link LINK: a link to something that is there.
    record()
    if os.path.basename(link) == os.environ.get("STAND_IN_WAITS_AT_LINK") and os.path.exists(os.path.join(HOME, "armed")):
        wait_for("waiting-at-link", "release-link")
    if os.path.exists(os.path.join(HOME, "links-fail")) or os.path.basename(link) == os.environ.get("STAND_IN_FAILS_AT_LINK"):
        fail()
    if arguments[1] not in valid():
        say(f"error: path '{arguments[1]}' is required, but there is no substituter that can build it")
        sys.exit(1)
    write_link(link, arguments[1])
    # A Nix that has written its link and has not ended: through a daemon it
    # still asks for the link to be recorded.
    if os.path.basename(link) == os.environ.get("STAND_IN_WAITS_BEHIND_LINK") and os.path.exists(os.path.join(HOME, "armed")):
        wait_for("waiting-behind-link", "release-link")
    sys.exit(0)

# The Nix that builds.
with open(os.path.join(HOME, "graph.json")) as stream:
    graph = json.load(stream)
record(sigint=sigint)
# Something on the other stream, which Nix leaves empty unless it is asked
# for more: whoever takes the store paths from the program must not get it.
try:
    print("the stand-in says this on stdout", flush=True)
except OSError:
    os.dup2(os.open(os.devnull, os.O_WRONLY), 1)


def build(derivation):
    entry = graph[derivation]
    if entry["out"] in valid():
        return True
    if not all(build(needed) for needed in entry["needs"]):
        return False
    if entry["key"] == os.environ.get("STAND_IN_WAITS") and not os.path.exists(os.path.join(HOME, "release")):
        wait_for("waiting", "release")
    # STAND_IN_FAILS names what fails: one key, or several with blanks
    # between them.
    if entry["key"] in os.environ.get("STAND_IN_FAILS", "").split() and not os.path.exists(os.path.join(HOME, "mended")):
        say(f"error: builder for '{derivation}' failed with exit code 1")
        return False
    say(f"building '{derivation}'...")
    with open(entry["out"], "w") as stream:
        stream.write(entry["key"])
    with open(os.path.join(HOME, "valid"), "a") as stream:
        stream.write(entry["out"] + "\n")
    return True


wanted = [word[: -len("^out")] for word in arguments if word.endswith("^out")]
results = []
for derivation in wanted:
    results.append(build(derivation))
    if not results[-1] and "--keep-going" not in arguments:
        break
if os.path.exists(os.path.join(HOME, "ends-with-0")):
    sys.exit(0)
if len(results) < len(wanted) or not all(results):
    sys.exit(1)
for index, derivation in enumerate(wanted):
    write_link(link if index == 0 else f"{link}-{index}", graph[derivation]["out"])
sys.exit(0)
'''


# Put in front of RESERVE, the two steps of a link in nix/features.py. Python
# itself tells these of every change that the steps make to a folder, before
# the change is made.

# Writes each change down.
WATCHED = r'''
import os, sys

def note(event, arguments, log=open(os.path.join(os.environ["STAND_IN_HOME"], "events"), "a")):
    if event in ("os.symlink", "os.rename", "os.remove", "os.rmdir", "os.link"):
        log.write(repr((event, tuple(arguments[:2]))) + "\n")
        log.flush()

sys.addaudithook(note)
'''

# A second run that makes the same link at the same moment, and whose rename
# comes first.
RENAMED_BY_ANOTHER_RUN_FIRST = r'''
import os, sys

def first(event, arguments, done=[]):
    if event == "os.rename" and not done:
        done.append(True)
        os.replace(arguments[0], arguments[1])

sys.addaudithook(first)
'''

# A folder that takes no new link.
REFUSED_BY_THE_FOLDER = r'''
import sys

def refuse(event, arguments):
    if event == "os.symlink":
        raise PermissionError(13, "Permission denied")

sys.addaudithook(refuse)
'''

# The steps get the signal FRONT_SIGNAL at the moment they start their Nix.
# Python tells of the start before the process is made: the steps' own
# handler is in place by then, and that Nix is not there yet.
SIGNALLED_AT_THE_START_OF_NIX = r'''
import os, sys

def at_the_start(event, arguments, done=[]):
    if event == "subprocess.Popen" and not done:
        done.append(True)
        os.kill(os.getpid(), int(os.environ["FRONT_SIGNAL"]))

sys.addaudithook(at_the_start)
'''


# Put in front of the program itself, in the same Python:
#
#     python -I -c FRONT PROGRAM --sets FILE --roots DIR
#
# No test can send a signal from outside at the moment a command is being
# started, or between two commands. These send it from inside, the program
# to itself, and never where the program would end by it: macOS writes a
# crash report of every process that SIGQUIT ends.

# The program starts every command through the class below. Each start is
# written down in the file `started` ("question", "outputs", "binding NAME",
# "jobs", "build", "link NAME", "steps NAME"), also that of a command which is
# ended before it can record its call. At one command, which FRONT_AT names
# (FRONT_NTH for a later one of the same kind), FRONT_DOES one of these:
#
#   signal at the start    The program gets FRONT_SIGNAL when the process of
#                          the command is there and Popen has not handed it
#                          to the program.
#   signal at the end      The program gets it when the command has ended and
#                          the next one is not started.
#   signal after the wait  The program gets it when the system has handed
#                          over the end of the command, and Popen has not
#                          written it down.
#   signal before the wait The program gets it when the command has ended
#                          and the program has not waited for it. The system
#                          keeps such a process until then, and macOS says
#                          "not permitted" where its session is signalled.
#   start fails            Starting the command, or waiting for it, fails
#   wait fails             with a fault that no Nix and no signal causes.
#   start is refused       The system does not start the command: it has no
#                          process left for this user, or it gives the error
#                          whose number FRONT_ERRNO names.
#   signal as the command is sent what had arrived
#                          The program gets it at the line that reads which
#                          signals the started command is to be sent: the
#                          command has been handed to the program, and the
#                          program has not read its list `received` for it.
#   signal as the command is marked
#                          The program gets it at the moment it has looked
#                          the command up in `told`, its record of the
#                          commands that have been sent a signal which ends
#                          them (or has looked it up and written it down in
#                          one step), and has sent that command nothing yet.
#
# FRONT_WAITS_FOR names the file that tells of the stand-in's wait: from
# there on it takes a signal as Nix does, and does not come to an end by
# itself.
#
# Four more that FRONT_DOES can name are moments of no command. Each comes
# once in a run:
#
#   signal at the question whether the build is there
#                          The program gets FRONT_SIGNAL the first time it
#                          asks the system whether there is a process of
#                          some number. It asks that of the Nix that builds,
#                          in the handler of the first signal, before it
#                          begins the early look.
#   the same signal once more as it is noted
#                          The first signal that the program notes arrives a
#                          second time at the moment it is noted (in the
#                          list `received` of the program's file), before
#                          the program does anything else about it.
#   the same signal once more as its handler returns
#                          FRONT_SIGNAL arrives a second time at the moment
#                          the program's handler has returned from the
#                          first.
#   further signals as its handler returns
#                          At the moment the program's handler has returned
#                          from the first FRONT_SIGNAL, the program gets the
#                          signals that FRONT_THEN names (numbers with
#                          blanks between them), each when the handler has
#                          returned from the one before.
#
# Every signal that these lines send is written down in the file `sent`,
# before it is sent. Every signal that the program sends to a command it
# started is written down in the file `passed`, before it is sent, with the
# place of that command in `started`. And every signal that the program's
# handler has dealt with is written down in the file `handled`, when the
# handler has returned from it. When the program ends, the file `remembered`
# says how many commands it still keeps in `told`.
#
# FRONT_HOLDS_BACK is set where the commands are Nix itself. A second one of
# SIGHUP, SIGINT and SIGTERM that the program sends to one command is then
# written down in `passed` like every other, and is not sent: a second one
# that reaches Nix 2.34 just as it ends can make it crash, and a program
# that sends one is to fail its test by what is written down, not by that.
#
# FRONT_NUMBER_LIVES_ON names a kind of command. Asked whether there is a
# process of such a command's number, the system goes on saying yes when the
# command has ended and was waited for: as when it has given the number to a
# process that was started later.
COMMANDS_WATCHED = r'''
import errno, os, runpy, signal, subprocess, sys, time

HOME = os.environ["STAND_IN_HOME"]
AT, NTH, DOES = os.environ.get("FRONT_AT"), int(os.environ.get("FRONT_NTH", "1")), os.environ.get("FRONT_DOES")
MARKER, NUMBER = os.environ.get("FRONT_WAITS_FOR"), int(os.environ.get("FRONT_SIGNAL", "0"))
LIVES_ON = os.environ.get("FRONT_NUMBER_LIVES_ON")
REFUSED_WITH = int(os.environ.get("FRONT_ERRNO", errno.EAGAIN))
THEN = [int(word) for word in os.environ.get("FRONT_THEN", "").split()]
HOLDS_BACK = bool(os.environ.get("FRONT_HOLDS_BACK"))
started, chosen, taken_anew, asked, again, fresh, marked = [], [], [], [], [], [], []
# The numbers of the commands that were sent one of SIGHUP, SIGINT and SIGTERM.
had = set()
# The place in `started` of each command that was started, by its number.
place = {}
# The names of the program's file, once it has handed over a function.
program = {}


def kind(command):
    if command[0] == "nix-store":
        if "--binding" in command:
            return "binding " + command[command.index("--binding") + 1]
        return "outputs" if "--outputs" in command else "question"
    if command[0] != "nix":
        return "steps " + os.path.basename(command[4])
    if "--out-link" not in command:
        return "jobs"
    if "--keep-going" in command:
        return "build"
    return "link " + os.path.basename(command[command.index("--out-link") + 1])


def at_the_wait():
    while MARKER and not os.path.exists(os.path.join(HOME, MARKER)):
        time.sleep(0.01)


def send(number):
    """The program gets a signal from inside, and the file `sent` says so:
    a test of a signal that is to change nothing reads there that it came."""
    with open(os.path.join(HOME, "sent"), "a") as log:
        log.write(f"{number}\n")
    os.kill(os.getpid(), number)


def signal_the_program():
    if signal.getsignal(NUMBER) is signal.SIG_DFL:
        os.write(2, b"the front: the program has no handler for this signal\n")
        os._exit(98)
    send(NUMBER)


def has_ended(pid, start=subprocess.Popen):
    """Whether the system has a process as one that has ended and is not
    waited for yet: ps says Z of it."""
    with start(["ps", "-o", "stat=", "-p", str(pid)], stdout=subprocess.PIPE, encoding="ascii") as ps:
        return ps.communicate()[0].startswith("Z")


class Popen(subprocess.Popen):
    def __init__(self, command, *more, **settings):
        started.append(kind(command))
        with open(os.path.join(HOME, "started"), "a") as log:
            log.write(started[-1] + "\n")
        self.chosen = started[-1] == AT and started.count(AT) == NTH
        if self.chosen and DOES == "start fails":
            raise RuntimeError("the front fails this start")
        if self.chosen and DOES == "start is refused":
            # As Python reports what the system refused.
            raise OSError(REFUSED_WITH, os.strerror(REFUSED_WITH), command[0])
        at = len(started) - 1
        super().__init__(command, *more, **settings)
        place[self.pid] = at
        # (A number that the system has given out again is a new command's.)
        had.discard(self.pid)
        if started[-1] == LIVES_ON:
            taken_anew.append(self.pid)
        if self.chosen:
            chosen.append(self.pid)
            if DOES == "signal at the start":
                at_the_wait()
                signal_the_program()
            if DOES == "signal as the command is sent what had arrived":
                fresh.append(True)

    def communicate(self, *more, **settings):
        if self.chosen and DOES == "wait fails":
            at_the_wait()
            raise RuntimeError("the front fails this wait")
        if self.chosen and DOES == "signal before the wait":
            while not has_ended(self.pid):
                time.sleep(0.01)
            signal_the_program()
        result = super().communicate(*more, **settings)
        if self.chosen and DOES == "signal at the end":
            signal_the_program()
        return result


def waitpid(pid, options, real=os.waitpid):
    result = real(pid, options)
    if DOES == "signal after the wait" and result[0] in chosen:
        chosen.clear()
        signal_the_program()
    return result


def kill(pid, number, real=os.kill):
    # Signal 0 is the question whether there is such a process.
    if number == 0 and DOES == "signal at the question whether the build is there" and not asked:
        asked.append(True)
        signal_the_program()
    if number == 0 and pid in taken_anew:
        return
    if number == 0 or passing(pid, number):
        real(pid, number)


def killpg(pid, number, real=os.killpg):
    if passing(pid, number):
        real(pid, number)


def passing(pid, number):
    """The program sends a signal to a command that it started (and not the
    front to the program): the file `passed` says so, before it is sent.
    Whether it is sent: not where it is held back (FRONT_HOLDS_BACK)."""
    if pid in place:
        with open(os.path.join(HOME, "passed"), "a") as log:
            log.write(f"{place[pid]} {number}\n")
        if number in (signal.SIGHUP, signal.SIGINT, signal.SIGTERM):
            if HOLDS_BACK and pid in had:
                return False
            had.add(pid)
    return True


def at_this_very_line():
    """The program reads which signals the command that it has just started
    is to be sent."""
    if fresh:
        fresh.clear()
        at_the_wait()
        signal_the_program()


class Noted(list):
    """The program's list of the signals that arrived."""

    def append(self, number):
        super().append(number)
        # The first one that is noted arrives a second time at that moment.
        if DOES == "the same signal once more as it is noted" and len(self) == 1:
            send(number)

    def __getitem__(self, key):
        # A part of the list is what a short command is sent when it has
        # been started.
        if isinstance(key, slice):
            at_this_very_line()
        return super().__getitem__(key)

    def __iter__(self):
        # And the whole of it what the Nix that builds is sent.
        at_this_very_line()
        return super().__iter__()


class Told(dict):
    """The program's record of the commands that have been sent a signal
    which ends them. The program gets FRONT_SIGNAL at the moment it has
    looked the chosen command up here for the first time, whichever way it
    looks: when that way has returned, and before the program goes on."""

    def moment(self, command):
        if not isinstance(command, subprocess.Popen):
            # The number of a command is another command's once the system
            # has given it out again.
            os.write(2, b"the front: `told` is not kept by the commands themselves\n")
            os._exit(97)
        if command.chosen and not marked:
            marked.append(True)
            at_the_wait()
            signal_the_program()

    def setdefault(self, command, *more):
        found = super().setdefault(command, *more)
        self.moment(command)
        return found

    def get(self, command, *more):
        found = super().get(command, *more)
        self.moment(command)
        return found

    def __contains__(self, command):
        found = super().__contains__(command)
        self.moment(command)
        return found

    def __getitem__(self, command):
        try:
            return super().__getitem__(command)
        finally:
            self.moment(command)


def take(number, handler, real=signal.signal):
    """In place of signal.signal: the program hands over its own function
    for a signal."""
    if not callable(handler):
        return real(number, handler)
    # The names of the program's file, which all of its functions read.
    names = handler.__globals__
    program.update(names=names)
    if DOES in (
        "the same signal once more as it is noted", "signal as the command is sent what had arrived"
    ) and not isinstance(names["received"], Noted):
        names["received"] = Noted(names["received"])
    if DOES == "signal as the command is marked" and type(names.get("told")) is dict:
        names["told"] = Told(names["told"])

    def watched(number, frame):
        handler(number, frame)
        with open(os.path.join(HOME, "handled"), "a") as log:
            log.write(f"{number}\n")
        if number == NUMBER and not again:
            if DOES == "the same signal once more as its handler returns":
                again.append(True)
                send(number)
            if DOES == "further signals as its handler returns":
                again.append(True)
                for further in THEN:
                    send(further)

    return real(number, watched)


subprocess.Popen = Popen
os.waitpid = waitpid
os.kill = kill
os.killpg = killpg
signal.signal = take
sys.argv = sys.argv[1:]
try:
    runpy.run_path(sys.argv[0], run_name="__main__")
finally:
    # How many commands the program still keeps in `told` when it ends.
    if "told" in program.get("names", ()):
        try:
            with open(os.path.join(HOME, "remembered"), "w") as log:
                log.write(f"{len(program['names']['told'])}\n")
        except OSError:
            # The test is over and its folder is gone.
            pass
'''

# Put in front of COMMANDS_WATCHED, in one text with it. The program's request
# that the system put on the disk what was written (os.sync) is written down
# among the commands that it starts, as "sync", and is not made.
SYNC_WATCHED = r'''
import os


def sync():
    with open(os.path.join(os.environ["STAND_IN_HOME"], "started"), "a") as log:
        log.write("sync\n")


os.sync = sync
'''

# The program gets FRONT_SIGNAL at the first import of its own file that is
# not the import of `signal` (or of __future__, which Python wants first).
# Which signals the program takes at that moment is written down first.
SIGNALLED_AT_ITS_FIRST_IMPORT = r'''
import builtins, json, os, runpy, signal, sys

program, done = sys.argv[1], []


def watched(name, globals=None, locals=None, fromlist=(), level=0, real=builtins.__import__):
    if not done and globals is not None and globals.get("__file__") == program and name not in ("__future__", "signal"):
        done.append(name)
        number = int(os.environ["FRONT_SIGNAL"])
        taken = [
            one.name for one in (signal.SIGHUP, signal.SIGINT, signal.SIGQUIT, signal.SIGTERM)
            if signal.getsignal(one) not in (signal.SIG_DFL, signal.SIG_IGN, signal.default_int_handler)
        ]
        with open(os.path.join(os.environ["STAND_IN_HOME"], "first-import"), "w") as report:
            json.dump({"import": name, "taken": taken}, report)
        if number != signal.SIGQUIT or "SIGQUIT" in taken:
            os.kill(os.getpid(), number)
    return real(name, globals, locals, fromlist, level)


builtins.__import__ = watched
sys.argv = sys.argv[1:]
runpy.run_path(sys.argv[0], run_name="__main__")
'''

# The program gets SIGHUP, SIGINT, SIGQUIT and SIGTERM in the last moments
# of its Python, when Python has taken the handlers away. Each is sent only
# where it was ignored when the program was done, and the others are named
# on stderr.
SIGNALLED_WHILE_PYTHON_ENDS = r'''
import atexit, os, runpy, signal, sys


class Late:
    """Python deletes this when it takes its modules apart, which is after
    it has taken the handlers away."""

    def __init__(self):
        self.kill, self.pid, self.write = os.kill, os.getpid(), os.write
        self.signals = [
            (int(number), f"the front: {number.name} is not ignored when the program is done\n".encode())
            for number in (signal.SIGHUP, signal.SIGINT, signal.SIGQUIT, signal.SIGTERM)
        ]
        self.ignored = [False for _ in self.signals]

    def look(self):
        self.ignored = [signal.getsignal(number) is signal.SIG_IGN for number, _ in self.signals]

    def __del__(self):
        for (number, complaint), ignored in zip(self.signals, self.ignored):
            if ignored:
                self.kill(self.pid, number)
            else:
                self.write(2, complaint)


late = Late()
# What is registered first runs last: when the program is done.
atexit.register(late.look)
sys.argv = sys.argv[1:]
runpy.run_path(sys.argv[0], run_name="__main__")
'''

# The program's file read as a module, as an import of it reads it: the
# signals that are taken differently afterwards.
READ_AS_A_MODULE = r'''
import runpy, signal, sys

watched = (signal.SIGHUP, signal.SIGINT, signal.SIGQUIT, signal.SIGTERM, signal.SIGWINCH)
before = [signal.getsignal(number) for number in watched]
runpy.run_path(sys.argv[1], run_name="features")
print([number.name for number, taken in zip(watched, before) if signal.getsignal(number) is not taken])
'''

# The system's answer about the room that is free, in the program's Python:
# 123.4 GB on the volume of the store's folder and 5.6 GB on every other, as
# where the folder of --roots lies on another disk. The tests have one volume.
FREE_ROOM_BY_FOLDER = r'''
import collections, os, runpy, shutil, sys


def disk_usage(path, usage=collections.namedtuple("usage", "total used free")):
    store = os.path.realpath(os.environ["STAND_IN_STORE"])
    free = 123_400_000_000 if os.path.realpath(path) == store else 5_600_000_000
    return usage(2 * free, free, free)


shutil.disk_usage = disk_usage
sys.argv = sys.argv[1:]
runpy.run_path(sys.argv[0], run_name="__main__")
'''

# A link that the disk no longer gives, in the program's Python: once the file
# `unreadable` lies in the stand-ins' folder, reading the link FRONT_LINK
# fails with the error number FRONT_ERRNO. Every other link is read as it is.
# The tests cannot make a disk fail.
UNREADABLE_LINK = r'''
import os, runpy, sys


def readlink(path, *more, real=os.readlink, **named):
    if os.fspath(path) == os.environ["FRONT_LINK"] and os.path.exists(
        os.path.join(os.environ["STAND_IN_HOME"], "unreadable")
    ):
        number = int(os.environ["FRONT_ERRNO"])
        raise OSError(number, os.strerror(number), os.fspath(path))
    return real(path, *more, **named)


os.readlink = readlink
sys.argv = sys.argv[1:]
runpy.run_path(sys.argv[0], run_name="__main__")
'''


def digest(*words: str) -> str:
    """32 characters that stand for the hash of a store path."""
    return hashlib.md5("\0".join(words).encode()).hexdigest()


def default_signals() -> None:
    """Start the program with the default for every signal a test sends.

    Whoever starts the tests may have ignored one: a background job of a
    script starts with SIGINT ignored, and nohup with SIGHUP. The program
    keeps what it is given, so a test that relied on its caller would wait
    for an end that does not come.
    """
    for number in (signal.SIGHUP, signal.SIGINT, signal.SIGQUIT, signal.SIGTERM):
        signal.signal(number, signal.SIG_DFL)


def path_led_by(case: unittest.TestCase, tools: Path) -> str:
    """The PATH of the test run with one folder of a test in front of it.

    PATH is a list of folders with colons between them, and has no way to
    name a folder that has a colon in its name. Below such a name the
    stand-ins of a test would not be found, and what the program starts as
    `nix` would be the Nix of the machine: the test fails and says so.
    """
    if os.pathsep in str(tools):
        case.fail(
            f"The temporary folder has a colon (:) in its name: {tools.parent}\n"
            "PATH cannot name a folder below it, so a test would start the Nix of the machine where it means "
            "its stand-in. Run the tests with a TMPDIR whose name has none."
        )
    return f"{tools}{os.pathsep}{os.environ['PATH']}"


def naming(case: unittest.TestCase, folder: Path) -> list[str]:
    """The numbers of the processes whose command lines name a folder: as it
    is written, or as an address of Nix writes it. The daemon of a test, and
    what serves a Nix in it, name their store in an address, and an address
    writes a blank, and most signs, in another way than the folder's name
    does (%20)."""
    found: list[str] = []
    for name in dict.fromkeys((str(folder), urllib.parse.quote(str(folder), safe="/"))):
        # In the C locale pgrep reads the name byte for byte. In the locale
        # of the test run it could refuse a name that is no text there.
        answer = subprocess.run(
            ["pgrep", "-f", re.escape(name)], capture_output=True, encoding="utf-8", errors="replace", check=False,
            env=dict(os.environ, LC_ALL="C"),
        )
        # 1 is its answer that there is none. Anything else is no answer,
        # and would be read as no process.
        case.assertIn(answer.returncode, (0, 1), answer.stderr)
        found += [pid for pid in answer.stdout.split() if pid not in found]
    return found


# ── What a test started is ended, whatever ends the test run ───────────────

# The cleanups of the tests that have not run to their end, in the order in
# which they were registered.
LEFT_TO_END: list[tuple] = []
# SIGHUP, SIGTERM and Ctrl-C where this module has taken them, each with what
# it was to Python before: for as long as something is left to end, and no
# longer.
TAKEN: list[tuple[int, object]] = []
# Each SIGHUP and SIGTERM that arrived, in their order: the first is the one
# that ended the run.
ENDED_BY: list[int] = []
# Whether end_what_is_left() is registered, whether the end of the run has
# begun ("at work": from then on a signal is noted and raises nothing), and
# whether a process is being started (signals_wait()).
AT_THE_END: dict[str, bool] = {"registered": False, "at work": False, "at a start": False}
# The signals that arrived while a process was being started.
WAITING: list[int] = []


class EndedBySignal(KeyboardInterrupt):
    """Raised where SIGHUP or SIGTERM reaches a test run that has something
    left to end. unittest lets a KeyboardInterrupt through, so the run
    unwinds as it does on Ctrl-C: what waited for a command ends that
    command, and no step of a test is left half-way on the stack."""


def unwind_for(number: int) -> None:
    if number == signal.SIGINT:
        # What Python does on Ctrl-C by itself.
        raise KeyboardInterrupt
    raise EndedBySignal(signal.Signals(number).name)


def on_the_end_of_the_run(number, _frame) -> None:
    if number != signal.SIGINT:
        ENDED_BY.append(number)
    if AT_THE_END["at work"]:
        return
    if AT_THE_END["at a start"]:
        WAITING.append(number)
        return
    unwind_for(number)


def take_the_signals() -> None:
    """Take SIGHUP and SIGTERM where they would end Python on the spot, and
    Ctrl-C where Python itself would raise KeyboardInterrupt. One that the
    caller ignores stays ignored (a run behind nohup, a background job of a
    script), and a handler of somebody else stays in place."""
    if threading.current_thread() is not threading.main_thread():
        # Python lets its main thread alone set a handler.
        return
    for number, own in (
        (signal.SIGHUP, signal.SIG_DFL),
        (signal.SIGTERM, signal.SIG_DFL),
        (signal.SIGINT, signal.default_int_handler),
    ):
        if signal.getsignal(number) is own:
            signal.signal(number, on_the_end_of_the_run)
            TAKEN.append((number, own))


def give_the_signals_back() -> None:
    if threading.current_thread() is not threading.main_thread():
        return
    while TAKEN:
        number, own = TAKEN.pop()
        if signal.getsignal(number) is on_the_end_of_the_run:
            signal.signal(number, own)


def is_ended(entry: tuple) -> None:
    LEFT_TO_END[:] = [left for left in LEFT_TO_END if left is not entry]
    if not LEFT_TO_END:
        give_the_signals_back()


def end_what_is_left() -> None:
    """When Python ends: run every cleanup that has not run to its end, the
    newest first, and end with the status of the first SIGHUP or SIGTERM
    that arrived, if one did.

    No signal that this module has taken cuts this short. The end of the
    run has begun before the first step of this function (register_the_end()
    sees to that), so each of them is noted and raises nothing, and every
    wait of a cleanup has an end of its own. A cleanup that fails says so
    and keeps none of the others from running.
    """
    while LEFT_TO_END:
        function, arguments, named = LEFT_TO_END.pop()
        try:
            function(*arguments, **named)
        except BaseException as error:
            try:
                print(f"A cleanup of the tests failed when the run was ended: {function!r}: {error!r}", file=sys.stderr)
            except (OSError, ValueError):
                # Nobody is there to read it: after a hangup the terminal
                # is closed. The other cleanups run all the same.
                pass
    if ENDED_BY:
        # What Python would still do at its end is not done: the signal
        # would have ended it on the spot. Until here the signals stay
        # taken, or the next one would end Python with another status.
        # What the run has said is written out first, where there is a
        # stream for it: a run that was started with one closed has none.
        for stream in (sys.stdout, sys.stderr):
            if stream is not None:
                try:
                    stream.flush()
                except (OSError, ValueError):
                    pass
        os._exit(128 + ENDED_BY[0])
    # Python goes on to its own end, with its signals as they were.
    give_the_signals_back()
    AT_THE_END["at work"] = False


def register_the_end() -> None:
    """Have Python call end_what_is_left() when it ends. Once."""
    if not AT_THE_END["registered"]:
        atexit.register(end_what_is_left)
        # What is registered last is called first, and Python calls the two
        # one after the other. This one is a built-in: no line of Python is
        # run for it, and it is between two steps of such a line that a
        # signal is handled. Were it the first line of end_what_is_left(), a
        # signal could raise in the step before that line, and Python would
        # leave out all of that function.
        atexit.register(AT_THE_END.__setitem__, "at work", True)
        AT_THE_END["registered"] = True


@contextlib.contextmanager
def signals_wait():
    """For the steps from the start of a process to the registration of its
    cleanup. A signal that this module takes, and that arrives in them, is
    handled when they are done. Handled in between, it would leave a process
    that is on no list: Python does not end what it was about to start."""
    register_the_end()
    take_the_signals()
    AT_THE_END["at a start"] = True
    try:
        yield
    finally:
        AT_THE_END["at a start"] = False
        if not LEFT_TO_END:
            # Nothing was registered: the start failed.
            give_the_signals_back()
        if WAITING:
            number = WAITING[0]
            WAITING.clear()
            unwind_for(number)


class EndsWhatItStarted(unittest.TestCase):
    """A test whose cleanups also run where the test run is ended early.

    unittest runs the cleanups of a test when the test is over. Ctrl-C ends
    the run inside a test, and then none of them is run; a hangup or SIGTERM
    ends Python on the spot. The daemon of a test, a program that builds and
    a stage that is held would run on, with nobody left to end them.

    So every cleanup is on a list until it has run to its end, and what is
    on the list when Python ends is run then: end_what_is_left(), which is
    registered when the first cleanup is, that of the first temporary
    folder. A cleanup that was cut short is done over there, also one that
    was cut short in its last step: each cleanup of this file can be run a
    second time.

    While the list holds something, SIGHUP and SIGTERM are taken where they
    would have ended Python, and have the run unwind as Ctrl-C does. Ctrl-C
    is taken where Python's own handler is in place, and does what that
    does, until the end of the run has begun: from then on none of the three
    cuts a cleanup short. The cleanups are not run inside the handler of the
    signal: it can arrive while Python waits for a process, and a cleanup
    that waits for the same process there would wait for ever. When the list
    is empty the signals are as they were, so a runner that only imports
    this module, or that runs other tests after these, finds its signals as
    it left them. What a test starts gets the default for them either way: a
    handler of Python does not outlive the start of a program.

    A process that a test starts and does not wait for is started where the
    signals wait (signals_wait()), so it is on the list before a signal is
    handled. A command that a test waits for is ended by subprocess.run()
    when that is cut short. Cut short in the instant of its start, such a
    command runs on to its own end: each of them comes to one by itself,
    and with Nix the test waits for it (wait_for_no_process()). Nothing can
    be done for a run that is killed (SIGKILL).
    """

    def addCleanup(self, function, /, *arguments, **named):
        entry = (function, arguments, named)
        if not LEFT_TO_END:
            register_the_end()
            take_the_signals()
        LEFT_TO_END.append(entry)

        def to_its_end() -> None:
            try:
                function(*arguments, **named)
            except KeyboardInterrupt:
                # Cut short: it stays on the list, and is done over when
                # Python ends.
                raise
            except BaseException:
                is_ended(entry)
                raise
            is_ended(entry)

        super().addCleanup(to_its_end)


class FeaturesProgramTests(EndsWhatItStarted):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        # Resolved, because the program resolves the folder it is given.
        self.folder = Path(folder.name).resolve()
        tools = self.folder / "tools"
        tools.mkdir()
        for name in ("nix", "nix-store"):
            (tools / name).write_text(STAND_IN.replace("{python}", sys.executable), encoding="utf-8")
            (tools / name).chmod(0o755)
        self.home = self.folder / "stand-in"
        self.home.mkdir()
        (self.home / "valid").write_text("")
        self.store = self.folder / "store"
        self.store.mkdir()
        self.roots = self.folder / "feature roots"
        self.environment = dict(
            os.environ,
            **KNOWN_LOCALE,
            PATH=path_led_by(self, tools),
            STAND_IN_HOME=str(self.home),
            STAND_IN_STORE=str(self.store),
            STAND_IN_ROOTS=str(self.roots),
        )
        self.graph: dict[str, dict] = {}
        # The programs that start() has started.
        self.programs: list[subprocess.Popen] = []
        # Two feature sets, as nix/feature-sets.nix writes them: one in three
        # stages whose corpus a derivation builds, and one in a single stage
        # whose corpus is a folder that was copied into the store.
        self.en = self.feature_set("en", stages=3, corpus="derivation")
        self.ja = self.feature_set("ja", stages=1, corpus="copied")
        self.sets = self.write_sets([self.en, self.ja])

    # ── The stand-in store ───────────────────────────────────────────────────

    def place(self, label: str, what: str, name: str) -> str:
        return f"{self.store}/{digest(label, what)}-{name}"

    def feature_set(self, label: str, stages: int, corpus: str | None) -> dict:
        """A feature set and, in self.graph, what builds each of its outputs.

        Its corpus is built by a derivation that generates it ("derivation"),
        by one whose output a hash fixes ("fixed"), by such a one with
        structured attributes, of which Nix does not show the hash
        ("structured"), or it is a folder that was copied into the store
        ("copied"), or no single path of the store (None).
        """
        if corpus in ("derivation", "fixed", "structured"):
            name = f"tts-{label}-100" if corpus == "derivation" else f"fetched-{label}-100"
            samples = {
                "derivation": self.place(label, "corpus.drv", f"{name}.drv"),
                "out": self.place(label, "corpus", name),
            }
            self.graph[samples["derivation"]] = {"out": samples["out"], "needs": [], "key": f"{label}-corpus"}
            if corpus != "derivation":
                self.graph[samples["derivation"]]["fixed"] = True
            if corpus == "structured":
                self.graph[samples["derivation"]]["structured"] = True
        elif corpus == "copied":
            samples = {"out": self.place(label, "corpus", f"{label}-samples")}
            self.built(samples["out"])
        else:
            samples = None
        needs = [samples["derivation"]] if samples and "derivation" in samples else []
        plan = None
        if stages > 1:
            plan = {
                "derivation": self.place(label, "plan.drv", "generated-features-plan.drv"),
                "out": self.place(label, "plan", "generated-features-plan"),
            }
            self.graph[plan["derivation"]] = {"out": plan["out"], "needs": needs, "key": f"{label}-plan"}
            needs = needs + [plan["derivation"]]
        chain = []
        for number in range(1, stages + 1):
            name = "generated-features" if number == stages else f"generated-features-{number}-of-{stages}"
            stage = {
                "derivation": self.place(label, f"stage-{number}.drv", f"{name}.drv"),
                "out": self.place(label, f"stage-{number}", name),
            }
            self.graph[stage["derivation"]] = {
                "out": stage["out"],
                "needs": needs + ([chain[-1]["derivation"]] if chain else []),
                "key": f"{label}-{number}",
            }
            chain.append(stage)
        last = Path(chain[-1]["out"]).name
        corpus_name = Path(samples["out"]).name[33:] if samples else "generated-features"
        return {"name": f"{corpus_name}-{last[:32]}", "corpus": samples, "plan": plan, "stages": chain}

    def write_sets(self, sets: list[dict]) -> str:
        """The file the program of a training is handed, in the store."""
        text = json.dumps({"sets": sets})
        file = f"{self.store}/{digest(text)}-mww-feature-sets.json"
        Path(file).write_text(text)
        self.built(file)
        (self.home / "graph.json").write_text(json.dumps(self.graph))
        return file

    def built(self, *outs: str) -> None:
        """Have the stand-in count these as built."""
        with (self.home / "valid").open("a", encoding="utf-8") as stream:
            for out in outs:
                if not Path(out).exists():
                    Path(out).write_text("built before")
                stream.write(out + "\n")

    def valid(self) -> list[str]:
        return (self.home / "valid").read_text(encoding="utf-8").splitlines()

    def outs(self, one: dict) -> list[str]:
        """Every output of a feature set, in the order its links are made."""
        return [entry["out"] for entry in (one["corpus"], one["plan"], *one["stages"]) if entry]

    # ── Running the program ──────────────────────────────────────────────────

    def command(self, *arguments: str, sets: str | None = None) -> list[str]:
        return [sys.executable, "-I", str(PROGRAM), "--sets", sets or self.sets, *arguments]

    def run_program(self, *arguments: str, sets: str | None = None, cwd: Path | None = None,
                    **environment: str) -> subprocess.CompletedProcess:
        return subprocess.run(
            self.command(*arguments, sets=sets),
            capture_output=True,
            encoding="utf-8",
            check=False,
            cwd=cwd,
            env={**self.environment, **environment},
            preexec_fn=default_signals,
        )

    def features(self, **environment: str) -> subprocess.CompletedProcess:
        return self.run_program("--roots", str(self.roots), **environment)

    def start(self, front: str | None = None, **environment: str) -> subprocess.Popen:
        """The program as a process of its own, in a group of its own.

        `front` is run in front of it, in the same Python: one of the texts
        above, which reads what it is to do from FRONT_... in `environment`.
        """
        command = self.command("--roots", str(self.roots))
        if front is not None:
            command[2:2] = ["-c", front]
        with signals_wait():
            program = subprocess.Popen(
                command,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                encoding="utf-8",
                env={**self.environment, **environment},
                start_new_session=True,
                preexec_fn=default_signals,
            )
            self.addCleanup(self.end, program)
        self.programs.append(program)
        return program

    def end(self, program: subprocess.Popen) -> None:
        """Whatever a test left running: the stand-ins that wait, and the program."""
        for release in ("release", "release-link", "release-question", "release-outputs", "release-binding"):
            (self.home / release).touch()
        if program.poll() is None:
            program.kill()
        try:
            program.communicate(timeout=30)
        except ValueError:
            # Its streams were read to the end already.
            program.wait()
        # The stand-ins are in sessions of their own, and one that makes a
        # link is not waited for by anybody once the program is gone.
        self.wait_for_no_stand_in()

    def stand_ins(self) -> list[int]:
        """The stand-ins that were started and have not ended."""
        running = []
        for pid in {record["pid"] for record in self.records()}:
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                continue
            except PermissionError:
                # Not ours: the number went to a process of somebody else.
                continue
            running.append(pid)
        return running

    def wait_for_no_stand_in(self, seconds: float = 30) -> bool:
        deadline = time.monotonic() + seconds
        while self.stand_ins():
            if time.monotonic() > deadline:
                return False
            time.sleep(0.01)
        return True

    def wait_until(self, marker: str, program: subprocess.Popen | None = None) -> None:
        deadline = time.monotonic() + 30
        while not (self.home / marker).exists():
            if time.monotonic() > deadline or (program is not None and program.poll() is not None):
                self.fail(f"the stand-in never came to {marker}")
            time.sleep(0.01)

    def wait_for(self, what: str, there) -> None:
        deadline = time.monotonic() + 30
        while not there():
            if time.monotonic() > deadline:
                self.fail(f"waited half a minute for {what}")
            time.sleep(0.01)

    def end_of(self, program: subprocess.Popen) -> tuple[str, str]:
        """What a program printed, once it has ended and nothing holds its
        streams open.

        A Nix that outlives the program holds them. The test then fails
        with that, and does not wait for an end that never comes.
        """
        try:
            return program.communicate(timeout=30)
        except subprocess.TimeoutExpired:
            ended = program.poll()
            self.fail(
                f"what was started {'did not end' if ended is None else f'ended with {ended}'}, and half a minute "
                f"later its streams were still held open. The stand-ins that run: {self.stand_ins()}"
            )

    def anew(self) -> None:
        """For the next round of a test, as at its start: nothing built but
        what setUp found built, no link, no record, and nothing that has a
        stand-in wait or fail. What an earlier round left running is ended."""
        for program in self.programs:
            self.end(program)
        self.programs.clear()
        for path in self.home.iterdir():
            if path.name not in ("valid", "graph.json"):
                path.unlink()
        (self.home / "valid").write_text(f"{self.sets}\n{self.ja['corpus']['out']}\n", encoding="utf-8")
        if self.roots.exists():
            shutil.rmtree(self.roots)

    def assert_nothing_is_left(self, err: str) -> None:
        """When the program has ended: no Nix that outlives it, no name that
        a command left half-way, and no word of Python's own. And no command
        was sent a second one of the signals on which Nix ends by itself,
        where the front COMMANDS_WATCHED wrote down what each was sent."""
        self.assertEqual(self.stand_ins(), [])
        self.assertEqual(
            [str(path) for path in self.roots.rglob("*") if path.name.endswith(".new") or ".tmp-" in path.name], []
        )
        self.assertNotIn("Traceback", err)
        self.assertNotIn("Exception ignored", err)
        for command, numbers in self.sent_to_each().items():
            ending = [number for number in numbers if number in self.THREE]
            self.assertLessEqual(len(ending), 1, f"{command} was sent {numbers}")

    def lines(self) -> list[dict]:
        """What the stand-ins wrote down, in its order: every call, and
        every signal that reached one of them."""
        log = self.home / "calls.jsonl"
        return [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []

    def records(self) -> list[dict]:
        """The calls of the stand-ins."""
        return [line for line in self.lines() if "signal" not in line]

    def story(self) -> list[str]:
        """The record in a word or two for each line: "question" (what is
        built), "outputs" (what a derivation builds), "binding outputHash"
        (what a derivation hands its builder under that name), "jobs",
        "build", "link sets.json", "link NAME/stage-1-of-3" for a call, and
        "SIGINT at build" for a signal with the call that it reached."""

        def call(line: dict) -> str:
            words = line["arguments"]
            if line["program"] == "nix-store":
                if words[:2] == ["--query", "--binding"]:
                    return f"binding {words[2]}"
                return "outputs" if words[:2] == ["--query", "--outputs"] else "question"
            if "--out-link" not in words:
                return "jobs"
            if any(word.endswith("^out") for word in words):
                return "build"
            return f"link {os.path.relpath(words[words.index('--out-link') + 1], self.roots)}"

        return [
            f"{signal.Signals(line['signal']).name} at {call(line)}" if "signal" in line else call(line)
            for line in self.lines()
        ]

    def link_in(self, one: dict, name: str) -> str:
        """A link of a feature set, as story() names its call."""
        return f"link {one['name']}/{name}"

    def started(self) -> list[str]:
        """The commands that the program started, as the front
        COMMANDS_WATCHED wrote them down."""
        log = self.home / "started"
        return log.read_text().splitlines() if log.exists() else []

    def sent_by_the_front(self) -> list[int]:
        """The signals that the front COMMANDS_WATCHED sent the program from
        inside, in their order."""
        log = self.home / "sent"
        return [int(line) for line in log.read_text().splitlines()] if log.exists() else []

    def handled(self) -> list[int]:
        """The signals that the program's handler has dealt with, each
        written down by the front COMMANDS_WATCHED when the handler had
        returned from it."""
        log = self.home / "handled"
        return [int(line) for line in log.read_text().splitlines()] if log.exists() else []

    def sent_to_each(self) -> dict[str, list[int]]:
        """The signals that the program sent to the commands it started, as
        the front COMMANDS_WATCHED wrote them down before they were sent:
        for each command that was sent one, under its name in started(),
        and under "question (2)" for the second command of that name."""
        log = self.home / "passed"
        started, sent = self.started(), {}
        for line in log.read_text().splitlines() if log.exists() else []:
            at, number = (int(word) for word in line.split())
            nth = started[: at + 1].count(started[at])
            sent.setdefault(started[at] if nth == 1 else f"{started[at]} ({nth})", []).append(number)
        return sent

    def calls(self) -> list[list[str]]:
        return [[record["program"], *record["arguments"]] for record in self.records()]

    def questions(self) -> list[list[str]]:
        """The outputs that Nix was asked about, for each time it was asked
        what is built."""
        return [call[3:] for call in self.calls() if call[:3] == ["nix-store", "--check-validity", "--print-invalid"]]

    def binding_call(self, binding: str, derivation: str) -> list[str]:
        """The question what a derivation hands its builder under one name."""
        return ["nix-store", "--query", "--binding", binding, derivation, "--option", "substitute", "false"]

    def binding_calls(self) -> list[list[str]]:
        return [call for call in self.calls() if call[:3] == ["nix-store", "--query", "--binding"]]

    def outputs_call(self, derivation: str) -> list[str]:
        """The question what a derivation builds."""
        return ["nix-store", "--query", "--outputs", derivation, "--option", "substitute", "false"]

    def outputs_calls(self) -> list[list[str]]:
        return [call for call in self.calls() if call[:3] == ["nix-store", "--query", "--outputs"]]

    def forget_calls(self) -> None:
        (self.home / "calls.jsonl").unlink(missing_ok=True)

    def build_records(self) -> list[dict]:
        return [record for record in self.records() if "--keep-going" in record["arguments"]]

    def link_call(self, link: str, to: str) -> list[str]:
        return ["nix", "build", to, "--out-link", link, "--option", "substitute", "false"]

    def links(self) -> dict[str, str]:
        """Every link below --roots and where it leads."""
        return {
            str(path.relative_to(self.roots)): os.readlink(path)
            for path in self.roots.rglob("*")
            if path.is_symlink()
        }

    def expected_links(self, sets: list[dict], finished: bool = True) -> dict[str, str]:
        links = {"sets.json": self.sets}
        for index, one in enumerate(sets):
            names = (
                (["corpus"] if one["corpus"] else [])
                + (["plan"] if one["plan"] else [])
                + (
                    ["features"]
                    if len(one["stages"]) == 1
                    else [
                        f"stage-{number:0{len(str(len(one['stages'])))}d}-of-{len(one['stages'])}"
                        for number in range(1, len(one["stages"]) + 1)
                    ]
                )
            )
            self.assertEqual(len(names), len(self.outs(one)))
            links.update({f"{one['name']}/{name}": out for name, out in zip(names, self.outs(one))})
            if finished:
                links["feature-set" if index == 0 else f"feature-set-{index}"] = one["stages"][-1]["out"]
        return links

    def everything_below(self, folder: Path) -> dict[str, str]:
        """What a folder holds: each name with what it is."""
        return {
            str(path.relative_to(folder)): (
                f"link to {os.readlink(path)}" if path.is_symlink() else "folder" if path.is_dir() else path.read_text()
            )
            for path in folder.rglob("*")
        }

    # ── The links ────────────────────────────────────────────────────────────

    def test_every_link_is_in_place_before_the_build_and_leads_to_where_its_output_will_lie(self):
        result = self.features()

        self.assertEqual(result.returncode, 0, result.stderr)
        (build,) = self.build_records()
        # Nothing but the copied corpus was built when Nix was asked to
        # build: every other link led to a place that did not exist yet.
        self.assertEqual(build["links"], self.expected_links([self.en, self.ja], finished=False))
        # And they are the links of the folder afterwards, with the ones Nix
        # writes for the finished feature sets.
        self.assertEqual(self.links(), self.expected_links([self.en, self.ja]))

    def test_link_of_an_unbuilt_output_is_recorded_by_nix_and_then_leads_to_its_place(self):
        self.features()

        # Nix records a link while it writes it, and writes one only to what
        # is in the store: the file of the feature sets.
        calls = self.calls()
        build = next(index for index, call in enumerate(calls) if "--keep-going" in call)
        folder = self.roots / self.en["name"]
        self.assertEqual(
            [call for call in calls[:build] if call[:2] == ["nix", "build"]],
            [
                self.link_call(str(self.roots / "sets.json"), self.sets),
                self.link_call(str(folder / "corpus"), self.sets),
                self.link_call(str(folder / "plan"), self.sets),
                self.link_call(str(folder / "stage-1-of-3"), self.sets),
                self.link_call(str(folder / "stage-2-of-3"), self.sets),
                self.link_call(str(folder / "stage-3-of-3"), self.sets),
                # The copied corpus is in the store: its link is Nix's own.
                self.link_call(str(self.roots / self.ja["name"] / "corpus"), self.ja["corpus"]["out"]),
                self.link_call(str(self.roots / self.ja["name"] / "features"), self.sets),
            ],
        )
        # Each link led to its output's place before the next one was begun.
        records = self.records()
        for index, record in enumerate(records):
            if record["arguments"][:1] == ["build"] and record["arguments"][1] == self.sets and index + 1 < len(records):
                link = os.path.relpath(record["arguments"][3], self.roots)
                if link != "sets.json":
                    self.assertEqual(
                        records[index + 1]["links"][link], self.expected_links([self.en, self.ja])[link], link
                    )

    def test_link_of_a_built_output_is_written_by_nix_alone(self):
        self.built(self.en["corpus"]["out"], self.en["plan"]["out"], self.en["stages"][0]["out"])

        result = self.features()

        self.assertEqual(result.returncode, 0, result.stderr)
        folder = self.roots / self.en["name"]
        calls = self.calls()
        for name, out in (("corpus", self.en["corpus"]["out"]), ("plan", self.en["plan"]["out"]),
                          ("stage-1-of-3", self.en["stages"][0]["out"])):
            with self.subTest(link=name):
                self.assertIn(self.link_call(str(folder / name), out), calls)
                # Never through the file of the feature sets: the link leads
                # to its output at every moment.
                self.assertNotIn(self.link_call(str(folder / name), self.sets), calls)
                self.assertEqual(
                    {record["links"][f"{self.en['name']}/{name}"] for record in self.records()
                     if f"{self.en['name']}/{name}" in record["links"]},
                    {out},
                )

    def test_nix_is_asked_once_what_is_built_before_the_links_and_once_after_the_build(self):
        self.features()

        outs = self.outs(self.en) + self.outs(self.ja)
        self.assertEqual(self.questions(), [outs] * 2)
        story = self.story()
        # Before the first link of a feature set: behind the link to the
        # file, and behind the question what the corpus's derivation builds.
        self.assertEqual(story[:4], ["link sets.json", "outputs", "question", self.link_in(self.en, "corpus")])
        self.assertEqual(story[story.index("build"):][:2], ["build", "question"])

    def test_system_is_asked_to_put_the_links_on_the_disk_behind_the_last_one_and_before_the_build(self):
        # The links and Nix's records of them are to be on the disk before
        # the first stage can end: a machine that loses its power during
        # the hours of the build comes back with the stages that were
        # finished, and must come back with their links.
        program = self.start(front=SYNC_WATCHED + COMMANDS_WATCHED)
        out, err = self.end_of(program)

        self.assertEqual(program.returncode, 0, err)
        started = self.started()
        self.assertEqual(started.count("sync"), 1)
        asked, build = started.index("sync"), started.index("build")
        # Behind the last link of the last feature set, with no link made
        # after it, and before the build is started.
        self.assertEqual(started[asked - 1], "steps features")
        self.assertEqual([entry for entry in started[asked:build] if entry.startswith(("link ", "steps "))], [])
        self.assertLess(asked, build)

    def test_folder_that_nix_has_not_recorded_does_not_count_as_built(self):
        # What an interrupted stage can leave at its place.
        Path(self.en["stages"][0]["out"]).write_text("half a stage")

        result = self.features()

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn(": none of its 3 stages is built\n", result.stderr)
        self.assertIn(
            self.link_call(str(self.roots / self.en["name"] / "stage-1-of-3"), self.sets), self.calls()
        )

    def test_stages_are_numbered_with_as_many_digits_as_their_count(self):
        twelve = self.feature_set("twelve", stages=12, corpus="derivation")
        self.sets = self.write_sets([twelve])

        result = self.features()

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(
            sorted(path.name for path in (self.roots / twelve["name"]).iterdir()),
            ["corpus", "plan"] + [f"stage-{number:02d}-of-12" for number in range(1, 13)],
        )
        self.assertEqual(self.links(), self.expected_links([twelve]))

    def test_folder_of_a_feature_set_is_named_as_the_file_names_it(self):
        self.features()

        self.assertEqual(
            sorted(path.name for path in self.roots.iterdir()),
            sorted(["sets.json", "feature-set", "feature-set-1", self.en["name"], self.ja["name"]]),
        )
        self.assertTrue(self.en["name"].startswith("tts-en-100-"))
        self.assertTrue(self.ja["name"].startswith("ja-samples-"))

    def test_corpus_that_is_no_single_path_gets_no_link_and_a_note(self):
        plain = self.feature_set("plain", stages=2, corpus=None)
        self.sets = self.write_sets([plain])

        result = self.features()

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(
            sorted(path.name for path in (self.roots / plain["name"]).iterdir()),
            ["plan", "stage-1-of-2", "stage-2-of-2"],
        )
        self.assertIn(
            "Note: the corpus of feature set 1 is not one path of the store that its stages depend on, "
            "so it gets no link. Keep that corpus yourself for as long as its stages are being built.\n",
            result.stderr,
        )

    # What the file says of a corpus is made from text, which gives the name
    # of an output and not the hash in front of it (nix/feature-sets.nix).
    # So Nix is asked what the derivation builds that the file names.

    NO_SINGLE_PATH = (
        "Note: the corpus of {} is not one path of the store that its stages depend on, so it gets no link. Keep "
        "that corpus yourself for as long as its stages are being built.\n"
    )

    def test_nix_is_asked_what_the_derivation_of_a_corpus_builds_before_a_link_of_a_feature_set_is_made(self):
        result = self.features()

        self.assertEqual(result.returncode, 0, result.stderr)
        # Once, and about the one corpus that a derivation builds: the
        # corpus that was copied has none. Nothing is fetched for it.
        self.assertEqual(self.outputs_calls(), [self.outputs_call(self.en["corpus"]["derivation"])])
        # Behind the link to the file, which keeps the derivation while Nix
        # reads it, and before Nix is asked or told anything of an output.
        self.assertEqual(self.story()[:3], ["link sets.json", "outputs", "question"])
        # The corpus is where its derivation builds it, and has its link.
        self.assertEqual(os.readlink(self.roots / self.en["name"] / "corpus"), self.en["corpus"]["out"])
        self.assertNotIn("is not one path of the store", result.stderr)

    def test_corpus_that_its_derivation_does_not_build_gets_no_link_and_the_note_of_one_that_is_no_single_path(self):
        # The derivation that the file names for the corpus of the first
        # feature set builds another path of the same name.
        result = self.features(STAND_IN_BUILDS_ELSEWHERE="en-corpus")

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout, f"{self.en['stages'][-1]['out']}\n{self.ja['stages'][-1]['out']}\n")
        # The folder has the name that the file gives it, and no link
        # `corpus`: not before the build, and not after it.
        expected = self.expected_links([self.en, self.ja])
        del expected[f"{self.en['name']}/corpus"]
        self.assertEqual(self.links(), expected)
        self.assertEqual({name for record in self.records() for name in record["links"]} - set(expected), set())
        self.assertIn(self.NO_SINGLE_PATH.format("feature set 1"), result.stderr)
        # From there on the program knows of no corpus of that feature set:
        # it asks nothing about that place, links nothing to it, and has no
        # note about a corpus that is not in the store.
        self.assertEqual([call for call in self.calls() if self.en["corpus"]["out"] in call], [])
        self.assertEqual(self.questions(), [self.outs(self.en)[1:] + self.outs(self.ja)] * 2)
        self.assertEqual(self.binding_calls(), [])
        self.assertNotIn("is not in the store", result.stderr)

    def test_nix_that_does_not_say_what_a_derivation_builds_ends_the_run_before_a_link_of_a_feature_set_is_made(self):
        # Also where it had printed the place of the corpus before it
        # failed: a Nix that failed has not answered.
        for printed in ({}, {"STAND_IN_FAILS_PRINTING": self.en["corpus"]["out"]}):
            with self.subTest(printed=len(printed)):
                self.anew()
                result = self.features(STAND_IN_FAILS_AT_OUTPUTS="en-corpus", **printed)

                self.assertEqual(result.returncode, 1)
                self.assertEqual(result.stdout, "")
                self.assertTrue(
                    result.stderr.endswith(
                        f"\nNix did not say what {self.en['corpus']['derivation']} builds "
                        "(nix-store --query --outputs ended with 1):\n"
                        "  error: the stand-in was told to fail\n"
                    ),
                    result.stderr,
                )
                self.assertEqual(self.story(), ["link sets.json", "outputs"])
                self.assertEqual(self.links(), {"sets.json": self.sets})

    def test_question_what_a_derivation_builds_that_cannot_be_started_ends_the_run_as_well(self):
        # No answer is neither a yes nor a no: the corpus is not linked for
        # it, and the feature set is not taken for one without a corpus.
        program = self.start(front=COMMANDS_WATCHED, FRONT_AT="outputs", FRONT_DOES="start is refused")
        out, err = self.end_of(program)

        self.assertEqual(program.returncode, 1, err)
        self.assertEqual(out, "")
        self.assertTrue(err.endswith(f"\nnix-store could not be started: {os.strerror(errno.EAGAIN)}.\n"), err)
        self.assertEqual(self.started(), ["link sets.json", "outputs"])
        self.assertEqual(self.links(), {"sets.json": self.sets})

    def test_signal_while_nix_is_asked_what_a_derivation_builds_ends_that_nix_and_the_program(self):
        for number in self.FOUR:
            with self.subTest(signal=number.name):
                self.anew()
                program = self.start(front=COMMANDS_WATCHED, STAND_IN_WAITS_AT_OUTPUTS="en-corpus")
                self.wait_until("waiting-at-outputs", program)

                program.send_signal(number)
                out, err = self.end_of(program)

                self.assertEqual(program.returncode, 128 + number, err)
                self.assertEqual(out, "")
                self.assert_nothing_is_left(err)
                self.assertEqual(
                    self.story(), ["link sets.json", "outputs", f"{self.passed_on(number).name} at outputs"]
                )
                # The program ended there, between two steps: no answer was
                # taken for one, and nothing was asked or linked after it.
                self.assertEqual(self.started(), ["link sets.json", "outputs"])
                self.assertTrue(err.endswith("Interrupted before anything was built.\n"), err)
                self.assertNotIn("Nix did not say", err)

    def test_nix_is_asked_once_what_a_derivation_builds_that_the_corpora_of_several_feature_sets_name(self):
        # Two feature sets of one corpus, and two whose corpora are two
        # outputs of one derivation; between them a corpus of its own.
        de = self.feature_set("de", stages=2, corpus="derivation")
        de["corpus"] = dict(self.en["corpus"])
        fr = self.feature_set("fr", stages=1, corpus="fixed")
        it = self.feature_set("it", stages=1, corpus="derivation")
        nl = self.feature_set("nl", stages=1, corpus="derivation")
        nl["corpus"]["derivation"] = it["corpus"]["derivation"]
        sets = [self.en, de, fr, it, nl]
        self.sets = self.write_sets(sets)

        result = self.features()

        self.assertEqual(result.returncode, 0, result.stderr)
        # In the order of the feature sets, each derivation once.
        self.assertEqual(
            self.outputs_calls(),
            [self.outputs_call(one["corpus"]["derivation"]) for one in (self.en, fr, it)],
        )
        self.assertEqual(self.links(), self.expected_links(sets))
        self.assertNotIn("is not one path of the store", result.stderr)

        # The answer is for every feature set that names the derivation:
        # where it builds none of the places they name, none of them has a
        # corpus to link.
        self.anew()
        (self.home / "valid").write_text(f"{self.sets}\n", encoding="utf-8")
        elsewhere = self.features(STAND_IN_BUILDS_ELSEWHERE="en-corpus it-corpus")

        self.assertEqual(elsewhere.returncode, 0, elsewhere.stderr)
        self.assertEqual(
            self.outputs_calls(),
            [self.outputs_call(one["corpus"]["derivation"]) for one in (self.en, fr, it)],
        )
        self.assertIn(self.NO_SINGLE_PATH.format("feature sets 1, 2, 4 and 5"), elsewhere.stderr)
        self.assertEqual(
            sorted(name for name in self.links() if name.endswith("/corpus")), [f"{fr['name']}/corpus"]
        )

    def test_place_that_the_derivation_of_another_feature_set_builds_is_no_corpus_of_one_whose_own_does_not(self):
        # Two feature sets that name one place for their corpus, each with a
        # derivation of its own, and only that of the first builds the place:
        # what nix/feature-sets.nix writes of a text that begins with one
        # corpus and depends on another of its name, beside that corpus.
        twin = self.feature_set("twin", stages=2, corpus="derivation")
        twin["corpus"]["out"] = self.en["corpus"]["out"]
        sets = [self.en, twin, self.ja]
        self.sets = self.write_sets(sets)

        result = self.features(STAND_IN_BUILDS_ELSEWHERE="twin-corpus")

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(
            self.outputs_calls(), [self.outputs_call(one["corpus"]["derivation"]) for one in (self.en, twin)]
        )
        # An answer is for the feature sets that name the derivation it is
        # about. That the place is among what the first derivation builds
        # does not make it the corpus of the second feature set.
        expected = self.expected_links(sets)
        del expected[f"{twin['name']}/corpus"]
        self.assertEqual(self.links(), expected)
        self.assertEqual(os.readlink(self.roots / self.en["name"] / "corpus"), self.en["corpus"]["out"])
        self.assertIn(self.NO_SINGLE_PATH.format("feature set 2"), result.stderr)

    def test_answer_about_what_a_derivation_builds_that_names_no_path_of_the_store_is_no_answer_and_is_said(self):
        # Taken for an answer, it would say that the derivation builds
        # another place than the file names, and the corpus would go without
        # its link, with a note that is not true of it.
        for said, shown in (
            ("", "(Nix said nothing)"),
            ("warning: something of its own", "warning: something of its own"),
            (f"{self.en['corpus']['out']}/clips", f"{self.en['corpus']['out']}/clips"),
        ):
            with self.subTest(said=said):
                self.anew()
                result = self.features(STAND_IN_SAYS_AT_OUTPUTS=said)

                self.assertEqual(result.returncode, 1, result.stderr)
                self.assertEqual(result.stdout, "")
                self.assertEqual(
                    result.stderr,
                    f"mww-features: 2 feature sets, links in {self.roots}\n"
                    f"Nix did not say what {self.en['corpus']['derivation']} builds "
                    f"(nix-store --query --outputs ended with 0):\n  {shown}\n",
                )
                self.assertEqual(self.story(), ["link sets.json", "outputs"])
                self.assertEqual(self.links(), {"sets.json": self.sets})

        # A path of the store beside the place that the file names is an
        # answer, whatever else the derivation builds.
        self.anew()
        other = self.place("en", "corpus-more", "tts-en-100-more")
        answered = self.features(STAND_IN_SAYS_AT_OUTPUTS=f"{other}\n{self.en['corpus']['out']}")
        self.assertEqual(answered.returncode, 0, answered.stderr)
        self.assertEqual(os.readlink(self.roots / self.en["name"] / "corpus"), self.en["corpus"]["out"])
        self.assertNotIn("is not one path of the store", answered.stderr)

    def test_roots_is_made_and_resolved_before_nix_is_given_a_link(self):
        real = self.folder / "real place"
        real.mkdir()
        (self.folder / "link").symlink_to(real)

        result = self.run_program("--roots", "link/feature roots", cwd=self.folder,
                                  STAND_IN_ROOTS=str(real / "feature roots"))

        self.assertEqual(result.returncode, 0, result.stderr)
        roots = real / "feature roots"
        self.assertEqual(
            {call[call.index("--out-link") + 1].startswith(f"{roots}/") for call in self.calls() if "--out-link" in call},
            {True},
        )
        self.assertEqual((roots / "feature-set").resolve(), Path(self.en["stages"][-1]["out"]))

    def test_second_run_makes_every_link_again_and_changes_none(self):
        self.assertEqual(self.features().returncode, 0)
        links = self.links()
        self.forget_calls()

        result = self.features()

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.links(), links)
        # Everything is built now, so every link is Nix's own, and Nix is
        # asked for each of them again: a folder that was moved, or restored
        # from a backup, keeps nothing until it is.
        self.assertEqual(
            [call for call in self.calls() if call[:2] == ["nix", "build"] and "--keep-going" not in call],
            [self.link_call(str(self.roots / "sets.json"), self.sets)]
            + [
                self.link_call(str(self.roots / name), out)
                for name, out in self.expected_links([self.en, self.ja], finished=False).items()
                if name != "sets.json"
            ],
        )
        self.assertNotIn("Note:", result.stderr)
        self.assertNotIn("Every link is in place", result.stderr)
        self.assertNotIn("once more", result.stderr)

    def test_second_run_has_nix_record_the_links_of_unbuilt_stages_again(self):
        self.assertEqual(self.features(STAND_IN_FAILS="en-2").returncode, 1)
        links = self.links()
        self.forget_calls()

        self.assertEqual(self.features(STAND_IN_FAILS="en-2").returncode, 1)

        # These links lead to the places of their stages already. Nix is
        # asked for each of them all the same: its record of a link is gone
        # after a collection that ran while the folder was away, and a link
        # without a record keeps nothing. Where this run is interrupted too,
        # nothing else would have Nix record them.
        folder = self.roots / self.en["name"]
        calls = self.calls()
        for name in ("stage-2-of-3", "stage-3-of-3"):
            with self.subTest(link=name):
                self.assertIn(self.link_call(str(folder / name), self.sets), calls)
        self.assertEqual(self.links(), links)

    def steps(self, link: Path, out: str, first: str = "") -> list[str]:
        """The command of the two steps of a link, as the program runs them,
        with `first` in front."""
        (steps,) = [
            ast.literal_eval(node.value)
            for node in ast.parse(PROGRAM.read_text(encoding="utf-8")).body
            if isinstance(node, ast.Assign) and [getattr(target, "id", "") for target in node.targets] == ["RESERVE"]
        ]
        return [sys.executable, "-I", "-c", first + steps, str(link), out, self.sets]

    def reserve(self, link: Path, out: str, first: str = "", **environment: str) -> subprocess.CompletedProcess:
        """The two steps of a link as the program runs them, with `first` in front."""
        return subprocess.run(
            self.steps(link, out, first),
            env={**self.environment, **environment}, capture_output=True, encoding="utf-8", check=False,
            preexec_fn=default_signals,
        )

    def test_two_steps_of_a_link_are_a_new_link_and_a_rename_and_nothing_is_removed(self):
        folder = self.roots / self.en["name"]
        folder.mkdir(parents=True)
        link, out = folder / "stage-2-of-3", self.en["stages"][1]["out"]
        fresh = Path(f"{link}.new")
        events = self.home / "events"
        for there in ("nothing", "the link of an earlier run", "the links of a run that was killed between the steps"):
            with self.subTest(there=there):
                for path in (link, fresh, events):
                    path.unlink(missing_ok=True)
                if there == "the link of an earlier run":
                    link.symlink_to(out)
                elif there != "nothing":
                    link.symlink_to(self.sets)
                    fresh.symlink_to(out)
                left = fresh.lstat().st_ino if fresh.is_symlink() else None

                done = self.reserve(link, out, first=WATCHED)

                self.assertEqual((done.returncode, done.stdout, done.stderr), (0, "", ""))
                # The name is never without a link: the new one is made
                # beside it and renamed over it.
                self.assertEqual(
                    [ast.literal_eval(line) for line in events.read_text(encoding="utf-8").splitlines()],
                    [("os.symlink", (out, str(fresh))), ("os.rename", (str(fresh), str(link)))],
                )
                self.assertEqual(os.readlink(link), out)
                self.assertFalse(fresh.is_symlink())
                if left is not None:
                    # What the killed run left is what was put in place.
                    self.assertEqual(link.lstat().st_ino, left)

    def test_two_steps_of_a_link_come_through_where_another_run_does_the_rename_first(self):
        folder = self.roots / self.en["name"]
        folder.mkdir(parents=True)
        link, out = folder / "stage-2-of-3", self.en["stages"][1]["out"]

        done = self.reserve(link, out, first=RENAMED_BY_ANOTHER_RUN_FIRST)

        self.assertEqual((done.returncode, done.stdout, done.stderr), (0, "", ""))
        self.assertEqual(os.readlink(link), out)
        self.assertFalse(Path(f"{link}.new").is_symlink())

    def test_two_steps_of_a_link_say_what_the_folder_refused(self):
        folder = self.roots / self.en["name"]
        folder.mkdir(parents=True)
        link, out = folder / "stage-2-of-3", self.en["stages"][1]["out"]

        done = self.reserve(link, out, first=REFUSED_BY_THE_FOLDER)

        self.assertEqual(
            (done.returncode, done.stdout, done.stderr),
            (1, "", f"The link {link} could not be put in place: Permission denied.\n"),
        )

    def tools_with(self, name: str, mode: int, text: str | None = None) -> str:
        """A PATH of one folder that holds `nix` and `nix-store`, and on
        which no other nix is found. Both are the stand-in, but the one that
        is named has this mode (0o644: a file that may not be run), and this
        text where one is given."""
        tools = Path(tempfile.mkdtemp(dir=self.folder))
        for tool in ("nix", "nix-store"):
            stand_in = STAND_IN.replace("{python}", sys.executable)
            (tools / tool).write_text(text if tool == name and text is not None else stand_in, encoding="utf-8")
            (tools / tool).chmod(mode if tool == name else 0o755)
        return str(tools)

    def test_two_steps_of_a_link_say_why_their_nix_was_not_started(self):
        folder = self.roots / self.en["name"]
        folder.mkdir(parents=True)
        link, out = folder / "stage-2-of-3", self.en["stages"][1]["out"]
        not_run = self.tools_with("nix", 0o644)
        nowhere = str(self.folder / "nowhere")
        not_on_path = "nix is not on PATH. mww-features runs the Nix of this machine."
        for case, path, said in (
            ("no nix", nowhere, not_on_path),
            # Python then reports "Not a directory", for the entry that it
            # tried last.
            ("no nix, and the last entry of PATH is a file", f"{nowhere}:{self.sets}", not_on_path),
            ("a nix that may not be run", not_run, "nix could not be started: Permission denied."),
        ):
            with self.subTest(case=case):
                done = self.reserve(link, out, PATH=path)

                self.assertEqual((done.returncode, done.stdout, done.stderr), (1, "", f"{said}\n"))
                self.assertFalse(link.is_symlink())

    def test_two_steps_of_a_link_load_no_module_of_the_folder_or_of_the_caller(self):
        # The program is started in the folder of a project, by a caller
        # that may have a PYTHONPATH. The Python of the two steps reads
        # neither: a file signal.py or subprocess.py there would be run in
        # place of Python's own, and no link to a stage that is not built
        # would be made.
        project = self.folder / "project"
        project.mkdir()
        for module in ("signal", "subprocess"):
            (project / f"{module}.py").write_text(f'raise SystemExit("this is {module}.py of a folder of the user")\n')
        # The stand-in is a Python too, and is to be as deaf to that folder.
        for tool in ("nix", "nix-store"):
            (self.folder / "tools" / tool).write_text(
                STAND_IN.replace("{python}", f"{sys.executable} -I"), encoding="utf-8"
            )
        for case, cwd, environment in (
            ("the folder the program is started in", project, {}),
            ("the PYTHONPATH of the caller", self.folder, {"PYTHONPATH": str(project)}),
        ):
            with self.subTest(case=case):
                self.anew()

                result = self.run_program("--roots", str(self.roots), cwd=cwd, **environment)

                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(self.links(), self.expected_links([self.en, self.ja]))

    def test_two_runs_that_make_their_links_at_the_same_moment_both_come_through(self):
        # Two runs with one --roots are allowed. Both make every link in two
        # steps and under the same names, so each meets the other's steps.
        for round_ in range(3):
            with self.subTest(round=round_):
                if self.roots.exists():
                    shutil.rmtree(self.roots)
                (self.home / "valid").write_text(f"{self.sets}\n{self.ja['corpus']['out']}\n", encoding="utf-8")
                programs = [self.start(), self.start()]
                ended = [program.communicate(timeout=60) for program in programs]

                for program, (out, err) in zip(programs, ended):
                    self.assertEqual(program.returncode, 0, err)
                    self.assertEqual(out, f"{self.en['stages'][-1]['out']}\n{self.ja['stages'][-1]['out']}\n")
                    self.assertNotIn("Traceback", err)
                self.assertEqual(self.links(), self.expected_links([self.en, self.ja]))

    def test_link_that_a_killed_run_left_at_the_file_of_the_sets_is_put_right(self):
        folder = self.roots / self.en["name"]
        folder.mkdir(parents=True)
        (folder / "stage-2-of-3").symlink_to(self.sets)
        # And the new link of a run that was killed one step later.
        (folder / "plan").symlink_to(self.sets)
        (folder / "plan.new").symlink_to(self.en["plan"]["out"])

        result = self.features()

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.links(), self.expected_links([self.en, self.ja]))

    def test_nothing_in_the_folder_is_ever_removed(self):
        self.roots.mkdir()
        (self.roots / "a file of the user").write_text("kept")
        (self.roots / "another training").mkdir()
        (self.roots / "another training" / "features").symlink_to(f"{self.store}/{digest('other')}-generated-features")
        (self.roots / "feature-set-7").symlink_to(f"{self.store}/{digest('seventh')}-generated-features")
        before = self.everything_below(self.roots)

        for run, environment in (("fails", {"STAND_IN_FAILS": "en-2"}), ("finishes", {}), ("again", {})):
            with self.subTest(run=run):
                self.features(**environment)
                after = self.everything_below(self.roots)
                self.assertEqual({name: after.get(name) for name in before}, before)
                before = after
        self.assertEqual(self.links()["feature-set"], self.en["stages"][-1]["out"])

    # ── The one build ────────────────────────────────────────────────────────

    def test_one_build_with_keep_going_names_the_last_stage_of_every_set_in_order(self):
        result = self.features()

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(
            [call for call in self.calls() if any(word.endswith("^out") for word in call)],
            [
                [
                    "nix", "build", "--keep-going", "-L", "--out-link", f"{self.roots}/feature-set",
                    f"{self.en['stages'][-1]['derivation']}^out",
                    f"{self.ja['stages'][-1]['derivation']}^out",
                ]
            ],
        )

    def test_store_paths_of_the_feature_sets_are_all_that_is_on_stdout(self):
        result = self.features()

        self.assertEqual(result.returncode, 0, result.stderr)
        # sets="$(mww-features --roots DIR)" takes the paths; the rest is on
        # the other stream, what Nix prints too.
        self.assertEqual(result.stdout, f"{self.en['stages'][-1]['out']}\n{self.ja['stages'][-1]['out']}\n")
        self.assertIn(f"mww-features: 2 feature sets, links in {self.roots}\n", result.stderr)
        self.assertIn(f"building '{self.en['stages'][0]['derivation']}'...\n", result.stderr)
        self.assertIn("the stand-in says this on stdout\n", result.stderr)
        self.assertTrue(result.stderr.endswith("All 2 feature sets are built.\n"), result.stderr)

    def test_nix_is_given_nothing_to_read(self):
        # In `list | while read ...; do mww-features ...; done`, a Nix that
        # read what the program was given would take the rest of the list.
        result = subprocess.run(
            self.command("--roots", str(self.roots)), input="the rest of a list\n", capture_output=True,
            encoding="utf-8", check=False, env=self.environment, preexec_fn=default_signals,
        )

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertGreater(len(self.records()), 10)
        self.assertEqual({record["stdin"] for record in self.records()}, {"nothing"})

    def test_lines_say_how_far_each_feature_set_is_before_and_after(self):
        self.built(self.en["corpus"]["out"], self.en["plan"]["out"], self.en["stages"][0]["out"])

        result = self.features()

        self.assertEqual(result.returncode, 0, result.stderr)
        lines = [line for line in result.stderr.splitlines() if line.startswith("── ")]
        self.assertEqual(
            lines,
            [
                f"── feature set 1 of 2 · {self.en['name']}: stage 1 of 3 is the last one built",
                f"── feature set 2 of 2 · {self.ja['name']}: not built",
                f"── feature set 1 of 2 · {self.en['name']}: built",
                f"── feature set 2 of 2 · {self.ja['name']}: built",
            ],
        )

    def test_set_whose_last_stage_is_there_is_built_whatever_became_of_the_stages_before(self):
        # ./train keeps the last stage of a feature set, and a collection
        # takes the earlier ones where nothing else keeps them.
        self.built(self.en["stages"][2]["out"])

        result = self.features()

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn(f"── feature set 1 of 2 · {self.en['name']}: built\n", result.stderr)
        self.assertNotIn(self.en["stages"][0]["out"], self.valid())
        # Its corpus is not in the store either, and nothing is said of
        # that: a feature set that is built needs no corpus.
        self.assertEqual(
            self.note_lines(result),
            [
                "Note: feature set 2 is extracted in a single stage. An interruption loses all of such a "
                "feature set; its link keeps it in every collection that starts after it is finished."
            ],
        )

    def test_line_names_the_last_of_the_stages_that_are_built(self):
        result = self.features(STAND_IN_FAILS="en-3")

        self.assertEqual(result.returncode, 1)
        self.assertEqual(
            [line for line in result.stderr.splitlines() if line.startswith("── feature set 1")],
            [
                f"── feature set 1 of 2 · {self.en['name']}: none of its 3 stages is built",
                f"── feature set 1 of 2 · {self.en['name']}: stage 2 of 3 is the last one built",
            ],
        )

    def test_line_names_the_last_stage_that_is_built_also_where_a_stage_before_it_is_gone(self):
        # Stage 2 is in the store and stage 1 is not (a user who freed room,
        # or a collection that a link of stage 2 alone survived): Nix builds
        # on from stage 2, so that is how far the feature set is.
        self.built(self.en["corpus"]["out"], self.en["plan"]["out"], self.en["stages"][1]["out"])

        result = self.features(STAND_IN_FAILS="en-3")

        self.assertEqual(result.returncode, 1)
        self.assertNotIn(self.en["stages"][0]["out"], self.valid())
        self.assertEqual(
            [line for line in result.stderr.splitlines() if line.startswith("── feature set 1")],
            [f"── feature set 1 of 2 · {self.en['name']}: stage 2 of 3 is the last one built"] * 2,
        )

    def test_every_output_that_is_in_the_store_is_linked_once_more_by_nix_the_newest_of_each_set_first(self):
        # Whether the run built the corpus and the plan of the first feature
        # set, or found them in the store: Nix may have lost its record of a
        # link that was made before the build, so each is linked once more.
        # The corpus that was copied was in the store before either run.
        en, ja = self.roots / self.en["name"], self.roots / self.ja["name"]
        for before in ([], [self.en["corpus"]["out"], self.en["plan"]["out"]]):
            with self.subTest(built_before=len(before)):
                self.anew()
                self.built(*before)

                result = self.features()

                self.assertEqual(result.returncode, 0, result.stderr)
                calls = self.calls()
                after = calls[max(index for index, call in enumerate(calls) if call[0] == "nix-store") + 1:]
                # The stages of a set from the last one back, then its plan
                # and its corpus; the two sets in turn.
                self.assertEqual(
                    after,
                    [
                        self.link_call(str(en / "stage-3-of-3"), self.en["stages"][2]["out"]),
                        self.link_call(str(ja / "features"), self.ja["stages"][0]["out"]),
                        self.link_call(str(en / "stage-2-of-3"), self.en["stages"][1]["out"]),
                        self.link_call(str(ja / "corpus"), self.ja["corpus"]["out"]),
                        self.link_call(str(en / "stage-1-of-3"), self.en["stages"][0]["out"]),
                        self.link_call(str(en / "plan"), self.en["plan"]["out"]),
                        self.link_call(str(en / "corpus"), self.en["corpus"]["out"]),
                    ],
                )
                # Said once, before the first of them.
                self.assertEqual(result.stderr.count("once more"), 1)
                self.assertIn("\nLinking the 7 outputs that are in the store once more …\n── feature set 1 ", result.stderr)

    def test_one_output_that_is_in_the_store_is_spoken_of_as_one(self):
        single = self.feature_set("single", stages=1, corpus=None)
        self.sets = self.write_sets([single])

        result = self.features()

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("\nLinking the 1 output that is in the store once more …\n", result.stderr)

    def test_run_in_which_an_output_is_missing_and_nothing_is_built_links_what_is_there_once_more(self):
        # The last stage of the first feature set is in the store, and
        # neither its corpus nor its plan nor a stage before it: there is
        # nothing to build. The run still found something that is not in the
        # store, and takes the look.
        self.built(self.en["stages"][-1]["out"], self.ja["stages"][0]["out"])

        result = self.features()

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertNotIn("building '", result.stderr)
        self.assertIn("\nLinking the 3 outputs that are in the store once more …\n", result.stderr)
        calls = self.calls()
        after = calls[max(index for index, call in enumerate(calls) if call[0] == "nix-store") + 1:]
        en, ja = self.roots / self.en["name"], self.roots / self.ja["name"]
        self.assertEqual(
            after,
            [
                self.link_call(str(en / "stage-3-of-3"), self.en["stages"][2]["out"]),
                self.link_call(str(ja / "features"), self.ja["stages"][0]["out"]),
                self.link_call(str(ja / "corpus"), self.ja["corpus"]["out"]),
            ],
        )

    def test_run_in_which_nothing_is_left_to_note_or_to_link_says_no_empty_line(self):
        self.assertEqual(self.features().returncode, 0)

        result = self.features()

        # Every line of a run that finds everything built. Where there is
        # no note, nothing is printed in its place.
        self.assertEqual(result.returncode, 0, result.stderr)
        state = (
            f"── feature set 1 of 2 · {self.en['name']}: built\n"
            f"── feature set 2 of 2 · {self.ja['name']}: built\n"
        )
        self.assertEqual(
            result.stderr,
            f"mww-features: 2 feature sets, links in {self.roots}\n"
            + state
            + "the stand-in says this on stdout\n"
            + state
            + "All 2 feature sets are built.\n",
        )

    def test_log_that_is_named_is_that_of_what_stopped_first_the_corpus_and_the_plan_among_them(self):
        # The corpus's own derivation can be what fails: that of a corpus
        # which is imported by hand does nothing else. The plan was never
        # started then, and has no log.
        for fails, entry in (
            ("en-corpus", self.en["corpus"]), ("en-plan", self.en["plan"]), ("en-1", self.en["stages"][0]),
        ):
            with self.subTest(fails=fails):
                self.anew()

                result = self.features(STAND_IN_FAILS=fails)

                self.assertEqual(result.returncode, 1, result.stderr)
                self.assertIn(f"error: builder for '{entry['derivation']}' failed with exit code 1\n", result.stderr)
                self.assertIn(
                    f"  The log of what stopped in feature set 1, if it was started: nix log {entry['derivation']}\n",
                    result.stderr,
                )

    def hints(self, result: subprocess.CompletedProcess) -> list[str]:
        """The lines that name a log, in their order."""
        return [line for line in result.stderr.splitlines() if "The log of what stopped" in line]

    def test_log_that_is_named_is_that_of_what_nix_builds_next_and_not_of_a_stage_that_is_gone_before_it(self):
        # Stage 2 is in the store and stage 1 is not. Nix builds stage 3
        # alone, and that is what stops. Stage 1 was not started in this
        # run: its log is that of an earlier run in which it ended well.
        self.built(self.en["corpus"]["out"], self.en["plan"]["out"], self.en["stages"][1]["out"])

        result = self.features(STAND_IN_FAILS="en-3")

        self.assertEqual(result.returncode, 1)
        self.assertNotIn(self.en["stages"][0]["out"], self.valid())
        self.assertIn(f"error: builder for '{self.en['stages'][2]['derivation']}' failed with exit code 1\n", result.stderr)
        self.assertEqual(
            self.hints(result),
            [
                "  The log of what stopped in feature set 1, if it was started: "
                f"nix log {self.en['stages'][2]['derivation']}"
            ],
        )

    def test_log_that_is_named_is_that_of_what_follows_the_last_stage_that_is_there_and_not_the_first(self):
        # Five stages. The first and the third are in the store and the
        # second is not: Nix builds on from the third, and the fourth stops.
        five = self.feature_set("five", stages=5, corpus="derivation")
        self.sets = self.write_sets([five])
        self.built(five["corpus"]["out"], five["plan"]["out"], five["stages"][0]["out"], five["stages"][2]["out"])

        result = self.features(STAND_IN_FAILS="five-4")

        self.assertEqual(result.returncode, 1)
        self.assertNotIn(five["stages"][1]["out"], self.valid())
        self.assertIn(f"── feature set 1 of 1 · {five['name']}: stage 3 of 5 is the last one built\n", result.stderr)
        self.assertEqual(
            self.hints(result),
            [f"  The log of what stopped in feature set 1, if it was started: nix log {five['stages'][3]['derivation']}"],
        )

    def test_each_feature_set_that_stopped_gets_the_log_of_what_stopped_in_it(self):
        result = self.features(STAND_IN_FAILS="en-2 ja-1")

        self.assertEqual(result.returncode, 1)
        lines = result.stderr.splitlines()
        self.assertEqual(
            lines[-4:-1],
            [
                "Not every feature set is built; Nix says why above. Every stage that is in the store now is kept "
                "by its link, and the same command continues after the last of them.",
                "  The log of what stopped in feature set 1, if it was started: "
                f"nix log {self.en['stages'][1]['derivation']}",
                "  The log of what stopped in feature set 2, if it was started: "
                f"nix log {self.ja['stages'][0]['derivation']}",
            ],
        )
        self.assertRegex(lines[-1], r"^  Free room on the volume of ")

    def test_room_that_is_said_to_be_free_is_that_of_the_volume_of_the_store(self):
        # Asked of the system for the folder of the store, and not for the
        # folder of the links, which may lie on another disk.
        program = self.start(front=FREE_ROOM_BY_FOLDER, STAND_IN_FAILS="en-2")
        out, err = self.end_of(program)

        self.assertEqual(program.returncode, 1, err)
        self.assertTrue(err.endswith(f"  Free room on the volume of {self.store}: 123.4 GB.\n"), err)

    def test_set_that_fails_does_not_stop_the_other_and_the_status_is_1(self):
        result = self.features(STAND_IN_FAILS="en-2")

        self.assertEqual(result.returncode, 1)
        self.assertEqual(result.stdout, "")
        self.assertIn(self.ja["stages"][0]["out"], self.valid())
        self.assertIn(self.en["stages"][0]["out"], self.valid())
        self.assertNotIn(self.en["stages"][1]["out"], self.valid())
        lines = result.stderr.splitlines()
        self.assertEqual(
            lines[lines.index(f"── feature set 2 of 2 · {self.ja['name']}: built") - 1:][:5],
            [
                f"── feature set 1 of 2 · {self.en['name']}: stage 1 of 3 is the last one built",
                f"── feature set 2 of 2 · {self.ja['name']}: built",
                "Not every feature set is built; Nix says why above. Every stage that is in the store now is kept "
                "by its link, and the same command continues after the last of them.",
                "  The log of what stopped in feature set 1, if it was started: "
                f"nix log {self.en['stages'][1]['derivation']}",
                lines[-1],
            ],
        )
        self.assertRegex(lines[-1], rf"^  Free room on the volume of {self.store}: [0-9]+\.[0-9] GB\.$")
        # Every finished output has its link, Nix's own; no feature-set link
        # was written, since not every set is built.
        links = self.links()
        self.assertEqual(links, self.expected_links([self.en, self.ja], finished=False))
        calls = self.calls()
        self.assertIn(self.link_call(str(self.roots / self.ja["name"] / "features"), self.ja["stages"][0]["out"]), calls)
        self.assertIn(self.link_call(str(self.roots / self.en["name"] / "stage-1-of-3"), self.en["stages"][0]["out"]), calls)

    def test_same_command_again_builds_what_is_left_and_prints_the_paths(self):
        self.assertEqual(self.features(STAND_IN_FAILS="en-2").returncode, 1)
        (self.home / "mended").touch()

        result = self.features(STAND_IN_FAILS="en-2")

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout, f"{self.en['stages'][-1]['out']}\n{self.ja['stages'][-1]['out']}\n")
        self.assertEqual(
            [line for line in result.stderr.splitlines() if line.startswith("building ")],
            [f"building '{stage['derivation']}'..." for stage in self.en["stages"][1:]],
        )
        self.assertEqual(self.links(), self.expected_links([self.en, self.ja]))

    def test_nix_that_ends_with_0_while_a_set_is_not_built_is_no_success(self):
        (self.home / "ends-with-0").touch()

        result = self.features(STAND_IN_FAILS="en-2")

        self.assertEqual(result.returncode, 1)
        self.assertEqual(result.stdout, "")
        self.assertIn("Not every feature set is built", result.stderr)

    def test_nix_that_fails_with_every_set_built_is_no_success_and_is_said(self):
        # A file that appears at feature-set while the stages are built.
        program = self.start(STAND_IN_WAITS="en-3")
        self.wait_until("waiting", program)
        (self.roots / "feature-set").write_text("in the way")
        (self.home / "release").touch()
        out, err = program.communicate()

        self.assertEqual(program.returncode, 1, err)
        self.assertEqual(out, "")
        self.assertIn("cannot create symlink", err)
        self.assertTrue(
            err.endswith("Every feature set is built, and Nix ended with the status 1; it says why above.\n"), err
        )

    def test_one_feature_set_is_spoken_of_as_one(self):
        self.sets = self.write_sets([self.en])

        result = self.features()

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn(f"mww-features: 1 feature set, links in {self.roots}\n", result.stderr)
        self.assertTrue(result.stderr.endswith("The feature set is built.\n"), result.stderr)
        self.assertEqual(result.stdout, f"{self.en['stages'][-1]['out']}\n")

    # ── Notes before the hours ───────────────────────────────────────────────

    def note_lines(self, result: subprocess.CompletedProcess) -> list[str]:
        return [line for line in result.stderr.splitlines() if line.startswith("Note: ")]

    # The three notes of a corpus that is not in the store and that a
    # derivation builds, by what Nix says of that derivation: no hash fixes
    # its output, a hash does, and Nix does not say. Each names its feature
    # sets where the braces are.
    BUILT_NOW = (
        "Note: the corpus of {} is not in the store yet. Nix builds it now, as a part of this build. Where that "
        "means generating speech, the pieces it is generated in get no links: after an interruption, a garbage "
        "collection removes the pieces that were finished. For a corpus of mkTtsCorpus, stop now (Ctrl-C costs "
        "nothing yet) and run mww-speech first, which keeps every finished piece."
    )
    FIXED = (
        "Note: the corpus of {} is not in the store. It is fixed by its hash, so Nix brings exactly that corpus "
        "into the store as a part of this build, or stops with what its derivation says (a corpus that was "
        "imported by hand says there how to import it again)."
    )
    NOT_SAID = "Note: the corpus of {} is not in the store. Nix will try to build it as a part of this build."
    # And the note of one that is a folder which was copied into the store.
    COPIED = (
        "Note: the corpus of {} is not in the store, and it is a folder that was copied there, which no build "
        "brings back: Nix will say that it is missing. Evaluating the training copies it again (nix run does)."
    )

    def test_corpus_that_is_not_built_and_set_in_a_single_stage_are_noted(self):
        result = self.features()

        self.assertEqual(
            self.note_lines(result),
            [
                "Note: feature set 2 is extracted in a single stage. An interruption loses all of such a "
                "feature set; its link keeps it in every collection that starts after it is finished.",
                "Note: the corpus of feature set 1 is not in the store yet. Nix builds it now, as a part of "
                "this build. Where that means generating speech, the pieces it is generated in get no links: "
                "after an interruption, a garbage collection removes the pieces that were finished. For a "
                "corpus of mkTtsCorpus, stop now (Ctrl-C costs nothing yet) and run mww-speech first, which "
                "keeps every finished piece.",
            ],
        )
        self.assertEqual(self.note_lines(result)[1], self.BUILT_NOW.format("feature set 1"))
        # The notes stand before Nix is asked to build.
        self.assertLess(result.stderr.index("Note: "), result.stderr.index("Every link is in place"))
        self.assertLess(result.stderr.index("Every link is in place"), result.stderr.index("building '"))

    # What the program says before the build, of what the links are enough
    # for.
    BEFORE_THE_BUILD = (
        "Every link is in place: a garbage collection that starts after a stage is finished keeps that stage. Of "
        "the stages, an interruption loses at most the one in progress of each feature set; only a garbage "
        "collection that is running at that moment can also take stages that were finished since it started. The "
        "same command continues after the last stage that is in the store.\n"
    )

    def test_line_before_the_build_says_which_collection_the_links_are_enough_for(self):
        result = self.features()

        # A collection that was under way when a stage was finished may have
        # read the links before that: the line says what such a one can
        # take, and names no number of stages for it. Beside a Nix that an
        # earlier run left building, an interruption loses nothing. And the
        # line is about the stages: of a corpus that Nix builds in the same
        # run, the note above it speaks (FeaturesWithNixTests has a run in
        # which a piece of one is lost).
        self.assertIn(
            "\nEvery link is in place: a garbage collection that starts after a stage is finished keeps that "
            "stage. Of the stages, an interruption loses at most the one in progress of each feature set; only a "
            "garbage collection that is running at that moment can also take stages that were finished since it "
            "started. The same command continues after the last stage that is in the store.\n",
            result.stderr,
        )
        self.assertEqual(result.stderr.count(self.BEFORE_THE_BUILD), 1)

    # A corpus that a hash fixes (a download, or one that was imported by its
    # hash) comes back the same, or Nix stops with what the corpus's
    # derivation says. Of one that no hash fixes, the note says what holds if
    # it is generated speech. Nix is asked which kind it is.

    def test_corpus_that_a_hash_fixes_is_noted_as_one_that_nix_brings_in_the_same(self):
        de = self.feature_set("de", stages=3, corpus="fixed")
        self.sets = self.write_sets([de])

        result = self.features()

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(
            self.note_lines(result),
            [
                "Note: the corpus of feature set 1 is not in the store. It is fixed by its hash, so Nix brings "
                "exactly that corpus into the store as a part of this build, or stops with what its derivation "
                "says (a corpus that was imported by hand says there how to import it again)."
            ],
        )
        self.assertEqual(self.note_lines(result), [self.FIXED.format("feature set 1")])
        # Nix was asked once, about the derivation and with nothing to
        # fetch, when every link was made and the build was not started.
        self.assertEqual(self.binding_calls(), [self.binding_call("outputHash", de["corpus"]["derivation"])])
        story = self.story()
        self.assertEqual(
            story[story.index("build") - 2:][:3], [self.link_in(de, "stage-3-of-3"), "binding outputHash", "build"]
        )

    def test_corpus_that_is_missing_beside_its_plan_gets_the_note_of_one_that_is_not_in_the_store_and_no_other(self):
        # A state that no store of Nix has: a plan refers to its corpus and
        # every stage but the last to its plan (nix/generated-features.nix),
        # so Nix removes no corpus before what was made from it. The
        # stand-in has it all the same. Seven corpora that are missing, one
        # of each kind with nothing made from it and one of each beside its
        # plan, and a copied one beside its plan and its first stage.
        sets = [self.en] + [
            self.feature_set(label, stages=3, corpus=corpus)
            for label, corpus in (
                ("de", "fixed"), ("fr", "structured"), ("es", "derivation"), ("it", "fixed"), ("nl", "structured"),
                ("pt", "copied"),
            )
        ]
        self.sets = self.write_sets(sets)
        (self.home / "valid").write_text(f"{self.sets}\n", encoding="utf-8")
        self.built(*(one["plan"]["out"] for one in sets[3:]), sets[6]["stages"][0]["out"])

        result = self.features()

        self.assertEqual(result.returncode, 0, result.stderr)
        # What is made from a corpus changes nothing of what is said of it:
        # the same note as for one of which nothing is made, and no other.
        self.assertEqual(
            self.note_lines(result),
            [
                self.BUILT_NOW.format("feature sets 1 and 4"),
                self.FIXED.format("feature sets 2 and 5"),
                self.NOT_SAID.format("feature sets 3 and 6"),
                self.COPIED.format("feature set 7"),
            ],
        )
        # Nothing is offered that deletes what was made.
        for words in ("delete", "remove the links", "made from it", "again now", "Generated speech"):
            self.assertNotIn(words, result.stderr)

    def test_corpus_of_which_nix_does_not_say_whether_a_hash_fixes_it_is_noted_with_what_is_known(self):
        fixed = self.feature_set("de", stages=3, corpus="fixed")
        structured = self.feature_set("fr", stages=3, corpus="structured")
        # A derivation that the stand-in has no file of: Nix ends with the
        # same status for one that it cannot read as for one that no hash
        # fixes.
        unread = json.loads(json.dumps(self.en))
        unread["corpus"]["derivation"] = self.place("en", "another corpus.drv", "tts-en-100.drv")
        for case, one, fails_at, asked in (
            # A hash fixes it, and Nix answers as for one that is generated.
            ("structured attributes", structured, None, ["outputHash", "name"]),
            ("a derivation that Nix cannot read", unread, None, ["outputHash", "name"]),
            ("a status that is neither a yes nor a no", fixed, "outputHash", ["outputHash"]),
            ("no answer to the second question", self.en, "name", ["outputHash", "name"]),
        ):
            with self.subTest(case=case):
                self.sets = self.write_sets([one])
                self.anew()

                result = self.features(**({"STAND_IN_FAILS_AT_BINDING": fails_at} if fails_at else {}))

                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(
                    self.note_lines(result),
                    [
                        "Note: the corpus of feature set 1 is not in the store. Nix will try to build it as a part "
                        "of this build."
                    ],
                )
                self.assertEqual(self.note_lines(result), [self.NOT_SAID.format("feature set 1")])
                self.assertEqual(
                    self.binding_calls(), [self.binding_call(binding, one["corpus"]["derivation"]) for binding in asked]
                )

    def test_question_about_a_corpus_that_cannot_be_started_leaves_the_note_and_the_run_goes_on(self):
        self.sets = self.write_sets([self.en])
        program = self.start(front=COMMANDS_WATCHED, FRONT_AT="binding outputHash", FRONT_DOES="start is refused")
        out, err = self.end_of(program)

        self.assertEqual(program.returncode, 0, err)
        self.assertEqual(out, f"{self.en['stages'][-1]['out']}\n")
        self.assertEqual(
            [line for line in err.splitlines() if line.startswith("Note: ")], [self.NOT_SAID.format("feature set 1")]
        )
        self.assertNotIn("could not be started", err)
        self.assertNotIn("Traceback", err)

    def test_nix_is_asked_once_about_each_derivation_of_a_corpus_that_is_missing_and_about_no_other(self):
        de = self.feature_set("de", stages=1, corpus="fixed")
        # A corpus that is in the store, and one whose feature set is built.
        fr = self.feature_set("fr", stages=1, corpus="fixed")
        es = self.feature_set("es", stages=1, corpus="derivation")
        # Two corpora that are two outputs of one derivation.
        it = self.feature_set("it", stages=1, corpus="fixed")
        nl = self.feature_set("nl", stages=1, corpus="fixed")
        nl["corpus"]["derivation"] = it["corpus"]["derivation"]
        self.sets = self.write_sets([self.en, self.ja, de, fr, es, it, nl])
        self.built(fr["corpus"]["out"], es["stages"][0]["out"])

        result = self.features()

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(
            self.binding_calls(),
            [
                # No hash fixes the first: Nix says no, and shows that it
                # can read the derivation.
                self.binding_call("outputHash", self.en["corpus"]["derivation"]),
                self.binding_call("name", self.en["corpus"]["derivation"]),
                self.binding_call("outputHash", de["corpus"]["derivation"]),
                self.binding_call("outputHash", it["corpus"]["derivation"]),
            ],
        )
        self.assertEqual(
            self.note_lines(result),
            [
                "Note: feature sets 2, 3, 4, 6 and 7 are each extracted in a single stage. An interruption loses "
                "all of such a feature set; its link keeps it in every collection that starts after it is finished.",
                self.BUILT_NOW.format("feature set 1"),
                self.FIXED.format("feature sets 3, 6 and 7"),
            ],
        )

    def test_signal_while_nix_is_asked_about_a_corpus_ends_that_nix_and_the_program_between_two_steps(self):
        for binding, number in (("outputHash", signal.SIGINT), ("name", signal.SIGTERM)):
            with self.subTest(binding=binding):
                self.anew()
                program = self.start(front=COMMANDS_WATCHED, STAND_IN_WAITS_AT_BINDING=binding)
                self.wait_until("waiting-at-binding", program)

                program.send_signal(number)
                out, err = self.end_of(program)

                self.assertEqual(program.returncode, 128 + number, err)
                self.assertEqual(out, "")
                self.assert_nothing_is_left(err)
                self.assertEqual(self.story()[-2:], [f"binding {binding}", f"{number.name} at binding {binding}"])
                # The program ended there: it asked nothing further, said
                # no note of what that Nix had not answered, and built
                # nothing.
                self.assertEqual(self.started()[-1], f"binding {binding}")
                self.assertNotIn("Note:", err)
                self.assertTrue(err.endswith("Interrupted before anything was built.\n"), err)
                self.assertEqual(self.build_records(), [])

    def test_copied_corpus_that_is_gone_is_noted(self):
        (self.home / "valid").write_text(f"{self.sets}\n", encoding="utf-8")

        result = self.features(STAND_IN_FAILS="ja-1")

        self.assertIn(
            "Note: the corpus of feature set 2 is not in the store, and it is a folder that was copied there, "
            "which no build brings back: Nix will say that it is missing. Evaluating the training copies it "
            "again (nix run does).\n",
            result.stderr,
        )
        # No build brings it back, so it is not among the corpora that Nix
        # is said to generate now: that is the first feature set's alone.
        self.assertEqual(result.stderr.count("is not in the store yet"), 1)
        self.assertIn("Note: the corpus of feature set 1 is not in the store yet.", result.stderr)
        # And the log that is named is that of the stage: a copied corpus
        # has none.
        self.assertEqual(result.returncode, 1)
        self.assertIn(
            "  The log of what stopped in feature set 2, if it was started: "
            f"nix log {self.ja['stages'][0]['derivation']}\n",
            result.stderr,
        )

    def test_each_note_names_the_feature_sets_it_is_about_and_no_other(self):
        de = self.feature_set("de", stages=1, corpus="derivation")
        fr = self.feature_set("fr", stages=1, corpus=None)
        self.sets = self.write_sets([self.en, self.ja, de, fr])
        # The copied corpus of the second feature set is gone.
        (self.home / "valid").write_text(f"{self.sets}\n", encoding="utf-8")

        result = self.features()

        self.assertEqual(
            self.note_lines(result),
            [
                "Note: feature sets 2, 3 and 4 are each extracted in a single stage. An interruption loses all "
                "of such a feature set; its link keeps it in every collection that starts after it is finished.",
                self.BUILT_NOW.format("feature sets 1 and 3"),
                "Note: the corpus of feature set 2 is not in the store, and it is a folder that was copied "
                "there, which no build brings back: Nix will say that it is missing. Evaluating the training "
                "copies it again (nix run does).",
                "Note: the corpus of feature set 4 is not one path of the store that its stages depend on, so "
                "it gets no link. Keep that corpus yourself for as long as its stages are being built.",
            ],
        )

    def test_feature_set_that_is_built_gets_no_note(self):
        plain = self.feature_set("plain", stages=2, corpus=None)
        single = self.feature_set("single", stages=1, corpus="derivation")
        self.sets = self.write_sets([plain, single])
        # Only the last stage of each is in the store: no corpus, no plan.
        (self.home / "valid").write_text(f"{self.sets}\n", encoding="utf-8")
        self.built(plain["stages"][-1]["out"], single["stages"][-1]["out"])

        result = self.features()

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.note_lines(result), [])

    def test_fewer_builds_at_a_time_than_sets_that_are_left_is_noted(self):
        note = (
            "Note: Nix runs 1 build at a time here (max-jobs), so the 2 feature sets that are left are not all "
            "extracted side by side. They are with NIX_CONFIG='max-jobs = 2' in front of the command."
        )

        self.assertIn(note, self.note_lines(self.features(STAND_IN_MAX_JOBS="1")))

    def test_note_about_the_builds_at_a_time_counts_the_sets_that_are_left_and_not_all(self):
        # Three feature sets, of which one is built: two are left, and two
        # builds at a time are enough for them.
        de = self.feature_set("de", stages=1, corpus="derivation")
        self.sets = self.write_sets([self.en, self.ja, de])
        self.built(self.ja["stages"][0]["out"])

        result = self.features(STAND_IN_MAX_JOBS="1")

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn(
            "Note: Nix runs 1 build at a time here (max-jobs), so the 2 feature sets that are left are not all "
            "extracted side by side. They are with NIX_CONFIG='max-jobs = 2' in front of the command.",
            self.note_lines(result),
        )

    def test_question_about_the_builds_at_a_time_that_cannot_be_started_is_no_failure(self):
        # The note is advice. A run that cannot ask for it builds all the same.
        program = self.start(front=COMMANDS_WATCHED, FRONT_AT="jobs", FRONT_DOES="start is refused")
        out, err = self.end_of(program)

        self.assertEqual(program.returncode, 0, err)
        self.assertIn("jobs", self.started())
        self.assertNotIn("max-jobs", err)
        self.assertNotIn("could not be started", err)
        self.assertEqual(out, f"{self.en['stages'][-1]['out']}\n{self.ja['stages'][-1]['out']}\n")

    def test_as_many_builds_at_a_time_as_sets_that_are_left_is_not_noted(self):
        result = self.features(STAND_IN_MAX_JOBS="2")

        self.assertIn(["nix", "config", "show", "max-jobs"], self.calls())
        self.assertNotIn("max-jobs", result.stderr)

    def test_builds_at_a_time_are_counted_against_the_sets_that_are_left_and_not_against_all(self):
        de = self.feature_set("de", stages=1, corpus="derivation")
        self.sets = self.write_sets([self.en, self.ja, de])
        self.built(self.ja["stages"][0]["out"])

        result = self.features(STAND_IN_MAX_JOBS="2")

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn(["nix", "config", "show", "max-jobs"], self.calls())
        self.assertNotIn("max-jobs", result.stderr)

    def test_answer_about_the_builds_at_a_time_that_is_no_number_is_not_noted(self):
        result = self.features(STAND_IN_MAX_JOBS="auto")

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout, f"{self.en['stages'][-1]['out']}\n{self.ja['stages'][-1]['out']}\n")
        self.assertNotIn("max-jobs", result.stderr)
        self.assertNotIn("Traceback", result.stderr)

    def test_one_set_that_is_left_is_not_noted_and_nix_is_not_asked(self):
        self.built(self.ja["stages"][0]["out"])

        result = self.features(STAND_IN_MAX_JOBS="1")

        self.assertNotIn("max-jobs", result.stderr)
        self.assertNotIn(["nix", "config", "show", "max-jobs"], self.calls())

    def test_names_that_are_not_of_this_training_are_noted_and_links_of_other_programs_are_not(self):
        self.roots.mkdir()
        (self.roots / "another training").mkdir()
        (self.roots / "another training" / "stage-1-of-2").symlink_to(
            f"{self.store}/{digest('other')}-generated-features-1-of-2"
        )
        (self.roots / "feature-set-2").symlink_to(f"{self.store}/{digest('third')}-generated-features")
        # mww-speech's links, where the two programs share a folder.
        (self.roots / f"{digest('piece')}-tts-en-piper-0").symlink_to(f"{self.store}/{digest('piece out')}-tts-en-piper-0")
        (self.roots / "corpus").symlink_to(f"{digest('speech')}-tts-en-100")
        (self.roots / "a file").write_text("")
        # A link that Nix did not write: it leads out of the store.
        (self.roots / "feature-set-7").symlink_to(self.folder / "elsewhere")

        result = self.features()

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(
            self.note_lines(result)[-1],
            f"Note: 2 names in {self.roots} are not of this training (another training, or this one before its "
            "corpus or its settings changed): another training, feature-set-2. What their links lead to stays "
            "in the store, tens of gigabytes for a large corpus. Delete them when those features are no longer "
            "needed.",
        )

    def test_folders_of_the_user_in_the_folder_of_the_links_are_not_spoken_of(self):
        # --roots is not always a folder of its own. What holds no link of a
        # feature set keeps nothing in the store, and is nobody's to delete.
        self.roots.mkdir()
        for name in (".git", "docs", "recordings backup", "empty"):
            (self.roots / name).mkdir()
        (self.roots / "docs" / "a file").write_text("kept")
        # A link under one of the program's names that leads elsewhere, and
        # a link into the store under a name of the user's own.
        (self.roots / "recordings backup" / "corpus").symlink_to(self.folder / "elsewhere")
        (self.roots / ".git" / "result").symlink_to(f"{self.store}/{digest('result')}-something")

        result = self.features()

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertNotIn("not of this training", result.stderr)

    def test_folder_of_the_links_that_may_be_written_and_not_listed_is_used_all_the_same(self):
        # What else lies in the folder is looked at for a note alone. A
        # folder that does not show it gets every link, and no note.
        self.roots.mkdir()
        self.roots.chmod(0o311)
        self.addCleanup(self.roots.chmod, 0o755)

        result = self.features()
        self.roots.chmod(0o755)

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertNotIn("Traceback", result.stderr)
        self.assertNotIn("not of this training", result.stderr)
        self.assertTrue(result.stderr.endswith("All 2 feature sets are built.\n"), result.stderr)
        self.assertEqual(self.links(), self.expected_links([self.en, self.ja]))

    def test_folder_of_the_user_in_the_folder_of_the_links_that_may_not_be_read_is_passed_over(self):
        other = self.roots / "something of the user"
        other.mkdir(parents=True)
        other.chmod(0)
        self.addCleanup(other.chmod, 0o755)

        result = self.features()
        other.chmod(0o755)

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertNotIn("Traceback", result.stderr)
        self.assertNotIn("not of this training", result.stderr)
        self.assertTrue(result.stderr.endswith("All 2 feature sets are built.\n"), result.stderr)
        self.assertEqual(list(other.iterdir()), [])

    def test_links_that_nix_wrote_for_other_feature_sets_are_noted_until_it_writes_them_anew(self):
        # The folder was used for a training whose corpus or settings have
        # changed since: feature-set and feature-set-1 still lead to its
        # last stages, which hold everything, and keep them.
        earlier = [f"{self.store}/{digest('earlier', name)}-generated-features" for name in ("en", "ja")]
        self.roots.mkdir()
        (self.roots / "feature-set").symlink_to(earlier[0])
        (self.roots / "feature-set-1").symlink_to(earlier[1])
        (self.roots / "tts-en-100-earlier").mkdir()
        (self.roots / "tts-en-100-earlier" / "features").symlink_to(earlier[0])

        result = self.features(STAND_IN_FAILS="en-2")

        self.assertEqual(result.returncode, 1)
        self.assertEqual(
            self.note_lines(result)[-1],
            f"Note: 3 names in {self.roots} are not of this training (another training, or this one before its "
            "corpus or its settings changed): feature-set, feature-set-1, tts-en-100-earlier. What their links "
            "lead to stays in the store, tens of gigabytes for a large corpus. Delete them when those features "
            "are no longer needed. Nix writes feature-set and feature-set-1 anew only when this run has built "
            "every feature set; until then they keep what they lead to.",
        )
        # The run did not finish, so they are as they were.
        self.assertEqual([os.readlink(self.roots / name) for name in ("feature-set", "feature-set-1")], earlier)

        (self.home / "mended").touch()
        again = self.features(STAND_IN_FAILS="en-2")
        self.assertEqual(again.returncode, 0, again.stderr)
        self.assertEqual(self.links()["feature-set"], self.en["stages"][-1]["out"])
        self.assertEqual(self.links()["feature-set-1"], self.ja["stages"][-1]["out"])
        # They are this training's now; the folder of the other one is not.
        self.assertEqual(
            self.note_lines(self.features())[-1],
            f"Note: 1 name in {self.roots} is not of this training (another training, or this one before its "
            "corpus or its settings changed): tts-en-100-earlier. What their links lead to stays in the store, "
            "tens of gigabytes for a large corpus. Delete them when those features are no longer needed.",
        )

    def test_one_link_that_nix_wrote_for_another_feature_set_is_spoken_of_as_one(self):
        self.roots.mkdir()
        # The second feature set is the one of this training already.
        (self.roots / "feature-set").symlink_to(f"{self.store}/{digest('earlier')}-generated-features")
        (self.roots / "feature-set-1").symlink_to(self.ja["stages"][-1]["out"])

        result = self.features(STAND_IN_FAILS="en-2")

        self.assertTrue(
            self.note_lines(result)[-1].endswith(
                "): feature-set. What their links lead to stays in the store, tens of gigabytes for a large "
                "corpus. Delete them when those features are no longer needed. Nix writes feature-set anew only "
                "when this run has built every feature set; until then it keeps what it leads to."
            ),
            result.stderr,
        )

    def test_three_links_that_nix_writes_anew_are_all_named(self):
        de = self.feature_set("de", stages=1, corpus="derivation")
        self.sets = self.write_sets([self.en, self.ja, de])
        self.roots.mkdir()
        for name in ("feature-set", "feature-set-1", "feature-set-2"):
            (self.roots / name).symlink_to(f"{self.store}/{digest('earlier', name)}-generated-features")

        result = self.features(STAND_IN_FAILS="en-2")

        self.assertTrue(
            self.note_lines(result)[-1].endswith(
                "): feature-set, feature-set-1, feature-set-2. What their links lead to stays in the store, tens "
                "of gigabytes for a large corpus. Delete them when those features are no longer needed. Nix writes "
                "feature-set, feature-set-1 and feature-set-2 anew only when this run has built every feature "
                "set; until then they keep what they lead to."
            ),
            result.stderr,
        )

    # ── What is refused before anything is changed ───────────────────────────

    def assert_refused(self, result: subprocess.CompletedProcess, message: str) -> None:
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertEqual(result.stdout, "")
        self.assertEqual(result.stderr, message)
        self.assertEqual(self.calls(), [])
        self.assertFalse(self.roots.exists())

    def test_roots_missing_empty_twice_or_followed_by_an_option_is_refused(self):
        none = "--roots needs a folder, and none was given. Name the one that receives the links: --roots DIR\n"
        for arguments, message in (
            ((), "--roots is required.\n"),
            (("--roots",), none),
            (("--roots", ""), none),
            (
                ("--roots", "--help"),
                "--roots needs a folder, and the next word is the option --help. "
                "(For a folder whose name starts with --, write ./--help.)\n",
            ),
            (("--roots", str(self.roots), "--roots", str(self.roots)), "--roots was given twice. It takes one folder.\n"),
        ):
            with self.subTest(arguments=arguments):
                self.assert_refused(self.run_program(*arguments), message)

    def test_help_is_printed_and_an_unknown_argument_is_refused(self):
        result = self.run_program("--help")
        self.assertEqual((result.returncode, result.stderr), (0, ""))
        self.assertTrue(result.stdout.startswith("Usage: mww-features --roots DIR\n"), result.stdout)
        usage = result.stdout
        self.assertEqual(self.run_program("-h").stdout, usage)
        # Which links a folder gets: a corpus that is no single path of the
        # store that the stages depend on gets none, and a run says so in
        # its note.
        self.assertIn(
            "Receives a folder for every feature set, with a link to its plan, to every one of its stages, and to "
            "its corpus where that is one path of the store that its stages depend on. A feature set in a single "
            "stage has no plan, and the link `features` for its one stage.",
            " ".join(usage.split()),
        )
        # What the links are enough for: a collection that was under way
        # when a stage was finished may have read them before that.
        self.assertIn(
            "The links are made before anything is built, so a garbage collection that starts after a stage is "
            "finished keeps that stage, whatever has happened to this program.",
            " ".join(usage.split()),
        )
        # And where the same command goes on: after the last stage that is
        # in the store, whatever became of the ones before it.
        self.assertTrue(
            " ".join(usage.split()).endswith(
                " A stage that is already in /nix/store is not built again: after an interruption, a crash or a "
                "reboot the same command continues after the last stage of each feature set that is in the store."
            ),
            usage,
        )

        for word in ("--root", "--sets", "feature-roots"):
            with self.subTest(word=word):
                self.assert_refused(
                    self.run_program("--roots", str(self.roots), word), f"Unknown argument: {word}\n{usage}"
                )

    def test_help_behind_the_folder_is_the_help_and_nothing_is_begun(self):
        result = self.run_program("--roots", str(self.roots), "--help")

        self.assertEqual((result.returncode, result.stderr), (0, ""))
        self.assertTrue(result.stdout.startswith("Usage: mww-features --roots DIR\n"), result.stdout)
        self.assertEqual(result.stdout, self.run_program("--help").stdout)
        self.assertEqual(self.calls(), [])
        self.assertFalse(self.roots.exists())

    def test_help_to_a_reader_that_is_gone_ends_with_0_and_without_a_word_of_python(self):
        # `mww-features --help | true`, or a reader that takes the first
        # line and leaves.
        reading, writing = os.pipe()
        os.close(reading)
        with signals_wait():
            program = subprocess.Popen(
                self.command("--help"), stdout=writing, stderr=subprocess.PIPE, encoding="utf-8",
                env=self.environment, preexec_fn=default_signals,
            )
            self.addCleanup(self.end, program)
        os.close(writing)
        _, err = program.communicate(timeout=60)

        self.assertEqual((program.returncode, err), (0, ""))

    def test_folder_whose_name_starts_with_one_dash_is_a_folder_and_no_option(self):
        # Two dashes make the next word an option, as for mww-speech.
        roots = self.folder / "-x"

        result = self.run_program("--roots", "-x", cwd=self.folder, STAND_IN_ROOTS=str(roots))

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(os.readlink(roots / "feature-set"), self.en["stages"][-1]["out"])
        self.assertEqual(os.readlink(roots / self.ja["name"] / "features"), self.ja["stages"][-1]["out"])

    def test_program_without_a_training_says_so(self):
        result = subprocess.run(
            [sys.executable, "-I", str(PROGRAM), "--roots", str(self.roots)],
            capture_output=True, encoding="utf-8", check=False, env=self.environment, preexec_fn=default_signals,
        )

        self.assert_refused(
            result,
            "This mww-features belongs to no training, so it has no feature set to build. "
            "Run the one of your training: `extract` of mkTraining's result.\n",
        )

    def test_file_that_does_not_name_feature_sets_is_refused(self):
        def changed(change) -> str:
            content = {"sets": [json.loads(json.dumps(self.en)), json.loads(json.dumps(self.ja))]}
            change(content)
            return json.dumps(content)

        def without_stages(content):
            content["sets"][1]["stages"] = []

        def outside(content):
            content["sets"][0]["stages"][1]["out"] = "/somewhere/else/generated-features-2-of-3"

        def below(content):
            content["sets"][0]["corpus"]["out"] += "/samples"

        def named_as_a_path(content):
            content["sets"][0]["name"] = "../elsewhere"

        def same_name(content):
            content["sets"][1]["name"] = content["sets"][0]["name"]

        def no_derivation(content):
            del content["sets"][0]["plan"]["derivation"]

        def derivation_outside(content):
            content["sets"][0]["plan"]["derivation"] = "/somewhere/else/generated-features-plan.drv"

        def not_a_set(content):
            content["sets"][1] = "generated-features"

        def not_an_output(content):
            content["sets"][0]["stages"][2] = content["sets"][0]["stages"][2]["out"]

        def out_that_is_no_text(content):
            content["sets"][0]["stages"][1]["out"] = 7

        def derivation_that_is_no_text(content):
            content["sets"][0]["corpus"]["derivation"] = [content["sets"][0]["corpus"]["derivation"]]

        def named(name):
            def change(content):
                content["sets"][1]["name"] = name

            return change

        def a_link_of_the_folder(name) -> str:
            return f"feature set 2 is named {name}, which is the name of a link in the folder of --roots"

        for case, text, what in (
            ("no JSON", "sets", "it is not JSON"),
            ("no list", json.dumps({"sets": {}}), "it lists no feature set"),
            ("no set", json.dumps({"sets": []}), "it lists no feature set"),
            # The feature sets themselves where the file begins, with nothing
            # that says "sets" around them; and a text alone.
            ("a list", json.dumps([self.en, self.ja]), "it lists no feature set"),
            ("a text", json.dumps("sets"), "it lists no feature set"),
            ("no text", changed(out_that_is_no_text), f"stage 2 of feature set 1 is not a path in {self.store}"),
            (
                "derivation that is no text",
                changed(derivation_that_is_no_text),
                f"the derivation of the corpus of feature set 1 is not a path in {self.store}",
            ),
            ("not a set", changed(not_a_set), "feature set 2 is not written as a feature set"),
            ("no stage", changed(without_stages), "feature set 2 has no stage"),
            ("not an output", changed(not_an_output), "stage 3 of feature set 1 is not written as an output"),
            ("outside", changed(outside), f"stage 2 of feature set 1 is not a path in {self.store}"),
            ("below", changed(below), f"the corpus of feature set 1 is not a path in {self.store}"),
            ("name", changed(named_as_a_path), "feature set 1 has no name that a folder can carry"),
            ("a dot", changed(named(".")), "feature set 2 has no name that a folder can carry"),
            ("two dots", changed(named("..")), "feature set 2 has no name that a folder can carry"),
            ("no name", changed(named("")), "feature set 2 has no name that a folder can carry"),
            ("same name", changed(same_name), f"two feature sets are named {self.en['name']}"),
            ("sets.json", changed(named("sets.json")), a_link_of_the_folder("sets.json")),
            ("feature-set", changed(named("feature-set")), a_link_of_the_folder("feature-set")),
            ("feature-set-12", changed(named("feature-set-12")), a_link_of_the_folder("feature-set-12")),
            # macOS keeps one name for both spellings.
            ("Feature-Set-1", changed(named("Feature-Set-1")), a_link_of_the_folder("Feature-Set-1")),
            ("no derivation", changed(no_derivation), "the plan or a stage of feature set 1 names no derivation"),
            (
                "derivation outside",
                changed(derivation_outside),
                f"the derivation of the plan of feature set 1 is not a path in {self.store}",
            ),
        ):
            with self.subTest(case=case):
                file = self.store / f"{digest(case)}-mww-feature-sets.json"
                file.write_text(text)
                self.assert_refused(
                    self.run_program("--roots", str(self.roots), sets=str(file)),
                    f"{file} does not name the feature sets of a training ({what}). mww-features is started "
                    "by `extract` of mkTraining's result, which writes that file.\n",
                )

    def test_name_that_only_resembles_a_link_of_the_folder_is_the_name_of_a_feature_set(self):
        for en, ja in (("feature-set-0", "sets.json.old"), ("feature-set-01", "feature-sets")):
            with self.subTest(names=(en, ja)):
                sets = self.write_sets([dict(self.en, name=en), dict(self.ja, name=ja)])

                result = self.run_program("--roots", str(self.roots), sets=sets)

                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(
                    [sorted(path.name for path in (self.roots / name).iterdir()) for name in (en, ja)],
                    [["corpus", "plan", "stage-1-of-3", "stage-2-of-3", "stage-3-of-3"], ["corpus", "features"]],
                )

    def test_name_that_starts_with_a_dot_is_the_name_of_a_feature_set(self):
        # Nix names the copy of a folder after the folder: .generated_samples
        # gives a store path, and so a feature set, with that name.
        hidden = f".generated_samples-{Path(self.ja['stages'][-1]['out']).name[:32]}"
        sets = self.write_sets([self.en, dict(self.ja, name=hidden)])

        result = self.run_program("--roots", str(self.roots), sets=sets)

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(sorted(path.name for path in (self.roots / hidden).iterdir()), ["corpus", "features"])
        self.assertIn(f"── feature set 2 of 2 · {hidden}: built\n", result.stderr)

    def test_file_of_the_sets_that_cannot_be_read_is_refused(self):
        missing = f"{self.store}/{digest('missing')}-mww-feature-sets.json"

        self.assert_refused(
            self.run_program("--roots", str(self.roots), sets=missing),
            f"{missing} cannot be read: No such file or directory.\n",
        )

    def test_what_is_in_the_way_is_reported_all_at_once_and_nothing_is_changed(self):
        en, ja = self.roots / self.en["name"], self.roots / self.ja["name"]
        en.mkdir(parents=True)
        (self.roots / "feature-set").write_text("a file")
        (self.roots / "feature-set-1").mkdir()
        (self.roots / "sets.json").symlink_to(self.folder / "elsewhere")
        (en / "corpus").symlink_to("../relative")
        (en / "stage-2-of-3").mkdir()
        (en / "plan.new").symlink_to(self.en["stages"][0]["out"])
        ja.write_text("a file")
        # What is no hindrance: links into the store, whatever they lead to.
        (en / "stage-1-of-3").symlink_to(f"{self.store}/{digest('old')}-generated-features-1-of-3")
        (en / "stage-3-of-3.new").symlink_to(self.en["stages"][2]["out"])
        before = self.everything_below(self.roots)

        result = self.features()

        self.assertEqual(result.returncode, 2)
        self.assertEqual(
            result.stderr,
            f"7 names in {self.roots} are in the way. mww-features writes a link under each, and what is there "
            f"is not a link into {self.store}:\n"
            f"  {self.roots}/sets.json (a link to {self.folder}/elsewhere)\n"
            f"  {self.roots}/feature-set (a file)\n"
            f"  {self.roots}/feature-set-1 (a folder)\n"
            f"  {en}/corpus (a link to ../relative)\n"
            f"  {en}/plan.new (a link to {self.en['stages'][0]['out']})\n"
            f"  {en}/stage-2-of-3 (a folder)\n"
            f"  {ja} (a file, where the folder of feature set 2 belongs)\n"
            "Move them away and run the same command again, or name another folder with --roots.\n",
        )
        self.assertEqual(result.stdout, "")
        self.assertEqual(self.calls(), [])
        self.assertEqual(self.everything_below(self.roots), before)

    def test_what_is_in_the_way_is_also_a_link_for_a_folder_a_file_for_a_new_link_and_a_link_beside_the_store(self):
        en, ja = self.roots / self.en["name"], self.roots / self.ja["name"]
        en.mkdir(parents=True)
        elsewhere = self.folder / "elsewhere"
        elsewhere.mkdir()
        # A link where the folder of a feature set belongs: its links would
        # be written through it, into another folder.
        ja.symlink_to(elsewhere)
        # A file under the name that a link has between its two steps.
        (en / "stage-1-of-3.new").write_text("a file")
        # A link into a folder whose name only begins as the store's does:
        # Nix does not replace it, and says so after the hours of the build.
        beside = f"{self.store}-old/{digest('old')}-generated-features"
        (self.roots / "feature-set").symlink_to(beside)
        before = self.everything_below(self.roots)

        result = self.features()

        self.assertEqual(result.returncode, 2)
        self.assertEqual(
            result.stderr,
            f"3 names in {self.roots} are in the way. mww-features writes a link under each, and what is there "
            f"is not a link into {self.store}:\n"
            f"  {self.roots}/feature-set (a link to {beside})\n"
            f"  {en}/stage-1-of-3.new (a file)\n"
            f"  {ja} (a link to {elsewhere}, where the folder of feature set 2 belongs)\n"
            "Move them away and run the same command again, or name another folder with --roots.\n",
        )
        self.assertEqual(self.calls(), [])
        self.assertEqual(self.everything_below(self.roots), before)
        self.assertEqual(list(elsewhere.iterdir()), [])

    def test_roots_that_cannot_be_a_folder_is_refused(self):
        self.roots.write_text("a file")

        result = self.features()

        self.assertEqual(result.returncode, 2)
        self.assertEqual(result.stderr, f"The folder {self.roots} cannot be used: File exists.\n")
        self.assertEqual(self.calls(), [])

    def test_folder_of_a_feature_set_that_cannot_be_made_is_refused_before_nix_is_asked_for_anything(self):
        # A folder of 990 characters, which can be made: the name of a
        # feature set no longer fits behind it.
        long = self.folder
        while 990 - len(str(long)) > 256:
            long = long / ("d" * 200)
        long = long / ("d" * (990 - len(str(long)) - 1))
        self.assertEqual(len(str(long)), 990)
        # And a folder that is there and takes nothing new.
        closed = self.folder / "closed"
        closed.mkdir()
        closed.chmod(0o555)
        self.addCleanup(closed.chmod, 0o755)
        for roots, reason in ((long, "File name too long"), (closed, "Permission denied")):
            with self.subTest(reason=reason):
                result = self.run_program("--roots", str(roots), STAND_IN_ROOTS=str(roots))

                self.assertEqual(result.returncode, 2, result.stderr)
                self.assertEqual(result.stdout, "")
                self.assertEqual(
                    result.stderr, f"The folder {roots / self.en['name']} cannot be used: {reason}.\n"
                )
                # Refused as a folder of --roots is that cannot be made:
                # no link was begun, and none is left half-way.
                self.assertEqual(self.calls(), [])
                self.assertEqual(list(roots.iterdir()), [])

    def started_by_a_shell(self, steps: str, *words: str, arguments: tuple[str, ...],
                           sets: str | None = None) -> subprocess.CompletedProcess:
        """The program, started by a shell that takes `steps` first, with
        `words` for them: the program is what is left of the shell."""
        return subprocess.run(
            ["/bin/sh", "-c", steps, "sh", *words, *self.command(*arguments, sets=sets)],
            capture_output=True, encoding="utf-8", check=False, env=self.environment, preexec_fn=default_signals,
        )

    def from_a_folder_that_is_gone(self, *arguments: str, sets: str | None = None) -> subprocess.CompletedProcess:
        """The program, started in a folder that is removed before it starts:
        a terminal that is still open in a work tree which was deleted."""
        gone = self.folder / "gone"
        gone.mkdir()
        result = self.started_by_a_shell(
            'cd "$1" && rmdir "$1" && shift && exec "$@"', str(gone), arguments=arguments, sets=sets
        )
        self.assertFalse(gone.exists())
        return result

    def from_a_folder_that_the_system_does_not_name(self, *arguments: str) -> subprocess.CompletedProcess:
        """The program, started in a folder below one that may be neither
        read nor passed through: the system then does not say where the
        program was started."""
        closed = self.folder / "closed above"
        (closed / "start").mkdir(parents=True, exist_ok=True)
        self.addCleanup(closed.chmod, 0o755)
        try:
            return self.started_by_a_shell(
                'cd "$1" && chmod 000 "$2" && shift && shift && exec "$@"', str(closed / "start"), str(closed),
                arguments=arguments,
            )
        finally:
            closed.chmod(0o755)

    def test_roots_that_is_named_from_a_start_folder_that_is_gone_is_refused_before_nix_is_asked_for_anything(self):
        for roots in ("links", ".", "../links"):
            with self.subTest(roots=roots):
                self.assert_refused(
                    self.from_a_folder_that_is_gone("--roots", roots),
                    f"The folder {roots} cannot be used: it is named from the folder this command was started in, "
                    "and that folder is gone. Name it in full, or start the command in another folder.\n",
                )

    def test_roots_that_is_named_in_full_is_used_though_the_start_folder_is_gone(self):
        result = self.from_a_folder_that_is_gone("--roots", str(self.roots))

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout, f"{self.en['stages'][-1]['out']}\n{self.ja['stages'][-1]['out']}\n")
        self.assertEqual(self.links(), self.expected_links([self.en, self.ja]))

    def test_roots_that_is_named_from_a_start_folder_which_the_system_does_not_name_is_refused_as_well(self):
        # Not "that folder is gone": it is there. Its name is what the
        # system does not give, and the reason is the system's.
        self.assert_refused(
            self.from_a_folder_that_the_system_does_not_name("--roots", "links"),
            "The folder links cannot be used: it is named from the folder this command was started in, and the "
            "system does not say which folder that is (Permission denied). Name it in full, or start the command "
            "in another folder.\n",
        )

        result = self.from_a_folder_that_the_system_does_not_name("--roots", str(self.roots))

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.links(), self.expected_links([self.en, self.ja]))

    def test_file_of_the_sets_that_is_named_from_a_start_folder_that_is_gone_is_refused(self):
        # Only the program of a training names that file, and in full. A
        # name that is not in full is refused as a file that cannot be read.
        self.assert_refused(
            self.from_a_folder_that_is_gone("--roots", str(self.roots), sets="sets.json"),
            "sets.json cannot be read: No such file or directory.\n",
        )

    # ── Where Nix does not do what it is asked ───────────────────────────────

    def test_link_that_nix_does_not_make_stops_the_program_before_the_build_with_what_nix_said(self):
        (self.home / "links-fail").touch()

        result = self.features()

        self.assertEqual(result.returncode, 1)
        self.assertEqual(
            result.stderr,
            f"mww-features: 2 feature sets, links in {self.roots}\n"
            f"Nix could not make the link {self.roots}/sets.json to {self.sets}:\n"
            "  error: the stand-in was told to fail\n",
        )
        self.assertEqual(self.build_records(), [])

    def test_link_of_an_unbuilt_output_that_nix_does_not_make_stops_the_program_before_the_build(self):
        result = self.features(STAND_IN_FAILS_AT_LINK="stage-2-of-3")

        # A stage without a link would be built for hours and kept by
        # nothing.
        self.assertEqual(result.returncode, 1)
        folder = self.roots / self.en["name"]
        self.assertTrue(
            result.stderr.endswith(
                f"Nix could not make the link {folder}/stage-2-of-3 to {self.sets}:\n"
                "  error: the stand-in was told to fail\n"
            ),
            result.stderr,
        )
        self.assertEqual(self.build_records(), [])
        self.assertFalse((folder / "stage-2-of-3").is_symlink())

    def test_nix_that_does_not_say_what_is_built_stops_the_program_before_the_build(self):
        (self.home / "validity-fails").touch()

        result = self.features()

        self.assertEqual(result.returncode, 1)
        self.assertTrue(
            result.stderr.endswith(
                "Nix did not say which outputs are in the store (nix-store --check-validity --print-invalid "
                "ended with 1):\n  error: the stand-in was told to fail\n"
            ),
            result.stderr,
        )
        self.assertEqual(self.build_records(), [])

    def test_nix_that_does_not_say_what_is_built_after_the_build_is_no_success(self):
        said = (
            "Nix did not say which outputs are in the store (nix-store --check-validity --print-invalid ended "
            "with 1):\n  error: the stand-in was told to fail\n"
            "So how far the feature sets are is not known. The links that were made before the build are in "
            "place; the same command says it, and continues.\n"
        )
        for case, interrupt, status in (("the build ends", False, 1), ("the build is interrupted", True, 143)):
            with self.subTest(case=case):
                for marker in ("waiting", "release", "validity-fails"):
                    (self.home / marker).unlink(missing_ok=True)
                (self.home / "valid").write_text(f"{self.sets}\n{self.ja['corpus']['out']}\n", encoding="utf-8")
                program = self.start(STAND_IN_WAITS="en-3")
                self.wait_until("waiting", program)
                (self.home / "validity-fails").touch()
                if interrupt:
                    program.send_signal(signal.SIGTERM)
                else:
                    (self.home / "release").touch()
                out, err = program.communicate(timeout=30)

                # Every feature set may be built, and nobody knows: no
                # success, and no store path for a caller to take.
                self.assertEqual(program.returncode, status, err)
                self.assertEqual(out, "")
                self.assertTrue(err.endswith(said), err)

    def test_no_nix_on_path_is_said(self):
        nowhere = str(self.folder / "nowhere")
        # Where the last entry of PATH is a file, Python reports "Not a
        # directory" in place of "No such file". Nix is in no entry of that
        # PATH either.
        for path in (nowhere, f"{nowhere}:{self.sets}"):
            with self.subTest(path=path):
                result = self.features(PATH=path)

                self.assertEqual(result.returncode, 1)
                self.assertEqual(
                    result.stderr,
                    f"mww-features: 2 feature sets, links in {self.roots}\n"
                    "nix is not on PATH. mww-features runs the Nix of this machine.\n",
                )
                self.assertEqual(self.calls(), [])

    def test_nix_that_cannot_be_started_is_said_with_the_reason(self):
        for name, mode, text, reason in (
            ("nix", 0o644, None, "Permission denied"),
            ("nix-store", 0o644, None, "Permission denied"),
            # A file that may be run and is no program.
            ("nix", 0o755, "no program\n", "Exec format error"),
        ):
            with self.subTest(name=name, reason=reason):
                self.anew()

                result = self.features(PATH=self.tools_with(name, mode, text))

                self.assertEqual(result.returncode, 1, result.stderr)
                self.assertEqual(result.stdout, "")
                self.assertEqual(
                    result.stderr,
                    f"mww-features: 2 feature sets, links in {self.roots}\n{name} could not be started: {reason}.\n",
                )
                self.assertEqual(self.build_records(), [])

    def test_build_that_cannot_be_started_is_said_and_every_link_stays_in_place(self):
        # The system has no process left for the user, as it can be at any
        # start; and a nix that was on PATH for the links and is not for
        # the build (Python says the second where the last entry of PATH is
        # no folder).
        not_on_path = "nix is not on PATH. mww-features runs the Nix of this machine.\n"
        for number, said in (
            (errno.EAGAIN, f"nix could not be started: {os.strerror(errno.EAGAIN)}.\n"),
            (errno.ENOENT, not_on_path),
            (errno.ENOTDIR, not_on_path),
        ):
            with self.subTest(error=errno.errorcode[number]):
                self.anew()
                program = self.start(
                    front=COMMANDS_WATCHED, FRONT_AT="build", FRONT_DOES="start is refused", FRONT_ERRNO=str(number),
                )
                out, err = self.end_of(program)

                self.assertEqual(program.returncode, 1, err)
                self.assertEqual(out, "")
                self.assertTrue(err.endswith(self.BEFORE_THE_BUILD + said), err)
                self.assert_nothing_is_left(err)
                self.assertEqual(self.links(), self.expected_links([self.en, self.ja], finished=False))

    def test_command_of_the_last_look_that_cannot_be_started_is_said_and_is_no_success(self):
        refused = f"could not be started: {os.strerror(errno.EAGAIN)}.\n"
        for at, said in (
            (
                "question",
                f"nix-store {refused}So how far the feature sets are is not known. The links that were made before "
                "the build are in place; the same command says it, and continues.\n",
            ),
            ("link stage-3-of-3", f"nix {refused}" + self.AFTER_TROUBLE),
        ):
            with self.subTest(at=at):
                self.anew()
                # The second time Nix is asked what is built, and the one
                # link of the last stage that Nix makes without the two
                # steps: both are of the last look.
                program = self.start(
                    front=COMMANDS_WATCHED, FRONT_AT=at, FRONT_NTH="2" if at == "question" else "1",
                    FRONT_DOES="start is refused",
                )
                out, err = self.end_of(program)

                self.assertEqual(program.returncode, 1, err)
                self.assertEqual(out, "")
                self.assertTrue(err.endswith(said), err)
                self.assert_nothing_is_left(err)

    def test_bytes_that_are_no_utf_8_in_what_nix_says_are_said_as_far_as_they_can_be(self):
        (self.home / "links-fail").touch()

        result = self.features(STAND_IN_FAILS_SAYING="fffe")

        # Each such byte is said as the sign that stands for one (U+FFFD),
        # and the program ends as it does for any link that Nix does not
        # make.
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertEqual(
            result.stderr,
            f"mww-features: 2 feature sets, links in {self.roots}\n"
            f"Nix could not make the link {self.roots}/sets.json to {self.sets}:\n"
            "  \N{REPLACEMENT CHARACTER}\N{REPLACEMENT CHARACTER}\n",
        )

    def test_name_that_is_not_ascii_in_what_nix_says_is_said_as_nix_wrote_it(self):
        # A folder with a Japanese name, and a blank in it.
        said = 'error: creating symlink "/Users/someone/特徴 の根/corpus": Permission denied'
        (self.home / "links-fail").touch()

        result = self.features(STAND_IN_FAILS_SAYING=(said + "\n").encode("utf-8").hex())

        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertEqual(
            result.stderr,
            f"mww-features: 2 feature sets, links in {self.roots}\n"
            f"Nix could not make the link {self.roots}/sets.json to {self.sets}:\n"
            f"  {said}\n",
        )
        self.assertNotIn("\N{REPLACEMENT CHARACTER}", result.stderr)

    def test_reason_that_nix_gives_is_said_also_where_nix_had_printed_something_before_it(self):
        # What Nix prints on stdout is the beginning of an answer, and the
        # reason why it did not get further is on stderr.
        for fails, said in (
            ("links-fail", f"Nix could not make the link {self.roots}/sets.json to {self.sets}:\n"),
            (
                "validity-fails",
                "Nix did not say which outputs are in the store (nix-store --check-validity --print-invalid ended "
                "with 1):\n",
            ),
        ):
            with self.subTest(fails=fails):
                self.anew()
                (self.home / fails).touch()

                result = self.features(STAND_IN_FAILS_PRINTING=self.en["stages"][0]["out"])

                self.assertEqual(result.returncode, 1, result.stderr)
                self.assertEqual(
                    result.stderr,
                    f"mww-features: 2 feature sets, links in {self.roots}\n"
                    + said
                    + "  error: the stand-in was told to fail\n",
                )

    def test_answer_about_what_is_built_that_names_something_else_is_no_answer_and_is_said(self):
        # Taken for an answer, the line would count as the one output that
        # is not built, and every output that was asked about as built.
        result = self.features(STAND_IN_ANSWERS="warning: something of its own")

        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertEqual(
            result.stderr,
            f"mww-features: 2 feature sets, links in {self.roots}\n"
            "Nix did not say which outputs are in the store (nix-store --check-validity --print-invalid ended "
            "with 0):\n  warning: something of its own\n",
        )
        self.assertEqual(self.build_records(), [])

    def test_nix_that_fails_without_a_word_is_said_to_have_said_nothing(self):
        (self.home / "validity-fails").touch()

        result = self.features(STAND_IN_FAILS_SAYING="")

        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertTrue(
            result.stderr.endswith(
                "Nix did not say which outputs are in the store (nix-store --check-validity --print-invalid "
                "ended with 1):\n  (Nix said nothing)\n"
            ),
            result.stderr,
        )

    def test_trouble_at_the_last_look_is_said_and_is_no_success(self):
        program = self.start(STAND_IN_WAITS="ja-1")
        self.wait_until("waiting", program)
        (self.home / "links-fail").touch()
        (self.home / "release").touch()
        out, err = program.communicate()

        self.assertEqual(program.returncode, 1, err)
        self.assertEqual(out, "")
        # The look stops at the first link that Nix does not make, and that
        # is the link the program names.
        story = self.story()
        self.assertEqual(
            story[story.index("build"):], ["build", "question", self.link_in(self.en, "stage-3-of-3")]
        )
        self.assertIn(
            f"Nix could not make the link {self.roots / self.en['name'] / 'stage-3-of-3'} to "
            f"{self.en['stages'][-1]['out']}:\n",
            err,
        )
        # That is the last thing said. Every feature set is built, and the
        # program says neither that nor a word about the status of Nix,
        # which ended with 0.
        self.assertTrue(err.endswith("  error: the stand-in was told to fail\n" + self.AFTER_TROUBLE), err)
        self.assertNotIn("feature sets are built.", err)
        self.assertNotIn("Every feature set is built", err)
        self.assert_no_line_says_how_far_a_feature_set_is_behind_the_build(err)

    # Where Nix did not make a link of the last look, the look stopped
    # there. The output of that link may be gone (a collection that was
    # under way can have taken it), so the program does not go on to say
    # that every finished stage is kept by its link. Nor does it say how far
    # the feature sets are: it asked that before the look, and the output
    # of that link was among those in the store.

    def assert_no_line_says_how_far_a_feature_set_is_behind_the_build(self, err: str) -> None:
        """The lines `── feature set …` are said before the build, and not
        a second time."""
        self.assertNotIn("── feature set", err[err.index(self.BEFORE_THE_BUILD) :])

    def test_interruption_with_trouble_at_the_last_look_does_not_say_that_every_finished_stage_is_kept(self):
        program = self.start(STAND_IN_WAITS="en-2")
        self.wait_until("waiting", program)
        (self.home / "links-fail").touch()

        program.send_signal(signal.SIGTERM)
        out, err = self.end_of(program)

        self.assertEqual(program.returncode, 143, err)
        self.assertEqual(out, "")
        self.assertTrue(
            err.endswith(
                "  error: the stand-in was told to fail\n"
                + self.AFTER_TROUBLE
                + "Interrupted: what the Nix of this run was building is lost.\n"
            ),
            err,
        )
        self.assertNotIn("is kept by its link", err)
        self.assert_no_line_says_how_far_a_feature_set_is_behind_the_build(err)

    def test_set_that_failed_with_trouble_at_the_last_look_does_not_say_that_every_finished_stage_is_kept(self):
        program = self.start(STAND_IN_WAITS="en-1", STAND_IN_FAILS="en-2")
        self.wait_until("waiting", program)
        (self.home / "links-fail").touch()
        (self.home / "release").touch()
        out, err = self.end_of(program)

        self.assertEqual(program.returncode, 1, err)
        self.assertEqual(out, "")
        lines = err.splitlines()
        trouble = lines.index(self.AFTER_TROUBLE.rstrip("\n"))
        # What stopped in the build is said as it is without the trouble:
        # that is about the build, which has ended.
        self.assertEqual(
            lines[trouble + 1:][:2],
            [
                "Not every feature set is built; Nix says why above.",
                "  The log of what stopped in feature set 1, if it was started: "
                f"nix log {self.en['stages'][1]['derivation']}",
            ],
        )
        self.assertNotIn("is kept by its link", err)
        self.assert_no_line_says_how_far_a_feature_set_is_behind_the_build(err)

    def test_stage_that_is_gone_at_the_last_look_is_not_said_to_be_built(self):
        # A build that succeeded, and a collection that was under way takes
        # the last stage of the first feature set between the question
        # behind the build and the link of the look: Nix makes no link to
        # what is gone. The answer to the question named both feature sets
        # as built, and no line of the program repeats it.
        gone = self.en["stages"][-1]["out"]
        program = self.start(STAND_IN_WAITS="ja-1", STAND_IN_WAITS_AT_LINK="stage-3-of-3")
        self.wait_until("waiting", program)
        # From here on the link of that stage waits: that is the last look.
        (self.home / "armed").touch()
        (self.home / "release").touch()
        self.wait_until("waiting-at-link", program)
        story = self.story()
        self.assertEqual(story[story.index("build"):], ["build", "question", self.link_in(self.en, "stage-3-of-3")])
        self.assertIn(gone, self.valid())
        (self.home / "valid").write_text("".join(f"{out}\n" for out in self.valid() if out != gone), encoding="utf-8")
        (self.home / "release-link").touch()
        out, err = self.end_of(program)

        self.assertEqual(program.returncode, 1, err)
        self.assertEqual(out, "")
        self.assert_nothing_is_left(err)
        self.assertTrue(
            err.endswith(
                f"Nix could not make the link {self.roots / self.en['name'] / 'stage-3-of-3'} to {gone}:\n"
                f"  error: path '{gone}' is required, but there is no substituter that can build it\n"
                + self.AFTER_TROUBLE
            ),
            err,
        )
        self.assertNotIn(": built\n", err)
        self.assertNotIn("feature sets are built.", err)
        self.assert_no_line_says_how_far_a_feature_set_is_behind_the_build(err)

    def test_interruption_of_a_run_that_found_everything_built_says_what_is_kept_and_links_nothing_a_second_time(self):
        self.assertEqual(self.features().returncode, 0)
        self.forget_calls()
        # The Nix that builds has nothing to build, and waits while it
        # writes its own link of the first feature set.
        (self.home / "armed").touch()
        program = self.start(STAND_IN_WAITS_WITHIN_LINK="feature-set")
        self.wait_until("waiting-within-link", program)

        program.send_signal(signal.SIGINT)
        out, err = self.end_of(program)

        self.assertEqual(program.returncode, 130, err)
        self.assertEqual(out, "")
        # Nix made every link of this run to something that was in the
        # store, a moment before the build: what is said of the stages rests
        # on those, and nothing is linked once more.
        story = self.story()
        self.assertEqual(story[story.index("build"):], ["build", "question", "SIGINT at build", "question"])
        self.assertNotIn("once more", err)
        self.assertTrue(
            err.endswith(
                "error: interrupted by the user\n"
                f"── feature set 1 of 2 · {self.en['name']}: built\n"
                f"── feature set 2 of 2 · {self.ja['name']}: built\n"
                + self.INTERRUPTED
            ),
            err,
        )

    # ── Signals ──────────────────────────────────────────────────────────────

    FOUR = (signal.SIGHUP, signal.SIGINT, signal.SIGQUIT, signal.SIGTERM)
    # The three on which Nix ends by itself. They are one signal to Nix, and
    # the program sends a process it started one of them at most.
    THREE = (signal.SIGHUP, signal.SIGINT, signal.SIGTERM)
    # What the program says last where a signal ended the build and the last
    # look was taken to its end, where the look was left out, and where it
    # was cut short.
    INTERRUPTED = (
        "Interrupted: what the Nix of this run was building is lost. Every stage that is in the store now is kept "
        "by its link, and the same command continues after the last of them.\n"
    )
    AFTER_SIGQUIT = (
        "Ended by SIGQUIT, without the last look at the links. The links that were made before the build are in "
        "place; the same command says how far the feature sets are, and continues.\n"
    )
    LOOK_CUT_SHORT = (
        "Interrupted during the last look at the links, which was not completed. The links that were made before "
        "the build are in place; the same command says how far the feature sets are, and continues.\n"
    )
    LOOK_CUT_SHORT_AGAIN = (
        "Interrupted again during the last look at the links, which was not completed. The links that were made "
        "before the build are in place; the same command says how far the feature sets are, and continues.\n"
    )
    # What the program says behind the trouble where Nix did not make a link
    # of the last look.
    AFTER_TROUBLE = (
        "How far the feature sets are is not said here: the output of that link was in the store a moment before "
        "and may be gone. The links that were made before the build are in place. Run the same command again.\n"
    )
    # Each of these four ends with "The links that were made before the build
    # are in place" and what follows from that, where the program finds every
    # one of those links under its name. What it says in place of that where
    # it does not, in all four:

    def not_all_there(self) -> str:
        return (
            f"The links that were made before the build are no longer all under {self.roots}, and a link that is "
            "not there keeps nothing. Run the same command before the next garbage collection: it makes every link "
            "anew, says how far the feature sets are, and continues.\n"
        )

    # And what it says where it could not read one of them: a name that
    # cannot be read says neither that the link under it is there nor that
    # it is gone.

    def not_known(self, name: Path, why: str) -> str:
        return (
            f"Whether the links that were made before the build are in place is not known: {name} cannot be read "
            f"({why}). A garbage collection that cannot read a link keeps nothing by it. Once the links can be read "
            "again, run the same command: it says how far the feature sets are, and continues.\n"
        )

    def take_away(self, what: str) -> None:
        """What can become of the links while Nix builds."""
        link = self.roots / self.en["name"] / "stage-1-of-3"
        if what == "the folder has another name":
            self.roots.rename(self.folder / "renamed")
        elif what == "the folder is gone":
            shutil.rmtree(self.roots)
        elif what == "the folder of a feature set is gone":
            shutil.rmtree(link.parent)
        elif what == "a file lies where the folder of a feature set was":
            shutil.rmtree(link.parent)
            link.parent.write_text("")
        elif what == "the folder of a feature set is a link to itself":
            shutil.rmtree(link.parent)
            link.parent.symlink_to(link.parent)
        elif what == "a link is gone":
            link.unlink()
        elif what == "a link leads to another output":
            link.unlink()
            link.symlink_to(self.en["stages"][1]["out"])
        elif what == "a file lies where a link was":
            link.unlink()
            link.write_text("")
        elif what == "the link to the file of the feature sets is gone":
            (self.roots / "sets.json").unlink()
        elif what == "the link to the file of the feature sets leads elsewhere":
            (self.roots / "sets.json").unlink()
            (self.roots / "sets.json").symlink_to(self.en["stages"][0]["out"])
        else:
            self.fail(what)

    def signals_nix_got(self) -> list[int]:
        """The signals that reached the Nix that builds, in their order."""
        return [line["signal"] for line in self.lines() if "signal" in line and "--keep-going" in line["arguments"]]

    def passed_on(self, number: signal.Signals) -> signal.Signals:
        """What a short command gets when the program gets `number`: SIGTERM
        for SIGQUIT, which would end a Nix between the two steps of a link."""
        return signal.SIGTERM if number == signal.SIGQUIT else number

    def signal_to_the_program_alone(self, number: signal.Signals, status: int) -> None:
        program = self.start(STAND_IN_WAITS="en-2")
        self.wait_until("waiting", program)

        program.send_signal(number)
        out, err = program.communicate(timeout=30)

        self.assertEqual(program.returncode, status, err)
        self.assertEqual(out, "")
        self.assertEqual(self.signals_nix_got(), [number])
        self.assertIn("error: interrupted by the user\n", err)
        self.assertTrue(err.endswith(self.INTERRUPTED), err)
        # What was finished before the signal is linked once more.
        self.assertIn(
            self.link_call(str(self.roots / self.en["name"] / "stage-1-of-3"), self.en["stages"][0]["out"]),
            self.calls(),
        )

    def test_sigterm_to_the_program_alone_ends_nix_and_the_status_is_143(self):
        self.signal_to_the_program_alone(signal.SIGTERM, 143)

    def test_sighup_to_the_program_alone_ends_nix_and_the_status_is_129(self):
        self.signal_to_the_program_alone(signal.SIGHUP, 129)

    def test_sigint_to_the_program_alone_ends_nix_and_the_status_is_130(self):
        self.signal_to_the_program_alone(signal.SIGINT, 130)

    def test_ctrl_c_to_the_whole_group_reaches_nix_once_and_through_the_program(self):
        # The terminal sends it to the program's group. No Nix is in that
        # group: the program notes the signal and passes it on, so what it
        # says never depends on which of the two the signal reached first.
        # A Nix in the group would get it twice: at once from the terminal,
        # and then from the program. This one outlives a signal, so every
        # arrival is in the record.
        program = self.start(STAND_IN_WAITS="en-2", STAND_IN_IS_PAST_STOPPING="1")
        self.wait_until("waiting", program)
        before = len(self.story())

        os.killpg(program.pid, signal.SIGINT)
        # The program passes it on behind its early look, which links the
        # one stage that is finished.
        look = ["question", self.link_in(self.en, "stage-1-of-3")]
        self.wait_for("the signal to reach Nix through the program", lambda: len(self.story()) > before + len(look))
        self.assertEqual(self.story()[before:], [*look, "SIGINT at build"])
        (self.home / "release").touch()
        out, err = self.end_of(program)

        self.assertEqual(self.signals_nix_got(), [signal.SIGINT])
        # This Nix built on, and everything is there.
        self.assertEqual(program.returncode, 0, err)
        self.assertEqual(out, f"{self.en['stages'][-1]['out']}\n{self.ja['stages'][-1]['out']}\n")

    def test_every_nix_is_started_in_a_session_of_its_own(self):
        program = self.start()
        out, err = program.communicate(timeout=60)

        self.assertEqual(program.returncode, 0, err)
        sessions = [record["session"] for record in self.records()]
        self.assertGreater(len(sessions), 10)
        # start() makes the program the first process of a session, so that
        # session's number is the program's own. No Nix is in it, and none
        # is in the session of the tests.
        self.assertNotIn(program.pid, sessions)
        self.assertNotIn(os.getsid(0), sessions)
        # The Nix that builds and every question are the first process of
        # their session; the Nix that writes the link of an unbuilt output
        # is in the session of the process that completes the link.
        for record in self.records():
            asked_through_the_sets = record["arguments"][:2] == ["build", self.sets] and not record["arguments"][3].endswith(
                "/sets.json"
            )
            with self.subTest(call=record["arguments"][:4]):
                self.assertEqual(record["session"] != record["pid"], asked_through_the_sets)

    def start_ignoring(self, number: signal.Signals, **environment: str) -> subprocess.Popen:
        """The program behind a caller that ignores a signal.

        A background job of a shell without job control is started with
        SIGINT and SIGQUIT ignored, and nohup starts a program with SIGHUP
        ignored.
        """
        ignoring = (
            "import os, signal, sys\n"
            "signal.signal(int(sys.argv[1]), signal.SIG_IGN)\n"
            "os.execv(sys.argv[2], sys.argv[2:])\n"
        )
        with signals_wait():
            program = subprocess.Popen(
                [sys.executable, "-c", ignoring, str(int(number)), *self.command("--roots", str(self.roots))],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, encoding="utf-8",
                env={**self.environment, **environment}, start_new_session=True, preexec_fn=default_signals,
            )
            self.addCleanup(self.end, program)
        self.programs.append(program)
        return program

    def test_signal_that_the_caller_ignores_does_not_reach_nix_though_the_whole_group_gets_it(self):
        # A background job of a script is started with Ctrl-C and Ctrl-\
        # ignored, and nohup starts a program with the hangup ignored.
        for number in self.FOUR:
            with self.subTest(signal=number.name):
                self.anew()
                program = self.start_ignoring(number, STAND_IN_WAITS="en-2")
                self.wait_until("waiting", program)

                # As a terminal that is closed, or a key, sends it.
                os.killpg(program.pid, number)
                time.sleep(0.3)
                self.assertIsNone(program.poll())
                # Nothing was asked of Nix since the build began, and no
                # signal reached it.
                self.assertEqual(self.story()[-1], "build")
                self.assertEqual(self.wait_for_no_stand_in(0), False)
                # A signal that was not ignored still ends both.
                other = signal.SIGINT if number == signal.SIGTERM else signal.SIGTERM
                program.send_signal(other)
                _, err = self.end_of(program)
                self.assertEqual(program.returncode, 128 + other, err)
                self.assertEqual(self.signals_nix_got(), [other])

    def test_run_behind_a_caller_that_ignores_the_hangup_builds_on_to_the_end(self):
        program = self.start_ignoring(signal.SIGHUP, STAND_IN_WAITS="en-2")
        self.wait_until("waiting", program)

        os.killpg(program.pid, signal.SIGHUP)
        time.sleep(0.3)
        (self.home / "release").touch()
        out, err = program.communicate(timeout=30)

        self.assertEqual(program.returncode, 0, err)
        self.assertEqual(out, f"{self.en['stages'][-1]['out']}\n{self.ja['stages'][-1]['out']}\n")
        self.assertEqual(self.signals_nix_got(), [])

    def test_nix_is_started_with_the_default_for_ctrl_c(self):
        self.features()

        self.assertEqual(self.build_records()[0]["sigint"], "default")

    def test_ctrl_backslash_ends_the_nix_that_builds_at_once_and_the_program_takes_no_look_at_the_links(self):
        # The terminal sends SIGQUIT to the program alone. A Nix that was
        # left would build on, out of reach of the keyboard.
        program = self.start(STAND_IN_WAITS="en-2")
        self.wait_until("waiting", program)

        os.killpg(program.pid, signal.SIGQUIT)
        out, err = self.end_of(program)

        # The program ends by itself when its Nix has ended, with the
        # status that a shell shows for the signal.
        self.assertEqual(program.returncode, 131, err)
        self.assertEqual(out, "")
        self.assert_nothing_is_left(err)
        # That Nix got the signal as it is, and at once: nothing was asked
        # or linked before it, and nothing afterwards.
        story = self.story()
        self.assertEqual(story[story.index("build"):], ["build", "SIGQUIT at build"])
        self.assertTrue(err.endswith(self.AFTER_SIGQUIT), err)
        self.assertNotIn("Interrupted", err)
        self.assertNotIn("is kept by its link", err)

    def test_sigquit_behind_another_signal_names_the_status_and_no_last_look_is_taken(self):
        program = self.start(STAND_IN_WAITS="en-2", STAND_IN_IS_PAST_STOPPING="1")
        self.wait_until("waiting", program)
        program.send_signal(signal.SIGTERM)
        self.wait_for("the first signal to reach Nix", lambda: self.signals_nix_got() == [signal.SIGTERM])
        asked = self.story().count("question")

        program.send_signal(signal.SIGQUIT)
        out, err = self.end_of(program)

        self.assertEqual(program.returncode, 131, err)
        self.assertEqual(out, "")
        self.assert_nothing_is_left(err)
        self.assertEqual(self.signals_nix_got(), [signal.SIGTERM, signal.SIGQUIT])
        self.assertEqual(self.story().count("question"), asked)
        self.assertTrue(err.endswith(self.AFTER_SIGQUIT), err)

    # Where the program ends without the last look, or before that look is
    # through, it says of the links from before the build what it finds
    # under their names at that moment: a folder that got another name
    # while Nix built keeps nothing under the name the program was given,
    # and the last look is what would have mended that.

    def test_ending_by_sigquit_says_of_the_links_from_before_the_build_what_it_finds(self):
        for what, in_place in (
            ("nothing", True),
            ("the folder has another name", False),
            ("the folder is gone", False),
            ("the folder of a feature set is gone", False),
            ("a file lies where the folder of a feature set was", False),
            ("the folder of a feature set is a link to itself", False),
            ("a link is gone", False),
            ("a link leads to another output", False),
            ("a file lies where a link was", False),
            ("the link to the file of the feature sets is gone", False),
            ("the link to the file of the feature sets leads elsewhere", False),
        ):
            with self.subTest(what=what):
                self.anew()
                program = self.start(STAND_IN_WAITS="en-2")
                self.wait_until("waiting", program)
                if not in_place:
                    self.take_away(what)

                program.send_signal(signal.SIGQUIT)
                out, err = self.end_of(program)

                self.assertEqual(program.returncode, 131, err)
                self.assertEqual(out, "")
                self.assert_nothing_is_left(err)
                story = self.story()
                self.assertEqual(story[story.index("build"):], ["build", "SIGQUIT at build"])
                self.assertTrue(
                    err.endswith(
                        self.AFTER_SIGQUIT
                        if in_place
                        else "Ended by SIGQUIT, without the last look at the links. " + self.not_all_there()
                    ),
                    err,
                )

    def test_ending_by_sigquit_misses_every_one_of_the_links_from_before_the_build(self):
        # Each link that was made before the build, taken away in turn: the
        # links of both feature sets, corpus and plan and every stage, built
        # or not, and the link to the file of the feature sets.
        made = self.expected_links([self.en, self.ja], finished=False)
        self.assertEqual(len(made), 8)
        for name in made:
            with self.subTest(gone=name):
                self.anew()
                program = self.start(STAND_IN_WAITS="en-2")
                self.wait_until("waiting", program)
                self.assertEqual(self.links(), made)
                (self.roots / name).unlink()

                program.send_signal(signal.SIGQUIT)
                out, err = self.end_of(program)

                self.assertEqual(program.returncode, 131, err)
                self.assertEqual(out, "")
                self.assertTrue(
                    err.endswith("Ended by SIGQUIT, without the last look at the links. " + self.not_all_there()), err
                )

    # The endings that read the links from before the build, because no
    # complete look says what is kept: Ctrl-\, a signal during the look (at
    # its first step, and at one of its links), a question that Nix does not
    # answer, and a link that Nix does not make.
    WITHOUT_A_COMPLETE_LOOK = ("SIGQUIT", "a signal at the question", "a signal at a link", "no answer", "a link not made")

    def end_without_a_complete_look(
        self, ending: str, earlier: bool, disturb, front: str | None = None, **environment: str
    ) -> tuple[str, str]:
        """One run to such an ending: in a run that no signal had reached,
        or (`earlier`) in one that Ctrl-C had reached while Nix built.
        `disturb` is called while Nix builds, behind the early look where
        there is one. Gives the words that the program says in front of what
        it says of the links, and all that it wrote to stderr."""
        settings = {"STAND_IN_WAITS": "en-2", "STAND_IN_FAILS": "en-3", **environment}
        if earlier:
            settings["STAND_IN_IS_PAST_STOPPING"] = "1"
        if ending == "a signal at a link":
            settings["STAND_IN_WAITS_AT_LINK"] = "stage-2-of-3"
        program = self.start(front=front, **settings)
        self.wait_until("waiting", program)
        if earlier:
            program.send_signal(signal.SIGINT)
            self.wait_for("Ctrl-C to reach the Nix that builds", lambda: self.signals_nix_got() == [signal.SIGINT])
        disturb()
        cut = f"Interrupted{' again' if earlier else ''} during the last look at the links, which was not completed. "
        if ending == "SIGQUIT":
            program.send_signal(signal.SIGQUIT)
            status, said = 131, "Ended by SIGQUIT, without the last look at the links. "
        elif ending == "a signal at the question":
            (self.home / "validity-waits").touch()
            (self.home / "release").touch()
            self.wait_until("waiting-at-question", program)
            program.send_signal(signal.SIGINT)
            status, said = 130, cut
        elif ending == "a signal at a link":
            (self.home / "armed").touch()
            (self.home / "release").touch()
            self.wait_until("waiting-at-link", program)
            program.send_signal(signal.SIGINT)
            status, said = 130, cut
        elif ending == "no answer":
            (self.home / "validity-fails").touch()
            (self.home / "release").touch()
            status, said = 130 if earlier else 1, "So how far the feature sets are is not known. "
        elif ending == "a link not made":
            (self.home / "links-fail").touch()
            (self.home / "release").touch()
            status, said = 130 if earlier else 1, "before and may be gone. "
        else:
            self.fail(ending)
        out, err = self.end_of(program)

        self.assertEqual(program.returncode, status, err)
        self.assertEqual(out, "")
        self.assert_nothing_is_left(err)
        return said, err

    def test_every_ending_without_a_complete_look_says_the_same_of_such_links_whatever_came_before(self):
        # The folder got another name while Nix built.
        for ending in self.WITHOUT_A_COMPLETE_LOOK:
            for earlier in (False, True):
                with self.subTest(ending=ending, earlier=earlier):
                    self.anew()
                    if (self.folder / "renamed").exists():
                        shutil.rmtree(self.folder / "renamed")
                    said, err = self.end_without_a_complete_look(
                        ending, earlier, lambda: self.take_away("the folder has another name")
                    )

                    self.assertIn(said + self.not_all_there(), err)
                    self.assertNotIn("are in place;", err)
                    self.assertNotIn("are in place.", err)

    def test_every_ending_without_a_complete_look_says_that_it_could_not_read_a_link_that_the_disk_does_not_give(self):
        # Every link is where it was made, and the last of them cannot be
        # read: the disk answers with an error. The program then knows
        # neither that the links are in place nor that one is gone, and at
        # each of these endings it says so, in place of either.
        last = self.roots / self.ja["name"] / "features"
        made = self.expected_links([self.en, self.ja], finished=False)
        self.assertEqual(list(made)[-1], f"{self.ja['name']}/features")
        for ending in self.WITHOUT_A_COMPLETE_LOOK:
            for earlier in (False, True):
                with self.subTest(ending=ending, earlier=earlier):
                    self.anew()
                    said, err = self.end_without_a_complete_look(
                        ending, earlier, (self.home / "unreadable").touch,
                        front=UNREADABLE_LINK, FRONT_LINK=str(last), FRONT_ERRNO=str(errno.EIO),
                    )

                    self.assertIn(said + self.not_known(last, "Input/output error"), err)
                    self.assertNotIn("no longer all under", err)
                    self.assertNotIn("are in place;", err)
                    self.assertNotIn("are in place.", err)
                    self.assertEqual(self.links(), made)

    def test_only_an_error_that_says_so_is_taken_for_a_link_that_is_gone(self):
        # No such name, a name on the way that is no folder or that leads in
        # a circle, a name that is no link: test_ending_by_sigquit_says_...
        # has each of them, and the program says that the links are no
        # longer all there. Whatever else reading a link fails with says
        # nothing of the link.
        link = self.roots / self.en["name"] / "plan"
        for number in (errno.EPERM, errno.ESTALE, errno.ETIMEDOUT):
            with self.subTest(error=errno.errorcode[number]):
                self.anew()
                said, err = self.end_without_a_complete_look(
                    "SIGQUIT", False, (self.home / "unreadable").touch,
                    front=UNREADABLE_LINK, FRONT_LINK=str(link), FRONT_ERRNO=str(number),
                )

                self.assertTrue(err.endswith(said + self.not_known(link, os.strerror(number))), err)

    def test_ending_that_may_not_enter_a_folder_does_not_say_that_the_links_are_gone(self):
        # Every link is where it was made; the folder of a feature set, or
        # the folder of --roots, may not be entered any more. The program
        # cannot read the links, and says that: not that they are no longer
        # there.
        for what in ("the folder of a feature set", "the folder of --roots"):
            with self.subTest(what=what):
                self.anew()
                program = self.start(STAND_IN_WAITS="en-2")
                self.wait_until("waiting", program)
                locked = self.roots / self.en["name"] if what == "the folder of a feature set" else self.roots
                locked.chmod(0)
                self.addCleanup(lambda folder=locked: folder.exists() and folder.chmod(0o755))

                program.send_signal(signal.SIGQUIT)
                out, err = self.end_of(program)
                locked.chmod(0o755)

                self.assertEqual(program.returncode, 131, err)
                self.assertEqual(out, "")
                first = self.roots / "sets.json" if locked == self.roots else locked / "corpus"
                self.assertTrue(
                    err.endswith(
                        "Ended by SIGQUIT, without the last look at the links. "
                        + self.not_known(first, "Permission denied")
                    ),
                    err,
                )
                self.assert_nothing_is_left(err)
                self.assertEqual(self.links(), self.expected_links([self.en, self.ja], finished=False))

    def test_every_error_that_the_system_knows_is_said_as_not_known_but_the_four_that_say_that_no_link_is_there(self):
        # The tests above hold five errors at the endings (four through the
        # front, and a folder that may not be entered). The rule is about
        # every other error too, whichever it is. So here the program's own
        # of_the_links() reads one link for each error number that the
        # system knows, and what it says of the links is compared: the
        # endings say that sentence. The program's file is read and run as
        # a text, under another name than __main__: it starts nothing and
        # takes no signal, and Python writes no file beside it.
        program: dict = {"__name__": "features"}
        exec(compile(PROGRAM.read_text(encoding="utf-8"), str(PROGRAM), "exec"), program)
        link = program["Link"](str(self.roots / "set" / "corpus"), f"{self.store}/corpus", None)
        sets = [program["FeatureSet"](1, "set", str(self.roots / "set"), link, None, [])]

        def said_where(read_the_link) -> str:
            def readlink(path):
                return self.sets if path != link.path else read_the_link(path)

            with mock.patch.object(os, "readlink", readlink):
                return program["of_the_links"](str(self.roots), self.sets, sets, "; THEN") + "\n"

        # Read as it was made, the link is in place: the errors below are
        # what changes the sentence.
        self.assertEqual(
            said_where(lambda path: link.out), "The links that were made before the build are in place; THEN\n"
        )
        gone = {errno.ENOENT, errno.ENOTDIR, errno.ELOOP, errno.EINVAL}
        self.assertGreater(len(errno.errorcode), 50)
        for number in sorted(errno.errorcode):
            with self.subTest(error=errno.errorcode[number]):

                def fails(path, number=number):
                    raise OSError(number, os.strerror(number), path)

                self.assertEqual(
                    said_where(fails),
                    self.not_all_there() if number in gone else self.not_known(Path(link.path), os.strerror(number)),
                )

    def test_look_that_is_cut_short_says_of_links_that_are_no_longer_under_their_names_what_it_finds(self):
        # The build ends by itself, with a stage that failed, and the signal
        # comes while Nix is asked what is built: the first step of the look.
        program = self.start(STAND_IN_WAITS="en-2", STAND_IN_FAILS="en-3")
        self.wait_until("waiting", program)
        self.take_away("the folder has another name")
        (self.home / "validity-waits").touch()
        (self.home / "release").touch()
        self.wait_until("waiting-at-question", program)

        program.send_signal(signal.SIGINT)
        out, err = self.end_of(program)

        self.assertEqual(program.returncode, 130, err)
        self.assertEqual(out, "")
        self.assert_nothing_is_left(err)
        story = self.story()
        self.assertEqual(story[story.index("build"):], ["build", "question", "SIGINT at question"])
        self.assertTrue(
            err.endswith(
                "Interrupted during the last look at the links, which was not completed. " + self.not_all_there()
            ),
            err,
        )

    def test_look_that_is_cut_short_says_what_it_finds_at_that_moment_and_not_what_was_there_before_it(self):
        # Every link is in place when the build ends. The folder gets
        # another name during the last look, while Nix makes one of its
        # links, and the signal comes behind that. What the program says of
        # the links is what it finds under their names when the look is cut
        # short: read when the build had ended, they were all there.
        program = self.start(STAND_IN_WAITS="en-2", STAND_IN_FAILS="en-3", STAND_IN_WAITS_AT_LINK="stage-2-of-3")
        self.wait_until("waiting", program)
        (self.home / "armed").touch()
        (self.home / "release").touch()
        self.wait_until("waiting-at-link", program)
        self.take_away("the folder has another name")

        program.send_signal(signal.SIGINT)
        out, err = self.end_of(program)

        self.assertEqual(program.returncode, 130, err)
        self.assertEqual(out, "")
        self.assert_nothing_is_left(err)
        self.assertTrue(
            err.endswith(
                "Interrupted during the last look at the links, which was not completed. " + self.not_all_there()
            ),
            err,
        )

    def test_question_behind_the_build_that_nix_does_not_answer_says_the_same_of_such_links(self):
        program = self.start(STAND_IN_WAITS="en-2", STAND_IN_FAILS="en-3")
        self.wait_until("waiting", program)
        self.take_away("the folder has another name")
        (self.home / "validity-fails").touch()
        (self.home / "release").touch()
        out, err = self.end_of(program)

        self.assertEqual(program.returncode, 1, err)
        self.assertEqual(out, "")
        self.assert_nothing_is_left(err)
        self.assertTrue(
            err.endswith(
                "Nix did not say which outputs are in the store (nix-store --check-validity --print-invalid ended "
                "with 1):\n  error: the stand-in was told to fail\n"
                "So how far the feature sets are is not known. " + self.not_all_there()
            ),
            err,
        )

    def test_trouble_at_the_last_look_says_the_same_of_such_links(self):
        program = self.start(STAND_IN_WAITS="en-2", STAND_IN_FAILS="en-3")
        self.wait_until("waiting", program)
        self.take_away("the folder has another name")
        (self.home / "links-fail").touch()
        (self.home / "release").touch()
        out, err = self.end_of(program)

        self.assertEqual(program.returncode, 1, err)
        self.assertEqual(out, "")
        self.assert_nothing_is_left(err)
        said = (
            f"Nix could not make the link {self.roots / self.en['name'] / 'stage-2-of-3'} to "
            f"{self.en['stages'][1]['out']}:\n"
            "  error: the stand-in was told to fail\n"
            "How far the feature sets are is not said here: the output of that link was in the store a moment "
            "before and may be gone. " + self.not_all_there() + "Not every feature set is built; Nix says why above.\n"
        )
        self.assertIn(said, err)
        self.assert_no_line_says_how_far_a_feature_set_is_behind_the_build(err)

    def test_new_width_of_the_terminal_is_passed_on_to_the_nix_that_builds(self):
        program = self.start(STAND_IN_WAITS="en-2")
        self.wait_until("waiting", program)

        program.send_signal(signal.SIGWINCH)
        deadline = time.monotonic() + 30
        while self.signals_nix_got() != [signal.SIGWINCH]:
            self.assertLess(time.monotonic(), deadline)
            time.sleep(0.01)
        (self.home / "release").touch()
        out, err = program.communicate(timeout=30)

        self.assertEqual(program.returncode, 0, err)
        self.assertEqual(out, f"{self.en['stages'][-1]['out']}\n{self.ja['stages'][-1]['out']}\n")

    def test_new_width_of_the_terminal_is_passed_on_every_time_and_does_not_count_as_a_signal_that_ends_nix(self):
        # A terminal is resized as often as its user likes, and the Nix
        # that builds is told each time: the width is not one of the
        # signals of which a process is sent one. Nor does it count as
        # one: the Ctrl-C behind it reaches that Nix (past stopping here,
        # so every arrival is in the record), and a width behind that too.
        program = self.start(
            front=COMMANDS_WATCHED, STAND_IN_WAITS="en-2", STAND_IN_FAILS="en-3", STAND_IN_IS_PAST_STOPPING="1",
        )
        self.wait_until("waiting", program)
        expected = [signal.SIGWINCH, signal.SIGWINCH, signal.SIGINT, signal.SIGWINCH]

        for count, number in enumerate(expected, start=1):
            program.send_signal(number)
            self.wait_for(
                f"{number.name} to reach the Nix that builds", lambda: len(self.signals_nix_got()) == count
            )
        (self.home / "release").touch()
        out, err = self.end_of(program)

        self.assertEqual(program.returncode, 130, err)
        self.assert_nothing_is_left(err)
        self.assertTrue(err.endswith(self.INTERRUPTED), err)
        self.assertEqual(self.signals_nix_got(), expected)
        self.assertEqual(self.sent_to_each(), {"build": expected})

    def test_new_width_of_the_terminal_while_a_link_is_made_ends_nothing(self):
        # Before the build a signal ends the program between two steps. A
        # terminal that is resized is no such signal.
        (self.home / "armed").touch()
        program = self.start(STAND_IN_WAITS_AT_LINK="stage-2-of-3")
        self.wait_until("waiting-at-link", program)

        program.send_signal(signal.SIGWINCH)
        # The program passes it on to the command that runs as well. That
        # it has reached the Nix which makes the link is how the test knows
        # that the program has had it.
        told = f"SIGWINCH at {self.link_in(self.en, 'stage-2-of-3')}"
        self.wait_for("the new width to reach the Nix that makes the link", lambda: told in self.story())
        (self.home / "release-link").touch()
        out, err = self.end_of(program)

        self.assertEqual(program.returncode, 0, err)
        self.assertEqual(out, f"{self.en['stages'][-1]['out']}\n{self.ja['stages'][-1]['out']}\n")
        self.assertTrue(err.endswith("All 2 feature sets are built.\n"), err)

    def test_signal_while_a_link_is_made_ends_the_nix_that_makes_it_and_no_build_is_started(self):
        # The Nix that writes this link does not come to an end by itself
        # (it waits, and nothing releases it): the signal is passed on to
        # it, so the program does not wait for it either.
        (self.home / "armed").touch()
        program = self.start(STAND_IN_WAITS_AT_LINK="stage-2-of-3")
        self.wait_until("waiting-at-link", program)

        program.send_signal(signal.SIGTERM)
        out, err = program.communicate(timeout=30)

        self.assertEqual(program.returncode, 143, err)
        self.assertEqual(out, "")
        self.assertTrue(err.endswith("Interrupted before anything was built.\n"), err)
        self.assertNotIn("Nix could not make the link", err)
        self.assertEqual(self.build_records(), [])
        self.assertTrue(self.wait_for_no_stand_in(10))
        # The link that was being made is not written, and the one after it
        # is not begun; the ones before it lead to their outputs.
        folder = self.roots / self.en["name"]
        self.assertEqual(
            {path.name: os.readlink(path) for path in folder.iterdir()},
            {
                "corpus": self.en["corpus"]["out"],
                "plan": self.en["plan"]["out"],
                "stage-1-of-3": self.en["stages"][0]["out"],
            },
        )

    def test_signal_while_the_two_steps_wait_for_their_nix_reaches_that_nix_once(self):
        # The program sends the signal to the session of the two steps, and
        # so to their Nix. The steps note it, and send that Nix nothing more
        # once they wait for it: a second signal that reaches Nix 2.34 just
        # as it ends can make it crash. This Nix takes a moment to end, so
        # that everything which reaches it in that moment is in the record.
        at_the_link = self.link_in(self.en, "stage-2-of-3")
        for number in (signal.SIGHUP, signal.SIGINT, signal.SIGTERM):
            with self.subTest(signal=number.name):
                self.anew()
                (self.home / "armed").touch()
                program = self.start(STAND_IN_WAITS_AT_LINK="stage-2-of-3", STAND_IN_ENDS_SLOWLY="1")
                self.wait_until("waiting-at-link", program)

                program.send_signal(number)
                out, err = self.end_of(program)

                self.assertEqual(program.returncode, 128 + number, err)
                self.assertTrue(err.endswith("Interrupted before anything was built.\n"), err)
                self.assert_nothing_is_left(err)
                self.assertEqual(
                    [entry for entry in self.story() if " at " in entry], [f"{number.name} at {at_the_link}"]
                )

    def test_nix_that_is_ended_after_it_wrote_a_link_leaves_the_link_at_its_output(self):
        # Through a daemon, Nix writes the link first and has it recorded
        # afterwards. A Nix that a signal ends in between has written the
        # link to the file of the feature sets, and says that it failed.
        # Each of the signals that the program passes on to the two steps
        # ends that Nix, and not the steps.
        for number in (signal.SIGHUP, signal.SIGINT, signal.SIGTERM):
            with self.subTest(signal=number.name):
                self.anew()
                (self.home / "armed").touch()
                program = self.start(STAND_IN_WAITS_BEHIND_LINK="stage-2-of-3")
                self.wait_until("waiting-behind-link", program)
                folder = self.roots / self.en["name"]
                self.assertEqual(os.readlink(folder / "stage-2-of-3"), self.sets)

                program.send_signal(number)
                out, err = self.end_of(program)

                self.assertEqual(program.returncode, 128 + number, err)
                self.assertTrue(err.endswith("Interrupted before anything was built.\n"), err)
                self.assert_nothing_is_left(err)
                self.assertEqual(os.readlink(folder / "stage-2-of-3"), self.en["stages"][1]["out"])
                self.assertEqual(
                    sorted(path.name for path in folder.iterdir()), ["corpus", "plan", "stage-1-of-3", "stage-2-of-3"]
                )

    def test_program_that_is_killed_while_a_link_is_made_leaves_the_link_at_its_output(self):
        # Between its two steps a link leads to the file of the feature
        # sets and keeps nothing. Beside a Nix that builds what the link is
        # for, a run that ended there would leave a finished stage without
        # a link. So the steps are a process of their own, which completes
        # them.
        for waits in ("STAND_IN_WAITS_AT_LINK", "STAND_IN_WAITS_BEHIND_LINK"):
            with self.subTest(waits=waits):
                for marker in ("armed", "release-link", "waiting-at-link", "waiting-behind-link", "calls.jsonl"):
                    (self.home / marker).unlink(missing_ok=True)
                folder = self.roots / self.en["name"]
                # The link of an earlier run, which leads to the stage's place.
                folder.mkdir(parents=True, exist_ok=True)
                (folder / "stage-2-of-3").unlink(missing_ok=True)
                (folder / "stage-2-of-3").symlink_to(self.en["stages"][1]["out"])
                (self.home / "armed").touch()
                program = self.start(**{waits: "stage-2-of-3"})
                self.wait_until("waiting-at-link" if waits.endswith("AT_LINK") else "waiting-behind-link", program)

                program.kill()
                program.wait()
                (self.home / "release-link").touch()

                self.assertTrue(self.wait_for_no_stand_in(10))
                deadline = time.monotonic() + 10
                while os.readlink(folder / "stage-2-of-3") != self.en["stages"][1]["out"]:
                    self.assertLess(time.monotonic(), deadline, os.readlink(folder / "stage-2-of-3"))
                    time.sleep(0.01)
                self.assertFalse((folder / "stage-2-of-3.new").is_symlink())
                # Nobody was left to make the next link.
                self.assertFalse((folder / "stage-3-of-3").is_symlink())

    def test_signal_while_nix_is_asked_what_is_built_ends_that_nix_and_the_program(self):
        for number in self.FOUR:
            with self.subTest(signal=number.name):
                self.anew()
                (self.home / "validity-waits").touch()
                program = self.start()
                self.wait_until("waiting-at-question", program)

                program.send_signal(number)
                out, err = self.end_of(program)

                self.assertEqual(program.returncode, 128 + number, err)
                self.assert_nothing_is_left(err)
                self.assertEqual(
                    self.story(),
                    ["link sets.json", "outputs", "question", f"{self.passed_on(number).name} at question"],
                )
                self.assertTrue(err.endswith("Interrupted before anything was built.\n"), err)
                self.assertNotIn("Nix did not say", err)

    def test_sigquit_behind_another_signal_before_the_build_names_the_status(self):
        (self.home / "validity-waits").touch()
        program = self.start(front=COMMANDS_WATCHED)
        self.wait_until("waiting-at-question", program)

        # The program is stopped while the two are sent, so both wait for it
        # when it goes on. SIGINT is the one it notes first: it was sent
        # first, and where two wait, Python goes by their numbers.
        program.send_signal(signal.SIGSTOP)
        program.send_signal(signal.SIGINT)
        program.send_signal(signal.SIGQUIT)
        program.send_signal(signal.SIGCONT)
        out, err = self.end_of(program)

        self.assertEqual(program.returncode, 131, err)
        self.assert_nothing_is_left(err)
        self.assertTrue(err.endswith("Interrupted before anything was built.\n"), err)
        # No command that is short gets SIGQUIT itself.
        self.assertEqual([line for line in self.story() if line.startswith("SIGQUIT")], [])
        # And this one, which had been sent Ctrl-C, was not sent SIGTERM in
        # the place of SIGQUIT on top of it: one signal in all.
        self.assertEqual(self.handled(), [signal.SIGINT, signal.SIGQUIT])
        self.assertEqual(self.sent_to_each(), {"question": [signal.SIGINT]})

    def test_sigquit_behind_another_signal_during_the_last_look_names_the_status(self):
        # The same during the last look: the command that makes a link has
        # been sent Ctrl-C when SIGQUIT is handed over, and is not sent
        # SIGTERM in its place as well.
        program = self.at_a_link_of_the_last_look(front=COMMANDS_WATCHED, STAND_IN_WAITS_AT_LINK="stage-2-of-3")
        self.wait_until("waiting-at-link", program)

        program.send_signal(signal.SIGSTOP)
        program.send_signal(signal.SIGINT)
        program.send_signal(signal.SIGQUIT)
        program.send_signal(signal.SIGCONT)
        out, err = self.end_of(program)

        self.assertEqual(program.returncode, 131, err)
        self.assertEqual(out, "")
        self.assert_nothing_is_left(err)
        self.assertTrue(err.endswith(self.LOOK_CUT_SHORT), err)
        self.assertEqual(self.handled(), [signal.SIGINT, signal.SIGQUIT])
        self.assertEqual(self.sent_to_each(), {"link stage-2-of-3": [signal.SIGINT]})

    def test_signal_behind_the_last_question_before_the_build_ends_the_program_and_no_build_is_started(self):
        # The last thing that Nix is asked before the build is how many
        # builds it runs at a time, for the notes. A signal that arrives
        # when that is answered finds no command to be passed on to. The
        # build is not started for it: its Nix would be sent the signal in
        # its first moment, and the program would say what it says of a
        # build that was interrupted.
        for number in (signal.SIGHUP, signal.SIGINT, signal.SIGTERM):
            with self.subTest(signal=number.name):
                self.anew()
                program = self.start(
                    front=COMMANDS_WATCHED, FRONT_AT="jobs", FRONT_DOES="signal at the end",
                    FRONT_SIGNAL=str(int(number)),
                )
                out, err = self.end_of(program)

                self.assertEqual(program.returncode, 128 + number, err)
                self.assertEqual(out, "")
                self.assert_nothing_is_left(err)
                self.assertTrue(err.endswith("Interrupted before anything was built.\n"), err)
                self.assertNotIn("Every link is in place", err)
                self.assertEqual(self.started()[-1], "jobs")
                self.assertEqual(self.build_records(), [])

    def test_signal_at_the_moment_the_build_is_started_still_ends_its_nix(self):
        # The program says that every link is in place, and starts Nix. A
        # signal that arrives while Nix is being started finds none to be
        # passed on to, and must not be lost: that Nix would build on in a
        # session of its own, where no key reaches it and no terminal that
        # is closed. Here the signal arrives when the process of that Nix
        # is there and Popen has not handed it to the program.
        for number in self.FOUR:
            with self.subTest(signal=number.name):
                self.anew()
                program = self.start(
                    front=COMMANDS_WATCHED, STAND_IN_WAITS="en-2", FRONT_AT="build",
                    FRONT_DOES="signal at the start", FRONT_WAITS_FOR="waiting", FRONT_SIGNAL=str(int(number)),
                )
                out, err = self.end_of(program)

                self.assertEqual(program.returncode, 128 + number, err)
                self.assertEqual(out, "")
                self.assert_nothing_is_left(err)
                # That Nix got the signal once, and with no early look: it
                # was noted when there was no build to wait for.
                story = self.story()
                after = ["build", f"{number.name} at build"]
                if number == signal.SIGQUIT:
                    self.assertTrue(err.endswith(self.AFTER_SIGQUIT), err)
                else:
                    # The last look: what the first set has in the store,
                    # and the corpus of the second, which was copied.
                    after += [
                        "question", self.link_in(self.en, "stage-1-of-3"), self.link_in(self.ja, "corpus"),
                        self.link_in(self.en, "plan"), self.link_in(self.en, "corpus"),
                    ]
                    self.assertTrue(err.endswith(self.INTERRUPTED), err)
                self.assertEqual(story[story.index("build"):], after)

    def test_signal_at_the_moment_a_short_command_is_started_still_ends_it(self):
        # The same for a command that makes a link, where that command does
        # not come to an end by itself.
        for number in self.FOUR:
            with self.subTest(signal=number.name):
                self.anew()
                (self.home / "armed").touch()
                program = self.start(
                    front=COMMANDS_WATCHED, STAND_IN_WAITS_AT_LINK="sets.json", FRONT_AT="link sets.json",
                    FRONT_DOES="signal at the start", FRONT_WAITS_FOR="waiting-at-link",
                    FRONT_SIGNAL=str(int(number)),
                )
                out, err = self.end_of(program)

                self.assertEqual(program.returncode, 128 + number, err)
                self.assert_nothing_is_left(err)
                self.assertEqual(
                    self.story(), ["link sets.json", f"{self.passed_on(number).name} at link sets.json"]
                )
                # And the program ended there, between two steps.
                self.assertEqual(self.started(), ["link sets.json"])
                self.assertTrue(err.endswith("Interrupted before anything was built.\n"), err)

    def test_signal_at_the_line_that_sends_the_started_build_what_had_arrived_reaches_its_nix_once(self):
        # Nix is started and handed to the program, and the signal arrives
        # at the line that reads what this Nix is to be sent because it
        # arrived while it was being started. The handler takes the early
        # look and passes the signal on. The line then reads it in the
        # list, and that Nix (past stopping, so every arrival is in the
        # record) is not sent it a second time.
        for number in self.THREE:
            with self.subTest(signal=number.name):
                self.anew()
                program = self.start(
                    front=COMMANDS_WATCHED, STAND_IN_WAITS="en-2", STAND_IN_FAILS="en-3",
                    STAND_IN_IS_PAST_STOPPING="1", FRONT_AT="build",
                    FRONT_DOES="signal as the command is sent what had arrived", FRONT_WAITS_FOR="waiting",
                    FRONT_SIGNAL=str(int(number)),
                )
                self.wait_for(
                    "the signal to reach the Nix that builds",
                    lambda: self.handled() == [number] and self.signals_nix_got(),
                )
                (self.home / "release").touch()
                out, err = self.end_of(program)

                self.assertEqual(program.returncode, 128 + number, err)
                self.assertEqual(out, "")
                self.assert_nothing_is_left(err)
                self.assertTrue(err.endswith(self.INTERRUPTED), err)
                self.assertEqual(self.sent_by_the_front(), [number])
                self.assertEqual(self.signals_nix_got(), [number])
                self.assertEqual(self.sent_to_each(), {"build": [number]})
                story = self.story()
                self.assertEqual(
                    story[story.index("build"):][:4],
                    ["build", "question", self.link_in(self.en, "stage-1-of-3"), f"{number.name} at build"],
                )

    def test_signal_at_the_line_that_sends_a_started_command_what_had_arrived_reaches_it_once(self):
        # The same for a short command: one that makes a link before the
        # build, one of the early look, and one of the last look. The
        # command has been handed to the program, so the handler sends it
        # the signal; the line that follows reads the signal in the list,
        # and does not send it a second time.
        self.two_sets_in_stages()
        for moment, link in (
            ("before the build", "sets.json"), ("in the early look", "stage-3-of-3"), ("in the last look", "stage-2-of-3"),
        ):
            for number in self.FOUR:
                with self.subTest(moment=moment, signal=number.name):
                    self.anew()
                    told = {
                        "front": COMMANDS_WATCHED, "STAND_IN_WAITS_AT_LINK": link, "FRONT_AT": f"link {link}",
                        "FRONT_DOES": "signal as the command is sent what had arrived",
                        "FRONT_WAITS_FOR": "waiting-at-link", "FRONT_SIGNAL": str(int(number)),
                    }
                    sent = {f"link {link}": [self.passed_on(number)]}
                    if moment == "before the build":
                        (self.home / "armed").touch()
                        program = self.start(**told)
                        status, last = 128 + number, "Interrupted before anything was built.\n"
                    elif moment == "in the early look":
                        # The signal is the further one of that look: the
                        # Nix that builds (past stopping) is sent it too,
                        # as it is, and not the first one behind it.
                        program = self.start(
                            STAND_IN_WAITS="de-2", STAND_IN_FAILS="de-2", STAND_IN_IS_PAST_STOPPING="1", **told
                        )
                        self.wait_until("waiting", program)
                        # From here on a link of the first set's last stage
                        # waits: that is the early look.
                        (self.home / "armed").touch()
                        program.send_signal(signal.SIGINT)
                        self.wait_for("the program to be done with both", lambda: len(self.handled()) == 2)
                        # The last look makes the same link, and is not to
                        # wait.
                        (self.home / "release-link").touch()
                        (self.home / "release").touch()
                        sent["build"] = [number]
                        quit = number == signal.SIGQUIT
                        status, last = (131, self.AFTER_SIGQUIT) if quit else (130, self.INTERRUPTED)
                    else:
                        program = self.start(STAND_IN_WAITS="de-2", **told)
                        self.wait_until("waiting", program)
                        # From here on a link of stage 2 waits: that is the
                        # last look.
                        (self.home / "armed").touch()
                        (self.home / "release").touch()
                        status, last = 128 + number, self.LOOK_CUT_SHORT
                    out, err = self.end_of(program)

                    self.assertEqual(program.returncode, status, err)
                    self.assertEqual(out, "")
                    self.assert_nothing_is_left(err)
                    self.assertTrue(err.endswith(last), err)
                    self.assertEqual(self.sent_by_the_front(), [number])
                    self.assertEqual(self.sent_to_each(), sent)

    def test_signal_at_the_moment_a_command_is_marked_as_sent_one_does_not_reach_it_as_well(self):
        # The program looks up whether a command has been sent a signal,
        # writes down that it now has, and sends the signal. A second
        # signal arrives when the first is written down and not sent yet:
        # its handler finds the command marked, and sends it nothing. Were
        # the look and the note two steps, the second signal could arrive
        # between them, find the command not marked, and be sent beside the
        # first.
        for moment in ("the Nix that builds", "a command of the last look"):
            with self.subTest(moment=moment):
                self.anew()
                told = {
                    "front": COMMANDS_WATCHED, "FRONT_DOES": "signal as the command is marked",
                    "FRONT_SIGNAL": str(int(signal.SIGTERM)),
                }
                if moment == "the Nix that builds":
                    program = self.start(
                        STAND_IN_WAITS="en-2", STAND_IN_FAILS="en-3", STAND_IN_IS_PAST_STOPPING="1", FRONT_AT="build",
                        **told,
                    )
                    self.wait_until("waiting", program)
                    program.send_signal(signal.SIGINT)
                    # The handler of the second one returns first.
                    self.wait_for(
                        "Ctrl-C to reach the Nix that builds",
                        lambda: signal.SIGINT in self.handled() and self.signals_nix_got(),
                    )
                    (self.home / "release").touch()
                    sent, last = {"build": [signal.SIGINT]}, self.INTERRUPTED
                else:
                    program = self.at_a_link_of_the_last_look(
                        STAND_IN_WAITS_AT_LINK="stage-2-of-3", FRONT_AT="link stage-2-of-3", **told
                    )
                    self.wait_until("waiting-at-link", program)
                    program.send_signal(signal.SIGINT)
                    sent, last = {"link stage-2-of-3": [signal.SIGINT]}, self.LOOK_CUT_SHORT
                out, err = self.end_of(program)

                self.assertEqual(program.returncode, 130, err)
                self.assertEqual(out, "")
                self.assert_nothing_is_left(err)
                self.assertTrue(err.endswith(last), err)
                # The second signal did come, at its moment.
                self.assertEqual(self.sent_by_the_front(), [signal.SIGTERM])
                self.assertEqual(self.handled(), [signal.SIGTERM, signal.SIGINT])
                self.assertEqual(self.sent_to_each(), sent)
                if moment == "the Nix that builds":
                    self.assertEqual(self.signals_nix_got(), [signal.SIGINT])

    def test_second_and_third_signal_reach_no_command_that_has_had_one(self):
        # Before the build and during the last look, a signal ends the
        # command that runs. The second and the third arrive here each at
        # the moment the program is done with the one before: the command
        # has been sent its signal, and the program has not waited for it.
        # It is sent no other, SIGTERM in the place of SIGQUIT neither. What
        # the program says and its status are those of the signals that
        # arrived.
        for first, then in (
            (signal.SIGINT, (signal.SIGINT, signal.SIGINT)), (signal.SIGINT, (signal.SIGHUP, signal.SIGHUP)),
            (signal.SIGHUP, (signal.SIGHUP, signal.SIGTERM)), (signal.SIGTERM, (signal.SIGQUIT, signal.SIGINT)),
            (signal.SIGQUIT, (signal.SIGTERM, signal.SIGQUIT)),
        ):
            for moment in ("before the build", "during the last look"):
                with self.subTest(signals=", ".join(number.name for number in (first, *then)), moment=moment):
                    self.anew()
                    told = {
                        "front": COMMANDS_WATCHED, "FRONT_DOES": "further signals as its handler returns",
                        "FRONT_SIGNAL": str(int(first)), "FRONT_THEN": " ".join(str(int(number)) for number in then),
                    }
                    if moment == "before the build":
                        (self.home / "armed").touch()
                        program = self.start(STAND_IN_WAITS_AT_LINK="sets.json", **told)
                        command, last = "link sets.json", "Interrupted before anything was built.\n"
                    else:
                        program = self.at_a_link_of_the_last_look(STAND_IN_WAITS_AT_LINK="stage-2-of-3", **told)
                        command, last = "link stage-2-of-3", self.LOOK_CUT_SHORT
                    self.wait_until("waiting-at-link", program)

                    program.send_signal(first)
                    out, err = self.end_of(program)

                    with_sigquit = signal.SIGQUIT in (first, *then)
                    self.assertEqual(program.returncode, 131 if with_sigquit else 128 + first, err)
                    self.assertEqual(out, "")
                    self.assert_nothing_is_left(err)
                    self.assertTrue(err.endswith(last), err)
                    self.assertEqual(self.sent_by_the_front(), list(then))
                    self.assertEqual(self.handled(), [first, *then])
                    self.assertEqual(self.sent_to_each(), {command: [self.passed_on(first)]})

    def test_signal_when_a_short_command_has_ended_and_is_not_waited_for_yet_ends_the_program_between_two_steps(self):
        # The system keeps a process that has ended until the program waits
        # for it. Signalled in that state, the session of such a process is
        # one that macOS does not permit to be signalled. That is no fault:
        # the command has done its work, and nothing is left to pass the
        # signal on to. Here that is a question (a single process) and the
        # two steps of a link (whose Nix has ended before them).
        for at in ("question", "steps plan"):
            for number in (signal.SIGHUP, signal.SIGINT, signal.SIGTERM):
                with self.subTest(at=at, signal=number.name):
                    self.anew()
                    program = self.start(
                        front=COMMANDS_WATCHED, FRONT_AT=at, FRONT_DOES="signal before the wait",
                        FRONT_SIGNAL=str(int(number)),
                    )
                    out, err = self.end_of(program)

                    self.assertEqual(program.returncode, 128 + number, err)
                    self.assertEqual(out, "")
                    self.assert_nothing_is_left(err)
                    self.assertTrue(err.endswith("Interrupted before anything was built.\n"), err)
                    # No Nix got the signal, and the program ended at its
                    # next step.
                    self.assertEqual([entry for entry in self.story() if " at " in entry], [])
                    self.assertEqual(self.started()[-1], at)

    def test_signal_at_the_moment_the_two_steps_start_their_nix_still_ends_that_nix(self):
        # The program passes a signal on to the session of the two steps.
        # Where they are starting their Nix at that moment, it is not in
        # the session yet: the steps note the signal, and send it to that
        # Nix when it is there. This Nix does not come to an end by itself.
        folder = self.roots / self.en["name"]
        link, out = folder / "stage-2-of-3", self.en["stages"][1]["out"]
        for number in (signal.SIGHUP, signal.SIGINT, signal.SIGTERM):
            with self.subTest(signal=number.name):
                self.anew()
                folder.mkdir(parents=True)
                (self.home / "armed").touch()
                told = {"STAND_IN_WAITS_AT_LINK": "stage-2-of-3", "FRONT_SIGNAL": str(int(number))}
                with signals_wait():
                    steps = subprocess.Popen(
                        self.steps(link, out, first=SIGNALLED_AT_THE_START_OF_NIX),
                        env={**self.environment, **told},
                        stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE, encoding="utf-8",
                        start_new_session=True, preexec_fn=default_signals,
                    )
                    self.addCleanup(self.end, steps)
                self.programs.append(steps)
                # The steps wait for their Nix: they end when it has ended.
                self.end_of(steps)

                self.assertEqual(steps.returncode, 1)
                self.assertFalse(link.is_symlink())
                self.assertTrue(self.wait_for_no_stand_in(10))

    def test_signal_that_comes_too_late_to_stop_nix_is_no_interruption_where_everything_is_built(self):
        program = self.start(STAND_IN_WAITS="en-3", STAND_IN_IS_PAST_STOPPING="1")
        self.wait_until("waiting", program)

        program.send_signal(signal.SIGTERM)
        deadline = time.monotonic() + 30
        while self.signals_nix_got() != [signal.SIGTERM]:
            self.assertLess(time.monotonic(), deadline)
            time.sleep(0.01)
        (self.home / "release").touch()
        out, err = program.communicate(timeout=30)

        # What is said and returned is what is there: every feature set.
        self.assertEqual(program.returncode, 0, err)
        self.assertEqual(out, f"{self.en['stages'][-1]['out']}\n{self.ja['stages'][-1]['out']}\n")
        self.assertTrue(err.endswith("All 2 feature sets are built.\n"), err)
        self.assertNotIn("Interrupted", err)

    def test_ctrl_c_while_a_link_is_made_is_an_interruption_and_no_failure_of_nix(self):
        # The Nix that makes the link ends with an error of its own when the
        # signal is passed on to it. The program noted the signal first.
        for case, link in (("an output that is not built", "stage-2-of-3"), ("an output that is built", "corpus")):
            with self.subTest(case=case):
                for marker in ("waiting-at-link", "release-link", "calls.jsonl"):
                    (self.home / marker).unlink(missing_ok=True)
                if link == "corpus":
                    # Its link is Nix's own, without the two steps.
                    self.built(self.en["corpus"]["out"])
                (self.home / "armed").touch()
                program = self.start(STAND_IN_WAITS_AT_LINK=link)
                self.wait_until("waiting-at-link", program)

                os.killpg(program.pid, signal.SIGINT)
                out, err = program.communicate(timeout=30)

                self.assertEqual(program.returncode, 130, err)
                self.assertEqual(out, "")
                self.assertTrue(err.endswith("Interrupted before anything was built.\n"), err)
                self.assertNotIn("Nix could not make the link", err)
                self.assertEqual(self.build_records(), [])
                self.assertTrue(self.wait_for_no_stand_in(10))

    # The early look: what the first signal during the build waits for.

    def two_sets_in_stages(self) -> dict:
        """A second feature set in stages in place of the one in a single
        stage. Where its second stage waits, the first set is finished and
        this one has a first stage: each has a newest output of its own."""
        de = self.feature_set("de", stages=2, corpus="derivation")
        self.sets = self.write_sets([self.en, de])
        return de

    def test_first_signal_during_the_build_reaches_nix_when_the_newest_output_of_each_set_is_linked_once_more(self):
        # A collection that is under way keeps the newest finished stage
        # only where the Nix that built it is still there when the
        # collection asks the Nix processes that run what they hold, or
        # where a Nix has linked it since. So the link is made first and the
        # signal is passed on afterwards.
        de = self.two_sets_in_stages()
        en3, de1 = self.link_in(self.en, "stage-3-of-3"), self.link_in(de, "stage-1-of-2")
        for number in (signal.SIGHUP, signal.SIGINT, signal.SIGTERM):
            with self.subTest(signal=number.name):
                self.anew()
                self.built(self.en["corpus"]["out"], self.en["plan"]["out"])
                program = self.start(STAND_IN_WAITS="de-2")
                self.wait_until("waiting", program)

                program.send_signal(number)
                out, err = self.end_of(program)

                self.assertEqual(program.returncode, 128 + number, err)
                self.assertEqual(out, "")
                self.assert_nothing_is_left(err)
                # One question and one link for each feature set, the
                # signal, and then the last look at all that is in the
                # store: the corpus and the plan of the first set as well,
                # which were there before the run.
                story = self.story()
                self.assertEqual(
                    story[story.index("build"):],
                    [
                        "build", "question", en3, de1, f"{number.name} at build",
                        "question", en3, de1, self.link_in(self.en, "stage-2-of-3"), self.link_in(de, "plan"),
                        self.link_in(self.en, "stage-1-of-3"), self.link_in(de, "corpus"),
                        self.link_in(self.en, "plan"), self.link_in(self.en, "corpus"),
                    ],
                )
                # The early question is about what was not built before
                # the build, and the last one about everything.
                asked = self.questions()
                self.assertEqual(asked[1], [stage["out"] for stage in self.en["stages"]] + self.outs(de))
                self.assertEqual(asked[2], self.outs(self.en) + self.outs(de))
                # Nothing is said of the early look: what Nix said last
                # before the signal is followed by what it says of it.
                self.assertIn(
                    f"building '{de['stages'][0]['derivation']}'...\nerror: interrupted by the user\n"
                    "Linking the 8 outputs that are in the store once more …\n",
                    err,
                )
                self.assertTrue(err.endswith(self.INTERRUPTED), err)

    def test_further_signal_during_the_early_look_is_passed_on_at_once_and_the_look_stops_there(self):
        # Whatever the two signals are, with one exception: a hangup behind
        # a hangup, which is the same hangup once more (the test after the
        # next one). The Nix that builds is past stopping here, so every
        # signal that it is sent is in the record.
        self.two_sets_in_stages()
        en3 = self.link_in(self.en, "stage-3-of-3")
        for first, further in (
            (signal.SIGINT, signal.SIGINT), (signal.SIGINT, signal.SIGHUP), (signal.SIGINT, signal.SIGTERM),
            (signal.SIGHUP, signal.SIGINT), (signal.SIGHUP, signal.SIGTERM), (signal.SIGTERM, signal.SIGTERM),
            (signal.SIGINT, signal.SIGQUIT), (signal.SIGHUP, signal.SIGQUIT),
        ):
            with self.subTest(signals=f"{first.name}, {further.name}"):
                self.anew()
                program = self.start(
                    front=COMMANDS_WATCHED, STAND_IN_WAITS="de-2", STAND_IN_FAILS="de-2",
                    STAND_IN_IS_PAST_STOPPING="1", STAND_IN_WAITS_AT_LINK="stage-3-of-3",
                )
                self.wait_until("waiting", program)
                # From here on a link of the first set's last stage waits:
                # that is the early look.
                (self.home / "armed").touch()
                program.send_signal(first)
                self.wait_until("waiting-at-link", program)

                # The link of the look is not let go: the further signal
                # waits for nothing. The command of the look gets it too,
                # SIGTERM where it is SIGQUIT.
                program.send_signal(further)
                self.wait_for(
                    "the further signal to reach the Nix that builds", lambda: further in self.signals_nix_got()
                )
                at_the_link = f"{self.passed_on(further).name} at {en3}"
                self.wait_for("the further signal to reach the command of the look", lambda: at_the_link in self.story())
                # The last look makes the same link, and is not to wait.
                (self.home / "release-link").touch()
                (self.home / "release").touch()
                out, err = self.end_of(program)

                # SIGQUIT ended that Nix where it was, and no last look is
                # taken. Behind any other signal it went on to its own end.
                quit = further == signal.SIGQUIT
                self.assertEqual(program.returncode, 131 if quit else 128 + first, err)
                self.assertEqual(out, "")
                self.assert_nothing_is_left(err)
                self.assertTrue(err.endswith(self.AFTER_SIGQUIT if quit else self.INTERRUPTED), err)
                # That Nix got the further signal, and not the first one
                # behind it: a Nix is ending by then, and a second signal
                # that reaches Nix 2.34 just as it ends can make it crash.
                self.assertEqual(self.signals_nix_got(), [further])
                # Each of the two was sent that one signal and no other.
                self.assertEqual(
                    self.sent_to_each(), {"build": [further], "link stage-3-of-3": [self.passed_on(further)]}
                )
                # The look stopped between two commands: the link for the
                # second feature set was not begun. What follows is the
                # question of the last look.
                started = self.started()
                self.assertEqual(
                    started[started.index("build"):][:4],
                    ["build", "question", "link stage-3-of-3", *([] if quit else ["question"])],
                )

    def test_further_signal_at_the_moment_a_command_of_the_early_look_is_started_ends_that_command_alone(self):
        # The command that is being started is sent what it cannot have
        # got. The Nix that builds got that signal when it arrived, and is
        # not sent it a second time, nor the first signal behind it.
        self.two_sets_in_stages()
        program = self.start(
            front=COMMANDS_WATCHED, STAND_IN_WAITS="de-2", STAND_IN_FAILS="de-2", STAND_IN_IS_PAST_STOPPING="1",
            STAND_IN_WAITS_AT_LINK="stage-3-of-3", FRONT_AT="link stage-3-of-3", FRONT_DOES="signal at the start",
            FRONT_WAITS_FOR="waiting-at-link", FRONT_SIGNAL=str(int(signal.SIGTERM)),
        )
        self.wait_until("waiting", program)
        (self.home / "armed").touch()

        program.send_signal(signal.SIGINT)
        self.wait_for("the further signal to reach the Nix that builds", lambda: signal.SIGTERM in self.signals_nix_got())
        at_the_link = f"SIGTERM at {self.link_in(self.en, 'stage-3-of-3')}"
        self.wait_for("the further signal to reach the command of the look", lambda: at_the_link in self.story())
        (self.home / "release-link").touch()
        (self.home / "release").touch()
        out, err = self.end_of(program)

        self.assertEqual(program.returncode, 130, err)
        self.assert_nothing_is_left(err)
        self.assertEqual(self.signals_nix_got(), [signal.SIGTERM])
        self.assertEqual(self.sent_to_each(), {"build": [signal.SIGTERM], "link stage-3-of-3": [signal.SIGTERM]})
        started = self.started()
        self.assertEqual(started[started.index("build"):][:4], ["build", "question", "link stage-3-of-3", "question"])

    def test_hangup_once_more_while_the_first_one_is_dealt_with_is_the_same_hangup(self):
        # A terminal that is closed can bring the program two hangups: under
        # zsh the second can follow a millisecond behind the first, while
        # the program deals with that one. Taken for a further signal, it
        # would be passed on at once, in front of the early look or in the
        # middle of it, and the newest stage would be linked when the Nix
        # that built it has ended. So it is neither noted nor passed on, at
        # whichever moment of the first one it arrives: the look is taken to
        # its end, and the Nix that builds (past stopping here, so that
        # every arrival is in the record) gets one hangup, behind the look.
        de = self.two_sets_in_stages()
        look = ["question", self.link_in(self.en, "stage-3-of-3"), self.link_in(de, "stage-1-of-2")]
        hangup = str(int(signal.SIGHUP))
        for moment, told in (
            ("the first one has just been noted", {"FRONT_DOES": "the same signal once more as it is noted"}),
            (
                "the program asks whether the build is there",
                {"FRONT_DOES": "signal at the question whether the build is there", "FRONT_SIGNAL": hangup},
            ),
            (
                "the question of the early look is being started",
                {"FRONT_AT": "question", "FRONT_NTH": "2", "FRONT_DOES": "signal at the start", "FRONT_SIGNAL": hangup},
            ),
            (
                "the first link of the early look is made, and the second is not begun",
                {"FRONT_AT": "link stage-3-of-3", "FRONT_DOES": "signal at the end", "FRONT_SIGNAL": hangup},
            ),
        ):
            with self.subTest(moment=moment):
                self.anew()
                program = self.start(
                    front=COMMANDS_WATCHED, STAND_IN_WAITS="de-2", STAND_IN_FAILS="de-2",
                    STAND_IN_IS_PAST_STOPPING="1", **told,
                )
                self.wait_until("waiting", program)
                before = len(self.story())

                program.send_signal(signal.SIGHUP)
                self.wait_for("the hangup to reach the Nix that builds", self.signals_nix_got)
                self.assertEqual(self.story()[before:], [*look, "SIGHUP at build"])
                (self.home / "release").touch()
                out, err = self.end_of(program)

                self.assertEqual(program.returncode, 129, err)
                self.assertEqual(out, "")
                self.assert_nothing_is_left(err)
                self.assertTrue(err.endswith(self.INTERRUPTED), err)
                self.assertEqual(self.signals_nix_got(), [signal.SIGHUP])
                # No command of the look was sent it either.
                self.assertEqual([entry for entry in self.story() if entry.startswith("SIGHUP at ")], ["SIGHUP at build"])
                # And the second hangup did come, at its moment: nothing
                # else in this round shows that.
                self.assertEqual(self.sent_by_the_front(), [signal.SIGHUP])

    def test_hangup_when_the_program_is_done_with_the_first_one_is_not_sent_to_the_nix_that_has_had_the_first(self):
        # The second hangup arrives at the moment the handler has returned
        # from the first: the early look is over, and the first is passed
        # on. It is the same hangup once more, as at every other moment.
        # The Nix that builds has had its signal, and the program sends it
        # no second one (past stopping here, so that every arrival is in
        # the record).
        program = self.start(
            front=COMMANDS_WATCHED, STAND_IN_WAITS="en-2", STAND_IN_FAILS="en-3", STAND_IN_IS_PAST_STOPPING="1",
            FRONT_DOES="the same signal once more as its handler returns", FRONT_SIGNAL=str(int(signal.SIGHUP)),
        )
        self.wait_until("waiting", program)
        before = len(self.story())

        program.send_signal(signal.SIGHUP)
        self.wait_for("the program to be done with both hangups", lambda: self.handled() == [signal.SIGHUP] * 2)
        self.wait_for("the first hangup to reach the Nix that builds", self.signals_nix_got)
        self.assertEqual(self.story()[before:], ["question", self.link_in(self.en, "stage-1-of-3"), "SIGHUP at build"])
        (self.home / "release").touch()
        out, err = self.end_of(program)

        self.assertEqual(program.returncode, 129, err)
        self.assert_nothing_is_left(err)
        self.assertTrue(err.endswith(self.INTERRUPTED), err)
        # The second hangup did come, and that Nix got the first alone.
        self.assertEqual(self.sent_by_the_front(), [signal.SIGHUP])
        self.assertEqual(self.signals_nix_got(), [signal.SIGHUP])
        self.assertEqual(self.sent_to_each(), {"build": [signal.SIGHUP]})

    def test_further_signal_when_the_first_one_has_been_passed_on_is_not_sent_to_the_nix_that_has_had_the_first(self):
        # An impatient second Ctrl-C, a terminal that is closed on top of
        # one, a kill behind a hangup. To Nix the three are one signal, and
        # a second one that reaches Nix 2.34 just as it ends can make it
        # crash. So the Nix that builds is sent the first, behind the early
        # look, and no later one of them. (Two hangups are not among these:
        # the second is the first once more, and the tests of the hangup
        # have that.)
        for first, further in (
            (signal.SIGINT, signal.SIGINT), (signal.SIGINT, signal.SIGHUP), (signal.SIGHUP, signal.SIGTERM),
            (signal.SIGTERM, signal.SIGINT), (signal.SIGTERM, signal.SIGTERM),
        ):
            with self.subTest(signals=f"{first.name}, {further.name}"):
                self.anew()
                program = self.start(
                    front=COMMANDS_WATCHED, STAND_IN_WAITS="en-2", STAND_IN_FAILS="en-3",
                    STAND_IN_IS_PAST_STOPPING="1",
                )
                self.wait_until("waiting", program)
                before = len(self.story())

                program.send_signal(first)
                self.wait_for(
                    "the first signal to reach the Nix that builds",
                    lambda: self.handled() == [first] and self.signals_nix_got() == [first],
                )
                program.send_signal(further)
                self.wait_for("the program to be done with the further signal", lambda: self.handled() == [first, further])
                self.assertEqual(
                    self.story()[before:],
                    ["question", self.link_in(self.en, "stage-1-of-3"), f"{first.name} at build"],
                )
                (self.home / "release").touch()
                out, err = self.end_of(program)

                self.assertEqual(program.returncode, 128 + first, err)
                self.assertEqual(out, "")
                self.assert_nothing_is_left(err)
                self.assertEqual(err.count("Interrupted"), 1)
                self.assertTrue(err.endswith(self.INTERRUPTED), err)
                self.assertEqual(self.signals_nix_got(), [first])
                self.assertEqual(self.sent_to_each(), {"build": [first]})

    def test_ctrl_c_again_and_again_reaches_each_nix_once(self):
        # An impatient hand: Ctrl-C while Nix builds, a second one during
        # the early look, a third at the moment the program is done with
        # the second, a fourth behind the look, and a fifth during the last
        # look. The Nix that builds gets one of them, the second: the first
        # is held for the look, and is not sent behind it. The command of a
        # look gets the one that arrives while it runs, and no other.
        self.two_sets_in_stages()
        interrupt = str(int(signal.SIGINT))
        program = self.start(
            front=COMMANDS_WATCHED, STAND_IN_WAITS="de-2", STAND_IN_FAILS="de-2", STAND_IN_IS_PAST_STOPPING="1",
            STAND_IN_WAITS_AT_LINK="stage-3-of-3", FRONT_DOES="further signals as its handler returns",
            FRONT_SIGNAL=interrupt, FRONT_THEN=interrupt,
        )
        self.wait_until("waiting", program)
        # From here on a link of the first set's last stage waits: in the
        # early look, and in the last one.
        (self.home / "armed").touch()
        program.send_signal(signal.SIGINT)
        self.wait_until("waiting-at-link", program)

        # The second, and the third with it: the front sends that one when
        # the handler has returned from the second, which is the first of
        # its calls that returns. The first call returns when the look is
        # over.
        program.send_signal(signal.SIGINT)
        self.wait_for("the program to be done with three of them", lambda: len(self.handled()) == 3)
        program.send_signal(signal.SIGINT)
        self.wait_for("the program to be done with the fourth", lambda: len(self.handled()) == 4)
        self.assertEqual(self.signals_nix_got(), [signal.SIGINT])
        (self.home / "waiting-at-link").unlink()
        (self.home / "release").touch()
        self.wait_until("waiting-at-link", program)

        program.send_signal(signal.SIGINT)
        out, err = self.end_of(program)

        self.assertEqual(program.returncode, 130, err)
        self.assertEqual(out, "")
        self.assert_nothing_is_left(err)
        self.assertTrue(err.endswith(self.LOOK_CUT_SHORT_AGAIN), err)
        self.assertEqual(self.handled(), [signal.SIGINT] * 5)
        self.assertEqual(self.sent_by_the_front(), [signal.SIGINT])
        self.assertEqual(self.signals_nix_got(), [signal.SIGINT])
        self.assertEqual(
            self.sent_to_each(),
            {"build": [signal.SIGINT], "link stage-3-of-3": [signal.SIGINT], "link stage-3-of-3 (2)": [signal.SIGINT]},
        )
        # Of the three that were sent one, the program still remembers the
        # Nix that builds when it ends: a command of a look is forgotten
        # when it has ended, so what is kept does not grow with the run.
        self.assertEqual((self.home / "remembered").read_text(), "1\n")

    def test_ctrl_c_and_then_a_terminal_that_is_closed_bring_the_nix_that_builds_one_signal(self):
        # Ctrl-C, and the terminal is closed on top of it, which can bring
        # two hangups: here the second one arrives at the moment the
        # program is done with the first. During the early look, the first
        # hangup is the signal that the Nix which builds gets, in place of
        # Ctrl-C. Behind the look that Nix has had Ctrl-C, and gets neither.
        self.two_sets_in_stages()
        for moment in ("during the early look", "behind the early look"):
            with self.subTest(moment=moment):
                self.anew()
                program = self.start(
                    front=COMMANDS_WATCHED, STAND_IN_WAITS="de-2", STAND_IN_FAILS="de-2",
                    STAND_IN_IS_PAST_STOPPING="1", STAND_IN_WAITS_AT_LINK="stage-3-of-3",
                    FRONT_DOES="the same signal once more as its handler returns",
                    FRONT_SIGNAL=str(int(signal.SIGHUP)),
                )
                self.wait_until("waiting", program)
                during = moment == "during the early look"
                if during:
                    # From here on a link of the first set's last stage
                    # waits: that is the early look.
                    (self.home / "armed").touch()
                program.send_signal(signal.SIGINT)
                if during:
                    self.wait_until("waiting-at-link", program)
                else:
                    self.wait_for(
                        "Ctrl-C to reach the Nix that builds",
                        lambda: self.handled() == [signal.SIGINT] and self.signals_nix_got() == [signal.SIGINT],
                    )

                program.send_signal(signal.SIGHUP)
                self.wait_for("the program to be done with all three", lambda: len(self.handled()) == 3)
                got = signal.SIGHUP if during else signal.SIGINT
                self.wait_for("a signal to reach the Nix that builds", lambda: got in self.signals_nix_got())
                # The last look makes the same link, and is not to wait.
                (self.home / "release-link").touch()
                (self.home / "release").touch()
                out, err = self.end_of(program)

                self.assertEqual(program.returncode, 130, err)
                self.assertEqual(out, "")
                self.assert_nothing_is_left(err)
                self.assertTrue(err.endswith(self.INTERRUPTED), err)
                self.assertEqual(self.sent_by_the_front(), [signal.SIGHUP])
                self.assertEqual(self.signals_nix_got(), [got])
                self.assertEqual(
                    self.sent_to_each(),
                    {"build": [got], **({"link stage-3-of-3": [signal.SIGHUP]} if during else {})},
                )

    def test_two_signals_in_the_same_moment_during_the_build_end_the_program_as_one_does(self):
        # Of two signals that wait at the same time, Python hands the
        # program one, and the other when the program is done with the
        # first. So the other one waits for the early look as well, also
        # where it is SIGQUIT; where SIGQUIT is the one that is handed over
        # first, there is no look.
        de = self.two_sets_in_stages()
        early = ["question", self.link_in(self.en, "stage-3-of-3"), self.link_in(de, "stage-1-of-2")]
        for first, second in (
            (signal.SIGHUP, signal.SIGTERM), (signal.SIGTERM, signal.SIGINT), (signal.SIGINT, signal.SIGINT),
            (signal.SIGINT, signal.SIGQUIT), (signal.SIGQUIT, signal.SIGTERM),
        ):
            with self.subTest(signals=f"{first.name}, {second.name}"):
                self.anew()
                self.built(self.en["corpus"]["out"], self.en["plan"]["out"])
                program = self.start(STAND_IN_WAITS="de-2")
                self.wait_until("waiting", program)

                # The program is stopped while the two are sent, so both
                # wait for it when it goes on.
                program.send_signal(signal.SIGSTOP)
                program.send_signal(first)
                program.send_signal(second)
                program.send_signal(signal.SIGCONT)
                out, err = self.end_of(program)

                with_sigquit = signal.SIGQUIT in (first, second)
                self.assertIn(program.returncode, {131} if with_sigquit else {128 + first, 128 + second}, err)
                self.assertEqual(out, "")
                self.assert_nothing_is_left(err)
                self.assertTrue(err.endswith(self.AFTER_SIGQUIT if with_sigquit else self.INTERRUPTED), err)
                # No signal reached the Nix that builds in the middle of
                # the early look: behind all of it, or with none taken.
                story = self.story()
                reached = next(index for index, entry in enumerate(story) if entry.endswith(" at build"))
                self.assertIn(story[story.index("build") + 1 : reached], ([], early) if with_sigquit else (early,))

    def test_of_two_signals_in_the_same_moment_during_the_build_nix_gets_the_one_that_python_hands_over_first(self):
        # The same two signals, with a Nix that is past stopping, so that
        # every arrival is in the record. Python hands the program the one
        # with the lower number first. That one is passed on behind the
        # early look. The other is handed over when the program is done
        # with the first: the Nix that builds has had its signal by then,
        # and is not sent this one. SIGQUIT it is sent whatever it has had.
        de = self.two_sets_in_stages()
        early = ["question", self.link_in(self.en, "stage-3-of-3"), self.link_in(de, "stage-1-of-2")]
        for first, second, got in (
            (signal.SIGHUP, signal.SIGTERM, [signal.SIGHUP]), (signal.SIGTERM, signal.SIGINT, [signal.SIGINT]),
            (signal.SIGINT, signal.SIGHUP, [signal.SIGHUP]), (signal.SIGINT, signal.SIGQUIT, [signal.SIGINT, signal.SIGQUIT]),
        ):
            with self.subTest(signals=f"{first.name}, {second.name}"):
                self.anew()
                self.built(self.en["corpus"]["out"], self.en["plan"]["out"])
                program = self.start(
                    front=COMMANDS_WATCHED, STAND_IN_WAITS="de-2", STAND_IN_FAILS="de-2",
                    STAND_IN_IS_PAST_STOPPING="1",
                )
                self.wait_until("waiting", program)

                # The program is stopped while the two are sent, so both
                # wait for it when it goes on.
                program.send_signal(signal.SIGSTOP)
                program.send_signal(first)
                program.send_signal(second)
                program.send_signal(signal.SIGCONT)
                self.wait_for("the program to be done with both", lambda: len(self.handled()) == 2)
                self.wait_for("what was passed on to reach the Nix that builds", lambda: got[-1] in self.signals_nix_got())
                (self.home / "release").touch()
                out, err = self.end_of(program)

                with_sigquit = signal.SIGQUIT in got
                self.assertEqual(program.returncode, 131 if with_sigquit else 128 + got[0], err)
                self.assertEqual(out, "")
                self.assert_nothing_is_left(err)
                self.assertTrue(err.endswith(self.AFTER_SIGQUIT if with_sigquit else self.INTERRUPTED), err)
                self.assertEqual(self.handled(), sorted([first, second]))
                self.assertEqual(self.sent_to_each(), {"build": got})
                # What that Nix wrote down is what it was sent. Where
                # SIGQUIT follows right behind the other signal, it can end
                # the stand-in before that one is written down.
                self.assertIn(self.signals_nix_got(), (got, got[-1:]) if with_sigquit else (got,))
                # And nothing reached it before the early look was over.
                story = self.story()
                reached = next(index for index, entry in enumerate(story) if entry.endswith(" at build"))
                self.assertEqual(story[story.index("build") + 1 : reached], early)

    def test_early_look_that_nix_does_not_answer_says_nothing_and_the_signal_is_passed_on(self):
        program = self.start(STAND_IN_WAITS="en-2", STAND_IN_FAILS="en-3", STAND_IN_IS_PAST_STOPPING="1")
        self.wait_until("waiting", program)
        (self.home / "validity-fails").touch()

        program.send_signal(signal.SIGTERM)
        self.wait_for("the signal to reach the Nix that builds", lambda: self.signals_nix_got() == [signal.SIGTERM])
        # From here on Nix answers: the last look finds what the early one
        # did not.
        (self.home / "validity-fails").unlink()
        (self.home / "release").touch()
        out, err = self.end_of(program)

        self.assertEqual(program.returncode, 143, err)
        story = self.story()
        self.assertEqual(story[story.index("build"):][:3], ["build", "question", "SIGTERM at build"])
        self.assertNotIn("Nix did not say", err)
        self.assertTrue(err.endswith(self.INTERRUPTED), err)
        self.assert_nothing_is_left(err)

    def test_early_look_whose_link_nix_does_not_make_goes_on_to_the_next_set_and_says_nothing(self):
        de = self.two_sets_in_stages()
        program = self.start(STAND_IN_WAITS="de-2", STAND_IN_FAILS="de-2", STAND_IN_IS_PAST_STOPPING="1")
        self.wait_until("waiting", program)
        (self.home / "links-fail").touch()

        program.send_signal(signal.SIGHUP)
        self.wait_for("the signal to reach the Nix that builds", lambda: self.signals_nix_got() == [signal.SIGHUP])
        (self.home / "links-fail").unlink()
        (self.home / "release").touch()
        out, err = self.end_of(program)

        self.assertEqual(program.returncode, 129, err)
        story = self.story()
        self.assertEqual(
            story[story.index("build"):][:5],
            ["build", "question", self.link_in(self.en, "stage-3-of-3"), self.link_in(de, "stage-1-of-2"),
             "SIGHUP at build"],
        )
        self.assertNotIn("Nix could not make the link", err)
        self.assertTrue(err.endswith(self.INTERRUPTED), err)
        self.assert_nothing_is_left(err)

    def test_early_look_passes_over_a_feature_set_of_which_this_run_has_finished_nothing(self):
        # The first feature set was built before this run. It has no newest
        # output to link, and the look goes on to the second.
        de = self.two_sets_in_stages()
        self.built(*self.outs(self.en))
        program = self.start(STAND_IN_WAITS="de-2")
        self.wait_until("waiting", program)

        program.send_signal(signal.SIGTERM)
        out, err = self.end_of(program)

        self.assertEqual(program.returncode, 143, err)
        story = self.story()
        self.assertEqual(
            story[story.index("build"):][:4],
            ["build", "question", self.link_in(de, "stage-1-of-2"), "SIGTERM at build"],
        )
        self.assertTrue(err.endswith(self.INTERRUPTED), err)
        self.assert_nothing_is_left(err)

    def test_early_look_links_the_newest_output_of_a_set_also_where_that_is_its_plan_or_its_corpus(self):
        # The newest output that the run has finished of a feature set is
        # the one a collection under way may not have seen, whatever kind
        # of output it is: here the first stage of the second set is not
        # finished, or not even its plan.
        de = self.two_sets_in_stages()
        en3 = self.link_in(self.en, "stage-3-of-3")
        for waits, newest in (("de-1", "plan"), ("de-plan", "corpus")):
            with self.subTest(newest=newest):
                self.anew()
                program = self.start(STAND_IN_WAITS=waits)
                self.wait_until("waiting", program)
                before = len(self.story())

                program.send_signal(signal.SIGINT)
                out, err = self.end_of(program)

                self.assertEqual(program.returncode, 130, err)
                self.assertEqual(
                    self.story()[before:][:4], ["question", en3, self.link_in(de, newest), "SIGINT at build"]
                )
                self.assertTrue(err.endswith(self.INTERRUPTED), err)
                self.assert_nothing_is_left(err)

    def test_fault_in_the_early_look_still_passes_the_signal_on(self):
        # A fault that is none of Nix's leaves the program as a traceback.
        # The Nix that builds is not left behind for it.
        program = self.start(
            front=COMMANDS_WATCHED, STAND_IN_WAITS="en-2", FRONT_AT="question", FRONT_NTH="2",
            FRONT_DOES="start fails",
        )
        self.wait_until("waiting", program)

        program.send_signal(signal.SIGTERM)
        out, err = self.end_of(program)

        self.assertIn("RuntimeError: the front fails this start", err)
        self.assertEqual(program.returncode, 1, err)
        self.assertEqual(self.signals_nix_got(), [signal.SIGTERM])
        # The program did not wait for that Nix, which ended by the signal.
        self.assertTrue(self.wait_for_no_stand_in(10))

    def test_command_of_the_early_look_that_cannot_be_started_says_nothing_and_the_signal_is_passed_on(self):
        # The system refuses the start, as where the user has no process
        # left. That is no fault of the program: what the early look does
        # not learn is left to the last one, as where Nix does not answer.
        program = self.start(
            front=COMMANDS_WATCHED, STAND_IN_WAITS="en-2", FRONT_AT="question", FRONT_NTH="2",
            FRONT_DOES="start is refused",
        )
        self.wait_until("waiting", program)

        program.send_signal(signal.SIGTERM)
        out, err = self.end_of(program)

        self.assertEqual(program.returncode, 143, err)
        self.assertEqual(self.signals_nix_got(), [signal.SIGTERM])
        self.assertNotIn("could not be started", err)
        self.assertTrue(err.endswith(self.INTERRUPTED), err)
        self.assert_nothing_is_left(err)

    def test_signal_when_the_build_has_just_ended_takes_no_early_look(self):
        # The system has handed the end of the Nix that builds to the
        # program, which has not written it down yet. There is no Nix left
        # to take a look beside, and its number is no longer its own.
        program = self.start(
            front=COMMANDS_WATCHED, FRONT_AT="build", FRONT_DOES="signal after the wait",
            FRONT_SIGNAL=str(int(signal.SIGTERM)),
        )
        out, err = self.end_of(program)

        # One question behind the build, that of the last look.
        started = self.started()
        self.assertEqual(
            started[started.index("build"):],
            ["build", "question", "link stage-3-of-3", "link features", "link stage-2-of-3", "link corpus",
             "link stage-1-of-3", "link plan", "link corpus"],
        )
        # The signal came too late to stop anything: everything is there.
        self.assertEqual(program.returncode, 0, err)
        self.assertEqual(out, f"{self.en['stages'][-1]['out']}\n{self.ja['stages'][-1]['out']}\n")
        self.assert_nothing_is_left(err)

    def test_signal_during_the_last_look_takes_no_early_look_though_the_number_of_the_build_is_taken_anew(self):
        # The system gives the number of a process that was waited for to
        # one that it starts later. That there is a process of the number
        # says nothing of the Nix that built, once the program has written
        # down that this Nix ended. An early look would be taken in the
        # middle of the last one, and the signal would stop nothing.
        program = self.start(
            front=COMMANDS_WATCHED, FRONT_AT="question", FRONT_NTH="2", FRONT_DOES="signal at the end",
            FRONT_SIGNAL=str(int(signal.SIGTERM)), FRONT_NUMBER_LIVES_ON="build",
        )
        out, err = self.end_of(program)

        self.assertEqual(self.started()[-2:], ["build", "question"])
        self.assertEqual(program.returncode, 143, err)
        self.assertEqual(out, "")
        self.assertTrue(err.endswith(self.LOOK_CUT_SHORT), err)
        self.assert_nothing_is_left(err)

    # The last look, and a signal during it.

    def at_a_link_of_the_last_look(self, **environment: str) -> subprocess.Popen:
        """Start the program and let the build go to its end, so that the
        last look comes to the link of stage 2: the stand-in is told by
        STAND_IN_WAITS_..._LINK in `environment` where to wait in it."""
        program = self.start(STAND_IN_WAITS="en-3", **environment)
        self.wait_until("waiting", program)
        # From here on a link of stage 2 waits: that is the last look.
        (self.home / "armed").touch()
        (self.home / "release").touch()
        return program

    def test_first_signal_during_the_last_look_ends_the_command_that_runs_and_cuts_the_look_short(self):
        program = self.at_a_link_of_the_last_look(STAND_IN_WAITS_AT_LINK="stage-2-of-3")
        self.wait_until("waiting-at-link", program)

        program.send_signal(signal.SIGHUP)
        out, err = self.end_of(program)

        self.assertEqual(program.returncode, 129, err)
        self.assertEqual(out, "")
        # The Nix that was writing a link anew got the signal itself and
        # ended by it. It was not killed, and it is not left behind.
        self.assert_nothing_is_left(err)
        # No early look either: the build had ended. And no further link.
        story = self.story()
        stage2 = self.link_in(self.en, "stage-2-of-3")
        self.assertEqual(
            story[story.index("build"):],
            ["build", "question", self.link_in(self.en, "stage-3-of-3"), self.link_in(self.ja, "features"), stage2,
             f"SIGHUP at {stage2}"],
        )
        # Nothing is said of how far the feature sets are, or of what is
        # kept: the look did not come to its end.
        self.assertTrue(
            err.endswith("Linking the 7 outputs that are in the store once more …\n" + self.LOOK_CUT_SHORT), err
        )
        self.assertNotIn("is kept by its link", err)

    def test_second_signal_during_the_last_look_cuts_it_short_and_the_first_one_names_the_status(self):
        program = self.start(STAND_IN_WAITS="en-3", STAND_IN_WAITS_AT_LINK="stage-1-of-3")
        self.wait_until("waiting", program)
        # From here on a link of stage 1 waits. The early look does not
        # make it, since stage 2 is the newest: the last look comes to it.
        (self.home / "armed").touch()
        program.send_signal(signal.SIGTERM)
        self.wait_until("waiting-at-link", program)

        program.send_signal(signal.SIGINT)
        out, err = self.end_of(program)

        self.assertEqual(program.returncode, 143, err)
        self.assertEqual(out, "")
        self.assert_nothing_is_left(err)
        story = self.story()
        stage2, stage1 = self.link_in(self.en, "stage-2-of-3"), self.link_in(self.en, "stage-1-of-3")
        # The last look takes the two feature sets in turn, and the second
        # has its corpus in the store, which was copied.
        self.assertEqual(
            story[story.index("build"):],
            ["build", "question", stage2, "SIGTERM at build", "question", stage2, self.link_in(self.ja, "corpus"),
             stage1, f"SIGINT at {stage1}"],
        )
        linking = "Linking the 5 outputs that are in the store once more …\n"
        self.assertTrue(err.endswith(linking + self.LOOK_CUT_SHORT_AGAIN), err)
        self.assertNotIn("is kept by its link", err)

    def test_third_signal_during_the_last_look_cuts_it_short_and_the_first_one_names_the_status(self):
        # Two signals while Nix builds, which that Nix outlives, and a
        # third one when the last look waits for a link: no signal is the
        # last one that the program takes. The Nix that builds is sent the
        # first of them alone, and the command of the look the third: it is
        # the first that this command is sent.
        self.two_sets_in_stages()
        program = self.start(
            front=COMMANDS_WATCHED, STAND_IN_WAITS="de-2", STAND_IN_FAILS="de-2", STAND_IN_IS_PAST_STOPPING="1",
            STAND_IN_WAITS_AT_LINK="stage-3-of-3",
        )
        self.wait_until("waiting", program)
        for number, dealt_with in ((signal.SIGINT, [signal.SIGINT]), (signal.SIGTERM, [signal.SIGINT, signal.SIGTERM])):
            program.send_signal(number)
            self.wait_for(f"the program to be done with {number.name}", lambda: self.handled() == dealt_with)
            self.wait_for("Ctrl-C to reach the Nix that builds", lambda: signal.SIGINT in self.signals_nix_got())
        # From here on a link of the first set's last stage waits. The
        # early look has made it: the last look comes to it.
        (self.home / "armed").touch()
        (self.home / "release").touch()
        self.wait_until("waiting-at-link", program)

        program.send_signal(signal.SIGHUP)
        out, err = self.end_of(program)

        self.assertEqual(program.returncode, 130, err)
        self.assertEqual(out, "")
        self.assert_nothing_is_left(err)
        en3 = self.link_in(self.en, "stage-3-of-3")
        self.assertEqual(self.story()[-2:], [en3, f"SIGHUP at {en3}"])
        linking = "Linking the 8 outputs that are in the store once more …\n"
        self.assertTrue(err.endswith(linking + self.LOOK_CUT_SHORT_AGAIN), err)
        self.assertEqual(self.sent_to_each(), {"build": [signal.SIGINT], "link stage-3-of-3 (2)": [signal.SIGHUP]})

    def hangup_and_then_a_last_look_that_waits(self) -> subprocess.Popen:
        """A run that a hangup has ended while Nix built, and whose last
        look waits at the link of the first set's last stage. The program
        is done with that hangup, and the Nix that built has had it."""
        self.two_sets_in_stages()
        program = self.start(
            front=COMMANDS_WATCHED, STAND_IN_WAITS="de-2", STAND_IN_FAILS="de-2", STAND_IN_IS_PAST_STOPPING="1",
            STAND_IN_WAITS_AT_LINK="stage-3-of-3",
        )
        self.wait_until("waiting", program)
        program.send_signal(signal.SIGHUP)
        self.wait_for("the program to be done with the first hangup", lambda: self.handled() == [signal.SIGHUP])
        self.wait_for("that hangup to reach the Nix that builds", lambda: self.signals_nix_got())
        # From here on a link of the first set's last stage waits. The
        # early look has made it: the last look comes to it.
        (self.home / "armed").touch()
        (self.home / "release").touch()
        self.wait_until("waiting-at-link", program)
        return program

    def test_second_hangup_of_a_run_is_the_same_hangup_whenever_it_comes(self):
        # A terminal that is closed can bring two hangups, and the second
        # comes when the shell has ended: a millisecond behind the first,
        # or as much later as the shell takes. So the second SIGHUP of a run
        # is the first once more, also when the program is long done with
        # the first. Here it comes during the last look. It is not noted:
        # the command that runs is sent nothing, and the look is taken to
        # its end. (A program that took it for a further signal would end
        # that command, and the look would stop there.)
        program = self.hangup_and_then_a_last_look_that_waits()
        en3 = self.link_in(self.en, "stage-3-of-3")

        program.send_signal(signal.SIGHUP)
        self.wait_for("the program to be done with the second hangup", lambda: self.handled() == [signal.SIGHUP] * 2)
        self.assertEqual(self.story()[-1], en3)
        self.assertEqual(self.sent_to_each(), {"build": [signal.SIGHUP]})
        self.assertIsNone(program.poll())
        (self.home / "release-link").touch()
        out, err = self.end_of(program)

        self.assertEqual(program.returncode, 129, err)
        self.assertEqual(out, "")
        self.assert_nothing_is_left(err)
        self.assertIn("Linking the 8 outputs that are in the store once more …\n", err)
        self.assertNotIn("during the last look", err)
        self.assertTrue(err.endswith(self.INTERRUPTED), err)
        # Every link of the look was made behind the second hangup.
        story = self.story()
        self.assertEqual(len(story[story.index(en3, story.index("SIGHUP at build")):]), 8)
        self.assertEqual(self.signals_nix_got(), [signal.SIGHUP])
        self.assertEqual(self.sent_to_each(), {"build": [signal.SIGHUP]})

    def test_third_hangup_of_a_run_is_a_further_signal(self):
        # Only the second is the first once more. The third ends the
        # command that runs, which has been sent none, and the look stops
        # there. The Nix that builds has had the first and is sent no other.
        program = self.hangup_and_then_a_last_look_that_waits()
        en3 = self.link_in(self.en, "stage-3-of-3")
        program.send_signal(signal.SIGHUP)
        self.wait_for("the program to be done with the second hangup", lambda: self.handled() == [signal.SIGHUP] * 2)
        self.assertEqual(self.story()[-1], en3)

        program.send_signal(signal.SIGHUP)
        out, err = self.end_of(program)

        self.assertEqual(program.returncode, 129, err)
        self.assertEqual(out, "")
        self.assert_nothing_is_left(err)
        self.assertEqual(self.story()[-2:], [en3, f"SIGHUP at {en3}"])
        linking = "Linking the 8 outputs that are in the store once more …\n"
        self.assertTrue(err.endswith(linking + self.LOOK_CUT_SHORT_AGAIN), err)
        self.assertEqual(self.handled(), [signal.SIGHUP] * 3)
        self.assertEqual(self.signals_nix_got(), [signal.SIGHUP])
        self.assertEqual(self.sent_to_each(), {"build": [signal.SIGHUP], "link stage-3-of-3 (2)": [signal.SIGHUP]})

    def test_signal_behind_the_second_hangup_of_a_run_is_a_further_signal_whatever_it_is(self):
        # A terminal that is closed has brought its two hangups, and the
        # second was the first once more. What comes behind them is a signal
        # like any other, whichever it is: it ends the command that runs,
        # which has been sent none, and the look stops there. A command that
        # writes a link gets SIGTERM for SIGQUIT, and the status is 131 then.
        # (A program that asked of every signal whether it is the second
        # hangup would take none from here on, until a third SIGHUP.)
        for number, status in ((signal.SIGINT, 129), (signal.SIGTERM, 129), (signal.SIGQUIT, 131)):
            with self.subTest(signal=number.name):
                self.anew()
                program = self.hangup_and_then_a_last_look_that_waits()
                en3 = self.link_in(self.en, "stage-3-of-3")
                program.send_signal(signal.SIGHUP)
                self.wait_for(
                    "the program to be done with the second hangup", lambda: self.handled() == [signal.SIGHUP] * 2
                )
                self.assertEqual(self.story()[-1], en3)

                program.send_signal(number)
                out, err = self.end_of(program)

                sent = self.passed_on(number)
                self.assertEqual(program.returncode, status, err)
                self.assertEqual(out, "")
                self.assert_nothing_is_left(err)
                self.assertEqual(self.story()[-2:], [en3, f"{sent.name} at {en3}"])
                linking = "Linking the 8 outputs that are in the store once more …\n"
                self.assertTrue(err.endswith(linking + self.LOOK_CUT_SHORT_AGAIN), err)
                self.assertEqual(self.handled(), [signal.SIGHUP, signal.SIGHUP, number])
                self.assertEqual(self.signals_nix_got(), [signal.SIGHUP])
                self.assertEqual(self.sent_to_each(), {"build": [signal.SIGHUP], "link stage-3-of-3 (2)": [sent]})

    def test_sigquit_behind_the_second_hangup_of_a_run_reaches_the_nix_that_builds_at_once(self):
        # The two hangups of a closed terminal came while Nix built, and that
        # Nix does not stop. Ctrl-\ still ends it at once, and the program
        # with it.
        program = self.start(
            front=COMMANDS_WATCHED, STAND_IN_WAITS="en-2", STAND_IN_FAILS="en-3", STAND_IN_IS_PAST_STOPPING="1"
        )
        self.wait_until("waiting", program)
        program.send_signal(signal.SIGHUP)
        self.wait_for(
            "the first hangup to reach the Nix that builds",
            lambda: self.handled() == [signal.SIGHUP] and self.signals_nix_got() == [signal.SIGHUP],
        )
        program.send_signal(signal.SIGHUP)
        self.wait_for("the program to be done with the second hangup", lambda: self.handled() == [signal.SIGHUP] * 2)
        self.assertIsNone(program.poll())

        program.send_signal(signal.SIGQUIT)
        out, err = self.end_of(program)

        self.assertEqual(program.returncode, 131, err)
        self.assertEqual(out, "")
        self.assert_nothing_is_left(err)
        self.assertEqual(self.handled(), [signal.SIGHUP, signal.SIGHUP, signal.SIGQUIT])
        self.assertEqual(self.signals_nix_got(), [signal.SIGHUP, signal.SIGQUIT])
        self.assertTrue(err.endswith(self.AFTER_SIGQUIT), err)

    def test_fourth_hangup_of_a_run_is_a_further_signal_like_the_third(self):
        # Only the second hangup is the first once more, and not every
        # second one. The third comes while Nix builds: it is noted, and the
        # Nix that builds, which has had the first, is sent no other. The
        # fourth comes during the last look and ends the command that runs,
        # as the third does where it comes there.
        self.two_sets_in_stages()
        program = self.start(
            front=COMMANDS_WATCHED, STAND_IN_WAITS="de-2", STAND_IN_FAILS="de-2", STAND_IN_IS_PAST_STOPPING="1",
            STAND_IN_WAITS_AT_LINK="stage-3-of-3",
        )
        self.wait_until("waiting", program)
        program.send_signal(signal.SIGHUP)
        self.wait_for("the program to be done with the first hangup", lambda: self.handled() == [signal.SIGHUP])
        self.wait_for("that hangup to reach the Nix that builds", lambda: self.signals_nix_got())
        program.send_signal(signal.SIGHUP)
        self.wait_for("the program to be done with the second hangup", lambda: self.handled() == [signal.SIGHUP] * 2)
        program.send_signal(signal.SIGHUP)
        self.wait_for("the program to be done with the third hangup", lambda: self.handled() == [signal.SIGHUP] * 3)
        self.assertEqual(self.signals_nix_got(), [signal.SIGHUP])
        (self.home / "armed").touch()
        (self.home / "release").touch()
        self.wait_until("waiting-at-link", program)
        en3 = self.link_in(self.en, "stage-3-of-3")
        self.assertEqual(self.story()[-1], en3)

        program.send_signal(signal.SIGHUP)
        out, err = self.end_of(program)

        self.assertEqual(program.returncode, 129, err)
        self.assertEqual(out, "")
        self.assert_nothing_is_left(err)
        self.assertEqual(self.story()[-2:], [en3, f"SIGHUP at {en3}"])
        linking = "Linking the 8 outputs that are in the store once more …\n"
        self.assertTrue(err.endswith(linking + self.LOOK_CUT_SHORT_AGAIN), err)
        self.assertEqual(self.handled(), [signal.SIGHUP] * 4)
        self.assertEqual(self.signals_nix_got(), [signal.SIGHUP])
        self.assertEqual(self.sent_to_each(), {"build": [signal.SIGHUP], "link stage-3-of-3 (2)": [signal.SIGHUP]})

    def test_first_hangup_behind_another_signal_is_a_further_signal(self):
        # Ctrl-C while Nix builds, and the terminal is closed during the
        # last look. Its first hangup is the first SIGHUP of the run, a
        # signal like any other: it ends the command that runs, and the look
        # stops there. The second comes as the handler returns from the
        # first, and nothing more is sent: that command has had its one
        # signal, whatever the second hangup is taken for. (The test below
        # holds what it is taken for.)
        self.two_sets_in_stages()
        program = self.start(
            front=COMMANDS_WATCHED, STAND_IN_WAITS="de-2", STAND_IN_FAILS="de-2", STAND_IN_IS_PAST_STOPPING="1",
            STAND_IN_WAITS_AT_LINK="stage-3-of-3", STAND_IN_ENDS_SLOWLY="1",
            FRONT_DOES="the same signal once more as its handler returns", FRONT_SIGNAL=str(int(signal.SIGHUP)),
        )
        self.wait_until("waiting", program)
        program.send_signal(signal.SIGINT)
        self.wait_for(
            "Ctrl-C to reach the Nix that builds",
            lambda: self.handled() == [signal.SIGINT] and self.signals_nix_got() == [signal.SIGINT],
        )
        (self.home / "armed").touch()
        (self.home / "release").touch()
        self.wait_until("waiting-at-link", program)
        en3 = self.link_in(self.en, "stage-3-of-3")

        # The front sends the second hangup when the handler has returned
        # from the first.
        program.send_signal(signal.SIGHUP)
        out, err = self.end_of(program)

        self.assertEqual(program.returncode, 130, err)
        self.assertEqual(out, "")
        self.assert_nothing_is_left(err)
        self.assertEqual(self.handled(), [signal.SIGINT, signal.SIGHUP, signal.SIGHUP])
        self.assertEqual(self.sent_by_the_front(), [signal.SIGHUP])
        self.assertEqual(self.story()[-2:], [en3, f"SIGHUP at {en3}"])
        linking = "Linking the 8 outputs that are in the store once more …\n"
        self.assertTrue(err.endswith(linking + self.LOOK_CUT_SHORT_AGAIN), err)
        self.assertEqual(self.signals_nix_got(), [signal.SIGINT])
        self.assertEqual(self.sent_to_each(), {"build": [signal.SIGINT], "link stage-3-of-3 (2)": [signal.SIGHUP]})

    def test_second_hangup_is_that_hangup_whatever_else_was_noted_before_it(self):
        # Ctrl-C while Nix builds, and the terminal is closed while that Nix
        # is still ending: its first hangup is a further signal that ends
        # nothing (the Nix that builds has had Ctrl-C, and no command runs).
        # Or the terminal is closed first, and a kill comes behind its first
        # hangup. Either way the second hangup comes when the shell has
        # ended, here during the last look, and is the first once more: the
        # command that runs is sent nothing, and the look is taken to its
        # end. (A program that took the second for the first only where the
        # run began with a hangup, or only right behind the first, would end
        # that command, and the look would stop there.)
        self.two_sets_in_stages()
        for first, then in ((signal.SIGINT, signal.SIGHUP), (signal.SIGHUP, signal.SIGTERM)):
            with self.subTest(signals=f"{first.name}, {then.name}, SIGHUP"):
                self.anew()
                program = self.start(
                    front=COMMANDS_WATCHED, STAND_IN_WAITS="de-2", STAND_IN_FAILS="de-2",
                    STAND_IN_IS_PAST_STOPPING="1", STAND_IN_WAITS_AT_LINK="stage-3-of-3",
                )
                self.wait_until("waiting", program)
                program.send_signal(first)
                self.wait_for(
                    "the first signal to reach the Nix that builds",
                    lambda: self.handled() == [first] and self.signals_nix_got() == [first],
                )
                program.send_signal(then)
                self.wait_for("the program to be done with the next one", lambda: self.handled() == [first, then])
                (self.home / "armed").touch()
                (self.home / "release").touch()
                self.wait_until("waiting-at-link", program)
                en3 = self.link_in(self.en, "stage-3-of-3")

                program.send_signal(signal.SIGHUP)
                self.wait_for(
                    "the program to be done with the second hangup",
                    lambda: self.handled() == [first, then, signal.SIGHUP],
                )
                self.assertEqual(self.story()[-1], en3)
                self.assertEqual(self.sent_to_each(), {"build": [first]})
                self.assertIsNone(program.poll())
                (self.home / "release-link").touch()
                out, err = self.end_of(program)

                self.assertEqual(program.returncode, 128 + first, err)
                self.assertEqual(out, "")
                self.assert_nothing_is_left(err)
                self.assertIn("Linking the 8 outputs that are in the store once more …\n", err)
                self.assertNotIn("during the last look", err)
                self.assertTrue(err.endswith(self.INTERRUPTED), err)
                self.assertEqual(self.signals_nix_got(), [first])
                self.assertEqual(self.sent_to_each(), {"build": [first]})

    def test_signal_while_nix_writes_a_link_in_the_last_look_ends_it_behind_its_two_steps(self):
        # Nix writes a link under another name and renames it. Killed
        # between the two, or ended there by SIGQUIT, it leaves that name in
        # the folder. So the program passes the signal on, SIGTERM for
        # SIGQUIT, and kills nothing.
        for number in self.FOUR:
            with self.subTest(signal=number.name):
                self.anew()
                program = self.at_a_link_of_the_last_look(STAND_IN_WAITS_WITHIN_LINK="stage-2-of-3")
                self.wait_until("waiting-within-link", program)
                folder = self.roots / self.en["name"]
                self.assertEqual(len([path for path in folder.iterdir() if ".tmp-" in path.name]), 1)

                program.send_signal(number)
                out, err = self.end_of(program)

                self.assertEqual(program.returncode, 128 + number, err)
                self.assert_nothing_is_left(err)
                self.assertEqual(
                    self.story()[-1], f"{self.passed_on(number).name} at {self.link_in(self.en, 'stage-2-of-3')}"
                )
                self.assertEqual(os.readlink(folder / "stage-2-of-3"), self.en["stages"][1]["out"])
                self.assertTrue(err.endswith(self.LOOK_CUT_SHORT), err)

    def test_signal_while_the_last_look_asks_what_is_built_is_an_interruption_and_no_failure_of_nix(self):
        program = self.start(STAND_IN_WAITS="en-3")
        self.wait_until("waiting", program)
        (self.home / "validity-waits").touch()
        (self.home / "release").touch()
        self.wait_until("waiting-at-question", program)

        program.send_signal(signal.SIGINT)
        out, err = self.end_of(program)

        self.assertEqual(program.returncode, 130, err)
        self.assertEqual(out, "")
        self.assert_nothing_is_left(err)
        self.assertEqual(self.story()[-2:], ["question", "SIGINT at question"])
        self.assertNotIn("Nix did not say", err)
        self.assertNotIn("once more", err)
        self.assertTrue(err.endswith(self.LOOK_CUT_SHORT), err)

    def test_signal_at_the_moment_a_command_of_the_last_look_is_started_still_ends_it(self):
        # A command that is left behind writes its link when the program
        # has ended. Nix makes the folders of a link it writes: a folder of
        # --roots that was removed right after the interruption comes back.
        for number in self.FOUR:
            with self.subTest(signal=number.name):
                self.anew()
                program = self.at_a_link_of_the_last_look(
                    front=COMMANDS_WATCHED, STAND_IN_WAITS_AT_LINK="stage-2-of-3", FRONT_AT="link stage-2-of-3",
                    FRONT_DOES="signal at the start", FRONT_WAITS_FOR="waiting-at-link",
                    FRONT_SIGNAL=str(int(number)),
                )
                out, err = self.end_of(program)

                self.assertEqual(program.returncode, 128 + number, err)
                self.assertEqual(out, "")
                self.assert_nothing_is_left(err)
                stage2 = self.link_in(self.en, "stage-2-of-3")
                self.assertEqual(self.story()[-2:], [stage2, f"{self.passed_on(number).name} at {stage2}"])
                # And the look stopped there.
                self.assertEqual(self.started()[-1], "link stage-2-of-3")
                self.assertTrue(err.endswith(self.LOOK_CUT_SHORT), err)

    def test_signal_between_two_commands_of_the_last_look_stops_the_look_before_the_next_one(self):
        # Nix has answered what is built, and the signal arrives before
        # the first link is begun.
        program = self.start(
            front=COMMANDS_WATCHED, FRONT_AT="question", FRONT_NTH="2", FRONT_DOES="signal at the end",
            FRONT_SIGNAL=str(int(signal.SIGTERM)),
        )
        out, err = self.end_of(program)

        self.assertEqual(program.returncode, 143, err)
        # No store path for a caller to take: nobody looked to the end.
        self.assertEqual(out, "")
        self.assertEqual(self.started()[-2:], ["build", "question"])
        self.assertNotIn("once more", err)
        self.assertTrue(err.endswith(self.LOOK_CUT_SHORT), err)
        self.assert_nothing_is_left(err)

    def test_signal_behind_the_last_link_of_the_last_look_finds_the_look_complete(self):
        # The corpus of the first feature set is the last output that is
        # linked once more. Nix makes a link of that name for the third time
        # then: the corpus of the other set was in the store before the
        # build, and is linked in the look as well.
        program = self.start(
            front=COMMANDS_WATCHED, FRONT_AT="link corpus", FRONT_NTH="3", FRONT_DOES="signal at the end",
            FRONT_SIGNAL=str(int(signal.SIGTERM)),
        )
        out, err = self.end_of(program)

        self.assertEqual(self.started()[-1], "link corpus")
        self.assertEqual(self.started().count("link corpus"), 3)
        # What is said and returned is what is there: every feature set.
        self.assertEqual(program.returncode, 0, err)
        self.assertEqual(out, f"{self.en['stages'][-1]['out']}\n{self.ja['stages'][-1]['out']}\n")
        self.assertTrue(err.endswith("All 2 feature sets are built.\n"), err)

    def test_sigquit_behind_the_last_link_of_the_last_look_names_the_status_though_another_signal_ended_the_build(self):
        program = self.start(
            front=COMMANDS_WATCHED, STAND_IN_WAITS="en-3", FRONT_AT="link corpus", FRONT_NTH="3",
            FRONT_DOES="signal at the end", FRONT_SIGNAL=str(int(signal.SIGQUIT)),
        )
        self.wait_until("waiting", program)

        program.send_signal(signal.SIGTERM)
        out, err = self.end_of(program)

        self.assertEqual(self.started()[-1], "link corpus")
        self.assertEqual(self.started().count("link corpus"), 3)
        # The look came to its end, so the program says how far the sets
        # are. Its status is that of SIGQUIT, wherever that signal arrived
        # and whichever signal was the first.
        self.assertEqual(program.returncode, 131, err)
        self.assertEqual(out, "")
        self.assertIn(f"── feature set 1 of 2 · {self.en['name']}: stage 2 of 3 is the last one built\n", err)
        self.assertTrue(err.endswith(self.INTERRUPTED), err)

    def test_two_signals_in_the_same_moment_during_the_last_look_end_the_program_as_one_does(self):
        # An impatient second Ctrl-C, or a terminal that is closed on top
        # of one. The program ends by itself and with a status of its own,
        # whichever signals they are.
        for first, second in (
            (signal.SIGINT, signal.SIGINT), (signal.SIGTERM, signal.SIGHUP), (signal.SIGHUP, signal.SIGINT),
            (signal.SIGINT, signal.SIGQUIT), (signal.SIGQUIT, signal.SIGTERM), (signal.SIGTERM, signal.SIGTERM),
        ):
            with self.subTest(signals=f"{first.name}, {second.name}"):
                self.anew()
                program = self.at_a_link_of_the_last_look(STAND_IN_WAITS_AT_LINK="stage-2-of-3")
                self.wait_until("waiting-at-link", program)

                # The program is stopped while the two are sent, so both
                # wait for it when it goes on, whatever the machine does
                # between the two lines.
                program.send_signal(signal.SIGSTOP)
                program.send_signal(first)
                program.send_signal(second)
                program.send_signal(signal.SIGCONT)
                out, err = self.end_of(program)

                # Which of two signals that wait at the same time the
                # program notes first is Python's choice.
                self.assertIn(
                    program.returncode,
                    {131} if signal.SIGQUIT in (first, second) else {128 + first, 128 + second},
                    err,
                )
                self.assertEqual(out, "")
                self.assert_nothing_is_left(err)
                self.assertTrue(err.endswith(self.LOOK_CUT_SHORT), err)

    def test_second_signal_right_behind_the_first_during_the_last_look_changes_nothing(self):
        # The second one is sent as soon as the first has reached the
        # command of the look. It finds the program on its way out: where
        # the command has ended, where the last line is said, or where
        # Python ends. (SIGQUIT is not the late one here: a program that is
        # not right in those moments would die of it, and macOS writes a
        # crash report of that.)
        for first, second in (
            (signal.SIGINT, signal.SIGINT), (signal.SIGTERM, signal.SIGHUP), (signal.SIGHUP, signal.SIGTERM),
            (signal.SIGQUIT, signal.SIGINT),
        ):
            with self.subTest(signals=f"{first.name}, {second.name}"):
                self.anew()
                program = self.at_a_link_of_the_last_look(front=COMMANDS_WATCHED, STAND_IN_WAITS_AT_LINK="stage-2-of-3")
                self.wait_until("waiting-at-link", program)
                before = len(self.lines())

                program.send_signal(first)
                self.wait_for("the first signal to reach the command", lambda: len(self.lines()) > before)
                program.send_signal(second)
                out, err = self.end_of(program)

                self.assertEqual(program.returncode, 128 + first, err)
                self.assertEqual(out, "")
                self.assert_nothing_is_left(err)
                self.assertTrue(err.endswith(self.LOOK_CUT_SHORT), err)
                # Wherever the second one found the program, the command
                # that had been sent the first was not sent it as well.
                self.assertEqual(self.sent_to_each(), {"link stage-2-of-3": [self.passed_on(first)]})

    def test_fault_while_a_command_runs_does_not_leave_the_program_waiting_for_that_command(self):
        # A fault that no Nix and no signal causes leaves the program as a
        # traceback. The command that runs is ended for it: this one would
        # not come to an end by itself.
        (self.home / "validity-waits").touch()
        program = self.start(
            front=COMMANDS_WATCHED, FRONT_AT="question", FRONT_DOES="wait fails",
            FRONT_WAITS_FOR="waiting-at-question",
        )
        out, err = self.end_of(program)

        self.assertIn("RuntimeError: the front fails this wait", err)
        self.assertEqual(program.returncode, 1, err)
        # Nothing has released that command.
        self.assertEqual(self.stand_ins(), [])

    # The first and the last moments of the program.

    def test_signal_before_the_program_has_read_its_own_file_ends_it_before_nix_is_asked_anything(self):
        # Python reads the rest of the file for some hundredths of a
        # second. Its own answer to Ctrl-C in that time is a traceback.
        for number in self.FOUR:
            with self.subTest(signal=number.name):
                self.anew()
                program = self.start(front=SIGNALLED_AT_ITS_FIRST_IMPORT, FRONT_SIGNAL=str(int(number)))
                out, err = self.end_of(program)

                self.assertEqual(
                    (program.returncode, out, err), (128 + number, "", "Interrupted before anything was built.\n")
                )
                self.assertEqual(self.lines(), [])
                self.assertFalse(self.roots.exists())
                # The program takes the four signals before it imports
                # anything but `signal`.
                found = json.loads((self.home / "first-import").read_text())
                self.assertEqual(found["taken"], ["SIGHUP", "SIGINT", "SIGQUIT", "SIGTERM"], found)

    def test_file_that_is_read_as_a_module_takes_no_signal(self):
        done = subprocess.run(
            [sys.executable, "-I", "-c", READ_AS_A_MODULE, str(PROGRAM)],
            capture_output=True, encoding="utf-8", check=False, env=self.environment, preexec_fn=default_signals,
        )

        self.assertEqual((done.returncode, done.stdout, done.stderr), (0, "[]\n", ""))

    def test_signal_in_the_last_moments_of_python_does_not_change_how_the_program_ended(self):
        # Python takes the handlers away while it ends. A second Ctrl-C in
        # those moments would end the program by the signal, in place of
        # the status that says what became of the run.
        program = self.start(front=SIGNALLED_WHILE_PYTHON_ENDS)
        out, err = self.end_of(program)

        self.assertEqual(program.returncode, 0, err)
        self.assertEqual(out, f"{self.en['stages'][-1]['out']}\n{self.ja['stages'][-1]['out']}\n")
        self.assertTrue(err.endswith("All 2 feature sets are built.\n"), err)

    def test_first_of_two_signals_names_the_status(self):
        program = self.start(
            front=COMMANDS_WATCHED, STAND_IN_WAITS="en-2", STAND_IN_FAILS="en-3", STAND_IN_IS_PAST_STOPPING="1",
        )
        self.wait_until("waiting", program)

        # The second one is sent when the program is done with the first.
        # The Nix that builds has had the first by then, and is not sent
        # the second: that the program has dealt with it is in the front's
        # record alone.
        for number, dealt_with in ((signal.SIGHUP, [signal.SIGHUP]), (signal.SIGTERM, [signal.SIGHUP, signal.SIGTERM])):
            program.send_signal(number)
            self.wait_for(f"the program to be done with {number.name}", lambda: self.handled() == dealt_with)
            self.wait_for("the first signal to reach the Nix that builds", lambda: signal.SIGHUP in self.signals_nix_got())
        (self.home / "release").touch()
        out, err = program.communicate(timeout=30)

        self.assertEqual(program.returncode, 129, err)
        self.assertEqual(err.count("Interrupted"), 1)
        self.assertTrue(err.endswith(self.INTERRUPTED), err)
        self.assertEqual(self.signals_nix_got(), [signal.SIGHUP])

    def test_program_that_is_killed_leaves_nix_building_and_the_same_command_joins(self):
        program = self.start(STAND_IN_WAITS="en-2")
        self.wait_until("waiting", program)
        nix = self.build_records()[0]["pid"]

        program.kill()
        # Not communicate(): the Nix it started holds its streams open.
        program.wait()
        # That Nix is still there, and builds on.
        os.kill(nix, 0)
        (self.home / "release").touch()
        deadline = time.monotonic() + 30
        while not (self.roots / "feature-set-1").is_symlink():
            self.assertLess(time.monotonic(), deadline)
            time.sleep(0.01)
        # Nix itself wrote the links of the finished feature sets.
        self.assertEqual(self.links(), self.expected_links([self.en, self.ja]))

        result = self.features()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout, f"{self.en['stages'][-1]['out']}\n{self.ja['stages'][-1]['out']}\n")

    def said_to_its_end(self, process: subprocess.Popen, reading: int) -> bytes:
        """What a process says into a pipe from here on, until it has ended.
        One that waits in the middle of a line, because the pipe is full,
        goes on when this begins to read."""
        os.set_blocking(reading, False)
        said, deadline = b"", time.monotonic() + 30
        while process.poll() is None and time.monotonic() < deadline:
            try:
                said += os.read(reading, 65536)
            except BlockingIOError:
                time.sleep(0.01)
        with contextlib.suppress(BlockingIOError):
            while more := os.read(reading, 65536):
                said += more
        return said

    def test_signals_that_reach_the_stand_in_while_it_says_that_it_was_interrupted_add_no_word_of_python(self):
        # The stand-in says so into a pipe that is full, so it waits at that
        # line while more signals arrive. Between two signals that the
        # program passes on one after the other, the same happens once in
        # many runs, and the test that sent them failed for a traceback that
        # was the stand-in's own.
        (self.home / "validity-waits").touch()
        reading, writing = os.pipe()
        # Closed as a file, which bears being closed twice (EndsWhatItStarted).
        self.addCleanup(open(reading, "rb", buffering=0).close)
        os.set_blocking(writing, False)
        with self.assertRaises(BlockingIOError):
            while True:
                os.write(writing, b"\0")
        os.set_blocking(writing, True)
        with signals_wait():
            nix = subprocess.Popen(
                [str(self.folder / "tools" / "nix-store"), "--check-validity", "--print-invalid"],
                env=self.environment, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=writing,
                start_new_session=True, preexec_fn=default_signals,
            )
            self.addCleanup(nix.wait)
            self.addCleanup(nix.kill)
        os.close(writing)
        self.wait_until("waiting-at-question")

        nix.send_signal(signal.SIGHUP)
        self.wait_for("the signal to reach the stand-in", lambda: [line for line in self.lines() if "signal" in line])
        # Nothing shows from outside that the stand-in has come to its line,
        # so the signals are a series, with a look at the record between
        # two of them: of signals that wait at the same moment Python
        # handles one, and the series lasts many times longer than the
        # stand-in needs to get there.
        for _ in range(200):
            nix.send_signal(signal.SIGTERM)
            self.lines()
        # Now the pipe is read, and the stand-in comes to the end of its line.
        said = self.said_to_its_end(nix, reading)

        self.assertEqual(
            (nix.poll(), said.replace(b"\0", b"").decode("utf-8")), (1, "error: interrupted by the user\n")
        )
        # The stand-in took the series no longer: it had begun to end. What
        # the record holds of the two hundred is what Python handed over in
        # the few steps between the record of a signal and that beginning:
        # none as a rule, one or two where the stand-in was held up there.
        # A stand-in that goes on taking signals while it ends writes
        # nearly all of them down.
        later = [line["signal"] for line in self.lines() if "signal" in line][1:]
        self.assertLess(len(later), 20, later)

    def test_signal_that_reaches_the_stand_in_in_the_middle_of_a_line_of_its_own_adds_one_line_and_no_word_of_python(self):
        # The stand-in says a line that is longer than a pipe holds (64 KB
        # at most), and nobody reads the pipe: so it waits in the middle of
        # that line, inside the write of Python's stream for stderr. Python
        # hands a signal over right there, and refuses a second write to
        # that stream from inside the first. The stand-in says that it was
        # interrupted all the same, as Nix does: with a write of its own.
        reading, writing = os.pipe()
        self.addCleanup(open(reading, "rb", buffering=0).close)
        with signals_wait():
            nix = subprocess.Popen(
                [str(self.folder / "tools" / "nix"), "build", "x" * 100_000, "--out-link", str(self.folder / "link")],
                env=self.environment, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=writing,
                start_new_session=True, preexec_fn=default_signals,
            )
            self.addCleanup(nix.wait)
            self.addCleanup(nix.kill)
        os.close(writing)
        # The first words of the line are read, and no more: the line has
        # begun, and the rest of it is more than the pipe holds.
        first, begun = b"error: path 'x", bytearray()
        os.set_blocking(reading, False)

        def has_begun() -> bool:
            with contextlib.suppress(BlockingIOError):
                begun.extend(os.read(reading, len(first) - len(begun)))
            return len(begun) == len(first)

        self.wait_for("the stand-in to begin its line", has_begun)
        self.assertEqual(bytes(begun), first)

        nix.send_signal(signal.SIGTERM)
        self.wait_for("the signal to reach the stand-in", lambda: [line for line in self.lines() if "signal" in line])
        said = (bytes(begun) + self.said_to_its_end(nix, reading)).decode("utf-8")

        # The line of its own stays as far as it had come: the stand-in ends
        # where the signal found it. What follows is its one line about the
        # signal. (The long name is shown as one letter.)
        self.assertEqual(
            (nix.poll(), re.sub("x+", "x", said)), (1, "error: path 'xerror: interrupted by the user\n")
        )

    def test_reader_of_the_messages_that_is_gone_does_not_end_the_program(self):
        reading, writing = os.pipe()
        os.close(reading)
        with signals_wait():
            program = subprocess.Popen(
                self.command("--roots", str(self.roots)), stdout=subprocess.PIPE, stderr=writing, encoding="utf-8",
                env=self.environment, preexec_fn=default_signals,
            )
            self.addCleanup(self.end, program)
        os.close(writing)
        out, _ = program.communicate(timeout=60)

        self.assertEqual(program.returncode, 0)
        self.assertEqual(out, f"{self.en['stages'][-1]['out']}\n{self.ja['stages'][-1]['out']}\n")
        self.assertEqual(self.links(), self.expected_links([self.en, self.ja]))
        # The last look was taken.
        self.assertEqual(len(self.questions()), 2)

    def test_reader_of_the_paths_that_is_gone_is_no_success_and_no_traceback(self):
        reading, writing = os.pipe()
        os.close(reading)
        with signals_wait():
            program = subprocess.Popen(
                self.command("--roots", str(self.roots)), stdout=writing, stderr=subprocess.PIPE, encoding="utf-8",
                env=self.environment, preexec_fn=default_signals,
            )
            self.addCleanup(self.end, program)
        os.close(writing)
        _, err = program.communicate(timeout=60)

        self.assertEqual(program.returncode, 1, err)
        self.assertTrue(err.endswith("The store paths could not be written to stdout.\n"), err)
        self.assertNotIn("Traceback", err)

    def test_program_that_is_started_with_a_stream_closed_treats_it_as_one_that_leads_nowhere(self):
        paths = f"{self.en['stages'][-1]['out']}\n{self.ja['stages'][-1]['out']}\n"
        for closed, out, err in (
            # Without sys.stderr, Python prints every message on stdout, in
            # front of the store paths.
            ("2>&-", paths, ""),
            (">&-", "", "All 2 feature sets are built.\n"),
            ("<&-", paths, "All 2 feature sets are built.\n"),
            (">&- 2>&-", "", ""),
        ):
            with self.subTest(closed=closed):
                if self.roots.exists():
                    shutil.rmtree(self.roots)
                (self.home / "valid").write_text(f"{self.sets}\n{self.ja['corpus']['out']}\n", encoding="utf-8")
                self.forget_calls()

                result = subprocess.run(
                    ["/bin/sh", "-c", f'exec "$0" "$@" {closed}', *self.command("--roots", str(self.roots))],
                    capture_output=True, encoding="utf-8", check=False, env=self.environment,
                    preexec_fn=default_signals,
                )

                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(result.stdout, out)
                self.assertTrue(result.stderr.endswith(err), result.stderr)
                self.assertNotIn("Traceback", result.stderr)
                # And no Nix is started with a stream closed: it would give
                # that number to the next file it opens.
                self.assertGreater(len(self.records()), 10)
                self.assertEqual({(record["stdin"], *record["closed"]) for record in self.records()}, {("nothing",)})
                self.assertEqual(self.links(), self.expected_links([self.en, self.ja]))

    # ── The locale ───────────────────────────────────────────────────────────

    def streams_in(self, locale: str) -> dict[str, list[str]]:
        """How the Python of the program writes on stdout and on stderr in
        a locale: the encoding, and what it does with a character that the
        encoding does not have."""
        asked = subprocess.run(
            [
                sys.executable, "-I", "-c",
                "import json, sys\n"
                "print(json.dumps({name: [stream.encoding, stream.errors] "
                "for name, stream in (('out', sys.stdout), ('err', sys.stderr))}))",
            ],
            env={**self.environment, "LC_ALL": locale}, capture_output=True, encoding="ascii", check=True,
        )
        return json.loads(asked.stdout)

    def test_locale_that_cannot_write_the_dashes_and_dots_gets_them_as_escapes_and_nothing_fails(self):
        streams = self.streams_in(POOR_LOCALE)
        encoding = streams["out"][0]
        # Without this the test would show nothing: in a locale that this
        # machine does not have, Python writes as in the C locale.
        for character in "─·…":
            with self.assertRaises(UnicodeEncodeError, msg=f"{POOR_LOCALE} writes {character!r} as {encoding}"):
                character.encode(encoding)
        self.assertEqual(streams, {"out": [encoding, "strict"], "err": [encoding, "backslashreplace"]})
        known = self.features()
        self.assertEqual(known.returncode, 0, known.stderr)
        for said in ("── feature set 1 of 2 · ", "in the store once more …\n"):
            self.assertIn(said, known.stderr)
        self.anew()

        poor = subprocess.run(
            self.command("--roots", str(self.roots)), capture_output=True, check=False,
            env={**self.environment, "LC_ALL": POOR_LOCALE}, preexec_fn=default_signals,
        )

        self.assertNotIn(b"Traceback", poor.stderr)
        try:
            paths = known.stdout.encode(encoding)
        except UnicodeEncodeError:
            paths = None
        if paths is not None:
            # Every message as in the locale of the tests, with what this
            # one cannot write as an escape, and the store paths.
            self.assertEqual(
                (poor.returncode, poor.stdout, poor.stderr),
                (0, paths, known.stderr.encode(encoding, "backslashreplace")),
            )
        else:
            # The temporary folder has a name that this locale cannot write
            # either. The messages name it with escapes too, and the store
            # paths cannot be written at all: that is said, and is the one
            # thing that fails.
            self.assertEqual((poor.returncode, poor.stdout), (1, b""), poor.stderr)
            for said in ("── feature set 1 of 2 · ", "in the store once more …\n"):
                self.assertIn(said.encode(encoding, "backslashreplace"), poor.stderr)
            self.assertTrue(poor.stderr.endswith(b"The store paths could not be written to stdout.\n"), poor.stderr)


# Stand-in chains with the shape of nix/generated-features.nix, for a store in
# a temporary folder. A stage takes no time, and the files of the folder
# `trouble` steer it from outside: it says that it started (started-LABEL-N,
# which holds the number of its process), waits for as long as hold-LABEL-N
# is there, and fails where fail-LABEL-N is.
#
# No name is a part of the text that /bin/sh reads. The temporary folder can
# have a name that a shell would read: one with a dollar sign, a quote, or
# `$(...)`, which it would run. So the script of a stand-in is the same text
# in every folder, and what it works with is handed to the shell as words
# behind it: "$1", "$2" and so on. The command line of a stage still names
# the folder, which is how a test finds the stages that run (processes()).
#
# The outputs refer to each other as the real ones do. A plan is a folder:
# plan.json, which names no path of the store, and the link `corpus` to the
# corpus as the stages are given it. Every stage but the last holds the link
# `.plan` to the folder of its plan, which it makes when its own work is
# done, beside its features and .stage.json. So Nix has on record that a plan
# refers to its corpus and such a stage to its plan, and removes neither a
# corpus nor a plan before what refers to it. The last stage refers to
# nothing, and no stage refers to the one before it: each is built from that
# one, which is among the words behind its script, and names none of it.
# Those are kept by their own links alone.
STAND_IN_STAGES = r"""
{ featureSets, trouble, copied, asAPath }:
let
  toy = name: words: script: derivation {
    inherit name;
    system = builtins.currentSystem;
    builder = "/bin/sh";
    args = [ "-c" script "toy" ] ++ words;
  };
  # $1 is the label, and $2 the corpus as the stages are given it.
  planScript = ''
    /bin/mkdir "$out"
    echo "plan of $1" > "$out/plan.json"
    /bin/ln -s "$2" "$out/corpus"
  '';
  # $1 is the folder `trouble`, $2 the label and $3 the number of the stage.
  # $4 is the folder of its plan, or nothing for a feature set in a single
  # stage, and $5 is "last" for the last stage. Behind them come the corpus
  # and the stage before this one, which the stage waits for.
  stageScript = ''
    echo $$ > "$1/started-$2-$3"
    while [ -e "$1/hold-$2-$3" ]; do /bin/sleep 0.1; done
    if [ -e "$1/fail-$2-$3" ]; then
      echo "stage $3 of $2 fails" >&2
      exit 1
    fi
    /bin/mkdir "$out"
    echo "stage $3 of $2" > "$out/features"
    if [ -n "$4" ]; then
      /bin/cat "$4/plan.json" >> "$out/features" || exit 1
    fi
    if [ "$5" != last ]; then
      echo "{\"done\": $3}" > "$out/.stage.json"
      /bin/ln -s "$4" "$out/.plan"
    fi
  '';
  stage = name: label: number: plan: last: needs:
    toy name ([ trouble label (toString number) plan (if last then "last" else "") ] ++ needs) stageScript;
  chainOf = label: samples: count:
    let
      plan = toy "generated-features-plan" [ label "${samples}" ] planScript;
      nameOf = number:
        if number == count then "generated-features"
        else "generated-features-${toString number}-of-${toString count}";
      stages = builtins.foldl'
        (built: number: built ++ [
          (stage (nameOf number) label number "${plan}" (number == count)
            ([ "${samples}" ]
              ++ (if built == [ ] then [ ] else [ "${builtins.elemAt built (builtins.length built - 1)}" ])))
        ])
        [ ]
        (builtins.genList (index: index + 1) count);
    in
    builtins.elemAt stages (count - 1) // { inherit plan; featureStages = stages; };
  singleOf = label: samples: stage "generated-features" label 1 "" true [ "${samples}" ];

  # A corpus that a derivation builds, and one that is a folder which was
  # copied into the store. $1 tells two corpora of one name apart.
  corpusScript = ''
    /bin/mkdir "$out" "$out/clips"
    echo "a clip of the $1 corpus" > "$out/clips/0.wav"
  '';
  en = toy "tts-en-100" [ "first" ] corpusScript;
  ja = builtins.path { name = "ja-samples"; path = copied; };
  # A corpus that a hash fixes, as a download is: whatever its builder
  # writes is the corpus if it has that hash, and nothing else is.
  fixed = label: more: derivation ({
    name = "${label}-corpus";
    system = builtins.currentSystem;
    builder = "/bin/sh";
    outputHashMode = "flat";
    outputHashAlgo = "sha256";
    outputHash = builtins.hashString "sha256" "corpus ${label}\n";
  } // more);
  # One whose builder writes it, and one whose builder says how to bring it
  # in and fails, as the builder of a corpus does that is imported by hand.
  fetched = fixed "fetched" { args = [ "-c" "echo corpus fetched > $out" ]; };
  byHand = [ "-c" "echo 'the corpus is not in the store: import it again' >&2; exit 1" ];
  imported = fixed "imported" { args = byHand; };
  # The same with structured attributes. Asked for a binding of such a
  # derivation, Nix shows the place of its output and nothing else, so the
  # program does not learn that a hash fixes the corpus.
  structured = fixed "structured" { args = byHand; __structuredAttrs = true; };
  # The file of the feature sets for one corpus, in three stages.
  alone = label: samples: builtins.toFile "mww-feature-sets.json" (builtins.toJSON {
    sets = import featureSets { samplesList = [ samples ]; featuresList = [ (chainOf label samples 3) ]; };
  });
  control = chainOf "control" (toy "tts-control-100" [ ] "echo corpus control > $out") 3;
  other = toy "something-else" [ ] "echo something else > $out";
  twice = derivation {
    name = "tts-twice-100";
    system = builtins.currentSystem;
    builder = "/bin/sh";
    args = [ "-c" "echo clips > $out; echo more clips > $more" ];
    outputs = [ "out" "more" ];
  };
  # Another corpus of the name of the first one, which another derivation
  # builds, and text that begins with the first and depends on the other
  # alone. nix/feature-sets.nix has the name of what a text depends on to
  # compare with the path that the text begins with, and here the two names
  # are one: it says of this text what it says of the other corpus, with
  # the place of the first.
  enOnceMore = toy "tts-en-100" [ "second" ] corpusScript;
  lookalike =
    builtins.appendContext (builtins.unsafeDiscardStringContext "${en}") (builtins.getContext "${enOnceMore}");
  # A corpus that is generated in two pieces and then joined, as
  # nix/tts-corpus.nix makes one: each piece is an output of its own, which
  # the corpus is made from and does not refer to. A piece is steered from
  # outside as a stage is. $1 is the folder `trouble` and $2 its number.
  piece = number: toy "tts-joined-100-piece-${toString number}" [ trouble (toString number) ] ''
    echo $$ > "$1/started-piece-$2"
    while [ -e "$1/hold-piece-$2" ]; do /bin/sleep 0.1; done
    echo "the clips of piece $2" > "$out"
  '';
  joined = toy "tts-joined-100" [ "${piece 1}" "${piece 2}" ] ''
    /bin/cat "$1" "$2" > "$out"
  '';
in
{
  setsFile = builtins.toFile "mww-feature-sets.json" (builtins.toJSON {
    sets = import featureSets {
      # The first corpus twice: it is one feature set.
      samplesList = [ en ja en ];
      featuresList = [ (chainOf "en" en 3) (singleOf "ja" ja) (chainOf "en" en 3) ];
    };
  });
  # The same corpora in another order: here the one that is listed twice
  # follows itself.
  ordered = import featureSets {
    samplesList = [ ja en en ];
    featuresList = [ (singleOf "ja" ja) (chainOf "en" en 3) (chainOf "en" en 3) ];
  };
  # Two corpora that name no path of the store, the first of them twice:
  # nothing tells them apart but their feature sets.
  withoutALink = import featureSets {
    samplesList = [ "/somewhere/a" "/somewhere/b" "/somewhere/a" ];
    featuresList = [ (singleOf "a" "/somewhere/a") (singleOf "b" "/somewhere/b") (singleOf "a" "/somewhere/a") ];
  };
  # A chain that mww-features is not told of: what it builds has no link.
  controlFirst = builtins.head control.featureStages;
  inherit other;
  # A training whose one corpus is fixed by its hash.
  fetchedSets = alone "fetched" fetched;
  importedSets = alone "imported" imported;
  structuredSets = alone "structured" structured;
  # Trainings whose one corpus is named by a folder inside an output, by an
  # output that is not called `out`, and by the text that begins with one
  # corpus and depends on another of its name.
  insideSets = alone "inside" "${en}/clips";
  moreSets = alone "more" twice.more;
  lookalikeSets = alone "lookalike" lookalike;
  # One training with the first corpus and, behind it, that text: two
  # feature sets that name one place, each with the derivation that its own
  # text depends on.
  bothSets = builtins.toFile "mww-feature-sets.json" (builtins.toJSON {
    sets = import featureSets {
      samplesList = [ en lookalike ];
      featuresList = [ (chainOf "en" en 3) (chainOf "lookalike" lookalike 3) ];
    };
  });
  # A training whose one corpus is generated in pieces, and the first piece.
  piecesSets = alone "joined" joined;
  firstPiece = piece 1;
  # Texts that can stand where a corpus is named, each with a feature set in
  # a single stage: what the file of the feature sets says of each.
  texts = builtins.mapAttrs
    (label: samples: builtins.head (import featureSets {
      samplesList = [ samples ];
      featuresList = [ (singleOf label samples) ];
    }))
    {
      insideAnOutput = "${en}/clips";
      insideACopy = "${ja}/clips";
      # A folder that is handed over as a path, and not as text: reading it
      # as text is what copies it into the store.
      aPathValue = /. + asAPath;
      outsideTheStore = "/somewhere/clips";
      plainTextInTheStore = builtins.unsafeDiscardStringContext "${en}";
      behindOtherText = "/somewhere${en}";
      ofTwoDerivations = "${en}/${other}";
      # The same two the other way round. Nix lists what a text depends on
      # by the store paths of the derivations' files, and which of the two
      # comes first differs from store to store: one of these two texts
      # begins with the output of the derivation that is listed first.
      ofTwoDerivationsInTheOtherOrder = "${other}/${en}";
      ofTwoOutputs = "${twice}/${twice.more}";
      # The same two, beginning with the one whose name Nix lists first.
      ofTwoOutputsInTheOtherOrder = "${twice.more}/${twice}";
      aDerivationFile = "${en.drvPath}";
      # Text that begins with the first corpus and depends on the file of its
      # derivation, with whatever that builds.
      aDerivationFileBehindItsOutput =
        builtins.appendContext (builtins.unsafeDiscardStringContext "${en}") (builtins.getContext "${en.drvPath}");
      # The folder that was copied, as it would be written for a store of
      # another name that is as long: no path of this store.
      inAStoreOfAnotherName = "=" + builtins.substring 1 (-1) "${ja}";
      # What the first corpus depends on, around text that names the store
      # and no path in it.
      theStoreAlone = builtins.appendContext "${builtins.storeDir}//clips" (builtins.getContext "${en}");
      # An output that is not called `out`.
      anOutputNotCalledOut = "${twice.more}";
      # Text that begins with the first corpus and depends on something else
      # alone: on the output of another derivation, and on the folder that
      # was copied.
      beginsWithAnotherOutput =
        builtins.appendContext (builtins.unsafeDiscardStringContext "${en}") (builtins.getContext "${other}");
      beginsWithAnotherCopy =
        builtins.appendContext (builtins.unsafeDiscardStringContext "${en}") (builtins.getContext "${ja}");
    };
}
"""

NIX = shutil.which("nix")


@unittest.skipIf(NIX is None, "needs nix on PATH")
class WithNix(EndsWhatItStarted):
    """Nix itself, with a store of its own in a temporary folder: what the
    tests below share, and no test."""

    # What is in the store when stage 2 of the first feature set is reached
    # and the second feature set is finished.
    FINISHED_BEFORE_THE_SECOND_STAGE = {
        "en corpus": True, "en plan": True, "en stage 1": True, "en stage 2": False, "en stage 3": False,
        "ja corpus": True, "ja stage 1": True,
    }

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name).resolve()
        self.address = self.own_store()
        self.trouble = self.folder / "trouble"
        self.trouble.mkdir()
        copied = self.folder / "ja samples"
        copied.mkdir()
        (copied / "clip.wav").write_text("a clip")
        # A folder that is handed over as a path. Nix copies it under its
        # own name, so that has to be one the store takes: no blank.
        as_a_path = self.folder / "path-samples"
        as_a_path.mkdir()
        (as_a_path / "clip.wav").write_text("a clip of a path")
        self.roots = self.folder / "feature-roots"
        self.stages = self.folder / "stages.nix"
        self.stages.write_text(STAND_IN_STAGES)
        self.arguments = (
            "--impure", "-f", str(self.stages),
            "--argstr", "featureSets", str(FEATURE_SETS_NIX),
            "--argstr", "trouble", str(self.trouble),
            "--argstr", "copied", str(copied),
            "--argstr", "asAPath", str(as_a_path),
        )
        self.environment = self.surroundings()
        # The processes that a test does not wait for: none here.
        self.spared: list[str] = []
        # A nix that cannot write such a store is a failure, and no reason
        # to skip: a run in which these tests were skipped ends in "OK" as
        # one does in which they passed.
        try:
            probe = self.in_own_store(NIX, "eval", "--raw", "--expr", 'builtins.toFile "probe" ""').stdout
        except subprocess.CalledProcessError as error:
            self.fail(f"nix cannot write a store in the temporary folder {self.folder}:\n{error.stderr}")
        # Before anything is collected: Nix read the address as the folder
        # it was written from, and its store lies there. Anything else is a
        # fault of these tests.
        self.assertEqual(os.path.dirname(probe), f"{self.folder}/s/store")
        self.assertTrue(os.path.isfile(probe), probe)
        self.environment["NIX_REMOTE"] = self.remote()
        # The Nix of the program is told its store by NIX_REMOTE alone, and
        # a `store` in a nix.conf goes before that: it is pinned as the
        # other settings are. Not for the daemon of a test, which is started
        # before this and is given its store on its command line.
        self.environment["NIX_CONFIG"] += f"\nstore = {self.environment['NIX_REMOTE']}"
        # A stage that outlived its Nix ends by itself once nothing holds it,
        # and so does a Nix that outlived the program. This is registered
        # before any of them is started, so it is waited for before the
        # folder is removed.
        self.addCleanup(self.wait_for_no_process)
        # In a store that can be written, a file of the feature sets that is
        # not written is a fault of what is tested, or of the folder's name.
        try:
            self.sets_file = self.evaluate("setsFile")
        except subprocess.CalledProcessError as error:
            if '"' in str(self.folder):
                self.fail(
                    f'The temporary folder has a double quote (") in its name: {self.folder}\n'
                    "Nix cannot read back the derivations of a store below such a name. Run the tests with a "
                    f"TMPDIR whose name has none. What Nix said:\n{error.stderr}"
                )
            self.fail(f"the file of the feature sets is not written:\n{error.stderr}")
        self.sets = json.loads(Path(self.sets_file).read_text(encoding="utf-8"))["sets"]
        self.en, self.ja = self.sets

    def surroundings(self) -> dict[str, str]:
        """The environment of every Nix of a test, in which nothing of the
        machine or of the user decides what Nix does."""
        # Nix reads the nix.conf of the machine from the folder that
        # NIX_CONF_DIR names, and those of the user from the files that
        # NIX_USER_CONF_FILES names: here an empty folder of the test, and
        # no file at all.
        no_conf = self.folder / "no nix.conf"
        no_conf.mkdir(exist_ok=True)
        return dict(
            os.environ,
            **KNOWN_LOCALE,
            NIX_REMOTE=self.address,
            NIX_CONF_DIR=str(no_conf),
            NIX_USER_CONF_FILES="",
            # What these tests depend on is pinned as well, and holds where
            # a nix.conf is read all the same: no binary cache, neither for
            # a build (substitute) nor for `nix log` (substituters: it looks
            # into every cache that is named, and keeps what it learns of
            # them in a file below the HOME of the user), no builder on
            # another machine, stages that run /bin/sh as it is,
            # room for both feature sets at once, no collection that Nix
            # starts by itself and none that stops early (max-free), a
            # collection that keeps an output for its link alone (with
            # keep-outputs, the link to the file of the feature sets would
            # keep every stage), no program of the user that Nix runs after
            # a build, and no key of the user that it signs with.
            NIX_CONFIG="\n".join(
                (
                    "extra-experimental-features = nix-command",
                    "substitute = false",
                    "substituters =",
                    "builders =",
                    "build-hook =",
                    "sandbox = false",
                    "max-jobs = 4",
                    "min-free = 0",
                    "max-free = 9223372036854775807",
                    "keep-outputs = false",
                    "keep-derivations = true",
                    "post-build-hook =",
                    "secret-key-files =",
                )
            ),
        )

    # ── The store of the test, and no other ──────────────────────────────────

    def own_store(self, name: str = "s") -> str:
        """The address of the store below this test's temporary folder.

        Every command of Nix that a test runs names it with --store, the
        collections among them: no setting and no mistake of a test turns a
        collection to the store of the machine. The folder is written as
        Nix reads an address: there `&` ends the folder's name and `%2F` is
        a slash, and the store would be another folder than the test's
        (setUp asks Nix where it lies, before anything is collected).
        """
        home = self.folder / name
        self.assertEqual(home.parent, self.folder)
        self.assertTrue(str(home).startswith(os.path.realpath(tempfile.gettempdir()) + os.sep), home)
        self.assertNotEqual(os.path.commonpath([str(home), "/nix"]), "/nix")
        written = urllib.parse.quote(str(home), safe="/")
        return f"local?store={written}/store&state={written}/state&log={written}/log"

    def remote(self) -> str:
        """What the Nix of the program is given as its store: the store itself."""
        return self.address

    def in_own_store(self, *command: str, check: bool = True) -> subprocess.CompletedProcess:
        self.assertEqual(self.address, self.own_store())
        return subprocess.run(
            [*command, "--store", self.address],
            env=self.environment, capture_output=True, encoding="utf-8", check=check,
        )

    def evaluate(self, attribute: str, form: str = "--raw") -> str:
        return self.in_own_store(NIX, "eval", form, *self.arguments, attribute).stdout

    def build_without_a_link(self, *words: str) -> subprocess.CompletedProcess:
        return self.in_own_store(NIX, "build", "--no-link", *words)

    def collect(self) -> str:
        """A garbage collection of the store of the test; what Nix said."""
        return self.in_own_store(NIX, "store", "gc").stderr

    def list_roots(self) -> str:
        """Have Nix list the roots of the store of the test, which removes
        nothing from that store; what Nix said. While it looks, Nix forgets
        every link that it does not find where it has one on record."""
        return self.in_own_store("nix-store", "--gc", "--print-roots").stderr

    def delete(self, path: str) -> None:
        """Take one path out of the store of the test."""
        self.in_own_store(NIX, "store", "delete", path)

    def records(self) -> set[str]:
        """The links below --roots that Nix has on record, by their own
        names. A collection keeps what such a link leads to, and knows of
        no link that it has no record of."""
        auto = self.folder / "s" / "state" / "gcroots" / "auto"
        recorded = {os.readlink(auto / name) for name in os.listdir(auto)} if auto.is_dir() else set()
        return {link for link in recorded if link.startswith(f"{self.roots}{os.sep}")}

    def links(self) -> dict[str, str]:
        """Every link below --roots, by its own name, and where it leads."""
        return {str(path): os.readlink(path) for path in self.roots.rglob("*") if path.is_symlink()}

    def use(self, attribute: str) -> dict:
        """Take the file of the feature sets of another training of the
        stand-in stages, one with a single feature set: that feature set."""
        self.sets_file = self.evaluate(attribute)
        (one,) = json.loads(Path(self.sets_file).read_text(encoding="utf-8"))["sets"]
        return one

    def in_store(self, *outs: str) -> list[bool]:
        """Whether Nix has each of `outs` on record."""
        # A line for each: the temporary folder may have a blank in its name.
        invalid = self.in_own_store("nix-store", "--check-validity", "--print-invalid", *outs).stdout.splitlines()
        return [out not in invalid for out in outs]

    def outputs(self) -> dict[str, str]:
        """Every output of the two feature sets, by what it is."""
        outs = {}
        for label, one in (("en", self.en), ("ja", self.ja)):
            named = [("corpus", one["corpus"]), ("plan", one["plan"])]
            named += [(f"stage {number}", stage) for number, stage in enumerate(one["stages"], start=1)]
            outs.update({f"{label} {name}": entry["out"] for name, entry in named if entry})
        return outs

    def state(self) -> dict[str, bool]:
        """Every output of the two feature sets: whether it is in the store."""
        outs = self.outputs()
        return dict(zip(outs, self.in_store(*outs.values())))

    # ── Running the program ──────────────────────────────────────────────────

    def command(self) -> list[str]:
        return [sys.executable, "-I", str(PROGRAM), "--sets", self.sets_file, "--roots", str(self.roots)]

    def features(self) -> subprocess.CompletedProcess:
        return subprocess.run(
            self.command(), capture_output=True, encoding="utf-8", check=False, env=self.environment,
            preexec_fn=default_signals,
        )

    def start(
        self, ignoring: signal.Signals | None = None, front: str | None = None, **environment: str
    ) -> subprocess.Popen:
        """The program in a group of its own, with its messages in a file.

        `ignoring` starts it as a caller does that ignores this signal:
        nohup the hangup, and a script the Ctrl-C and the Ctrl-\\ of its
        background jobs. `front` is run in front of it, in the same Python,
        as FeaturesProgramTests.start() runs one.
        """

        def prepare() -> None:
            default_signals()
            if ignoring is not None:
                signal.signal(ignoring, signal.SIG_IGN)

        command = self.command()
        if front is not None:
            command[2:2] = ["-c", front]
        with (self.folder / "messages").open("a") as messages, signals_wait():
            program = subprocess.Popen(
                command, stdout=subprocess.PIPE, stderr=messages, encoding="utf-8",
                env={**self.environment, **environment}, start_new_session=True, preexec_fn=prepare,
            )
            self.addCleanup(self.end, program)
        return program

    def end(self, program: subprocess.Popen) -> None:
        """Whatever a test left running. A Nix that the program leaves
        builds on to its end once nothing is held: wait_for_no_process()."""
        self.release()
        if program.poll() is None:
            program.kill()
        program.wait()
        program.stdout.close()

    def kill_with_its_nix(self, program: subprocess.Popen) -> None:
        """Kill the program and the Nix that builds for it, so that neither
        takes another step.

        That Nix is in a session of its own, where nothing that is sent to
        the program or to its group reaches it. While the program waits for
        the build it is the program's one child, and it is killed as that:
        by the number of a process that this test started. The program
        first, or it would take its last look when its Nix ends.
        """
        children = subprocess.run(
            ["pgrep", "-P", str(program.pid)], capture_output=True, encoding="utf-8", check=False
        ).stdout.split()
        self.assertEqual(len(children), 1, children)
        program.kill()
        program.wait()
        os.kill(int(children[0]), signal.SIGKILL)

    def messages(self) -> str:
        return (self.folder / "messages").read_text(encoding="utf-8")

    def hold(self, *stages: str) -> None:
        for stage in stages:
            (self.trouble / f"hold-{stage}").touch()

    def release(self) -> None:
        for held in self.trouble.glob("hold-*"):
            held.unlink(missing_ok=True)

    def wait_for(self, what: str, there) -> None:
        deadline = time.monotonic() + 60
        while not there():
            if time.monotonic() > deadline:
                self.fail(f"waited a minute for {what}")
            time.sleep(0.05)

    def wait_for_started(self, stage: str) -> None:
        self.wait_for(f"stage {stage} to start", (self.trouble / f"started-{stage}").exists)

    def processes(self) -> list[str]:
        """The processes that name this test's folder: its Nix and its stages."""
        return [pid for pid in naming(self, self.folder) if pid not in self.spared]

    def wait_for_no_process(self) -> None:
        self.release()
        self.wait_for("the processes of the test to end", lambda: not self.processes())

    def interrupted_in_the_second_stage(self, interrupt, **started_with: str) -> subprocess.Popen:
        """Start the program, and interrupt it while stage 2 of the first set
        runs. `started_with` is for start(): a front, and what it is told."""
        # What an earlier run of the test left says nothing of this one.
        for started in self.trouble.glob("started-*"):
            started.unlink()
        self.hold("en-2")
        program = self.start(**started_with)
        self.wait_for_started("en-2")
        self.wait_for("the second feature set", lambda: self.in_store(self.ja["stages"][0]["out"])[0])
        interrupt(program)
        program.wait(timeout=60)
        return program

    def built_in(self, result: subprocess.CompletedProcess) -> list[str]:
        """The names of the derivations that a run built, in order."""
        return [
            line.split("/")[-1][33:].removesuffix(".drv'...")
            for line in result.stderr.splitlines()
            if line.startswith("building '")
        ]


class FeatureSetsFileTests(WithNix):
    """What nix/feature-sets.nix says of chains of stand-in stages."""

    def test_corpus_that_is_listed_twice_is_one_feature_set(self):
        self.assertEqual([len(one["stages"]) for one in self.sets], [3, 1])
        self.assertEqual([one["plan"] is None for one in self.sets], [False, True])
        # A folder is named after its corpus and after the hash of its
        # feature set.
        self.assertEqual(
            [one["name"] for one in self.sets],
            [
                f"tts-en-100-{Path(self.en['stages'][-1]['out']).name[:32]}",
                f"ja-samples-{Path(self.ja['stages'][-1]['out']).name[:32]}",
            ],
        )
        # The feature sets follow the corpora, whichever of them is listed
        # twice.
        self.assertEqual(json.loads(self.evaluate("ordered", "--json")), [self.ja, self.en])

    def test_corpus_is_named_by_what_its_text_depends_on(self):
        # One output of one derivation, and a folder that was copied.
        self.assertEqual(sorted(self.en["corpus"]), ["derivation", "out"])
        self.assertEqual(sorted(self.ja["corpus"]), ["out"])
        self.assertEqual(self.in_store(self.en["corpus"]["out"], self.ja["corpus"]["out"]), [False, True])
        texts = json.loads(self.evaluate("texts", "--json"))
        # A folder inside an output or inside a copy: the store path is what
        # a link keeps.
        self.assertEqual(texts["insideAnOutput"]["corpus"], self.en["corpus"])
        self.assertEqual(texts["insideACopy"]["corpus"], self.ja["corpus"])
        # An output that is not called `out` has that name in its store path.
        more = texts["anOutputNotCalledOut"]["corpus"]
        self.assertEqual(sorted(more), ["derivation", "out"])
        self.assertEqual(
            [Path(more[key]).name[33:] for key in ("derivation", "out")], ["tts-twice-100.drv", "tts-twice-100-more"]
        )
        # A folder that is handed over as a path (generatedSamples =
        # ./folder): the corpus is the copy that Nix makes of it, which is
        # what the stages read. Read as the folder's own name, it would be
        # no path of the store, and would get no link.
        copy = texts["aPathValue"]["corpus"]
        self.assertIsNotNone(copy, "the folder was read by its own name, which is no path of the store")
        self.assertEqual(sorted(copy), ["out"])
        self.assertEqual(
            (os.path.dirname(copy["out"]), Path(copy["out"]).name[33:]), (f"{self.folder}/s/store", "path-samples")
        )
        self.assertEqual(self.in_store(copy["out"]), [True])
        self.assertEqual((Path(copy["out"]) / "clip.wav").read_text(), "a clip of a path")
        # Each of these feature sets is named after that store path.
        for text, name in (
            ("insideAnOutput", "tts-en-100"), ("insideACopy", "ja-samples"), ("anOutputNotCalledOut", "tts-twice-100-more"),
            ("aPathValue", "path-samples"),
        ):
            with self.subTest(text=text):
                self.assertEqual(
                    texts[text]["name"], f"{name}-{Path(texts[text]['stages'][0]['out']).name[:32]}"
                )
        # Text that names no single path which the stages depend on: nothing
        # to keep, and no name to take.
        for text in (
            "outsideTheStore", "plainTextInTheStore", "behindOtherText", "ofTwoDerivations",
            "ofTwoDerivationsInTheOtherOrder", "ofTwoOutputs", "ofTwoOutputsInTheOtherOrder", "aDerivationFile",
            "aDerivationFileBehindItsOutput", "theStoreAlone", "inAStoreOfAnotherName", "beginsWithAnotherOutput",
            "beginsWithAnotherCopy",
        ):
            with self.subTest(text=text):
                self.assertIsNone(texts[text]["corpus"])
                self.assertEqual(
                    texts[text]["name"], f"generated-features-{Path(texts[text]['stages'][0]['out']).name[:32]}"
                )
        self.assertEqual(len(texts), 17)

    def test_corpora_that_name_no_path_of_the_store_are_feature_sets_of_their_own(self):
        sets = json.loads(self.evaluate("withoutALink", "--json"))

        # Two, and not three: the first corpus is listed twice. And not one:
        # that neither has a corpus to link does not make them the same.
        self.assertEqual([one["corpus"] for one in sets], [None, None])
        self.assertNotEqual(sets[0]["stages"], sets[1]["stages"])
        self.assertEqual(
            [one["name"] for one in sets],
            [f"generated-features-{Path(one['stages'][0]['out']).name[:32]}" for one in sets],
        )

    def test_name_of_the_store_is_read_as_it_is_written(self):
        # A store in a folder "s+": read as a pattern, that name is one s or
        # more, and does not match itself.
        address = self.own_store("s+")
        done = subprocess.run(
            [NIX, "eval", "--json", *self.arguments, "texts", "--store", address],
            env=dict(self.environment, NIX_REMOTE=address), capture_output=True, encoding="utf-8", check=False,
        )
        self.assertEqual(done.returncode, 0, done.stderr)
        texts = json.loads(done.stdout)

        for text, name in (("insideAnOutput", "tts-en-100"), ("insideACopy", "ja-samples")):
            with self.subTest(text=text):
                out = Path(texts[text]["corpus"]["out"])
                self.assertEqual((out.parent, out.name[33:]), (self.folder / "s+" / "store", name))

    def test_file_of_the_feature_sets_is_written_while_nothing_is_built(self):
        # Evaluating a training builds no stage, and the file keeps the
        # derivations of every stage: a collection leaves them alone once a
        # link leads to the file.
        self.assertEqual(self.state(), {**dict.fromkeys(self.FINISHED_BEFORE_THE_SECOND_STAGE, False), "ja corpus": True})
        derivations = [stage["derivation"] for one in self.sets for stage in one["stages"]]
        self.assertEqual(self.in_store(*derivations), [True] * 4)
        kept = self.folder / "kept"
        self.in_own_store(NIX, "build", self.sets_file, "--out-link", str(kept))

        self.collect()

        self.assertEqual(self.in_store(*derivations), [True] * 4)


class FeaturesWithNixTests(WithNix):
    """The program with Nix itself: what the links are for."""

    def test_run_builds_every_set_and_a_collection_keeps_all_of_it(self):
        result = self.features()

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout, f"{self.en['stages'][-1]['out']}\n{self.ja['stages'][-1]['out']}\n")
        # Nix wrote the links of the finished feature sets, and numbered
        # them as it numbers several results.
        self.assertEqual(os.readlink(self.roots / "feature-set"), self.en["stages"][-1]["out"])
        self.assertEqual(os.readlink(self.roots / "feature-set-1"), self.ja["stages"][-1]["out"])
        self.assertFalse((self.roots / "feature-set-2").is_symlink())
        self.collect()
        self.assertEqual(set(self.state().values()), {True})
        # No hash fixes the first corpus, and Nix said so when it was
        # asked: the corpus is noted as one that Nix builds now.
        self.assertIn(FeaturesProgramTests.BUILT_NOW.format("feature set 1") + "\n", result.stderr)

    def test_every_output_that_is_in_the_store_is_linked_once_more_the_newest_of_each_set_first(self):
        result = self.features()

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stderr.count("Linking the 7 outputs that are in the store once more …\n"), 1)
        # Nix writes a link anew each time it is asked for it, so the order
        # in which the seven were last written is the order of the last
        # look: the newest output of each feature set first, and the corpus
        # and the plan of the first set behind its stages. The corpus that
        # was copied is among them, although it was in the store before the
        # run.
        en, ja = self.roots / self.en["name"], self.roots / self.ja["name"]
        once_more = [
            en / "stage-3-of-3", ja / "features", en / "stage-2-of-3", ja / "corpus", en / "stage-1-of-3", en / "plan",
            en / "corpus",
        ]
        self.assertEqual(sorted(once_more, key=lambda link: link.lstat().st_mtime_ns), once_more)
        # And the look came after the build: Nix wrote its own links of the
        # finished feature sets before it.
        self.assertLess((self.roots / "feature-set-1").lstat().st_mtime_ns, once_more[0].lstat().st_mtime_ns)

    # ── What refers to what ──────────────────────────────────────────────────

    def references(self, out: str) -> list[str]:
        """What an output refers to, as Nix has it on record. Nix removes
        no path from its store while another path there refers to it."""
        return self.in_own_store("nix-store", "--query", "--references", out).stdout.splitlines()

    def test_stand_in_chain_refers_to_its_plan_and_its_corpus_as_the_real_one_does(self):
        # nix/generated-features.nix says what the real outputs hold. The
        # tests below depend on the stand-ins holding the same links.
        self.assertEqual(self.features().returncode, 0)
        outs = self.outputs()

        def holds(out: str) -> dict[str, str]:
            return {
                path.name: f"link to {os.readlink(path)}" if path.is_symlink() else "file" if path.is_file() else "?"
                for path in Path(out).iterdir()
            }

        # A plan is a folder: plan.json, which names no path of the store,
        # and the link to the corpus.
        self.assertEqual(holds(outs["en plan"]), {"plan.json": "file", "corpus": f"link to {outs['en corpus']}"})
        self.assertNotIn(str(self.folder), (Path(outs["en plan"]) / "plan.json").read_text())
        # Every stage that another one follows holds the link to the folder
        # of its plan; the last one holds no link, and neither does a
        # feature set in a single stage.
        for stage in ("en stage 1", "en stage 2"):
            self.assertEqual(
                holds(outs[stage]), {"features": "file", ".stage.json": "file", ".plan": f"link to {outs['en plan']}"}
            )
        self.assertEqual(holds(outs["en stage 3"]), {"features": "file"})
        self.assertEqual(holds(outs["ja stage 1"]), {"features": "file"})
        # A stage read its plan from that folder.
        self.assertEqual((Path(outs["en stage 3"]) / "features").read_text(), "stage 3 of en\nplan of en\n")
        # And that is what Nix has on record: a plan refers to its corpus,
        # such a stage to its plan, and the others to nothing. No stage
        # refers to the stage before it.
        self.assertEqual(
            {name: self.references(out) for name, out in outs.items()},
            {
                "en corpus": [], "en plan": [outs["en corpus"]], "en stage 1": [outs["en plan"]],
                "en stage 2": [outs["en plan"]], "en stage 3": [], "ja corpus": [], "ja stage 1": [],
            },
        )

    def without_a_link(self) -> None:
        """Remove every link below --roots: from here on, a path of the
        store is kept by nothing but another path that refers to it."""
        for link in self.links():
            os.unlink(link)

    def test_nix_lets_no_corpus_go_before_its_plan_and_no_plan_before_the_stages_that_hold_its_link(self):
        (self.trouble / "fail-en-3").touch()
        self.assertEqual(self.features().returncode, 1)
        outs = self.outputs()
        made = {name: name != "en stage 3" for name in outs}
        self.assertEqual(self.state(), made)
        self.without_a_link()

        # The corpus alone, and then the plan alone: Nix refuses both, and
        # says where to look for what holds them.
        for name in ("en corpus", "en plan"):
            with self.subTest(deleted=name):
                refused = self.in_own_store(NIX, "store", "delete", outs[name], check=False)

                self.assertEqual(refused.returncode, 1, refused.stderr)
                self.assertIn(
                    f"error: Cannot delete path '{outs[name]}' since it is still alive. To find out why, use: "
                    "nix-store --query --roots and nix-store --query --referrers",
                    " ".join(refused.stderr.split()),
                )
                self.assertEqual(self.state(), made)

        # A collection that stops early, round after round until nothing is
        # left for it: after none of them is a plan in the store without its
        # corpus, or one of the first two stages without its plan.
        rounds = []
        while not rounds or rounds[-1]:
            said = self.in_own_store("nix-store", "--gc", "--max-freed", "1")
            rounds.append([line for line in (said.stdout + said.stderr).splitlines() if line.startswith("deleting '")])
            state = self.state()
            self.assertFalse(state["en plan"] and not state["en corpus"], (len(rounds), state))
            self.assertFalse(
                (state["en stage 1"] or state["en stage 2"]) and not state["en plan"], (len(rounds), state)
            )
            self.assertLess(len(rounds), 200, "the collection never came to an end")
        # It stopped early each time, and took all of it in the end.
        self.assertGreater(len(rounds), 4, rounds)
        self.assertEqual(set(self.state().values()), {False})

    def test_link_of_one_stage_in_the_middle_keeps_its_plan_and_its_corpus_through_a_collection(self):
        self.assertEqual(self.features().returncode, 0)
        kept = self.roots / self.en["name"] / "stage-2-of-3"
        for link in self.links():
            if link != str(kept):
                os.unlink(link)

        self.collect()

        # The stage by its link, and the plan and the corpus by what refers
        # to them. Nothing refers to a stage: the one before it and the one
        # after it are gone.
        self.assertEqual(
            self.state(),
            {
                "en corpus": True, "en plan": True, "en stage 1": False, "en stage 2": True, "en stage 3": False,
                "ja corpus": False, "ja stage 1": False,
            },
        )

    def test_last_stage_that_is_left_alone_is_a_feature_set_that_is_built_and_no_corpus_is_noted(self):
        # The one way in which Nix lets a corpus go beside something that
        # was made from it: the last stage refers to nothing.
        self.assertEqual(self.features().returncode, 0)
        folder = self.roots / self.en["name"]
        for name in ("corpus", "plan", "stage-1-of-3", "stage-2-of-3"):
            (folder / name).unlink()
        self.collect()
        alone = {name: not name.startswith("en") or name == "en stage 3" for name in self.outputs()}
        self.assertEqual(self.state(), alone)

        again = self.features()

        self.assertEqual(again.returncode, 0, again.stderr)
        self.assertIn(f"── feature set 1 of 2 · {self.en['name']}: built\n", again.stderr)
        self.assertNotIn("Note: the corpus", again.stderr)
        self.assertEqual(self.built_in(again), [])
        self.assertEqual(self.state(), alone)

    # What stands where a corpus is named, and whether its link is made.

    def test_corpus_gets_its_link_where_the_derivation_that_the_file_names_builds_it_and_nowhere_else(self):
        first = self.en["corpus"]
        for attribute, label, linked in (
            # A folder inside the first corpus, and an output that is not
            # called `out`: each is what its derivation builds.
            ("insideSets", "tts-en-100", True),
            ("moreSets", "tts-twice-100-more", True),
            # Text that begins with the first corpus and depends on another
            # derivation of that name. The file names the place of the
            # first, and the derivation of the other.
            ("lookalikeSets", "tts-en-100", False),
        ):
            with self.subTest(sets=attribute):
                one = self.use(attribute)
                corpus = one["corpus"]
                self.assertEqual(sorted(corpus), ["derivation", "out"])
                self.assertEqual(Path(corpus["out"]).name[33:], label)
                if attribute == "lookalikeSets":
                    self.assertEqual(corpus["out"], first["out"])
                    self.assertNotEqual(corpus["derivation"], first["derivation"])
                    self.assertEqual(Path(corpus["derivation"]).name[33:], Path(first["derivation"]).name[33:])
                    # The first corpus is in the store, as it has to be for
                    # stages that read the clips at that place.
                    self.build_without_a_link(f"{first['derivation']}^out")
                    self.assertEqual(self.in_store(first["out"]), [True])

                result = self.features()

                self.assertEqual(result.returncode, 0, result.stderr)
                folder = self.roots / one["name"]
                self.assertEqual(one["name"], f"{label}-{Path(one['stages'][-1]['out']).name[:32]}")
                note = FeaturesProgramTests.NO_SINGLE_PATH.format("feature set 1")
                names = ["plan", "stage-1-of-3", "stage-2-of-3", "stage-3-of-3"]
                # The plan links the place that the file names, in every
                # one of the three.
                linked_by_the_plan = os.readlink(Path(one["plan"]["out"]) / "corpus")
                self.assertEqual(linked_by_the_plan.startswith(corpus["out"]), True, linked_by_the_plan)
                if linked:
                    self.assertEqual(sorted(path.name for path in folder.iterdir()), ["corpus", *names])
                    self.assertEqual(os.readlink(folder / "corpus"), corpus["out"])
                    self.assertNotIn(note, result.stderr)
                    # Nix has on record that the plan refers to it.
                    self.assertEqual(self.references(one["plan"]["out"]), [corpus["out"]])
                else:
                    self.assertEqual(sorted(path.name for path in folder.iterdir()), names)
                    self.assertIn(note, result.stderr)
                    self.assertNotIn("is not in the store", result.stderr)
                    # Nix has no record that the plan refers to anything, so
                    # nothing that was made from this corpus keeps it.
                    self.assertEqual(self.references(one["plan"]["out"]), [])

    def test_place_that_two_feature_sets_name_is_the_corpus_of_the_one_whose_derivation_builds_it_and_of_no_other(self):
        # One training with the first corpus and, behind it, the text that
        # begins with that corpus and depends on another derivation of its
        # name: two feature sets that name one place, each with a derivation
        # of its own.
        self.sets_file = self.evaluate("bothSets")
        honest, forged = json.loads(Path(self.sets_file).read_text(encoding="utf-8"))["sets"]
        self.assertEqual(honest, self.en)
        self.assertEqual(forged["corpus"]["out"], honest["corpus"]["out"])
        self.assertNotEqual(forged["corpus"]["derivation"], honest["corpus"]["derivation"])

        result = self.features()

        self.assertEqual(result.returncode, 0, result.stderr)
        # Nix is asked about each derivation for itself. What the first one
        # builds is the corpus of the first feature set, and has its link
        # there. That does not make it what the stages of the second depend
        # on: no link there, and the note.
        names = ["plan", "stage-1-of-3", "stage-2-of-3", "stage-3-of-3"]
        self.assertEqual(sorted(path.name for path in (self.roots / honest["name"]).iterdir()), ["corpus", *names])
        self.assertEqual(os.readlink(self.roots / honest["name"] / "corpus"), honest["corpus"]["out"])
        self.assertEqual(sorted(path.name for path in (self.roots / forged["name"]).iterdir()), names)
        self.assertIn(FeaturesProgramTests.NO_SINGLE_PATH.format("feature set 2"), result.stderr)
        self.assertEqual(self.references(honest["plan"]["out"]), [honest["corpus"]["out"]])
        self.assertEqual(self.references(forged["plan"]["out"]), [])

    def test_links_of_a_corpus_and_of_a_plan_keep_them_where_nothing_that_was_made_from_them_does(self):
        # Before the first stage is finished, nothing in the store refers to
        # the plan, and nothing but the plan to the corpus.
        (self.trouble / "fail-en-1").touch()
        self.assertEqual(self.features().returncode, 1)
        made = {name: not name.startswith("en stage") for name in self.outputs()}
        self.assertEqual(self.state(), made)
        folder = self.roots / self.en["name"]

        # Without the link of the plan, the plan goes, and the corpus stays
        # for its own link.
        (folder / "plan").unlink()
        self.collect()
        self.assertEqual(self.state(), {**made, "en plan": False})

        # Without the link of the corpus, both stay: the plan for its own
        # link, and the corpus for the plan.
        self.assertEqual(self.features().returncode, 1)
        self.assertEqual(self.state(), made)
        (folder / "corpus").unlink()
        self.collect()
        self.assertEqual(self.state(), made)

        # And without both links, nothing keeps either.
        (folder / "plan").unlink()
        self.collect()
        self.assertEqual(self.state(), {**made, "en corpus": False, "en plan": False})

    def test_piece_of_a_corpus_that_was_finished_before_an_interruption_goes_at_the_next_collection(self):
        # What the note of a corpus that Nix builds now says of generated
        # speech, and why the line before the build speaks of the stages: a
        # piece is no stage, and no link leads to it.
        self.use("piecesSets")
        first = self.evaluate("firstPiece")
        self.hold("piece-2")
        program = self.start()
        self.wait_for_started("piece-2")
        self.wait_for("the first piece", lambda: self.in_store(first)[0])

        os.killpg(program.pid, signal.SIGINT)

        self.assertEqual(program.wait(timeout=60), 130, self.messages())
        said = self.messages()
        self.assertIn(FeaturesProgramTests.BUILT_NOW.format("feature set 1") + "\n", said)
        self.assertEqual(said.count(FeaturesProgramTests.BEFORE_THE_BUILD), 1)
        self.assertTrue(said.endswith(FeaturesProgramTests.INTERRUPTED), said)
        self.wait_for("the processes of the test to end", lambda: not self.processes())
        # The piece in progress is lost by the interruption. The one that
        # was finished is in the store, and a collection that starts now,
        # with every link in place, removes it.
        self.assertEqual(self.in_store(first), [True])
        self.collect()
        self.assertEqual(self.in_store(first), [False])

        # So the same command generates that piece again, beside the other.
        self.release()
        again = self.features()
        self.assertEqual(again.returncode, 0, again.stderr)
        built = self.built_in(again)
        self.assertEqual(sorted(built[:2]), ["tts-joined-100-piece-1", "tts-joined-100-piece-2"], built)
        self.assertEqual(
            built[2:],
            [
                "tts-joined-100", "generated-features-plan", "generated-features-1-of-3", "generated-features-2-of-3",
                "generated-features",
            ],
        )

    # A corpus that a hash fixes, as Nix itself tells of one and builds one.

    FIXED_AND_NOT_THERE = (
        "Note: the corpus of feature set 1 is not in the store. It is fixed by its hash, so Nix brings exactly that "
        "corpus into the store as a part of this build, or stops with what its derivation says (a corpus that was "
        "imported by hand says there how to import it again).\n"
    )
    SAID_BY_THE_BUILDER = "the corpus is not in the store: import it again"

    def test_fetched_corpus_that_is_not_in_the_store_is_brought_in_by_nix_and_the_run_goes_on(self):
        one = self.use("fetchedSets")

        result = self.features()

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn(self.FIXED_AND_NOT_THERE, result.stderr)
        for words in ("is not in the store yet", "generating speech"):
            self.assertNotIn(words, result.stderr)
        # Nix built exactly that corpus as a part of the build, and the
        # plan and the stages after it.
        self.assertEqual(
            self.built_in(result),
            [
                "fetched-corpus", "generated-features-plan", "generated-features-1-of-3", "generated-features-2-of-3",
                "generated-features",
            ],
        )
        self.assertEqual(Path(one["corpus"]["out"]).read_text(), "corpus fetched\n")

    def import_by_hand(self, one: dict) -> None:
        """Bring the corpus of the imported kind into the store by its hash,
        as its builder asks for it."""
        file = self.folder / "the corpus as a file"
        file.write_text("corpus imported\n")
        added = self.in_own_store(
            NIX, "store", "add", "--mode", "flat", "--hash-algo", "sha256", "--name", "imported-corpus", str(file)
        ).stdout.strip()
        self.assertEqual(added, one["corpus"]["out"])

    def test_imported_corpus_that_is_not_in_the_store_stops_the_build_with_what_its_derivation_says(self):
        one = self.use("importedSets")

        never = self.features()

        # Nix cannot build this corpus: its builder says how it is brought
        # in, and the log that the program names is that builder's.
        self.assertEqual(never.returncode, 1, never.stderr)
        self.assertIn(self.FIXED_AND_NOT_THERE, never.stderr)
        self.assertIn(f"imported-corpus> {self.SAID_BY_THE_BUILDER}\n", never.stderr)
        self.assertIn(
            f"  The log of what stopped in feature set 1, if it was started: nix log {one['corpus']['derivation']}\n",
            never.stderr,
        )
        self.assertEqual(
            self.in_own_store(NIX, "log", one["corpus"]["derivation"]).stdout, f"{self.SAID_BY_THE_BUILDER}\n"
        )

        # Imported as its builder asks, the corpus is there for the same
        # command, which has nothing left to note of it.
        self.import_by_hand(one)
        again = self.features()
        self.assertEqual(again.returncode, 0, again.stderr)
        self.assertNotIn("Note: the corpus", again.stderr)
        self.assertEqual(
            self.built_in(again),
            ["generated-features-plan", "generated-features-1-of-3", "generated-features-2-of-3", "generated-features"],
        )

    def test_corpus_whose_derivation_has_structured_attributes_is_noted_with_what_is_known(self):
        # A hash fixes this corpus too. Its derivation has structured
        # attributes, and asked for the hash, Nix answers as it does for a
        # derivation that has none.
        self.use("structuredSets")

        result = self.features()

        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertIn(
            "Note: the corpus of feature set 1 is not in the store. Nix will try to build it as a part of this "
            "build.\n",
            result.stderr,
        )
        # Neither the note of a corpus that no hash fixes, nor that of one
        # that a hash fixes.
        for words in ("Nix builds it now", "fixed by its hash"):
            self.assertNotIn(words, result.stderr)
        self.assertIn(f"structured-corpus> {self.SAID_BY_THE_BUILDER}\n", result.stderr)

    def test_finished_stages_outlive_a_collection_where_program_and_nix_were_killed(self):
        # A finished stage that no link leads to. The collection has to take
        # it, or this test would show nothing.
        self.build_without_a_link(*self.arguments, "controlFirst")
        control = self.evaluate("controlFirst")
        self.assertEqual(self.in_store(control), [True])

        # Both are killed, so nobody takes a last look: what keeps the
        # stages is the links that were made before they were built.
        program = self.interrupted_in_the_second_stage(self.kill_with_its_nix)
        self.assertEqual(program.returncode, -signal.SIGKILL)
        self.assertNotIn("once more", self.messages())
        self.wait_for_no_process()
        said = self.collect()

        self.assertEqual(self.in_store(control), [False])
        self.assertEqual(self.state(), self.FINISHED_BEFORE_THE_SECOND_STAGE)
        # Nix passed over the links of what is not built, and forgot none.
        self.assertIn("skipping invalid root", said)
        self.assertNotIn("removing stale link", said)

        again = self.features()
        self.assertEqual(again.returncode, 0, again.stderr)
        self.assertEqual(self.built_in(again), ["generated-features-2-of-3", "generated-features"])
        self.collect()
        self.assertEqual(set(self.state().values()), {True})

    def test_collection_that_nix_starts_by_itself_keeps_what_has_a_link(self):
        self.build_without_a_link(*self.arguments, "controlFirst")
        control = self.evaluate("controlFirst")
        self.interrupted_in_the_second_stage(self.kill_with_its_nix)
        self.wait_for_no_process()

        # Another build in the same store, with min-free above the size of
        # any disk: Nix collects before it builds.
        self.build_without_a_link(*self.arguments, "other", "--option", "min-free", "99999999999999999")

        self.assertEqual(self.in_store(control), [False])
        self.assertEqual(self.state(), self.FINISHED_BEFORE_THE_SECOND_STAGE)

    def test_program_that_is_killed_leaves_its_nix_building_and_nix_writes_the_last_links(self):
        program = self.interrupted_in_the_second_stage(lambda program: program.kill())
        self.assertEqual(program.returncode, -signal.SIGKILL)

        # Its Nix is still there, and builds on once the stage goes on.
        self.assertTrue(self.processes())
        self.release()
        self.wait_for("the links of the finished feature sets", (self.roots / "feature-set-1").is_symlink)
        self.wait_for_no_process()

        self.assertEqual(os.readlink(self.roots / "feature-set"), self.en["stages"][-1]["out"])
        self.collect()
        self.assertEqual(set(self.state().values()), {True})

    def test_same_command_beside_a_nix_that_was_left_building_builds_no_stage_a_second_time(self):
        self.interrupted_in_the_second_stage(lambda program: program.kill())
        self.assertTrue(self.processes())

        # Stage 2 is still held, in the Nix that was left. The second run
        # makes its links and asks for the same stage, and Nix has it wait.
        again = self.start()
        self.wait_for(
            "the second run to reach its build", lambda: self.messages().count("Every link is in place") == 2
        )
        time.sleep(1)
        self.assertIsNone(again.poll(), self.messages())
        self.release()

        self.assertEqual(again.wait(timeout=60), 0, self.messages())
        self.assertEqual(again.stdout.read(), f"{self.en['stages'][-1]['out']}\n{self.ja['stages'][-1]['out']}\n")
        self.wait_for_no_process()
        for stage in self.en["stages"]:
            self.assertEqual(self.messages().count(f"building '{stage['derivation']}'"), 1, self.messages())

    def test_ctrl_c_in_a_run_beside_a_nix_that_was_left_building_ends_that_run_alone_and_loses_nothing(self):
        self.interrupted_in_the_second_stage(lambda program: program.kill())
        left = self.processes()
        self.assertTrue(left)

        # The second run makes its links and asks for stage 2, which the
        # Nix that was left is building.
        again = self.start()
        self.wait_for(
            "the second run to reach its build", lambda: self.messages().count("Every link is in place") == 2
        )
        os.killpg(again.pid, signal.SIGINT)

        self.assertEqual(again.wait(timeout=60), 130, self.messages())
        self.assertEqual(again.stdout.read(), "")
        # The Nix of this run was building nothing, so nothing is lost,
        # and the last line does not say that a stage is.
        self.assertTrue(self.messages().endswith(FeaturesProgramTests.INTERRUPTED), self.messages())
        # The Nix that was left is still there with its stage, and builds
        # on to the end once the stage goes on.
        self.assertLessEqual(set(left), set(self.processes()))
        self.assertEqual(self.state(), self.FINISHED_BEFORE_THE_SECOND_STAGE)
        self.release()
        self.wait_for("the links of the finished feature sets", (self.roots / "feature-set-1").is_symlink)
        self.wait_for_no_process()
        self.assertEqual(set(self.state().values()), {True})
        for stage in self.en["stages"]:
            self.assertEqual(self.messages().count(f"building '{stage['derivation']}'"), 1, self.messages())

    def interrupted_by(self, number: signal.Signals, status: int, group: bool = False) -> None:
        def send(program: subprocess.Popen) -> None:
            if group:
                os.killpg(program.pid, number)
            else:
                program.send_signal(number)

        program = self.interrupted_in_the_second_stage(send)

        self.assertEqual(program.returncode, status, self.messages())
        self.assertEqual(program.stdout.read(), "")
        self.assertIn("error: interrupted by the user", self.messages())
        self.assertTrue(self.messages().endswith(FeaturesProgramTests.INTERRUPTED), self.messages())
        # The signal reached Nix, and Nix ended its stage: nothing is left,
        # although the stage is still held.
        self.wait_for("the processes of the test to end", lambda: not self.processes())
        self.collect()
        self.assertEqual(self.state(), self.FINISHED_BEFORE_THE_SECOND_STAGE)

    def test_sigterm_to_the_program_alone_ends_its_nix_and_the_stage(self):
        self.interrupted_by(signal.SIGTERM, 143)

    def test_sighup_to_the_program_alone_ends_its_nix_and_the_stage(self):
        self.interrupted_by(signal.SIGHUP, 129)

    def test_ctrl_c_to_the_group_of_the_program_ends_its_nix_and_the_stage(self):
        # As the terminal sends it. No Nix is in that group: the program
        # passes the signal on.
        self.interrupted_by(signal.SIGINT, 130, group=True)

    def test_second_ctrl_c_when_the_first_has_been_passed_on_ends_nix_as_one_does(self):
        # An impatient second Ctrl-C, at the moment the program is done
        # with the first: its early look is over, and Nix has been sent the
        # first. The program sends that Nix no second one, which the tests
        # with the stand-in show for every moment. So Nix ends as it does
        # after one, and the program says and leaves what it does after
        # one. (A second signal that reaches Nix 2.34 just as it ends can
        # make it crash. No test sends Nix two: were the program to send a
        # second one here, the front would write it down and hold it back,
        # and the test fails by what is written down.)
        front = self.folder / "front"
        front.mkdir()
        program = self.interrupted_in_the_second_stage(
            lambda program: program.send_signal(signal.SIGINT),
            front=COMMANDS_WATCHED, STAND_IN_HOME=str(front), FRONT_HOLDS_BACK="1",
            FRONT_DOES="the same signal once more as its handler returns", FRONT_SIGNAL=str(int(signal.SIGINT)),
        )

        self.assertEqual(program.returncode, 130, self.messages())
        self.assertEqual(program.stdout.read(), "")
        # Both arrived, and the Nix that builds was sent one of them: what
        # the front wrote down of the program.
        self.assertEqual((front / "sent").read_text().split(), [str(int(signal.SIGINT))])
        self.assertEqual((front / "handled").read_text().split(), [str(int(signal.SIGINT))] * 2)
        started = (front / "started").read_text().splitlines()
        self.assertEqual(
            (front / "passed").read_text().splitlines(), [f"{started.index('build')} {int(signal.SIGINT)}"]
        )
        self.assertEqual(self.messages().count("error: interrupted by the user"), 1, self.messages())
        self.assertNotIn("Nix crashed", self.messages())
        self.assertTrue(self.messages().endswith(FeaturesProgramTests.INTERRUPTED), self.messages())
        self.wait_for("the processes of the test to end", lambda: not self.processes())
        self.collect()
        self.assertEqual(self.state(), self.FINISHED_BEFORE_THE_SECOND_STAGE)

    def ignored_by_the_caller(self, number: signal.Signals) -> None:
        """A signal that the program's caller ignores, sent to the whole group
        of the program as a terminal sends it: the build goes on to its end.

        Nix sets these signals back to their default when it starts (on
        macOS), whatever its caller ignored. In the program's group it
        would end by the signal that the program was started to ignore.
        """
        self.hold("en-2")
        program = self.start(ignoring=number)
        self.wait_for_started("en-2")

        os.killpg(program.pid, number)
        time.sleep(1)
        self.assertIsNone(program.poll(), self.messages())
        self.release()

        self.assertEqual(program.wait(timeout=60), 0, self.messages())
        self.assertEqual(program.stdout.read(), f"{self.en['stages'][-1]['out']}\n{self.ja['stages'][-1]['out']}\n")
        self.assertNotIn("interrupted", self.messages())
        for stage in self.en["stages"]:
            self.assertEqual(self.messages().count(f"building '{stage['derivation']}'"), 1, self.messages())

    def test_run_behind_nohup_builds_on_when_the_terminal_is_closed(self):
        self.ignored_by_the_caller(signal.SIGHUP)

    def test_run_as_a_background_job_that_ignores_ctrl_c_builds_on_through_one(self):
        self.ignored_by_the_caller(signal.SIGINT)

    def test_run_as_a_background_job_that_ignores_ctrl_backslash_builds_on_through_one(self):
        # A script starts its background jobs with Ctrl-C and Ctrl-\ ignored.
        self.ignored_by_the_caller(signal.SIGQUIT)

    def test_set_that_fails_leaves_the_other_complete_and_the_same_command_builds_what_is_left(self):
        (self.trouble / "fail-en-2").touch()

        result = self.features()

        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertEqual(result.stdout, "")
        self.assertIn("stage 2 of en fails", result.stderr)
        self.assertIn(f": nix log {self.en['stages'][1]['derivation']}\n", result.stderr)
        self.assertEqual(self.state(), self.FINISHED_BEFORE_THE_SECOND_STAGE)
        # Nix writes its own links when everything is built, and not before.
        self.assertFalse((self.roots / "feature-set").is_symlink())
        self.assertFalse((self.roots / "feature-set-1").is_symlink())
        self.collect()
        self.assertEqual(self.state(), self.FINISHED_BEFORE_THE_SECOND_STAGE)

        (self.trouble / "fail-en-2").unlink()
        again = self.features()
        self.assertEqual(again.returncode, 0, again.stderr)
        self.assertEqual(self.built_in(again), ["generated-features-2-of-3", "generated-features"])

    def test_log_that_is_named_across_a_stage_that_is_gone_is_that_of_the_stage_that_stopped(self):
        (self.trouble / "fail-en-3").touch()
        self.assertEqual(self.features().returncode, 1)
        # The first stage goes, as one does that a user deletes for its
        # room: no stage refers to the one before it.
        first, second, third = self.en["stages"]
        (self.roots / self.en["name"] / "stage-1-of-3").unlink()
        self.delete(first["out"])
        self.assertEqual(self.in_store(first["out"], second["out"], third["out"]), [False, True, False])

        again = self.features()

        # Nix builds on from the last stage that is there, and that is
        # where it stopped: it did not start the first stage again.
        self.assertEqual(again.returncode, 1, again.stderr)
        self.assertIn(f"── feature set 1 of 2 · {self.en['name']}: stage 2 of 3 is the last one built\n", again.stderr)
        self.assertEqual(self.built_in(again), ["generated-features"])
        hints = [line for line in again.stderr.splitlines() if "The log of what stopped" in line]
        self.assertEqual(
            hints, [f"  The log of what stopped in feature set 1, if it was started: nix log {third['derivation']}"]
        )
        self.assertEqual(self.in_own_store(NIX, "log", third["derivation"]).stdout, "stage 3 of en fails\n")

    def test_feature_sets_are_built_side_by_side(self):
        self.hold("en-1", "ja-1")
        program = self.start()

        # Both are in progress at the same time.
        self.wait_for_started("en-1")
        self.wait_for_started("ja-1")
        self.release()
        self.assertEqual(program.wait(timeout=60), 0, self.messages())

    def test_with_one_build_at_a_time_they_follow_each_other_and_that_is_noted(self):
        self.hold("en-1", "ja-1")
        program = self.start(NIX_CONFIG=self.environment["NIX_CONFIG"].replace("max-jobs = 4", "max-jobs = 1"))

        self.wait_for("a first stage to start", lambda: list(self.trouble.glob("started-*-1")))
        time.sleep(2)
        self.assertEqual(len(list(self.trouble.glob("started-*-1"))), 1)
        self.release()
        self.assertEqual(program.wait(timeout=60), 0, self.messages())
        self.assertIn(
            "Note: Nix runs 1 build at a time here (max-jobs), so the 2 feature sets that are left are not all "
            "extracted side by side.",
            self.messages(),
        )

    def test_folder_that_was_away_during_a_collection_keeps_nothing_until_the_same_command_ran_again(self):
        self.assertEqual(self.features().returncode, 0)
        # Nix has every link of the folder on record: sets.json, five of
        # the first feature set, two of the second, and its own two.
        links = self.links()
        self.assertEqual(len(links), 10)
        self.assertEqual(self.records(), set(links))
        away = self.folder / "moved away"
        self.roots.rename(away)
        said = self.collect()
        # Nix found no link where it had recorded one, and forgot it.
        self.assertIn("removing stale link", said)
        self.assertEqual(set(self.state().values()), {False})
        away.rename(self.roots)

        # The links are back and Nix does not know of them: what is built
        # again is collected again.
        self.assertEqual(self.links(), links)
        self.assertEqual(self.records(), set())
        self.assertEqual(self.evaluate("setsFile"), self.sets_file)
        first = self.en["stages"][0]
        self.build_without_a_link(f"{first['derivation']}^out")
        self.assertEqual(self.in_store(first["out"]), [True])
        self.collect()
        self.assertEqual(self.in_store(first["out"]), [False])

        # The same command has Nix record every link again.
        self.assertEqual(self.evaluate("setsFile"), self.sets_file)
        result = self.features()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.records(), set(links))
        self.collect()
        self.assertEqual(set(self.state().values()), {True})

    def test_folder_that_was_away_while_nix_listed_its_roots_keeps_nothing_though_every_link_is_back(self):
        # Not a collection alone does it. Whenever Nix looks at its roots
        # while the folder is not there (a volume that is not mounted), it
        # forgets the links: here in a listing, which removes nothing from
        # the store.
        self.assertEqual(self.features().returncode, 0)
        links = self.links()
        self.assertEqual(self.records(), set(links))
        away = self.folder / "moved away"
        self.roots.rename(away)

        said = self.list_roots()

        self.assertIn("removing stale link", said)
        away.rename(self.roots)
        # All is as it was, to the eye: every output is in the store, and
        # every link is in place and leads to it. Nix has none on record.
        self.assertEqual(set(self.state().values()), {True})
        self.assertEqual(self.links(), links)
        self.assertEqual(self.records(), set())
        # So the links keep nothing, and the next collection takes it all.
        self.collect()
        self.assertEqual(set(self.state().values()), {False})

        # The same command brings the records back with what it builds.
        self.assertEqual(self.evaluate("setsFile"), self.sets_file)
        result = self.features()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.records(), set(links))
        self.collect()
        self.assertEqual(set(self.state().values()), {True})

    def test_run_after_the_folder_was_away_keeps_what_it_finishes_though_it_is_killed(self):
        (self.trouble / "fail-en-2").touch()
        self.assertEqual(self.features().returncode, 1)
        (self.trouble / "fail-en-2").unlink()
        away = self.folder / "moved away"
        self.roots.rename(away)
        self.assertIn("removing stale link", self.collect())
        self.assertEqual(set(self.state().values()), {False})
        away.rename(self.roots)
        # Every link is back and leads to the place of its output, the
        # stages that are not built among them. Nix has none on record.
        self.assertEqual(self.evaluate("setsFile"), self.sets_file)
        folder = self.roots / self.en["name"]
        self.assertEqual(os.readlink(folder / "stage-1-of-3"), self.en["stages"][0]["out"])

        program = self.interrupted_in_the_second_stage(self.kill_with_its_nix)
        self.assertEqual(program.returncode, -signal.SIGKILL)
        self.wait_for_no_process()
        self.collect()

        # Nobody took a last look. The run had Nix record the link of every
        # stage before the build, although each was in place already.
        self.assertEqual(self.state(), self.FINISHED_BEFORE_THE_SECOND_STAGE)

    # The folder is away, or gets another name, while a run builds: Nix then
    # has no record of the links that the run made before the build, and
    # the last look is what has it record a link to everything that is in
    # the store, also to what was there before the run.

    KEPT = (
        " Every stage that is in the store now is kept by its link, and the same command continues after the last of "
        "them.\n"
    )

    def built_up_to_the_second_stage(self) -> dict[str, bool]:
        """A first run, in which stage 2 of the first feature set fails:
        what is in the store after it."""
        (self.trouble / "fail-en-2").touch()
        self.assertEqual(self.features().returncode, 1)
        (self.trouble / "fail-en-2").unlink()
        self.assertEqual(self.records(), set(self.links()))
        self.assertEqual(self.state(), self.FINISHED_BEFORE_THE_SECOND_STAGE)
        return self.state()

    def test_folder_that_was_away_while_nix_listed_its_roots_during_a_run_still_keeps_what_was_built_before_it(self):
        before = self.built_up_to_the_second_stage()
        for started in self.trouble.glob("started-*"):
            started.unlink()
        # The second run builds stage 2, and stage 3 fails by itself.
        self.hold("en-2")
        (self.trouble / "fail-en-3").touch()
        program = self.start()
        self.wait_for_started("en-2")
        away = self.folder / "moved away"
        self.roots.rename(away)
        self.assertIn("removing stale link", self.list_roots())
        away.rename(self.roots)
        # Every link is back in its place, and Nix has none on record.
        self.assertEqual(self.records(), set())
        self.release()
        self.assertEqual(program.wait(timeout=60), 1, self.messages())
        self.wait_for_no_process()

        self.collect()

        # The stage of this run, and everything from before it: the corpus,
        # the plan and the first stage, and the second feature set.
        self.assertEqual(self.state(), {**before, "en stage 2": True})
        self.assertIn("\nLinking the 6 outputs that are in the store once more …\n", self.messages())
        self.assertIn("\nNot every feature set is built; Nix says why above." + self.KEPT, self.messages())

    def test_folder_that_gets_another_name_during_a_run_and_keeps_it_still_keeps_what_was_built_before_the_run(self):
        before = self.built_up_to_the_second_stage()
        renamed = self.folder / "renamed"

        def rename_and_interrupt(program: subprocess.Popen) -> None:
            # Nothing looks at the roots here: the links lie under a name
            # that Nix has no record of, and stay there.
            self.roots.rename(renamed)
            program.send_signal(signal.SIGINT)

        program = self.interrupted_in_the_second_stage(rename_and_interrupt)
        self.assertEqual(program.returncode, 130, self.messages())
        self.wait_for_no_process()
        # Nix made the folder anew for the links of the last look, under the
        # name that the program was given: one to everything that is in the
        # store.
        outs = self.outputs()
        self.assertEqual(sorted(self.links().values()), sorted(outs[name] for name, there in before.items() if there))
        self.assertLessEqual(set(self.links()), self.records())

        self.collect()

        # Stage 2 was interrupted. What the first run built is all there.
        self.assertEqual(self.state(), before)
        self.assertIn("\nLinking the 5 outputs that are in the store once more …\n", self.messages())
        self.assertTrue(self.messages().endswith(FeaturesProgramTests.INTERRUPTED), self.messages())
        self.assertTrue(FeaturesProgramTests.INTERRUPTED.endswith(self.KEPT))

    # ── The ground these tests stand on ──────────────────────────────────────

    def test_stage_that_is_held_is_among_the_processes_of_the_test(self):
        # What ends a test waits until none of its processes is left. A
        # stage that it could not find would be left behind when its folder
        # is removed.
        self.hold("en-1")
        program = self.start()
        self.wait_for_started("en-1")
        said = self.trouble / "started-en-1"
        self.wait_for("the stage to say the number of its process", lambda: said.read_text().strip())

        self.assertIn(said.read_text().strip(), self.processes())
        self.release()
        self.assertEqual(program.wait(timeout=60), 0, self.messages())

    def test_pgrep_that_gives_no_answer_is_a_failure_and_not_taken_for_no_process(self):
        # pgrep ends with 1 where it finds nothing, and with 2 or 3 where it
        # could not look: that is no answer, and what ends a test would
        # remove the folder of processes that still run.
        tools = self.folder / "a pgrep that cannot look"
        tools.mkdir()
        (tools / "pgrep").write_text('#!/bin/sh\necho "pgrep: Cannot compile regular expression" >&2\nexit 2\n')
        (tools / "pgrep").chmod(0o755)

        with mock.patch.dict(os.environ, PATH=path_led_by(self, tools)):
            with self.assertRaises(AssertionError) as refused:
                self.processes()

        self.assertIn("pgrep: Cannot compile regular expression", str(refused.exception))
        # The pgrep of the machine answers.
        self.processes()

    # The settings that surroundings() pins.
    PINNED = (
        "store", "substitute", "substituters", "builders", "build-hook", "sandbox", "max-jobs", "min-free",
        "max-free", "keep-outputs", "keep-derivations", "post-build-hook", "secret-key-files",
    )

    def settings(self, environment: dict[str, str]) -> dict:
        """What a Nix that is started in this environment has as its settings."""
        shown = subprocess.run(
            [NIX, "config", "show", "--json"], env=environment, capture_output=True, encoding="utf-8", check=True
        )
        return {name: setting["value"] for name, setting in json.loads(shown.stdout).items()}

    def test_settings_that_the_tests_depend_on_hold_where_a_nix_conf_is_read(self):
        # A nix.conf that sets each of them to something else, and one
        # setting that no test depends on.
        read = self.folder / "a nix.conf that is read"
        read.mkdir()
        (read / "nix.conf").write_text(
            f"store = {self.own_store('elsewhere')}\n"
            "substitute = true\nsubstituters = https://somewhere.invalid\nbuilders = ssh://somewhere\n"
            "build-hook = /somewhere/hook\nsandbox = true\n"
            "max-jobs = 1\nmin-free = 5\nmax-free = 7\nkeep-outputs = true\nkeep-derivations = false\n"
            "post-build-hook = /somewhere/hook\nsecret-key-files = /somewhere/key\nconnect-timeout = 4711\n"
        )
        of_a_test = self.settings(self.environment)
        without_the_pins = self.settings(
            dict(self.environment, NIX_CONF_DIR=str(read), NIX_CONFIG="extra-experimental-features = nix-command")
        )
        for name in self.PINNED:
            self.assertNotEqual(without_the_pins[name], of_a_test[name], name)

        with_it = self.settings(dict(self.environment, NIX_CONF_DIR=str(read)))

        # The file is read, and decides none of them.
        self.assertEqual(with_it["connect-timeout"], 4711)
        self.assertEqual({name: with_it[name] for name in self.PINNED}, {name: of_a_test[name] for name in self.PINNED})

    def test_no_nix_conf_of_the_machine_or_of_the_user_reaches_the_nix_of_a_test(self):
        machine = self.folder / "nix.conf of the machine"
        machine.mkdir()
        (machine / "nix.conf").write_text("connect-timeout = 4711\n")
        user = self.folder / "nix.conf of the user"
        user.write_text("download-attempts = 4711\n")
        changed = ("connect-timeout", "download-attempts", "stalled-download-timeout")
        with mock.patch.dict(
            os.environ,
            NIX_CONF_DIR=str(machine), NIX_USER_CONF_FILES=str(user),
            NIX_CONFIG="extra-experimental-features = nix-command\nstalled-download-timeout = 4711",
        ):
            # Each of the three reaches a Nix that is started as the test
            # run was.
            as_the_run = self.settings(dict(os.environ))
            self.assertEqual([as_the_run[name] for name in changed], [4711] * 3)

            of_a_test = self.settings(self.surroundings())

        self.assertNotIn(4711, [of_a_test[name] for name in changed])

    def test_nix_of_a_test_looks_into_no_binary_cache_and_leaves_nothing_below_home(self):
        # `nix log` is the one command of these tests that looks into the
        # binary caches, where any is named. The HOME of this test is a
        # folder of its own, in which the file about them would lie.
        one = self.use("importedSets")
        home = self.folder / "home"
        home.mkdir()
        self.environment["HOME"] = str(home)
        self.assertEqual(self.features().returncode, 1)

        log = self.in_own_store(NIX, "log", one["corpus"]["derivation"])

        self.assertEqual(log.stdout, f"{self.SAID_BY_THE_BUILDER}\n")
        self.assertEqual(sorted(str(path.relative_to(home)) for path in home.rglob("*")), [])


class FeaturesThroughADaemonTests(FeaturesWithNixTests):
    """The same runs with a daemon between the program's Nix and the store.

    That is how Nix is installed for several users, and on macOS always:
    the Nix that the program starts writes a link itself, and asks the
    daemon to record it and to build. The daemon here is the test's own,
    for the store in the temporary folder, and runs as the user of the
    tests. What a test itself asks of Nix still goes to that store directly,
    every collection among it.
    """

    # How long a daemon is waited for, in seconds.
    DAEMON_COMES_UP_WITHIN = 60

    def remote(self) -> str:
        # A socket's name fits into 104 bytes on macOS. Nix binds and
        # reaches one with a longer name all the same (from the folder it
        # lies in), so the length of the temporary folder's name is no
        # reason to skip.
        socket = self.folder / "daemon"
        said = self.folder / "daemon-messages"
        with said.open("w") as messages, signals_wait():
            daemon = subprocess.Popen(
                [NIX, "daemon", "--store", self.address],
                env=dict(self.environment, NIX_DAEMON_SOCKET_PATH=str(socket)),
                stdin=subprocess.DEVNULL, stdout=messages, stderr=messages, start_new_session=True,
            )
            # Stopped by its number, after everything that speaks to it has
            # ended: wait_for_no_process() is registered later, and so runs
            # earlier.
            self.addCleanup(self.stop, daemon)
        self.daemon = daemon
        self.spared.append(str(daemon.pid))
        store = urllib.parse.quote(f"{self.folder}/s/store", safe="/")
        address = f"unix://{urllib.parse.quote(str(socket), safe='/')}?store={store}"
        # The daemon is up when it does what it is there for: a Nix that
        # speaks to it writes a file into the store of this test. A daemon
        # that has ended, or that does not do this within a minute, is a
        # failure that says what both of them said, and no reason to skip.
        deadline = time.monotonic() + self.DAEMON_COMES_UP_WITHIN
        while True:
            try:
                asked = subprocess.run(
                    [NIX, "eval", "--raw", "--expr", 'builtins.toFile "probe-of-the-daemon" ""', "--store", address],
                    env=self.environment, capture_output=True, encoding="utf-8", errors="replace", check=False,
                    timeout=max(deadline - time.monotonic(), 1),
                )
                answer = asked.stderr if asked.returncode else ""
            except subprocess.TimeoutExpired as waited:
                asked, answer = None, f"no answer: {waited}"
            if asked is not None and asked.returncode == 0:
                break
            if daemon.poll() is not None or time.monotonic() > deadline:
                self.fail(
                    "nix daemon does not serve the store in the temporary folder "
                    f"{self.folder} ({'it ended with ' + str(daemon.poll()) if daemon.poll() is not None else 'it runs'}).\n"
                    f"What the daemon said:\n{said.read_text(encoding='utf-8', errors='replace')}\n"
                    f"What the Nix said that asked it:\n{answer}"
                )
            time.sleep(0.05)
        # It serves the store of this test, and no other.
        self.assertEqual(os.path.dirname(asked.stdout), f"{self.folder}/s/store")
        self.assertTrue(os.path.isfile(asked.stdout), asked.stdout)
        return address

    def stop(self, daemon: subprocess.Popen) -> None:
        if daemon.poll() is None:
            daemon.terminate()
        try:
            daemon.wait(timeout=30)
        except subprocess.TimeoutExpired:
            daemon.kill()
            daemon.wait()

    def test_stages_are_built_by_the_daemon(self):
        # Without this, every test of this class could pass with the daemon
        # idle beside it.
        self.assertTrue(self.environment["NIX_REMOTE"].startswith("unix://"))
        self.hold("en-1")
        program = self.start()
        self.wait_for_started("en-1")
        # The daemon serves each Nix that speaks to it in a process of its
        # own: here, the one that builds.
        serving = subprocess.run(
            ["pgrep", "-P", str(self.daemon.pid)], capture_output=True, encoding="utf-8", check=False
        ).stdout.split()
        self.release()

        self.assertEqual(program.wait(timeout=60), 0, self.messages())
        self.assertTrue(serving)


# ── A run of these tests, in surroundings that a test makes ─────────────────

# One test of a class of this file, in a Python of its own. It starts what a
# test of that class starts, writes the numbers of those processes into a
# file, with whether this Python has a stdout, and then waits to be ended
# ("in the test"), or it goes on into its cleanups ("in a cleanup"). The
# first of them waits to be cut short by a signal, and when it is done over
# at the end of the run, it waits for a second one. The second cleanup fails,
# "with the terminal closed" where nothing takes what it says. "at the first
# step of the end" waits in the test as well, and once more where Python
# calls the function that ends what is left, before the first step of that
# function: for a signal that is sent before the file "signalled" is written.
# What the signals are to Python after that function is in the file
# "when-python-ends".
HELD = r'''
import atexit, importlib.util, json, os, signal, sys, time, unittest

FILE, CLASS, REPORT, WHERE = sys.argv[1:5]
spec = importlib.util.spec_from_file_location("tests_of_the_features_program", FILE)
tests = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = tests
spec.loader.exec_module(tests)


def mark(name, said=""):
    with open(f"{REPORT}.{name}", "w") as stream:
        stream.write(said)


def when_python_ends():
    def named(handler):
        if handler is signal.SIG_IGN:
            return "ignored"
        return "default" if handler is signal.SIG_DFL else handler.__name__
    signals = [named(signal.getsignal(number)) for number in (signal.SIGHUP, signal.SIGINT, signal.SIGTERM)]
    mark("when-python-ends", json.dumps({"signals": signals, "the end is at work": tests.AT_THE_END["at work"]}))


# What is registered first runs last: after everything of the tests.
atexit.register(when_python_ends)


def at_the_first_step(frame, event, _argument):
    """As a profile function, Python calls this where it calls a function,
    before the first step of that function."""
    if event == "call" and frame.f_code is tests.end_what_is_left.__code__:
        sys.setprofile(None)
        mark("at-the-first-step")
        deadline = time.monotonic() + 60
        while not os.path.exists(REPORT + ".signalled") and time.monotonic() < deadline:
            time.sleep(0.01)
        # The signal was sent before that file was written, and Python
        # handles it in its next step at the latest.
        time.sleep(0.01)


def close_the_terminal():
    """What this Python writes to stderr from here on is refused, as a
    terminal that was closed refuses it."""
    reading, writing = os.pipe()
    os.close(reading)
    os.dup2(writing, 2)
    os.close(writing)


class Held(getattr(tests, CLASS)):
    def test_held(self):
        if hasattr(self, "trouble"):
            # With Nix: the program, its Nix, a stage that is held, and the
            # daemon where there is one.
            self.hold("en-2")
            program = self.start()
            self.wait_for_started("en-2")
            started = [program.pid, *self.processes(), *self.spared]
        else:
            program = self.start(STAND_IN_WAITS="en-2")
            self.wait_until("waiting", program)
            started = [program.pid, *self.stand_ins()]
        if WHERE.startswith("in a cleanup"):
            self.addCleanup(self.fails)
            self.addCleanup(self.is_cut_short)
        if WHERE == "at the first step of the end":
            # Registered after everything of the tests, so it is set just
            # before they end what is left.
            atexit.register(sys.setprofile, at_the_first_step)
        # "own" are the children of this Python among them: the program, and
        # the daemon where there is one.
        own = [program.pid, *getattr(self, "spared", [])]
        said = {
            "started": sorted({int(pid) for pid in started}), "own": [int(pid) for pid in own],
            "has a stdout": sys.stdout is not None,
        }
        with open(REPORT + ".new", "w") as stream:
            json.dump(said, stream)
        os.replace(REPORT + ".new", REPORT)
        if not WHERE.startswith("in a cleanup"):
            deadline = time.monotonic() + 120
            while time.monotonic() < deadline:
                time.sleep(0.01)
            self.fail("nobody ended this run")

    def is_cut_short(self):
        mark("in-a-cleanup")
        while not tests.ENDED_BY:
            time.sleep(0.01)
        mark("at-the-end")
        while len(tests.ENDED_BY) < 2:
            time.sleep(0.01)
        mark("done-over")
        if WHERE == "in a cleanup, with the terminal closed":
            close_the_terminal()

    def fails(self):
        raise RuntimeError("this cleanup fails")


result = unittest.TextTestRunner().run(unittest.TestSuite([Held("test_held")]))
sys.exit(0 if result.wasSuccessful() else 1)
'''

# What SIGHUP, SIGINT and SIGTERM are to a Python that reads this file and
# runs one test that has something to end: at its start, with the tests
# read, after a start that failed and left it nothing to end, inside the
# test, and after it. Its three words say what the caller of that Python has
# made of each of them: "ignored", a handler "of_the_caller", or nothing.
SIGNALS_AROUND_A_TEST = r'''
import importlib.util, json, os, signal, subprocess, sys, threading, unittest

NUMBERS = (signal.SIGHUP, signal.SIGINT, signal.SIGTERM)


def of_the_caller(number, frame):
    pass


def now():
    def named(handler):
        if handler is signal.SIG_IGN:
            return "ignored"
        return "default" if handler is signal.SIG_DFL else handler.__name__
    return [named(signal.getsignal(number)) for number in NUMBERS]


for number, made in zip(NUMBERS, sys.argv[2:5]):
    if made in ("ignored", "of_the_caller"):
        signal.signal(number, signal.SIG_IGN if made == "ignored" else of_the_caller)
seen = {"at the start": now()}
spec = importlib.util.spec_from_file_location("tests_of_the_features_program", sys.argv[1])
tests = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = tests
spec.loader.exec_module(tests)
seen["with the tests read"] = now()


class One(tests.EndsWhatItStarted):
    def test_one(self):
        with self.assertRaises(FileNotFoundError), tests.signals_wait():
            subprocess.Popen([os.path.join(os.sep, "no", "such", "command")])
        seen["after a start that failed"] = now()
        self.addCleanup(lambda: None)
        seen["in a test"] = now()


def run():
    with open(os.devnull, "w") as nowhere:
        result = unittest.TextTestRunner(stream=nowhere).run(unittest.TestSuite([One("test_one")]))
    seen["passed"] = result.wasSuccessful()


if sys.argv[5:] == ["in another thread"]:
    thread = threading.Thread(target=run)
    thread.start()
    thread.join()
else:
    run()
seen["after it"] = now()
print(json.dumps(seen))
'''

# One test through a daemon, in a class that waits two seconds for its daemon
# where the tests wait a minute.
IMPATIENT = r'''
import importlib.util, sys, unittest

spec = importlib.util.spec_from_file_location("tests_of_the_features_program", sys.argv[1])
tests = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = tests
spec.loader.exec_module(tests)


class Impatient(tests.FeaturesThroughADaemonTests):
    DAEMON_COMES_UP_WITHIN = 2


result = unittest.TextTestRunner().run(unittest.TestSuite([Impatient("test_stages_are_built_by_the_daemon")]))
sys.exit(0 if result.wasSuccessful() else 1)
'''

# One test in a Python of its own, which starts a process as the tests of
# this file do. The process writes its number into a file and waits before
# it becomes its command, and Python waits for that inside the start: until
# the file "signalled" is written. "behind the folder" has a temporary
# folder to remove by then, as the tests of this file have; "as its first
# cleanup" has registered nothing.
BEING_STARTED = r'''
import importlib.util, os, subprocess, sys, tempfile, time, unittest

FILE, REPORT, WHERE = sys.argv[1:4]
spec = importlib.util.spec_from_file_location("tests_of_the_features_program", FILE)
tests = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = tests
spec.loader.exec_module(tests)


def wait_before_the_command():
    with open(REPORT + ".new", "w") as stream:
        stream.write(str(os.getpid()))
    os.replace(REPORT + ".new", REPORT)
    deadline = time.monotonic() + 60
    while not os.path.exists(REPORT + ".signalled") and time.monotonic() < deadline:
        time.sleep(0.01)


class One(tests.EndsWhatItStarted):
    def test_one(self):
        if WHERE == "behind the folder":
            folder = tempfile.TemporaryDirectory()
            self.addCleanup(folder.cleanup)
        with tests.signals_wait():
            # It names the report, so the test that started this run can
            # tell it from a process of somebody else.
            started = subprocess.Popen(
                [sys.executable, "-c", "import time; time.sleep(600)", REPORT], preexec_fn=wait_before_the_command
            )
            self.addCleanup(started.wait)
            self.addCleanup(started.kill)
        self.fail("the signal that waited was forgotten")


result = unittest.TextTestRunner().run(unittest.TestSuite([One("test_one")]))
sys.exit(0 if result.wasSuccessful() else 1)
'''

FILE = str(Path(__file__).resolve())


def is_there(pid: int) -> bool:
    """Whether a process with this number runs, as one of this user. One
    that has ended and only waits to be collected does not."""
    # The user and the state of the process, or nothing where there is none.
    answer = subprocess.run(
        ["ps", "-o", "uid=,stat=", "-p", str(pid)], capture_output=True, encoding="ascii", errors="replace", check=False
    ).stdout.split()
    return len(answer) == 2 and answer[0] == str(os.getuid()) and not answer[1].startswith("Z")


class RunsOfItsOwn(EndsWhatItStarted):
    """What the tests about a test run share, and no test: runs of tests of
    this file, each in a Python and in a temporary folder of its own."""

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name).resolve()
        self.runs = 0

    def start_run(
        self, *words: str, tmp: Path | None = None, without_stdout: bool = False, **environment: str
    ) -> subprocess.Popen:
        """Python with these words, in a session of its own and with the
        default for every signal. `tmp` is its temporary folder (run.tmp),
        which has a blank in its name unless one is given: a daemon then
        names its store otherwise than the folder is written. What the run
        says goes into a file (said()). `without_stdout` starts it with
        that stream closed, as `>&-` does: its Python has no sys.stdout, and
        what it says on stderr goes into the file all the same."""

        def prepare() -> None:
            default_signals()
            if without_stdout:
                os.close(1)

        self.runs += 1
        tmp = tmp or self.folder / f"tmp {self.runs}"
        tmp.mkdir(parents=True)
        with (self.folder / f"said-{self.runs}").open("wb") as said, signals_wait():
            run = subprocess.Popen(
                [sys.executable, "-B", *words], env={**os.environ, "TMPDIR": str(tmp), **environment},
                stdin=subprocess.DEVNULL, stdout=said, stderr=subprocess.STDOUT, start_new_session=True,
                preexec_fn=prepare,
            )
            self.addCleanup(self.end_run, run)
        run.tmp, run.words = tmp, Path(said.name)
        return run

    def end_run(self, run: subprocess.Popen) -> None:
        """A run that is still there is ended with SIGTERM, on which it ends
        what it started."""
        if run.poll() is None:
            run.terminate()
        try:
            run.wait(timeout=180)
        except subprocess.TimeoutExpired:
            run.kill()
            run.wait()

    def path_with(self, nix: str) -> str:
        """A PATH whose `nix` is this text for /bin/sh. The text names no
        folder: what it needs to know of this test is in its environment."""
        tools = self.folder / "tools"
        tools.mkdir()
        (tools / "nix").write_text("#!/bin/sh\n" + nix)
        (tools / "nix").chmod(0o755)
        return path_led_by(self, tools)

    def said(self, run: subprocess.Popen) -> str:
        return run.words.read_text(encoding="utf-8", errors="replace")

    def finished(self, run: subprocess.Popen) -> tuple[int, str, str]:
        """The status of a run, its last line (the result line of a test
        run), and everything it said."""
        status = run.wait(timeout=300)
        return status, (self.said(run).strip().splitlines() or [""])[-1], self.said(run)

    def wait_for(self, what: str, there, run: subprocess.Popen) -> None:
        deadline = time.monotonic() + 120
        while not there():
            if run.poll() is not None or time.monotonic() > deadline:
                self.fail(f"waited for {what}; the run {run.poll()=} said:\n{self.said(run)}")
            time.sleep(0.01)

    # A locale that does not write UTF-8. macOS has it.
    LEGACY_LOCALE = "ja_JP.eucJP"

    def in_a_legacy_locale(self, *tests: str) -> subprocess.Popen:
        """A run of tests of this file in LEGACY_LOCALE, in a Python that
        follows its locale whatever PYTHONUTF8 says, and in a temporary
        folder whose name is no text in that locale: every store path of
        the run holds it. The caller of the run has a PYTHONIOENCODING as
        well, one that cannot write that name."""
        encoding = subprocess.run(
            [sys.executable, "-X", "utf8=0", "-c", "import locale; print(locale.getpreferredencoding(False))"],
            env=dict(os.environ, LC_ALL=self.LEGACY_LOCALE), capture_output=True, encoding="ascii", check=True,
        ).stdout.strip()
        # Without this the run would show nothing: in a locale that this
        # machine does not have, Python reads and writes as in the C locale.
        self.assertNotEqual(codecs.lookup(encoding).name, "utf-8", f"{self.LEGACY_LOCALE} is read as {encoding}")
        tmp = self.folder / "日本 é"
        with self.assertRaises(UnicodeDecodeError):
            os.fsencode(tmp.name).decode(encoding)
        with self.assertRaises(UnicodeEncodeError):
            tmp.name.encode("latin-1")
        return self.start_run(
            "-X", "utf8=0", FILE, *tests, tmp=tmp, LC_ALL=self.LEGACY_LOCALE, PYTHONIOENCODING="latin-1"
        )

    def held(
        self, tests: str, where: str = "in the test", without_stdout: bool = False
    ) -> tuple[subprocess.Popen, list[int]]:
        """Start HELD for a class of this file; the run, and the numbers of
        the processes that its test started."""
        report = self.folder / f"report-{self.runs + 1}"
        # Registered before the run is, so it comes after the end of the run.
        own: list[int] = []
        self.addCleanup(self.end_what_a_run_left, own)
        run = self.start_run("-c", HELD, FILE, tests, str(report), where, without_stdout=without_stdout)
        run.report = report
        self.wait_for("the run to say what it started", report.exists, run)
        said = json.loads(report.read_text())
        own.extend(said["own"])
        return run, said["started"]

    def of_this_test(self) -> list[int]:
        """The numbers of the processes that name the folder of this test."""
        return [int(pid) for pid in naming(self, self.folder)]

    def end_what_a_run_left(self, own: list[int]) -> None:
        """Where a run that was ended left its program or its daemon behind,
        which is what these tests are there to notice, nobody else ends
        them. They are the children of a child of this test, and are ended
        here: the program ends its Nix, and that Nix its stage.

        A number alone is not signalled. When its process has ended, the
        number can go on to a process of somebody else, so only what also
        names the folder of this test on its command line is ended.
        """
        for pid in own:
            if pid in self.of_this_test():
                os.kill(pid, signal.SIGTERM)
        deadline = time.monotonic() + 30
        while set(own) & set(self.of_this_test()) and time.monotonic() < deadline:
            time.sleep(0.01)

    def assert_nothing_is_left(self, run: subprocess.Popen, started: list[int], status: int) -> None:
        """The run has ended with this status, and when it had ended none of
        its processes was there, and nothing in its temporary folder."""
        self.assertEqual(run.wait(timeout=180), status, self.said(run))
        self.assertEqual([pid for pid in started if is_there(pid)], [], self.said(run))
        self.assertEqual(os.listdir(run.tmp), [], self.said(run))


class TestRunTests(RunsOfItsOwn):
    """What a run of these tests does in surroundings that it did not
    choose: with the stand-in for Nix."""

    def test_run_that_a_signal_ends_leaves_no_program_and_no_stand_in(self):
        # Ctrl-C ends Python by the signal itself, once it has ended what
        # was left. The other two end it with the status of the signal.
        for number, status in ((signal.SIGINT, -signal.SIGINT), (signal.SIGHUP, 129), (signal.SIGTERM, 143)):
            with self.subTest(signal=number.name):
                run, started = self.held("FeaturesProgramTests")
                # The program, and the stand-in that builds for it.
                self.assertEqual(len(started), 2, started)
                self.assertEqual([pid for pid in started if not is_there(pid)], [])

                run.send_signal(number)

                self.assert_nothing_is_left(run, started, status)
                self.assertNotIn("A cleanup of the tests failed", self.said(run))
                self.assertNotIn("nobody ended this run", self.said(run))
                if number == signal.SIGINT:
                    # Python went on to its own end from there, with the
                    # three signals as it had them before the tests.
                    self.assertEqual(
                        json.loads(Path(f"{run.report}.when-python-ends").read_text()),
                        {"signals": ["default", "default_int_handler", "default"], "the end is at work": False},
                    )

    def test_run_that_was_started_without_a_stdout_ends_with_the_status_of_the_signal_all_the_same(self):
        # `>&-` starts a run with stdout closed, and its Python has no
        # sys.stdout. Before a run ends with the status of a signal it
        # writes out what it has said, and here one of the two streams is
        # not there to be written out.
        for number, status in ((signal.SIGHUP, 129), (signal.SIGTERM, 143)):
            with self.subTest(signal=number.name):
                run, started = self.held("FeaturesProgramTests", without_stdout=True)
                self.assertIs(json.loads(run.report.read_text())["has a stdout"], False)

                run.send_signal(number)

                self.assert_nothing_is_left(run, started, status)
                self.assertNotIn("Exception ignored in atexit callback", self.said(run))

    def test_signal_at_the_first_step_of_the_end_of_the_run_keeps_nothing_from_being_ended(self):
        # A second Ctrl-C, the second hangup of a terminal that is closed
        # (the system sends one, and the shell another), and a hangup behind
        # SIGTERM: each arrives where Python calls the function that ends
        # what is left, before the first step of that function. The run
        # waits there, to be sure of it. A signal that raised at this point
        # would have Python leave out all of that function.
        for first, second, status in (
            (signal.SIGINT, signal.SIGINT, -signal.SIGINT),
            (signal.SIGHUP, signal.SIGHUP, 129),
            (signal.SIGTERM, signal.SIGHUP, 143),
        ):
            with self.subTest(first=first.name, second=second.name):
                run, started = self.held("FeaturesProgramTests", "at the first step of the end")
                run.send_signal(first)
                self.wait_for("the run to come to its end", Path(f"{run.report}.at-the-first-step").exists, run)
                self.assertEqual([pid for pid in started if not is_there(pid)], [])

                run.send_signal(second)
                Path(f"{run.report}.signalled").touch()

                self.assert_nothing_is_left(run, started, status)
                self.assertNotIn("Exception ignored in atexit callback", self.said(run))

    def test_signal_that_arrives_while_a_process_is_started_finds_the_process_with_its_cleanup(self):
        # Python waits inside the start, because the process waits before it
        # becomes its command. A signal that was handled there would leave
        # that process behind: Python ends nothing that it was about to
        # start, and no list would know of it.
        for where, number, status in (
            ("behind the folder", signal.SIGINT, -signal.SIGINT),
            ("behind the folder", signal.SIGTERM, 143),
            ("as its first cleanup", signal.SIGHUP, 129),
        ):
            with self.subTest(where=where, signal=number.name):
                report = self.folder / f"report-{self.runs + 1}"
                # Registered before the run is, so it comes after its end.
                own: list[int] = []
                self.addCleanup(self.end_what_a_run_left, own)
                run = self.start_run("-c", BEING_STARTED, FILE, str(report), where)
                self.wait_for("the run to start its process", report.exists, run)
                own.append(int(report.read_text()))
                self.assertTrue(is_there(own[0]))

                run.send_signal(number)
                Path(f"{report}.signalled").touch()

                self.assert_nothing_is_left(run, own, status)
                self.assertNotIn("the signal that waited was forgotten", self.said(run))

    def test_every_process_that_a_test_starts_with_popen_is_started_where_the_signals_wait(self):
        # subprocess.run() ends the command that it started when it is cut
        # short. What is started with Popen is ended by its cleanup alone,
        # so in every place of this file the start and the registration of
        # the cleanup are inside signals_wait().
        tree = ast.parse(Path(FILE).read_text(encoding="utf-8"))

        def calls(name: str, within: ast.AST) -> list[ast.Call]:
            return [node for node in ast.walk(within) if isinstance(node, ast.Call) and ast.unparse(node.func) == name]

        blocks = [
            node for node in ast.walk(tree)
            if isinstance(node, ast.With) and any(ast.unparse(item.context_expr) == "signals_wait()" for item in node.items)
        ]
        inside = {node for block in blocks for node in ast.walk(block)}
        starts = calls("subprocess.Popen", tree)

        self.assertTrue(starts)
        self.assertEqual([node.lineno for node in starts if node not in inside], [])
        self.assertEqual([block.lineno for block in blocks if not calls("self.addCleanup", block)], [])

    def test_run_that_is_killed_leaves_what_it_started_and_its_test_ends_that_and_nothing_else(self):
        # Nothing can be done in a run that is killed. What it leaves is
        # ended by the test that started the run. That test is given
        # numbers, and ends what also names its folder: here a process of
        # this test that does not is among the numbers, and is left alone.
        with signals_wait():
            bystander = subprocess.Popen(["/bin/sleep", "600"])
            self.addCleanup(bystander.wait)
            self.addCleanup(bystander.kill)
        run, started = self.held("FeaturesProgramTests")
        run.kill()
        run.wait()
        self.assertEqual([pid for pid in started if not is_there(pid)], [])

        self.end_what_a_run_left([*json.loads(run.report.read_text())["own"], bystander.pid])

        self.assertEqual([pid for pid in started if is_there(pid)], [])
        self.assertIsNone(bystander.poll())

    def test_temporary_folder_with_a_colon_in_its_name_is_a_failure_and_starts_no_nix_of_the_machine(self):
        # PATH cannot name the folder of the stand-ins below such a name.
        # The nix that is first on the PATH of this run stands for the Nix
        # of the machine, and writes down that it was started.
        started = self.folder / "started"
        run = self.start_run(
            FILE,
            "FeaturesProgramTests.test_every_link_is_in_place_before_the_build_and_leads_to_where_its_output_will_lie",
            tmp=self.folder / "a:b", PATH=self.path_with('echo "$*" >> "$STARTED"\nexit 1\n'), STARTED=str(started),
        )

        status, result, said = self.finished(run)
        self.assertEqual((status, result), (1, "FAILED (failures=1)"), said)
        self.assertIn("AssertionError: The temporary folder has a colon (:) in its name: ", said)
        self.assertIn("\nPATH cannot name a folder below it, so a test would start the Nix of the machine ", said)
        self.assertFalse(started.exists(), said)

    def test_cleanup_that_a_signal_cuts_short_is_done_over_and_no_second_signal_cuts_it_short_again(self):
        run, started = self.held("FeaturesProgramTests", "in a cleanup")
        self.wait_for("the run to be in its cleanup", Path(f"{run.report}.in-a-cleanup").exists, run)
        run.send_signal(signal.SIGTERM)
        self.wait_for("the cleanup to be done over", Path(f"{run.report}.at-the-end").exists, run)

        # A second Ctrl-C, and a hangup: the cleanup waits for the hangup.
        run.send_signal(signal.SIGINT)
        run.send_signal(signal.SIGHUP)

        # The first signal is the one that ended the run. The cleanup that
        # fails is said, and kept none of the others from running.
        self.assert_nothing_is_left(run, started, 143)
        self.assertTrue(Path(f"{run.report}.done-over").exists(), self.said(run))
        self.assertIn("A cleanup of the tests failed when the run was ended: <bound method Held.fails of ", self.said(run))
        self.assertIn(">: RuntimeError('this cleanup fails')\n", self.said(run))

    def test_cleanup_that_fails_where_the_terminal_is_closed_keeps_none_of_the_others_from_running(self):
        # After a hangup nothing takes what the run says. The cleanup that
        # fails cannot say so, and the program is ended all the same.
        run, started = self.held("FeaturesProgramTests", "in a cleanup, with the terminal closed")
        self.wait_for("the run to be in its cleanup", Path(f"{run.report}.in-a-cleanup").exists, run)
        run.send_signal(signal.SIGHUP)
        self.wait_for("the cleanup to be done over", Path(f"{run.report}.at-the-end").exists, run)
        run.send_signal(signal.SIGHUP)

        self.assert_nothing_is_left(run, started, 129)
        self.assertTrue(Path(f"{run.report}.done-over").exists(), self.said(run))
        self.assertNotIn("this cleanup fails", self.said(run))

    def test_signals_of_a_runner_are_taken_while_a_test_has_something_to_end_and_no_longer(self):
        # What Python makes of the three by itself, in the order SIGHUP,
        # Ctrl-C, SIGTERM.
        python = ["default", "default_int_handler", "default"]
        taken = "on_the_end_of_the_run"
        for caller, in_a_test in (
            (python, [taken, taken, taken]),
            # Behind nohup, as a background job of a script, and below
            # something that ignores SIGTERM: what the caller ignores stays
            # ignored.
            (["ignored", "default_int_handler", "default"], ["ignored", taken, taken]),
            (["default", "ignored", "default"], [taken, "ignored", taken]),
            (["default", "default_int_handler", "ignored"], [taken, taken, "ignored"]),
            # A runner that has handlers of its own keeps them.
            (["of_the_caller", "default_int_handler", "default"], ["of_the_caller", taken, taken]),
            (["default", "of_the_caller", "default"], [taken, "of_the_caller", taken]),
            (["default", "default_int_handler", "of_the_caller"], [taken, taken, "of_the_caller"]),
            # Python lets its main thread alone take a signal. A test that
            # a runner runs in another thread takes none, and fails at
            # nothing.
            ([*python, "in another thread"], python),
        ):
            with self.subTest(caller=caller):
                done = subprocess.run(
                    [sys.executable, "-B", "-c", SIGNALS_AROUND_A_TEST, FILE, *caller],
                    capture_output=True, encoding="utf-8", check=True, preexec_fn=default_signals,
                )
                caller = caller[:3]

                self.assertEqual(
                    json.loads(done.stdout),
                    {
                        "at the start": caller, "with the tests read": caller, "after a start that failed": caller,
                        "in a test": in_a_test, "after it": caller, "passed": True,
                    },
                )

    def test_locale_of_the_test_run_does_not_decide_what_the_tests_read(self):
        # One test that reads the dashes and dots of the program's messages,
        # one that reads the text of the program, one that reads the list
        # of the stand-in (every test writes it), and the one in which the
        # stand-in writes store paths in a locale that cannot write them.
        run = self.in_a_legacy_locale(
            "FeaturesProgramTests.test_every_link_is_in_place_before_the_build_and_leads_to_where_its_output_will_lie",
            "FeaturesProgramTests.test_two_steps_of_a_link_are_a_new_link_and_a_rename_and_nothing_is_removed",
            "FeaturesProgramTests.test_set_that_fails_does_not_stop_the_other_and_the_status_is_1",
            "FeaturesProgramTests.test_locale_that_cannot_write_the_dashes_and_dots_gets_them_as_escapes_and_nothing_fails",
        )

        status, result, said = self.finished(run)
        self.assertEqual((status, result), (0, "OK"), said)
        self.assertIn("Ran 4 tests in ", said)


@unittest.skipIf(NIX is None, "needs nix on PATH")
class TestRunWithNixTests(RunsOfItsOwn):
    """The same with Nix itself."""

    ONE_TEST = "FeatureSetsFileTests.test_corpus_that_is_listed_twice_is_one_feature_set"
    THROUGH_A_DAEMON = "FeaturesThroughADaemonTests.test_stage_that_is_held_is_among_the_processes_of_the_test"

    def test_nix_that_cannot_write_a_store_is_a_failure_and_no_skip(self):
        run = self.start_run(
            FILE, self.ONE_TEST, PATH=self.path_with("echo 'error: this nix writes no store' >&2\nexit 1\n")
        )

        status, result, said = self.finished(run)
        self.assertEqual((status, result), (1, "FAILED (failures=1)"), said)
        self.assertIn("AssertionError: nix cannot write a store in the temporary folder ", said)
        self.assertIn("error: this nix writes no store\n", said)
        self.assertNotIn("skipped", said)

    def test_daemon_that_does_not_come_up_is_a_failure_and_no_skip(self):
        # A daemon that makes its socket and then ends: the socket is there,
        # and nothing serves the store.
        nix = (
            'if [ "$1" = daemon ]; then\n'
            '  "$PYTHON" -I -c "$LEAVE_A_SOCKET"\n'
            '  echo "error: this daemon does not start" >&2\n'
            "  exit 1\n"
            "fi\n"
            'exec "$REAL_NIX" "$@"\n'
        )
        leave_a_socket = (
            "import os, socket\n"
            "folder, name = os.path.split(os.environ['NIX_DAEMON_SOCKET_PATH'])\n"
            "os.chdir(folder)\n"
            "socket.socket(socket.AF_UNIX).bind(name)\n"
        )
        run = self.start_run(
            FILE, self.THROUGH_A_DAEMON,
            PATH=self.path_with(nix), REAL_NIX=NIX, PYTHON=sys.executable, LEAVE_A_SOCKET=leave_a_socket,
        )

        status, result, said = self.finished(run)
        self.assertEqual((status, result), (1, "FAILED (failures=1)"), said)
        self.assertIn("AssertionError: nix daemon does not serve the store in the temporary folder ", said)
        self.assertIn(" (it ended with 1).\nWhat the daemon said:\nerror: this daemon does not start\n", said)
        self.assertIn("\nWhat the Nix said that asked it:\n", said)
        # The socket was there, and nobody behind it.
        self.assertIn("Connection refused", said)
        self.assertNotIn("skipped", said)

    def test_daemon_that_runs_and_never_answers_is_waited_for_no_longer_than_the_tests_say(self):
        # A daemon that takes every call on its socket and says nothing.
        # The Nix that asks it would wait for ever.
        nix = 'if [ "$1" = daemon ]; then\n  exec "$PYTHON" -I -c "$NEVER_ANSWER"\nfi\nexec "$REAL_NIX" "$@"\n'
        never_answer = (
            "import os, socket, time\n"
            "folder, name = os.path.split(os.environ['NIX_DAEMON_SOCKET_PATH'])\n"
            "os.chdir(folder)\n"
            "deaf = socket.socket(socket.AF_UNIX)\n"
            "deaf.bind(name)\n"
            "deaf.listen()\n"
            "with open(os.environ['DEAF'], 'w') as stream:\n"
            "    stream.write(str(os.getpid()))\n"
            "time.sleep(600)\n"
        )
        deaf = self.folder / "deaf"
        run = self.start_run(
            "-c", IMPATIENT, FILE,
            PATH=self.path_with(nix), REAL_NIX=NIX, PYTHON=sys.executable, NEVER_ANSWER=never_answer, DEAF=str(deaf),
        )

        status, result, said = self.finished(run)
        self.assertEqual((status, result), (1, "FAILED (failures=1)"), said)
        self.assertIn("AssertionError: nix daemon does not serve the store in the temporary folder ", said)
        self.assertIn(" (it runs).\nWhat the daemon said:\n", said)
        self.assertIn("\nWhat the Nix said that asked it:\nno answer: ", said)
        self.assertNotIn("skipped", said)
        # It was there, and the test that started it has ended it.
        self.assertFalse(is_there(int(deaf.read_text())))

    def test_temporary_folder_with_a_long_name_is_no_reason_to_skip_the_tests_through_a_daemon(self):
        # Longer than the name of a socket can be on macOS.
        tmp = self.folder / ("long-" + "n" * 100)
        self.assertGreater(len(os.fsencode(tmp)), 104)
        run = self.start_run(FILE, self.THROUGH_A_DAEMON, tmp=tmp)

        status, result, said = self.finished(run)
        self.assertEqual((status, result), (0, "OK"), said)
        self.assertIn("Ran 1 test in ", said)

    def test_temporary_folder_whose_name_a_shell_would_read_is_a_name_like_any_other(self):
        # A quote, a dollar sign with a name behind it, `>`, `(`, a blank
        # before `#`, and a command that a shell would run: it would make
        # the file `ran` (with `echo`, which the shell of a stage has where
        # it has no PATH).
        ran = self.folder / "ran"
        tmp = Path(f"{self.folder}/it's a $HOME > ( #b $(echo > '{ran}')c")
        run = self.start_run(FILE, self.THROUGH_A_DAEMON, tmp=tmp)

        status, result, said = self.finished(run)
        self.assertEqual((status, result), (0, "OK"), said)
        self.assertIn("Ran 1 test in ", said)
        self.assertFalse(ran.exists())

    def test_temporary_folder_with_a_double_quote_in_its_name_is_a_failure_that_names_the_character(self):
        run = self.start_run(FILE, self.ONE_TEST, tmp=self.folder / 'a"b')

        status, result, said = self.finished(run)
        self.assertEqual((status, result), (1, "FAILED (failures=1)"), said)
        self.assertIn('AssertionError: The temporary folder has a double quote (") in its name: ', said)
        self.assertIn("\nNix cannot read back the derivations of a store below such a name. Run the tests with a ", said)

    def test_locale_of_the_test_run_does_not_decide_what_the_tests_with_nix_read(self):
        # A test that reads the program's messages from the file they are
        # written to.
        run = self.in_a_legacy_locale(
            "FeaturesWithNixTests.test_ctrl_c_to_the_group_of_the_program_ends_its_nix_and_the_stage"
        )

        status, result, said = self.finished(run)
        self.assertEqual((status, result), (0, "OK"), said)
        self.assertIn("Ran 1 test in ", said)

    def test_run_that_a_signal_ends_leaves_no_daemon_no_nix_and_no_stage(self):
        for tests, number, status in (
            ("FeaturesThroughADaemonTests", signal.SIGINT, -signal.SIGINT),
            ("FeaturesThroughADaemonTests", signal.SIGHUP, 129),
            ("FeaturesThroughADaemonTests", signal.SIGTERM, 143),
            ("FeaturesWithNixTests", signal.SIGTERM, 143),
        ):
            with self.subTest(tests=tests, signal=number.name):
                run, started = self.held(tests)
                # The program, its Nix and the stage that is held; with a
                # daemon also the daemon, and what serves that Nix in it.
                self.assertGreaterEqual(len(started), 5 if "Daemon" in tests else 3, started)
                self.assertEqual([pid for pid in started if not is_there(pid)], [])

                run.send_signal(number)

                self.assert_nothing_is_left(run, started, status)
                self.assertNotIn("A cleanup of the tests failed", self.said(run))


class GuideTests(unittest.TestCase):
    """docs/nix.md beside the program, both read as text: what the guide
    quotes is what the program says, the command it searches for is the one
    the program starts, and the statuses are the docstring's. No process is
    started here.

    QUOTED is a list on purpose. A sentence that the guide quotes and that
    is not on it is held to nothing: it goes on the list with the quote.
    """

    GUIDE = ROOT / "docs" / "nix.md"
    # The sentences that the guide quotes from the program, word for word:
    # its messages, and the two lines of Nix that its docstring quotes. Where
    # the program puts something into a sentence, the entry is a pair: the
    # sentence as the guide has it, and as the program writes it, with {…}
    # for what is put in.
    QUOTED = (
        # What --help promises, and then the line before the build as far as
        # the guide follows it.
        "a garbage collection that starts after a stage is finished keeps that stage",
        "a garbage collection that starts after a stage is finished keeps that stage. Of the stages, an interruption "
        "loses at most the one in progress of each feature set; only a garbage collection that is running at that "
        "moment can also take stages that were finished since it started",
        "The same command continues after the last stage that is in the store.",
        "Where that means generating speech, the pieces it is generated in get no links: after an interruption, a "
        "garbage collection removes the pieces that were finished.",
        "or stops with what its derivation says (a corpus that was imported by hand says there how to import it again)",
        "Keep that corpus yourself for as long as its stages are being built.",
        ("NIX_CONFIG='max-jobs = 2'", "NIX_CONFIG='max-jobs = {…}'"),
        "Interrupted again during the last look at the links, which was not completed.",
        "Ended by SIGQUIT, without the last look at the links.",
        (
            "The links that were made before the build are no longer all under …",
            "The links that were made before the build are no longer all under {…}",
        ),
        "Whether the links that were made before the build are in place is not known",
        (
            "Linking the 7 outputs that are in the store once more …",
            "Linking the {…} that are in the store once more …",
        ),
        ("── feature set …", "── feature set {…}"),
        "error: interrupted by the user",
        "Nix crashed. This is a bug.",
    )
    # What a stage says that refuses its corpus (scripts_macos/feature_stages.py
    # ends three sentences with it). The guide names the way out in one place.
    REFUSED_BY_A_STAGE = "The plan was made from another corpus."

    @staticmethod
    def one_line(text: str) -> str:
        return " ".join(text.split())

    def said_in(self, file: Path) -> list[str]:
        """Every text of a Python file, each on one line. An f-string and a
        sum are there in every form they can take where they choose between
        two texts, with {…} for whatever else is put in."""

        def forms(node: ast.AST) -> list[str]:
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                return [node.value]
            if isinstance(node, ast.JoinedStr):
                texts = [""]
                for value in node.values:
                    texts = [text + form for text in texts for form in forms(value)]
                return texts
            if isinstance(node, ast.FormattedValue):
                return forms(node.value)
            if isinstance(node, ast.IfExp):
                return forms(node.body) + forms(node.orelse)
            if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
                return [left + right for left in forms(node.left) for right in forms(node.right)]
            return ["{…}"]

        return [
            self.one_line(form)
            for node in ast.walk(ast.parse(file.read_text(encoding="utf-8")))
            if isinstance(node, (ast.Constant, ast.JoinedStr, ast.BinOp))
            for form in forms(node)
        ]

    def test_every_sentence_that_the_guide_quotes_from_the_program_is_in_both(self):
        guide = self.one_line(self.GUIDE.read_text(encoding="utf-8"))
        program = self.said_in(PROGRAM)
        for quoted in self.QUOTED:
            in_the_guide, in_the_program = (quoted, quoted) if isinstance(quoted, str) else quoted
            with self.subTest(quoted=in_the_guide):
                self.assertTrue(in_the_guide in guide, "docs/nix.md does not have it")
                self.assertTrue(any(in_the_program in text for text in program), "nix/features.py does not say it")
                # The guide's sentence is the program's, with words where
                # the program puts some in.
                self.assertRegex(in_the_guide, "^" + ".+".join(map(re.escape, in_the_program.split("{…}"))) + "$")
        # The first of them is what --help promises, whatever the line before
        # the build says.
        (usage,) = [text for text in program if text.startswith("Usage: mww-features")]
        self.assertTrue(self.QUOTED[0] in usage, f"the help does not say: {self.QUOTED[0]}")

    def test_pgrep_command_of_the_guide_names_the_first_words_of_the_command_that_builds(self):
        guide = self.GUIDE.read_text(encoding="utf-8")
        patterns = re.findall(r"^\s*pgrep -fl '([^'\n]+)'$", guide, flags=re.MULTILINE)
        self.assertEqual(len(patterns), 1, patterns)
        # pgrep reads its pattern as a regular expression: these words mean
        # themselves there.
        self.assertRegex(patterns[0], "^[A-Za-z0-9-]+( [A-Za-z0-9-]+)+$")
        # What the program starts for the build: the list `command` of
        # main(), whose first words are written out.
        (main,) = [
            node for node in ast.parse(PROGRAM.read_text(encoding="utf-8")).body
            if isinstance(node, ast.FunctionDef) and node.name == "main"
        ]

        def assigned(name: str) -> list[ast.expr]:
            return [
                node.value for node in ast.walk(main)
                if isinstance(node, ast.Assign) and [getattr(target, "id", "") for target in node.targets] == [name]
            ]

        (started,) = assigned("building")
        self.assertEqual((ast.unparse(started.func), ast.unparse(started.args[0])), ("subprocess.Popen", "command"))
        (command,) = assigned("command")
        written_out = []
        for word in command.elts:
            if not (isinstance(word, ast.Constant) and isinstance(word.value, str)):
                break
            written_out.append(word.value)
        words = patterns[0].split(" ")
        self.assertEqual(words, written_out[: len(words)])

    def test_every_status_that_the_guide_names_for_the_program_is_in_exit_status_of_the_docstring(self):
        docstring = ast.get_docstring(ast.parse(PROGRAM.read_text(encoding="utf-8")))
        (paragraph,) = [part for part in docstring.split("\n\n") if part.startswith("Exit status:")]
        of_the_program = {int(number) for number in re.findall(r"\b\d+\b", paragraph)}
        guide = self.GUIDE.read_text(encoding="utf-8")
        section = self.one_line(guide[guide.index("\n## Extract the features\n") : guide.index("\n## Train\n")])
        # "status 0", "the status 129, 130, 143 or 131", "The status is 131",
        # and "with 1 when".
        named = {
            int(number)
            for numbers in (
                re.findall(r"\bstatus(?: is)? (\d+(?:(?:,| or| and) \d+)*)", section)
                + re.findall(r"\bwith (\d+) when\b", section)
            )
            for number in re.findall(r"\d+", numbers)
        }
        # Every one that the guide names is one of the program's, and the
        # guide leaves out none.
        self.assertEqual(sorted(named), sorted(of_the_program))

    def test_guide_quotes_in_one_place_what_a_stage_says_that_refuses_its_corpus(self):
        # On one line, so that a search for the sentence finds the place
        # that names the way out, and no other.
        lines = self.GUIDE.read_text(encoding="utf-8").splitlines()
        self.assertEqual(len([line for line in lines if f"`{self.REFUSED_BY_A_STAGE}`" in line]), 1)
        stages = self.said_in(ROOT / "scripts_macos" / "feature_stages.py")
        self.assertTrue(any(text.endswith(self.REFUSED_BY_A_STAGE) for text in stages))


if __name__ == "__main__":
    unittest.main()
