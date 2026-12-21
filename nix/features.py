#!/usr/bin/env python3
"""mww-features: build the generated-speech features of one training, with a
link to every stage before it is built.

    mww-features --roots DIR

nix/training.nix starts this file for one training (`extract` of mkTraining's
result) and puts `--sets FILE` in front of the arguments: the file that names
the training's feature sets, each with its corpus, its plan and its stages.

Why. The features of a large corpus are built in stages over hours. Nix's
garbage collector removes a finished stage that no link leads to, and a
plain `nix build` makes its links when everything is built. An interruption
followed by a collection loses every stage, and Nix runs a collection by
itself where nix.conf sets min-free. A link that is made after a stage has
ended comes too late whenever the program that makes it is gone by then.

So the links are made first. Nix records a link by the link's own name, and
reads where the link leads when a collection runs: a link that leads to the
place a stage will have is passed over while the stage is not built, and
keeps the stage in every collection that starts after the stage is
finished. Nothing has to be alive for that: not this program, not the Nix
that builds, not the terminal.

A collection that is already under way when a stage is finished may have
read the links before, and has then passed this one over. It keeps the
stage all the same where the Nix that built it is still there when the
collection asks the Nix processes that run what they hold, a moment after
it has read the links, and where a Nix has linked the stage since. That is
what the two looks are for, in which the program has Nix link once more
what was finished: the early look, before the first signal is passed on to
the Nix that builds (the newest output of each feature set), and the last
look, when the build has ended (every output that is in the store; step
5, and Signals below). What is left: the Nix that built the stage had
ended when the collection asked (by a kill, by Ctrl-\\, by a second signal,
by the first one where the early look did not link the stage, or because
its build ended), and the program has not linked the stage again before
that collection reached it. The collection then removes the stage, and the
same command builds on from the last stage that is left. `keep-outputs =
true` in nix.conf closes this: a collection then keeps what a derivation
that it keeps has built, and DIR/sets.json keeps the derivations of the
stages.

1. Every name that the program or Nix will write in DIR is looked at. What
   is in the way is reported, all of it at once, before anything is changed.
2. DIR and a folder for each feature set are made: one that cannot be
   made is reported before Nix is asked for anything. Then DIR/sets.json
   becomes a link to FILE. That link keeps the derivations of the stages
   while they wait to be built, and FILE is the path through which the
   links of unbuilt stages are recorded (step 3).
3. Each feature set's folder gets the links `corpus`, `plan` and one per
   stage (a feature set in a single stage has no plan, and its stage is
   the link `features`). Nix writes and records a link only to something
   that is in the store. So where the output is built, Nix makes the link
   to it. Where it is not, Nix makes the link to FILE, and a link to the
   output's future place is then put under the same name (RESERVE does
   both).

   The link `corpus` is for a corpus that is one path of the store which
   the plan and the stages depend on. Where a derivation builds it, FILE
   names it by its place and by that derivation, and FILE is written from
   the text that the stages are given, which tells the name of the
   derivation's output and not the hash in front of it. So the program
   asks Nix what each of those derivations builds (nix-store --query
   --outputs, once for each), before the first of these links and behind
   DIR/sets.json, which keeps the derivations in the store while Nix
   reads them. A place that the derivation named with it does not build
   is not what the stages depend on: nothing that is made from it keeps
   it in the store, and no build of that derivation brings it back. That
   feature set gets no link `corpus`, and the note of a corpus that is no
   single path of the store: it is the user's to keep. Where Nix does not
   answer, the program ends there, with what Nix said.
4. One `nix build --keep-going` builds the last stage of every feature set.
   Nix runs the chains side by side as far as max-jobs allows, as it does
   for `nix build .#train`, and writes DIR/feature-set, feature-set-1, ...
   when all of them are built.
5. When the build has ended, however it ended, every output of the
   feature sets that is in the store is linked once more, by Nix, in the
   ordinary way: the last look. What was in the store before the run is
   among them. Nix forgets a link that it does not find when it looks at
   its roots (the folder was away at that moment), and has no record of a
   link that lies under another name by now (the folder was renamed), so
   a link from before the build may keep nothing any more. A run that
   found every output in the store has Nix link nothing a second time:
   Nix made each of the links a moment before. A signal cuts the look
   short, and after SIGQUIT it is left out. Where Nix does not make one of
   the links of the look, the look stops there, and the program does not
   say how far the feature sets are: the output of that link may be gone.
   And where the program ends without the look, or before the look is
   through, it reads the links that were made before the build, and says
   whether each is still under its name, or that it could not read them.
   Nix is not asked for that: a link that Nix has lost its record of looks
   like any other.

The program removes nothing: no store path, no link, no file.

Signals. Every Nix is started in a session of its own, so a signal reaches
it through this program and from nowhere else: not from the terminal, and
not from whoever signals the program's group. SIGHUP, SIGINT, SIGQUIT
(Ctrl-\\) and SIGTERM are noted and passed on to the Nix that runs. None
of them ends the program where it happens to be: it ends by itself when
the Nix it waits for has ended, says what became of the run, and names the
signal by its status. A signal that the program's caller had ignored
(nohup, a background job of a script) stays ignored, and so never reaches
Nix. That is what the sessions are for: Nix on macOS sets these four
signals back to their default when it starts, and in the program's group
it would end by the hangup that the program was told to ignore.

Before the build is started, a signal ends the program between two steps.
While Nix builds, the first SIGHUP, SIGINT or SIGTERM is passed on behind
the early look: Nix is asked which outputs are finished, and links the
newest one of each feature set once more. A collection that is under way
may have read the links before that output was finished. It then keeps the
output only where the Nix that built it is still there when the collection
asks the Nix processes that run what they hold, or where a Nix has linked
it since. What Nix does not answer or link in that look is left to the
last one, and the signal is passed on all the same. During the last look,
a signal ends the command that runs, and the look stops there.

A process that the program started is sent one of SIGHUP, SIGINT and
SIGTERM at most: the first that is to be passed on to it. A later one is
noted, stops a look between two commands, and ends the command that runs
where that command has been sent none. The first one during the early look
goes to the Nix that builds at once, and the signal that was held for the
look is then not sent behind it. SIGQUIT reaches the Nix that builds at
once and as it is, whatever came before, and no look is taken after it. A
Nix that writes a link gets SIGTERM in its place: SIGQUIT would end it
wherever it is, also between writing the link under another name and
renaming it. Of two signals in the same moment, Python hands the program
the one with the lower number first, and the other when the program is
done with that one: beside SIGHUP or SIGINT, SIGQUIT then waits for the
early look as well.

A terminal that is closed can bring the program two hangups: under zsh one
comes from the shell, and one from the system when the shell has ended, a
millisecond or two later or as much later as the shell takes to end. So
the second SIGHUP that on_signal() is called for is the first once more,
whenever it comes: it is neither noted nor passed on. It stops no look and
reaches no Nix, and neither does a second kill -HUP (SIGINT, SIGTERM and
Ctrl-\\ still do). A third SIGHUP is a further signal. The first lines of
this file note every SIGHUP and count none: what is noted there ends the
program at its first step, before a link is made.

Two faults of Nix 2.34 are not this program's to mend, and neither loses
anything that was finished when the signal came. A signal that reaches Nix
in the millisecond in which it starts the builder of a stage does not stop
that builder: Nix waits for it, and throws the stage away when it has run
to its end. The program waits with it, and a further SIGHUP, SIGINT or
SIGTERM ends nothing: Ctrl-\\ ends that Nix, and the program with it.
Where the store is behind the daemon, the Nix of the program ends, and the
program with what it says of an interruption; the stage runs on in the
daemon, and the next run of the same command waits without a word until it
has run to its end, and then builds it again. And a second signal that
reaches Nix just as it ends can make it crash: behind "error: interrupted
by the user" it then says "Nix crashed. This is a bug." with a stack
trace, and macOS writes a report of the crash. So no Nix is sent a second
one of SIGHUP, SIGINT and SIGTERM by this program: to Nix the three are
one signal, and a second one only repeats it. In one moment that would
help: where the first reaches Nix just before it begins to wait for its
builders, Nix takes note of it when a builder next writes a line or ends,
and a second one would wake it. Ctrl-\\ ends that Nix at once.

The signals are noted from the first lines of this file on. Before those
have run, while Python itself starts, a signal is Python's to answer.
SIGTSTP (Ctrl-Z) is not passed on: it stops the program alone, and Nix
builds on as it does behind a program that was killed. A Nix that was
stopped with the program would keep its locks when the program is killed
while both are stopped, and nothing would wake it.

Exit status: 0 every feature set is built, and their store paths are on
stdout, one per line, in the order of the training's corpora. 1 a stage
failed, or Nix could not do what it was asked or could not be started, or
the store paths could not be written to stdout. 2 refused before Nix was
asked for anything and before a link was made (where a folder of step 2
cannot be made, the folders made before it stay). 129, 130, 143
interrupted by SIGHUP, SIGINT, SIGTERM (the first one that arrived), and
131 wherever SIGQUIT was among them.

tests/test_features_program.py runs this file against a stand-in for Nix,
and against Nix itself with a store of its own.
"""

from __future__ import annotations

import signal

# The signals that end a build. Each is noted, and passed on to the Nix that
# runs.
SIGNALS = (signal.SIGHUP, signal.SIGINT, signal.SIGQUIT, signal.SIGTERM)
# Those that arrived, in their order.
received: list[int] = []

if __name__ == "__main__":
    # Before anything else is read: Python takes some hundredths of a second
    # for the imports below, and its own answer to Ctrl-C in that time is a
    # traceback. What is noted here ends the program at its first step
    # (stop_if_interrupted), and main() puts its own handlers in place of
    # these. A signal that the caller had ignored stays ignored.
    for number in SIGNALS:
        if signal.getsignal(number) is not signal.SIG_IGN:
            signal.signal(number, lambda number, _frame: received.append(number))

import errno
import itertools
import json
import os
import re
import shutil
import subprocess
import sys
from typing import NamedTuple

USAGE = """\
Usage: mww-features --roots DIR

Builds the generated-speech features of this training and prints the
/nix/store path of each feature set.

  --roots DIR  Receives a folder for every feature set, with a link to its
               plan, to every one of its stages, and to its corpus where
               that is one path of the store that its stages depend on. A
               feature set in a single stage has no plan, and the link
               `features` for its one stage. The links are made before
               anything is built, so a garbage collection that starts after
               a stage is finished keeps that stage, whatever has happened
               to this program. Delete the folder when the features are no
               longer needed.

A stage that is already in /nix/store is not built again: after an
interruption, a crash or a reboot the same command continues after the last
stage of each feature set that is in the store.
"""

# What a feature set's folder is named: the name of a store path, which
# holds no slash. Nix lets such a name start with a dot (a copy of the
# folder .generated_samples); a name of dots alone is no folder of its own.
NAME = re.compile(r"(?!\.{1,2}$)[A-Za-z0-9+._?=-]+")
# The names of the links in a feature set's folder.
LINK = re.compile(r"corpus|plan|features|stage-[0-9]+-of-[0-9]+")

# The two steps of a link to an output that is not built, as a program of
# its own: reserve() says why. Nix writes and records the link to the file
# of the feature sets, and the link to the output's place is then put under
# the same name by a rename. Wherever the link leads to that file, it is put
# right: after Nix wrote it, and also where Nix was ended after it wrote the
# link and before it recorded it. A second run that makes the same link at
# the same moment does one of the two renames, and the other finds it done.
RESERVE = r"""
import os, signal, subprocess, sys

link, out, anchor = sys.argv[1:4]
# A signal ends the Nix that writes the link, and not the pair of steps.
# The program sends it to this session, and so to that Nix as well, unless
# that Nix is being started at that moment: it is not in the session yet,
# or it is and has not become Nix. So each signal is noted here, and what
# was noted is sent to that Nix once it is there. One that arrives when
# that Nix has become Nix, and before these steps have gone on from
# starting it, is sent to it twice: with the session, and from here. A Nix
# that young dies of the first: it takes a signal by itself only tens of
# milliseconds after it was started, and these steps go on at once. The
# program sends this session one such signal at most: these are the three
# that it can be (SIGTERM in place of SIGQUIT).
noted = []
for number in (signal.SIGHUP, signal.SIGINT, signal.SIGTERM):
    signal.signal(number, lambda number, _frame: noted.append(number))
try:
    nix = subprocess.Popen(
        ["nix", "build", anchor, "--out-link", link, "--option", "substitute", "false"], stdin=subprocess.DEVNULL
    )
except (FileNotFoundError, NotADirectoryError):
    sys.exit("nix is not on PATH. mww-features runs the Nix of this machine.")
except OSError as error:
    sys.exit(f"nix could not be started: {error.strerror}.")
# That Nix is not waited for yet, so its number is still its own.
for number in list(noted):
    os.kill(nix.pid, number)
status = nix.wait()
try:
    if os.path.islink(link) and os.readlink(link) == anchor:
        fresh = link + ".new"
        try:
            os.symlink(out, fresh)
        except FileExistsError:
            pass
        try:
            os.replace(fresh, link)
        except FileNotFoundError:
            pass
except OSError as error:
    sys.exit(f"The link {link} could not be put in place: {error.strerror}.")
sys.exit(1 if status else 0)
"""


class Refused(Exception):
    """Ends the program with a message and an exit status."""

    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status


class Link(NamedTuple):
    path: str  # the link's own name, in the folder of its feature set
    out: str  # where it leads: the place of an output in the store
    derivation: str | None  # what builds that output, where the file names it


class FeatureSet(NamedTuple):
    number: int  # counted from 1, in the order of the training's corpora
    name: str
    folder: str
    corpus: Link | None
    plan: Link | None
    stages: list[Link]

    @property
    def links(self) -> list[Link]:
        """In the order they are made: what a stage reads comes first."""
        return [link for link in (self.corpus, self.plan) if link is not None] + self.stages


# What the signal handlers read beside `received`: the Nix that builds, and
# the short command that runs.
building: subprocess.Popen | None = None
asking: subprocess.Popen | None = None
# What the early look is about: the feature sets, and the outputs that were
# not built when the build was started.
watched: tuple[list[FeatureSet], list[str]] = ([], [])
# The processes that have been sent a signal which ends them: deliver()
# sends each one of SIGHUP, SIGINT and SIGTERM at most. The Nix that builds
# stays in here, and a short command until it has ended.
told: dict[subprocess.Popen, object] = {}
# How many of the signals in `received` are settled. A command that is
# started is sent the first one behind them, and a look stops where there
# is one. Before the build that is none: every signal ends the program at
# its next step. In a look it is those that arrived before the look began:
# the early look is taken for the first signal, and what arrived before the
# last look begins was for the Nix that built.
settled = 0
# How many times on_signal() was called for a SIGHUP. The second of them is
# the first once more: a terminal that is closed can bring two.
hangups = 0


def open_streams() -> None:
    """Open on nothing each standard stream that the caller closed (`2>&-`).

    Without sys.stderr, Python prints the messages on stdout, in front of
    the store paths. And a program that is started with a stream closed
    gives its number to the next file it opens, and what it then prints
    lands in that file: every Nix here is started with all three open.
    """
    for descriptor, name, mode in ((0, "stdin", "r"), (1, "stdout", "w"), (2, "stderr", "w")):
        try:
            os.fstat(descriptor)
        except OSError:
            opened = os.open(os.devnull, os.O_RDWR)
            if opened != descriptor:
                os.dup2(opened, descriptor)
                os.close(opened)
            # What Python opens is closed again in every program it starts,
            # unless it is told otherwise.
            os.set_inheritable(descriptor, True)
            setattr(sys, name, open(descriptor, mode, closefd=False))


def say(*lines: str) -> None:
    """Lines for the user, on stderr.

    A reader that is gone (`2>&1 | head`) must not end the program: the Nix
    it started would build on, and nobody would link what that Nix finishes
    in the ordinary way. From then on the messages go nowhere, and Python
    finds nothing left to write when the program ends (it would end with a
    status of its own).
    """
    if not lines:
        return
    try:
        print(*lines, sep="\n", file=sys.stderr, flush=True)
    except (OSError, ValueError):
        try:
            os.dup2(os.open(os.devnull, os.O_WRONLY), 2)
        except OSError:
            pass


def write_out(text: str) -> bool:
    """Write on stdout what is read from there: the store paths, or the
    help. False where it could not be written.

    For a reader that is gone (`| true`) Python would end with a status of
    its own: it finds the text still to be written when the program ends.
    So stdout then leads nowhere, and the status is the one that the
    program chooses.
    """
    try:
        sys.stdout.write(text)
        sys.stdout.flush()
    except (OSError, ValueError):
        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
        return False
    return True


def count(number: int, noun: str) -> str:
    return f"{number} {noun}" if number == 1 else f"{number} {noun}s"


def deliver(process: subprocess.Popen, number: int) -> None:
    """Send a signal to one process that this program started, unless it
    has been sent one.

    The Nix that builds gets it alone and as it is, and ends its stages
    itself. A short command gets it with its whole session: the Nix that
    writes the link of an unbuilt output is started by RESERVE, which is
    that session's first process. And it gets SIGTERM in place of SIGQUIT.
    Nix writes a link under another name (LINK.tmp-PID-NUMBER) and renames
    it. SIGQUIT ends a Nix wherever it is, and between those two the other
    name stays in the folder. On SIGTERM Nix ends by itself, as fast.

    A process that has been sent a signal which ends it is sent no second
    one, with one exception: SIGQUIT as it is, to the Nix that builds. So
    each is sent one of SIGHUP, SIGINT and SIGTERM at most in its life,
    the first that comes here for it, and a short command one signal in
    all. (The width of the terminal is not such a signal.) To Nix the three
    are one, and a second one that reaches Nix 2.34 just as it ends can
    make it crash.

    Whether the process has been sent one, and that it now has, is one step
    (setdefault). The handler calls this function too, between any two
    lines of a call that the main code makes: were the question and the
    note two steps, a signal between them would be sent beside the one that
    is being sent.
    """
    if process is not building and number == signal.SIGQUIT:
        number = signal.SIGTERM
    if number in SIGNALS:
        mine = object()
        if told.setdefault(process, mine) is not mine and number != signal.SIGQUIT:
            return
    try:
        if process is building:
            os.kill(process.pid, number)
        else:
            os.killpg(process.pid, number)
    except (ProcessLookupError, PermissionError):
        # It has ended. (macOS says "not permitted" of a session whose
        # processes have ended and are not waited for yet.)
        pass


def pass_on(number: int) -> None:
    """Send a signal to the Nix that builds and to the short command that
    runs, while there is one. deliver() leaves out the one that has been
    sent a signal."""
    for process in (building, asking):
        if process is not None and process.returncode is None:
            deliver(process, number)


def waits_for_the_build() -> bool:
    """Whether the Nix that builds is there and the system has not handed
    its end to the program: the main code then waits for it, or is about to.

    A process that has ended keeps its number until it is waited for. Where
    the number is gone, the main code has been handed the end of that Nix
    and has not written it down yet. Once it is written down, the number is
    not asked about: the system may have given it to another process.
    """
    if building is None or building.returncode is not None:
        return False
    try:
        os.kill(building.pid, 0)
    except OSError:
        return False
    return True


def on_signal(number: int, _frame) -> None:
    """Note a signal and pass it on. Nothing is ended here and nothing is
    raised: the program ends by itself, when the Nix it waits for has ended.

    The first signal while Nix builds is held for the early look and passed
    on behind it, also where a fault of the program ends that look. SIGQUIT
    is not held up, and neither is any later signal: one that arrives
    during the early look is passed on at once (this function then runs
    inside itself), and the look stops. The first signal then reaches
    nothing behind the look: the Nix that builds has had its signal, and
    deliver() sends it no second one. Nor is that Nix sent a signal that
    was there together with the first one, unless it is SIGQUIT. Python
    calls this function for the lower number of the two, and for the other
    when that call has returned: behind the look, when the first has been
    passed on.

    The second SIGHUP that this function is called for is the first once
    more (a terminal that is closed can bring two, the second as much later
    as the shell takes to end), and nothing is done about it: it is not
    noted, so it stops no look and reaches no Nix. Which one a SIGHUP is, is
    counted before anything else is done with it. Python hands a signal
    over at the start of this function and behind a call that it makes, and
    between the count and what follows from it there is neither: of two
    hangups, whichever call counts first is the first.
    """
    global hangups
    if number == signal.SIGHUP:
        hangups += 1
        if hangups == 2:
            return
    received.append(number)
    if len(received) == 1 and number != signal.SIGQUIT and waits_for_the_build():
        try:
            early_look()
        finally:
            pass_on(number)
    else:
        pass_on(number)


def early_look() -> None:
    """Have Nix link the newest finished output of each feature set once
    more, while the Nix that built it is still there.

    A collection that is under way may have read the links before that
    output was finished. It then keeps the output where the Nix that built
    it is still there when the collection asks the Nix processes that run
    what they hold, and where a Nix has linked it since: Nix tells a
    running collection of what it links. So this link is made before the
    signal ends the Nix that builds. Only the newest output of each feature
    set, the one that the same command continues after: the user waits for
    this look, and the last look links them all.

    This runs in the signal handler. It may run commands there because the
    main code does nothing but wait for the build, in building.wait(),
    which Python resumes when the handler returns. What it must not do is
    wait for the build itself: the main code holds the lock of that wait,
    and a second wait would never get it. Nothing is said here. What Nix
    does not answer or does not link is left to the last look, and so is
    the rest where a further signal stops this look between two commands.
    """
    global settled
    settled = len(received)
    sets, unbuilt = watched
    try:
        finished = set(unbuilt) - not_built(unbuilt)
    except Refused:
        return
    for one in sets:
        newest = next((link for link in reversed(one.links) if link.out in finished), None)
        if newest is None:
            continue
        if len(received) > settled:
            return
        try:
            link_to_built(newest.path, newest.out)
        except Refused:
            pass


def on_resize(number: int, _frame) -> None:
    """The terminal has another width: Nix draws its line of progress by it."""
    pass_on(number)


def status_of_the_signals() -> int:
    """The status the program ends with after a signal, as a shell shows the
    signal: that of SIGQUIT wherever it was among them, and else that of the
    first one."""
    return 128 + (signal.SIGQUIT if signal.SIGQUIT in received else received[0])


def stop_if_interrupted() -> None:
    """Before the build is started, a signal ends the program between two steps.

    It is also asked where Nix failed at one of those steps: the signal was
    passed on to the Nix that was asked, and what that Nix then says is no
    failure of its own. The signal is noted before it is passed on, so the
    order of the two never decides what the program says.
    """
    if received and building is None:
        raise Refused(status_of_the_signals(), "Interrupted before anything was built.")


def arguments(words: list[str]) -> tuple[str, str]:
    """(the file that names the feature sets, the folder for the links).

    --roots is read as nix/speech.sh reads it, word for word.
    """
    words = list(words)
    sets = None
    # Only the program of a training passes --sets, and as its first words.
    if words[:1] == ["--sets"] and len(words) >= 2:
        sets = words[1]
        words = words[2:]
    roots = ""
    while words:
        word = words.pop(0)
        if word == "--roots":
            if not words or words[0] == "":
                raise Refused(
                    2,
                    "--roots needs a folder, and none was given. Name the one that receives the links: --roots DIR",
                )
            if words[0].startswith("--"):
                raise Refused(
                    2,
                    f"--roots needs a folder, and the next word is the option {words[0]}. "
                    f"(For a folder whose name starts with --, write ./{words[0]}.)",
                )
            if roots:
                raise Refused(2, "--roots was given twice. It takes one folder.")
            roots = words.pop(0)
        elif word in ("-h", "--help"):
            # Help that nobody reads to its end (`--help | head -1`) is no
            # failure.
            write_out(USAGE)
            raise Refused(0, "")
        else:
            raise Refused(2, f"Unknown argument: {word}\n{USAGE}".rstrip("\n"))
    if sets is None:
        raise Refused(
            2,
            "This mww-features belongs to no training, so it has no feature set to build. "
            "Run the one of your training: `extract` of mkTraining's result.",
        )
    if not roots:
        raise Refused(2, "--roots is required.")
    try:
        file = os.path.abspath(sets)
    except OSError as error:
        # A name that is not given in full, where the system does not say
        # in which folder the command was started (main() says when). The
        # program of a training names the file in full.
        raise Refused(2, f"{sets} cannot be read: {error.strerror}.") from None
    return file, roots


def read_sets(file: str, roots: str) -> list[FeatureSet]:
    """The feature sets that `file` names, each with the links it gets."""

    def wrong(what: str) -> Refused:
        return Refused(
            2,
            f"{file} does not name the feature sets of a training ({what}). "
            "mww-features is started by `extract` of mkTraining's result, which writes that file.",
        )

    store = os.path.dirname(file)

    def place(value, what: str) -> str:
        """A path that lies in the store itself, not above or below it."""
        if not (isinstance(value, str) and os.path.dirname(value) == store and os.path.basename(value)):
            raise wrong(f"{what} is not a path in {store}")
        return value

    def link(folder: str, name: str, entry, what: str) -> Link:
        if not isinstance(entry, dict):
            raise wrong(f"{what} is not written as an output")
        derivation = entry.get("derivation")
        return Link(
            os.path.join(folder, name),
            place(entry.get("out"), what),
            None if derivation is None else place(derivation, f"the derivation of {what}"),
        )

    try:
        with open(file, encoding="utf-8") as stream:
            content = json.load(stream)
    except OSError as error:
        raise Refused(2, f"{file} cannot be read: {error.strerror}.") from None
    except ValueError:
        raise wrong("it is not JSON") from None
    listed = content.get("sets") if isinstance(content, dict) else None
    if not isinstance(listed, list) or not listed:
        raise wrong("it lists no feature set")
    sets = []
    for number, entry in enumerate(listed, start=1):
        of = f"feature set {number}"
        if not isinstance(entry, dict):
            raise wrong(f"{of} is not written as a feature set")
        name = entry.get("name")
        if not (isinstance(name, str) and NAME.fullmatch(name)):
            raise wrong(f"{of} has no name that a folder can carry")
        # The names that this program and Nix write beside the folders of the
        # feature sets, also where capitals do not tell two names apart.
        if re.fullmatch(r"sets\.json|feature-set(-[1-9][0-9]*)?", name.casefold()):
            raise wrong(f"{of} is named {name}, which is the name of a link in the folder of --roots")
        if name in {other.name for other in sets}:
            raise wrong(f"two feature sets are named {name}")
        stages = entry.get("stages")
        if not isinstance(stages, list) or not stages:
            raise wrong(f"{of} has no stage")
        folder = os.path.join(roots, name)
        width = len(str(len(stages)))
        sets.append(
            FeatureSet(
                number,
                name,
                folder,
                None if entry.get("corpus") is None else link(folder, "corpus", entry["corpus"], f"the corpus of {of}"),
                None if entry.get("plan") is None else link(folder, "plan", entry["plan"], f"the plan of {of}"),
                [
                    link(
                        folder,
                        # A set in a single stage is the feature set itself.
                        "features" if len(stages) == 1 else f"stage-{index:0{width}d}-of-{len(stages)}",
                        stage,
                        f"stage {index} of {of}",
                    )
                    for index, stage in enumerate(stages, start=1)
                ],
            )
        )
        if any(built.derivation is None for built in [sets[-1].plan, *sets[-1].stages] if built is not None):
            raise wrong(f"the plan or a stage of {of} names no derivation")
    return sets


def into_the_store(path: str, store: str) -> bool:
    """Whether `path` is a link that leads to something in the store or below it."""
    return os.path.islink(path) and os.readlink(path).startswith(store + os.sep)


def result_links(roots: str, sets: list[FeatureSet]) -> list[str]:
    """The links that Nix writes when every feature set is built, in their order."""
    return [os.path.join(roots, "feature-set" if index == 0 else f"feature-set-{index}") for index in range(len(sets))]


def in_the_way(roots: str, store: str, sets: list[FeatureSet]) -> list[str]:
    """What stands where the program or Nix will write, one line for each.

    Nix replaces a link that leads into its store and nothing else, and says
    so only when it writes the link: for feature-set, that is after the
    hours of the build.
    """

    def kind(path: str) -> str:
        if os.path.islink(path):
            return f"a link to {os.readlink(path)}"
        return "a folder" if os.path.isdir(path) else "a file"

    found = []
    for path in [os.path.join(roots, "sets.json")] + result_links(roots, sets):
        if os.path.lexists(path) and not into_the_store(path, store):
            found.append(f"{path} ({kind(path)})")
    for one in sets:
        if os.path.lexists(one.folder) and (os.path.islink(one.folder) or not os.path.isdir(one.folder)):
            found.append(f"{one.folder} ({kind(one.folder)}, where the folder of feature set {one.number} belongs)")
            continue
        for link in one.links:
            if os.path.lexists(link.path) and not into_the_store(link.path, store):
                found.append(f"{link.path} ({kind(link.path)})")
            # What a run that was killed between its two steps left: a link
            # to the same place. Anything else under that name is not ours.
            fresh = link.path + ".new"
            if os.path.lexists(fresh) and not (os.path.islink(fresh) and os.readlink(fresh) == link.out):
                found.append(f"{fresh} ({kind(fresh)})")
    return found


def ask(command: list[str]) -> subprocess.CompletedProcess:
    """Run one short command and wait for it: a question to Nix, or a link.

    In a session of its own, as every Nix here: a signal reaches it through
    deliver(), after it was noted.
    """
    global asking
    try:
        process = subprocess.Popen(
            command,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            encoding="utf-8",
            errors="replace",
            start_new_session=True,
        )
    except (FileNotFoundError, NotADirectoryError):
        # In no entry of PATH. Python reports the entry that it tried last,
        # and of one that is no folder it says "Not a directory".
        raise Refused(1, f"{command[0]} is not on PATH. mww-features runs the Nix of this machine.") from None
    except OSError as error:
        # The system does not start it: a file that may not be run, a folder
        # of PATH that may not be searched, or no process left for this user.
        raise Refused(1, f"{command[0]} could not be started: {error.strerror}.") from None
    with process:
        asking = process
        # A signal that arrived while the command was being started found
        # none to be passed on to. The signals that are not settled are for
        # this command, and for no other: it is sent the first of them.
        # (One that arrives at this very line has been sent to it by the
        # handler, and deliver() sends it nothing more.)
        for number in received[settled:]:
            deliver(process, number)
        try:
            out, err = process.communicate()
        except BaseException:
            # No signal leads here: the handlers raise nothing. This is for
            # a fault that Python itself reports. Leaving the `with` waits
            # for the command, and one that does not end by itself would
            # keep the program from saying what went wrong.
            process.kill()
            raise
        finally:
            # In this order: the handler passes nothing on to a command
            # that is not noted here, so none is marked anew behind this.
            asking = None
            told.pop(process, None)
    return subprocess.CompletedProcess(command, process.returncode, out, err)


def said_by(done: subprocess.CompletedProcess) -> str:
    words = (done.stderr or "").strip() or (done.stdout or "").strip() or "(Nix said nothing)"
    return "\n".join(f"  {line}" for line in words.splitlines())


def not_built(outs: list[str]) -> set[str]:
    """Those of `outs` that are not in the store, as Nix itself says it.

    The file system does not say it: an interrupted stage can leave a
    folder at its place that Nix has not recorded.
    """
    done = ask(["nix-store", "--check-validity", "--print-invalid", *outs])
    answer = {line for line in done.stdout.splitlines() if line}
    if done.returncode != 0 or not answer <= set(outs):
        stop_if_interrupted()
        raise Refused(
            1,
            "Nix did not say which outputs are in the store "
            f"(nix-store --check-validity --print-invalid ended with {done.returncode}):\n{said_by(done)}",
        )
    return answer


def outputs_of(derivation: str) -> set[str]:
    """The places of what a derivation builds, as Nix reads them from the
    file of the derivation. Nothing is fetched for the question, and
    nothing is built.

    Every derivation builds something, and builds it in the store that its
    own file lies in: an answer that names nothing, or something else than
    paths of that store, is none.
    """
    done = ask(["nix-store", "--query", "--outputs", derivation, "--option", "substitute", "false"])
    answer = {line for line in done.stdout.splitlines() if line}
    store = os.path.dirname(derivation)
    if done.returncode != 0 or not answer or any(os.path.dirname(line) != store for line in answer):
        stop_if_interrupted()
        raise Refused(
            1,
            f"Nix did not say what {derivation} builds "
            f"(nix-store --query --outputs ended with {done.returncode}):\n{said_by(done)}",
        )
    return answer


def link_to_built(link: str, out: str) -> None:
    """Have Nix write and record `link` to `out`, which is in the store.

    Nothing is fetched for it: where the output is gone after all, Nix says
    so at once.
    """
    done = ask(["nix", "build", out, "--out-link", link, "--option", "substitute", "false"])
    if done.returncode != 0:
        stop_if_interrupted()
        raise Refused(1, f"Nix could not make the link {link} to {out}:\n{said_by(done)}")


def reserve(link: str, out: str, anchor: str) -> None:
    """Make `link` lead to `out`, which is not built, and have Nix record it.

    Nix records a link while it writes it, and writes one only to what is
    in the store: so it writes this one to `anchor`, which is. The record
    names the link, not where it leads, and a collection reads the link
    when it runs. The link to `out` is put in its place by a rename, so
    the name is never without a link.

    Between the two steps the link leads to `anchor` and keeps nothing. A
    run that ended there would leave it so, and beside a Nix that builds
    (one that a killed run left, or a second run) the output would be
    finished with no link to it. So the two steps are RESERVE, a process in
    a session of its own, which completes them when this program is killed
    and when a signal ends the Nix that writes the link.
    """
    done = ask([sys.executable, "-I", "-c", RESERVE, link, out, anchor])
    if done.returncode != 0:
        stop_if_interrupted()
        raise Refused(1, f"Nix could not make the link {link} to {anchor}:\n{said_by(done)}")


def state_of(one: FeatureSet, missing: set[str]) -> str:
    """How far a feature set is, in a few words."""
    total = len(one.stages)
    if one.stages[-1].out not in missing:
        return "built"
    if total == 1:
        return "not built"
    built = [index for index, stage in enumerate(one.stages, start=1) if stage.out not in missing]
    if built:
        # Nix builds on from the last stage that is there, whatever became
        # of the ones before it.
        return f"stage {built[-1]} of {total} is the last one built"
    return f"none of its {total} stages is built"


def max_jobs() -> int | None:
    """How many builds Nix runs at once here, where it says so."""
    try:
        done = ask(["nix", "config", "show", "max-jobs"])
    except Refused:
        return None
    value = done.stdout.strip()
    return int(value) if done.returncode == 0 and value.isdigit() else None


def fixed_by_its_hash(derivation: str) -> bool | None:
    """Whether a derivation fixes its output by a hash, as a download does
    and a corpus that was imported by its hash: yes or no as Nix says it,
    and None where Nix does not say.

    Asked for the `outputHash` that such a derivation hands its builder,
    Nix shows it, and ends with 1 where there is none. It ends with 1 as
    well for a derivation that it cannot read, and for one with structured
    attributes: of that one it shows the places of the outputs and nothing
    else, whatever fixes them. So a 1 is a no only where Nix shows the
    `name` of the derivation, which it shows of neither of those two.
    Nothing is fetched for the question, and nothing is built.
    """

    def asked(binding: str) -> int | None:
        try:
            done = ask(["nix-store", "--query", "--binding", binding, derivation, "--option", "substitute", "false"])
        except Refused:
            return None
        if done.returncode != 0:
            # A Nix that a signal ended has not answered.
            stop_if_interrupted()
        return done.returncode

    first = asked("outputHash")
    if first == 0:
        return True
    if first == 1 and asked("name") == 0:
        return False
    return None


def named(sets: list[FeatureSet]) -> str:
    """"feature set 2", "feature sets 1 and 2", "feature sets 1, 2 and 3"."""
    numbers = [str(one.number) for one in sets]
    if len(numbers) == 1:
        return f"feature set {numbers[0]}"
    return f"feature sets {', '.join(numbers[:-1])} and {numbers[-1]}"


def listed(names: list[str]) -> str:
    """"a", "a and b", "a, b and c"."""
    return names[0] if len(names) == 1 else f"{', '.join(names[:-1])} and {names[-1]}"


def holds_links(folder: str, store: str) -> bool:
    """Whether a folder holds a link of a feature set: under one of this
    program's names, and into the store."""
    try:
        names = os.listdir(folder)
    except OSError:
        return False
    return any(LINK.fullmatch(name) and into_the_store(os.path.join(folder, name), store) for name in names)


def notes(roots: str, store: str, sets: list[FeatureSet], missing: set[str]) -> list[str]:
    """What the user should know before the hours begin."""
    found = []
    left = [one for one in sets if one.stages[-1].out in missing]

    single = [one for one in left if len(one.stages) == 1]
    if single:
        found.append(
            f"Note: {named(single)} {'is' if len(single) == 1 else 'are each'} extracted in a single stage. "
            "An interruption loses all of such a feature set; its link keeps it in every collection that starts "
            "after it is finished."
        )

    # A corpus that is not in the store. No note is about one that is gone
    # while its plan or a stage made from it is there: the plan refers to
    # its corpus and every stage but the last to its plan, so Nix removes
    # none of them before what was made from it (nix/generated-features.nix
    # says how).
    without = [one for one in left if one.corpus is not None and one.corpus.out in missing]
    # A corpus that a derivation builds is fixed by its hash, or it is not.
    # One that is fixed comes back the same, or not at all. Of one that is
    # not, the note says what holds if it is generated speech. Nix is asked
    # which it is, once for each derivation; where it does not say, the note
    # is one that is true of both.
    built = [one for one in without if one.corpus.derivation is not None]
    fixed = {
        derivation: fixed_by_its_hash(derivation)
        for derivation in dict.fromkeys(one.corpus.derivation for one in built)
    }
    by_kind = {kind: [one for one in built if fixed[one.corpus.derivation] is kind] for kind in (False, True, None)}
    if by_kind[False]:
        found.append(
            f"Note: the corpus of {named(by_kind[False])} is not in the store yet. Nix builds it now, as a part "
            "of this build. Where that means generating speech, the pieces it is generated in get no links: "
            "after an interruption, a garbage collection removes the pieces that were finished. For a corpus of "
            "mkTtsCorpus, stop now (Ctrl-C costs nothing yet) and run mww-speech first, which keeps every "
            "finished piece."
        )
    if by_kind[True]:
        found.append(
            f"Note: the corpus of {named(by_kind[True])} is not in the store. It is fixed by its hash, so Nix "
            "brings exactly that corpus into the store as a part of this build, or stops with what its "
            "derivation says (a corpus that was imported by hand says there how to import it again)."
        )
    if by_kind[None]:
        found.append(
            f"Note: the corpus of {named(by_kind[None])} is not in the store. Nix will try to build it as a part "
            "of this build."
        )
    copied = [one for one in without if one.corpus.derivation is None]
    if copied:
        found.append(
            f"Note: the corpus of {named(copied)} is not in the store, and it is a folder that was copied "
            "there, which no build brings back: Nix will say that it is missing. Evaluating the training "
            "copies it again (nix run does)."
        )
    unnamed = [one for one in left if one.corpus is None]
    if unnamed:
        found.append(
            f"Note: the corpus of {named(unnamed)} is not one path of the store that its stages depend on, "
            "so it gets no link. Keep that corpus yourself for as long as its stages are being built."
        )

    jobs = max_jobs() if len(left) > 1 else None
    if jobs is not None and jobs < len(left):
        found.append(
            f"Note: Nix runs {count(jobs, 'build')} at a time here (max-jobs), so the {len(left)} feature sets "
            "that are left are not all extracted side by side. They are with "
            f"NIX_CONFIG='max-jobs = {len(left)}' in front of the command."
        )

    # What keeps the feature sets of another training in the store: the
    # folders of its feature sets, and the links that Nix wrote when it was
    # built. Nothing else in the folder is spoken of: it keeps nothing.
    ours = {one.name for one in sets}
    results = result_links(roots, sets)
    others, replaced = [], []
    try:
        names = sorted(os.listdir(roots))
    except OSError:
        names = []
    for name in names:
        path = os.path.join(roots, name)
        if os.path.islink(path):
            if re.fullmatch(r"feature-set(-[1-9][0-9]*)?", name) and into_the_store(path, store):
                if path not in results:
                    # Nix numbered it for a run with more feature sets.
                    others.append(name)
                elif os.readlink(path) != sets[results.index(path)].stages[-1].out:
                    others.append(name)
                    replaced.append(name)
        elif name not in ours and os.path.isdir(path) and holds_links(path, store):
            others.append(name)
    if others:
        found.append(
            f"Note: {count(len(others), 'name')} in {roots} {'is' if len(others) == 1 else 'are'} not of this "
            "training (another training, or this one before its corpus or its settings changed): "
            f"{', '.join(others)}. What their links lead to stays in the store, tens of gigabytes for a large "
            "corpus. Delete them when those features are no longer needed."
            + (
                f" Nix writes {listed(replaced)} anew only when this run has built every feature set; until "
                f"then {'it keeps' if len(replaced) == 1 else 'they keep'} what {'it leads' if len(replaced) == 1 else 'they lead'} to."
                if replaced
                else ""
            )
        )
    return found


def as_made(roots: str, file: str, sets: list[FeatureSet]) -> bool:
    """Whether every link that was made before the build is under its name
    and leads where it was made to lead: the link to the file of the feature
    sets, and the links of every feature set.

    The folder can have got another name while Nix built, or be gone, or a
    link in it. Only the names are read. Whether Nix still has each link on
    record, they do not show (Nix forgets one that it does not find when it
    looks at its roots, also where the folder is back since), and Nix is
    not asked here: the last look is what has it record the links anew.

    A name that cannot be read says nothing of the link under it (a folder
    that may not be entered any more, a disk that fails). So only the
    errors that say that no link is under the name count as that, and every
    other one is passed on.
    """
    try:
        return os.readlink(os.path.join(roots, "sets.json")) == file and all(
            os.readlink(link.path) == link.out for one in sets for link in one.links
        )
    except OSError as error:
        # No such name; a name on the way to it that is no folder, or that
        # leads in a circle; a name that is no symbolic link.
        if error.errno in (errno.ENOENT, errno.ENOTDIR, errno.ELOOP, errno.EINVAL):
            return False
        raise


def of_the_links(roots: str, file: str, sets: list[FeatureSet], then: str) -> str:
    """What the program says of the links that were made before the build
    where it ends without the last look, or before that look is through:
    that they are in place, with `then` behind it, where it finds each under
    its name; that it could not read them, where it could not; and else what
    it found, and what to do about it."""
    try:
        made = as_made(roots, file, sets)
    except OSError as error:
        return (
            f"Whether the links that were made before the build are in place is not known: {error.filename} cannot "
            f"be read ({error.strerror}). A garbage collection that cannot read a link keeps nothing by it. Once "
            "the links can be read again, run the same command: it says how far the feature sets are, and "
            "continues."
        )
    if made:
        return "The links that were made before the build are in place" + then
    return (
        f"The links that were made before the build are no longer all under {roots}, and a link that is not there "
        "keeps nothing. Run the same command before the next garbage collection: it makes every link anew, says "
        "how far the feature sets are, and continues."
    )


def main(words: list[str]) -> int:
    global building, settled, watched

    # A signal that the caller had ignored stays ignored: nohup and a
    # shell's background jobs rely on it. No Nix is in the program's group,
    # so such a signal does not reach the Nix that is started either. What
    # the first lines of this file noted stays noted.
    for number in SIGNALS:
        if signal.getsignal(number) is not signal.SIG_IGN:
            signal.signal(number, on_signal)
    signal.signal(signal.SIGWINCH, on_resize)

    file, roots = arguments(words)
    store = os.path.dirname(file)
    # The name a collection finds the links under must stay theirs: the
    # folder as it lies on the disk, not a link that leads to it. A name
    # that is not given in full is counted from the folder the command was
    # started in, and the system has no name for that one where it was
    # removed since (a terminal that is still open in a work tree which was
    # deleted), or where a folder above it may not be read.
    try:
        roots = os.path.realpath(roots)
    except OSError as error:
        raise Refused(
            2,
            f"The folder {roots} cannot be used: it is named from the folder this command was started in, and "
            + (
                "that folder is gone."
                if isinstance(error, FileNotFoundError)
                else f"the system does not say which folder that is ({error.strerror})."
            )
            + " Name it in full, or start the command in another folder.",
        ) from None
    sets = read_sets(file, roots)

    blocked = in_the_way(roots, store, sets)
    if blocked:
        raise Refused(
            2,
            f"{count(len(blocked), 'name')} in {roots} {'is' if len(blocked) == 1 else 'are'} in the way. "
            f"mww-features writes a link under each, and what is there is not a link into {store}:\n"
            + "\n".join(f"  {line}" for line in blocked)
            + "\nMove them away and run the same command again, or name another folder with --roots.",
        )

    stop_if_interrupted()
    # Every folder before the first link. One that cannot be made is refused
    # as a name in the way is: before Nix is asked for anything, and not
    # when it has made the links of the feature sets before this one.
    for folder in [roots, *(one.folder for one in sets)]:
        try:
            os.makedirs(folder, exist_ok=True)
        except OSError as error:
            raise Refused(2, f"The folder {folder} cannot be used: {error.strerror}.") from None

    say(f"mww-features: {count(len(sets), 'feature set')}, links in {roots}")
    link_to_built(os.path.join(roots, "sets.json"), file)
    # The file names the corpus of a feature set by its place and by the
    # derivation that builds it, and it is written from text, which gives
    # the name of that derivation's output and not the hash in front of it
    # (corpusOf in nix/feature-sets.nix). So Nix is asked what each of
    # those derivations builds, before a link of a feature set is made, and
    # behind the link to the file: that one keeps the derivations in the
    # store while Nix reads them. A place that the derivation named with it
    # does not build is not what the stages depend on, whatever another
    # derivation of the file builds: nothing that is made from it keeps it
    # in the store, and no build of that derivation brings it back. Such a
    # feature set is one whose corpus is no single path from here on: no
    # link `corpus`, and the note of that.
    builds: dict[str, set[str]] = {}
    for index, one in enumerate(sets):
        if one.corpus is None or one.corpus.derivation is None:
            continue
        if one.corpus.derivation not in builds:
            builds[one.corpus.derivation] = outputs_of(one.corpus.derivation)
        if one.corpus.out not in builds[one.corpus.derivation]:
            sets[index] = one._replace(corpus=None)
    outs = list(dict.fromkeys(link.out for one in sets for link in one.links))
    missing = not_built(outs)
    for one in sets:
        for link in one.links:
            stop_if_interrupted()
            if link.out in missing:
                reserve(link.path, link.out, file)
            else:
                link_to_built(link.path, link.out)
    # The links and Nix's records of them are on the disk before the first
    # stage can end.
    os.sync()

    for one in sets:
        say(f"── feature set {one.number} of {len(sets)} · {one.name}: {state_of(one, missing)}")
    say(*notes(roots, store, sets, missing))
    stop_if_interrupted()
    if any(one.stages[-1].out in missing for one in sets):
        # What is not promised is said: a collection that is under way when
        # a stage is finished may have read the links before, and the
        # docstring of this file says when it keeps that stage all the same.
        # And the line speaks of the stages alone. A corpus that Nix builds
        # in this run is no stage, and the pieces that speech is generated
        # in have no links: a collection that starts after an interruption
        # removes the ones that were finished, as the note of a corpus that
        # no hash fixes says above this line. Of the stages it names no
        # number for the collection that is running: that one can take
        # every stage that was finished since it started.
        say(
            "Every link is in place: a garbage collection that starts after a stage is finished keeps that "
            "stage. Of the stages, an interruption loses at most the one in progress of each feature set; only a "
            "garbage collection that is running at that moment can also take stages that were finished since it "
            "started. The same command continues after the last stage that is in the store."
        )

    # Never without something to build: `nix build` alone takes the flake of
    # the folder it is run in. read_sets() gives at least one feature set.
    command = ["nix", "build", "--keep-going", "-L", "--out-link", os.path.join(roots, "feature-set")]
    command += [f"{one.stages[-1].derivation}^out" for one in sets]
    watched = (sets, [out for out in outs if out in missing])
    try:
        building = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=sys.stderr, start_new_session=True)
    except (FileNotFoundError, NotADirectoryError):
        raise Refused(1, "nix is not on PATH. mww-features runs the Nix of this machine.") from None
    except OSError as error:
        raise Refused(1, f"nix could not be started: {error.strerror}.") from None
    # A signal that arrived while Nix was being started found none to be
    # passed on to. (One that arrives at this very line has been sent to
    # that Nix by the handler, and deliver() does not send it a second
    # time, unless it is SIGQUIT: that one ends Nix wherever it is, sent
    # once or twice.)
    for number in list(received):
        deliver(building, number)
    status = building.wait()

    # The last look: Nix links every output of the feature sets that is in
    # the store once more, what was there before the run as well as what
    # the run finished. For the newest one of a feature set that can be what
    # keeps it through a collection that is under way (early_look says why),
    # where no early look was taken or one was stopped. For all of them it
    # is what has Nix record the link again where Nix has lost its record
    # since the link was made: it forgets a link that it does not find when
    # it looks at its roots (the folder was away at that moment), and it
    # has none of a link that lies under another name by now (the folder
    # was renamed: Nix then makes it anew for these links). The signals
    # that arrived up to here are settled: they were for the Nix that
    # built, and that Nix has ended. One that is noted from here on ends the
    # command that runs, and the look stops there (the second SIGHUP is not
    # noted: on_signal() says why). After SIGQUIT no look is taken.
    settled = len(received)
    # Where the look is left out, or is not taken to its end, the program
    # says of the links from before the build what it finds under their
    # names at that moment (of_the_links).
    if signal.SIGQUIT in received[:settled]:
        say(
            "Ended by SIGQUIT, without the last look at the links. "
            + of_the_links(roots, file, sets, "; the same command says how far the feature sets are, and continues.")
        )
        return status_of_the_signals()

    def cut_short() -> int:
        """What is said in place of how far the feature sets are: nobody
        looked to the end."""
        say(
            f"Interrupted{' again' if settled else ''} during the last look at the links, which was not "
            "completed. "
            + of_the_links(roots, file, sets, "; the same command says how far the feature sets are, and continues.")
        )
        return status_of_the_signals()

    try:
        still = not_built(outs)
    except Refused as refusal:
        # A Nix that the signal ended has not failed by itself.
        if len(received) > settled:
            return cut_short()
        say(
            str(refusal),
            "So how far the feature sets are is not known. "
            + of_the_links(roots, file, sets, "; the same command says it, and continues."),
        )
        return status_of_the_signals() if received else 1
    trouble = None
    # A run that found every output in the store had nothing to build, and
    # Nix made each of the links a moment ago: no second pass for that one.
    there = (set(outs) - still) if missing else set()
    # The newest of each feature set first: it is the one that a collection
    # under way may not have seen.
    finished = [
        link
        for round_ in itertools.zip_longest(*([link for link in reversed(one.links) if link.out in there] for one in sets))
        for link in round_
        if link is not None
    ]
    for link in finished:
        if len(received) > settled:
            return cut_short()
        if link is finished[0]:
            say(
                f"Linking the {count(len(finished), 'output')} that {'is' if len(finished) == 1 else 'are'} in the "
                "store once more …"
            )
        try:
            link_to_built(link.path, link.out)
        except Refused as refusal:
            if len(received) > settled:
                return cut_short()
            trouble = str(refusal)
            break

    left = [one for one in sets if one.stages[-1].out in still]
    if trouble is None:
        for one in sets:
            say(f"── feature set {one.number} of {len(sets)} · {one.name}: {state_of(one, still)}")
    else:
        # How far the feature sets are was asked before the look, and the
        # look has just shown that the answer may not hold any more: the
        # output of the link that Nix did not make was among those in the
        # store. So no line says how far a feature set is. What is said
        # below of a feature set that was not built, and of what stopped in
        # it, is about the build that has ended, and holds as it was.
        say(
            trouble,
            "How far the feature sets are is not said here: the output of that link was in the store a moment "
            "before and may be gone. " + of_the_links(roots, file, sets, ". Run the same command again."),
        )
    if status == 0 and not left and trouble is None:
        say(f"{'The feature set is' if len(sets) == 1 else f'All {len(sets)} feature sets are'} built.")
        if not write_out("".join(f"{one.stages[-1].out}\n" for one in sets)):
            say("The store paths could not be written to stdout.")
            return 1
        return 0
    # What is said of the stages that are in the store rests on links that
    # Nix made a moment ago: in the last look, or before the build in a run
    # that found every output in the store and so linked nothing a second
    # time. Where Nix did not make one of the links of the look, the look
    # has not shown that: the output of that link may be gone.
    kept = (
        " Every stage that is in the store now is kept by its link, and the same command continues after the last "
        "of them."
        if trouble is None
        else ""
    )
    if received:
        # Not "the stage in progress", and not "at most one stage": beside a
        # Nix that an earlier run left building, the Nix of this run was
        # building nothing, and the stage goes on being built there; and
        # what it was building can be a corpus, which is no stage.
        say("Interrupted: what the Nix of this run was building is lost." + kept)
        return status_of_the_signals()
    if left:
        say("Not every feature set is built; Nix says why above." + kept)
        for one in left:
            # What Nix builds next for this feature set, which is what
            # stopped: the first output that is missing and that something
            # builds, among the corpus, the plan and the stages behind the
            # last stage that is in the store. Nix builds on from that
            # stage, whatever became of the ones before it. The corpus is
            # among them because its own derivation can be what stopped.
            last = max((index for index, stage in enumerate(one.stages) if stage.out not in still), default=-1)
            ahead = [link for link in (one.corpus, one.plan) if link is not None] + one.stages[last + 1:]
            first = next(link for link in ahead if link.out in still and link.derivation is not None)
            say(f"  The log of what stopped in feature set {one.number}, if it was started: nix log {first.derivation}")
        try:
            free = shutil.disk_usage(store).free
            say(f"  Free room on the volume of {store}: {free / 1e9:.1f} GB.")
        except OSError:
            pass
    elif trouble is None:
        say(f"Every feature set is built, and Nix ended with the status {status}; it says why above.")
    return 1


if __name__ == "__main__":
    open_streams()
    try:
        ended = main(sys.argv[1:])
    except Refused as refusal:
        if str(refusal):
            say(str(refusal))
        ended = refusal.status
    # Python takes the handlers away while it ends, and a signal in those
    # last moments would end the program in place of the status that says
    # what became of the run. From here on there is nothing left to pass a
    # signal on to.
    for number in SIGNALS:
        signal.signal(number, signal.SIG_IGN)
    sys.exit(ended)
