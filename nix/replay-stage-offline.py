#!/usr/bin/env python3
"""Run the builder of already-built stages again with the network blocked.

    replay-stage-offline.py DERIVATION.drv [DERIVATION.drv ...]

A stage that was built by Nix is run a second time outside Nix: the same
builder, arguments and environment, but under a macOS sandbox profile that
denies all IP traffic, and with its output in a scratch folder. If every
stage still succeeds, none of them needs the network.

Every stage named is run in full, so replaying a speech piece generates that
piece again and replaying a training stage trains that stretch again. Name a
small corpus, or one piece per engine.

Why outside Nix: a Nix build on macOS cannot be put under a second sandbox
profile, and for /nix/store the builder is started by the daemon, out of
reach of the caller. The stages' inputs must exist, so build them first.
A replay runs as the calling user; the daemon runs /nix/store builds as a
build user.

For stages in a private store, pass the store as for nix:
    --store 'local?store=DIR/store&state=DIR/state&log=DIR/log'
Their scratch folder is then DIR/state/replay, so that what a replay derives
from recordings stays inside the private store's folder.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
from pathlib import Path
from urllib.parse import unquote

SANDBOX = "/usr/bin/sandbox-exec"
PROFILE = "(version 1)(allow default)(deny network* (remote ip))(deny network* (local ip))"

# Exit status 0: connected. 3: the kernel refused the attempt.
PROBE = """
import socket, sys
try:
    socket.create_connection(("127.0.0.1", int(sys.argv[1])), 3).close()
except PermissionError:
    sys.exit(3)
"""


def check_profile() -> str | None:
    """Return why the profile cannot be relied on, or None if it blocks.

    The same connection to a listener of our own must succeed without the
    profile and be refused under it. Nothing outside this Mac is contacted.
    """
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        probe = [sys.executable, "-c", PROBE, str(listener.getsockname()[1])]
        if subprocess.run(probe).returncode != 0:
            return "a local connection failed even without the sandbox profile"
        blocked = subprocess.run([SANDBOX, "-p", PROFILE, *probe], capture_output=True, text=True)
    if blocked.returncode == 3:
        return None
    if blocked.returncode == 0:
        return "the sandbox profile did not block a local connection"
    # sandbox-exec refuses to start inside another sandbox, for one.
    message = blocked.stderr.strip().splitlines()[-1:] or ["no message"]
    return f"the check under the sandbox profile did not run (exit {blocked.returncode}: {message[0]})"


def store_parameters(store: str | None) -> dict[str, str]:
    """The settings in a store address, read the way Nix reads them.

    Nix splits the query at "&", each part at its first "=", and decodes
    %XX. It does not turn "+" into a space, which a form decoder would do.
    """
    if not store or "?" not in store:
        return {}
    parameters = {}
    for part in store.split("?", 1)[1].split("&"):
        name, separator, value = part.partition("=")
        name = unquote(name)
        if separator and name not in parameters:
            parameters[name] = unquote(value)
    return parameters


def scratch_parent(store: str | None, configured: Path | None) -> Path:
    if configured:
        return configured
    if not store:
        return Path("/private/tmp")
    state = store_parameters(store).get("state")
    if not state:
        raise SystemExit(
            "--store names no state= folder to keep the scratch files in; pass --scratch DIR "
            "with a folder that may hold what the stages derive from recordings."
        )
    return Path(state) / "replay"


def derivation(path: str, store: str | None) -> dict:
    command = ["nix", "derivation", "show", path]
    if store:
        command += ["--store", store]
    shown = json.loads(subprocess.run(command, check=True, capture_output=True, text=True).stdout)
    shown = shown.get("derivations", shown)
    (found,) = shown.values()
    return found


def builder_environment(found: dict, scratch: Path, build: Path, store_dir: str) -> dict[str, str]:
    """The environment Nix gives a builder, in the order Nix sets it."""
    environment = {
        "PATH": "/path-not-set",
        "HOME": "/homeless-shelter",
        "NIX_STORE": store_dir,
        "NIX_BUILD_CORES": str(os.cpu_count() or 1),
    }
    environment.update(found["env"])
    for name in found["env"].get("passAsFile", "").split():
        value_file = build / f".attr-{name}"
        value_file.write_text(environment.pop(name, ""))
        environment[f"{name}Path"] = str(value_file)
    for name in found["outputs"]:
        environment[name] = str(scratch / name)
    environment.update(dict.fromkeys(("NIX_BUILD_TOP", "TMPDIR", "TEMPDIR", "TMP", "TEMP", "PWD"), str(build)))
    environment.update({"NIX_LOG_FD": "2", "TERM": "xterm-256color"})
    return environment


def replay(path: str, store: str | None, parent: Path, keep: bool) -> bool:
    found = derivation(path, store)
    if "structuredAttrs" in found:
        raise SystemExit(f"{path} uses structured attributes, which this script does not replay")
    parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    scratch = Path(tempfile.mkdtemp(prefix="mww-offline-", dir=parent))
    try:
        build = scratch / "build"
        build.mkdir()
        store_dir = store_parameters(store).get("store", "/nix/store")
        print(f"=== {path}", flush=True)
        result = subprocess.run(
            [SANDBOX, "-p", PROFILE, found["builder"], *found["args"]],
            env=builder_environment(found, scratch, build, store_dir),
            cwd=build,
            stdin=subprocess.DEVNULL,
        )
        passed = result.returncode == 0 and all((scratch / name).exists() for name in found["outputs"])
        print(f"=== {'OK' if passed else 'FAILED'} (exit {result.returncode}): {path}", flush=True)
        return passed
    finally:
        if keep:
            print(f"    kept {scratch}", flush=True)
        else:
            subprocess.run(["chmod", "-R", "u+w", str(scratch)], check=False)
            shutil.rmtree(scratch, ignore_errors=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--store", help="Nix store URL of a private store")
    parser.add_argument("--scratch", type=Path, help="folder for the replays' working files and outputs")
    parser.add_argument("--keep", action="store_true", help="keep the scratch folders")
    parser.add_argument("derivations", nargs="+")
    args = parser.parse_args()
    problem = check_profile()
    if problem:
        print(f"Nothing was checked: {problem}.", file=sys.stderr)
        return 2
    parent = scratch_parent(args.store, args.scratch)
    failed = [path for path in args.derivations if not replay(path, args.store, parent, args.keep)]
    if failed:
        print("Failed with the network blocked:\n  " + "\n  ".join(failed), file=sys.stderr)
        return 1
    print(f"All {len(args.derivations)} stage(s) ran with the network blocked.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
