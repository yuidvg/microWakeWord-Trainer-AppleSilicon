#!/usr/bin/env python3
"""Check that a `fetched` bundle holds everything later builds take from the network.

    check-fetched.py FETCHED DERIVATION.drv [DERIVATION.drv ...]

FETCHED is a built bundle (packages.<system>.fetched, or mkTraining's
`fetched`): its /nix/store path or a link to it. Each DERIVATION is something
to be built later without the network, for example

    nix path-info --derivation .#speech

The script answers, without building anything: if /nix/store held only the
bundle and what it refers to, what would Nix have to do to build each
derivation? Building stages from what is there is expected, and they are
listed. Three things are not, and make the exit status 1:

  a download  a fixed-output derivation, which is fetched from the network
  a package   something Nix would ask a binary cache for, because the
              sources to build it from are not there either
  a stage a binary cache is asked for first
              a derivation that does not say allowSubstitutes = false. Nix
              asks the binary caches for it before it builds it, even when
              everything it is built from is there, and when they cannot be
              reached it stops with "unable to download ... .narinfo"
              instead of building. This project's stages and programs say
              allowSubstitutes = false. A derivation of your own between
              the bundle and a training needs it too (runCommandLocal sets
              it), or every build needs --offline.

The third is what Nix does with its defaults: `substitute` on, `fallback`
and `always-allow-substitutes` off. It also depends on what Nix remembers.
Nix keeps its record of a cache for a week after reading the cache's
nix-cache-info, and without a record it leaves an unreachable cache out
with a warning and builds. So the build stops on a machine that fetched the
bundle within the week, and may go through on one that was offline longer.

Derivations are what is counted. Several can carry one name: the stages of
two corpora do, and many downloads are named `source`. Such a name is printed
once in its list, with the number of the listed derivations that carry it.
Two derivations that fetch one and the same file count as two downloads.

What the bundle refers to is also what a garbage collection keeps while a
link to the bundle exists, so the same answer holds after a collection.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

STORE = "/nix/store/"


def base(path: str) -> str:
    return path.rsplit("/", 1)[-1]


def graph(derivation: str) -> dict[str, dict]:
    shown = json.loads(
        subprocess.run(
            ["nix", "derivation", "show", "--recursive", derivation],
            check=True, capture_output=True, text=True,
        ).stdout
    )
    return {base(name): found for name, found in shown.get("derivations", shown).items()}


def output_paths(found: dict) -> dict[str, str | None]:
    """Output name → store path; None when the derivation does not fix it."""
    paths = {}
    for name, output in found["outputs"].items():
        path = output.get("path") or found.get("env", {}).get(name)
        paths[name] = STORE + base(path) if path else None
    return paths


def fixed_output(found: dict) -> bool:
    return any("hash" in output for output in found["outputs"].values())


def local_only(found: dict) -> bool:
    """Whether the derivation says it is never taken from a binary cache.

    This project's stages and programs say so (allowSubstitutes = false);
    nixpkgs packages do not. A derivation carries its attributes either as
    JSON (structuredAttrs), where the value is false, or as environment
    strings, where Nix reads "1" as true and anything else as false; false is
    written "". The derivation file holds the JSON as the environment string
    `__json`, and a Nix that shows it that way is read too.
    """
    environment = found.get("env", {})
    structured = found.get("structuredAttrs")
    if structured is None and "__json" in environment:
        structured = json.loads(environment["__json"])
    if structured is not None:
        return structured.get("allowSubstitutes", True) is False
    return environment.get("allowSubstitutes", "1") != "1"


def missing(drvs: dict[str, dict], root: str, present: set[str]):
    """What building `root` needs beyond `present`: (stages, downloads, packages, asked).

    stages     derivations Nix builds itself without asking a binary cache;
               listed whether or not their inputs are complete
    downloads  fixed-output derivations a stage takes directly
    packages   derivations Nix would ask a binary cache for, because they
               cannot be built from what is present: some source below them
               is missing. Named once, at the top, not source by source.
    asked      derivations that can be built from what is present, but do
               not say allowSubstitutes = false: Nix asks a binary cache for
               them before it builds them, and stops when none can be
               reached. `root` is named here whenever it does not say so,
               and what it lacks is still listed under the other three.

    Each of the four is a sorted list with one name for every derivation, so
    a name that two derivations carry is in it twice.
    """

    def inputs(name: str):
        found = drvs[name]
        wanted = found["inputs"]["drvs"] if "inputs" in found else found["inputDrvs"]
        for dependency, outputs in wanted.items():
            if isinstance(outputs, dict):
                outputs = outputs.get("outputs")
            yield base(dependency), tuple(sorted(outputs or output_paths(drvs[base(dependency)])))
        # A program that builds stages when it runs (mww-speech) carries their
        # derivations as files, not as inputs. They are what it will build, so
        # they are examined like inputs: all of their outputs.
        sources = found["inputs"]["srcs"] if "inputs" in found else found["inputSrcs"]
        for source in sources:
            if source.endswith(".drv") and base(source) in drvs:
                yield base(source), tuple(sorted(output_paths(drvs[base(source)])))

    def lacking(name: str, outputs: tuple[str, ...]) -> bool:
        paths = output_paths(drvs[name])
        return not all(paths[output] in present for output in outputs)

    def lacking_inputs(name: str):
        return [(dependency, outputs) for dependency, outputs in inputs(name) if lacking(dependency, outputs)]

    known: dict[str, bool] = {}

    def needs_download(name: str) -> bool:
        """Whether building `name` reaches a fixed-output derivation that is lacking."""
        if name not in known:
            known[name] = fixed_output(drvs[name]) or any(
                needs_download(dependency) for dependency, _ in lacking_inputs(name)
            )
        return known[name]

    # Collected by derivation, not by the name it carries: the stages of two
    # corpora share their names, and each of them is built. In sets, because
    # a derivation is reached once for every choice of its outputs.
    stages, downloads, packages, asked = set(), set(), set(), set()
    seen = set()
    stack = [(root, tuple(sorted(output_paths(drvs[root]))))]
    while stack:
        name, outputs = stack.pop()
        if (name, outputs) in seen or not lacking(name, outputs):
            continue
        seen.add((name, outputs))
        found = drvs[name]
        if fixed_output(found):
            downloads.add(name)
            continue
        if local_only(found):
            stages.add(name)
        elif name != root and needs_download(name):
            packages.add(name)
            continue
        else:
            asked.add(name)
        # Built here, now or once it says allowSubstitutes = false: what it
        # is built from is examined either way.
        stack.extend(lacking_inputs(name))
    return tuple(sorted(drvs[name]["name"] for name in kind) for kind in (stages, downloads, packages, asked))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("fetched", type=Path)
    parser.add_argument("derivations", nargs="+")
    args = parser.parse_args()

    bundle = str(args.fetched.resolve())
    present = set(
        subprocess.run(
            ["nix-store", "--query", "--requisites", bundle], check=True, capture_output=True, text=True
        ).stdout.split()
    )
    print(f"{bundle} and what it refers to: {len(present)} store paths")
    complete = True
    for derivation in args.derivations:
        stages, downloads, packages, asked = missing(graph(derivation), base(derivation), present)
        print(f"\n{derivation}")
        print(f"  stages to build: {len(stages)}")
        # One line for a name, not for a derivation: every corpus has the
        # same feature stages, and the list would repeat for each.
        for name, count in Counter(stages).items():
            print(f"    {name}" if count == 1 else f"    {name} ({count} derivations)")
        for name, count in Counter(downloads).items():
            kind = "a download" if count == 1 else f"{count} downloads"
            print(f"  NOT IN THE BUNDLE: {name} ({kind})")
        for name, count in Counter(packages).items():
            several = "" if count == 1 else f"{count} derivations, each "
            print(
                f"  NOT IN THE BUNDLE: {name} ({several}from a binary cache, "
                "or built from sources that are missing too)"
            )
        for name, count in Counter(asked).items():
            several, it = ("", "it") if count == 1 else (f"{count} derivations; ", "them")
            print(
                f"  NOT BUILT OFFLINE AS IT IS: {name} ({several}Nix asks a binary cache for {it} first and stops "
                f"when none can be reached: give {it} allowSubstitutes = false, as runCommandLocal does, "
                "or build with --offline)"
            )
        if downloads or packages or asked:
            complete = False
        else:
            print("  nothing else is needed")
    return 0 if complete else 1


if __name__ == "__main__":
    raise SystemExit(main())
