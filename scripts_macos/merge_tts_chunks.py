#!/usr/bin/env python3
"""Join speech-corpus pieces into one folder of numbered clips.

    merge_tts_chunks.py --output DIR [--expect COUNT] PIECE [PIECE ...]

Each PIECE is an output folder of tts_generate_samples.py: clips named
0.wav, 1.wav, … and .generation_manifest.json. The clips are numbered on in
the order the pieces are given. A clip whose bytes already occurred in an
earlier piece is left out, as tts_generate_samples.py does within one run.

With --expect the join fails unless it ends with exactly COUNT clips, and
says which piece was short or repeated a clip.

The joined folder stands alone: it holds the clips themselves and names the
pieces without their /nix/store hash, so Nix does not keep the pieces alive
for it. On APFS the clips are cloned, not copied, so while the pieces exist
the joined folder takes no additional space.
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
import re
import shutil
import sys
from pathlib import Path


def cloner():
    """Return copy(source, destination): a copy-on-write clone where possible."""
    try:
        clonefile = ctypes.CDLL(None, use_errno=True).clonefile
    except (AttributeError, OSError):
        return shutil.copyfile
    clonefile.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint32]

    def copy(source: Path, destination: Path) -> None:
        if clonefile(str(source).encode(), str(destination).encode(), 0) != 0:
            shutil.copyfile(source, destination)

    return copy


def clips_of(piece: Path) -> list[Path]:
    return sorted(piece.glob("*.wav"), key=lambda path: int(path.stem))


STORE_HASH = re.compile(r"^[0-9a-df-np-sv-z]{32}-")


def piece_name(piece: Path) -> str:
    """The piece's folder name without the hash of a /nix/store path.

    Nix scans a build's output for the hashes of its inputs and keeps every
    input it finds alive as long as the output exists.
    """
    return STORE_HASH.sub("", piece.resolve().name)


def in_the_way(path: Path) -> Path:
    """The nearest name above `path` that is there."""
    return next(parent for parent in path.parents if os.path.lexists(parent))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--expect", type=int, help="fail unless the joined folder holds this many clips"
    )
    parser.add_argument("pieces", type=Path, nargs="+")
    args = parser.parse_args()

    try:
        args.output.mkdir(parents=True)
    except (FileExistsError, NotADirectoryError):
        if os.path.lexists(args.output):
            # Clips an earlier join left there would pass for clips of this one.
            print(f"{args.output} is already there. The join writes a new folder only.", file=sys.stderr)
        else:
            # The same error stands for a name above the output: a file, or a
            # link that leads nowhere.
            print(f"{args.output} cannot be made: {in_the_way(args.output)} is there and is no folder.", file=sys.stderr)
        return 1
    copy = cloner()
    seen: set[str] = set()
    duplicates = 0
    pieces = []
    count = 0
    for piece in args.pieces:
        manifest = json.loads((piece / ".generation_manifest.json").read_text(encoding="utf-8"))
        first = count
        clips = clips_of(piece)
        repeated = 0
        for clip in clips:
            digest = hashlib.sha256(clip.read_bytes()).hexdigest()
            if digest in seen:
                repeated += 1
                continue
            seen.add(digest)
            destination = args.output / f"{count}.wav"
            copy(clip, destination)
            destination.chmod(0o644)
            count += 1
        duplicates += repeated
        pieces.append(
            {
                "source": piece_name(piece),
                "clips": [first, count],
                "found": len(clips),
                "duplicates_left_out": repeated,
                "signature": manifest.get("signature"),
                "actual_counts": manifest.get("actual_counts"),
                "qa": manifest.get("qa"),
            }
        )
    if args.expect is not None and count != args.expect:
        print(f"Expected {args.expect} clip(s), joined {count}.", file=sys.stderr)
        for entry in pieces:
            requested = (entry["signature"] or {}).get("samples")
            if entry["duplicates_left_out"] or (requested is not None and entry["found"] != requested):
                print(
                    f"  {entry['source']}: {entry['found']} clip(s)"
                    + (f" of {requested} requested" if requested is not None else "")
                    + f", {entry['duplicates_left_out']} of them already in an earlier piece",
                    file=sys.stderr,
                )
        return 1
    if count == 0:
        # Before anything is recorded: the folder must not look like a finished join.
        print("No clips to join.", file=sys.stderr)
        return 1
    (args.output / ".generation_manifest.json").write_text(
        json.dumps(
            {"samples": count, "duplicates_left_out": duplicates, "pieces": pieces},
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"Joined {len(args.pieces)} piece(s) into {count} clip(s); left out {duplicates} duplicate(s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
