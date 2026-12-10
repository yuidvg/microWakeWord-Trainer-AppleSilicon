#!/usr/bin/env python3
"""Rewrite recordings as 16 kHz mono 16-bit PCM WAV files.

microwakeword's Clips measures clip durations with Python's `wave` module and
assumes every file in a folder has the parameters of the first one. `wave`
reads integer PCM only, so a 32-bit float WAV stops feature extraction, and a
folder that mixes sample rates gets wrong durations. Recordings come from
phones, DAWs and device captures in every WAV encoding, so they are converted
once here instead of asking the user to prepare them.

With --split-seconds, a recording longer than that is written as consecutive
pieces. make_features.py only uses clips shorter than five seconds; a long
recording of speech that must not wake the device would otherwise be left out
of training without any message.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

SAMPLE_RATE = 16000
# make_features.py builds every Clips with max_clip_duration_s=5 and keeps
# clips strictly shorter than that.
MAX_USED_SECONDS = 5.0
# A final piece shorter than this holds too little audio to be a useful clip.
MIN_PIECE_SECONDS = 0.25


def piece_bounds(sample_count: int, piece_samples: int, min_samples: int) -> list[tuple[int, int]]:
    """Consecutive [start, end) ranges covering sample_count samples."""
    if sample_count <= piece_samples:
        return [(0, sample_count)]
    bounds = [
        (start, min(start + piece_samples, sample_count))
        for start in range(0, sample_count, piece_samples)
    ]
    if bounds[-1][1] - bounds[-1][0] < min_samples:
        bounds.pop()
    return bounds


def convert(input_dir: Path, output_dir: Path, split_seconds: float | None) -> dict[str, int]:
    import librosa
    import soundfile

    sources = sorted(path for path in input_dir.iterdir() if path.suffix == ".wav" and path.is_file())
    output_dir.mkdir(parents=True, exist_ok=True)
    written = 0
    split = 0
    too_long: list[str] = []
    for source in sources:
        try:
            samples, _ = librosa.load(str(source), sr=SAMPLE_RATE, mono=True)
        except Exception as error:
            raise SystemExit(f"❌ Cannot read {source.name}: {error}") from error
        if len(samples) == 0:
            raise SystemExit(f"❌ {source.name} holds no audio")
        if split_seconds is None:
            bounds = [(0, len(samples))]
            if len(samples) >= MAX_USED_SECONDS * SAMPLE_RATE:
                too_long.append(source.name)
        else:
            bounds = piece_bounds(
                len(samples),
                int(split_seconds * SAMPLE_RATE),
                int(MIN_PIECE_SECONDS * SAMPLE_RATE),
            )
            split += len(bounds) > 1
        for index, (start, end) in enumerate(bounds):
            name = source.name if len(bounds) == 1 else f"{source.stem}-{index:04d}.wav"
            soundfile.write(
                str(output_dir / name),
                samples[start:end].clip(-1.0, 1.0),
                SAMPLE_RATE,
                subtype="PCM_16",
            )
            written += 1
    if too_long:
        print(
            f"⚠️ {len(too_long)} recording(s) are {MAX_USED_SECONDS:g} s or longer and will not be "
            "used for training: " + ", ".join(too_long),
            file=sys.stderr,
        )
    return {
        "recordings": len(sources),
        "files": written,
        "split": split,
        "too_long": len(too_long),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path, help="Folder with *.wav recordings")
    parser.add_argument("--output", required=True, type=Path, help="Folder to write, created if missing")
    parser.add_argument(
        "--split-seconds",
        type=float,
        default=None,
        help="Write a longer recording as consecutive pieces of this length",
    )
    args = parser.parse_args()
    if args.split_seconds is not None and not 0 < args.split_seconds < MAX_USED_SECONDS:
        parser.error(f"--split-seconds must be above 0 and below {MAX_USED_SECONDS:g}")
    result = convert(args.input, args.output, args.split_seconds)
    print(
        f"✅ {result['recordings']} recording(s) written as {result['files']} "
        f"16 kHz mono PCM16 file(s); {result['split']} split, {result['too_long']} too long"
    )


if __name__ == "__main__":
    main()
