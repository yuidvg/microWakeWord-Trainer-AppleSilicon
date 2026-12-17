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

Without --split-seconds a recording is written whole, whatever its length: a
recording of the wake word is one utterance, and a piece of one is not an
example of it. Whether such a file is short enough to be used is not judged
during the conversion. trim_silence.py cuts the silence at its end afterwards
and the features are taken from what is left, so a file that is long only
because of that silence is used.

--report-long DIR is that judgement, made on the files as they are after the
trimming. It converts nothing: it names the files that are still five seconds
or longer, and stops when that is every file, because the model would then be
trained without the recordings and nothing would say so.

Recorders also differ in how they spell the extension (ZOOM0001.WAV). Feature
extraction looks for *.wav in lowercase only, so every file is written with
that extension, whatever the recording's own.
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


def recordings_in(folder: Path) -> list[Path]:
    """The WAV files directly inside folder, whatever the case of their extension.

    Stops when there is none. A stage that went on would be recorded as built,
    and the model would be trained without the recordings somebody passed.
    """
    if not folder.is_dir():
        raise SystemExit(f"❌ {folder} is not a folder; name the folder that holds the recordings")
    recordings = sorted(
        path for path in folder.iterdir() if path.suffix.lower() == ".wav" and path.is_file()
    )
    if not recordings:
        raise SystemExit(f"❌ {folder} holds no recording: no file directly inside it ends in .wav")
    return recordings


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

    sources = recordings_in(input_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    written = 0
    split = 0
    # Output name → the recording it was written from. Compared without case,
    # as the file system of a Mac compares names.
    origin: dict[str, str] = {}
    for source in sources:
        try:
            samples, _ = librosa.load(str(source), sr=SAMPLE_RATE, mono=True)
        except Exception as error:
            raise SystemExit(f"❌ Cannot read {source.name}: {error}") from error
        if len(samples) == 0:
            raise SystemExit(f"❌ {source.name} holds no audio")
        if split_seconds is None:
            bounds = [(0, len(samples))]
        else:
            bounds = piece_bounds(
                len(samples),
                int(split_seconds * SAMPLE_RATE),
                int(MIN_PIECE_SECONDS * SAMPLE_RATE),
            )
            split += len(bounds) > 1
        for index, (start, end) in enumerate(bounds):
            name = f"{source.stem}.wav" if len(bounds) == 1 else f"{source.stem}-{index:04d}.wav"
            other = origin.setdefault(name.lower(), source.name)
            if other != source.name:
                raise SystemExit(
                    f"❌ {other} and {source.name} would both be written as {name}; rename one of them"
                )
            soundfile.write(
                str(output_dir / name),
                samples[start:end].clip(-1.0, 1.0),
                SAMPLE_RATE,
                subtype="PCM_16",
            )
            written += 1
    return {
        "recordings": len(sources),
        "files": written,
        "split": split,
    }


def report_long(folder: Path) -> list[str]:
    """Name the recordings in folder that feature extraction will leave out.

    Run on whole utterances once trim_silence.py has cut the silence at their
    ends. Nothing shortens a file after that, so one that is five seconds or
    longer now is not used. The length is read from each file as it is now,
    not remembered from the conversion. Returns the names.
    """
    import soundfile

    recordings = recordings_in(folder)
    too_long = []
    for recording in recordings:
        try:
            info = soundfile.info(str(recording))
        except Exception as error:
            raise SystemExit(f"❌ Cannot read {recording.name}: {error}") from error
        if info.frames >= MAX_USED_SECONDS * info.samplerate:
            too_long.append(recording.name)
    if len(too_long) == len(recordings):
        # Feature extraction would write a feature set without a single clip
        # and say nothing, and the model would be trained without the
        # recordings.
        raise SystemExit(
            f"❌ None of the {len(recordings)} recording(s) can be used for training: each is still "
            f"{MAX_USED_SECONDS:g} s or longer after its trailing silence was trimmed. "
            f"Shorten each file to one utterance of the wake word, under {MAX_USED_SECONDS:g} s."
        )
    if too_long:
        print(
            f"⚠️ {len(too_long)} recording(s) are still {MAX_USED_SECONDS:g} s or longer after their "
            "trailing silence was trimmed and will not be used for training: " + ", ".join(too_long),
            file=sys.stderr,
        )
    return too_long


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, help="Folder with *.wav recordings")
    parser.add_argument("--output", type=Path, help="Folder to write, created if missing")
    parser.add_argument(
        "--split-seconds",
        type=float,
        default=None,
        help="Write a longer recording as consecutive pieces of this length",
    )
    parser.add_argument(
        "--report-long",
        type=Path,
        metavar="DIR",
        help=(
            f"Convert nothing. Name the *.wav files in DIR that are {MAX_USED_SECONDS:g} s or longer "
            "as they are now, and stop with an error when every file is"
        ),
    )
    args = parser.parse_args()
    if args.report_long is not None:
        if args.input is not None or args.output is not None or args.split_seconds is not None:
            parser.error("--report-long cannot be combined with --input, --output or --split-seconds")
        report_long(args.report_long)
        return
    if args.input is None or args.output is None:
        parser.error("a conversion needs both --input and --output")
    # A last piece shorter than MIN_PIECE_SECONDS is dropped, so no piece is
    # cut shorter than that either.
    if args.split_seconds is not None and not MIN_PIECE_SECONDS <= args.split_seconds < MAX_USED_SECONDS:
        parser.error(
            f"--split-seconds must be at least {MIN_PIECE_SECONDS:g} and below {MAX_USED_SECONDS:g}"
        )
    result = convert(args.input, args.output, args.split_seconds)
    print(
        f"✅ {result['recordings']} recording(s) written as {result['files']} "
        f"16 kHz mono PCM16 file(s); {result['split']} split"
    )


if __name__ == "__main__":
    main()
