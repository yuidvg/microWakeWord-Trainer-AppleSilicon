#!/usr/bin/env python3
"""Generate a normalized wake-word corpus from the modern TTS ensemble.

Heavy model dependencies live in per-engine virtual environments.  This
orchestrator itself is standard-library-only so it can safely run from the
trainer environment without changing TensorFlow, PyTorch, or Transformers.

By default the environments are created under --data-dir on first use and the
models are downloaded then.  A caller that already has them (nix/tts-env.nix)
names them in the environment instead, and nothing is installed or fetched:

  MWW_PIPER_PYTHON, MWW_PIPER_ROOT   Piper interpreter and piper-sample-generator
  MWW_QWEN_PYTHON                    interpreter with mlx-audio
  MWW_QWEN_DESIGN_MODEL_PATH, MWW_QWEN_CLONE_MODEL_PATH
  MWW_TTS_QA_PYTHON                  interpreter for tts_reference_qa.py
  MWW_WHISPER_SMALL_EN_PATH, MWW_WHISPER_SMALL_PATH
  MWW_TTS_ENGINES                    comma-separated engines this install provides;
                                     an engine outside the list is never set up, and a
                                     request that selects one is told so
  MWW_TTS_LOCK_FILE                  accelerator lock shared between runs
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import os
import random
import shutil
import stat
import subprocess
import sys
import time
import wave
from array import array
from collections import Counter
from fractions import Fraction
from itertools import product
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from tts_config import (  # noqa: E402
    DEFAULT_ENGLISH_ACCENT,
    DEFAULT_TTS_MODE,
    ACTIVE_TTS_POLICY,
    ENGLISH_ACCENTS,
    ENGINE_MOSS,
    ENGINE_POCKET,
    ENGINE_OMNIVOICE,
    ENGINE_PIPER,
    ENGINE_QWEN3,
    MIXED_ENGLISH_ACCENTS,
    QWEN_LANGUAGE_NAMES,
    distribute_samples,
    engines_for_language,
    language_for_engine,
    normalize_english_accent,
    normalize_tts_mode,
)
from voice_mix import (  # noqa: E402
    AGE_WEIGHTS,
    child_voice_mix_enabled,
    normalize_child_voice_mix,
    read_sample_metadata,
    weighted_counts,
)
from scripts_macos.tts_balanced import BalancedVoiceGeneration  # noqa: E402
from tts_resume import TTSCommandRetry  # noqa: E402


GENERATOR_VERSION = "modern-tts-apple-v19-qwen-pocket-direct-corpus-safe-limits-child-reference-mix"
VOICE_BANK_VERSION = "modern-tts-voice-bank-v1-native-random-qualified-single-utterance"
COMPATIBLE_VOICE_BANK_VERSIONS = {
    VOICE_BANK_VERSION,
    "modern-tts-apple-v11-native-random-qualified-reference-only-semantic-single-utterance-voices",
}
OMNIVOICE_MODEL = "k2-fsa/OmniVoice"
QWEN_DESIGN_MODEL = "mlx-community/Qwen3-TTS-12Hz-1.7B-VoiceDesign-6bit"
QWEN_CLONE_MODEL = "mlx-community/Qwen3-TTS-12Hz-0.6B-Base-6bit"
MOSS_MODEL = "mlx-community/MOSS-TTS-Nano-100M"
SPEEDS = (0.85, 0.95, 1.0, 1.05, 1.15)
VOICE_PROFILE_STRIDE = 293
OMNIVOICE_PROMPT_RETRY_ROUNDS = 4
OMNIVOICE_CORPUS_RETRY_ROUNDS = 3
MOSS_CORPUS_RETRY_ROUNDS = 3
FINAL_RECOVERY_ROUNDS = 12
# A single-engine run that is not a piece is stopped after its main pass only
# when the passes that follow are projected to leave at least this many clips
# missing. With 1 here, up to two in five runs were stopped although the
# passes would have finished them (simulated for 200 to 50,000 clips at
# acceptance rates of 10 to 59 percent); with 5, fewer than one in a hundred.
# A piece is limited by its replacement candidates instead; see cannot_finish.
EXPECTED_SHORTFALL_TO_STOP = 5
VOICE_BANK_REPLACEMENT_ROUNDS = 6
OMNIVOICE_REPLACEMENT_FACTOR = 2.0
OMNIVOICE_POSITION_TEMPERATURE = 5.0
OMNIVOICE_CLASS_TEMPERATURE = 0.0
DIRECT_CANDIDATE_FACTORS = {
    ENGINE_POCKET: 1.20,
    ENGINE_OMNIVOICE: 1.50,
    ENGINE_QWEN3: 1.08,
    ENGINE_MOSS: 1.25,
    ENGINE_PIPER: 1.05,
}
OMNIVOICE_SOCKET_PATH_LIMIT = 104
OMNIVOICE_SOCKET_SUFFIX_RESERVE = 52
FFMPEG_CLIP_TIMEOUT_SECONDS = 30.0


class GenerationStopped(RuntimeError):
    """A failure that no other engine and no further pass can make up for."""


class FFmpegRuntimeError(GenerationStopped):
    """The selected FFmpeg executable cannot perform required normalization."""


# A corpus built in pieces (nix/tts-corpus.nix) runs this program once per
# piece. Piece i of a corpus cut into pieces of K clips draws, per engine:
#
#   main pass     [i * span, (i + 1) * span), where span is the number of
#                 candidates one main pass requests for K clips
#   replacements  PIECE_REFILL_FIRST + [i * 4K, (i + 1) * 4K)
#
# The main ranges adjoin without a gap or an overlap, so no two pieces draw
# the same number. Qwen3 and Piper pick the voice by the number alone, so a
# number has the voice it has in an unsplit run. Together the main passes
# draw exactly the numbers of that run's main pass only where the rounding
# agrees: each piece rounds its own count of candidates up, the unsplit run
# rounds once. It agrees for 25,000 and for 50,000 clips per engine in
# pieces of 1,000, and not for 1,000 Piper clips in pieces of 250 (1052
# numbers against 1050). Qwen3's seeds are drawn anew in every pass, so
# only the main pass of piece 0 has that run's; Piper has none. The
# candidates that replace rejected clips come from a range no main pass
# reaches, never from the numbers an unsplit run would go on to, and a
# piece that uses its range up stops instead of continuing into the
# numbers of the next piece.
PIECE_REFILL_FIRST = 1_000_000_000
PIECE_REFILL_FACTOR = 4
# That range is what limits a piece, so the passes of a piece are sized to use
# it: a pass that replaces rejected clips requests the candidates that fill
# what is missing at the rate the engine's candidates were accepted so far in
# the run, times this margin, so that one such pass is usually the last
# (Generator.pass_candidates). With the fixed share an unsplit run requests
# (DIRECT_CANDIDATE_FACTORS), a simulated piece of 1000 clips of which a
# quarter is accepted ran out of passes in four runs of five, with a sixth to
# a third of its range unused.
# A fraction, so that the request is the number a reader works out by hand.
PIECE_REFILL_MARGIN = Fraction(11, 10)


def main_pass_candidates(engine: str, count: int) -> int:
    """Candidates one main pass requests to end up with `count` clips."""
    return max(count, math.ceil(count * DIRECT_CANDIDATE_FACTORS[engine]))


def candidate_ranges(
    engine: str, piece_index: int, piece_size: int
) -> tuple[tuple[int, int], tuple[int, int]]:
    """(first, end) of a piece's main pass and of its replacements."""
    span = main_pass_candidates(engine, piece_size)
    refill_span = PIECE_REFILL_FACTOR * piece_size
    refill_first = PIECE_REFILL_FIRST + piece_index * refill_span
    return (piece_index * span, (piece_index + 1) * span), (refill_first, refill_first + refill_span)


def engine_names(configured: str | None) -> set[str] | None:
    """The engines named in a comma-separated list; None for no list."""
    names = {name.strip().lower() for name in (configured or "").split(",") if name.strip()}
    return names or None


def provided_engines() -> set[str] | None:
    """Engines this install provides; None when it can set up any engine.

    A packaged install (nix/tts.nix) names its engines in MWW_TTS_ENGINES. It
    has no way to install another one at run time.
    """
    return engine_names(os.environ.get("MWW_TTS_ENGINES"))


def comparable_signature(signature):
    """The signature with Piper models named by file.

    Manifests written before the models were recorded by name hold full paths.
    """
    if not isinstance(signature, dict):
        return signature
    models = signature.get("models")
    if not isinstance(models, dict) or not isinstance(models.get("piper"), list):
        return signature
    named = [Path(str(model)).name for model in models["piper"]]
    return {**signature, "models": {**models, "piper": named}}


def select_omnivoice_tmpdir(configured: str = "") -> Path:
    """Return a macOS-safe base directory for OmniVoice manager sockets."""

    fallback = (Path("/tmp") / f"tw-omni-{os.getuid()}").resolve()
    value = configured.strip()
    if not value:
        return fallback
    candidate = Path(value).expanduser().resolve()
    projected_length = len(os.fsencode(str(candidate))) + OMNIVOICE_SOCKET_SUFFIX_RESERVE
    if projected_length >= OMNIVOICE_SOCKET_PATH_LIMIT:
        return fallback
    return candidate


CARRIER_PROMPT_TEMPLATES = {
    "ar": "بصوت هادئ وطبيعي أقول {phrase} بوضوح، ثم أواصل الحديث بإيقاع ثابت.",
    "cs": "Klidným a přirozeným hlasem zřetelně řeknu {phrase} a potom pokračuji rovnoměrným tempem.",
    "da": "Med en rolig og naturlig stemme siger jeg {phrase} tydeligt og fortsætter derefter i et jævnt tempo.",
    "de": "Mit ruhiger und natürlicher Stimme sage ich deutlich {phrase} und spreche danach in gleichmäßigem Tempo weiter.",
    "el": "Με ήρεμη και φυσική φωνή λέω καθαρά {phrase} και μετά συνεχίζω να μιλάω με σταθερό ρυθμό.",
    "en": "In a calm and natural voice, I say {phrase} clearly, then continue speaking at an even pace.",
    "es": "Con una voz tranquila y natural, digo {phrase} con claridad y después sigo hablando a un ritmo constante.",
    "fa": "با صدایی آرام و طبیعی، عبارت {phrase} را واضح می‌گویم و سپس با ریتمی یکنواخت ادامه می‌دهم.",
    "fr": "D’une voix calme et naturelle, je dis clairement {phrase}, puis je continue à parler à un rythme régulier.",
    "hu": "Nyugodt és természetes hangon tisztán kimondom, hogy {phrase}, majd egyenletes tempóban folytatom.",
    "it": "Con una voce calma e naturale, dico chiaramente {phrase} e poi continuo a parlare a un ritmo regolare.",
    "ja": "落ち着いた自然な声で {phrase} とはっきり言い、そのまま一定の速さで話し続けます。",
    "ko": "차분하고 자연스러운 목소리로 {phrase}라고 또렷하게 말한 뒤 일정한 속도로 계속 말합니다.",
    "pl": "Spokojnym i naturalnym głosem wyraźnie mówię {phrase}, a potem kontynuuję w równym tempie.",
    "pt": "Com uma voz calma e natural, digo {phrase} com clareza e depois continuo falando em um ritmo constante.",
    "ru": "Спокойным и естественным голосом я чётко произношу {phrase}, а затем продолжаю говорить в ровном темпе.",
    "sv": "Med en lugn och naturlig röst säger jag {phrase} tydligt och fortsätter sedan i en jämn takt.",
    "tr": "Sakin ve doğal bir sesle {phrase} ifadesini açıkça söylüyor, ardından düzenli bir hızda konuşmaya devam ediyorum.",
    "zh": "我会用平静自然的声音清楚地说 {phrase}，然后保持均匀的语速继续说话。",
}


def log(message: str) -> None:
    print(message, flush=True)


def run(command: list[str], *, env: dict[str, str] | None = None) -> None:
    log("→ " + " ".join(command))
    # Some upstream CLIs terminate their entire process group after a fatal
    # worker error.  Give each model command its own group so that behavior
    # cannot kill the trainer/orchestrator process.
    subprocess.run(command, check=True, env=env, start_new_session=True)


def run_with_batch_retry(
    command: list[str],
    batch_flag: str,
    *,
    env: dict[str, str] | None = None,
) -> None:
    """Retry a failed batched model command with a single-item batch."""

    batch_index = command.index(batch_flag) + 1
    preferred = int(command[batch_index])
    try:
        run(command, env=env)
    except subprocess.CalledProcessError:
        if preferred <= 1:
            raise
        log(f"⚠️ Batch size {preferred} failed; retrying with batch size 1")
        retry_command = list(command)
        retry_command[batch_index] = "1"
        run(retry_command, env=env)


def write_jsonl(path: Path, entries: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        for entry in entries:
            stream.write(json.dumps(entry, ensure_ascii=False) + "\n")


def phrase_key(phrase: str) -> str:
    return hashlib.sha256(phrase.encode("utf-8")).hexdigest()[:16]


def reference_text(phrase: str) -> str:
    clean = phrase.strip().rstrip(".!?")
    return clean + "."


def duration_bounds(phrase: str, language: str) -> tuple[float, float, float]:
    """Return a natural target and strict min/max for one wake utterance."""

    clean = phrase.replace("_", " ").strip()
    words = [word for word in clean.split() if word]
    if len(words) > 1:
        units = len(words)
    else:
        # Languages without spaces need a character-based approximation.
        units = max(1.0, len(clean) / (2.5 if language in {"zh", "ja", "ko"} else 5.0))
    target = min(3.2, max(0.9, 0.55 + (0.48 * units)))
    minimum = max(0.25, min(0.65, target * 0.35))
    maximum = min(5.0, max(1.8, target * 1.8))
    return minimum, target, maximum


def stable_prompt_text(phrase: str, language: str = "en") -> str:
    clean = phrase.strip().rstrip(".!?")
    template = CARRIER_PROMPT_TEMPLATES.get(language.strip().lower().split("_", 1)[0])
    if template:
        return template.format(phrase=clean)
    # Experimental OmniVoice languages may not have a trustworthy carrier
    # translation yet. A single clean utterance is safer than repeating the
    # wake phrase, which can make a cloning prompt collapse into humming.
    return clean + "."


def qwen_descriptions(
    language_name: str,
    count: int,
    english_accent: str = DEFAULT_ENGLISH_ACCENT,
    *,
    age_group: str | None = None,
    start: int = 0,
) -> list[str]:
    """Voice instructions for candidates start … start + count - 1.

    The instruction is a function of the candidate number alone, so a run that
    begins at a later number gets the same voices an earlier, longer run would
    have given those numbers.
    """
    genders = ("female", "male")
    ages = ("child", "teenager", "young adult", "middle-aged adult", "elderly adult")
    if age_group is not None:
        ages = {
            "young_child": ("child about four years old", "child about six years old", "child about seven years old"),
            "older_child": ("child about eight years old", "child about ten years old", "child about twelve years old"),
            "teen": ("teenager about thirteen years old", "teenager about fifteen years old", "teenager about seventeen years old"),
            "adult": ("young adult", "middle-aged adult", "elderly adult"),
        }[age_group]
    pitches = ("low pitch", "medium pitch", "high pitch")
    deliveries = (
        "calm neutral delivery",
        "bright energetic delivery",
        "soft careful delivery",
        "confident resonant delivery",
        "casual conversational delivery",
    )
    textures = ("clear", "warm", "slightly breathy", "crisp", "gently rough")
    paces = ("slow", "measured", "natural", "brisk", "quick")
    weights = ("light", "balanced", "compact", "full-bodied", "resonant")
    combinations = list(product(genders, ages, pitches, deliveries, textures, paces, weights))
    styles = list(product(pitches, deliveries, textures, paces, weights)) if age_group else []
    descriptions = []
    accent_cycle: tuple[str, ...] = ()
    if language_name == "English":
        selected_accent = normalize_english_accent(english_accent, "en")
        accent_cycle = (
            MIXED_ENGLISH_ACCENTS
            if selected_accent == DEFAULT_ENGLISH_ACCENT
            else (selected_accent,)
        )
    # Walking the Cartesian product sequentially clusters the leading traits
    # (the first 375 combinations are all female).  A coprime stride retains a
    # deterministic, non-repeating order while balancing every trait early.
    for index in range(start, start + count):
        if age_group:
            # Small pilot batches should already contain both genders and
            # every requested age, rather than clustering the leading traits.
            leading_count = len(genders) * len(ages)
            leading = index % leading_count
            gender = genders[leading % len(genders)]
            age = ages[leading // len(genders)]
            pitch, delivery, texture, pace, weight = styles[
                ((index // leading_count) * VOICE_PROFILE_STRIDE + leading * 47) % len(styles)
            ]
        else:
            combination_index = (index * VOICE_PROFILE_STRIDE) % len(combinations)
            gender, age, pitch, delivery, texture, pace, weight = combinations[combination_index]
        language_style = f"native {language_name}"
        if accent_cycle:
            selected_accent = accent_cycle[index % len(accent_cycle)]
            language_style = (
                f"English with a natural {ENGLISH_ACCENTS[selected_accent]} accent"
            )
        descriptions.append(
            f"A distinct {age} {gender} speaker with a {texture} timbre, "
            f"{pitch}, {weight} vocal weight, and {delivery}, speaking "
            f"{language_style} at a {pace} pace. Say only the supplied text once."
        )
    return descriptions


def omnivoice_stability_args() -> list[str]:
    # A zero temperature can deterministically lock a difficult voice condition
    # into decoder collapse. Retain upstream sampling and qualify each native
    # carrier through a short reference clone before it can enter the bank.
    return [
        "--position_temperature",
        str(OMNIVOICE_POSITION_TEMPERATURE),
        "--class_temperature",
        str(OMNIVOICE_CLASS_TEMPERATURE),
    ]


def omnivoice_batch_command(python: Path) -> list[str]:
    """Run the module without relying on a relocatable-unsafe venv shebang."""
    return [str(python), "-m", "omnivoice.cli.infer_batch"]


def read_pcm_metrics(path: Path) -> tuple[float, float, float]:
    try:
        with wave.open(str(path), "rb") as wav_file:
            frames = wav_file.getnframes()
            rate = wav_file.getframerate()
            width = wav_file.getsampwidth()
            channels = wav_file.getnchannels()
            raw = wav_file.readframes(frames)
    except Exception:
        return (0.0, 0.0, 1.0)
    if rate <= 0 or width != 2 or channels <= 0 or not raw:
        return (0.0, 0.0, 1.0)
    samples = array("h")
    samples.frombytes(raw)
    if sys.byteorder != "little":
        samples.byteswap()
    if not samples:
        return (0.0, 0.0, 1.0)
    peak = max(abs(value) for value in samples) / 32767.0
    rms = math.sqrt(sum(value * value for value in samples) / len(samples)) / 32767.0
    clipped = sum(1 for value in samples if abs(value) >= 32760) / len(samples)
    return (frames / rate, rms, clipped if peak > 0 else 1.0)


def valid_reference(path: Path) -> bool:
    duration, rms, clipped = read_pcm_metrics(path)
    return 0.2 <= duration <= 5.0 and rms >= 0.003 and clipped <= 0.08


def valid_prompt_reference(path: Path) -> bool:
    duration, rms, clipped = read_pcm_metrics(path)
    return 0.5 <= duration <= 10.0 and rms >= 0.003 and clipped <= 0.08


def valid_sample(path: Path) -> bool:
    duration, rms, clipped = read_pcm_metrics(path)
    return 0.12 <= duration <= 5.0 and rms >= 0.002 and clipped <= 0.08


class Generator(BalancedVoiceGeneration):
    source_root = ROOT_DIR
    omnivoice_model = OMNIVOICE_MODEL
    ffmpeg_error_type = FFmpegRuntimeError
    stop_error_type = GenerationStopped
    log_balanced = staticmethod(log)
    write_balanced_jsonl = staticmethod(write_jsonl)
    balanced_omni_sampling = staticmethod(omnivoice_stability_args)

    def __init__(self, args: argparse.Namespace):
        self.args = args
        args.tts_mode = normalize_tts_mode(args.tts_mode)
        self.english_accent = normalize_english_accent(
            getattr(args, "english_accent", DEFAULT_ENGLISH_ACCENT),
            args.language,
        )
        self.spoken_phrase = args.phrase.replace("_", " ").strip()
        # Programmatic callers without the new argument retain their previous
        # behavior. The Apple CLI/app defaults to balanced English generation.
        self.child_voice_mix = normalize_child_voice_mix(getattr(args, "child_voice_mix", "off"))
        self.balanced_enabled = child_voice_mix_enabled(self.child_voice_mix, args.language, args.tts_mode)
        self.data_dir = args.data_dir.resolve()
        self.output_dir = args.output_dir.resolve()
        try:
            relative_output = self.output_dir.relative_to(self.data_dir)
        except ValueError as error:
            raise ValueError(
                f"TTS output must be inside the trainer data directory: {self.data_dir}"
            ) from error
        if not relative_output.parts or self.output_dir == Path(self.output_dir.anchor):
            raise ValueError(f"Refusing unsafe TTS output directory: {self.output_dir}")
        configured_piper_root = os.environ.get("MWW_PIPER_ROOT", "").strip()
        self.piper_root = (
            Path(configured_piper_root).expanduser().absolute()
            if configured_piper_root
            else self.data_dir / "piper-sample-generator"
        )
        self.tts_envs = self.data_dir / "tts-envs"
        self.hf_home = self.data_dir / ".cache" / "huggingface"
        self.work_root = self.output_dir.parent
        self.build_dir = self.work_root / (
            ".wake_word_samples.build" if self.output_dir.name == "generated_samples"
            else f".{self.output_dir.name}.tts-build"
        )
        self.raw_dir = self.build_dir / "raw"
        self.final_dir = self.build_dir / "final"
        self.voice_bank_dir = (
            self.data_dir
            / "voice-bank"
            / args.language
            / phrase_key(self.spoken_phrase)
        )
        self.reference_text = reference_text(self.spoken_phrase)
        self.stable_prompt_text = stable_prompt_text(self.spoken_phrase, args.language)
        self.omnivoice_language = language_for_engine(ENGINE_OMNIVOICE, args.language)
        self.env = dict(os.environ)
        from tts_config import preserve_huggingface_login
        preserve_huggingface_login(self.env)
        self.env["HF_HOME"] = str(self.hf_home)
        self.env["HUGGINGFACE_HUB_CACHE"] = str(self.hf_home / "hub")
        self.env["HF_HUB_CACHE"] = str(self.hf_home / "hub")
        self.env["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
        self.omnivoice_env = dict(self.env)
        configured_omnivoice_tmpdir = os.environ.get("MWW_OMNIVOICE_TMPDIR", "")
        omnivoice_tmp_path = select_omnivoice_tmpdir(configured_omnivoice_tmpdir)
        if configured_omnivoice_tmpdir.strip():
            requested_path = Path(configured_omnivoice_tmpdir).expanduser().resolve()
            if requested_path != omnivoice_tmp_path:
                log(f"⚠️ OmniVoice socket temp path is too long; using {omnivoice_tmp_path}")
        omnivoice_tmp_path.mkdir(parents=True, exist_ok=True)
        self.omnivoice_env["MWW_OMNIVOICE_TMPDIR"] = str(omnivoice_tmp_path)
        for name in ("TMPDIR", "TMP", "TEMP"):
            self.omnivoice_env[name] = str(omnivoice_tmp_path)
        self.speed_by_path: dict[Path, float] = {}
        self.pitch_by_path: dict[Path, float] = {}
        self.metadata_by_path: dict[Path, dict] = {}
        self.sample_metadata: dict[str, dict] = {}
        self.prepared_balanced_paths: set[Path] = set()
        self.actual_counts: dict[str, int] = {}
        self.reference_qa_batch = 0
        self.accepted_hashes: set[str] = set()
        # Candidate numbers pick the voice, seed or speaker pair. One run counts
        # them up from 0. A corpus built in pieces gives every piece its own
        # ranges (see candidate_ranges), so no two pieces draw the same number.
        self.piece_index = getattr(args, "piece_index", None)
        self.piece_size = getattr(args, "piece_size", None)
        self.direct_attempt = Counter()
        self.refill_attempt = Counter()
        self.candidate_limit: dict[tuple[str, bool], int] = {}
        if self.piece_index is not None:
            for engine in DIRECT_CANDIDATE_FACTORS:
                (first, last), (refill_first, refill_last) = candidate_ranges(
                    engine, self.piece_index, self.piece_size
                )
                self.direct_attempt[engine] = first
                self.refill_attempt[engine] = refill_first
                self.candidate_limit[(engine, False)] = last
                self.candidate_limit[(engine, True)] = refill_last
        self.candidates_drawn = Counter()
        self.qa_rejections: dict[str, Counter] = {}
        self.verify_phrase = bool(getattr(args, "verify_phrase", False))
        self.rejection_examples: dict[str, list[str]] = {}
        self.tts_retry = TTSCommandRetry()
        self.normalization_rejections = Counter()
        self.minimum_duration, self.target_duration, self.maximum_duration = duration_bounds(
            self.spoken_phrase, self.args.language
        )

    def balanced_descriptions(self, group: str, count: int) -> list[str]:
        return qwen_descriptions("English", count, self.english_accent, age_group=group)

    def run_balanced_command(self, command, *, batch_flag=None, omni=False):
        env = self.omnivoice_env if omni else self.env
        if "--check-cloning" in command:
            run(command, env=env)
        else:
            self.tts_retry.run(command, runner=run, log=log, env=env, batch_flag=batch_flag)

    def piper_models(self) -> list[Path]:
        configured = getattr(self.args, "piper_models", [])
        if configured:
            return [
                path
                for model in configured
                if (path := Path(model).expanduser().resolve()).is_file()
            ]
        root = self.piper_root
        if self.args.language == "en":
            model = root / "models" / "en_US-libritts_r-medium.pt"
            return [model] if model.is_file() else []
        return sorted((root / "voices").glob(f"{self.args.language}_*.onnx"))

    def piper_python(self) -> Path:
        configured = os.environ.get("MWW_PIPER_PYTHON", "").strip()
        if configured:
            # A venv's bin/python is a symlink to the base interpreter; resolving it would
            # leave the venv and lose its site-packages (numpy, torch, piper_phonemize).
            return Path(configured).expanduser().absolute()
        return self.data_dir / ".venv" / "bin" / "python"

    def piper_available(self) -> bool:
        return bool(
            self.piper_models()
            and (self.piper_root / "generate_samples.py").is_file()
            and self.piper_python().is_file()
        )

    def mode_engines(self) -> list[str]:
        """Engines --tts-mode selects, narrowed to --engines when that is given."""
        selected = engines_for_language(
            self.args.language,
            self.args.tts_mode,
            piper_available=self.piper_available(),
        )
        requested = engine_names(getattr(self.args, "engines", None))
        return [engine for engine in selected if requested is None or engine in requested]

    def engines(self) -> list[str]:
        provided = provided_engines()
        return [engine for engine in self.mode_engines() if provided is None or engine in provided]

    def engines_not_provided(self) -> list[str]:
        """Engines the request selects that this install does not provide."""
        provided = provided_engines()
        return [] if provided is None else [e for e in self.mode_engines() if e not in provided]

    def pocket_left_out_message(self) -> str | None:
        """Why --tts-mode piper_pocket cannot be made with the engines in use, or None.

        The mode is Pocket TTS cloning voices, with Piper beside it; without
        Pocket it is not that mode. Pocket is left out by a language it does
        not speak, by an install that does not provide it, or by --engines.
        The last narrows the mode's engines before anything else looks at
        them, so Pocket is looked for among the engines in use, not among the
        engines that are missing.
        """
        if self.args.tts_mode != "piper_pocket" or ENGINE_POCKET in self.engines():
            return None
        needs = "--tts-mode piper_pocket needs Pocket TTS"
        if ENGINE_POCKET not in engines_for_language(self.args.language, self.args.tts_mode):
            return (
                f"{needs}, which is not available for language={self.args.language}. "
                "Choose another --tts-mode."
            )
        provided = provided_engines()
        if provided is not None and ENGINE_POCKET not in provided:
            return (
                f"{needs}, but this install provides only {', '.join(sorted(provided))} "
                "(MWW_TTS_ENGINES). Choose another --tts-mode."
            )
        requested = engine_names(getattr(self.args, "engines", None)) or set()
        return (
            f"{needs}, but --engines {', '.join(sorted(requested))} leaves it out. "
            "Add pocket to --engines, or choose another --tts-mode."
        )

    def engine_selection_message(self) -> tuple[str | None, bool]:
        """(what to tell the user about engines the request does not get, whether it is fatal).

        The dry run and the real run both ask here before anything else, so
        the dry run refuses what the real run refuses, in the same words.
        """
        left_out = self.pocket_left_out_message()
        if left_out:
            return left_out, True
        missing = self.engines_not_provided()
        if not missing:
            return None, False
        return (
            f"{', '.join(missing)} not used: this install provides only "
            f"{', '.join(sorted(provided_engines()))} (MWW_TTS_ENGINES). "
            f"The corpus is made with {', '.join(self.engines()) or 'no engine'}."
        ), False

    def signature(self) -> dict:
        engines = self.engines()
        signature = {
            "generator_version": GENERATOR_VERSION,
            "provider_policy": ACTIVE_TTS_POLICY,
            "phrase": self.args.phrase,
            "language": self.args.language,
            "english_accent": self.english_accent,
            "tts_mode": self.args.tts_mode,
            "samples": self.args.samples,
            "batch_size": self.args.batch_size,
            "voice_count": self.args.voice_count,
            "engines": engines,
            "models": {
                "pocket": "pocket-tts==4.0.1:bundled-language-config:torch==2.9.1",
                "qwen_design": QWEN_DESIGN_MODEL,
                "qwen_clone": QWEN_CLONE_MODEL,
                # By file name: the same voice in another folder (a data
                # folder, /nix/store) is the same model.
                "piper": [path.name for path in self.piper_models()],
            },
            "corpus_strategy": "direct_unique_candidates_with_provider_safety_gates",
            "duration_seconds": [self.minimum_duration, self.maximum_duration],
        }
        if self.args.tts_mode == "piper_pocket":
            signature["models"].pop("qwen_design")
            signature["models"].pop("qwen_clone")
        signature["child_voice_mix"] = self.child_voice_mix if self.balanced_enabled else "off"
        if self.balanced_enabled:
            signature["voice_mix_policy"] = self.balanced_policy()
            signature["corpus_strategy"] = "age_balanced_reference_cloning_and_voice_design" if ENGINE_QWEN3 in engines else "age_balanced_reference_cloning"
        # Added only when set, so a corpus made before these options existed
        # still matches its manifest.
        if self.piece_index is not None:
            signature["piece"] = {"index": self.piece_index, "size": self.piece_size}
        if self.verify_phrase:
            signature["phrase_verified"] = True
        return signature

    def pocket_command(self, python: Path, input_path: Path, destination: Path) -> list[str]:
        return [
            str(python), str(ROOT_DIR / "scripts_macos" / "tts_pocket_worker.py"),
            "--input-jsonl", str(input_path), "--output-dir", str(destination),
            "--language", self.args.language,
            "--voice-cache-dir", str(self.data_dir / "voice-bank" / "pocket" / self.args.language),
        ]

    def preflight_pocket_cloning(self) -> None:
        if self.args.tts_mode != "piper_pocket":
            return
        left_out = self.pocket_left_out_message()
        if left_out:
            # generate() has refused such a request before it comes here. A
            # caller that starts here is told the same, before Pocket is set up.
            raise GenerationStopped(left_out)
        self.log_balanced("→ Checking Pocket voice-cloning access before generation")
        python = self.ensure_environment(ENGINE_POCKET)
        self.run_balanced_command([
            str(python), str(self.source_root / "scripts_macos/tts_pocket_worker.py"),
            "--check-cloning", "--language", self.args.language,
        ])

    def cache_hit(self) -> bool:
        manifest_path = self.output_dir / ".generation_manifest.json"
        if not manifest_path.is_file():
            return False
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception:
            return False
        if self.balanced_enabled:
            try:
                rows = read_sample_metadata(self.output_dir)
                if set(rows) != {path.name for path in self.output_dir.glob("*.wav")}:
                    return False
                if dict(Counter(row.get("age_group") for row in rows.values())) != {
                    key: value for key, value in weighted_counts(self.args.samples, AGE_WEIGHTS).items() if value
                }:
                    return False
            except (OSError, ValueError, KeyError, TypeError):
                return False
        return (
            comparable_signature(manifest.get("signature")) == comparable_signature(self.signature())
            and len(list(self.output_dir.glob("*.wav"))) == self.args.samples
        )

    def ensure_environment(self, engine: str) -> Path:
        if engine == ENGINE_PIPER:
            return self.piper_python()
        configured = os.environ.get(
            {ENGINE_QWEN3: "MWW_QWEN_PYTHON"}.get(engine, f"MWW_{engine.upper()}_PYTHON"), ""
        ).strip()
        if configured:
            # Kept as given: resolving a venv's bin/python leaves the venv.
            python = Path(configured).expanduser().absolute()
            if not python.is_file():
                raise RuntimeError(f"Missing {engine} Python environment: {python}")
            return python
        run(
            [
                str(ROOT_DIR / "scripts_macos" / "setup_modern_tts_envs"),
                f"--engine={engine}",
                f"--data-dir={self.data_dir}",
            ],
            env=self.env,
        )
        python = self.tts_envs / engine / "bin" / "python"
        if not python.is_file():
            raise RuntimeError(f"Missing {engine} Python environment: {python}")
        return python

    def _generate_omni_bank(self, count: int, start: int, destination: Path) -> list[dict]:
        if count <= 0:
            return []
        omnivoice_python = self.ensure_environment(ENGINE_OMNIVOICE)
        prompt_dir = destination / ".omnivoice-prompts"
        prompt_dir.mkdir(parents=True, exist_ok=True)
        # Generate unconstrained OmniVoice carriers natively. Explicit multi-
        # attribute voice instructions caused substantially more decoder
        # collapse on MPS. The short clone below is the qualification probe;
        # only probes that pass speech/semantic QA enter the reusable bank.
        prompt_entries = [
            {
                "id": f"omni_prompt_{start + index:04d}",
                "text": self.stable_prompt_text,
                "language_id": self.omnivoice_language,
            }
            for index in range(count)
        ]
        prompt_input = destination / f"omni_prompt_{start:04d}.jsonl"
        write_jsonl(prompt_input, prompt_entries)
        prompt_input_flag = "--test_list"
        prompt_batch_flag = "--batch_size"
        prompt_command = omnivoice_batch_command(omnivoice_python) + [
            "--model",
            OMNIVOICE_MODEL,
            prompt_input_flag,
            str(prompt_input),
            "--res_dir",
            str(prompt_dir),
            prompt_batch_flag,
            str(max(1, min(self.args.batch_size, 4))),
            "--lang_id",
            self.omnivoice_language,
        ] + omnivoice_stability_args()
        try:
            run_with_batch_retry(prompt_command, prompt_batch_flag, env=self.omnivoice_env)
        except subprocess.CalledProcessError as error:
            log(f"⚠️ Voice seed batch exited early; checking individual outputs: {error}")

        def missing_prompts() -> list[dict]:
            return [
                entry
                for entry in prompt_entries
                if not valid_prompt_reference(prompt_dir / f"{entry['id']}.wav")
            ]

        for retry_round in range(1, OMNIVOICE_PROMPT_RETRY_ROUNDS + 1):
            missing = missing_prompts()
            if not missing:
                break
            for entry in missing:
                (prompt_dir / f"{entry['id']}.wav").unlink(missing_ok=True)
            log(
                f"→ Voice seed repair round {retry_round}: retrying "
                f"{len(missing)} missing or invalid prompt(s) individually"
            )
            retry_input = destination / f"omni_prompt_{start:04d}.retry-{retry_round}.jsonl"
            write_jsonl(retry_input, missing)
            retry_command = list(prompt_command)
            retry_command[retry_command.index(prompt_input_flag) + 1] = str(retry_input)
            retry_command[retry_command.index(prompt_batch_flag) + 1] = "1"
            try:
                run(retry_command, env=self.omnivoice_env)
            except subprocess.CalledProcessError as error:
                log(f"⚠️ Voice seed repair round {retry_round} exited early: {error}")

        unresolved = missing_prompts()
        if unresolved:
            log(
                f"⚠️ OmniVoice could not create {len(unresolved)}/{count} stable seed "
                "prompt(s); replacement rounds will retry those profiles."
            )

        entries = []
        for index, prompt_entry in enumerate(prompt_entries):
            prompt_path = prompt_dir / f"{prompt_entry['id']}.wav"
            if not valid_prompt_reference(prompt_path):
                continue
            entries.append(
                {
                    "id": f"omni_ref_{start + index:04d}",
                    "text": self.reference_text,
                    "language_id": self.omnivoice_language,
                    "ref_audio": str(prompt_path),
                    "ref_text": self.stable_prompt_text,
                    # OmniVoice's batch API documents voice instructions for
                    # voice-design mode when no reference audio is present.
                    # The Qwen carrier already defines this voice, so cloning
                    # is deliberately reference-only to avoid conflicting
                    # conditioning on very short wake-word utterances.
                    "voice_description": "automatic random voice",
                    "omnivoice_prompt_path": str(prompt_path),
                    "omnivoice_prompt_text": self.stable_prompt_text,
                }
            )
        clone_input = destination / f"omni_clone_{start:04d}.jsonl"
        write_jsonl(clone_input, entries)
        clone_command = omnivoice_batch_command(omnivoice_python) + [
            "--model",
            OMNIVOICE_MODEL,
            "--test_list",
            str(clone_input),
            "--res_dir",
            str(destination),
            "--batch_size",
            str(max(1, min(self.args.batch_size, 4))),
            "--lang_id",
            self.omnivoice_language,
        ] + omnivoice_stability_args()
        if not entries:
            return []
        run_with_batch_retry(clone_command, "--batch_size", env=self.omnivoice_env)
        return entries

    def _generate_qwen_bank(self, count: int, destination: Path, start: int = 0) -> list[dict]:
        if count <= 0:
            return []
        python = self.ensure_environment(ENGINE_QWEN3)
        language_name = QWEN_LANGUAGE_NAMES[self.args.language]
        descriptions = qwen_descriptions(language_name, start + count)[start:]
        entries = [
            {
                "id": f"qwen_ref_{start + index:04d}",
                "text": self.reference_text,
                "language_name": language_name,
                "instruct": descriptions[index],
                "seed": 11000 + start + index,
            }
            for index in range(count)
        ]
        input_path = destination / "qwen_bank.jsonl"
        write_jsonl(input_path, entries)
        self.run_balanced_command(
            [
                str(python),
                str(ROOT_DIR / "scripts_macos" / "tts_qwen_mlx_worker.py"),
                "--mode",
                "bank",
                "--input-jsonl",
                str(input_path),
                "--output-dir",
                str(destination),
                "--batch-size",
                str(max(1, min(self.args.batch_size, 4))),
            ],
            batch_flag="--batch-size",
        )
        return entries

    def _reference_qa_python(self) -> Path:
        candidates = []
        direct = os.environ.get("MWW_TTS_QA_PYTHON", "").strip()
        if direct:
            candidates.append(Path(direct).expanduser().absolute())
        configured = os.environ.get("REC_VENV_DIR")
        if configured:
            candidates.append(Path(configured) / "bin" / "python")
        candidates.extend(
            (
                self.data_dir.parent.parent / "recorder-venv" / "bin" / "python",
                self.data_dir / ".recorder-venv" / "bin" / "python",
                Path(os.environ.get("WAKEWORD_TRAINER_SUPPORT_DIR", Path.home() / ".taterwakewordtrainer")) / "recorder-venv" / "bin" / "python",
            )
        )
        for candidate in candidates:
            if candidate.is_file():
                return candidate
        # Without the interpreter no clip can be checked, whatever the engine
        # and however many passes follow, so generation stops here instead of
        # generating clips that are all refused.
        raise GenerationStopped(
            "Reference QA requires the trainer recorder environment with "
            "Faster Whisper and Silero VAD installed."
        )

    def _validate_generated_references(
        self,
        generated: list[tuple[dict, str]],
        destination: Path,
    ) -> list[dict]:
        candidates = []
        generated_by_id = {}
        acoustically_rejected = []
        for entry, source in generated:
            path = destination / f"{entry['id']}.wav"
            if not path.is_file() or not valid_reference(path):
                acoustically_rejected.append(path.name)
                continue
            candidates.append({"id": entry["id"], "path": str(path)})
            generated_by_id[entry["id"]] = (entry, source, path)
        if acoustically_rejected:
            examples = ", ".join(acoustically_rejected[:5])
            suffix = "" if len(acoustically_rejected) <= 5 else ", …"
            log(
                f"⚠️ Acoustic QA rejected {len(acoustically_rejected)} reference(s): "
                f"{examples}{suffix}"
            )
        if not candidates:
            return []

        self.reference_qa_batch += 1
        qa_input = destination / f"reference_qa_{self.reference_qa_batch:02d}.jsonl"
        qa_output = destination / f"reference_qa_{self.reference_qa_batch:02d}.results.jsonl"
        write_jsonl(qa_input, candidates)
        run(
            [
                str(self._reference_qa_python()),
                str(ROOT_DIR / "scripts_macos" / "tts_reference_qa.py"),
                "--input-jsonl",
                str(qa_input),
                "--output-jsonl",
                str(qa_output),
                "--phrase",
                self.spoken_phrase,
                "--language",
                self.args.language,
                "--download-root",
                str(self.data_dir / "auto_train_models"),
            ],
            env=self.env,
        )
        qa_results = {
            result["id"]: result
            for line in qa_output.read_text(encoding="utf-8").splitlines()
            if line.strip()
            for result in (json.loads(line),)
        }

        voices = []
        rejected_reasons: Counter[str] = Counter()
        rejected_examples: dict[str, list[str]] = {}
        for candidate in candidates:
            entry, source, path = generated_by_id[candidate["id"]]
            qa = qa_results.get(entry["id"])
            if not qa or not qa.get("accepted"):
                reason = (qa or {}).get("reason", "missing_qa_result")
                transcript = (qa or {}).get("transcript", "")
                rejected_reasons[reason] += 1
                examples = rejected_examples.setdefault(reason, [])
                if len(examples) < 3:
                    examples.append(f"{path.name}={transcript!r}")
                continue
            voice = {
                "id": entry["id"],
                "source": source,
                "path": str(path),
                "ref_text": self.reference_text,
                "language": self.args.language,
                "instruct": entry.get(
                    "voice_description",
                    entry.get("instruct", "automatic random voice"),
                ),
                "qa": qa,
            }
            if entry.get("omnivoice_prompt_path"):
                voice["omnivoice_prompt_path"] = entry["omnivoice_prompt_path"]
                voice["omnivoice_prompt_text"] = entry["omnivoice_prompt_text"]
            voices.append(voice)
        if rejected_reasons:
            summary = ", ".join(
                f"{reason}={count}" for reason, count in sorted(rejected_reasons.items())
            )
            examples = "; ".join(
                f"{reason}: {', '.join(items)}"
                for reason, items in sorted(rejected_examples.items())
            )
            log(f"⚠️ Reference QA rejected {sum(rejected_reasons.values())}: {summary}")
            if examples:
                log(f"   Examples: {examples}")
        return voices

    def ensure_voice_bank(self) -> list[dict]:
        qwen_target = self.args.voice_count // 2 if self.args.language in QWEN_LANGUAGE_NAMES else 0
        omni_target = self.args.voice_count - qwen_target
        source_targets = Counter(
            {
                ENGINE_OMNIVOICE: omni_target,
                **({ENGINE_QWEN3: qwen_target} if qwen_target else {}),
            }
        )
        manifest_path = self.voice_bank_dir / "manifest.json"
        if manifest_path.is_file():
            try:
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                voices = manifest.get("voices") or []
                source_counts = Counter(item.get("source") for item in voices)
                if (
                    manifest.get("version") in COMPATIBLE_VOICE_BANK_VERSIONS
                    and manifest.get("reference_text") == self.reference_text
                    and manifest.get("source_targets") == dict(source_targets)
                    and len(voices) >= self.args.voice_count
                    and all(source_counts.get(source, 0) >= target for source, target in source_targets.items())
                    and all(
                        Path(item["path"]).is_file()
                        and (
                            not item.get("omnivoice_prompt_path")
                            or Path(item["omnivoice_prompt_path"]).is_file()
                        )
                        for item in voices
                    )
                ):
                    log(f"✅ Reusing {len(voices)} cached voice profiles for {self.args.language}")
                    return voices[: self.args.voice_count]
            except Exception:
                pass

        building = self.voice_bank_dir.with_name(self.voice_bank_dir.name + ".building")
        shutil.rmtree(building, ignore_errors=True)
        building.mkdir(parents=True, exist_ok=True)
        generated: list[tuple[dict, str]] = []

        try:
            for entry in self._generate_omni_bank(omni_target, 0, building):
                generated.append((entry, ENGINE_OMNIVOICE))
        except Exception as error:
            log(f"⚠️ OmniVoice bank pass failed; its replacement rounds will retry: {error}")

        if qwen_target:
            try:
                for entry in self._generate_qwen_bank(qwen_target, building):
                    generated.append((entry, ENGINE_QWEN3))
            except Exception as error:
                log(f"⚠️ Qwen voice-design pass failed; its replacement rounds will retry: {error}")

        targets = source_targets
        voices = self._validate_generated_references(generated, building)
        next_index = {ENGINE_OMNIVOICE: self.args.voice_count * 2, ENGINE_QWEN3: self.args.voice_count * 2}
        for replacement_round in range(1, VOICE_BANK_REPLACEMENT_ROUNDS + 1):
            accepted_counts = Counter(voice["source"] for voice in voices)
            deficits = {
                source: target - accepted_counts.get(source, 0)
                for source, target in targets.items()
                if target > accepted_counts.get(source, 0)
            }
            if not deficits:
                break
            replacements: list[tuple[dict, str]] = []
            for source, missing in deficits.items():
                requested = max(
                    missing,
                    math.ceil(
                        missing
                        * (OMNIVOICE_REPLACEMENT_FACTOR if source == ENGINE_OMNIVOICE else 1.1)
                    ),
                )
                start = next_index[source]
                next_index[source] += requested
                log(
                    f"→ QA replacement round {replacement_round}: generating "
                    f"{requested} {source} candidate(s) for {missing} missing profile(s)"
                )
                if source == ENGINE_QWEN3:
                    try:
                        entries = self._generate_qwen_bank(requested, building, start)
                    except Exception as error:
                        log(f"⚠️ Qwen replacement round {replacement_round} failed: {error}")
                        continue
                else:
                    try:
                        entries = self._generate_omni_bank(requested, start, building)
                    except Exception as error:
                        log(f"⚠️ OmniVoice replacement round {replacement_round} failed: {error}")
                        continue
                replacements.extend((entry, source) for entry in entries)
            accepted_replacements = self._validate_generated_references(replacements, building)
            for voice in accepted_replacements:
                source = voice["source"]
                if accepted_counts.get(source, 0) < targets[source]:
                    voices.append(voice)
                    accepted_counts[source] = accepted_counts.get(source, 0) + 1

        accepted_counts = Counter(voice["source"] for voice in voices)
        source_deficits = {
            source: target - accepted_counts.get(source, 0)
            for source, target in targets.items()
            if accepted_counts.get(source, 0) < target
        }
        if source_deficits:
            raise RuntimeError(
                f"Voice bank did not reach its validated source mix: {source_deficits}."
            )

        self.voice_bank_dir.parent.mkdir(parents=True, exist_ok=True)
        shutil.rmtree(self.voice_bank_dir, ignore_errors=True)
        shutil.move(str(building), str(self.voice_bank_dir))
        for voice in voices:
            for key in ("path", "omnivoice_prompt_path"):
                if voice.get(key):
                    relative_path = Path(voice[key]).relative_to(building)
                    voice[key] = str(self.voice_bank_dir / relative_path)
        manifest = {
            "version": VOICE_BANK_VERSION,
            "language": self.args.language,
            "reference_text": self.reference_text,
            "source_targets": dict(source_targets),
            "voices": voices,
        }
        (self.voice_bank_dir / "manifest.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        log(f"✅ Created {len(voices)} reusable voice profiles")
        return voices[: self.args.voice_count]

    def make_entries(
        self,
        engine: str,
        count: int,
        voices: list[dict],
        destination: Path,
        prefix: str = "",
    ) -> list[dict]:
        rng = random.Random(24051984 + count + sum(ord(ch) for ch in engine + prefix))
        entries = []
        for index in range(count):
            voice_pool = voices
            if engine == ENGINE_OMNIVOICE:
                stable_omni_voices = [voice for voice in voices if voice.get("omnivoice_prompt_path")]
                if not stable_omni_voices:
                    raise RuntimeError(
                        "OmniVoice generation requires a validated long-form seed prompt."
                    )
                voice_pool = stable_omni_voices
            voice = voice_pool[index % len(voice_pool)]
            item_id = f"{engine}_{prefix}{index:06d}"
            # MOSS short utterances are fragile under post-generation tempo
            # changes; preserve the exact audio that passed semantic QA.
            speed = 1.0 if engine == ENGINE_MOSS else SPEEDS[index % len(SPEEDS)]
            entry = {
                "id": item_id,
                "text": self.spoken_phrase,
                "ref_audio": voice.get("omnivoice_prompt_path", voice["path"])
                if engine == ENGINE_OMNIVOICE
                else voice["path"],
                "ref_text": voice.get("omnivoice_prompt_text", voice["ref_text"])
                if engine == ENGINE_OMNIVOICE
                else voice["ref_text"],
                "seed": rng.randrange(1, 2**31 - 1),
            }
            if engine == ENGINE_OMNIVOICE:
                entry["language_id"] = self.omnivoice_language
            elif engine == ENGINE_QWEN3:
                entry["language_name"] = QWEN_LANGUAGE_NAMES[self.args.language]
            entries.append(entry)
            self.speed_by_path[(destination / f"{item_id}.wav").resolve()] = speed
        return entries

    def _repair_generated_corpus(
        self,
        engine: str,
        entries: list[dict],
        destination: Path,
        generation_command: list[str],
        prefix: str,
        *,
        speech_only: bool,
        input_flag: str,
        batch_flag: str | None = None,
    ) -> list[Path]:
        """Repair engine failures before they can enter the final corpus."""

        pending = {entry["id"]: entry for entry in entries}
        accepted_ids: set[str] = set()
        label = prefix or "main"
        retry_rounds = (
            OMNIVOICE_CORPUS_RETRY_ROUNDS if speech_only else MOSS_CORPUS_RETRY_ROUNDS
        )
        gate_name = "speech" if speech_only else "semantic"
        engine_env = self.omnivoice_env if engine == ENGINE_OMNIVOICE else self.env
        for qa_round in range(1, retry_rounds + 2):
            if engine == ENGINE_MOSS:
                for item_id in pending:
                    path = destination / f"{item_id}.wav"
                    if not path.is_file():
                        continue
                    qa_path = path.with_suffix(".qa.wav")
                    try:
                        subprocess.run(
                            [
                                self.args.ffmpeg,
                                "-hide_banner",
                                "-loglevel",
                                "error",
                                "-y",
                                "-i",
                                str(path),
                                "-ac",
                                "1",
                                "-ar",
                                "16000",
                                "-c:a",
                                "pcm_s16le",
                                str(qa_path),
                            ],
                            check=True,
                        )
                        qa_path.replace(path)
                    except subprocess.CalledProcessError:
                        qa_path.unlink(missing_ok=True)
            candidates = [
                {"id": item_id, "path": str(destination / f"{item_id}.wav")}
                for item_id in pending
                if (destination / f"{item_id}.wav").is_file()
            ]
            qa_input = self.build_dir / f"{engine}_{label}.{gate_name}-{qa_round}.jsonl"
            qa_output = self.build_dir / f"{engine}_{label}.{gate_name}-{qa_round}.results.jsonl"
            write_jsonl(qa_input, candidates)
            if candidates:
                qa_command = [
                    str(self._reference_qa_python()),
                    str(ROOT_DIR / "scripts_macos" / "tts_reference_qa.py"),
                    "--input-jsonl",
                    str(qa_input),
                    "--output-jsonl",
                    str(qa_output),
                    "--phrase",
                    self.spoken_phrase,
                    "--language",
                    self.args.language,
                    "--download-root",
                    str(self.data_dir / "auto_train_models"),
                ]
                if speech_only:
                    qa_command.append("--speech-only")
                run(
                    qa_command,
                    env=engine_env,
                )
                round_accepted = {
                    result["id"]
                    for line in qa_output.read_text(encoding="utf-8").splitlines()
                    if line.strip()
                    for result in (json.loads(line),)
                    if result.get("accepted")
                }
            else:
                round_accepted = set()
            accepted_ids.update(round_accepted)
            pending = {
                item_id: entry
                for item_id, entry in pending.items()
                if item_id not in round_accepted
            }
            if not pending:
                break
            for item_id in pending:
                (destination / f"{item_id}.wav").unlink(missing_ok=True)
            if qa_round > retry_rounds:
                log(
                    f"⚠️ {engine} {gate_name} gate dropped {len(pending)} persistent "
                    "bad decode(s); another engine will fill them."
                )
                break
            log(
                f"→ {engine} {gate_name} gate repair {qa_round}: regenerating "
                f"{len(pending)} bad decode(s)"
                + (" without STT" if speech_only else "")
            )
            retry_input = self.build_dir / f"{engine}_{label}.{gate_name}-retry-{qa_round}.jsonl"
            write_jsonl(retry_input, list(pending.values()))
            retry_command = list(generation_command)
            retry_command[retry_command.index(input_flag) + 1] = str(retry_input)
            if batch_flag:
                run_with_batch_retry(retry_command, batch_flag, env=engine_env)
            else:
                run(retry_command, env=engine_env)
        return [
            destination / f"{entry['id']}.wav"
            for entry in entries
            if entry["id"] in accepted_ids
        ]

    def generate_engine(self, engine: str, count: int, voices: list[dict], prefix: str = "") -> list[Path]:
        if count <= 0:
            return []
        destination_name = engine if not prefix else f"{engine}_{prefix.rstrip('_')}"
        destination = self.raw_dir / destination_name
        destination.mkdir(parents=True, exist_ok=True)
        requested = count + max(2, math.ceil(count * 0.01))

        if engine == ENGINE_PIPER:
            python = self.data_dir / ".venv" / "bin" / "python"
            generator = self.piper_root / "generate_samples.py"
            command = [
                str(python),
                str(ROOT_DIR / "scripts_macos" / "tts_piper_worker.py"),
                self.spoken_phrase,
                "--generator", str(generator),
                "--sampling-batch-size", str(self.args.batch_size),
                "--max-samples",
                str(requested),
                "--batch-size",
                str(self.args.batch_size),
                "--output-dir",
                str(destination),
                "--max-speakers",
                "100",
            ]
            for model in self.piper_models():
                command.extend(("--model", str(model)))
            self.run_balanced_command(command, batch_flag="--batch-size")
            for index, path in enumerate(sorted(destination.glob("*.wav"))):
                self.speed_by_path[path.resolve()] = SPEEDS[index % len(SPEEDS)]
            return sorted(destination.glob("*.wav"))

        entries = self.make_entries(engine, requested, voices, destination, prefix=prefix)
        input_path = self.build_dir / f"{engine}_{prefix or 'main'}.jsonl"
        write_jsonl(input_path, entries)
        python = self.ensure_environment(engine)
        if engine == ENGINE_OMNIVOICE:
            generation_command = omnivoice_batch_command(python) + [
                "--model",
                OMNIVOICE_MODEL,
                "--test_list",
                str(input_path),
                "--res_dir",
                str(destination),
                "--batch_size",
                str(max(1, min(self.args.batch_size, 4))),
                "--lang_id",
                self.omnivoice_language,
            ] + omnivoice_stability_args()
            run_with_batch_retry(
                generation_command,
                "--batch_size",
                env=self.omnivoice_env,
            )
            return self._repair_generated_corpus(
                engine,
                entries,
                destination,
                generation_command,
                prefix,
                speech_only=True,
                input_flag="--test_list",
                batch_flag="--batch_size",
            )
        elif engine == ENGINE_QWEN3:
            self.run_balanced_command(
                [
                    str(python),
                    str(ROOT_DIR / "scripts_macos" / "tts_qwen_mlx_worker.py"),
                    "--mode",
                    "generate",
                    "--input-jsonl",
                    str(input_path),
                    "--output-dir",
                    str(destination),
                    "--batch-size",
                    str(max(1, min(self.args.batch_size, 4))),
                ],
                batch_flag="--batch-size",
            )
        elif engine == ENGINE_MOSS:
            generation_command = [
                str(python),
                str(ROOT_DIR / "scripts_macos" / "tts_moss_mlx_worker.py"),
                "--input-jsonl",
                str(input_path),
                "--output-dir",
                str(destination),
            ]
            run(generation_command, env=self.env)
            return self._repair_generated_corpus(
                engine,
                entries,
                destination,
                generation_command,
                prefix,
                speech_only=False,
                input_flag="--input-jsonl",
            )
        return sorted(destination.glob(f"{engine}_{prefix}*.wav"))

    def take_candidates(self, engine: str, count: int, prefix: str = "") -> int:
        """Reserve `count` candidate numbers for one pass and return the first.

        One run counts up from 0 through every pass. A piece of a larger corpus
        takes its main pass and its replacements (any pass with a prefix) from
        the ranges of candidate_ranges and stops when a range is used up. For
        the replacements that is when fewer candidates are left than clips
        are missing: a larger request was cut to what is left (pass_candidates).
        """
        replacement = self.piece_index is not None and bool(prefix)
        counter = self.refill_attempt if replacement else self.direct_attempt
        start = counter[engine]
        limit = self.candidate_limit.get((engine, replacement))
        if limit is not None and start + count > limit:
            raise GenerationStopped(
                f"{engine}: piece {self.piece_index} has used up its "
                f"{'replacement' if replacement else 'main'} candidates. "
                + self.acceptance_report(engine)
            )
        counter[engine] += count
        self.candidates_drawn[engine] += count
        return start

    def replacements_left(self, engine: str) -> int | None:
        """Candidates left in a piece's replacement range; None when the run is not a piece."""
        limit = self.candidate_limit.get((engine, True))
        return None if limit is None else limit - self.refill_attempt[engine]

    def pass_candidates(self, engine: str, count: int, prefix: str = "") -> int:
        """Candidates one pass requests to end up with `count` clips.

        An unsplit run requests a fixed share more than `count` in every pass
        (DIRECT_CANDIDATE_FACTORS), and so does the main pass of a piece.

        A replacement pass of a piece (any pass with a prefix) goes by what
        the run has shown so far: it requests PIECE_REFILL_MARGIN times the
        candidates that fill `count` at the rate this engine's candidates
        were accepted, or the fixed share when that is more. Before any
        candidate was accepted there is no rate to go by, and the fixed share
        is requested.

        The request is cut to what is left of the piece's replacement range
        as long as that can still fill `count`, even below the fixed share.
        When fewer candidates are left than clips are missing it is not cut,
        so that take_candidates refuses it and stops the piece.

        Nothing is reserved here: take_candidates does that, once per pass.
        """
        requested = main_pass_candidates(engine, count)
        left = self.replacements_left(engine)
        if left is None or not prefix:
            return requested
        drawn = self.candidates_drawn[engine]
        accepted = self.actual_counts.get(engine, 0)
        if drawn > 0 and accepted > 0:
            requested = max(requested, math.ceil(count * drawn * PIECE_REFILL_MARGIN / accepted))
        return min(requested, left) if left >= count else requested

    def acceptance_report(self, engine: str) -> str:
        """What the checks did to this engine's candidates so far, for an error."""
        drawn = self.candidates_drawn[engine]
        accepted = self.actual_counts.get(engine, 0)
        rejected = self.qa_rejections.get(engine, Counter())
        parts = [
            f"{accepted} of {drawn} candidate(s) were accepted" if drawn
            else "no candidate reached the checks"
        ]
        if rejected:
            parts.append(
                "rejected by the checks: "
                + ", ".join(f"{reason}={count}" for reason, count in sorted(rejected.items()))
            )
        examples = self.rejection_examples.get(engine)
        if examples:
            parts.append("heard instead of the phrase: " + ", ".join(f"“{text}”" for text in examples))
        return "; ".join(parts) + "."

    def cannot_finish(self, engine: str, requested: int, accepted: int, missing: int) -> str | None:
        """Why the remaining passes are not expected to fill `missing` clips, or None.

        Decided after the main pass from its acceptance rate, so that a run
        whose checks reject too much is stopped before it generates
        replacements for hours. It is a projection: the passes that follow
        are taken to accept at the main pass's rate. The rate is therefore
        taken generously (about two standard deviations high), so that a run
        which might just finish is left to try.

        What the projection is held against depends on what limits the run.
        An unsplit run has 6 + FINAL_RECOVERY_ROUNDS passes, each requesting a
        fixed share more than is missing; it is stopped only when it would
        still end EXPECTED_SHORTFALL_TO_STOP clips short. A piece sizes its
        passes by the rate (pass_candidates), so they suffice whenever its
        replacement candidates do; it is stopped only when those are not
        expected to fill what is missing.
        """
        if missing <= 0 or requested <= 0:
            return None
        rate = min(1.0, (accepted + 2 * math.sqrt(accepted) + 4) / requested)
        not_reached = (
            f"{engine}: {accepted} of {requested} candidate(s) passed the checks in the main pass. "
            f"At that rate the remaining {missing} clip(s) are not expected to be reached"
        )
        available = self.replacements_left(engine)
        if available is not None:
            if rate * available >= missing:
                return None
            return (
                f"{not_reached} with the {available} replacement candidates of this piece. "
                + self.acceptance_report(engine)
            )
        passes = 6 + FINAL_RECOVERY_ROUNDS
        per_pass = min(1.0, rate * DIRECT_CANDIDATE_FACTORS[engine])
        left = missing * (1 - per_pass) ** passes
        if left < EXPECTED_SHORTFALL_TO_STOP:
            return None
        return (
            f"{not_reached} in the {passes} passes that follow "
            f"(about {math.ceil(left)} would still be missing). " + self.acceptance_report(engine)
        )

    def make_direct_entries(
        self,
        engine: str,
        count: int,
        destination: Path,
        reference_paths: list[Path],
        prefix: str = "",
    ) -> list[dict]:
        """Describe unique final candidates; no reusable 128-voice bank."""

        start = self.take_candidates(engine, count, prefix)
        rng = random.Random(24051984 + start + sum(ord(ch) for ch in engine + prefix))
        descriptions = (
            qwen_descriptions(
                QWEN_LANGUAGE_NAMES[self.args.language],
                count,
                self.english_accent,
                start=start,
            )
            if engine == ENGINE_QWEN3
            else []
        )
        duration_scales = (0.82, 0.91, 1.0, 1.09, 1.18)
        entries = []
        for index in range(count):
            absolute_index = start + index
            item_id = f"{engine}_{prefix}{absolute_index:07d}"
            entry = {
                "id": item_id,
                "text": self.reference_text,
                "seed": rng.randrange(1, 2**31 - 1),
                "minimum_duration": self.minimum_duration,
                "maximum_duration": self.maximum_duration,
            }
            if engine == ENGINE_OMNIVOICE:
                entry.update(
                    {
                        "language_id": self.omnivoice_language,
                        # Fixed short durations prevent a failed decoder from
                        # running on; the safety gate still rejects silence or
                        # static produced inside that window.
                        "duration": round(
                            min(
                                self.maximum_duration * 0.9,
                                max(
                                    self.minimum_duration * 1.5,
                                    self.target_duration * duration_scales[absolute_index % len(duration_scales)],
                                ),
                            ),
                            3,
                        ),
                    }
                )
            elif engine == ENGINE_QWEN3:
                entry.update(
                    {
                        "language_name": QWEN_LANGUAGE_NAMES[self.args.language],
                        "instruct": descriptions[index],
                    }
                )
            elif engine in {ENGINE_MOSS, ENGINE_POCKET}:
                if index >= len(reference_paths):
                    raise RuntimeError(f"{engine} corpus generation exhausted unique accepted references.")
                # Earlier providers create at least three times MOSS's normal
                # share.  Each MOSS sample therefore gets its own accepted
                # carrier instead of cycling a 128-profile bank.
                entry.update(
                    {
                        "ref_audio": str(reference_paths[index]),
                        "ref_text": self.reference_text,
                    }
                )
            entries.append(entry)
            self.speed_by_path[(destination / f"{item_id}.wav").resolve()] = 1.0
        return entries

    def generate_direct_engine(
        self,
        engine: str,
        count: int,
        reference_paths: list[Path],
        prefix: str = "",
    ) -> tuple[list[dict], list[Path]]:
        """Reserve the candidates of one pass and run the engine on them.

        A pass whose engine fails gives the count of its candidates back.
        None of them was checked, so the run must not report them as
        candidates the checks did not accept, and in a piece they say
        nothing about the rate the next pass is sized by.

        A replacement pass of a piece gives its numbers back as well. It is
        sized by the acceptance rate and can hold most of the piece's
        replacement range, which it must not use up: the pass that follows
        draws the same numbers again. The numbers of every other pass stay
        used: a main pass draws none from that range, and a run that is not
        a piece counts on from where the failed pass stopped.
        """
        reserved = (self.refill_attempt[engine], self.candidates_drawn[engine])
        try:
            return self.run_direct_engine(engine, count, reference_paths, prefix)
        except GenerationStopped:
            raise
        except Exception:
            # refill_attempt counts only the replacement passes of a piece.
            self.refill_attempt[engine], self.candidates_drawn[engine] = reserved
            raise

    def run_direct_engine(
        self,
        engine: str,
        count: int,
        reference_paths: list[Path],
        prefix: str = "",
    ) -> tuple[list[dict], list[Path]]:
        if count <= 0:
            return [], []
        destination_name = engine if not prefix else f"{engine}_{prefix.rstrip('_')}"
        destination = self.raw_dir / destination_name
        destination.mkdir(parents=True, exist_ok=True)
        requested = self.pass_candidates(engine, count, prefix)
        # Only a replacement pass of a piece requests anything but the fixed share.
        sized_for_piece = requested != main_pass_candidates(engine, count)
        if engine in {ENGINE_MOSS, ENGINE_POCKET}:
            requested = min(requested, len(reference_paths))
            if requested < count:
                log(
                    f"⚠️ {engine} has only {requested} unique accepted carrier(s) for "
                    f"{count} requested take(s)."
                )
        if sized_for_piece:
            log(
                f"→ {engine}: {requested} candidate(s) for {count} clip(s): "
                f"{self.actual_counts.get(engine, 0)} of {self.candidates_drawn[engine]} were accepted so far, "
                f"and this piece has {self.replacements_left(engine)} replacement candidate(s) left"
            )

        if engine == ENGINE_PIPER:
            start = self.take_candidates(engine, requested, prefix)
            command = [
                str(self.piper_python()),
                str(ROOT_DIR / "scripts_macos" / "tts_piper_worker.py"),
                self.spoken_phrase,
                "--generator", str(self.piper_root / "generate_samples.py"),
                "--sampling-batch-size", str(self.args.batch_size),
                "--start-index", str(start),
                "--max-samples",
                str(requested),
                "--batch-size",
                str(self.args.batch_size),
                "--output-dir",
                str(destination),
            ]
            for model in self.piper_models():
                command.extend(("--model", str(model)))
            self.run_balanced_command(command, batch_flag="--batch-size")
            paths = sorted(destination.glob("*.wav"))
            entries = [
                {
                    "id": path.stem,
                    "minimum_duration": self.minimum_duration,
                    "maximum_duration": self.maximum_duration,
                }
                for path in paths
            ]
            return entries, paths

        entries = self.make_direct_entries(engine, requested, destination, reference_paths, prefix)
        input_path = self.build_dir / f"{engine}_{prefix or 'main'}.direct.jsonl"
        write_jsonl(input_path, entries)
        python = self.ensure_environment(engine)
        if engine == ENGINE_OMNIVOICE:
            command = omnivoice_batch_command(python) + [
                "--model",
                OMNIVOICE_MODEL,
                "--test_list",
                str(input_path),
                "--res_dir",
                str(destination),
                "--batch_size",
                str(max(1, min(self.args.batch_size, 4))),
                "--lang_id",
                self.omnivoice_language,
                "--num_step",
                "32",
                "--denoise",
                "True",
                "--postprocess_output",
                "True",
            ] + omnivoice_stability_args()
            run_with_batch_retry(command, "--batch_size", env=self.omnivoice_env)
        elif engine == ENGINE_QWEN3:
            command = [
                str(python),
                str(ROOT_DIR / "scripts_macos" / "tts_qwen_mlx_worker.py"),
                "--mode",
                "direct",
                "--input-jsonl",
                str(input_path),
                "--output-dir",
                str(destination),
                "--batch-size",
                str(max(1, min(self.args.batch_size, 4))),
            ]
            self.run_balanced_command(command, batch_flag="--batch-size")
        elif engine == ENGINE_POCKET:
            self.run_balanced_command(self.pocket_command(python, input_path, destination))
        elif engine == ENGINE_MOSS:
            run(
                [
                    str(python),
                    str(ROOT_DIR / "scripts_macos" / "tts_moss_mlx_worker.py"),
                    "--input-jsonl",
                    str(input_path),
                    "--output-dir",
                    str(destination),
                ],
                env=self.env,
            )
        return entries, [
            destination / f"{entry['id']}.wav"
            for entry in entries
            if (destination / f"{entry['id']}.wav").is_file()
        ]

    def qualify_direct_candidates(
        self,
        engine: str,
        entries: list[dict],
        paths: list[Path],
        prefix: str = "",
        *,
        semantic: bool = False,
    ) -> list[Path]:
        entries_by_id = {entry["id"]: entry for entry in entries}
        candidates = []
        for path in paths:
            entry = entries_by_id.get(path.stem, {})
            candidates.append(
                {
                    "id": path.stem,
                    "path": str(path),
                    "minimum_duration": entry.get("minimum_duration", self.minimum_duration),
                    "maximum_duration": entry.get("maximum_duration", self.maximum_duration),
                }
            )
        if not candidates:
            return []
        label = prefix or "main"
        qa_input = self.build_dir / f"{engine}_{label}.direct-qa.jsonl"
        qa_output = self.build_dir / f"{engine}_{label}.direct-qa.results.jsonl"
        write_jsonl(qa_input, candidates)
        command = [
                str(self._reference_qa_python()),
                str(ROOT_DIR / "scripts_macos" / "tts_reference_qa.py"),
                "--input-jsonl",
                str(qa_input),
                "--output-jsonl",
                str(qa_output),
                "--phrase",
                self.spoken_phrase,
                "--language",
                self.args.language,
                "--download-root",
                str(self.data_dir / "auto_train_models"),
                "--profile",
                engine,
            ]
        if not semantic:
            command.append("--speech-only")
        results = self.run_speech_check(command, qa_output)
        if semantic and any(not result.get("semantic_checked") for result in results):
            raise GenerationStopped(
                "Phrase verification is unavailable: the check reported clips whose words it did "
                f"not check (language={self.args.language}). Refusing unchecked samples."
            )
        accepted_ids = {result["id"] for result in results if result.get("accepted")}
        rejected = Counter(result.get("reason", "unknown") for result in results if not result.get("accepted"))
        if rejected:
            log(
                f"⚠️ {engine} safety gate rejected {sum(rejected.values())} candidate(s): "
                + ", ".join(f"{reason}={count}" for reason, count in sorted(rejected.items()))
            )
            self.qa_rejections.setdefault(engine, Counter()).update(rejected)
            examples = self.rejection_examples.setdefault(engine, [])
            for result in results:
                heard = str(result.get("transcript") or "").strip()
                if len(examples) >= 5:
                    break
                if not result.get("accepted") and heard and heard not in examples:
                    examples.append(heard)
        return [path for path in paths if path.stem in accepted_ids]

    def run_speech_check(self, command: list[str], output: Path) -> list[dict]:
        """Run tts_reference_qa.py and return its result rows.

        The check failing to run says nothing about the clips. Generating more
        of them would not help, so it stops the run instead of counting as an
        engine failure that another engine may fill.
        """
        try:
            run(command, env=self.env)
            return [
                json.loads(line)
                for line in output.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
        except (subprocess.CalledProcessError, OSError, ValueError) as error:
            raise GenerationStopped(
                f"The speech check could not run ({error}). Its own message is above. "
                "No clip was accepted without it."
            ) from error

    def preflight_phrase_check(self) -> None:
        """Start the phrase check once on no clips, before anything is generated.

        A missing library or model then stops the run in seconds, not after a
        whole generation pass.
        """
        self.build_dir.mkdir(parents=True, exist_ok=True)
        empty = self.build_dir / "preflight.direct-qa.jsonl"
        output = self.build_dir / "preflight.direct-qa.results.jsonl"
        write_jsonl(empty, [])
        log("→ Checking that the phrase check can run")
        self.run_speech_check(
            [
                str(self._reference_qa_python()),
                str(ROOT_DIR / "scripts_macos" / "tts_reference_qa.py"),
                "--input-jsonl", str(empty),
                "--output-jsonl", str(output),
                "--phrase", self.spoken_phrase,
                "--language", self.args.language,
                "--download-root", str(self.data_dir / "auto_train_models"),
                "--require-phrase-check",
            ],
            output,
        )

    def direct_qa_options(self) -> dict:
        """Extra arguments for qualify_direct_candidates in the direct corpus."""
        return {"semantic": True} if self.verify_phrase else {}

    def normalization_filter(self, path: Path) -> str:
        speed = self.speed_by_path.get(path.resolve(), 1.0)
        pitch = self.pitch_by_path.get(path.resolve(), 0.0)
        if pitch:
            ratio = 2 ** (pitch / 12)
            return f"aresample=16000,asetrate={16000 * ratio:.6f},aresample=16000,atempo={speed / ratio:.6f}"
        return f"atempo={speed}"

    def normalize(self, paths: list[Path], start_index: int, limit: int) -> list[Path]:
        accepted = []
        self.final_dir.mkdir(parents=True, exist_ok=True)
        for path in paths:
            if len(accepted) >= limit:
                break
            final_path = self.final_dir / f"{start_index + len(accepted)}.wav"
            temp_path = final_path.with_suffix(".tmp.wav")
            command = [
                self.args.ffmpeg,
                "-nostdin",
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-i",
                str(path),
                "-vn",
                "-af",
                self.normalization_filter(path),
                "-ac",
                "1",
                "-ar",
                "16000",
                "-c:a",
                "pcm_s16le",
                str(temp_path),
            ]
            try:
                if path.resolve() in self.prepared_balanced_paths:
                    # Already normalized and checked by the balanced pipeline.
                    # Preserve the exact PCM that passed QA, including tempo.
                    shutil.copyfile(path, temp_path)
                    result = subprocess.CompletedProcess(command, 0, "", "")
                else:
                    result = subprocess.run(
                        command,
                        capture_output=True,
                        text=True,
                        timeout=FFMPEG_CLIP_TIMEOUT_SECONDS,
                    )
            except subprocess.TimeoutExpired:
                temp_path.unlink(missing_ok=True)
                self.normalization_rejections["ffmpeg_timeout"] += 1
                log(
                    f"⚠️ Skipping {path.name}: FFmpeg normalization exceeded "
                    f"{FFMPEG_CLIP_TIMEOUT_SECONDS:g}s"
                )
                continue
            except OSError as error:
                temp_path.unlink(missing_ok=True)
                raise FFmpegRuntimeError(
                    f"FFmpeg could not start during audio normalization: {error}"
                ) from error
            if result.returncode != 0:
                temp_path.unlink(missing_ok=True)
                detail = (result.stderr or result.stdout or "unknown FFmpeg error").strip()
                detail_lines = [line.strip() for line in detail.splitlines() if line.strip()]
                summary = detail_lines[-1] if detail_lines else "unknown FFmpeg error"
                self.normalization_rejections["ffmpeg_failed"] += 1
                log(f"⚠️ Skipping {path.name}: FFmpeg normalization failed: {summary}")
                continue
            digest = hashlib.sha256(temp_path.read_bytes()).hexdigest() if temp_path.is_file() else ""
            if valid_sample(temp_path) and digest and digest not in self.accepted_hashes:
                temp_path.replace(final_path)
                self.accepted_hashes.add(digest)
                accepted.append(final_path)
                if metadata := self.metadata_by_path.get(path.resolve()):
                    self.sample_metadata[final_path.name] = {**metadata, "file": final_path.name}
            else:
                temp_path.unlink(missing_ok=True)
                self.normalization_rejections["invalid_or_duplicate"] += 1
        return accepted

    def generate(self) -> None:
        message, fatal = self.engine_selection_message()
        if fatal:
            raise GenerationStopped(message)
        if message:
            log(f"⚠️ {message}")
        if self.balanced_enabled:
            self.generate_balanced()
            return
        if self.cache_hit():
            log("✅ Reusing the matching direct-generated TTS corpus.")
            return

        self.preflight_pocket_cloning()
        engines = self.engines()
        if not engines:
            # The dry run reports the same; neither is a fault of the program.
            raise GenerationStopped(
                f"No TTS engine is available for language={self.args.language} mode={self.args.tts_mode}."
            )
        shutil.rmtree(self.build_dir, ignore_errors=True)
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        self.final_dir.mkdir(parents=True, exist_ok=True)
        if self.verify_phrase:
            self.preflight_phrase_check()
        plan = distribute_samples(self.args.samples, engines)
        log(f"===== Direct TTS corpus plan ({self.args.tts_mode}, {self.args.language}) =====")
        if self.args.language == "en" and ENGINE_QWEN3 in plan:
            log(f"   English accent emphasis: {self.english_accent}")
        for engine, count in plan.items():
            log(f"   {engine}: {count} sample(s)")
        log(
            f"   safety duration: {self.minimum_duration:.2f}–{self.maximum_duration:.2f}s; "
            "static, silence, clipping, rambling, and exact duplicates are rejected"
        )
        log(
            "   phrase check: every clip is transcribed and must say the phrase"
            if self.verify_phrase
            else "   phrase check: OFF. Clips are checked for speech, not for the words "
            "(--verify-phrase turns it on)"
        )

        accepted: list[Path] = []
        successful_engines: list[str] = []
        main_pass: dict[str, tuple[int, int]] = {}
        # Pocket clones accepted carriers from the direct providers.
        ordered_engines = [
            engine
            for engine in (ENGINE_QWEN3, ENGINE_PIPER, ENGINE_POCKET)
            if engine in plan
        ]
        for engine in ordered_engines:
            count = plan[engine]
            try:
                entries, raw_paths = self.generate_direct_engine(
                    engine,
                    count,
                    list(accepted),
                )
                qualified_paths = self.qualify_direct_candidates(
                    engine, entries, raw_paths, **self.direct_qa_options()
                )
                requested_accepts = min(count, self.args.samples - len(accepted))
                normalized = self.normalize(qualified_paths, len(accepted), requested_accepts)
                accepted.extend(normalized)
                self.actual_counts[engine] = len(normalized)
                main_pass[engine] = (self.candidates_drawn[engine], len(normalized))
                if normalized:
                    successful_engines.append(engine)
                log(f"✅ {engine}: accepted {len(normalized)} normalized sample(s)")
            except GenerationStopped:
                raise
            except Exception as error:
                self.actual_counts[engine] = 0
                # Whether an engine fills the share is not known here: one
                # that is still to come can fail too, and Pocket has no
                # carrier when no engine before it had a clip accepted. The
                # passes below name the engine they ask, and a run that has
                # none to ask ends short.
                log(f"⚠️ {engine} generation failed: {error}")

        missing = self.args.samples - len(accepted)
        # With one engine nothing else can fill the gap. When its own main pass
        # shows that the checks reject too much, stop now instead of generating
        # replacements for hours and failing at the end.
        only = ordered_engines[0] if len(ordered_engines) == 1 and ordered_engines[0] in main_pass else None
        if only is not None:
            requested, passed = main_pass[only]
            reason = self.cannot_finish(only, requested, passed, missing)
            if reason:
                raise GenerationStopped(reason)
        # A run that was not stopped there is left to try: its one engine
        # fills what is missing, also when none of its first candidates was
        # accepted. Of a handful, that can be chance. Among several engines,
        # one that had nothing accepted leaves its share to the others.
        fallback_candidates = [
            engine
            for engine in (ENGINE_QWEN3, ENGINE_PIPER, ENGINE_POCKET)
            if engine in successful_engines
            or engine == only
            or (engine == ENGINE_PIPER and engine in engines and self.piper_available())
        ]
        for attempt in range(6):
            if missing <= 0 or not fallback_candidates:
                break
            engine = fallback_candidates[attempt % len(fallback_candidates)]
            log(f"→ Filling {missing} rejected/missing sample(s) with {engine}")
            try:
                entries, raw_paths = self.generate_direct_engine(
                    engine,
                    missing,
                    list(accepted),
                    prefix=f"fallback{attempt}_",
                )
                qualified_paths = self.qualify_direct_candidates(
                    engine,
                    entries,
                    raw_paths,
                    prefix=f"fallback{attempt}_",
                    **self.direct_qa_options(),
                )
                normalized = self.normalize(qualified_paths, len(accepted), missing)
                accepted.extend(normalized)
                self.actual_counts[engine] = self.actual_counts.get(engine, 0) + len(normalized)
            except GenerationStopped:
                raise
            except Exception as error:
                log(f"⚠️ {engine} fallback failed: {error}")
            missing = self.args.samples - len(accepted)

        recovery_candidates = list(fallback_candidates)
        for attempt in range(FINAL_RECOVERY_ROUNDS):
            if missing <= 0 or not recovery_candidates:
                break
            engine = recovery_candidates[attempt % len(recovery_candidates)]
            prefix = f"recovery{attempt}_"
            log(
                f"→ Final recovery {attempt + 1}/{FINAL_RECOVERY_ROUNDS}: "
                f"filling {missing} sample(s) with {engine}"
            )
            try:
                entries, raw_paths = self.generate_direct_engine(
                    engine,
                    missing,
                    list(accepted),
                    prefix=prefix,
                )
                qualified_paths = self.qualify_direct_candidates(
                    engine,
                    entries,
                    raw_paths,
                    prefix=prefix,
                    **self.direct_qa_options(),
                )
                normalized = self.normalize(
                    qualified_paths,
                    len(accepted),
                    missing,
                )
                accepted.extend(normalized)
                self.actual_counts[engine] = (
                    self.actual_counts.get(engine, 0) + len(normalized)
                )
            except GenerationStopped:
                raise
            except Exception as error:
                log(f"⚠️ {engine} final recovery failed: {error}")
            missing = self.args.samples - len(accepted)

        if len(accepted) < self.args.samples:
            raise RuntimeError(
                f"Only {len(accepted)} of {self.args.samples} samples passed normalization and QA. "
                + " ".join(f"{engine}: {self.acceptance_report(engine)}" for engine in ordered_engines)
            )

        # Remove any accepted overage and ensure contiguous numeric file names.
        for path in list(self.final_dir.glob("*.wav")):
            try:
                index = int(path.stem)
            except ValueError:
                path.unlink(missing_ok=True)
                continue
            if index >= self.args.samples:
                path.unlink(missing_ok=True)

        manifest = {
            "signature": self.signature(),
            "planned_counts": plan,
            "actual_counts": self.actual_counts,
            "voice_bank": "",
            "generation_strategy": {
                "direct_final_candidates": True,
                "reusable_profile_bank": False,
                "moss_unique_accepted_carriers": True,
                "piper_all_model_speakers": True,
                "english_accent_emphasis": self.english_accent,
            },
            "qa": {
                "audio_format": "16 kHz mono PCM16 WAV",
                "duration_seconds": [self.minimum_duration, self.maximum_duration],
                "minimum_rms": 0.004,
                "maximum_clipped_ratio": 0.01,
                "provider_specific_acoustic_gate": True,
                "static_and_broadband_noise_gate": True,
                "exact_duplicate_gate": True,
                "qwen_max_acoustic_tokens": 48,
                "moss_max_acoustic_tokens": 64,
                "omnivoice_fixed_short_duration": True,
                "ffmpeg_clip_timeout_seconds": FFMPEG_CLIP_TIMEOUT_SECONDS,
                "normalization_rejections": dict(self.normalization_rejections),
                "phrase_verified": self.verify_phrase,
            },
        }
        (self.final_dir / ".generation_manifest.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        shutil.rmtree(self.output_dir, ignore_errors=True)
        shutil.move(str(self.final_dir), str(self.output_dir))
        shutil.rmtree(self.build_dir, ignore_errors=True)
        log(f"✅ Generated {self.args.samples} ensemble sample(s) in {self.output_dir}")


def open_accelerator_lock(data_dir: Path):
    """Open the file whose lock serializes use of the Apple accelerator.

    MWW_TTS_LOCK_FILE names one lock for every run on the machine, including
    runs by other users (Nix build users); otherwise it is per data folder.
    """
    configured = os.environ.get("MWW_TTS_LOCK_FILE", "").strip()
    if not configured:
        lock_dir = data_dir / ".locks"
        lock_dir.mkdir(parents=True, exist_ok=True)
        return (lock_dir / "tts-apple-accelerator.lock").open("w", encoding="utf-8")
    # The file is shared by every user, in a folder every user can write to
    # (/tmp). So it is created in one step with its final mode, and an existing
    # entry is used only if it is a regular file and not a link: opening
    # through a link, or changing the mode of whatever is there, would let
    # another user point this at one of the caller's own files.
    previous_mask = os.umask(0)
    try:
        try:
            descriptor = os.open(
                configured, os.O_RDWR | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o666
            )
        except FileExistsError:
            descriptor = os.open(configured, os.O_RDWR | os.O_NOFOLLOW)
    except OSError as error:
        raise SystemExit(
            f"Cannot open the accelerator lock {configured}: {error}. It must be a regular file "
            "that every user who generates speech can read and write (mode 666); remove it if "
            "it is a link or was created with another mode."
        ) from error
    finally:
        os.umask(previous_mask)
    if not stat.S_ISREG(os.fstat(descriptor).st_mode):
        os.close(descriptor)
        raise SystemExit(f"The accelerator lock {configured} is not a regular file.")
    return os.fdopen(descriptor, "r+", encoding="utf-8")


def wait_for_accelerator(lock_file, interval: float = 120.0) -> None:
    """Take the lock; while another run holds it, say so every `interval` seconds.

    A piece built by Nix may wait for hours behind other pieces. Without
    output it looks hung, and a build with max-silent-time set is killed.
    """
    waited = 0.0
    while True:
        try:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            return
        except BlockingIOError:
            pass
        if waited == 0:
            log("→ Waiting for the Apple accelerator: another generation run holds it")
        elif waited % interval < 1:
            log(f"→ Still waiting for the Apple accelerator ({int(waited // 60)} min)")
        time.sleep(1)
        waited += 1


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser()
    result.add_argument("phrase")
    result.add_argument("--language", default="en")
    result.add_argument(
        "--english-accent",
        default=os.environ.get("MWW_ENGLISH_ACCENT", DEFAULT_ENGLISH_ACCENT),
    )
    result.add_argument("--tts-mode", default=DEFAULT_TTS_MODE)
    result.add_argument(
        "--child-voice-mix", choices=("balanced", "off"),
        default=os.environ.get("MWW_CHILD_VOICE_MIX", "balanced"),
        help="English: 50%% child, 10%% teen, 40%% adult samples using JIBO/SpeechOcean and designed voices (first run downloads about 3 GB).",
    )
    result.add_argument("--samples", type=int, default=50000)
    result.add_argument("--batch-size", type=int, default=8)
    result.add_argument(
        "--voice-count",
        type=int,
        default=128,
        help=argparse.SUPPRESS,  # accepted for compatibility; direct generation ignores it
    )
    result.add_argument("--piper-model", dest="piper_models", action="append", default=[])
    support_dir = Path(
        os.environ.get("WAKEWORD_TRAINER_SUPPORT_DIR", Path.home() / ".taterwakewordtrainer")
    )
    default_data_dir = Path(
        os.environ.get("WAKEWORD_TRAINER_DATA_DIR", support_dir / "app" / "current")
    )
    result.add_argument("--data-dir", type=Path, default=default_data_dir)
    result.add_argument("--output-dir", type=Path, required=True)
    result.add_argument(
        "--ffmpeg",
        default=os.environ.get("MWW_FFMPEG_BIN") or shutil.which("ffmpeg") or "ffmpeg",
    )
    result.add_argument(
        "--engines",
        default=None,
        help="Comma-separated engines to use (qwen3, piper, pocket), e.g. one engine "
        "for a corpus built in pieces. Narrows what --tts-mode selects.",
    )
    result.add_argument(
        "--verify-phrase",
        action="store_true",
        help="Transcribe every clip and keep only those that say the phrase. "
        "Stops if the transcription model is unavailable.",
    )
    result.add_argument(
        "--piece-index",
        type=int,
        default=None,
        help="This run makes piece N (from 0) of a corpus built in pieces of --piece-size clips "
        "per engine. Each piece draws its voices and seeds from its own range of candidate "
        "numbers, which no other piece uses. The pieces together are not one run of the whole "
        "corpus cut up: a number has the voice it has in that run (Qwen3, Piper), but Qwen3's "
        "seeds are drawn anew in every piece, and the numbers of the main passes are exactly "
        "those of that run's main pass only at some sizes (25,000 or 50,000 clips per engine "
        "in pieces of 1,000 among them). The candidates that replace rejected clips come from "
        "the piece's own range, never from that run's numbers.",
    )
    result.add_argument(
        "--piece-size",
        type=int,
        default=None,
        help="Clips per engine in a full piece (the last piece may be smaller).",
    )
    result.add_argument("--dry-run", action="store_true")
    return result


def main() -> int:
    args = parser().parse_args()
    args.language = args.language.strip().lower().replace("-", "_")
    args.english_accent = normalize_english_accent(args.english_accent, args.language)
    args.tts_mode = normalize_tts_mode(args.tts_mode)
    if not args.phrase.strip():
        raise SystemExit("phrase must not be empty")
    if not args.language or any(
        character not in "abcdefghijklmnopqrstuvwxyz0123456789_"
        for character in args.language
    ):
        raise SystemExit("--language must contain only letters, digits, and underscores")
    if args.samples < 1:
        raise SystemExit("--samples must be positive")
    if args.batch_size < 1:
        raise SystemExit("--batch-size must be positive")
    if args.voice_count < 1:
        raise SystemExit("--voice-count must be positive")
    if (args.piece_index is None) != (args.piece_size is None):
        raise SystemExit("--piece-index and --piece-size go together")
    if args.piece_index is not None:
        if args.piece_index < 0 or args.piece_size < 1:
            raise SystemExit("--piece-index must not be negative and --piece-size must be positive")
        if args.samples > args.piece_size:
            raise SystemExit("--samples must not exceed --piece-size: a piece holds at most that many clips")
        if args.child_voice_mix != "off":
            raise SystemExit("A piece is generated with --child-voice-mix off; the balanced mix is planned over the whole corpus")
    requested = engine_names(args.engines)
    if args.engines is not None:
        known = set(DIRECT_CANDIDATE_FACTORS)
        if not requested or requested - known:
            raise SystemExit(f"--engines takes a comma-separated list of: {', '.join(sorted(known))}")
        provided = provided_engines()
        if provided is not None and requested - provided:
            raise SystemExit(
                f"--engines {', '.join(sorted(requested - provided))}: this install provides only "
                f"{', '.join(sorted(provided))} (MWW_TTS_ENGINES)."
            )
    generator = Generator(args)
    if args.dry_run:
        engines = generator.engines()
        report = {
            "signature": generator.signature(),
            "piper_available": generator.piper_available(),
        }
        # The question the real run asks first, so both refuse the same requests.
        message, fatal = generator.engine_selection_message()
        not_provided = generator.engines_not_provided()
        if not_provided:
            report["engines_not_provided"] = not_provided
        if message:
            report["error" if fatal else "warning"] = message
        if fatal:
            report["plan"] = {}
            print(json.dumps(report, indent=2))
            return 1
        if not engines:
            # Nothing is installed by a dry run, so say what is missing
            # instead of failing while dividing the samples among no engines.
            report["plan"] = {}
            report["error"] = (
                f"No TTS engine is available for language={args.language} mode={args.tts_mode}. "
                "A dry run does not install engines; Piper counts as available only when its "
                "interpreter, generator and model already exist."
            )
            print(json.dumps(report, indent=2))
            return 1
        try:
            report["plan"] = (
                generator.balanced_plan()
                if generator.balanced_enabled
                else distribute_samples(args.samples, engines)
            )
        except GenerationStopped as error:
            # The real run would stop for the same reason; the report says so.
            report["plan"] = {}
            report["error"] = str(error)
            print(json.dumps(report, indent=2))
            return 1
        print(json.dumps(report, indent=2))
        return 0

    with open_accelerator_lock(generator.data_dir) as lock_file:
        wait_for_accelerator(lock_file)
        generator.hf_home.mkdir(parents=True, exist_ok=True)
        try:
            generator.generate()
        except GenerationStopped as error:
            # Expected ways to fail: say why, without a traceback above it.
            raise SystemExit(f"❌ {error}") from error
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
