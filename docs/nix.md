# Train with Nix

`flake.nix` offers the MicroWakeWord detector training as Nix build stages.
It is a second way to train, for people who already use Nix.
`train_microwakeword_macos.sh` and the app do not use it and are unchanged.

What you get compared with the shell script:

- **Only changed stages run.** Adding one recording rebuilds that recording's
  features and the training. The generated-speech features, the largest
  stage, are reused.
- **Unrequested stages do not run.** The wake-end boundary model is trained
  only with `--with-boundary`.
- **Recordings stay private.** Nothing derived from your recordings is
  written to `/nix/store`.
- **Versions are pinned.** Every Python package has a fixed version.

Contents: [Requirements](#requirements) · [Set up](#set-up) ·
[Train](#train) · [Confidential recordings](#confidential-recordings) ·
[Delete](#delete) · [Stages](#stages) · [Limits](#limits)

## Requirements

- An Apple Silicon Mac.
- Nix with flakes enabled and `sandbox = false`. That is the default on
  macOS. Check with `nix config show sandbox`.
- Inputs that the flake does not produce. Run `nix run .#tts -- ...`
  (or `train_microwakeword_macos.sh`) to generate TTS positives (`generated_samples/`),
  and supply `mit_rirs/`, `audioset_16k/`, `fma_16k/`, `chime_16k/`, and `negative_datasets/`:

  | Input | Folder in the data folder |
  |---|---|
  | TTS positives | `generated_samples/` |
  | Augmentation corpora | `mit_rirs/`, `audioset_16k/`, `fma_16k/`, `chime_16k/` |
  | Negative feature sets | `negative_datasets/` |

## Set up

Create a flake that names the inputs and exposes the training program.
Replace `/path/to/data` with the folder that holds the inputs.

```nix
{
  inputs.mww-trainer.url = "github:yuidvg/microWakeWord-Trainer-AppleSilicon";

  outputs = { self, mww-trainer }:
    let
      data = name: builtins.path { path = /path/to/data + "/${name}"; inherit name; };
      training = mww-trainer.lib.mkTraining {
        phrase = "hey tater";
        languages = [ "en" ];           # or language = "en"
        artifactSlug = "hey_tater";     # optional filename stem
        targetFaph = 0.25;              # calibration FAPH limit
        generatedSamples = [ (data "generated_samples") ]; # path or non-empty list
        mitRirs = data "mit_rirs";
        audioset = data "audioset_16k";
        fma = data "fma_16k";
        chime = data "chime_16k";
        negativeDatasets = data "negative_datasets";
      };
    in
    {
      apps.aarch64-darwin.train = {
        type = "app";
        program = "${training.train}/bin/mww-train";
      };
    };
}
```

These inputs are copied into `/nix/store`, about 38 GB for a 50,000-sample
corpus. Do not pass a folder of real recordings here; those go to
`--personal` and `--negative` when you train.

A flake reads paths outside itself only with `--impure`, so the commands
below carry that flag.

## Train

```bash
nix run --impure .#train -- --private-store ~/.local/share/mww-private --out ./models --personal ./personal_samples --negative ./negative_samples
```

| Argument | Meaning |
|---|---|
| `--private-store DIR` | Required. Where everything derived from your recordings is kept. Created with mode 700. Must be outside `/nix`. |
| `--out DIR` | Required. Receives `<word>.tflite`, `<word>.esphome.json` and `<word>.wake-bundle.json`. |
| `--personal DIR` | Optional. Recordings of the wake word. |
| `--negative DIR` | Optional. Recordings that must not wake the device. |
| `--with-boundary` | Also trains the wake-end boundary model and writes `<word>.boundary.tflite`. |
| `--delete-private-store` | Deletes `--private-store` and exits. See [Delete](#delete). |

Recordings are read in place. Only `*.wav` files directly inside the folder
are used. Any WAV encoding, sample rate and channel count is accepted; the
training works on 16 kHz mono 16-bit copies. Length is handled per folder:

- `--negative`: a recording longer than 4 seconds is cut into 4-second pieces,
  and every piece is used.
- `--personal`: one file is one utterance of the wake word. A file of 5
  seconds or more is not used, and the build log names it.

Without `--personal` and `--negative` the model is trained on
generated speech alone, and the private store then holds nothing
confidential.

Run the same command again after you add, change or remove a recording.
What reruns:

| You changed | Stages that run again |
|---|---|
| Nothing | None |
| A file in `--personal` | Convert and trim, personal features, detector, package |
| A file in `--negative` | Convert, reviewed-negative features, detector, package |
| TTS positives or an augmentation corpus | Every feature set, detector, package |
| Added `--with-boundary` | Boundary samples, boundary features, boundary model, package |

## Confidential recordings

Recordings of real voices are confidential, and so is everything computed
from them. That includes the feature files: speech rebuilt from a feature
file is intelligible.

`/nix/store` is the wrong place for such data. Every account on the Mac can
read it, and its volume is not covered by FileVault. So the stages are split
between two stores:

| Store | Holds |
|---|---|
| `/nix/store` | Python environment, generated-speech features, and the inputs named in your flake |
| `--private-store` | A copy of your recordings, their converted and trimmed copies, their features, checkpoints, the trained model, and the build logs of these stages. The logs contain the file names of your recordings. |

The private store is an ordinary Nix store at another location. Its stages
run as your own user and take the tools built in `/nix/store` as paths.

To keep the recordings private you need to do three things:

1. Put `--private-store` on a FileVault volume, in a folder that is not
   synced or backed up to a place you do not control. A folder in your home
   directory on the internal disk qualifies when FileVault is on.
2. Keep the folders you pass to `--personal` and `--negative` in such a
   place as well. The training reads them where they are.
3. Never name a folder of real recordings in the flake. Flake inputs go to
   `/nix/store`.

What the split does not protect against:

- Programs running as your own user can read the private store, as they can
  read the rest of your home directory.
- The model files in `--out` are trained on your recordings. They hold
  weights, not audio.

## Delete

**Everything derived from your recordings.** One command removes the private
store: copies of the recordings, features, checkpoints and logs. Nothing of
it exists in `/nix/store`.

```bash
nix run --impure .#train -- --private-store ~/.local/share/mww-private --delete-private-store
```

Deleting the folder by hand does the same. Store paths are read-only, so make
them writable first:

```bash
chmod -R u+w ~/.local/share/mww-private && rm -rf ~/.local/share/mww-private
```

**One recording.** Remove the file from your recordings folder, delete the
private store as above, and train again. Training again alone is not enough:
it builds a model without that recording, but the copies made for earlier
runs stay in the private store until you delete it. The generated-speech
features are in `/nix/store` and are reused, so the cost is the features of
your recordings plus one training.

**Your originals and the model.** The command does not touch the folders you
passed to `--personal` and `--negative`, or the files in `--out`. Delete them
yourself.

**The non-confidential data in `/nix/store`.** Remove the flake's `result`
links if you made any, then run:

```bash
nix store gc
```

## Stages

| Stage | Store | Inputs |
|---|---|---|
| Python environment | `/nix/store` | `nix/python-requirements.lock`, three pinned Git revisions |
| Generated-speech features | `/nix/store` | TTS positives, augmentation corpora, `make_features.py` |
| Personal recordings as 16 kHz mono PCM16, trailing silence trimmed | private | `--personal` |
| Personal features | private | trimmed recordings, augmentation corpora |
| Reviewed negatives as 16 kHz mono PCM16, long ones cut into pieces | private | `--negative` |
| Reviewed-negative features | private | converted negatives, augmentation corpora |
| Detector: training, export, calibration | private | every feature set above, negative feature sets |
| Package | private | detector |
| Boundary samples, features, model | private | only with `--with-boundary` |

The stage definitions are in `nix/training.nix` (for `/nix/store`) and
`nix/private-stages.nix` (for the private store).

## Limits

- Augmentation dataset downloads are not stages. Their results are
  inputs. Use `nix run .#tts -- "<phrase>" --language <code> --samples <n> --data-dir <dir> --output-dir <dir>/<out>` to generate synthetic positives via Nix without Homebrew.
- Generated near-miss negatives, hard-negative mining and the on-device
  verifier are not included.
- The private stages need `sandbox = false`.
- The package versions were resolved on 2026-12-09. The shell script
  installs most packages unpinned and pulls `micro-wake-word` from its `main`
  branch on each run, so the two can differ.
