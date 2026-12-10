# Training as Nix build stages

`flake.nix` offers the MicroWakeWord detector training as a chain of Nix
derivations. Nix then answers the two questions the shell script answers with
cache keys and flags:

- **What must be rebuilt?** A stage runs again only when one of its own inputs
  changed. Adding a recording rebuilds that recording's feature set and the
  training; the generated-speech features are reused.
- **What can be left out?** A stage nobody asks for is not built. The wake-end
  boundary model is only trained with `--with-boundary`.

`train_microwakeword_macos.sh` and the app are unchanged and do not use any of
this.

## Two stores

Recordings of real voices are confidential, and so is everything derived from
them. Features count: speech reconstructed from a feature file is
intelligible.

`/nix/store` is readable by every account on the machine, and on macOS its
volume is not covered by FileVault. So the stages are split:

| Store | Holds |
|---|---|
| `/nix/store` | Python environment, generated-speech features, and the inputs you pass in (TTS positives, augmentation corpora, negative feature sets) |
| A private store in your home directory | Your recordings, their trimmed copies, their features, checkpoints, the trained model, and the build logs of these stages |

The private store is an ordinary Nix store at another location, created with
mode 700. Deleting it is one command and leaves nothing behind in `/nix/store`:

```bash
mww-train --private-store ~/.local/share/mww-private --delete-private-store
```

Stages in the private store cannot use binary caches. They take the tools
built in `/nix/store` as path strings and run without a sandbox, as your own
user. They therefore need a Nix with `sandbox = false`, which is the macOS
default.

## Use

Build the training program for one wake word from another flake:

```nix
training = mww-trainer.lib.mkTraining {
  phrase = "hey tater";
  generatedSamples = ./generated_samples;   # TTS positives
  mitRirs = ./mit_rirs;                     # augmentation corpora
  audioset = ./audioset_16k;
  fma = ./fma_16k;
  chime = ./chime_16k;
  negativeDatasets = ./negative_datasets;   # kahrendt/microwakeword feature sets
};
# training.train is the mww-train program.
```

Then train:

```bash
mww-train --private-store ~/.local/share/mww-private --out ./models --personal ./personal_samples --negative ./negative_samples
```

`--out` receives `<word>.tflite`, `<word>.esphome.json` and
`<word>.wake-bundle.json`. `--personal` and `--negative` are optional and are
read in place; only `*.wav` files are taken.

## Stages

| Stage | Store | Inputs |
|---|---|---|
| Python environment | `/nix/store` | `nix/python-requirements.lock`, three pinned Git revisions |
| Generated-speech features | `/nix/store` | TTS positives, augmentation corpora, `make_features.py` |
| Trimmed personal recordings | private | `--personal` |
| Personal features | private | trimmed recordings, augmentation corpora |
| Reviewed-negative features | private | `--negative`, augmentation corpora |
| Detector (training, export, calibration) | private | every feature set above, negative feature sets |
| Package | private | detector |
| Boundary samples, features, model | private | only with `--with-boundary` |

## Differences from the shell script

- Every Python package is pinned. The script installs most of them unpinned
  and pulls `micro-wake-word` from its `main` branch on each run.
- TTS generation and dataset downloads are not stages; their results are
  inputs.
- Generated near-miss negatives and hard-negative mining are not included.
