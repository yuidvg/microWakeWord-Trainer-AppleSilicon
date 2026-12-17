# The Python environment every training stage runs in.
#
# train_microwakeword_macos.sh builds the same environment with pip at run
# time, mostly without version pins. Here each package is pinned:
# python-requirements.lock for PyPI wheels, a Git revision for the three
# packages installed from source.
{ pkgs }:
let
  python = pkgs.python311;

  wheels = pkgs.stdenvNoCC.mkDerivation {
    name = "mww-training-wheels";
    nativeBuildInputs = [ python pkgs.cacert ];
    dontUnpack = true;
    # --platform: without it pip picks wheels by the macOS version it runs
    # on, and the hash below would hold only on some Macs (see tts-env.nix).
    buildPhase = ''
      export HOME=$TMPDIR
      python -m venv downloader
      downloader/bin/pip download --disable-pip-version-check --no-deps \
        --only-binary :all: --platform macosx_14_0_arm64 --dest $out -r ${./python-requirements.lock}
    '';
    dontInstall = true;
    dontFixup = true;
    outputHashMode = "recursive";
    outputHashAlgo = "sha256";
    outputHash = "sha256-cGThouKmkQS+0EkkakNB2FO8lCs6EEDlpNhI6cAoIgA=";
  };

  microWakeWord = pkgs.fetchFromGitHub {
    owner = "TaterTotterson";
    repo = "micro-wake-word";
    rev = "a0e65737816dd82fbf4b50de7491495427f79e63";
    hash = "sha256-mk+ZidfDnhQ5zu0j/ihuOj/NK0R+RWSFJduwtNAtu60=";
  };
  pymicroFeatures = pkgs.fetchFromGitHub {
    owner = "puddly";
    repo = "pymicro-features";
    rev = "e1d3f88183e12bb8af2df9e399ea157af7393762";
    hash = "sha256-UxChSxjyh2NOUTLLkbGChuU2i00nhcUFCILM/9bQnBM=";
  };
  audioMetadata = pkgs.fetchFromGitHub {
    owner = "whatsnowplaying";
    repo = "audio-metadata";
    rev = "d4ebb238e6a401bb1a5aaaac60c9e2b3cb30929f";
    hash = "sha256-3X1RDnUf5pBrKGPyxQEcpN0sCTdShxjQzpIJICYi8/k=";
  };
in
pkgs.stdenv.mkDerivation {
  name = "mww-training-python";
  nativeBuildInputs = [ python ];
  dontUnpack = true;
  buildPhase = ''
    export HOME=$TMPDIR
    python -m venv $out
    install="$out/bin/pip install --disable-pip-version-check --no-index --no-deps --find-links ${wheels}"
    $install -r ${./python-requirements.lock}

    # pymicro-features is a C++ extension; build it against the pinned
    # setuptools and pybind11 instead of an isolated build environment.
    cp -r ${pymicroFeatures} pymicro-features
    chmod -R u+w pymicro-features
    $install --no-build-isolation ./pymicro-features

    # microwakeword and audio-metadata are pure Python. The script installs
    # microwakeword in editable mode, which is a path entry as well.
    site_packages=$out/lib/python${python.pythonVersion}/site-packages
    printf '%s\n' ${microWakeWord} ${audioMetadata}/src > $site_packages/mww-sources.pth

    $out/bin/python -c "
    import microwakeword.audio.clips, microwakeword.model_train_eval
    import pymicro_features, audio_metadata, mmap_ninja, silero_vad, soundfile, librosa, yaml
    import tensorflow, keras, torch
    print('tensorflow', tensorflow.__version__, 'keras', keras.__version__, 'torch', torch.__version__)
    "
  '';
  dontInstall = true;
  dontFixup = true;
  passthru = { inherit wheels microWakeWord; };
}
