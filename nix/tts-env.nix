# Everything speech generation needs, as Nix store paths: two Python
# environments, the Piper generator source, and the model files.
#
# scripts_macos/get_piper_generator.sh and scripts_macos/setup_modern_tts_envs
# build the same things with pip and git inside the data folder at run time,
# and the model libraries download weights on first use. Here every network
# fetch is a fixed-output derivation, so once `fetched` is built nothing below
# needs the network again.
{ pkgs }:
let
  inherit (pkgs) lib;
  python = pkgs.python311;

  # pip picks among a project's wheels by the macOS version it runs on, and
  # MLX publishes one wheel per macOS major version. Naming the version makes
  # the download, and so the hash below, the same on every Mac. macOS 14 is
  # the oldest version MLX has wheels for; newer systems run those wheels.
  wheelPlatform = "macosx_14_0_arm64";

  wheelsFor = { name, lock, hash }: pkgs.stdenvNoCC.mkDerivation {
    inherit name;
    nativeBuildInputs = [ python pkgs.cacert ];
    dontUnpack = true;
    buildPhase = ''
      export HOME=$TMPDIR
      python -m venv downloader
      downloader/bin/pip download --disable-pip-version-check --no-deps \
        --only-binary :all: --platform ${wheelPlatform} --dest $out -r ${lock}
    '';
    dontInstall = true;
    dontFixup = true;
    outputHashMode = "recursive";
    outputHashAlgo = "sha256";
    outputHash = hash;
  };

  # A venv in the store, filled from `wheels` without the network.
  environmentFor = { name, wheels, lock, extraInstall ? "", check }: pkgs.stdenvNoCC.mkDerivation {
    inherit name;
    nativeBuildInputs = [ python ];
    dontUnpack = true;
    buildPhase = ''
      export HOME=$TMPDIR
      python -m venv $out
      install="$out/bin/pip install --disable-pip-version-check --no-index --no-deps --find-links ${wheels}"
      $install -r ${lock}
      ${extraInstall}
      $out/bin/python -c ${lib.escapeShellArg check}
    '';
    dontInstall = true;
    dontFixup = true;
    passthru = { inherit wheels; };
  };

  # ── Piper, and the speech check (tts_reference_qa.py). Both need torch, so
  # they share one environment.
  torchLock = ./tts-torch-requirements.lock;
  torchPython = environmentFor {
    name = "mww-tts-torch-python";
    lock = torchLock;
    wheels = wheelsFor {
      name = "mww-tts-torch-wheels";
      lock = torchLock;
      hash = "sha256-cRwMOpuenu/8UCKkb5cELVKSdcnxKt4qmMHcX36U2Yw=";
    };
    check = ''
      import torch, torchaudio, numpy, piper, piper_phonemize
      import silero_vad, faster_whisper, ctranslate2, onnxruntime
      print("torch", torch.__version__, "faster-whisper", faster_whisper.__version__)
    '';
  };

  # generate_samples.py and the piper_train package it imports. The project
  # installs no modules of its own, so the checkout is used in place.
  piperGeneratorSource = pkgs.fetchFromGitHub {
    owner = "TaterTotterson";
    repo = "piper-sample-generator";
    rev = "d4fa7af249c7c65c7d625614f348e7ee54cc5830";
    hash = "sha256-DKCT/q77GD883br+gkooQGl2HfCQqK9jZp/HXk/vvA4=";
  };

  # ── Qwen3-TTS on MLX.
  mlxLock = ./tts-mlx-requirements.lock;
  mlxAudio = pkgs.fetchFromGitHub {
    owner = "Blaizzy";
    repo = "mlx-audio";
    rev = "223afd602c6d583455bdb9f181b91fc090f4aff9";
    hash = "sha256-7O9PnlHEc3wJa3Xc9UKzlVxxaotb1goXyG4DcMe1SqI=";
  };
  mlxPython = environmentFor {
    name = "mww-tts-mlx-python";
    lock = mlxLock;
    wheels = wheelsFor {
      name = "mww-tts-mlx-wheels";
      lock = mlxLock;
      hash = "sha256-zKPMVEqJ8X/rhQbtkafE6y9koVM9OkGy1ZTxIkvULR0=";
    };
    extraInstall = ''
      cp -r ${mlxAudio} mlx-audio
      chmod -R u+w mlx-audio
      $install --no-build-isolation ./mlx-audio
    '';
    # Importing mlx.core does not need a GPU; evaluating an array does, and the
    # build may run where none is reachable.
    check = ''
      import mlx.core, soundfile
      from mlx_audio.tts import load
      from mlx_audio.audio_io import write
      from mlx_audio.version import __version__
      print("mlx-audio", __version__)
    '';
  };

  # ── Model files. nix/tts-models.json lists every file with its hash, taken
  # with `nix store prefetch-file`. A model is a folder of links to the
  # fetched files, laid out as the model libraries expect a local model.
  models = lib.importJSON ./tts-models.json;
  storeName = path: lib.strings.sanitizeDerivationName (builtins.replaceStrings [ "/" ] [ "-" ] path);
  modelFolder = name: files: pkgs.linkFarm name (lib.mapAttrsToList
    (path: file: {
      name = path;
      path = pkgs.fetchurl { name = storeName path; inherit (file) url hash; };
    })
    files);
  huggingFaceModel = name: model: modelFolder name (lib.mapAttrs
    (path: hash: {
      url = "https://huggingface.co/${model.repo}/resolve/${model.rev}/${path}";
      inherit hash;
    })
    model.files);

  qwenVoiceDesignModel = huggingFaceModel "qwen3-tts-voice-design" models.qwenVoiceDesign;
  qwenBaseModel = huggingFaceModel "qwen3-tts-base" models.qwenBase;
  whisperSmallEn = huggingFaceModel "faster-whisper-small-en" models.whisperSmallEn;
  whisperSmall = huggingFaceModel "faster-whisper-small" models.whisperSmall;
  piperEnglishModel = modelFolder "piper-libritts-r-medium" models.piperLibrittsR.files;

  # piper-sample-generator with the English voice in models/, the layout
  # tts_generate_samples.py looks for. The voice's .json is part of the
  # checkout; only the weights are a separate download.
  piperRoot = pkgs.runCommandLocal "piper-sample-generator" { } ''
    mkdir -p $out/models
    for entry in ${piperGeneratorSource}/*; do
      case "$(basename "$entry")" in
        models) ln -s "$entry"/* $out/models/ ;;
        *) ln -s "$entry" $out/ ;;
      esac
    done
    ln -s ${piperEnglishModel}/en_US-libritts_r-medium.pt $out/models/
    test -f $out/models/en_US-libritts_r-medium.pt.json
  '';

  # ── Environment variables for scripts_macos/tts_generate_samples.py and its
  # workers: where each interpreter and model is. They are kept in parts so
  # that a build stage can be given only what it runs. A stage is built again
  # whenever anything it was given changes.
  common = {
    # tts_reference_qa.py: speech detection, and Whisper for the phrase check.
    MWW_TTS_QA_PYTHON = "${torchPython}/bin/python";
    MWW_FFMPEG_BIN = "${pkgs.ffmpeg}/bin/ffmpeg";
    # onnxruntime reports its use to Microsoft unless told not to. It sends
    # through the system's own HTTP stack, which ignores proxy variables, so
    # nix/offline.nix cannot stop it. Piper and the speech check load it.
    ORT_DISABLE_TELEMETRY = "1";
  };
  # The speech check uses the English-only model for English and the
  # multilingual one for everything else.
  whisperFor = language:
    if language == "en" then { MWW_WHISPER_SMALL_EN_PATH = "${whisperSmallEn}"; }
    else { MWW_WHISPER_SMALL_PATH = "${whisperSmall}"; };
  # The engines this package provides, in the order a corpus joins them.
  # Pocket TTS needs a Hugging Face login for its gated voice-cloning
  # weights, so it cannot be a fixed input.
  engines = [ "qwen3" "piper" ];
  engineEnvironment = {
    piper = {
      MWW_PIPER_PYTHON = "${torchPython}/bin/python";
      MWW_PIPER_ROOT = "${piperRoot}";
    };
    qwen3 = {
      MWW_QWEN_PYTHON = "${mlxPython}/bin/python";
      MWW_QWEN_DESIGN_MODEL_PATH = "${qwenVoiceDesignModel}";
    };
  };
in
{
  inherit torchPython mlxPython piperRoot engines;
  inherit qwenVoiceDesignModel qwenBaseModel whisperSmallEn whisperSmall;
  piperEnglishModelFile = "${piperRoot}/models/en_US-libritts_r-medium.pt";

  # For a build stage that runs one engine in one language.
  stageEnvironment = { engine, language, verifyPhrase }:
    common
    // lib.optionalAttrs verifyPhrase (whisperFor language)
    // engineEnvironment.${engine}
    // { MWW_TTS_ENGINES = engine; };

  # For the CLI: every engine and both speech-check models. The Base model
  # is the one Qwen3 clones voices with (--child-voice-mix balanced).
  environment =
    common
    // whisperFor "en"
    // whisperFor "other"
    // engineEnvironment.piper
    // engineEnvironment.qwen3
    // {
      MWW_QWEN_CLONE_MODEL_PATH = "${qwenBaseModel}";
      MWW_TTS_ENGINES = lib.concatStringsSep "," engines;
    };
}
