# Wires one wake word's training into Nix build stages.
#
# Non-confidential stages are ordinary derivations in /nix/store. Stages that
# read the user's recordings are in private-stages.nix and are built by the
# `train` program into a store under the user's home directory.
#
# Nix decides what to rebuild: a stage runs again only when one of its own
# inputs changed, and a stage nobody asks for (the wake-end boundary model,
# unless --with-boundary is given) is never built.
{ pkgs
, phrase
, language ? "en"
, languages ? null
, artifactSlug ? ""
  # Directory of TTS positives (*.wav, and .sample_metadata.jsonl when the
  # corpus has speaker metadata), or a non-empty list of such directories.
, generatedSamples
  # Augmentation corpora, each a directory of 16 kHz WAV files.
, mitRirs
, audioset
, fma
, chime
  # The extracted kahrendt/microwakeword negative feature sets: speech/,
  # dinner_party/, no_speech/, dinner_party_eval/.
, negativeDatasets
  # null keeps the step count of scripts_macos/write_training_yaml.py.
, trainingSteps ? null
, boundaryTrainingSteps ? 20000
, targetFaph ? 0.25
}:
let
  inherit (pkgs) lib;
  python = import ./python-env.nix { inherit pkgs; };

  languageArg =
    if languages == null then language
    else lib.concatStringsSep "," languages;

  generatedSampleList =
    if builtins.isList generatedSamples then
      if generatedSamples == [ ] then throw "mkTraining: generatedSamples must not be empty"
      else generatedSamples
    else [ generatedSamples ];

  # Each stage sees only the scripts it runs, so editing one script rebuilds
  # only the stages that use it.
  scriptsFor = name: files: lib.fileset.toSource {
    root = ../.;
    fileset = lib.fileset.unions files;
  } // { inherit name; };
  featureScripts = scriptsFor "feature-scripts" [
    ../scripts_macos/make_features.py
    ../scripts_macos/training_progress.py
    ../voice_mix.py
  ];
  privateStageScripts = scriptsFor "private-stage-scripts" [
    ../scripts_macos/make_features.py
    ../scripts_macos/training_progress.py
    ../scripts_macos/convert_recordings_to_pcm16.py
    ../scripts_macos/trim_silence.py
    ../scripts_macos/write_training_yaml.py
    ../scripts_macos/calibrate_detector.py
    ../scripts_macos/prepare_wake_boundary_data.py
    ../scripts_macos/write_boundary_training_yaml.py
    ../scripts_macos/package_model.py
    ../voice_mix.py
    ../wake_bundle.py
  ];

  generatedFeaturesFor = samples: pkgs.runCommand "generated-features"
    {
      # 50,000 clips produce tens of gigabytes; never try a remote builder
      # or a binary cache for them.
      preferLocalBuild = true;
      allowSubstitutes = false;
    } ''
    export HOME=$TMPDIR PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
    ln -s ${mitRirs} mit_rirs
    ln -s ${audioset} audioset_16k
    ln -s ${fma} fma_16k
    ln -s ${chime} chime_16k
    ln -s ${samples} generated_samples
    ${python}/bin/python ${featureScripts}/scripts_macos/make_features.py --feature-set generated
    mv generated_augmented_features $out
  '';

  generatedFeaturesList = map generatedFeaturesFor generatedSampleList;
  generatedFeatures =
    if builtins.isList generatedSamples then generatedFeaturesList
    else builtins.head generatedFeaturesList;

  privateStageArguments = {
    inherit phrase artifactSlug;
    language = languageArg;
    python = "${python}";
    scripts = "${privateStageScripts}";
    generatedSamples = lib.concatStringsSep ":" (map toString generatedSampleList);
    generatedFeatures = lib.concatStringsSep ":" (map toString generatedFeaturesList);
    mitRirs = "${mitRirs}";
    audioset = "${audioset}";
    fma = "${fma}";
    chime = "${chime}";
    negativeDatasets = "${negativeDatasets}";
    trainingSteps = if trainingSteps == null then "" else toString trainingSteps;
    boundaryTrainingSteps = toString boundaryTrainingSteps;
    targetFaph = toString targetFaph;
  };

  # Always single-quoted. lib.escapeShellArg leaves "en,ja" bare, and shellcheck
  # (run by writeShellApplication) rejects a bare comma inside an array.
  quoted = value: "'${lib.replaceStrings [ "'" ] [ "'\\''" ] value}'";

  train = pkgs.writeShellApplication {
    name = "mww-train";
    # `nix` itself comes from the caller's PATH: the private store must be
    # driven by the same Nix that owns /nix/store on this machine.
    runtimeInputs = [ pkgs.coreutils ];
    text = ''
      private_stages=${./private-stages.nix}
      stage_arguments=(${lib.concatStringsSep " " (lib.mapAttrsToList
        (name: value: "--argstr ${name} ${quoted value}") privateStageArguments)})
      ${builtins.readFile ./train.sh}
    '';
  };
in
{
  inherit python generatedFeatures train;
}
