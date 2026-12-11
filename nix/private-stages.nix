# Stages that read confidential recordings: personal positives and reviewed
# false wakes, and everything derived from them (trimmed copies, features,
# checkpoints, build logs).
#
# This file is evaluated against a store in the user's home directory, never
# against /nix/store:
#
#   nix build --impure --store "local?store=$DIR/store&state=$DIR/state&log=$DIR/log" \
#     -f private-stages.nix package --argstr ...
#
# The reason is that /nix/store is readable by every account on the machine,
# and on macOS its volume is outside FileVault. Features are confidential too:
# speech reconstructed from them is intelligible.
#
# The price is that this store cannot use binary caches, so the stages do not
# depend on nixpkgs. Tools and non-confidential inputs that were built in
# /nix/store arrive as plain path strings. Those paths contain their hash, so
# a changed input still changes the derivation and rebuilds the stage. Builds
# here run as the invoking user without a sandbox and read /nix/store directly.
{ system ? builtins.currentSystem
, python            # /nix/store path of nix/python-env.nix
, scripts           # /nix/store path holding scripts_macos/, voice_mix.py, wake_bundle.py
, generatedSamples  # /nix/store path of the TTS positives
, generatedFeatures # /nix/store path of the generated-speech feature set
, mitRirs
, audioset
, fma
, chime
, negativeDatasets
, phrase
, language ? "en"
, artifactSlug ? ""
, personalDir ? ""  # absolute path outside any store, or "" for none
, negativeDir ? ""  # absolute path outside any store, or "" for none
, trainingSteps ? ""  # "" keeps the step count of write_training_yaml.py
, boundaryTrainingSteps ? "20000"
, targetFaph ? "0.25"
}:
let
  wavFiles = name: dir:
    if dir == "" then null
    else
      let
        imported = builtins.path {
          inherit name;
          path = dir;
          filter = path: type: type == "directory" || builtins.match ".*\\.wav" path != null;
        };
        hasWav = builtins.any (n: builtins.match ".*\\.wav" n != null)
          (builtins.attrNames (builtins.readDir imported));
      in
      if hasWav then imported else null;

  personalRaw = wavFiles "personal-samples" personalDir;
  reviewedNegatives = wavFiles "reviewed-negative-samples" negativeDir;

  orEmpty = value: if value == null then "" else value;

  stage = name: env: script: derivation ({
    inherit name system python scripts;
    builder = "/bin/sh";
    PATH = "/usr/bin:/bin";
    args = [ "-euc" ''
      export HOME="$TMPDIR" PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
      cd "$TMPDIR"
      ${script}
    '' ];
  } // env);

  augmentation = { inherit mitRirs audioset fma chime; };
  linkAugmentation = ''
    ln -s "$mitRirs" mit_rirs
    ln -s "$audioset" audioset_16k
    ln -s "$fma" fma_16k
    ln -s "$chime" chime_16k
  '';

  # The arguments train_microwakeword_macos.sh passes for both models.
  trainAndExport = config: ''
    "$python/bin/python" -m microwakeword.model_train_eval \
      --training_config="${config}" \
      --train 1 \
      --restore_checkpoint 1 \
      --test_tf_nonstreaming 0 \
      --test_tflite_nonstreaming 0 \
      --test_tflite_nonstreaming_quantized 0 \
      --test_tflite_streaming 0 \
      --test_tflite_streaming_quantized 1 \
      --use_weights "best_weights" \
      mixednet \
      --pointwise_filters "128,128,128,128" \
      --repeat_in_block "1,1,1,1" \
      --mixconv_kernel_sizes "[5], [7,11], [9,15], [23]" \
      --residual_connection "0,0,0,0" \
      --first_conv_filters 64 \
      --first_conv_kernel_size 5 \
      --stride 2
  '';
  exportedModel = "tflite_stream_state_internal_quant/stream_state_internal_quant.tflite";

  # Recordings arrive in any WAV encoding and sample rate. Feature extraction
  # reads integer PCM only and assumes one format per folder, so every
  # recording is first rewritten as 16 kHz mono PCM16.
  #
  # trim_silence.py cuts trailing silence at a random offset, so its result is
  # kept as a stage: the same recordings always train from the same cut.
  personalSamples =
    if personalRaw == null then null
    else stage "personal-samples-trimmed" { inherit personalRaw; } ''
      "$python/bin/python" "$scripts/scripts_macos/convert_recordings_to_pcm16.py" \
        --input "$personalRaw" --output personal_samples
      "$python/bin/python" "$scripts/scripts_macos/trim_silence.py"
      mv personal_samples "$out"
    '';

  # Feature extraction leaves out clips of five seconds or more, so a longer
  # recording is cut into pieces and all of it is trained on.
  reviewedNegativeSamples =
    if reviewedNegatives == null then null
    else stage "reviewed-negative-samples-pcm16" { inherit reviewedNegatives; } ''
      "$python/bin/python" "$scripts/scripts_macos/convert_recordings_to_pcm16.py" \
        --input "$reviewedNegatives" --output "$out" --split-seconds 4
    '';

  featureSet = { name, featureSet, samplesLink, samples, outputDir }:
    stage name (augmentation // { inherit samples; }) ''
      ${linkAugmentation}
      [ -e "${samplesLink}" ] || ln -s "$samples" "${samplesLink}"
      "$python/bin/python" "$scripts/scripts_macos/make_features.py" --feature-set ${featureSet}
      mv "${outputDir}" "$out"
    '';

  personalFeatures =
    if personalSamples == null then null
    else featureSet {
      name = "personal-features";
      featureSet = "personal";
      samplesLink = "personal_samples";
      samples = personalSamples;
      outputDir = "personal_augmented_features";
    };

  reviewedNegativeFeatures =
    if reviewedNegativeSamples == null then null
    else featureSet {
      name = "reviewed-negative-features";
      featureSet = "reviewed_negative";
      samplesLink = "negative_samples";
      samples = reviewedNegativeSamples;
      outputDir = "reviewed_negative_features";
    };

  # write_training_yaml.py adds every feature directory that exists, so a
  # stage links exactly the sets it was given.
  linkDetectorFeatures = ''
    set -f
    old_ifs=$IFS
    IFS=:
    set -- $generatedFeatures
    IFS=$old_ifs
    set +f
    if [ "$#" -eq 1 ]; then
      ln -s "$1" generated_augmented_features
    else
      i=0
      for gf in "$@"; do
        ln -s "$gf" "$(printf 'generated_augmented_features_%02d' "$i")"
        i=$((i + 1))
      done
    fi
    ln -s "$negativeDatasets" negative_datasets
    if [ -n "$personalFeatures" ]; then ln -s "$personalFeatures" personal_augmented_features; fi
    if [ -n "$reviewedNegativeFeatures" ]; then ln -s "$reviewedNegativeFeatures" reviewed_negative_features; fi
  '';
  detectorFeatures = {
    inherit generatedFeatures negativeDatasets;
    personalFeatures = orEmpty personalFeatures;
    reviewedNegativeFeatures = orEmpty reviewedNegativeFeatures;
  };

  # $out/wakeword is the train_dir of microwakeword: exported model,
  # calibration, weights and checkpoints.
  detector = stage "detector" (detectorFeatures // { inherit trainingSteps targetFaph; }) ''
    ${linkDetectorFeatures}
    "$python/bin/python" "$scripts/scripts_macos/write_training_yaml.py"
    if [ -n "$trainingSteps" ]; then
      "$python/bin/python" -c "
    import sys, yaml
    config = yaml.safe_load(open('training_parameters.yaml'))
    config['training_steps'] = [int(sys.argv[1])]
    yaml.dump(config, open('training_parameters.yaml', 'w'))
    " "$trainingSteps"
    fi
    ${trainAndExport "training_parameters.yaml"}
    model="trained_models/wakeword/${exportedModel}"
    calibration="trained_models/wakeword/tflite_stream_state_internal_quant/detection_calibration.json"
    if ! "$python/bin/python" "$scripts/scripts_macos/calibrate_detector.py" \
      --training-config "trained_models/wakeword/training_config.yaml" \
      --model "$model" \
      --output "$calibration" \
      --include-near-misses --reuse-matching \
      --target-faph "$targetFaph" --recall-margin 0.005 \
      --window-sizes 3,4,5,6,7 --cutoff-min 0.95 --cutoff-max 1.00; then
      echo "Detector calibration failed; packaging will use default detector settings."
      rm -f "$calibration"
    fi
    mkdir "$out"
    mv trained_models/wakeword "$out/wakeword"
    cp training_parameters.yaml "$out/training_parameters.yaml"
  '';

  # ── Wake-end boundary model. Nothing below is built unless packageWithBoundary
  # or one of these attributes is requested.
  boundarySamples = stage "boundary-negative-samples"
    { inherit generatedSamples; personalSamples = orEmpty personalSamples; } ''
    set -f
    old_ifs=$IFS
    IFS=:
    set -- $generatedSamples
    IFS=$old_ifs
    set +f
    i=0
    pos_args=""
    for gs in "$@"; do
      dir="$(printf 'generated_samples_%02d' "$i")"
      ln -s "$gs" "$dir"
      pos_args="$pos_args --positive-dir $dir"
      i=$((i + 1))
    done
    if [ -n "$personalSamples" ]; then
      ln -s "$personalSamples" personal_samples
      pos_args="$pos_args --positive-dir personal_samples"
    fi
    "$python/bin/python" "$scripts/scripts_macos/prepare_wake_boundary_data.py" \
      $pos_args \
      --output-dir boundary_negative_samples \
      --variants 2
    mv boundary_negative_samples "$out"
  '';

  boundaryFeatures = featureSet {
    name = "boundary-negative-features";
    featureSet = "boundary";
    samplesLink = "boundary_negative_samples";
    samples = boundarySamples;
    outputDir = "boundary_negative_features";
  };

  boundaryModel = stage "boundary-model"
    (detectorFeatures // { inherit detector boundaryFeatures boundaryTrainingSteps; }) ''
    ${linkDetectorFeatures}
    ln -s "$boundaryFeatures" boundary_negative_features
    "$python/bin/python" "$scripts/scripts_macos/write_boundary_training_yaml.py" \
      --source "$detector/training_parameters.yaml" \
      --output boundary_training_parameters.yaml \
      --train-dir trained_models/wake_boundary \
      --features-dir boundary_negative_features \
      --steps "$boundaryTrainingSteps"
    ${trainAndExport "boundary_training_parameters.yaml"}
    model="trained_models/wake_boundary/${exportedModel}"
    if [ "$(wc -c < "$model")" -gt 204800 ]; then
      echo "Wake boundary model exceeds the 200 KiB Echo contract." >&2
      exit 1
    fi
    calibration="trained_models/wake_boundary/tflite_stream_state_internal_quant/boundary_calibration.json"
    if ! "$python/bin/python" "$scripts/scripts_macos/calibrate_detector.py" \
      --training-config "$detector/wakeword/training_config.yaml" \
      --model "$model" \
      --output "$calibration" \
      --target-faph 1.0 --recall-margin 0.01 \
      --window-sizes 1 --cutoff-min 0.50 --cutoff-max 0.99; then
      echo "Wake boundary calibration failed; packaging will use threshold 0.80."
      rm -f "$calibration"
    fi
    mkdir "$out"
    mv trained_models/wake_boundary "$out/wake_boundary"
  '';

  packageWith = name: boundary: stage name
    { inherit detector phrase language artifactSlug; boundaryModel = orEmpty boundary; } ''
    mkdir trained_models
    ln -s "$detector/wakeword" trained_models/wakeword
    if [ -n "$boundaryModel" ]; then
      ln -s "$boundaryModel/wake_boundary" trained_models/wake_boundary
      boundary_arguments=""
    else
      boundary_arguments="--skip-boundary"
    fi
    if [ -n "$artifactSlug" ]; then
      "$python/bin/python" "$scripts/scripts_macos/package_model.py" \
        "$phrase" "$language" \
        "trained_models/wakeword/tflite_stream_state_internal_quant/detection_calibration.json" \
        --output-dir "$out" \
        --artifact-slug "$artifactSlug" \
        $boundary_arguments \
        --name-by-wake-word
    else
      "$python/bin/python" "$scripts/scripts_macos/package_model.py" \
        "$phrase" "$language" \
        "trained_models/wakeword/tflite_stream_state_internal_quant/detection_calibration.json" \
        --output-dir "$out" \
        $boundary_arguments \
        --name-by-wake-word
    fi
  '';
in
{
  inherit personalSamples personalFeatures reviewedNegativeFeatures detector;
  inherit boundarySamples boundaryFeatures boundaryModel;

  # <word>.tflite, <word>.esphome.json and <word>.wake-bundle.json.
  package = packageWith "wake-word-package" null;
  # The same plus <word>.boundary.tflite and the bundle's wake_boundary entry.
  packageWithBoundary = packageWith "wake-word-package-with-boundary" boundaryModel;
}
