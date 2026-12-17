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
# nix/train.sh is the program that does it, with the settings that keep the
# build on this Mac and the folder's name safe inside that address. The same
# program with --dry-run evaluates this file without building, which is how
# the `check` of nix/training.nix tells in seconds whether a training can be
# assembled. Build `check` first: nothing makes the feature stages wait for
# it.
#
# wavFiles below refuses to import recordings when this file is evaluated
# against /nix/store after all, which is what leaving out --store does. It
# also refuses a folder that arrives as a Nix path (--arg where the line
# above has --argstr), and it stops at a store address that reaches the Nix
# daemon, which keeps everything in /nix/store, or that names a store which
# keeps its files in /nix/store under another name.
#
# What it cannot prevent, because Nix does it without asking this file:
#
#   Text that Nix made from a path (--arg personalDir '"''${./recordings}"').
#   Nix copies the whole folder into the store when it makes the text, which
#   is when wavFiles first looks at the argument: no test of this file comes
#   before the copy. wavFiles sees it and says where the copy is.
#
#   --eval-store. With it the recordings are imported into the store named
#   there, nothing looks wrong from inside, and `nix build` copies them to the
#   store it builds in afterwards. Never build this file with --eval-store.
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
#
# Training is cut into stretches of `trainingSegmentSteps` steps, one stage
# each. A stage takes the previous stage's weights and training state and
# continues from there, so a crash loses the stretch in progress and the next
# run of the same command resumes after the last finished one.
#
# Every stage of a chain keeps the whole training folder as it was when its
# stretch ended. The files a later stage does not change are clones of the
# earlier stage's (APFS shares their blocks), so the chain takes little more
# room than the last stage alone, although each stage's size counts them.
#
# No argument of a training has a default. Nix passes a file's function only
# the --argstr names the function lists and drops the others without a word,
# so with a default a name that was misspelt on one side would train with the
# default: without the recordings, or for another language. Without one, a
# name that is not passed stops the evaluation, and nix/training.nix compares
# its names with the ones listed here.
{ system ? builtins.currentSystem
, python            # /nix/store path of nix/python-env.nix
  # /nix/store paths, each holding the scripts of one kind of stage and no
  # others, so that editing a script rebuilds the stages that run it and
  # the stages that take their output, and no others. nix/training.nix lists
  # the files of each.
, conversionScripts # rewriting recordings as 16 kHz mono PCM16
, recordingScripts  # the same and trimming silence
, featureScripts
, featureStageScripts # the same and feature_stages.py, for features built in stages
, detectorTrainingScripts # a stretch of detector training
, detectorScripts         # the last stretch, export and calibration
, boundarySampleScripts
, boundaryTrainingScripts
, boundaryScripts
, packageScripts
, generatedSamples  # /nix/store path of the TTS positives
, generatedFeatures # /nix/store path of the generated-speech feature set
, mitRirs
, audioset
, fma
, chime
, negativeDatasets
, phrase
, language          # "en", or several joined by commas: "en,ja"
, artifactSlug      # "" names the files after the phrase
, personalDir       # absolute path outside any store, or "" for none
, negativeDir       # absolute path outside any store, or "" for none
, trainingSteps     # "" keeps the step count of write_training_yaml.py
, boundaryTrainingSteps
  # Steps per training stage; a multiple of the evaluation interval (500).
  # About 930 steps run per minute on an M-series Mac, so 5000 puts at most
  # five to six minutes of training at risk. "0" trains in a single stage.
, trainingSegmentSteps
  # Stages the features of the boundary model's clips are built in; "0" or "1"
  # builds them in a single stage. A stage is not made smaller than
  # featureStageMinimum passes over a clip.
, boundaryFeatureStages
, featureStageMinimum
, targetFaph
}:
let
  # Every value arrives as text. One that is not the number it has to be
  # stops the evaluation here, by name: `mww-train --dry-run` and a training's
  # check then fail in seconds, and not the first training stage after hours
  # of feature extraction.
  wholeNumber = name: text:
    if builtins.match "0|[1-9][0-9]*" text != null then builtins.fromJSON text
    else throw "${name} must be a whole number, zero or more, not \"${text}\"";
  # scripts_macos/train_segment.py refuses a stretch that does not end where
  # training is evaluated and its weights are saved, every 500 steps
  # (write_training_yaml.py).
  segmentSteps =
    let steps = wholeNumber "trainingSegmentSteps" trainingSegmentSteps;
    in
    if steps / 500 * 500 == steps then steps
    else throw "trainingSegmentSteps must be 0 or a multiple of 500, the interval at which training is evaluated and saved, not ${trainingSegmentSteps}";
  # The default must match scripts_macos/write_training_yaml.py; a stage
  # stops if the configuration it wrote has another step count.
  detectorSteps =
    if trainingSteps == "" then 40000
    else
      let steps = wholeNumber "trainingSteps" trainingSteps;
      in if steps > 0 then steps else throw "trainingSteps must be 1 or more";
  # scripts_macos/write_boundary_training_yaml.py trains at least 1000 steps
  # whatever it is asked for, and the stages are laid out for what it writes.
  boundarySteps =
    let asked = wholeNumber "boundaryTrainingSteps" boundaryTrainingSteps;
    in if asked < 1000 then 1000 else asked;
  boundaryFeatureCount = wholeNumber "boundaryFeatureStages" boundaryFeatureStages;
  stageMinimum =
    let passes = wholeNumber "featureStageMinimum" featureStageMinimum;
    in if passes > 0 then passes else throw "featureStageMinimum must be 1 or more";
  # False accepts per hour that the calibration aims for. nix/training.nix
  # hands the number on as JSON writes it, so that none is rounded on the way:
  # 0.25, 1, or 1e-07 for a very small one.
  faph =
    if builtins.match "(0|[1-9][0-9]*)([.][0-9]+)?([eE][-+]?[0-9]+)?" targetFaph != null
      && builtins.fromJSON targetFaph > 0
    then targetFaph
    else throw "targetFaph must be a number above 0, not \"${targetFaph}\"";

  # No stage here may use the network. The kernel cannot be asked to enforce
  # that per stage (see nix/offline.nix, of which this is a copy: this file
  # is evaluated on its own and cannot import it), so HTTP clients are pointed
  # at a proxy that does not exist and fail instead of downloading.
  offline = {
    HF_HUB_OFFLINE = "1";
    TRANSFORMERS_OFFLINE = "1";
    HF_DATASETS_OFFLINE = "1";
    http_proxy = "http://127.0.0.1:9";
    https_proxy = "http://127.0.0.1:9";
    all_proxy = "http://127.0.0.1:9";
    HTTP_PROXY = "http://127.0.0.1:9";
    HTTPS_PROXY = "http://127.0.0.1:9";
    ALL_PROXY = "http://127.0.0.1:9";
    no_proxy = "";
    NO_PROXY = "";
  };

  # The recordings of one folder, copied into this store: the WAV files
  # directly inside it, whatever the case of their extension. Folders inside
  # it are not read, so they are not copied either, and neither are hidden
  # files (macOS writes ._NAME.WAV beside a recording on a recorder's card).
  #
  # Training without a recording somebody passed, without a word, costs hours
  # before it is noticed. So the evaluation stops when the stages would not
  # get one (nix/train.sh says the same before Nix is called):
  #   no recording   the folder was named and holds none
  #   a link         it would be copied as a link, not as audio: in the store
  #                  it leads nowhere, or to a file that can change without
  #                  the stages running again
  #   a second name  two names that differ only in the case of their letters
  #                  cannot both be kept on a Mac's volume; Nix adds
  #                  ~nix~case~hack~1 to one, and it is no longer a .wav
  #
  # The import goes into the store this file is evaluated against. That is the
  # private store when nix/train.sh calls, and /nix/store when somebody
  # evaluates the file by hand and leaves out --store; every account of the
  # Mac can read /nix/store, so that evaluation stops before it copies.
  #
  # A folder that arrives as a Nix path is refused first, and by the
  # argument's name alone: Nix copies a path into the store as soon as it is
  # written into text, and a message is text.
  wavFiles = name: argument: dir:
    if !(builtins.isString dir) then
      throw "${argument} must be text (--argstr), and what was given is of the type ${builtins.typeOf dir}. A Nix path (--arg) is not read: Nix copies a path into the store as soon as it is written into text, and recordings are imported into a private store only"
    else if builtins.hasContext dir then
      let
        # What the text depends on, as Nix has noted it: a file or folder
        # that is in the store of this evaluation (path = true), which is a
        # copy when the text was made from a path; or a derivation, or what
        # one builds.
        context = builtins.getContext dir;
        copies = builtins.filter (entry: context.${entry}.path or false) (builtins.attrNames context);
      in
      if copies == [ ] then
        throw "${argument} is text that names a derivation or what one builds (${dir}), and recordings are read from a folder of this Mac only. Give the folder's name as plain text (--argstr)"
      else
        throw "${argument} is text that depends on what Nix has put into the store of this evaluation: ${builtins.concatStringsSep ", " copies}. If the text was made from a path, that is a copy of what the path named. If the store is /nix/store, every account of this Mac can read it until a garbage collection removes it. Give the folder's name as plain text (--argstr)"
    else if dir == "" then null
    else if builtins.storeDir == "/nix/store" then
      throw "${argument} ${dir}: recordings are imported into a private store only, and this evaluation would copy them into /nix/store, which every account of this Mac can read. Run mww-train, or pass --store as the header of nix/private-stages.nix shows"
    else builtins.seq storeProbe (
      let
        isRecording = file: builtins.match "[^.].*[.][Ww][Aa][Vv]" file != null;
        entries = builtins.readDir dir;
        links = builtins.filter (file: entries.${file} == "symlink" && isRecording file)
          (builtins.attrNames entries);
        imported = builtins.path {
          inherit name;
          path = dir;
          filter = path: type: type == "regular" && isRecording (baseNameOf path);
        };
        copied = builtins.attrNames (builtins.readDir imported);
        renamed = map (file: builtins.head (builtins.split "~nix~case~hack~" file))
          (builtins.filter (file: !(isRecording file)) copied);
      in
      if links != [ ] then
        throw "${argument} ${dir}: these are links, not recordings: ${builtins.concatStringsSep ", " links}. Put the recordings themselves into the folder (cp -L copies what a link leads to)"
      else if copied == [ ] then
        throw "${argument} ${dir} holds no recording: no file directly inside it ends in .wav"
      else if renamed != [ ] then
        throw "${argument} ${dir} holds recordings whose names differ only in the case of their letters from another's (${builtins.concatStringsSep ", " renamed}); the store on this Mac cannot keep both names, rename one of each pair"
      else imported
    );

  # Two small files, written the way the recordings are and before any of
  # them is read. They stop two kinds of store address.
  #
  # One that reaches the Nix daemon (daemon?store=...) may name any directory;
  # the daemon keeps what it is given in /nix/store all the same, and answers
  # with a path there. The first file is empty, so the daemon is given the
  # same file every time. Nix finds it outside the store it was told about
  # and stops the evaluation here.
  #
  # A local store may keep its files in /nix/store under another name
  # (real=/nix/store, or store=/Nix/store on a volume that ignores the case
  # of letters; every account can open one, and only an account that may
  # write /nix/store writes through it). The empty file cannot show that: a
  # store does not write a file again that its database knows, and the empty
  # file is the same in every evaluation. So a second file follows it, which
  # holds the time of this evaluation; every evaluation that reads recordings
  # leaves one, of 22 bytes, in its store. Its name is made from the
  # directory the store is named by and from that time, so /nix/store holds a
  # file of this name only when a store of this name has written there at
  # this time. Only /nix/store itself is looked into: a store that keeps its
  # files in a folder below it (real=/nix/store/NAME) is not seen through,
  # and only an account that may write /nix/store can make one.
  #
  # An evaluation is told the time in whole seconds. Two stores of one name
  # that are evaluated within one second are therefore not told apart: a
  # private store is refused in the second in which another store of its name
  # was refused, and a store that keeps its files in /nix/store is not seen
  # through in a second in which its database has served a private store.
  #
  # A restricted evaluation (--restrict-eval) is answered that a file it may
  # not read is not there, so it would take every store for a private one. It
  # is stopped. Nix tells such an evaluation nothing of the environment
  # either, which is how it is known here; a look at /nix/store would not do,
  # because a folder is shown as soon as the evaluation may read one thing in
  # it.
  storeProbe =
    let
      shared = "/nix/store";
      written = holding: builtins.addErrorContext
        "while testing, before a recording is read, that the store of this evaluation answers with a path below ${builtins.storeDir}. A store that reaches the Nix daemon does not, and it is not a private store: run mww-train, or pass --store as the header of nix/private-stages.nix shows"
        (builtins.toFile "mww-train-store-probe" holding);
      twin = file: shared + "/" + builtins.unsafeDiscardStringContext (baseNameOf file);
      probe = written "";
      ofNow = written "written at ${toString builtins.currentTime}\n";
    in
    if builtins.getEnv "PATH" == "" && builtins.getEnv "HOME" == "" then
      throw "this evaluation is restricted (--restrict-eval), or it runs without PATH and HOME in its environment: Nix answers a restricted evaluation that a file it may not read is not there, so it cannot be told whether the store named ${builtins.storeDir} keeps its files in /nix/store, where every account of this Mac can read them. Run mww-train, or pass --store as the header of nix/private-stages.nix shows, without the restriction"
    else if builtins.seq probe (builtins.pathExists (twin ofNow)) then
      throw "the store of this evaluation is named ${builtins.storeDir} and keeps its files in /nix/store, which every account of this Mac can read: ${twin ofNow} is the file it has just written there. That is not a private store. Run mww-train, or pass --store as the header of nix/private-stages.nix shows. (A private store meets this message only when another store of its name was refused within the same second; run it again then.)"
    else probe;

  personalRaw = wavFiles "personal-samples" "personalDir" personalDir;
  reviewedNegatives = wavFiles "reviewed-negative-samples" "negativeDir" negativeDir;

  orEmpty = value: if value == null then "" else value;

  stage = name: scripts: env: script: derivation (offline // {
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
  modelArguments = config: ''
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

  # Training as a chain of stages. `prepare` is shell text that sets up the
  # working directory and writes `config`; every stage of the chain runs it,
  # so each sees the same configuration. Returns the stage before the last
  # stretch (null if there is only one) and where the last stretch starts.
  # The caller's own stage runs that last stretch with `finishTraining` and
  # then does what follows training.
  trainingChain = { name, scripts, environment, prepare, config, trainDir, totalSteps }:
    let
      count =
        if segmentSteps <= 0 then 1
        else (totalSteps + segmentSteps - 1) / segmentSteps;
      stretch = previous: index:
        let
          start = index * segmentSteps;
          stop = start + segmentSteps;
        in
        stage "${name}-steps-${toString stop}" scripts (environment // { previous = orEmpty previous; }) ''
          ${prepare}
          ${continueTraining { inherit config trainDir totalSteps start stop; }}
          mkdir "$out"
          mv "${trainDir}" "$out/train_dir"
        '';
    in
    {
      previous = builtins.foldl' stretch null (builtins.genList (index: index) (count - 1));
      start = (count - 1) * segmentSteps;
    };

  continueTraining = { config, trainDir, totalSteps, start, stop }: ''
    if [ -n "$previous" ]; then
      mkdir -p "$(dirname "${trainDir}")"
      # -c clones instead of copying where the file system can (APFS).
      cp -c -R "$previous/train_dir" "${trainDir}"
      chmod -R u+w "${trainDir}"
    fi
    "$python/bin/python" "$scripts/scripts_macos/train_segment.py" \
      --start-step ${toString start} --stop-step ${toString stop} \
      --expect-total-steps ${toString totalSteps} -- \
    ${modelArguments config}
  '';

  # The last stretch, followed in the same process by export and evaluation.
  # Uncut, this is microwakeword's own program from the first step on.
  finishTraining = { config, trainDir, totalSteps, start }:
    if segmentSteps <= 0 then ''
      "$python/bin/python" -m microwakeword.model_train_eval \
      ${modelArguments config}
    ''
    else continueTraining { inherit config trainDir totalSteps start; stop = totalSteps; };

  exportedModel = "tflite_stream_state_internal_quant/stream_state_internal_quant.tflite";

  # What follows `calibrate_detector.py ... ||`: a calibration that did not
  # end normally stops the stage. train_microwakeword_macos.sh goes on and
  # packages the model with default settings, and it calibrates again on the
  # next run. A stage that is recorded as built is not run again: it would
  # hand out the defaults on every later run, and say so only once, in the
  # log of the run that built it. calibrate_detector.py ends that way only
  # by an exception, or when it is killed.
  #
  # `previous` is the stage before this one in the training chain, or null
  # when this stage holds the whole training (an uncut training, or one that
  # fits into a single stretch): then a rerun trains again before it
  # calibrates.
  calibrationFailed = model: previous: ''
    {
      status=$?
      echo "The calibration of the ${model} failed (exit status $status), so this stage is not finished: the model would be packaged with default settings from then on." >&2
      echo "${
        if previous == null
        then "This stage holds the whole training of the ${model}, which runs again with it."
        else "The stretches of training before this stage are kept; only its own stretch runs again."
      } Remove the cause (the error above), then run the same command again." >&2
      exit "$status"
    }
  '';

  # Recordings arrive in any WAV encoding and sample rate. Feature extraction
  # reads integer PCM only and assumes one format per folder, so every
  # recording is first rewritten as 16 kHz mono PCM16.
  #
  # trim_silence.py cuts trailing silence at a random offset, so its result is
  # kept as a stage: the same recordings always train from the same cut.
  #
  # Feature extraction leaves out clips of five seconds or more. What counts
  # is the length after the cut, so the recordings that are still that long
  # are named once the silence is gone, and the stage stops if none is left
  # to train on.
  personalSamples =
    if personalRaw == null then null
    else stage "personal-samples-trimmed" recordingScripts { inherit personalRaw; } ''
      "$python/bin/python" "$scripts/scripts_macos/convert_recordings_to_pcm16.py" \
        --input "$personalRaw" --output personal_samples
      "$python/bin/python" "$scripts/scripts_macos/trim_silence.py"
      "$python/bin/python" "$scripts/scripts_macos/convert_recordings_to_pcm16.py" \
        --report-long personal_samples
      mv personal_samples "$out"
    '';

  # A recording that must not wake is cut into pieces of four seconds, short
  # enough for feature extraction, and all of it is trained on.
  reviewedNegativeSamples =
    if reviewedNegatives == null then null
    else stage "reviewed-negative-samples-pcm16" conversionScripts { inherit reviewedNegatives; } ''
      "$python/bin/python" "$scripts/scripts_macos/convert_recordings_to_pcm16.py" \
        --input "$reviewedNegatives" --output "$out" --split-seconds 4
    '';

  featureSet = { name, featureSet, samplesLink, samples, outputDir }:
    stage name featureScripts (augmentation // { inherit samples; }) ''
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

  prepareDetector = ''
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
  '';
  detectorTraining = trainingChain {
    name = "detector";
    scripts = detectorTrainingScripts;
    environment = detectorFeatures // { inherit trainingSteps; };
    prepare = prepareDetector;
    config = "training_parameters.yaml";
    trainDir = "trained_models/wakeword";
    totalSteps = detectorSteps;
  };

  # $out/wakeword is the train_dir of microwakeword: exported model,
  # calibration, weights and checkpoints.
  detector = stage "detector" detectorScripts
    (detectorFeatures // {
      inherit trainingSteps;
      targetFaph = faph;
      previous = orEmpty detectorTraining.previous;
    }) ''
    ${prepareDetector}
    ${finishTraining {
      config = "training_parameters.yaml";
      trainDir = "trained_models/wakeword";
      totalSteps = detectorSteps;
      inherit (detectorTraining) start;
    }}
    model="trained_models/wakeword/${exportedModel}"
    calibration="trained_models/wakeword/tflite_stream_state_internal_quant/detection_calibration.json"
    "$python/bin/python" "$scripts/scripts_macos/calibrate_detector.py" \
      --training-config "trained_models/wakeword/training_config.yaml" \
      --model "$model" \
      --output "$calibration" \
      --include-near-misses --reuse-matching \
      --target-faph "$targetFaph" --recall-margin 0.005 \
      --window-sizes 3,4,5,6,7 --cutoff-min 0.95 --cutoff-max 1.00 || ${calibrationFailed "detector" detectorTraining.previous}
    mkdir "$out"
    mv trained_models/wakeword "$out/wakeword"
    cp training_parameters.yaml "$out/training_parameters.yaml"
  '';

  # ── Wake-end boundary model. Nothing below is built unless packageWithBoundary
  # or one of these attributes is requested.
  boundarySamples = stage "boundary-negative-samples" boundarySampleScripts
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

  # The boundary set holds two clips for every generated clip, so it is the
  # largest feature set of a training: about twice the hours and the room of
  # the generated-speech features. In one stage a crash loses all of it. So it
  # is built as the generated-speech features are (nix/generated-features.nix,
  # which this file cannot import): a plan, then stages of which each clones
  # the folder of the one before and appends its share. The last stage has
  # the name and the content of the single stage. On APFS the clones share
  # their blocks, so the chain takes about the room of its last stage.
  boundaryFeatureChain =
    let
      count = boundaryFeatureCount;
      program = ''"$python/bin/python" "$scripts/scripts_macos/feature_stages.py"'';
      plan = stage "boundary-negative-features-plan" featureStageScripts { samples = boundarySamples; } ''
        ln -s "$samples" boundary_negative_samples
        ${program} plan --feature-set boundary --out "$out"
      '';
      step = previous: index:
        stage
          (if index == count - 1 then "boundary-negative-features"
          else "boundary-negative-features-${toString (index + 1)}-of-${toString count}")
          featureStageScripts
          (augmentation // { inherit plan; samples = boundarySamples; previous = orEmpty previous; }) ''
          ${linkAugmentation}
          ln -s "$samples" boundary_negative_samples
          if [ -n "$previous" ]; then set -- --previous "$previous"; else set --; fi
          ${program} stage --plan "$plan" \
            --index ${toString index} --count ${toString count} \
            --minimum-size ${toString stageMinimum} --out "$out" "$@"
        '';
    in
    builtins.foldl' step null (builtins.genList (index: index) count);

  boundaryFeatures =
    if boundaryFeatureCount >= 2 then boundaryFeatureChain
    else featureSet {
      name = "boundary-negative-features";
      featureSet = "boundary";
      samplesLink = "boundary_negative_samples";
      samples = boundarySamples;
      outputDir = "boundary_negative_features";
    };

  prepareBoundary = ''
    ${linkDetectorFeatures}
    ln -s "$boundaryFeatures" boundary_negative_features
    "$python/bin/python" "$scripts/scripts_macos/write_boundary_training_yaml.py" \
      --source "$detector/training_parameters.yaml" \
      --output boundary_training_parameters.yaml \
      --train-dir trained_models/wake_boundary \
      --features-dir boundary_negative_features \
      --steps "$boundaryTrainingSteps"
  '';
  boundaryEnvironment = detectorFeatures // { inherit detector boundaryFeatures boundaryTrainingSteps; };
  boundaryTraining = trainingChain {
    name = "boundary-model";
    scripts = boundaryTrainingScripts;
    environment = boundaryEnvironment;
    prepare = prepareBoundary;
    config = "boundary_training_parameters.yaml";
    trainDir = "trained_models/wake_boundary";
    totalSteps = boundarySteps;
  };

  boundaryModel = stage "boundary-model" boundaryScripts
    (boundaryEnvironment // { previous = orEmpty boundaryTraining.previous; }) ''
    ${prepareBoundary}
    ${finishTraining {
      config = "boundary_training_parameters.yaml";
      trainDir = "trained_models/wake_boundary";
      totalSteps = boundarySteps;
      inherit (boundaryTraining) start;
    }}
    model="trained_models/wake_boundary/${exportedModel}"
    if [ "$(wc -c < "$model")" -gt 204800 ]; then
      echo "Wake boundary model exceeds the 200 KiB Echo contract." >&2
      exit 1
    fi
    calibration="trained_models/wake_boundary/tflite_stream_state_internal_quant/boundary_calibration.json"
    "$python/bin/python" "$scripts/scripts_macos/calibrate_detector.py" \
      --training-config "$detector/wakeword/training_config.yaml" \
      --model "$model" \
      --output "$calibration" \
      --target-faph 1.0 --recall-margin 0.01 \
      --window-sizes 1 --cutoff-min 0.50 --cutoff-max 0.99 || ${calibrationFailed "wake-end boundary model" boundaryTraining.previous}
    mkdir "$out"
    mv trained_models/wake_boundary "$out/wake_boundary"
  '';

  # The script is given its options first, each with its value in the same
  # word, then "--": a phrase or a name that begins with "-" is read as what
  # it is. Read as an option it would end this stage, the last one, with the
  # script's help or a complaint. An empty --artifact-slug is the script's
  # default.
  packageWith = name: boundary: stage name packageScripts
    { inherit detector phrase language artifactSlug; boundaryModel = orEmpty boundary; } ''
    mkdir trained_models
    ln -s "$detector/wakeword" trained_models/wakeword
    if [ -n "$boundaryModel" ]; then
      ln -s "$boundaryModel/wake_boundary" trained_models/wake_boundary
      boundary_arguments=""
    else
      boundary_arguments="--skip-boundary"
    fi
    "$python/bin/python" "$scripts/scripts_macos/package_model.py" \
      --output-dir="$out" \
      --artifact-slug="$artifactSlug" \
      $boundary_arguments \
      --name-by-wake-word \
      -- "$phrase" "$language" \
      "trained_models/wakeword/tflite_stream_state_internal_quant/detection_calibration.json"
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
