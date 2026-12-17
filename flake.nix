{
  description = "microWakeWord training for Apple Silicon as Nix build stages";

  inputs.nixpkgs.url = "github:NixOS/nixpkgs/19160084b0cc42000496021458929aa1b5c34f81";

  outputs = { self, nixpkgs }:
    let
      system = "aarch64-darwin";
      pkgs = nixpkgs.legacyPackages.${system};
      ttsEnv = import ./nix/tts-env.nix { inherit pkgs; };

      # What evaluating this flake reads. Listed in `fetched`, they stay in
      # the store with it, and evaluation needs no network either.
      sources = [
        { name = "nixpkgs-source"; path = nixpkgs.outPath; }
        { name = "mww-trainer-source"; path = self.outPath; }
      ];
    in
    {
      # lib.mkTraining { phrase = "hey tater"; generatedSamples = ...; ... }
      # returns { train, check, program, generatedFeatures, python, fetched };
      # see nix/training.nix.
      lib.mkTraining = arguments: import ./nix/training.nix ({ inherit pkgs; fetchedSources = sources; } // arguments);

      # lib.mkTtsCorpus { phrase = "hey tater"; engines = { piper = 25000; qwen3 = 25000; }; }
      # returns { corpus, chunks, build }: the corpus as a /nix/store folder,
      # generated in pieces of chunkSize clips, and the program that builds
      # the pieces one at a time; see nix/tts-corpus.nix.
      lib.mkTtsCorpus = arguments: import ./nix/tts-corpus.nix ({ inherit pkgs ttsEnv; } // arguments);

      # lib.mkFetched { trainings = [ training ]; sources = [ nixpkgs ]; }
      # One bundle for a flake that uses this one: what speech generation is
      # built from (packages.<system>.fetched; leave it out with
      # speech = false), the `fetched` of each mkTraining result, and
      # whatever else that flake reads from the store, such as its other
      # inputs (`sources`). A link to the bundle keeps all of it through a
      # garbage collection. A source is a flake input, a derivation or a
      # path. Plain text is refused: where it spells a store path, Nix has
      # nothing to keep that path by, and other text names nothing to keep.
      lib.mkFetched = { trainings ? [ ], speech ? true, sources ? [ ] }:
        pkgs.linkFarm "mww-fetched-all" (
          pkgs.lib.optional speech { name = "speech"; path = self.packages.${system}.fetched; }
          ++ pkgs.lib.imap0
            (index: training: { name = "training-${toString index}"; path = training.fetched; })
            trainings
          ++ pkgs.lib.imap0
            (index: source: {
              name = "source-${toString index}";
              path =
                if builtins.getContext "${source}" != { } then source
                else throw "lib.mkFetched: sources[${toString index}] is plain text (${toString source}). A store path that is written out as text is not kept by a link to the bundle, and other text names nothing to keep. Pass the input, the derivation or the path itself";
            })
            sources
        );

      packages.${system} = rec {
        trainingPython = import ./nix/python-env.nix { inherit pkgs; };
        ttsTorchPython = ttsEnv.torchPython;
        ttsMlxPython = ttsEnv.mlxPython;
        tts = import ./nix/tts.nix { inherit pkgs ttsEnv; };
        # mww-train without a training. It is built from a few small files,
        # so it is there when all that is wanted is to delete a private store:
        #   nix run github:yuidvg/microWakeWord-Trainer-AppleSilicon#trainProgram -- --private-store DIR --delete-private-store
        # (In a checkout, name the flake "git+file://$PWD?exportIgnore=1"
        # and not "."; the plain form copies the app's release builds,
        # 844 MB, into the store.)
        trainProgram = import ./nix/train-program.nix { inherit pkgs; };

        # Everything this flake takes from the network: Python wheels and
        # sources, model files, the nixpkgs tools the stages are built with,
        # and the sources evaluation reads.
        #   nix build github:yuidvg/microWakeWord-Trainer-AppleSilicon#fetched --out-link DIR/fetched
        # After that, generation and training run without the network. The
        # link keeps the bundle through a garbage collection.
        #
        # The corpora a training mixes in (mkTraining's mitRirs, audioset,
        # fma, chime, negativeDatasets) are the caller's inputs. They are in
        # that training's own `fetched`; lib.mkFetched joins the two.
        fetched = pkgs.linkFarm "mww-fetched" ([
          { name = "training-python"; path = trainingPython; }
          { name = "training-wheels"; path = trainingPython.wheels; }
          { name = "tts-torch-python"; path = ttsTorchPython; }
          { name = "tts-torch-wheels"; path = ttsTorchPython.wheels; }
          { name = "tts-mlx-python"; path = ttsMlxPython; }
          { name = "tts-mlx-wheels"; path = ttsMlxPython.wheels; }
          { name = "piper-sample-generator"; path = ttsEnv.piperRoot; }
          { name = "qwen3-tts-voice-design"; path = ttsEnv.qwenVoiceDesignModel; }
          { name = "qwen3-tts-base"; path = ttsEnv.qwenBaseModel; }
          { name = "faster-whisper-small-en"; path = ttsEnv.whisperSmallEn; }
          { name = "faster-whisper-small"; path = ttsEnv.whisperSmall; }
          { name = "ffmpeg"; path = pkgs.ffmpeg; }
          { name = "tts"; path = tts; }
        ] ++ import ./nix/build-tools.nix { inherit pkgs; } ++ sources);
      };

      apps.${system}.tts = {
        type = "app";
        program = "${self.packages.${system}.tts}/bin/mww-tts";
      };

      # `nix flake check` assembles trainings without extracting a feature or
      # training a step. The inputs are stand-ins that are never built: a
      # training's check takes only their names. (The unit tests are run by
      # hand, see docs/nix.md; those of nix/train.sh need a temporary folder
      # outside /nix, which a build does not have.)
      checks.${system} =
        let
          inherit (pkgs) lib;
          standIn = name: pkgs.runCommandLocal "stand-in-${name}" { } "mkdir $out";
          inputs = lib.genAttrs [ "mitRirs" "audioset" "fma" "chime" "negativeDatasets" ] standIn;
          # What a flake that uses this one builds, evaluated down to the
          # derivations and not built: a mistake in the program for one
          # training, in a bundle or in a corpus stops the check too.
          evaluated = derivations: result:
            builtins.foldl' (rest: one: builtins.seq one.drvPath rest) result derivations;
          corpus = self.lib.mkTtsCorpus {
            phrase = "hey tater";
            engines = { piper = 3; qwen3 = 2; };
            chunkSize = 2;
          };
          # A phrase without an ASCII letter, in a language only Qwen3 speaks.
          japanese = self.lib.mkTtsCorpus {
            phrase = "ハイ、ジャービス";
            language = "ja";
            engines = { qwen3 = 3; };
            chunkSize = 2;
          };
          trainingOf = arguments: self.lib.mkTraining (inputs // arguments);
          bundleOf = made: self.lib.mkFetched { trainings = [ made ]; sources = [ nixpkgs ]; };
          training = arguments:
            let made = trainingOf arguments;
            in evaluated
              ([ made.train made.fetched made.program (bundleOf made) ]
                ++ (if builtins.isList made.generatedFeatures then made.generatedFeatures else [ made.generatedFeatures ]))
              made.check;
          # Several languages and corpora, with characters that mean
          # something to a shell in the values handed to the stages, and a
          # number that six decimals would round.
          corpusEn = standIn "corpus-en";
          corpusJa = standIn "corpus-ja";
          several = {
            phrase = "hey, tater's (new) $word";
            languages = [ "en" "ja" ];
            artifactSlug = "hey_tater";
            generatedSamples = [ corpusEn corpusJa ];
            generatedFeatureStages = [ 20 0 ];
            generatedFeatureStageMinimum = 300;
            boundaryFeatureStages = 7;
            targetFaph = 0.0000015;
          };

          # What the examples hand to their stages. That an example can be
          # assembled does not say that the second language arrives, or the
          # features of the second corpus, or each piece's own place in its
          # corpus; `wiring` compares these with what must arrive.
          words = text: builtins.filter (word: builtins.isString word && word != "" && word != "\\")
            (builtins.split "[ \n]+" text);
          afterIn = option: text:
            let
              script = words text;
              place = lib.lists.findFirstIndex (word: word == option) null script;
            in
            if place == null then "(no ${option})" else builtins.elemAt script (place + 1);
          after = option: stage: afterIn option (builtins.elemAt stage.args 1);
          pieceOf = piece: lib.concatStringsSep " " ([ piece.name piece.language ]
            ++ map (option: "${option} ${after option piece}") [ "--engines" "--samples" "--piece-index" "--piece-size" ]);
          joinOf = made: "${made.corpus.name} --expect ${after "--expect" made.corpus} of ${toString (map (piece: piece.name) made.corpus.chunks)}";
          handed =
            let
              made = trainingOf several;
              lineOf = training: name: lib.removePrefix "${name}="
                (lib.findFirst (lib.hasPrefix "${name}=") "(no ${name})"
                  (lib.splitString "\n" training.check.arguments.text));
              line = lineOf made;
              # A training of which only the phrase and the corpus are given.
              byDefault = trainingOf plain;
              # The scripts a stage is given, by their names.
              scriptsIn = bundle: builtins.attrNames (builtins.readDir "${bundle}/scripts_macos");
              # The program a chain of feature stages runs, as its plan names
              # it: whether the file is there.
              programOf = features: map builtins.pathExists
                (builtins.filter (lib.hasSuffix "/scripts_macos/feature_stages.py") (words features.plan.buildCommand));
              sourcesOf = stage:
                let context = builtins.getContext stage.buildCommand;
                in builtins.filter (entry: context.${entry}.path or false) (builtins.attrNames context);
              # The corpus a feature set is extracted from, by the link its
              # first stage makes.
              readBy = features: lib.findFirst
                (name: lib.hasInfix
                  (builtins.unsafeDiscardStringContext "ln -s ${{ inherit corpusEn corpusJa; }.${name}} generated_samples")
                  (features.plan or features).buildCommand)
                "neither corpus" [ "corpusEn" "corpusJa" ];
            in
            {
              phrase = line "phrase";
              language = line "language";
              artifactSlug = line "artifactSlug";
              targetFaph = line "targetFaph";
              trainingSteps = line "trainingSteps";
              trainingSegmentSteps = line "trainingSegmentSteps";
              boundaryTrainingSteps = line "boundaryTrainingSteps";
              boundaryFeatureStages = line "boundaryFeatureStages";
              featureStageMinimum = line "featureStageMinimum";
              stagedMinimum = afterIn "--minimum-size" (builtins.head made.generatedFeatures).buildCommand;
              stagedProgram = programOf (builtins.head made.generatedFeatures);
              featureScripts = scriptsIn (line "featureScripts");
              featureStageScripts = scriptsIn (line "featureStageScripts");
              # The program a chain runs, and the one the features in one
              # piece run, each by the bundle it lies in; and what lies beside
              # scripts_macos in each bundle.
              stagedFrom = builtins.filter (lib.hasSuffix "/scripts_macos/feature_stages.py")
                (words (builtins.head made.generatedFeatures).plan.buildCommand)
                == [ "${line "featureStageScripts"}/scripts_macos/feature_stages.py" ];
              singleProgram = builtins.filter (lib.hasSuffix "/scripts_macos/make_features.py")
                (words (builtins.elemAt made.generatedFeatures 1).buildCommand)
                == [ "${line "featureScripts"}/scripts_macos/make_features.py" ];
              bundleRoots = map (name: builtins.attrNames (builtins.readDir (line name)))
                [ "featureScripts" "featureStageScripts" ];
              # Every file or folder of this repository that a command depends
              # on, as Nix has noted it for the command's text.
              singleSources = sourcesOf (builtins.elemAt made.generatedFeatures 1) == [ (line "featureScripts") ];
              stagedSources = lib.unique (map sourcesOf
                ([ (builtins.head made.generatedFeatures).plan ] ++ (builtins.head made.generatedFeatures).featureStages))
                == [ [ (line "featureStageScripts") ] ];
              defaults = {
                language = lineOf byDefault "language";
                artifactSlug = lineOf byDefault "artifactSlug";
                targetFaph = lineOf byDefault "targetFaph";
                trainingSteps = lineOf byDefault "trainingSteps";
                trainingSegmentSteps = lineOf byDefault "trainingSegmentSteps";
                boundaryTrainingSteps = lineOf byDefault "boundaryTrainingSteps";
                boundaryFeatureStages = lineOf byDefault "boundaryFeatureStages";
                featureStageMinimum = lineOf byDefault "featureStageMinimum";
                generatedFeatureStages = builtins.length byDefault.generatedFeatures.featureStages;
                stagedMinimum = afterIn "--minimum-size" byDefault.generatedFeatures.buildCommand;
              };
              corporaInOrder = line "generatedSamples" == "${corpusEn}:${corpusJa}";
              featureSetsInOrder = line "generatedFeatures" == lib.concatStringsSep ":" (map (features: "${features}") made.generatedFeatures);
              featureSets = map (features: "${toString (builtins.length (features.featureStages or [ features ]))} stage(s) from ${readBy features}") made.generatedFeatures;
              # What a link to the bundle keeps, by the names of its links.
              bundle = lib.mapAttrs (_: path: "${path}") (bundleOf made).entries;
              pieces = map pieceOf corpus.chunks;
              joined = joinOf corpus;
              japanesePieces = map pieceOf japanese.chunks;
              japaneseJoined = joinOf japanese;
            };
          mustBeHanded = {
            phrase = "hey, tater's (new) $word";
            language = "en,ja";
            artifactSlug = "hey_tater";
            targetFaph = "1.5e-06";
            trainingSteps = "";
            trainingSegmentSteps = "5000";
            boundaryTrainingSteps = "20000";
            boundaryFeatureStages = "7";
            featureStageMinimum = "300";
            stagedMinimum = "300";
            stagedProgram = [ true ];
            # A stage of the features in one piece does not see
            # feature_stages.py, so editing that file leaves its features as
            # they are; a stage of a chain runs it.
            featureScripts = [ "make_features.py" "training_progress.py" ];
            featureStageScripts = [ "feature_stages.py" "make_features.py" "training_progress.py" ];
            # A chain runs the feature_stages.py of the bundle that holds
            # nothing but these scripts, so no other file's edit repeats its
            # stages. The features in one piece run the make_features.py of
            # the bundle without feature_stages.py, which is what keeps
            # their store path when that file is edited. Both programs load
            # voice_mix.py from beside scripts_macos.
            stagedFrom = true;
            singleProgram = true;
            bundleRoots = [ [ "scripts_macos" "voice_mix.py" ] [ "scripts_macos" "voice_mix.py" ] ];
            singleSources = true;
            stagedSources = true;
            # The guide and the comments of nix/training.nix state these.
            defaults = {
              language = "en";
              artifactSlug = "";
              targetFaph = "0.25";
              trainingSteps = "";
              trainingSegmentSteps = "5000";
              boundaryTrainingSteps = "20000";
              boundaryFeatureStages = "20";
              featureStageMinimum = "500";
              generatedFeatureStages = 20;
              stagedMinimum = "500";
            };
            corporaInOrder = true;
            featureSetsInOrder = true;
            featureSets = [ "20 stage(s) from corpusEn" "1 stage(s) from corpusJa" ];
            bundle = {
              speech = "${self.packages.${system}.fetched}";
              training-0 = "${(trainingOf several).fetched}";
              source-0 = "${nixpkgs}";
            };
            pieces = [
              "tts-hey-tater-qwen3-0 en --engines qwen3 --samples 2 --piece-index 0 --piece-size 2"
              "tts-hey-tater-piper-0 en --engines piper --samples 2 --piece-index 0 --piece-size 2"
              "tts-hey-tater-piper-1 en --engines piper --samples 1 --piece-index 1 --piece-size 2"
            ];
            joined = "tts-hey-tater-5 --expect 5 of tts-hey-tater-qwen3-0 tts-hey-tater-piper-0 tts-hey-tater-piper-1";
            japanesePieces = [
              "tts-phrase-65d1be61-qwen3-0 ja --engines qwen3 --samples 2 --piece-index 0 --piece-size 2"
              "tts-phrase-65d1be61-qwen3-1 ja --engines qwen3 --samples 1 --piece-index 1 --piece-size 2"
            ];
            japaneseJoined = "tts-phrase-65d1be61-3 --expect 3 of tts-phrase-65d1be61-qwen3-0 tts-phrase-65d1be61-qwen3-1";
          };
          miswired = builtins.filter (name: handed.${name} != mustBeHanded.${name}) (builtins.attrNames mustBeHanded);
          # Values no training can be made with. Each must stop the
          # evaluation of the training: a stage would notice it hours later,
          # or not at all.
          refused = [
            { phrase = ""; }
            { phrase = "  "; }
            { phrase = "hey\ntater"; }
            { language = ""; }
            { languages = [ ]; }
            { languages = [ "en" "" ]; }
            { languages = "en"; }
            { artifactSlug = "hey\ntater"; }
            { trainingSteps = 0; }
            { trainingSteps = 40000.0; }
            { trainingSteps = "40000"; }
            { trainingSegmentSteps = 750; }
            { trainingSegmentSteps = -500; }
            { boundaryTrainingSteps = -1; }
            { targetFaph = 0; }
            { targetFaph = -0.25; }
            { targetFaph = "0.25"; }
            # Values the last stage reads as nothing: it would label the
            # package "en", or name its files after nothing.
            { language = ","; }
            { languages = [ "--" ]; }
            { languages = [ "en" " " ]; }
            { phrase = "　"; }
            { artifactSlug = " "; }
            # An entry without a letter of ASCII or a digit names no
            # language, also where the last stage would keep it.
            { language = "en,--"; }
            { language = "日本語"; }
            # Each kind of white space of ASCII, not only the space.
            { phrase = "\t"; }
            { phrase = "\r"; }
            { phrase = builtins.fromJSON ''"\u000b"''; }
            { phrase = builtins.fromJSON ''"\u000c"''; }
            { artifactSlug = "\t"; }
            # White space outside ASCII is stripped like a space: an em
            # space, a no-break space among others, a line separator.
            { phrase = builtins.fromJSON ''"\u2003"''; }
            { phrase = builtins.fromJSON ''" \u00a0\u3000\u205f"''; }
            { artifactSlug = builtins.fromJSON ''"\u2028"''; }
            { generatedSamples = [ ]; }
            { generatedFeatureStages = "20"; }
            { generatedFeatureStages = -1; }
            { generatedFeatureStages = [ 20 20 ]; }
            { generatedFeatureStageMinimum = 0; }
            { generatedFeatureStageMinimum = 2.5; }
            # The stages of the boundary features go by the same minimum,
            # also when the generated-speech features are a single stage.
            { generatedFeatureStages = 0; generatedFeatureStageMinimum = 0; }
            { boundaryFeatureStages = -1; }
            { boundaryFeatureStages = 2.5; }
            { boundaryFeatureStages = "20"; }
            { boundaryFeatureStages = [ 20 ]; }
          ];
          # A training with every default. It must evaluate: were it refused
          # itself, each value of the list would seem to be refused.
          plain = { phrase = "hey tater"; generatedSamples = standIn "corpus"; };
          accepted = builtins.filter
            (arguments: (builtins.tryEval (training (plain // arguments)).drvPath).success)
            refused;
          # Values that are not blank, though the test of blank text could
          # take them for it: a wide space between words, a name without an
          # ASCII letter (the files are then named by its digest), a
          # zero-width space and a byte order mark, which are next to the
          # spaces in Unicode and are not stripped, and a comma whose three
          # bytes each belong to one of the spaces (the test reads whole
          # characters, a pattern of Nix reads bytes).
          kept = [
            { phrase = "ねえ　ジャービス"; }
            { artifactSlug = "ジャービス"; }
            { phrase = builtins.fromJSON ''"\u200b"''; }
            { phrase = builtins.fromJSON ''"\ufeff"''; }
            { phrase = "、"; }
            # The smallest value of each number, which the guide names.
            { trainingSteps = 1; }
            { trainingSegmentSteps = 0; }
            { boundaryTrainingSteps = 0; }
            { generatedFeatureStages = 0; }
            { generatedFeatureStages = 1; }
            { generatedFeatureStageMinimum = 1; }
            { boundaryFeatureStages = 0; }
            { boundaryFeatureStages = 1; }
            # Languages as they are written: with a region, with an
            # underscore, with spaces around a code and after a comma.
            { language = "zh-CN"; }
            { language = " en "; }
            { language = "en, ja"; }
            { languages = [ "pt_BR" "en,ja" ]; }
          ];
          notKept = builtins.filter
            (arguments: !(builtins.tryEval (training (plain // arguments)).drvPath).success)
            kept;
          # Plain text that lib.mkFetched must refuse as a source: a store
          # path, a folder outside the store, and a word.
          textSources = builtins.filter
            (source: (builtins.tryEval (self.lib.mkFetched { speech = false; sources = [ source ]; }).drvPath).success)
            [ (builtins.unsafeDiscardStringContext "${nixpkgs}") "/Users/Shared/a-folder-written-as-text" "words" ];
          # scripts_macos/feature_stages.py plans and builds from the
          # make_features.py it names (REFERENCE_SHA256), and from no other.
          # Where the two files of a checkout do not agree, the first feature
          # stage of a training would say so, after its corpus is generated.
          # The check says it at once.
          referenceNamed = builtins.filter builtins.isList (builtins.split
            "\nREFERENCE_SHA256 = \"([0-9a-f]{64})\"\n"
            (builtins.readFile ./scripts_macos/feature_stages.py));
          referenceFound = builtins.hashFile "sha256" ./scripts_macos/make_features.py;
        in
        {
          speech-japanese = evaluated ([ japanese.corpus japanese.build ] ++ japanese.chunks) (standIn "speech-japanese");
          training-refusals = builtins.seq (training plain).drvPath (
            if accepted != [ ] then
              throw "mkTraining accepts what it must refuse: ${builtins.toJSON accepted}"
            else if notKept != [ ] then
              throw "mkTraining refuses what it must accept: ${builtins.toJSON notKept}"
            else if textSources != [ ] then
              throw "lib.mkFetched accepts a source that is plain text, which a link to the bundle would not keep: ${builtins.toJSON textSources}"
            else standIn "training-refusals"
          );
          # One corpus, one language, each feature set in a single stage,
          # training in a single stage: the form of the first version.
          training-plain = evaluated ([ corpus.corpus corpus.build ] ++ corpus.chunks) (training {
            phrase = "hey tater";
            generatedSamples = standIn "corpus";
            generatedFeatureStages = 0;
            boundaryFeatureStages = 0;
            trainingSegmentSteps = 0;
          });
          training-languages-and-corpora = training several;
          feature-stages-reference =
            if referenceNamed == [ [ referenceFound ] ] then standIn "feature-stages-reference"
            else throw "scripts_macos/make_features.py has the SHA-256 ${referenceFound}, and scripts_macos/feature_stages.py names another file in REFERENCE_SHA256 (${builtins.toJSON referenceNamed}): no feature would be built in stages. After a change of make_features.py, set that line, then run tests/test_feature_stages.py with the flake's trainingPython, and nix/compare-cut-features.py for both feature sets";
          wiring =
            if miswired == [ ] then standIn "wiring"
            else throw "the examples hand their stages something else than they must (${toString miswired}): ${builtins.toJSON (lib.getAttrs miswired handed)}, where it has to be ${builtins.toJSON (lib.getAttrs miswired mustBeHanded)}";
        };
    };
}
