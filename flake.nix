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
      # returns { train, extract, check, program, generatedFeatures, python,
      # fetched }; see nix/training.nix.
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
      # training's check takes only their names. One check builds something
      # besides: feature-stage-links, two chains of feature stages around
      # a stand-in for their program, in a few seconds. (The unit tests are
      # run by hand, see docs/nix.md; those of nix/train.sh need a temporary
      # folder outside /nix, which a build does not have.)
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
              ([ made.train made.extract made.fetched made.program (bundleOf made) ]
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
              # mww-features of the training: the text of its program, what
              # that text depends on, and what the file it names tells it.
              asText = builtins.unsafeDiscardStringContext;
              extractText = made.extract.text;
              extractContext = builtins.getContext extractText;
              told = (builtins.fromJSON (asText (builtins.readFile (asText (afterIn "--sets" extractText))))).sets;
              entryOf = built: { derivation = asText built.drvPath; out = asText built.outPath; };
              mustBeTold = lib.zipListsWith
                (samples: features: {
                  name = "${samples.name}-${builtins.substring 0 32 (baseNameOf (asText features.outPath))}";
                  corpus = entryOf samples;
                  plan = if features ? plan then entryOf features.plan else null;
                  stages = map entryOf (features.featureStages or [ features ]);
                })
                [ corpusEn corpusJa ]
                made.generatedFeatures;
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
              extractRuns = afterIn "-I" extractText == "${./nix/features.py}";
              extractSets = map
                (one: "${toString (builtins.length one.stages)} stage(s), ${if one.plan == null then "no plan" else "a plan"}, from ${builtins.substring 33 (-1) (baseNameOf one.corpus.out)}")
                told;
              extractIsTold = told == mustBeTold;
              extractBuildsNoFeature =
                let
                  builtFrom = builtins.filter (name: extractContext.${name} ? outputs) (builtins.attrNames extractContext);
                  ofTheSets = lib.concatMap
                    (one: map (entry: entry.derivation) ([ one.corpus ] ++ lib.optional (one.plan != null) one.plan ++ one.stages))
                    mustBeTold;
                in
                builtins.elem (asText made.check.drvPath) builtFrom && lib.intersectLists builtFrom ofTheSets == [ ];
              extractCarries =
                builtins.filter (name: lib.hasSuffix ".drv" name && (extractContext.${name}.path or false)) (builtins.attrNames extractContext)
                == lib.sort builtins.lessThan (map (features: asText features.drvPath) made.generatedFeatures);
              extractListsOnce =
                let
                  twice = trainingOf (several // {
                    generatedSamples = [ corpusEn corpusJa corpusEn ];
                    generatedFeatureStages = [ 20 0 20 ];
                  });
                in
                (builtins.fromJSON (asText (builtins.readFile (asText (afterIn "--sets" twice.extract.text))))).sets == told;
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
            # mww-features runs nix/features.py of this repository. The file
            # it is started with names the feature sets in the order of the
            # corpora: for each its folder, its corpus, its plan and every
            # stage in order, by derivation and by place.
            extractRuns = true;
            extractSets = [
              "20 stage(s), a plan, from stand-in-corpus-en"
              "1 stage(s), no plan, from stand-in-corpus-ja"
            ];
            extractIsTold = true;
            # The outputs the program is built from are its check, its
            # interpreter and its shell. None is a corpus, a plan or a
            # stage, so building the program extracts no feature: that is
            # left to its run, which links every stage first.
            extractBuildsNoFeature = true;
            # The derivations it carries as files are the last stage of
            # every feature set: what nix/check-fetched.py examines as the
            # stages the program builds when it runs.
            extractCarries = true;
            # A corpus that is listed twice is one feature set to the
            # program, at its first place (nix/feature-sets.nix says why).
            extractListsOnce = true;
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
          # For the check feature-stage-links, which reads the commands of
          # the feature stages as nix/generated-features.nix writes them.
          # The lines of a script that are no comments, which is to say that
          # do not begin with #: what a comment names is given to no program,
          # and makes no link. A comment that stands behind a command on its
          # line stays, and is read with the command.
          uncommented = script:
            builtins.filter (line: builtins.match "[[:space:]]*#.*" line == null) (lib.splitString "\n" script);
          # Every word that a stage's command names after `option`, in those
          # lines. A program reads the last of them and afterIn the first;
          # here each one counts. Option and word are read as they are
          # written, and words are parted by spaces, tabs and line ends: a
          # word in quotes keeps them, and feature_stages.py takes an option
          # shortened or with = as well, which the stand-in program refuses.
          # So a file that is right, and writes them so, fails where this is
          # asked. And they are read wherever they stand in such a line:
          # that the program is run with them, the text does not say.
          named = option: stage:
            let script = words (builtins.replaceStrings [ "\t" ] [ " " ] (lib.concatStringsSep "\n" (uncommented stage.buildCommand)));
            in lib.concatLists (lib.zipListsWith (word: next: lib.optional (word == option) next) script (lib.drop 1 script));
          # One chain of nix/generated-features.nix, with what is asked of
          # it before anything is built. `what` names the chain in a
          # message, `clips` is its corpus, and `noise` stands for the four
          # corpora that are mixed in.
          chainFrom = { what, stages, clips, python, scripts, noise }: rec {
            inherit what stages clips;
            features = import ./nix/generated-features.nix
              { inherit pkgs python scripts; mitRirs = noise; audioset = noise; fma = noise; chime = noise; }
              { samples = clips; inherit stages; stageMinimum = 1; };
            # What each stage's command names after --plan, and after
            # --previous.
            given = map (named "--plan") features.featureStages;
            continued = map (named "--previous") features.featureStages;
            # What the file returns, and the last of the stages it shows.
            returned = features.outPath or "something that is no derivation";
            last = (lib.last features.featureStages).outPath;
          };
          # Two chains of nix/generated-features.nix that are built, each for
          # two clips: one of three stages, and one of two, the smallest
          # count, where the last stage follows the first directly. Stage 2
          # has to link its plan in the one and must not in the other, so a
          # rule that goes by the number of a stage alone is wrong for one
          # of them.
          #
          # Their corpora are of two kinds, and a training can hand over
          # either. The chain of three reads a derivation, which holds 0.wav
          # and 1.wav. The chain of two reads a folder of this flake,
          # nix/stand-in-clips with clip-a and clip-b, as a path value: Nix
          # copies such a folder into the store, and "${samples}" names the
          # copy, which the stages read and the plan has to link. A line
          # that links the corpus only where it is a derivation, or that
          # links or reads it by toString, which names the folder itself, is
          # right for the first kind and wrong for the second. The corpora
          # differ in the names of their clips, and so do their plan files:
          # neither plan passes for the other's. A corpus that is named in
          # plain text, the third kind, is in neither chain: a line that
          # links every corpus but such a one passes.
          #
          # The stages' program is a stand-in with the command line that
          # nix/generated-features.nix gives feature_stages.py, and it
          # refuses every other option, --feature-set of the plan among
          # them. It writes a plan file, which names the clips it finds and
          # says where they lie, reads the plan as a file, refuses clips
          # that are not the ones the plan names or that lie elsewhere, and
          # a folder that exists, takes over the features of the stage
          # before it, and leaves a record where another stage follows.
          # Where the clips lie it says by a checksum of the name
          # generated_samples leads to, so no store path is in what it
          # writes, and the references Nix finds in a plan or a stage are
          # the links of the chain. Each chain has the program in a copy of
          # its own, which names the chain where it refuses.
          linked =
            let
              # bin/python: the file it is given is run as a shell script.
              shell = pkgs.writeShellScriptBin "python" ''exec ${pkgs.runtimeShell} "$@"'';
              program = what: pkgs.writeTextDir "scripts_macos/feature_stages.py" ''
                command=$1
                shift
                previous=
                while [ $# -gt 0 ]; do
                  case $1 in
                    --out) out=$2 ;;
                    --plan) plan=$2 ;;
                    --index) index=$2 ;;
                    --count) count=$2 ;;
                    --previous) previous=$2 ;;
                    --minimum-size) ;;
                    *) echo "stand-in for feature_stages.py in ${what}: what is $1?" >&2; exit 2 ;;
                  esac
                  shift 2
                done
                # The clips, and where they lie: by a checksum of the
                # folder's name, since the name itself would be a reference.
                clips() {
                  ls generated_samples/
                  (cd generated_samples && pwd -P) | cksum
                }
                case $command in
                  plan)
                    clips > "$out"
                    ;;
                  stage)
                    [ -f "$plan" ] || { echo "stand-in for feature_stages.py in ${what}: the plan $plan is not a file" >&2; exit 1; }
                    [ "$(clips)" = "$(cat "$plan")" ] || { echo "stand-in for feature_stages.py in ${what}: generated_samples gives '$(echo $(clips))', and the plan $plan names '$(echo $(cat "$plan"))'" >&2; exit 1; }
                    [ ! -e "$out" ] || { echo "stand-in for feature_stages.py in ${what}: $out exists already" >&2; exit 1; }
                    mkdir -p "$out/training"
                    [ -z "$previous" ] || cat "$previous/training/features" > "$out/training/features"
                    cat "$plan" >> "$out/training/features"
                    [ "$index" = $((count - 1)) ] || echo "{}" > "$out/.stage.json"
                    ;;
                esac
              '';
              noise = standIn "noise";
              chainOf = stages: clips:
                let what = "the chain of ${toString stages}";
                in chainFrom { inherit what stages clips noise; python = shell; scripts = program what; };
            in
            [
              (chainOf 3 (pkgs.runCommandLocal "stand-in-clips" { } ''
                mkdir $out
                echo 0.wav > $out/0.wav
                echo 1.wav > $out/1.wav
              ''))
              (chainOf 2 ./nix/stand-in-clips)
            ];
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
          # What keeps a corpus in the store while a chain that began with it
          # can go on (nix/generated-features.nix says why): the plan links
          # its corpus, every stage that another one follows links the plan,
          # and the last stage links nothing. The links are looked for in
          # both chains as they are built, and so is what Nix has on record
          # as the references of each output: Nix keeps by these, not by the
          # links themselves. The plan has to be made from the corpus it
          # links, or it would keep another corpus than its stages read: so
          # the plan's file, in which the stand-in program names the clips
          # it found and says where they lie, is compared with what the
          # link gives.
          #
          # Before anything is built, three things are asked of what the
          # file returns for a chain: that it is the last of its stages,
          # since a training reads its features from what is returned and
          # the links are looked for in the stages; that the stages it shows
          # continue one another in that order, the first from none and each
          # other from the one before it and from no other, or the stages
          # that are looked at would not be the ones the last was built
          # from; and that every stage is given one plan, the one the file
          # shows. They are asked of the two chains, and of chains of 2 to 9
          # stages and of 20 that are evaluated and not built: the two
          # cannot show them for a longer chain. Of those the file is asked
          # besides which stages it gives .plan, which the two chains show
          # for themselves when they are built. What a stage continues from,
          # the plan it is given and whether it gets .plan are read from the
          # text of its command: `named` and `linking` say how, and where
          # that reading ends.
          feature-stage-links =
            let
              # The chains that are read and not built: of 2 to 9 stages, and
              # of 20, which a training uses unless it is told another count.
              # No other count is asked: a file that is wrong for another
              # one alone passes. One stand-in serves as the corpus and as
              # every other input.
              read =
                let unbuilt = standIn "unbuilt";
                in map
                  (stages: chainFrom {
                    what = "a chain of ${toString stages} that is read and not built";
                    inherit stages;
                    clips = unbuilt;
                    python = unbuilt;
                    scripts = unbuilt;
                    noise = unbuilt;
                  })
                  (lib.range 2 9 ++ [ 20 ]);
              asked = linked ++ read;
              notTheLast = builtins.filter (chain: chain.returned != chain.last) asked;
              # What every stage has to continue from: the first from
              # nothing, and each other stage from the one shown before it
              # and from no other.
              inOrder = chain: [ [ ] ] ++ map (stage: [ stage.outPath ]) (lib.init chain.features.featureStages);
              unchained = builtins.filter (chain: chain.continued != inOrder chain) asked;
              # What every stage has to be given: plan.json in the folder of
              # the plan that is shown, and no other.
              onePlan = chain: map (stage: [ "${chain.features.plan}/plan.json" ]) chain.features.featureStages;
              misgiven = builtins.filter (chain: chain.given != onePlan chain) asked;
              # Which stages of a chain are read as given .plan, as true and
              # false: those whose command names the link in a line that is
              # no comment, in one of the ways a shell writes the name:
              # $out/.plan or ${out}/.plan, also with the folder in quotes,
              # "$out"/.plan. A name that goes on with a letter, a digit or
              # one of . _ / - is another name. The text is read for the
              # name of the link alone. Whether the command that names it is
              # run, what it links, a link under another name and a line
              # that removes the link again show only in the two chains that
              # are built. And a file that is right fails here where it
              # makes the link in other words (from inside the folder, say)
              # or names it in a command that the last stage does not run;
              # the message says how it was read.
              linking = chain: map
                (stage: builtins.any
                  (line: builtins.match ".*[$](out|[{]out[}])\"?/[.]plan([^A-Za-z0-9._/-].*)?" line != null)
                  (uncommented stage.buildCommand))
                chain.features.featureStages;
              # The chains in which these are not all stages but the last, of
              # as many stages as the chain was asked to have.
              misruled = builtins.filter
                (chain: linking chain != lib.genList (index: index != chain.stages - 1) chain.stages)
                read;
              # What there is to say of each of the chains, under its name.
              each = say: lib.concatMapStringsSep "; " (chain: "${chain.what}: ${say chain}");
              # Of a chain whose stages name other words after `option` than
              # they have to: the first such stage. All of them would fill a
              # page for a chain of 20.
              firstOther = option: found: wanted:
                let place = lib.lists.commonPrefixLength found wanted;
                in "stage ${toString (place + 1)} is the first that names other words after ${option}: ${builtins.toJSON (builtins.elemAt found place)}, where it has to be ${builtins.toJSON (builtins.elemAt wanted place)}";
              # How `named` reads, for a message.
              howRead = option: "This is read from the text of each stage's command: every word after ${option} in a line that is no comment, as it is written. A word in quotes is read with them, and ${option} shortened or with = is not read";
              # Of a chain, the stages that are read as given .plan, by their
              # numbers, and how many stages the file shows for it.
              ruled = chain:
                let shown = builtins.length chain.features.featureStages;
                in "of ${toString shown} stage(s)${lib.optionalString (shown != chain.stages) ", where it was asked for ${toString chain.stages}"}, those read as given .plan are ${builtins.toJSON (lib.concatLists (lib.imap1 (number: given: lib.optional given number) (linking chain)))}";
              # The file with what Nix has on record for a part of a chain.
              graph = chain: part: "graph-${toString chain.stages}-${toString part}";
            in
            if notTheLast != [ ] then
              throw "nix/generated-features.nix returns something else than the last stage of its chain: ${each (chain: "it returns ${chain.returned}, and the last of its stages is ${chain.last}") notTheLast}"
            else if unchained != [ ] then
              throw "nix/generated-features.nix is read as continuing its stages otherwise than each from the one it shows before it, and the first from none: ${each (chain: firstOther "--previous" chain.continued (inOrder chain)) unchained}. ${howRead "--previous"}"
            else if misgiven != [ ] then
              throw "nix/generated-features.nix is read as giving its stages something else than one plan each, plan.json in the folder of the plan it shows: ${each (chain: firstOther "--plan" chain.given (onePlan chain)) misgiven}. ${howRead "--plan"}"
            else if misruled != [ ] then
              throw "nix/generated-features.nix shows another count of stages than it was asked for, or is read as giving .plan to other stages than all but the last: ${each ruled misruled}. This is read from the text of each stage's command, and nothing is built for it: a stage is read as given .plan where a line that is no comment names $out/.plan or \${out}/.plan, also with the folder in quotes (\"$out\"/.plan). Whether the shell runs what names it is not read, and neither is a link that is made in other words: for either reason a file that is right can fail here"
            else
              pkgs.runCommandLocal "feature-stage-links"
                {
                  # For each plan and each stage, what Nix has on record for
                  # the paths of its closure, in a file of the working
                  # folder: the path, its derivation, a count, and that many
                  # references.
                  exportReferencesGraph = lib.concatMap
                    (chain: [ (graph chain "plan") chain.features.plan ]
                      ++ lib.concatLists (lib.imap1 (number: stage: [ (graph chain number) stage ]) chain.features.featureStages))
                    linked;
                } ''
                # $chain says which chain is looked at, and $plan is its plan.
                wrong() {
                  echo "feature-stage-links: $chain: $*" >&2
                  exit 1
                }
                # referencesOf GRAPH PATH: the references of PATH, each followed by a space.
                referencesOf() {
                  local path derivation count reference
                  while read -r path; do
                    read -r derivation
                    read -r count
                    while [ "$count" -gt 0 ]; do
                      read -r reference
                      [ "$path" != "$2" ] || echo "$reference"
                      count=$((count - 1))
                    done
                  done < "$1" | sort | tr '\n' ' '
                }
                # found FOLDER NAME: what NAME in FOLDER is, in words.
                found() {
                  if [ -L "$1/$2" ]; then
                    echo "a link to $(readlink "$1/$2")"
                  elif [ -e "$1/$2" ]; then
                    echo "there, and no link"
                  else
                    echo "not there"
                  fi
                }
                # planned GRAPH CLIPS: the plan of a chain whose corpus is CLIPS.
                planned() {
                  [ -f $plan/plan.json ] && [ ! -L $plan/plan.json ] \
                    || wrong "plan.json in the plan is no file of its own: it is $(found $plan plan.json)"
                  [ "$(found $plan corpus)" = "a link to $2" ] \
                    || wrong "the plan does not link its corpus: corpus is $(found $plan corpus), where it has to be a link to $2"
                  [ "$(referencesOf $1 $plan)" = "$2 " ] \
                    || wrong "the plan refers to something else than its corpus: Nix has on record '$(referencesOf $1 $plan)'"
                  # The stand-in program writes as the plan's file the names
                  # of the clips it finds and a checksum of the name of the
                  # folder it finds them in: the link has to give both.
                  [ "$(cat $plan/plan.json)" = "$(ls $plan/corpus/; (cd $plan/corpus && pwd -P) | cksum)" ] \
                    || wrong "the plan was made from another folder than the corpus it links: plan.json names '$(echo $(cat $plan/plan.json))', and the link gives '$(echo $(ls $plan/corpus/; (cd $plan/corpus && pwd -P) | cksum))'"
                }
                # follows STAGE GRAPH WHAT: a stage that another one follows.
                follows() {
                  [ "$(found $1 .plan)" = "a link to $plan" ] \
                    || wrong "$3 does not link its plan: .plan is $(found $1 .plan), where it has to be a link to $plan"
                  [ "$(referencesOf $2 $1)" = "$plan " ] \
                    || wrong "$3 refers to something else than its plan: Nix has on record '$(referencesOf $2 $1)'"
                }
                # ends STAGE GRAPH: the last stage.
                ends() {
                  [ "$(found $1 .plan)" = "not there" ] \
                    || wrong "the last stage holds .plan ($(found $1 .plan)), where it has to hold what a single stage holds and nothing else"
                  [ "$(referencesOf $2 $1)" = "" ] \
                    || wrong "the last stage refers to something: Nix has on record '$(referencesOf $2 $1)'"
                }
                ${lib.concatMapStrings
                  (chain: ''
                    chain="${chain.what}"
                    plan=${chain.features.plan}
                    planned ${graph chain "plan"} ${chain.clips}
                  '' + lib.concatStrings (lib.imap1
                    (number: stage:
                      if number == builtins.length chain.features.featureStages then "ends ${stage} ${graph chain number}\n"
                      else "follows ${stage} ${graph chain number} 'stage ${toString number}'\n")
                    chain.features.featureStages))
                  linked}
                mkdir $out
              '';
        };
    };
}
