# Speech generation as Nix build stages, written straight to /nix/store.
#
# A corpus is cut into pieces of `chunkSize` clips per engine. Each piece is
# one derivation, so a crash or a reboot loses the piece being generated and
# nothing else: the same command continues with the first missing piece.
# The corpus stage numbers the clips of all pieces as one folder, the form
# `mkTraining { generatedSamples = ...; }` takes.
#
# Returns:
#   corpus  the joined folder
#   chunks  the pieces, in the order they are joined
#   build   the program mww-speech (nix/speech.sh): builds the pieces one at
#           a time and leaves a link to each finished piece, which keeps it
#           through a garbage collection
#
# `nix build` on `corpus` works without the program. It then starts as many
# pieces at once as max-jobs allows, of which one generates while the others
# wait for the GPU, and nothing protects the finished pieces from a garbage
# collection until the whole corpus is built and linked.
#
# Generated speech is not confidential, so /nix/store is the right place.
# Pieces use the GPU and so need `sandbox = false` (the macOS default). They
# run with the offline environment of offline.nix.
#
# Not reproducible bit for bit: the engines sample on the GPU. A piece that
# was built is reused as long as its inputs are unchanged. A piece is given
# its own engine's interpreter, models and scripts, and what every piece
# shares: the interpreter of the clip check, FFmpeg and the Whisper model.
# So a change to Qwen3's environment or models leaves Piper's pieces as they
# are. The clip check runs in the interpreter Piper runs in, so a change to
# that environment generates every piece again.
{ pkgs
, ttsEnv
, phrase
, language ? "en"
  # Clips per engine, e.g. { piper = 25000; qwen3 = 25000; }. Piper is
  # packaged for English only; Qwen3 speaks the languages in tts_config.py.
, engines
, chunkSize ? 1000
  # Transcribe every clip and keep only those that say the phrase.
, verifyPhrase ? true
  # Qwen3 only; Piper has no accent setting.
, englishAccent ? "mixed"
, batchSize ? 8
}:
let
  inherit (pkgs) lib;
  offline = import ./offline.nix;
  python = pkgs.python311;

  scriptsFor = files: lib.fileset.toSource {
    root = ../.;
    fileset = lib.fileset.unions files;
  };
  generatorScripts = [
    ../tts_config.py
    ../tts_resume.py
    ../voice_mix.py
    ../dataset_download.py
    ../scripts_macos/tts_generate_samples.py
    ../scripts_macos/tts_balanced.py
    ../scripts_macos/child_voice_data.py
    ../scripts_macos/tts_reference_qa.py
  ];
  engineScripts = {
    piper = scriptsFor (generatorScripts ++ [ ../scripts_macos/tts_piper_worker.py ]);
    qwen3 = scriptsFor (generatorScripts ++ [ ../scripts_macos/tts_qwen_mlx_worker.py ]);
  };
  joinScripts = scriptsFor [ ../scripts_macos/merge_tts_chunks.py ];

  plainSlug = lib.strings.sanitizeDerivationName
    (lib.toLower (builtins.replaceStrings [ " " ] [ "-" ] phrase));
  # A phrase without ASCII letters or digits would leave only dashes.
  slug =
    if builtins.match ".*[a-z0-9].*" plainSlug != null then plainSlug
    else "phrase-${builtins.substring 0 8 (builtins.hashString "sha256" phrase)}";

  unknown = lib.subtractLists ttsEnv.engines (builtins.attrNames engines);
  countOf = engine:
    let count = engines.${engine} or 0;
    in
    if builtins.isInt count && count >= 0 then count
    else throw "mkTtsCorpus: engines.${engine} must be a whole number of clips, zero or more";
  engineNames =
    if unknown != [ ] then throw "mkTtsCorpus: unknown engines ${toString unknown}; packaged are ${toString ttsEnv.engines}"
    else if countOf "piper" > 0 && language != "en" then throw "mkTtsCorpus: Piper is packaged for English only"
    else builtins.filter (engine: countOf engine > 0) ttsEnv.engines;
  total = builtins.foldl' builtins.add 0 (map countOf engineNames);

  stage = name: environment: script: derivation (offline // {
    inherit name;
    inherit (pkgs.stdenv.hostPlatform) system;
    builder = "${pkgs.bash}/bin/bash";
    args = [ "-euc" script ];
    PATH = "${pkgs.coreutils}/bin";
    # Tens of thousands of clips: never try a remote builder or a cache.
    preferLocalBuild = true;
    allowSubstitutes = false;
  } // environment);

  # Nix records a stage when its script ends. The daemon flushes to disk
  # before that only if nix.conf asks for it (sync-before-registering), so a
  # stage does it itself: after a power cut, a stage that is recorded as
  # built has all of its clips.
  flush = "sync";

  # One piece: `count` accepted clips of one engine. The generator derives
  # the range of candidates (voices, seeds, speaker pairs) a piece draws from
  # out of its index and the piece size, and stops rather than leave that
  # range; see candidate_ranges in scripts_macos/tts_generate_samples.py.
  piece = engine: index: count:
    let qwen = engine == "qwen3";
    in
    stage "tts-${slug}-${engine}-${toString index}"
      (ttsEnv.stageEnvironment { inherit engine language verifyPhrase; }
        // { inherit phrase language; MWW_TTS_LOCK_FILE = "/tmp/mww-tts-apple-accelerator.lock"; }
        // lib.optionalAttrs qwen { inherit englishAccent; })
      ''
        export HOME="$TMPDIR" PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
        work="$TMPDIR/work"
        mkdir -p "$work"
        ${python}/bin/python3.11 ${engineScripts.${engine}}/scripts_macos/tts_generate_samples.py "$phrase" \
          --language "$language" \
          ${lib.optionalString qwen ''--english-accent "$englishAccent"''} \
          --tts-mode hybrid \
          --engines ${engine} \
          --child-voice-mix off \
          --samples ${toString count} \
          --piece-index ${toString index} \
          --piece-size ${toString chunkSize} \
          --batch-size ${toString batchSize} \
          ${lib.optionalString verifyPhrase "--verify-phrase"} \
          --data-dir "$work" \
          --output-dir "$work/samples"
        mv "$work/samples" "$out"
        ${flush}
      '';

  piecesOf = engine:
    let
      count = countOf engine;
      full = count / chunkSize;
      rest = count - full * chunkSize;
    in
    builtins.genList (index: piece engine index chunkSize) full
    ++ lib.optional (rest > 0) (piece engine full rest);

  chunks = lib.concatMap piecesOf engineNames;

  corpus = stage "tts-${slug}-${toString total}" { inherit chunks; } ''
    ${python}/bin/python3.11 ${joinScripts}/scripts_macos/merge_tts_chunks.py \
      --output "$out" --expect ${toString total} $chunks
    ${flush}
  '';

  # The program is given the derivations, not their outputs: it asks Nix to
  # build them one by one when it runs. unsafeDiscardOutputDependency keeps
  # building the program from building the corpus.
  derivationFile = built: builtins.unsafeDiscardOutputDependency built.drvPath;
  build = pkgs.writeShellApplication {
    name = "mww-speech";
    # `nix` itself comes from the caller's PATH, as for mww-train.
    runtimeInputs = [ pkgs.coreutils ];
    # Built here from what `fetched` holds. Without this Nix first asks the
    # binary caches for it, and stops when they cannot be reached.
    derivationArgs = { allowSubstitutes = false; preferLocalBuild = true; };
    text = ''
      pieces=(${lib.concatMapStringsSep " " (built: lib.escapeShellArg (derivationFile built)) chunks})
      corpus=${lib.escapeShellArg (derivationFile corpus)}
      ${builtins.readFile ./speech.sh}
    '';
  };
in
assert chunkSize > 0 || throw "mkTtsCorpus: chunkSize must be positive";
assert total > 0 || throw "mkTtsCorpus: `engines` asks for no clips";
{
  inherit corpus chunks build;
}
