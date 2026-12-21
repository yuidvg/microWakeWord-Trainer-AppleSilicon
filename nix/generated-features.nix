# The generated-speech feature set of one corpus, as a chain of stages.
#
# As one stage this takes hours for a large corpus (5 h 40 min was measured
# for 50,000 clips), and a crash loses all of it. Here stage N takes over the
# folder of stage N-1 and appends the features of its own clips, so a crash
# loses the stage in progress and the same command continues after the last
# finished one.
#
# Taking over is cloning (APFS shares the blocks of files that are cloned and
# then appended to), so the chain takes about the room of the last stage,
# although the size Nix reports for each stage counts all of its files. For
# the same reason no stage joins pieces at the end: a join would need the
# room twice.
#
# The last stage is named generated-features and holds what the single stage
# holds: the same files, with the same clips' features in the same order.
# scripts_macos/feature_stages.py is the stage's program and says how it
# keeps to the recipe of make_features.py. The values differ between two
# builds of either form, because augmentation draws from random generators
# that every process seeds anew; nix/compare-cut-features.py pins them and
# shows that the two forms are then equal byte for byte.
#
# A chain goes on only with the corpus it began with. Nix generates a corpus
# of speech again when it is gone from the store, and the clips are then
# other clips: the next stage refuses them ("The plan was made from another
# corpus."), and every build after that is refused the same way. That ends
# when the stages and the plan that were made from the old corpus are deleted
# from the store, the links to them removed first, and the same command
# starts that feature set over; docs/nix.md says how. So what is made from a
# corpus keeps it in the store, by two symbolic links:
#
#   corpus   in the plan, which is a folder: plan.json, and this link to the
#            corpus.
#   .plan    in every stage that another stage follows: a link to the plan's
#            folder.
#
# Nix takes the store path in a link for a reference, and it deletes no path
# that another path in the store refers to. So a corpus stays while its plan
# is there, and a plan stays while one of these stages is: a collection takes
# the stages first, then the plan, then the corpus; `nix store delete` is
# refused for a corpus whose plan is left, and for a plan while one of these
# stages is left; and a link to one of these stages keeps its plan and its
# corpus with it. (This holds for a corpus the plan depends on. A corpus
# that is named in plain text, a store path written out or a folder
# elsewhere, is linked too, and Nix has nothing to keep it by. Nor do the
# links help where Nix itself makes the corpus again under a plan that
# stays: when a corpus of speech in the store is damaged and a repair
# generates its clips again, the next stage refuses them as above.)
#
# The last stage has no .plan. It holds what the single stage holds and
# nothing else, and no stage follows it that another corpus could stop.
#
# A stage takes over the files of the stage before it, and to
# feature_stages.py a link to a folder is not a file: .plan is not carried
# down the chain. Each stage is given its own, after its program has ended,
# because the program writes a new folder and refuses one that exists. A
# link to a file would be taken over, as a copy of the file: that is why
# .plan leads to the plan's folder and not to plan.json.
#
# The chain of the boundary features (nix/private-stages.nix) has neither
# link and stays as it was. It is built in the private store, which has no
# links at all, and nothing of this flake collects a part of that store.
{ pkgs
, python
  # feature_stages.py and what it loads: make_features.py and its imports.
, scripts
, mitRirs
, audioset
, fma
, chime
}:
{ samples
  # How many stages the corpus is spread over.
, stages
  # A stage is not made smaller than this many passes over a clip (a clip of
  # the training split is passed twice). A small corpus therefore does its
  # work in fewer stages, and the ones after them only take over the folder.
, stageMinimum
}:
let
  inherit (pkgs) lib;
  # Tens of gigabytes that only this machine can produce: no remote builder
  # and no binary cache.
  local = { preferLocalBuild = true; allowSubstitutes = false; };
  program = "${python}/bin/python ${scripts}/scripts_macos/feature_stages.py";
  prepare = ''
    export HOME=$TMPDIR PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
    ln -s ${samples} generated_samples
  '';

  # Which clip belongs to which split, and in which order the clips are
  # passed. Every stage reads it, so all of them cut the same sequence. The
  # link beside it is what keeps the corpus (see the top of this file).
  plan = pkgs.runCommand "generated-features-plan" local ''
    ${prepare}
    mkdir $out
    ${program} plan --out $out/plan.json
    ln -s ${samples} $out/corpus
  '';

  stage = previous: index:
    pkgs.runCommand
      (if index == stages - 1 then "generated-features"
      else "generated-features-${toString (index + 1)}-of-${toString stages}")
      local ''
      ${prepare}
      ln -s ${mitRirs} mit_rirs
      ln -s ${audioset} audioset_16k
      ln -s ${fma} fma_16k
      ln -s ${chime} chime_16k
      ${program} stage --plan ${plan}/plan.json --index ${toString index} --count ${toString stages} \
        --minimum-size ${toString stageMinimum} --out $out \
        ${lib.optionalString (previous != null) "--previous ${previous}"}
      ${lib.optionalString (index != stages - 1) "ln -s ${plan} $out/.plan"}
      # Nix records the stage when this script ends. The daemon flushes
      # before that only if nix.conf asks for it (sync-before-registering),
      # so the stage does it: after a power cut a recorded stage is whole.
      sync
    '';

  chain = builtins.foldl'
    (built: index: built ++ [ (stage (if built == [ ] then null else lib.last built) index) ])
    [ ]
    (lib.range 0 (stages - 1));
in
assert lib.assertMsg (builtins.isInt stages && stages >= 2)
  "generated-features.nix: stages must be a whole number of 2 or more, not ${toString stages}";
assert lib.assertMsg (builtins.isInt stageMinimum && stageMinimum >= 1)
  "generated-features.nix: stageMinimum must be a whole number of 1 or more, not ${toString stageMinimum}";
# The attributes after // are for looking at the chain; they are not part of
# the derivation.
lib.last chain // { inherit plan; featureStages = chain; }
