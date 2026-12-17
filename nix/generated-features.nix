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
  # passed. Every stage reads it, so all of them cut the same sequence.
  plan = pkgs.runCommand "generated-features-plan" local ''
    ${prepare}
    ${program} plan --out $out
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
      ${program} stage --plan ${plan} --index ${toString index} --count ${toString stages} \
        --minimum-size ${toString stageMinimum} --out $out \
        ${lib.optionalString (previous != null) "--previous ${previous}"}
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
