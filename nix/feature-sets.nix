# What mww-features (nix/features.py) is told about the generated-speech
# feature sets of one training: for each, the corpus it is extracted from,
# its plan, and its stages in order. nix/training.nix writes the list into a
# file as JSON.
#
# Every output is named twice: by the derivation that builds it, and by the
# place it has or will have in the store. The place is plain text here, so
# the file can be written while nothing is built: it depends on the files of
# the derivations and on no output. Building the program of a training
# therefore builds no stage.
#
# A corpus that is listed twice is one feature set. `nix build` numbers its
# links by the words it is given, so the same derivation twice would give
# links that no longer follow the order of the corpora.
#
# Only builtins are used: tests/test_features_program.py imports this file
# for chains of its own, without nixpkgs.
{
  # The corpora (mkTraining's generatedSamples, as a list) and the feature
  # set of each, in the same order.
  samplesList
, featuresList
}:
let
  derivationFile = built: builtins.unsafeDiscardOutputDependency built.drvPath;
  placeOf = built: builtins.unsafeDiscardStringContext built.outPath;
  entryOf = built: { derivation = derivationFile built; out = placeOf built; };
  # A store path is <store>/<32 characters>-<name>.
  hashOf = path: builtins.substring 0 32 (baseNameOf path);
  nameOf = path: builtins.substring 33 (-1) (baseNameOf path);
  lastOf = list: builtins.elemAt list (builtins.length list - 1);

  # The store path that `text` begins with: <store>/<one name>, and nothing
  # or a folder inside it behind that. Otherwise null. The store's own name
  # is compared as it is written, and is no part of a pattern: it may hold
  # any character.
  storePathAt = text:
    let
      store = "${builtins.storeDir}/";
      length = builtins.stringLength store;
      name = builtins.head (builtins.split "/" (builtins.substring length (-1) text));
    in
    if builtins.substring 0 length text == store && name != "" then store + name else null;

  # The name that an output of a derivation has in the store, by the name of
  # the derivation's file: <name>.drv gives <name>, and <name>-<output> for
  # an output that is not called `out`.
  outputNameOf = file: output:
    let
      name = builtins.substring 0 (builtins.stringLength (nameOf file) - 4) (nameOf file);
    in
    if output == "out" then name else "${name}-${output}";

  # The corpus by the text the stages are given for it ("${samples}"), which
  # says what that text depends on: a folder that was copied into the store,
  # or one output of one derivation. `out` is the store path itself, also
  # where the text names a folder inside it. Other text names no single path
  # that the stages depend on, and so none to keep: null. That is text which
  # depends on nothing (a folder outside the store, or a store path that is
  # written as plain text), on several things, on a derivation's file, or on
  # one path while it begins with another.
  #
  # Whether the text begins with what it depends on: a copied folder is
  # named by its own path, so the two are compared. An output is named by
  # its derivation's file and by the output's name, which give the name of
  # its store path and not the hash in front. So the names are compared, and
  # text that begins with another store path of the same name passes.
  corpusOf = samples:
    let
      text = "${samples}";
      context = builtins.getContext text;
      sources = builtins.attrNames context;
      source = builtins.head sources;
      only = context.${source};
      place = storePathAt (builtins.unsafeDiscardStringContext text);
    in
    if place == null || builtins.length sources != 1 then null
    else if only.path or false then (if place == source then { out = place; } else null)
    else if builtins.length (only.outputs or [ ]) == 1
      && nameOf place == outputNameOf source (builtins.head only.outputs) then {
      derivation = source;
      out = place;
    }
    else null;

  setOf = samples: features:
    let
      stages = features.featureStages or [ features ];
      corpus = corpusOf samples;
      last = lastOf stages;
    in
    {
      # The folder of this feature set's links: named after the corpus, so
      # that `ls` tells two corpora apart, and after the feature set's own
      # hash, so that another corpus, another number of stages or another
      # script is another folder and the links of two chains never mix.
      name = "${if corpus == null then last.name else nameOf corpus.out}-${hashOf (placeOf last)}";
      inherit corpus;
      plan = if features ? plan then entryOf features.plan else null;
      stages = map entryOf stages;
    };

  listed = builtins.genList
    (index: setOf (builtins.elemAt samplesList index) (builtins.elemAt featuresList index))
    (builtins.length samplesList);
in
builtins.foldl' (kept: one: if builtins.elem one kept then kept else kept ++ [ one ]) [ ] listed
