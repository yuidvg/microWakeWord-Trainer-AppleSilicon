# What Nix builds this project's own stages with, as entries of a `fetched`
# link farm.
#
# The tools come from nixpkgs: the standard build environment for `runCommand`
# stages, ShellCheck for programs made with `writeShellApplication`, and the
# Nix that a training's check evaluates its private stages with. Nix
# downloads them the first time such a stage is built. No output refers to
# them, so a bundle that lists only outputs neither contains them nor keeps
# them through a garbage collection, and the first build after the fetch
# would go back to the network.
#
# `inputDerivation` is nixpkgs' name for "everything this derivation is built
# with": a store path that refers to all of it.
{ pkgs }:
[
  {
    name = "stage-build-inputs";
    path = (pkgs.runCommand "mww-stage" { } "mkdir $out").inputDerivation;
  }
  {
    name = "program-build-inputs";
    path = (pkgs.writeShellApplication {
      name = "mww-program";
      runtimeInputs = [ pkgs.coreutils pkgs.gitMinimal ];
      text = "";
    }).inputDerivation;
  }
  # Stages written with `derivation` directly (speech pieces) name their
  # tools themselves.
  { name = "bash"; path = pkgs.bash; }
  { name = "coreutils"; path = pkgs.coreutils; }
  # nix/train-program.nix: mww-train asks Git which files a repository tracks.
  { name = "git"; path = pkgs.gitMinimal; }
  { name = "python"; path = pkgs.python311; }
  # nix/training.nix: `check` runs mww-train --dry-run inside a build.
  { name = "nix"; path = pkgs.lib.getBin pkgs.nix; }
]
