# mww-train without a training: nix/train.sh and the stage definitions.
#
# It is the same program for every wake word. What one training hands to the
# stages reaches it as a file (--stage-arguments), so nothing a caller passes
# to mkTraining is part of the text that ShellCheck checks, and the program
# is built from a few small files in seconds. By itself it can delete a
# private store; nix/training.nix wraps it for one training.
{ pkgs }:
pkgs.writeShellApplication {
  name = "mww-train";
  # `nix` itself comes from the caller's PATH: the private store must be
  # driven by the same Nix that owns /nix/store on this machine.
  #
  # Git is asked which files of a repository are tracked: those are the files
  # Nix copies into /nix/store when a flake of that repository is evaluated,
  # and the recordings must not be among them. macOS's own git opens a dialog
  # when the developer tools are not installed, so the program brings one.
  runtimeInputs = [ pkgs.coreutils pkgs.gitMinimal ];
  # Built here from what `fetched` holds. Without this Nix first asks the
  # binary caches for it, and stops when they cannot be reached.
  derivationArgs = { allowSubstitutes = false; preferLocalBuild = true; };
  text = ''
    private_stages=${./private-stages.nix}
    ${builtins.readFile ./train.sh}
  '';
}
