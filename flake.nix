{
  description = "microWakeWord training for Apple Silicon as Nix build stages";

  inputs.nixpkgs.url = "github:NixOS/nixpkgs/19160084b0cc42000496021458929aa1b5c34f81";

  outputs = { self, nixpkgs }:
    let
      system = "aarch64-darwin";
      pkgs = nixpkgs.legacyPackages.${system};
    in
    {
      # lib.mkTraining { phrase = "hey tater"; generatedSamples = ...; ... }
      # returns { python, generatedFeatures, train }; see nix/training.nix.
      lib.mkTraining = arguments: import ./nix/training.nix ({ inherit pkgs; } // arguments);

      packages.${system} = rec {
        trainingPython = import ./nix/python-env.nix { inherit pkgs; };
        tts = import ./nix/tts.nix { inherit pkgs trainingPython; };
      };

      apps.${system}.tts = {
        type = "app";
        program = "${self.packages.${system}.tts}/bin/mww-tts";
      };
    };
}
