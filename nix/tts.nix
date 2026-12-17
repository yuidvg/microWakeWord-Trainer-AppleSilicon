# The speech generator (scripts_macos/tts_generate_samples.py) as a
# standalone CLI.
#
# Interpreters, the Piper generator and all model files are store paths from
# tts-env.nix. Nothing is installed or downloaded when the CLI runs, and no
# virtual environment is created under --data-dir; only the generated clips
# and working files go there.
#
# One path still downloads at run time: --child-voice-mix balanced fetches
# its reference recordings (several gigabytes) into --data-dir. Pass
# --child-voice-mix off for a run without the network.
{ pkgs, ttsEnv }:
let
  inherit (pkgs) lib;
  ttsSource = lib.fileset.toSource {
    root = ../.;
    fileset = lib.fileset.unions [
      ../tts_config.py
      ../tts_resume.py
      ../voice_mix.py
      ../dataset_download.py
      ../scripts_macos/tts_generate_samples.py
      ../scripts_macos/tts_balanced.py
      ../scripts_macos/tts_cache.py
      ../scripts_macos/child_voice_data.py
      ../scripts_macos/tts_piper_worker.py
      ../scripts_macos/tts_pocket_worker.py
      ../scripts_macos/tts_qwen_mlx_worker.py
      ../scripts_macos/tts_moss_mlx_worker.py
      ../scripts_macos/tts_reference_qa.py
      ../scripts_macos/setup_modern_tts_envs
    ];
  };
  python = pkgs.python311;
  exports = lib.concatStringsSep "\n" (lib.mapAttrsToList
    (name: value: "export ${name}=${lib.escapeShellArg value}")
    ttsEnv.environment);
in
pkgs.writeShellApplication {
  name = "mww-tts";
  runtimeInputs = [ python pkgs.ffmpeg pkgs.coreutils ];
  text = ''
    ${exports}
    export MWW_TTS_PYTHON=${python}/bin/python3.11
    # The models are local folders; keep the model libraries from asking the
    # Hugging Face hub about them.
    export HF_HUB_OFFLINE="''${HF_HUB_OFFLINE:-1}"
    # One lock for every generator on this machine, including Nix stages.
    export MWW_TTS_LOCK_FILE="''${MWW_TTS_LOCK_FILE:-/tmp/mww-tts-apple-accelerator.lock}"
    exec ${python}/bin/python3.11 ${ttsSource}/scripts_macos/tts_generate_samples.py "$@"
  '';
}
