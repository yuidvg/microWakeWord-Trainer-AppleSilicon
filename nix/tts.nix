# Packages the TTS positive-sample generator (scripts_macos/tts_generate_samples.py)
# as a standalone CLI using Nix-pinned Python 3.11 and ffmpeg while keeping model
# caches, optional Piper/MLX venvs, and generated WAVs under --data-dir.
{ pkgs, trainingPython }:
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
      ../scripts_macos/get_piper_generator.sh
    ];
  };
  python = pkgs.python311;
in
pkgs.writeShellApplication {
  name = "mww-tts";
  runtimeInputs = [
    python
    pkgs.ffmpeg
    pkgs.git
    pkgs.curl
    pkgs.coreutils
    pkgs.findutils
  ];
  text = ''
    export MWW_TTS_PYTHON=${python}/bin/python3.11
    export MWW_FFMPEG_BIN=${pkgs.ffmpeg}/bin/ffmpeg
    export REC_VENV_DIR="''${REC_VENV_DIR:-${trainingPython}}"

    support_dir="''${WAKEWORD_TRAINER_SUPPORT_DIR:-$HOME/.taterwakewordtrainer}"
    data_dir="''${WAKEWORD_TRAINER_DATA_DIR:-$support_dir/app/current}"
    language="en"
    tts_mode="hybrid"
    dry_run=0

    args=("$@")
    i=0
    while [[ $i -lt ''${#args[@]} ]]; do
      arg="''${args[$i]}"
      case "$arg" in
        --data-dir=*) data_dir="''${arg#*=}" ;;
        --data-dir)
          i=$((i + 1))
          if [[ $i -lt ''${#args[@]} ]]; then data_dir="''${args[$i]}"; fi
          ;;
        --language=*) language="''${arg#*=}" ;;
        --language)
          i=$((i + 1))
          if [[ $i -lt ''${#args[@]} ]]; then language="''${args[$i]}"; fi
          ;;
        --tts-mode=*) tts_mode="''${arg#*=}" ;;
        --tts-mode)
          i=$((i + 1))
          if [[ $i -lt ''${#args[@]} ]]; then tts_mode="''${args[$i]}"; fi
          ;;
        --dry-run|-h|--help) dry_run=1 ;;
      esac
      i=$((i + 1))
    done

    language="$(printf '%s' "$language" | tr '[:upper:]-' '[:lower:]_')"
    tts_mode="$(printf '%s' "$tts_mode" | tr '[:upper:]-' '[:lower:]_')"

    if [[ "$dry_run" == "0" && "$language" == en* && -z "''${MWW_PIPER_PYTHON:-}" ]]; then
      case "$tts_mode" in
        piper|hybrid|piper_pocket|modern|piper+pocket)
          mkdir -p "$data_dir"
          piper_venv="$data_dir/piper-venv"
          if [[ ! -x "$piper_venv/bin/python" ]]; then
            ${python}/bin/python3.11 -m venv "$piper_venv"
          fi
          if ! "$piper_venv/bin/python" -c "import piper_phonemize, torch" >/dev/null 2>&1 ||
             [[ ! -f "$data_dir/piper-sample-generator/models/en_US-libritts_r-medium.pt" ]]; then
            (
              cd "$data_dir"
              PY="$piper_venv/bin/python" TORCH_VERSION=2.9.0 bash ${ttsSource}/scripts_macos/get_piper_generator.sh
            )
          fi
          espeak_dir="$(find "$piper_venv/lib" -maxdepth 4 -type d -name espeak-ng-data 2>/dev/null | head -n 1 || true)"
          if [[ -n "$espeak_dir" ]]; then
            espeak_tmp="$(mktemp -d /tmp/mww-espeak.XXXXXX)"
            trap 'rm -rf "$espeak_tmp"' EXIT
            ln -s "$espeak_dir" "$espeak_tmp/espeak-ng-data"
            export ESPEAK_DATA_PATH="$espeak_tmp"
          fi
          export MWW_PIPER_PYTHON="$piper_venv/bin/python"
          ;;
      esac
    fi

    ${python}/bin/python3.11 ${ttsSource}/scripts_macos/tts_generate_samples.py "$@"
  '';
}
