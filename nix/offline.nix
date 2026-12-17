# Environment that makes a stage fail when it reaches for the network.
#
# Stages after the fetch must not need the network. Nix's sandbox would
# enforce that, but these stages run with `sandbox = false` (they use the GPU,
# or live in the private store). macOS also refuses a second, stricter
# sandbox-exec inside a Nix build, so the kernel cannot be asked to block the
# network per stage.
#
# What remains is to point every HTTP client at a proxy that is not there and
# to switch the Hugging Face libraries to their offline mode. A stage that
# tries to download then stops with an error instead of quietly succeeding on
# a machine that happens to be online. docs/nix.md describes how the stages
# were run with the network actually blocked.
#
# These variables reach only clients that read them. onnxruntime's usage
# reporting does not; nix/tts-env.nix switches it off by its own variable.
let
  nowhere = "http://127.0.0.1:9";
in
{
  HF_HUB_OFFLINE = "1";
  TRANSFORMERS_OFFLINE = "1";
  HF_DATASETS_OFFLINE = "1";
  http_proxy = nowhere;
  https_proxy = nowhere;
  all_proxy = nowhere;
  HTTP_PROXY = nowhere;
  HTTPS_PROXY = nowhere;
  ALL_PROXY = nowhere;
  no_proxy = "";
  NO_PROXY = "";
}
