# Body of the mww-train program. nix/training.nix prepends:
#   private_stages   /nix/store path of private-stages.nix
#   stage_arguments  --argstr pairs naming the non-confidential inputs

usage() {
  cat <<'USAGE'
Usage: mww-train --private-store DIR --out DIR [options]

Trains the wake word and copies the model files into --out.

  --private-store DIR  Nix store for everything derived from your recordings:
                       trimmed copies, features, checkpoints, build logs.
                       Created with mode 700. It is never written to /nix/store.
  --out DIR            Receives <word>.tflite, <word>.esphome.json and
                       <word>.wake-bundle.json.
  --personal DIR       Recordings of the wake word (*.wav). Read in place.
  --negative DIR       Recordings that must not wake (*.wav). Read in place.
  --with-boundary      Also train the wake-end boundary model.
  --delete-private-store
                       Delete --private-store and everything in it, then exit.

A stage is rebuilt only when its inputs changed, so adding one recording
reruns that feature set and the training, not the generated-speech features.
USAGE
}

private_store=""
out_dir=""
personal_dir=""
negative_dir=""
attribute="package"
delete_private_store=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --private-store) private_store="$2"; shift 2 ;;
    --out) out_dir="$2"; shift 2 ;;
    --personal) personal_dir="$2"; shift 2 ;;
    --negative) negative_dir="$2"; shift 2 ;;
    --with-boundary) attribute="packageWithBoundary"; shift ;;
    --delete-private-store) delete_private_store=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
done

if [[ -z "$private_store" ]]; then
  echo "--private-store is required." >&2
  exit 2
fi

if [[ "$delete_private_store" == "1" ]]; then
  if [[ ! -d "$private_store" ]]; then
    echo "Nothing to delete: $private_store does not exist."
    exit 0
  fi
  if [[ ! -d "$private_store/store" || ! -d "$private_store/state" ]]; then
    echo "$private_store does not look like a private store (no store/ and state/); not deleting." >&2
    exit 1
  fi
  # Store paths are read-only; make them writable so they can be removed.
  chmod -R u+w "$private_store"
  rm -rf "$private_store"
  echo "Deleted $private_store"
  exit 0
fi

if [[ -z "$out_dir" ]]; then
  echo "--out is required." >&2
  exit 2
fi

# Nix refuses a store below a symlink, and the recordings are passed to the
# evaluator as absolute paths, so resolve everything first.
resolve_dir() {
  (cd "$1" && pwd -P)
}
case "$private_store" in
  /nix/*) echo "--private-store must be outside /nix." >&2; exit 2 ;;
esac
(umask 077 && mkdir -p "$private_store")
chmod 700 "$private_store"
private_store="$(resolve_dir "$private_store")"

recording_arguments=()
if [[ -n "$personal_dir" ]]; then
  recording_arguments+=(--argstr personalDir "$(resolve_dir "$personal_dir")")
fi
if [[ -n "$negative_dir" ]]; then
  recording_arguments+=(--argstr negativeDir "$(resolve_dir "$negative_dir")")
fi

package="$(nix build --impure --no-link --print-out-paths -L \
  --store "local?store=$private_store/store&state=$private_store/state&log=$private_store/log" \
  -f "$private_stages" "$attribute" \
  "${stage_arguments[@]}" "${recording_arguments[@]}")"

mkdir -p "$out_dir"
cp "$package"/* "$out_dir"/
chmod u+w "$out_dir"/*
echo "Model files copied to $out_dir:"
ls "$out_dir"
