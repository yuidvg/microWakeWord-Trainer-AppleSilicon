# scripts_macos/feature_cache.sh
# Sourced by train_microwakeword_macos.sh. Decides, one feature set at a time,
# whether the augmented features on disk still match their inputs.
#
# A feature set is one output directory of make_features.py (for example
# personal_augmented_features). Its cache key is derived from that set's own
# input clips plus the inputs every set shares: make_features.py, voice_mix.py,
# and the augmentation datasets. A change to one set's clips therefore rebuilds
# that set only.
#
# The caller sets SOURCE_DIR and runs from the training data directory.
# Written for the stock macOS bash 3.2: no associative arrays.

count_matching_files() {
  local dir="$1"
  local pattern="$2"
  if [[ -d "$dir" ]]; then
    find "$dir" -type f -name "$pattern" 2>/dev/null | wc -l | tr -d ' '
  else
    echo "0"
  fi
}

features_dir_ready() {
  local dir="$1"
  [[ -d "$dir/training" && -d "$dir/validation" && -d "$dir/testing" ]]
}

read_cache_key() {
  local key_file="$1"
  if [[ -f "$key_file" ]]; then
    tr -d '\n' < "$key_file"
  fi
}

write_cache_key() {
  local key_file="$1"
  local key_value="$2"
  mkdir -p "$(dirname "$key_file")"
  printf '%s\n' "$key_value" > "$key_file"
}

# Inputs shared by every feature set. The two scripts are identified by their
# contents, so moving the trainer source (a new app bundle, a new Nix store
# path) does not invalidate features that would come out the same.
compute_feature_common_key() {
  {
    printf 'feature_cache_schema=3\n'
    printf 'feature_script=%s\n' "$(shasum -a 256 < "$SOURCE_DIR/scripts_macos/make_features.py" | awk '{print $1}')"
    printf 'speaker_split_script=%s\n' "$(shasum -a 256 < "$SOURCE_DIR/voice_mix.py" | awk '{print $1}')"
    # make_features.py narrows the pitch-shift range for every set when the
    # generated corpus carries speaker metadata.
    if [[ -f "generated_samples/.sample_metadata.jsonl" ]]; then
      printf 'generated_sample_metadata=present\n'
    else
      printf 'generated_sample_metadata=absent\n'
    fi
    local dataset_dir
    for dataset_dir in mit_rirs audioset_16k fma_16k chime_16k; do
      printf '%s=%s\n' "$dataset_dir" "$(count_matching_files "$dataset_dir" '*.wav')"
    done
  } | shasum -a 256 | awk '{print $1}'
}

compute_feature_set_cache_key() {
  local feature_set="$1"
  local input_key="$2"
  local common_key="$3"
  {
    printf 'feature_set=%s\n' "$feature_set"
    printf 'input_key=%s\n' "$input_key"
    printf 'common_key=%s\n' "$common_key"
  } | shasum -a 256 | awk '{print $1}'
}

PLANNED_FEATURE_SETS=()
PLANNED_FEATURE_DIRS=()
PLANNED_FEATURE_KEYS=()

# plan_feature_set <feature set> <features dir> <input key>
#
# Compares the directory's .cache_key with the key for the current inputs.
# On a mismatch the directory is removed and the set is queued in
# PLANNED_FEATURE_SETS for make_features.py --feature-set.
#
# An input key of "none" means the set has no input clips. Its directory is
# removed, because write_training_yaml.py adds every features directory that
# exists to the training config.
#
# Uses FEATURE_COMMON_KEY. Call in the current shell, not in $(...).
plan_feature_set() {
  local feature_set="$1"
  local features_dir="$2"
  local input_key="$3"
  local wanted_key cached_key

  if [[ "$input_key" == "none" ]]; then
    if [[ -d "$features_dir" ]]; then
      echo "♻️ Removing stale $feature_set features (no input samples present)."
      rm -rf "$features_dir"
    fi
    return 0
  fi

  wanted_key="$(compute_feature_set_cache_key "$feature_set" "$input_key" "$FEATURE_COMMON_KEY")"
  cached_key="$(read_cache_key "$features_dir/.cache_key")"
  if features_dir_ready "$features_dir" && [[ -n "$cached_key" && "$cached_key" == "$wanted_key" ]]; then
    echo "✅ Reusing $feature_set features."
    return 0
  fi

  if [[ -d "$features_dir" ]]; then
    echo "♻️ Inputs of the $feature_set features changed; rebuilding $features_dir."
    rm -rf "$features_dir"
  fi
  PLANNED_FEATURE_SETS+=("$feature_set")
  PLANNED_FEATURE_DIRS+=("$features_dir")
  PLANNED_FEATURE_KEYS+=("$wanted_key")
}

# Call after make_features.py succeeded for PLANNED_FEATURE_SETS.
write_planned_feature_cache_keys() {
  local index
  for (( index = 0; index < ${#PLANNED_FEATURE_SETS[@]}; index++ )); do
    if [[ -d "${PLANNED_FEATURE_DIRS[$index]}" ]]; then
      write_cache_key "${PLANNED_FEATURE_DIRS[$index]}/.cache_key" "${PLANNED_FEATURE_KEYS[$index]}"
    fi
  done
}
