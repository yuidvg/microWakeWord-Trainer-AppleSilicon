# scripts_macos/write_training_yaml.py
import argparse
import os
from pathlib import Path
import yaml

parser = argparse.ArgumentParser()
parser.add_argument(
    "--generated-features-dir",
    dest="generated_features_dirs",
    action="append",
    default=None,
)
args = parser.parse_args()

if args.generated_features_dirs:
    gen_dirs = args.generated_features_dirs
else:
    multi_dirs = sorted(
        str(p) for p in Path(".").glob("generated_augmented_features_*") if p.is_dir()
    )
    gen_dirs = multi_dirs if multi_dirs else ["generated_augmented_features"]

gen_weight = round(2.0 / len(gen_dirs), 6)

config = {
  "window_step_ms": 10,
  "train_dir": "trained_models/wakeword",
  "features": [
    *[
      {
        "features_dir": d,
        "sampling_weight": gen_weight,
        "penalty_weight": 1.0,
        "truth": True,
        "truncation_strategy": "truncate_start",
        "type": "mmap",
      }
      for d in gen_dirs
    ],
    {"features_dir": "negative_datasets/speech",     "sampling_weight": 12.0,"penalty_weight": 1.0, "truth": False, "truncation_strategy": "random",         "type": "mmap"},
    {"features_dir": "negative_datasets/dinner_party","sampling_weight": 12.0,"penalty_weight": 1.0,"truth": False,"truncation_strategy": "random",         "type": "mmap"},
    {"features_dir": "negative_datasets/no_speech",  "sampling_weight": 5.0, "penalty_weight": 1.0, "truth": False, "truncation_strategy": "random",         "type": "mmap"},
    {"features_dir": "negative_datasets/dinner_party_eval","sampling_weight": 0.0,"penalty_weight":1.0,"truth": False,"truncation_strategy":"split","type":"mmap"},
  ],
  "training_steps": [40000],
  "early_stopping": {
    "enabled": True,
    "min_steps": 20000,
    "patience_steps": 6000,
    "min_delta": 0.001,
  },
  "positive_class_weight": [1],
  "negative_class_weight": [20],
  "learning_rates": [0.001],
  "batch_size": 128,
  "time_mask_max_size": [0],
  "time_mask_count": [0],
  "freq_mask_max_size": [0],
  "freq_mask_count": [0],
  "eval_step_interval": 500,
  "clip_duration_ms": 1500,
  "target_minimization": 0.9,
  "minimization_metric": None,
  "maximization_metric": "average_viable_recall",
}

base = len(gen_dirs)
has_personal = os.path.exists("personal_augmented_features/training")
has_reviewed_negative = os.path.exists("reviewed_negative_features/training")

# Add personal features if they exist
if has_personal:
    config["features"].insert(base, {"features_dir": "personal_augmented_features", "sampling_weight": 3.0, "penalty_weight": 1.0, "truth": True, "truncation_strategy": "truncate_start", "type": "mmap"})
    print("✅ Added personal features with higher weight (3.0)")

# Add reviewed false-positive features if they exist
if has_reviewed_negative:
    insert_at = base + (1 if has_personal else 0)
    config["features"].insert(insert_at, {"features_dir": "reviewed_negative_features", "sampling_weight": 8.0, "penalty_weight": 1.25, "truth": False, "truncation_strategy": "random", "type": "mmap"})
    print("✅ Added reviewed negative features with stronger negative weighting")

# Generated near-miss TTS is useful but less authoritative than reviewed real
# false wakes, so it receives a deliberately moderate hard-negative weight.
if os.path.exists("generated_negative_features/training"):
    insert_at = base + (1 if has_personal else 0) + (1 if has_reviewed_negative else 0)
    config["features"].insert(insert_at, {"features_dir": "generated_negative_features", "sampling_weight": 4.0, "penalty_weight": 1.1, "truth": False, "truncation_strategy": "random", "type": "mmap"})
    print("✅ Added generated near-miss features with moderate hard-negative weighting")

with open("training_parameters.yaml", "w") as f:
    yaml.dump(config, f)
print("📝 Wrote training_parameters.yaml")
