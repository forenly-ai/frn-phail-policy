"""FRN · glue: openpi JAX training (LoRA) + Ai2 MolmoBot-Data loader.


Why this file exists:
  * LoRA lives only in openpi's JAX trainer (`scripts/train.py`).
  * The MolmoBot-Data loader (reads the downloaded h5 + mp4 folders) lives only in Ai2's
    `molmobot_pi0.dataset_openpi.create_data_loader`, which already supports `framework="jax"`
    and has the same signature as openpi's `create_data_loader`.
  So we register our config, point openpi's data loader at Ai2's, and run openpi's JAX trainer
  unchanged. openpi looks the loader up at call time (`_data_loader.create_data_loader(...)`),
  and the config CLI reads `_CONFIGS_DICT` at call time, so both replacements take effect.

Limit: Ai2's loader does not support weighted mixtures with JAX (it asserts), so a JAX run uses
one dataset (`--data.repo-id`), no `--data.auxiliary-dataset-paths`.

Environment: the MolmoBot-Pi0 uv environment (python 3.11, openpi@54cbaee, jax[cuda12]==0.5.3),
plus openpi's `scripts/train.py` from the same openpi commit.

Usage:
    OPENPI_TRAIN=/path/to/openpi/scripts/train.py \
    python training/train_frn_jax.py frn_pi05_mlspaces_lora \
        --data.repo-id <data_root>/FrankaPickAndPlaceOmniCamConfig/part0/train \
        --exp-name e8_lora_300 --checkpoint-base-dir <out> --num-train-steps 300 --overwrite
"""

import os
import pathlib
import runpy
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import molmobot_pi0.config_openpi  # noqa: E402,F401  (registers Ai2's configs)
import openpi.training.data_loader as _openpi_data_loader  # noqa: E402
from molmobot_pi0.dataset_openpi import create_data_loader as _ai2_create_data_loader  # noqa: E402

import config_frn  # noqa: E402,F401  (registers frn_pi05_mlspaces_lora)

_openpi_data_loader.create_data_loader = _ai2_create_data_loader


# --- E10 · weighted mixture with JAX ------------
# Ai2's create_dataset returns a ConcatDataset + weights, and the JAX path asserts that there are no
# weights. We pre-draw a fixed, seeded index list that follows the weights and return it as one plain
# dataset, so the JAX path sees no weights and stays unchanged. Main dataset = `--data.repo-id`,
# the others = `--data.auxiliary-dataset-paths` (path -> weight), exactly as Ai2's PyTorch recipe.
import molmobot_pi0.dataset_openpi as _ai2_ds  # noqa: E402
import numpy as _np  # noqa: E402
import torch as _torch  # noqa: E402

_ai2_create_dataset = _ai2_ds.create_dataset


from frn_mix import WeightedIndex as _WeightedIndex  # noqa: E402  (picklable: own module)


def _create_dataset_weighted(data_config, factory, action_horizon, model_config):
    ds, epoch, info = _ai2_create_dataset(data_config, factory, action_horizon, model_config)
    if info is None:
        return ds, epoch, None
    print("FRN_MIX", list(zip(info.dataset_sizes, [round(w, 3) for w in info.dataset_weights])), flush=True)
    return _WeightedIndex(ds, info.dataset_sizes, info.dataset_weights, epoch), epoch, None


_ai2_ds.create_dataset = _create_dataset_weighted


def main() -> None:
    train_py = os.environ.get("OPENPI_TRAIN")
    if not train_py or not pathlib.Path(train_py).is_file():
        sys.exit("OPENPI_TRAIN must point to openpi's scripts/train.py (same openpi commit as the env)")
    sys.argv = [train_py, *sys.argv[1:]]
    runpy.run_path(train_py, run_name="__main__")


if __name__ == "__main__":
    main()
