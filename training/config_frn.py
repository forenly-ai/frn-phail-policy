"""FRN · π0.5 DROID + LoRA on MolmoBot-Data (Ai2), for the Nebius x Positronic competition.


Builds on two open recipes, unchanged where possible:
  * openpi `pi0_libero_low_mem_finetune`: the LoRA pattern (gemma_2b_lora + gemma_300m_lora,
    default freeze filter, no EMA).
  * Ai2 MolmoBot-Pi0 `pi05_mlspaces_finetune`: π0.5 DROID weights, DROID norm stats, and the
    MolmoBot-Data loader (reads the downloaded h5 + mp4 folders directly, no conversion).

Status: NOT RUN YET. First run is the 200-step smoke test (plan step 6).

Usage: run through `train_frn_jax.py` (glue: openpi JAX trainer + Ai2 loader). With JAX the Ai2
loader takes ONE dataset (`--data.repo-id`); weighted mixtures need the PyTorch trainer.

Data: only episodes listed in `commercial_episodes.parquet` (Ai2) are used.
Real DROID mix (20%) comes in a second step: the Ai2 loader reads MolmoBot-Data only.
"""

import dataclasses

import flax.nnx as nnx
from openpi import transforms as _transforms
from openpi.models import pi0_config
from openpi.shared import nnx_utils
from openpi.training import config as _config
from openpi.training import optimizer as _optimizer
from openpi.training import weight_loaders

from molmobot_pi0.dataset_openpi import MlSpacesDatasetConfigFactory

_LORA = dict(paligemma_variant="gemma_2b_lora", action_expert_variant="gemma_300m_lora")

FRN_LORA = _config.TrainConfig(
    name="frn_pi05_mlspaces_lora",
    model=pi0_config.Pi0Config(pi05=True, action_dim=32, action_horizon=16, **_LORA),
    data=MlSpacesDatasetConfigFactory(
        joint_pos_actions=False,  # same as Ai2's pi05 recipe: joint velocities, DROID stats
        # MolmoBot-Data camera keys (Ai2 eval map sim_exo_random.yaml); defaults are real-robot names
        wrist_camera="wrist_camera_zed_mini",
        exo_camera="randomized_zed2_analogue_1",
        prompt_templates=None,
        assets=_config.AssetsConfig(
            assets_dir="gs://openpi-assets/checkpoints/pi05_droid/assets",
            asset_id="droid",
        ),
    ),
    weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_droid/params"),
    freeze_filter=pi0_config.Pi0Config(pi05=True, action_dim=32, action_horizon=16, **_LORA).get_freeze_filter(),
    ema_decay=None,
    lr_schedule=_optimizer.CosineDecaySchedule(warmup_steps=200, peak_lr=5e-5, decay_steps=5_000, decay_lr=5e-6),
    num_train_steps=5_000,  # shorter run; checkpoints at 2k and 5k are both tested
    batch_size=32,
    save_interval=1_000,
    keep_period=1_000,
    log_interval=50,
    wandb_enabled=False,
)

if FRN_LORA.name not in _config._CONFIGS_DICT:
    _config._CONFIGS_DICT[FRN_LORA.name] = FRN_LORA


# --- E9 · on top of the 0.338 model -------------------
# The 0.338 submission is positronic's image of openpi `pi05_droid_jointpos`
# (gs://openpi-assets-simeval/pi05_droid_jointpos, served by positronic's `droid_jointpos` codec).
# That model predicts joint DELTAS (target - current joint position) for the 7 arm joints and an
# absolute gripper; its norm stats (assets/droid) are delta stats. So we read MolmoBot-Data as
# absolute joint positions (joint_pos_actions=True), subtract the current joint position
# (DeltaActions, mask 7 joints + gripper absolute), and keep the checkpoint's own norm stats.
# Serving is unchanged: positronic's image adds the joint position back (AbsoluteActions).

_JOINTPOS_CKPT = "gs://openpi-assets-simeval/pi05_droid_jointpos"
_DELTA_MASK = _transforms.make_bool_mask(7, -1)


@dataclasses.dataclass(frozen=True)
class FrnJointPosDataConfigFactory(MlSpacesDatasetConfigFactory):
    def create(self, assets_dirs, model_config):
        cfg = super().create(assets_dirs, model_config)
        dt = cfg.data_transforms
        dt = _transforms.Group(
            inputs=[*dt.inputs, _transforms.DeltaActions(_DELTA_MASK)],
            outputs=[_transforms.AbsoluteActions(_DELTA_MASK), *dt.outputs],
        )
        return dataclasses.replace(cfg, data_transforms=dt)

    def _load_norm_stats(self, assets_dir, asset_id):
        # the checkpoint's delta stats, not Ai2's absolute aggregated_stats.json
        return _config.DataConfigFactory._load_norm_stats(self, assets_dir, asset_id)


FRN_JOINTPOS_FULL = _config.TrainConfig(
    name="frn_pi05_jointpos_full",
    model=pi0_config.Pi0Config(pi05=True, action_horizon=15),  # same as pi05_droid_jointpos
    data=FrnJointPosDataConfigFactory(
        joint_pos_actions=True,
        wrist_camera="wrist_camera_zed_mini",
        exo_camera="randomized_zed2_analogue_1",
        prompt_templates=None,
        assets=_config.AssetsConfig(assets_dir=f"{_JOINTPOS_CKPT}/assets", asset_id="droid"),
    ),
    weight_loader=weight_loaders.CheckpointWeightLoader(f"{_JOINTPOS_CKPT}/params"),
    # full fine-tune (openpi #1060: LoRA 0/150 vs full 60/150), image encoder frozen to keep vision
    freeze_filter=nnx.All(nnx.Param, nnx_utils.PathRegex(".*img.*")),
    ema_decay=None,
    # low learning rate: keep the skills that give 0.38-0.48 on the lab and RoboLab sets
    lr_schedule=_optimizer.CosineDecaySchedule(warmup_steps=100, peak_lr=2.5e-5, decay_steps=1_000, decay_lr=2.5e-6),
    num_train_steps=1_000,
    batch_size=32,
    save_interval=500,
    keep_period=500,
    log_interval=50,
    wandb_enabled=False,
)

if FRN_JOINTPOS_FULL.name not in _config._CONFIGS_DICT:
    _config._CONFIGS_DICT[FRN_JOINTPOS_FULL.name] = FRN_JOINTPOS_FULL


# --- E10 · from the 0.338 base again, mixture with our drawer + move data ----
# base = pi05_droid_jointpos (not E9), lr as E9, 2.000 steps. The mixture
# (auxiliary_dataset_paths) is given on the command line by modal_e10.py.
FRN_E10 = dataclasses.replace(
    FRN_JOINTPOS_FULL,
    name="frn_pi05_e10",
    lr_schedule=_optimizer.CosineDecaySchedule(warmup_steps=100, peak_lr=2.5e-5, decay_steps=2_000, decay_lr=2.5e-6),
    num_train_steps=2_000,
    save_interval=1_000,
    keep_period=1_000,
)
if FRN_E10.name not in _config._CONFIGS_DICT:
    _config._CONFIGS_DICT[FRN_E10.name] = FRN_E10


# --- E11 · from the 0.338 base, more home pick / pick-place. Internal analysis: MS home 7/50, blending erases E9's home skill.
# 4.000 steps, same lr as E10; checkpoints every 1.000 so 2.000 / 3.000 can be boxed too.
FRN_E11 = dataclasses.replace(
    FRN_JOINTPOS_FULL,
    name="frn_pi05_e11",
    lr_schedule=_optimizer.CosineDecaySchedule(warmup_steps=100, peak_lr=2.5e-5, decay_steps=4_000, decay_lr=2.5e-6),
    num_train_steps=4_000,
    save_interval=1_000,
    keep_period=1_000,
)
if FRN_E11.name not in _config._CONFIGS_DICT:
    _config._CONFIGS_DICT[FRN_E11.name] = FRN_E11


# --- E12 · Hard home tasks ---------------------
# MS home Hard = 28 of 50 scored episodes, every model ~0 (B 1/28). New data: the Hard bench configs on train
# houses (objaverse scenes, robot placed at random), modal_uret.py::hard_uret. E12 goes on from E11 (3.999):
# E11's mixture x 0.7 + Hard data 30 %, 2.000 steps, a lower peak lr so E11's skills stay.
FRN_E12 = dataclasses.replace(
    FRN_JOINTPOS_FULL,
    name="frn_pi05_e12",
    weight_loader=weight_loaders.CheckpointWeightLoader("/vol/ckpt/frn_pi05_e11/e11_4000/3999/params"),
    lr_schedule=_optimizer.CosineDecaySchedule(warmup_steps=100, peak_lr=1.5e-5, decay_steps=2_000, decay_lr=2.0e-6),
    num_train_steps=2_000,
    save_interval=1_000,
    keep_period=1_000,
    wandb_enabled=True,  # rule 02.12: training loss goes to W&B (entity bahadir-forenly-ai)
    project_name="frn-vera",
)
if FRN_E12.name not in _config._CONFIGS_DICT:
    _config._CONFIGS_DICT[FRN_E12.name] = FRN_E12

# --- E13 · drawer on top of B ---
# In the two-model box MolmoBot plays MS home, so the pi0.5 side no longer needs home pick-place. B's biggest
# gap left is RoboLab lab drawer (0/6; E10 x 0.7 made 4/6). E13 goes on from B's blended weights
# (base 0.4 + E10 0.4 + E9 0.2, rebuilt by modal_e13.b_kur) with drawer 30 % in the mixture, 1.000 steps,
# a low peak lr so B's other skills stay.
FRN_E13 = dataclasses.replace(
    FRN_JOINTPOS_FULL,
    name="frn_pi05_e13",
    weight_loader=weight_loaders.CheckpointWeightLoader("/vol/ckpt/blend_e10e9_a04_b02/params"),
    lr_schedule=_optimizer.CosineDecaySchedule(warmup_steps=50, peak_lr=1.0e-5, decay_steps=1_000, decay_lr=2.0e-6),
    num_train_steps=1_000,
    save_interval=500,
    keep_period=500,
    wandb_enabled=True,
    project_name="frn-vera",
)
if FRN_E13.name not in _config._CONFIGS_DICT:
    _config._CONFIGS_DICT[FRN_E13.name] = FRN_E13

# --- E14 · targeted pick / place on top of B ---
# Near-misses on B's route (diagnosis-0412 §7): MS-lab "held, not placed" 10/18, MS-std "touched, no lift" 8/27,
# RL-std "grabbed, no subtask" 7/10. E13 (drawer 45 %) lowered MS-lab/RL (v3 0.426), so E14 keeps drawer at 10 %,
# puts 85 % on pick / pick-and-place / next-to / color, same low lr, and is blended 0.5 with B afterwards.
FRN_E14 = dataclasses.replace(FRN_E13, name="frn_pi05_e14", project_name="frn-fs2")
if FRN_E14.name not in _config._CONFIGS_DICT:
    _config._CONFIGS_DICT[FRN_E14.name] = FRN_E14
