"""Serve allenai/MolmoBot-Pi0-DROID behind the openpi websocket protocol.

Runs in the MolmoBot-Pi0 venv (Python 3.11, its pinned openpi). Positronic's openpi server
(`positronic.vendors.openpi.server droid_jointpos`) starts this script as its "openpi subprocess"
and talks to it on 127.0.0.1. The wire keys are openpi's DROID keys, the same ones that
MolmoBot-Pi0 was trained on:

  observation/exterior_image_1_left, observation/wrist_image_left  (224x224 uint8)
  observation/joint_position (7), observation/gripper_position (1), prompt
  -> {"actions": [H, 8]}  absolute joint positions + gripper in [0, 1]
"""

import argparse
import dataclasses
import logging
import os
import pathlib
import pickle

os.environ.setdefault("JAX_ENABLE_X64", "0")  # MolmoBot: 64-bit jax breaks openpi inference

import molmobot_pi0.config_openpi  # noqa: F401  registers the MolmoBot data config classes for unpickling
from openpi.policies import policy_config
from openpi.serving import websocket_policy_server
from openpi.training import config as _config

logging.basicConfig(level=logging.INFO, format="%(asctime)s molmobot_ws %(levelname)s %(message)s")
log = logging.getLogger("molmobot_ws")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8001)
    parser.add_argument("--dir", required=True, help="checkpoint dir with model.safetensors and assets/")
    parser.add_argument("--host", default="127.0.0.1")
    args = parser.parse_args()

    ckpt = pathlib.Path(args.dir)
    with open(ckpt / "assets" / "train_config.pkl", "rb") as f:
        cfg = pickle.load(f)
    assert isinstance(cfg, _config.TrainConfig), type(cfg)
    # torch.compile on the first inference blocks the websocket loop past the client's keepalive (E7, 28.11),
    # so the model runs eager unless MOLMOBOT_COMPILE names a mode.
    compile_mode = os.environ.get("MOLMOBOT_COMPILE") or None
    cfg = dataclasses.replace(cfg, model=dataclasses.replace(cfg.model, pytorch_compile_mode=compile_mode))
    log.info("train config %s, checkpoint %s, compile %s", cfg.name, ckpt, compile_mode)
    print(f"molmobot_ws: config {cfg.name}, compile {compile_mode}", flush=True)

    policy = policy_config.create_trained_policy(cfg, ckpt, pytorch_device="cuda:0")
    # 02.12: the first inference takes ~16 s on the RTX PRO 6000 (then 0.14 s; modal_ikili_olc.py). Served cold, it
    # blocked the websocket loop past the keepalive ping and the box died (sinav/ikili-b-mb-v1/_hata). Warm up here,
    # before the port opens, so the parent's readiness wait covers it.
    import time

    import numpy as np

    warm = {"observation/exterior_image_1_left": np.zeros((224, 224, 3), np.uint8),
            "observation/wrist_image_left": np.zeros((224, 224, 3), np.uint8),
            "observation/joint_position": np.zeros(7, np.float32),
            "observation/gripper_position": np.zeros(1, np.float32), "prompt": "pick up the bowl."}
    for i in range(2):
        t = time.time()
        policy.infer(warm)
        print(f"molmobot_ws: warm {i} {time.time() - t:.2f} s", flush=True)
    log.info("policy loaded; serving on %s:%d", args.host, args.port)
    server = websocket_policy_server.WebsocketPolicyServer(
        policy=policy, host=args.host, port=args.port, metadata={"model": "allenai/MolmoBot-Pi0-DROID", "config": cfg.name}
    )
    server.serve_forever()


if __name__ == "__main__":
    main()
