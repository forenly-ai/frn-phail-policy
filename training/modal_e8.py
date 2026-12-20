"""FRN · training on Modal (one H100): openpi JAX trainer + MolmoBot-Data (Ai2).


Lessons from the L40S try (30.11): 30 GB RAM ran out while saving, and loss lines
were buffered and lost. Here: 128 GB RAM, PYTHONUNBUFFERED=1, regular saves, and the log is
also written to the volume.

Long runs: Modal caps one call at 24 h, so
each call trains for at most RELAY_H hours, saves, and hands over to a new call that resumes from the
last checkpoint. No client waits on it: the app is deployed and the start only spawns.
    modal deploy training/modal_e8.py
    modal run training/modal_e8.py::baslat --steps 1000
    modal run training/modal_e8.py::baslat --steps 1000 \
        --config frn_pi05_jointpos_full --exp e9_full --save-every 500
Never wrap these in a short shell `timeout`: on 30.11 a 25 min shell timeout killed the waiting
client and the run stopped at step 743.
Logs:   modal app logs kapi-e8     Results: volume `kapi-e8` (ckpt/<config>/<exp>_<steps>, egitim.log)
"""

import pathlib

import modal

HERE = pathlib.Path(__file__).resolve().parent
OPENPI_COMMIT = "54cbaee6ae0c010a1ed431871cdaa8f4684ac709"
RELAY_H = 23  # one call trains this long, then hands over (Modal limit: 24 h per call)
SAVE_EVERY = 250
VOL = "/vol"

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git", "curl", "ffmpeg", "libgl1", "libglib2.0-0", "build-essential")
    .run_commands(
        "curl -LsSf https://astral.sh/uv/install.sh | sh",
        "git clone -q --depth 1 https://github.com/allenai/MolmoBot.git /MolmoBot",
        f"git clone -q --filter=blob:none https://github.com/Physical-Intelligence/openpi.git /openpi"
        f" && cd /openpi && git checkout -q {OPENPI_COMMIT}",
        "cd /MolmoBot/MolmoBot-Pi0 && /root/.local/bin/uv sync",
        "cd /MolmoBot/MolmoBot-Pi0 && /root/.local/bin/uv run scripts/install_openpi_extras.py",
        "cd /MolmoBot/MolmoBot-Pi0 && /root/.local/bin/uv pip install -q zstandard datasets",
        "curl -sL -o /bulk_download.py https://huggingface.co/datasets/allenai/molmobot-data/resolve/main/bulk_download.py",
        "curl -sL -o /validate_trajectories.py https://huggingface.co/datasets/allenai/molmobot-data/resolve/main/validate_trajectories.py",
    )
    .env({"PYTHONUNBUFFERED": "1", "XLA_PYTHON_CLIENT_MEM_FRACTION": "0.92"})
    .add_local_dir(str(HERE), "/frn_train", ignore=["__pycache__", "*.pyc"])
)

app = modal.App("kapi-e8", image=image)
vol = modal.Volume.from_name("kapi-e8", create_if_missing=True)


@app.function(gpu="H100", memory=131072, cpu=16, timeout=24 * 3600, volumes={VOL: vol})
def train(steps: int = 1000, relay: int = 0, config: str = "frn_pi05_mlspaces_lora", exp: str = "e8_lora",
          save_every: int = SAVE_EVERY):
    import subprocess
    import time

    py = "/MolmoBot/MolmoBot-Pi0/.venv/bin/python"
    data = f"{VOL}/veri/FrankaPickAndPlaceOmniCamConfig/part0/train"
    log = open(f"{VOL}/egitim.log", "a", buffering=1)

    deadline = time.time() + RELAY_H * 3600

    def run(cmd, **kw):
        """Run a step; return False if the relay deadline was hit (process stopped, hand over)."""
        log.write(f"\n=== {time.strftime('%H:%M:%S')} UTC · {' '.join(cmd)[:200]}\n")
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, **kw)
        for line in p.stdout:
            print(line, end="")
            log.write(line)
            if time.time() > deadline:
                p.terminate()
                p.wait()
                return False
        if p.wait() != 0:
            vol.commit()
            raise SystemExit(f"failed: {cmd[:3]}")
        return True

    if not pathlib.Path(f"{data}/valid_trajectory_index.json").is_file():
        run([py, "/bulk_download.py", f"{VOL}/veri", "--config", "FrankaPickAndPlaceOmniCamConfig",
             "--part", "0", "--split", "train", "--max_part_shards", "2", "-y"])
        run([py, "/validate_trajectories.py", data, "--num-workers", "16", "--no-video"])
        vol.commit()

    env = {**__import__("os").environ, "OPENPI_TRAIN": "/openpi/scripts/train.py",
           "OPENPI_DATA_HOME": f"{VOL}/openpi-cache", "HF_HOME": f"{VOL}/hf"}
    t0 = time.time()
    name = f"{exp}_{steps}"
    ckpt = pathlib.Path(f"{VOL}/ckpt/{config}/{name}")
    # continue from the last saved step if a run was cut (30.11: client timeout stopped it at 743)
    mode = "--resume" if any(p.name.isdigit() for p in ckpt.glob("*")) else "--overwrite"
    done = run([py, "/frn_train/train_frn_jax.py", config,
         "--data.repo-id", data, "--exp-name", name, "--checkpoint-base-dir", f"{VOL}/ckpt",
         "--num-train-steps", str(steps), "--save-interval", str(save_every), "--log-interval", "50",
         "--num-workers", "8", mode], env=env)
    if not done:
        # hand over: a new call resumes from the last saved step (at most save_every steps lost)
        vol.commit()
        log.write(f"\n=== DEVIR {relay} -> {relay + 1} ({RELAY_H} sa doldu)\n")
        modal.Function.from_name("kapi-e8", "train").spawn(steps, relay + 1, config, exp, save_every)
        return
    log.write(f"\n=== EGITIM_TAMAM {config}/{name}, {(time.time() - t0) / 60:.1f} dk\n")
    vol.commit()


@app.local_entrypoint()
def baslat(steps: int = 1000, config: str = "frn_pi05_mlspaces_lora", exp: str = "e8_lora",
           save_every: int = SAVE_EVERY):
    # spawn on the DEPLOYED app: the client returns at once, the run does not depend on it
    call = modal.Function.from_name("kapi-e8", "train").spawn(steps, 0, config, exp, save_every)
    print("spawned", call.object_id, config, exp, "steps", steps)
