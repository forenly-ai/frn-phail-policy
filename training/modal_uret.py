"""FRN · E10 step 3: generate drawer data with Ai2 MolmoSpaces (Franka open / close), on Modal.

all models (1-3 of 14). MolmoSpaces ships `FrankaOpenDataGenConfig` and `FrankaCloseDataGenConfig` with the
same camera system as the MolmoBot-Data OmniCam sets (`FrankaOmniPurposeCameraSystem`), so the output
can join the E10 mixture as it is.

Step 3 is a test: a few houses, about 20 episodes per task, to measure the success rate and the time.
Rendering uses MuJoCo EGL, so one L4 GPU. Assets are cached on the volume. Only commercial-safe assets.

Run:  modal run --detach training/modal_uret.py \
          --config FrankaCloseDataGenConfig --houses 10 --per-house 2
Out:  volume kapi-e8: uret/<config>/<stamp>/ (h5 + mp4, successful episodes only) and uret/<config>.json
"""

import modal

MS_COMMIT = "735138876887eb64650742631b8dda841dd264bf"  # tag v0.2.9, the stable version Ai2 names for benchmarks
VOL = "/vol"

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git", "libegl1", "libgl1", "libglib2.0-0", "libosmesa6", "ffmpeg", "build-essential")
    .run_commands(
        "git clone -q --filter=blob:none https://github.com/allenai/molmospaces.git /ms"
        f" && cd /ms && git checkout -q {MS_COMMIT}",
        "cd /ms && pip install -q -e '.[mujoco]'",
        # v0.2.9 leaves mujoco-warp unpinned; the newest needs a newer mujoco (mjDSBL_MULTICCD). Keep both at 3.5.
        "pip install -q 'mujoco~=3.5.0' 'mujoco-warp~=3.5.0'",
    )
    .env({"MUJOCO_GL": "egl", "PYOPENGL_PLATFORM": "egl", "PYTHONUNBUFFERED": "1",
          "MLSPACES_ASSETS_DIR": f"{VOL}/mlspaces-assets-v2", "MLSPACES_FORCE_INSTALL": "False",
          # the asset dir holds symlinks into this cache: keep it on the volume too (30.11: empty registry)
          "MLSPACES_CACHE_DIR": f"{VOL}/mlspaces-cache",
          "MLSPACES_LICENSE_POLICY": "commercial_safe"})
)
# our "move left / right / forward" generator (frn_move_configs.py), picked up by the config registry
image = image.add_local_file(str(__import__("pathlib").Path(__file__).with_name("frn_move_configs.py")),
                             "/ms/molmo_spaces/data_generation/config/frn_move_configs.py")
app = modal.App("kapi-uret", image=image)
vol = modal.Volume.from_name("kapi-e8", create_if_missing=True)  # 02.12: other accounts too
# 02.12 Hard data: kapi-e8 is at 87 % of its inodes, and
# objaverse houses bring many asset files, so Hard runs keep their assets on a volume of their own.
VH = "/vh"
vol_hard = modal.Volume.from_name("vera-hard", create_if_missing=True)


# 01.12: with gpu="L4" only 1 of 15 shards got a container (L4 queue); any free GPU type renders EGL the same
@app.function(gpu=["RTX-PRO-6000", "L40S"], cpu=8, memory=32768, timeout=4 * 3600,
              volumes={VOL: vol, VH: vol_hard})
def uret(config: str, houses: int = 10, per_house: int = 2, workers: int = 4, seed: int = 7,
         house_start: int = 0, shard: str = "", split: str = "", hard_assets: bool = False, scene: str = ""):
    import json
    import os
    import pathlib
    import time

    if hard_assets:  # before molmo_spaces reads them at import
        # 02.12: on a volume (/vh -> /__modal/volumes/<id>) objaverse objects did not install: first "not in the
        # subpath", then with the resolved path "Error opening file ../../objects/objaverse/...". Keep the assets on
        # the container's own disk (fresh each run); only the output goes to the volume.
        os.environ["MLSPACES_ASSETS_DIR"] = "/root/ms/assets"
        os.environ["MLSPACES_CACHE_DIR"] = "/root/ms/cache"
        os.environ["MLSPACES_FORCE_INSTALL"] = "True"
        os.makedirs("/root/ms/assets", exist_ok=True)
        os.makedirs("/root/ms/cache", exist_ok=True)
    from molmo_spaces.data_generation.config_registry import get_config_class
    from molmo_spaces.data_generation.main import auto_import_configs
    from molmo_spaces.data_generation.pipeline import ParallelRolloutRunner

    auto_import_configs()
    cfg = get_config_class(config)()
    cfg.task_sampler_config.house_inds = list(range(house_start, house_start + houses))
    cfg.task_sampler_config.samples_per_house = per_house
    cfg.num_workers = workers
    cfg.seed = seed
    cfg.use_wandb = False
    # 02.12: the Hard bench configs sample "val" houses, where the benchmark episodes live; training data
    # takes "train" houses so no scored house is seen in training
    if split:
        cfg.data_split = split
    if scene:
        cfg.scene_dataset = scene
    # 01.12: parallel shards each get their own folder and summary
    stamp = time.strftime('%Y%m%d_%H%M%S') + (f"_{shard}" if shard else "")
    root = VH if hard_assets else VOL
    out = pathlib.Path(f"{root}/uret/{config}/{stamp}")
    out.mkdir(parents=True, exist_ok=True)
    cfg.output_dir = out
    cfg.save_config()

    t0 = time.time()
    ok, total = ParallelRolloutRunner(cfg).run()
    dk = (time.time() - t0) / 60
    files = [p for p in out.rglob("*") if p.is_file()]
    res = {"config": config, "success": ok, "total": total, "minutes": round(dk, 1),
           "h5": sum(p.suffix == ".h5" for p in files), "mp4": sum(p.suffix == ".mp4" for p in files),
           "gb": round(sum(p.stat().st_size for p in files) / 1e9, 2), "out": str(out.relative_to(root))}
    pathlib.Path(f"{root}/uret/{config}{'_' + shard if shard else ''}.json").write_text(json.dumps(res))
    (vol_hard if hard_assets else vol).commit()
    return json.dumps(res)


@app.local_entrypoint()
def main(config: str = "FrankaCloseDataGenConfig", houses: int = 10, per_house: int = 2, workers: int = 4):
    print(uret.remote(config, houses, per_house, workers))


# E10 plan: move ~600, drawer ~500 successful episodes. Measured success: close 31 %,
# open 65 %, move 84 %. 15 L4 containers at once. Only houses 0-9 are cached on the volume; 15 containers
# downloading new houses into one volume at once could clash, so every shard uses houses 0-9 with its own seed.
TOPLU = [("FrankaCloseDataGenConfig", 6, 10, 14), ("FrankaOpenDataGenConfig", 3, 10, 14),
         ("FrankaMoveOmniCamConfig", 6, 10, 12)]


@app.local_entrypoint()
def toplu(workers: int = 8, only: str = "", n_override: int = 0, seed0: int = 150):
    # 01.12 18:40: the first batch died with the client; rerun with `run --detach`, `--only` limits to one config
    import json

    calls, i = [], 0
    for config, n, houses, per_house in TOPLU:
        if only and config != only:
            continue
        for k in range(n_override or n):
            calls.append(uret.spawn(config, houses, per_house, workers, seed0 + i, 0, f"m{i:02d}"))
            i += 1
    print("spawned", len(calls))
    tot = {}
    for c in calls:
        try:
            r = json.loads(c.get())
        except Exception as e:  # one failed shard must not lose the others
            print("SHARD FAIL", repr(e)[:300])
            continue
        print(json.dumps(r))
        t = tot.setdefault(r["config"], [0, 0])
        t[0] += r["success"]
        t[1] += r["total"]
    print("TOPLAM", json.dumps(tot))


# 02.12 Hard plan, round 0: 24 of the 28 scored Hard episodes
# are pick / pick-and-place / next-to / color. Test the Hard bench configs on "train" houses: success rate and time.
HARD_DENEME = [("FrankaPickHardBench", "procthor-objaverse"), ("FrankaPickandPlaceHardBench", "procthor-objaverse"),
               ("FrankaPickandPlaceNextToHardBench", "procthor-objaverse"),
               ("FrankaPickandPlaceColorHardBench", "procthor-objaverse"),
               ("FrankaPickHardBench", "holodeck-objaverse")]


@app.local_entrypoint()
def hard_deneme(houses: int = 10, per_house: int = 3, workers: int = 8, seed: int = 300, only: str = ""):
    import json

    calls = [uret.spawn(c, houses, per_house, workers, seed + i, 0, f"d{i}-{s[:4]}", "train", True, s)
             for i, (c, s) in enumerate(HARD_DENEME) if not only or c == only]
    print("spawned", len(calls))
    for c in calls:
        try:
            print(c.get())
        except Exception as e:
            print("SHARD FAIL", repr(e)[:500])


# 02.12 Hard plan, round 1. Round 0 test (train houses, own-disk assets): pick 6/9 + 6/11, pick-place 8/12,
# color 8/9. Shards per (config, scene) follow the 28 scored Hard episodes (pick 9, pick-place 9, color 3,
# next to 3). Each shard starts at its own house block, so the houses differ. Target ~450-500 good episodes.
HARD_URET = [("FrankaPickHardBench", "procthor-objaverse", 4), ("FrankaPickHardBench", "holodeck-objaverse", 3),
             ("FrankaPickHardBench", "procthor-10k", 2),
             ("FrankaPickandPlaceHardBench", "procthor-objaverse", 4),
             ("FrankaPickandPlaceHardBench", "holodeck-objaverse", 2),
             ("FrankaPickandPlaceHardBench", "procthor-10k", 2),
             ("FrankaPickandPlaceColorHardBench", "procthor-objaverse", 3),
             ("FrankaPickandPlaceNextToHardBench", "procthor-objaverse", 3)]


# 02.12 15:05 the first Modal account stopped at its spend limit after the 9 pick shards (241 episodes). The rest goes to
# another account; fewer shards.
HARD_KALAN = [("FrankaPickandPlaceHardBench", "procthor-objaverse", 3),
              ("FrankaPickandPlaceHardBench", "holodeck-objaverse", 1),
              ("FrankaPickandPlaceHardBench", "procthor-10k", 1),
              ("FrankaPickandPlaceColorHardBench", "procthor-objaverse", 2),
              ("FrankaPickandPlaceNextToHardBench", "procthor-objaverse", 2)]


@app.local_entrypoint()
def hard_uret(houses: int = 10, per_house: int = 3, workers: int = 8, seed0: int = 500, house0: int = 20,
              liste: str = "tam"):
    import json

    calls, i = [], 0
    for config, scene, n in (HARD_KALAN if liste == "kalan" else HARD_URET):
        for k in range(n):
            calls.append(uret.spawn(config, houses, per_house, workers, seed0 + i, house0 + k * houses,
                                    f"h{i:02d}-{scene[:4]}", "train", True, scene))
            i += 1
    print("spawned", len(calls))
    tot = {}
    for c in calls:
        try:
            r = json.loads(c.get())
        except Exception as e:  # one failed shard must not lose the others
            print("SHARD FAIL", repr(e)[:300])
            continue
        print(json.dumps(r))
        t = tot.setdefault(r["config"], [0, 0])
        t[0] += r["success"]
        t[1] += r["total"]
    print("TOPLAM", json.dumps(tot))