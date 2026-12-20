"""FRN · E10 on Modal: index our generated data, then train the 0.338 base on the weighted mixture (one H100).


  1. hazirla (CPU): validate_trajectories on every generated folder under uret/ (drawer open / close, move)
  2. egit (H100): train_frn_jax.py frn_pi05_e10, main = FrankaPickAndPlaceOmniCamConfig (E9 data),
     auxiliary = Ai2 Pick / NextTo / Color + our folders, weights as the plan:
       pick + pick-place 25 %, put next to / color 30 %, move 25 %, drawer 20 % (open 10, close 10)

Run (detached, the app keeps running without this client):
    modal run --detach modal_e10.py
Out: volume kapi-e8: ckpt/frn_pi05_e10/e10_2000/1999, egitim_e10.log
"""

import json

import modal

from modal_e8 import VOL, image, vol

app = modal.App("kapi-e10", image=image.add_local_python_source("modal_e8"))
PY = "/MolmoBot/MolmoBot-Pi0/.venv/bin/python"
MAIN = "veri/FrankaPickAndPlaceOmniCamConfig/part0/train"
AI2 = {"veri/FrankaPickOmniCamConfig/part0/train": 0.125,
       "veri/FrankaPickAndPlaceNextToOmniCamConfig/part0/train": 0.15,
       "veri/FrankaPickAndPlaceColorOmniCamConfig/part0/train": 0.15}
OURS = {"FrankaMoveOmniCamConfig": 0.25, "FrankaOpenDataGenConfig": 0.10, "FrankaCloseDataGenConfig": 0.10}


@app.function(cpu=16, memory=32768, timeout=3600, volumes={VOL: vol})
def hazirla() -> str:
    import pathlib
    import subprocess

    vol.reload()
    # 01.12: add obs/sensor_data (mp4 names) to our h5 files, Ai2 format (yama_h5.py, MolmoBot venv)
    ref = str(sorted(pathlib.Path(f"{VOL}/{MAIN}").glob("house_*/*.h5"))[0])
    dirs = [str(d) for c in OURS for d in sorted(pathlib.Path(f"{VOL}/uret/{c}").glob("2026*"))]
    # 01.12: Ai2's NextTo set has empty sensor_data too (188/188 trajectories): patch it the same way
    nextto = f"{VOL}/veri/FrankaPickAndPlaceNextToOmniCamConfig/part0/train"
    dirs.append(nextto)
    y = subprocess.run([PY, "/frn_train/yama_h5.py", ref, *dirs], capture_output=True, text=True)
    print(y.stdout[-1500:], y.stderr[-1500:], flush=True)
    if y.returncode != 0:
        raise SystemExit("yama_h5 failed")
    kotu = set(json.loads([ln for ln in y.stdout.splitlines() if ln.startswith("KOTU ")][-1][5:]))
    if not pathlib.Path(nextto, "valid_trajectory_index.json").is_file():
        v = subprocess.run([PY, "/validate_trajectories.py", nextto, "--num-workers", "16", "--no-video"],
                           capture_output=True, text=True)
        print("NEXTTO_INDEX", v.returncode, v.stdout[-300:], flush=True)
    if nextto in kotu:
        raise SystemExit("NextTo set still has trajectories without camera names")
    aux, rep = {f"{VOL}/{k}": v for k, v in AI2.items()}, {}
    for config, w in OURS.items():
        good = []
        for d in sorted(pathlib.Path(f"{VOL}/uret/{config}").glob("2026*")):
            if str(d) in kotu or not any(d.glob("house_*/*.h5")):
                continue
            idx = d / "valid_trajectory_index.json"
            if not idx.is_file():
                subprocess.run([PY, "/validate_trajectories.py", str(d), "--num-workers", "16", "--no-video"],
                               capture_output=True, text=True)
            if idx.is_file():
                n = json.loads(idx.read_text())
                n = len(n) if isinstance(n, (list, dict)) else int(n or 0)
                if n > 0:
                    good.append((str(d), n))
        tot = sum(n for _, n in good)
        rep[config] = {"folders": len(good), "episodes_index": tot}
        for d, n in good:  # a folder's share follows its size inside the task type
            aux[d] = round(w * n / tot, 5)
    # 01.12: Ai2's loader opens <dir>/aggregated_stats.json for every set; NextTo and our folders have none.
    # Training normalises with the checkpoint's own stats (config_frn._load_norm_stats), so the main set's
    # file only satisfies the loader.
    import shutil
    src = pathlib.Path(f"{VOL}/{MAIN}/aggregated_stats.json")
    kopya = 0
    for d in aux:
        t = pathlib.Path(d, "aggregated_stats.json")
        if not t.is_file():
            shutil.copy(src, t)
            kopya += 1
    print("STATS_KOPYA", kopya, flush=True)
    vol.commit()
    return json.dumps({"aux": aux, "report": rep})


@app.function(gpu="H100", memory=131072, cpu=16, timeout=6 * 3600, volumes={VOL: vol})
def egit(aux: dict, steps: int = 2000, exp: str = "e10") -> str:
    import os
    import pathlib
    import subprocess
    import time

    vol.reload()
    log = open(f"{VOL}/egitim_e10.log", "a", buffering=1)
    name = f"{exp}_{steps}"
    ckpt = pathlib.Path(f"{VOL}/ckpt/frn_pi05_e10/{name}")
    mode = "--resume" if any(p.name.isdigit() for p in ckpt.glob("*")) else "--overwrite"
    pairs = [x for k, v in aux.items() for x in (k, str(v))]
    cmd = [PY, "/frn_train/train_frn_jax.py", "frn_pi05_e10", "--data.repo-id", f"{VOL}/{MAIN}",
           "--data.auxiliary-dataset-paths", *pairs, "--exp-name", name, "--checkpoint-base-dir", f"{VOL}/ckpt",
           "--num-train-steps", str(steps), "--save-interval", "1000", "--log-interval", "50",
           "--num-workers", "12", mode]
    env = {**os.environ, "OPENPI_TRAIN": "/openpi/scripts/train.py",
           "OPENPI_DATA_HOME": f"{VOL}/openpi-cache", "HF_HOME": f"{VOL}/hf"}
    t0 = time.time()
    log.write(f"\n=== {time.strftime('%H:%M:%S')} UTC · E10 {name} aux={len(aux)}\n")
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
    tail = []
    for line in p.stdout:
        print(line, end="")
        log.write(line)
        tail = (tail + [line])[-40:]
    rc = p.wait()
    log.write(f"\n=== E10 rc={rc} {(time.time() - t0) / 60:.1f} dk\n")
    vol.commit()
    return json.dumps({"rc": rc, "min": round((time.time() - t0) / 60, 1), "tail": "".join(tail)[-2500:]})


@app.local_entrypoint()
def main(steps: int = 2000):
    h = json.loads(hazirla.remote())
    print("HAZIR", json.dumps(h["report"]), "aux", len(h["aux"]))
    print("EGITIM", egit.remote(h["aux"], steps))
