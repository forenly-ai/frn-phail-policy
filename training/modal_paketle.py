"""FRN · package a LoRA checkpoint for serving: merge LoRA into the base weights.

Why: positronic's openpi image serves the plain `pi05_droid` config (no LoRA weights). openpi has no
pi05 DROID LoRA serving config, so the LoRA deltas are folded into the base weights: W' = W + A @ B.
For every LoRA in openpi (gemma_2b_lora rank 16 alpha 16, gemma_300m_lora rank 32 alpha 32) the
scale alpha/rank is 1, and the FFN LoRA has no scale at all, so W' = W + A @ B everywhere.

Run:  modal run training/modal_paketle.py --src e8_lora_1000/999
Out:  volume `kapi-e8`, paket/<src>/{params,assets}  (a checkpoint `pi05_droid` can load)
"""

import modal

from modal_e8 import VOL, image, vol  # same image (openpi env) and volume as the training

app = modal.App("kapi-paket", image=image.add_local_python_source("modal_e8"))


@app.function(cpu=8, memory=65536, timeout=3600, volumes={VOL: vol})
def paketle(src: str):
    import json
    import pathlib
    import shutil
    import subprocess

    code = r'''
import json, pathlib, sys
import numpy as np, jax, orbax.checkpoint as ocp
from openpi.models import model as _model
src, dst = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
params = _model.restore_params(src / "params", restore_type=np.ndarray)
n = 0
def merge(node):
    global n
    if not isinstance(node, dict):
        return node
    node = {k: merge(v) for k, v in node.items()}
    for k in [k for k in node if k.endswith("lora_a")]:
        base = "w" if k == "lora_a" else k[: -len("_lora_a")]
        a, b, w = node.pop(k), node.pop(k[:-1] + "b"), node[base]
        node[base] = (w.astype(np.float32) + np.matmul(a.astype(np.float32), b.astype(np.float32))).astype(w.dtype)
        n += 1
    return node
params = merge(params)
left = [p for p, _ in jax.tree_util.tree_flatten_with_path(params)[0] if "lora" in jax.tree_util.keystr(p)]
assert not left, left[:3]
dst.mkdir(parents=True, exist_ok=True)
ocp.PyTreeCheckpointer().save((dst / "params").resolve(), {"params": params})
print(json.dumps({"merged": n, "leaves": len(jax.tree_util.tree_leaves(params))}))
'''
    root = pathlib.Path(VOL)
    s = root / "ckpt/frn_pi05_mlspaces_lora" / src
    d = root / "paket" / src
    if d.exists():
        shutil.rmtree(d)
    out = subprocess.run(["/MolmoBot/MolmoBot-Pi0/.venv/bin/python", "-c", code, str(s), str(d)],
                         capture_output=True, text=True)
    print(out.stdout[-3000:], out.stderr[-3000:])
    if out.returncode != 0:
        raise SystemExit("merge failed")
    shutil.copytree(s / "assets", d / "assets")
    vol.commit()
    files = sorted(str(p.relative_to(d)) for p in d.rglob("*") if p.is_file())
    size = sum(p.stat().st_size for p in d.rglob("*") if p.is_file())
    return json.dumps({"files": len(files), "gb": round(size / 1e9, 2), "assets": [f for f in files if f.startswith("assets")]})


@app.function(cpu=8, memory=65536, timeout=3600, volumes={VOL: vol})
def paketle_tam(src: str):
    """E9 (full fine-tune, no LoRA): cast params to bf16 and write one image layer tarball.

    The layer puts the checkpoint at /opt/positronic/checkpoints/frn/0 (a NEW path, so no stale file
    of positronic's checkpoint mixes in); the image's CHECKPOINTS_DIR is pointed there afterwards.
    """
    import json
    import pathlib
    import shutil
    import subprocess
    import tarfile

    code = r'''
import json, pathlib, sys
import numpy as np, jax, ml_dtypes, orbax.checkpoint as ocp
from openpi.models import model as _model
src, dst = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
params = _model.restore_params(src / "params", restore_type=np.ndarray)
assert not [p for p, _ in jax.tree_util.tree_flatten_with_path(params)[0] if "lora" in jax.tree_util.keystr(p)]
params = jax.tree_util.tree_map(lambda x: x.astype(ml_dtypes.bfloat16) if x.dtype == np.float32 else x, params)
dst.mkdir(parents=True, exist_ok=True)
ocp.PyTreeCheckpointer().save((dst / "params").resolve(), {"params": params})
print(json.dumps({"leaves": len(jax.tree_util.tree_leaves(params))}))
'''
    root = pathlib.Path(VOL)
    s = root / "ckpt" / src
    d = root / "paket" / src
    if d.exists():
        shutil.rmtree(d)
    out = subprocess.run(["/MolmoBot/MolmoBot-Pi0/.venv/bin/python", "-c", code, str(s), str(d)],
                         capture_output=True, text=True)
    print(out.stdout[-3000:], out.stderr[-3000:])
    if out.returncode != 0:
        raise SystemExit("cast failed")
    shutil.copytree(s / "assets", d / "assets")
    tar = root / "paket" / (src.replace("/", "_") + ".katman.tar")
    with tarfile.open(tar, "w") as t:
        t.add(d, arcname="opt/positronic/checkpoints/frn/0")
    vol.commit()
    files = sorted(str(p.relative_to(d)) for p in d.rglob("*") if p.is_file())
    return json.dumps({"files": len(files), "tar": str(tar.relative_to(root)), "gb": round(tar.stat().st_size / 1e9, 2),
                       "assets": [f for f in files if f.startswith("assets")]})


@app.local_entrypoint()
def main(src: str = "e8_lora_1000/999", tam: bool = False):
    print(paketle_tam.remote(src) if tam else paketle.remote(src))
