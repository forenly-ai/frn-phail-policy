"""FRN · weight blend (WiSE-FT): params = (1 - a) * base + a * fine-tuned, then box it like E9.

pick-place but lost lab "move" and MS-lab tasks that the base (0.338) solved; a blend keeps part of both.
Base = gs://openpi-assets-simeval/pi05_droid_jointpos (same weights as positro/pi05-droid@5a575e84).

Run:  modal run training/modal_karistir.py --alpha 0.5
Out:  volume kapi-e8: ckpt/blend_e9_a<alpha>/{params,assets} and paket/blend_e9_a<alpha>.katman.tar
Then: modal_kutu.py --src blend_e9_a<alpha> --tag blend-e9-a<alpha>
"""

import modal

from modal_e8 import VOL, image, vol
from modal_paketle import app as paket_app
from modal_paketle import paketle_tam

app = modal.App("kapi-karistir", image=image.add_local_python_source("modal_e8", "modal_paketle"))
app.include(paket_app)
E9 = "ckpt/frn_pi05_jointpos_full/e9_full_1000/999"
BASE = "gs://openpi-assets-simeval/pi05_droid_jointpos"


@app.function(cpu=8, memory=98304, timeout=3600, volumes={VOL: vol})
def karistir(alpha: float = 0.5, src: str = E9, tag: str = "e9", src2: str = "", alpha2: float = 0.0):
    # 02.12: optional 3-way blend: (1 - a - a2) * base + a * src + a2 * src2 (assets from src)
    # 01.12: src/tag let the same blend run on E10 (ckpt/frn_pi05_e10/e10_2000/1999)
    import json
    import pathlib
    import shutil
    import subprocess

    name = f"blend_{tag}_a{alpha:g}".replace(".", "") + (f"_b{alpha2:g}".replace(".", "") if src2 else "")
    code = r'''
import json, pathlib, sys
import numpy as np, jax, orbax.checkpoint as ocp
from openpi.models import model as _model
from openpi.shared import download
a = float(sys.argv[1]); e9, base_gs, dst = pathlib.Path(sys.argv[2]), sys.argv[3], pathlib.Path(sys.argv[4])
a2 = float(sys.argv[6]) if len(sys.argv) > 6 else 0.0
src2 = pathlib.Path(sys.argv[5]) if len(sys.argv) > 5 and sys.argv[5] else None
base = download.maybe_download(base_gs + "/params")
pb = _model.restore_params(base, restore_type=np.ndarray)
pf = _model.restore_params(e9 / "params", restore_type=np.ndarray)
lb, tb = jax.tree_util.tree_flatten(pb); lf, tf = jax.tree_util.tree_flatten(pf)
assert tb == tf, "trees differ"
l2 = None
if src2 is not None:
    p2 = _model.restore_params(src2 / "params", restore_type=np.ndarray)
    l2, t2 = jax.tree_util.tree_flatten(p2)
    assert t2 == tf, "trees differ (src2)"
else:
    a2 = 0.0
diff = 0.0
out = []
for i, (x, y) in enumerate(zip(lb, lf)):
    acc = (1 - a - a2) * x.astype(np.float32) + a * y.astype(np.float32)
    if l2 is not None:
        acc = acc + a2 * l2[i].astype(np.float32)
    m = acc.astype(y.dtype)
    diff = max(diff, float(np.abs(x.astype(np.float32) - y.astype(np.float32)).max()))
    out.append(m)
params = jax.tree_util.tree_unflatten(tf, out)
dst.mkdir(parents=True, exist_ok=True)
ocp.PyTreeCheckpointer().save((dst / "params").resolve(), {"params": params})
print(json.dumps({"leaves": len(out), "max_abs_diff_base_e9": diff, "w_base": 1 - a - a2, "w_src": a, "w_src2": a2}))
'''
    root = pathlib.Path(VOL)
    d = root / "ckpt" / name
    if d.exists():
        shutil.rmtree(d)
    p = subprocess.run(["/MolmoBot/MolmoBot-Pi0/.venv/bin/python", "-c", code, str(alpha), str(root / src), BASE, str(d), str(root / src2) if src2 else "", str(alpha2)],
                       capture_output=True, text=True, env={**__import__("os").environ, "OPENPI_DATA_HOME": f"{VOL}/openpi-cache"})
    print(p.stdout[-2000:], p.stderr[-3000:])
    if p.returncode != 0:
        raise SystemExit("blend failed")
    shutil.copytree(root / src / "assets", d / "assets")
    vol.commit()
    return name, p.stdout.strip().splitlines()[-1]


@app.local_entrypoint()
def main(alpha: float = 0.5, src: str = E9, tag: str = "e9", src2: str = "", alpha2: float = 0.0):
    name, info = karistir.remote(alpha, src, tag, src2, alpha2)
    print("BLEND", name, info)
    print("PAKET", paketle_tam.remote(name))
