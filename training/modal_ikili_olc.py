"""FRN · two-model box, step 4: measure MolmoBot inference time inside ikili-b-mb-v1 on the exam GPU.

Why: the 02.12 exam crashed at MolmoBot's warm-up (sinav/ikili-b-mb-v1/_hata/policy.log): the first inference
blocked the websocket loop past the keepalive ping (~40 s). The competition allows 15 s per call.
This step loads MolmoBot exactly as molmobot_ws.py does (no websocket) and times 4 inferences, once with the
box's current env (JAX_PLATFORMS=cpu) and once without, and reports torch/CUDA facts and GPU memory.
No exam, no push: it only reads the private image.

Run:  DOCKERHUB_USER=... DOCKERHUB_TOKEN_RW=... modal run modal_ikili_olc.py
"""

import os

import modal

reg = modal.Secret.from_dict({
    "REGISTRY_USERNAME": os.environ.get("DOCKERHUB_USER", ""),
    "REGISTRY_PASSWORD": os.environ.get("DOCKERHUB_TOKEN_RW", ""),
})
USER = os.environ.get("DOCKERHUB_USER", "")
NS = os.environ.get("DOCKERHUB_NS") or USER  # registry namespace; defaults to your own account
KUTU = os.environ.get("IKILI_KUTU", "ikili-b-mb-v1")
app = modal.App("kapi-ikili-olc")
image = modal.Image.from_registry(f"docker.io/{NS}/frn-policy:{KUTU}", secret=reg, add_python="3.11").entrypoint([])

OLC = r'''
import os, pickle, time, json, pathlib, dataclasses, subprocess
t0 = time.time()
import numpy as np, torch
info = {"jax_platforms": os.environ.get("JAX_PLATFORMS"), "torch": torch.__version__,
        "cuda_ok": torch.cuda.is_available(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "cap": list(torch.cuda.get_device_capability(0)) if torch.cuda.is_available() else None,
        "arch_list": torch.cuda.get_arch_list() if torch.cuda.is_available() else None}
os.environ.setdefault("JAX_ENABLE_X64", "0")
import molmobot_pi0.config_openpi  # noqa
from openpi.policies import policy_config
from openpi.training import config as _config
ckpt = pathlib.Path("/frn/mb/ckpt")
cfg = pickle.load(open(ckpt / "assets" / "train_config.pkl", "rb"))
cfg = dataclasses.replace(cfg, model=dataclasses.replace(cfg.model, pytorch_compile_mode=None))
info["safetensors"] = (ckpt / "model.safetensors").exists()
t1 = time.time()
policy = policy_config.create_trained_policy(cfg, ckpt, pytorch_device="cuda:0")
info["load_s"] = round(time.time() - t1, 1)
m = getattr(policy, "_model", None)
try:
    p = next(m.parameters()); info["param_device"] = str(p.device); info["param_dtype"] = str(p.dtype)
except Exception as e:
    info["param_device"] = f"? {type(m).__name__} {e}"
info["is_pytorch"] = getattr(policy, "_is_pytorch_model", None)
rng = np.random.default_rng(0)
obs = {"observation/exterior_image_1_left": rng.integers(0, 255, (224, 224, 3), dtype=np.uint8),
       "observation/wrist_image_left": rng.integers(0, 255, (224, 224, 3), dtype=np.uint8),
       "observation/joint_position": np.zeros(7, np.float32), "observation/gripper_position": np.zeros(1, np.float32),
       "prompt": "pick up the bowl."}
times = []
for i in range(4):
    t = time.time(); out = policy.infer(obs); times.append(round(time.time() - t, 2))
info["infer_s"] = times
info["actions_shape"] = list(np.asarray(out["actions"]).shape)
info["torch_mem_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 1) if torch.cuda.is_available() else None
info["total_s"] = round(time.time() - t0, 1)
print("OLC " + json.dumps(info), flush=True)
'''


@app.function(image=image, gpu=["RTX-PRO-6000", "L40S"], cpu=8, memory=49152, timeout=1800)
def olc() -> str:
    import json
    import subprocess

    smi = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
                         capture_output=True, text=True).stdout.strip()
    sonuc = {"nvidia_smi": smi}
    base = {**os.environ, "PYTHONPATH": ":".join(["/frn/mb/site", os.environ.get("PYTHONPATH", "")])}
    for ad, env in (("jax_cpu", {**base, "JAX_PLATFORMS": "cpu"}), ("jax_yok", {k: v for k, v in base.items() if k != "JAX_PLATFORMS"})):
        p = subprocess.run(["/.venv/bin/python", "-c", OLC], env=env, capture_output=True, text=True, timeout=900)
        satir = [x for x in p.stdout.splitlines() if x.startswith("OLC ")]
        sonuc[ad] = json.loads(satir[-1][4:]) if satir else {"rc": p.returncode, "hata": (p.stderr or p.stdout)[-1500:]}
        print(ad, json.dumps(sonuc[ad]), flush=True)
    return json.dumps(sonuc, indent=1)


@app.local_entrypoint()
def main():
    print(olc.remote())


# Step 5 · `ince`: thin layer with the fixed /frn/molmobot_ws.py (warm-up before the port opens) on top of
# ikili-b-mb-v1 -> ikili-b-mb-v2. Only this one file changes; the 13,7 GB MolmoBot layer is reused.
HERE = os.path.dirname(os.path.abspath(__file__))
crane_image = (
    modal.Image.debian_slim(python_version="3.11").apt_install("curl", "ca-certificates")
    .run_commands("curl -sL https://github.com/google/go-containerregistry/releases/download/v0.20.2/"
                  "go-containerregistry_Linux_x86_64.tar.gz | tar -xz -C /usr/local/bin crane")
    .add_local_file(os.path.join(HERE, "..", "policy", "ikili", "molmobot_ws.py"), "/src/molmobot_ws.py")
)
dh = modal.Secret.from_dict({"DH_U": USER, "DH_NS": NS, "DH_P": os.environ.get("DOCKERHUB_TOKEN_RW", "")})


@app.function(image=image, cpu=2, memory=4096, timeout=600)
def oku() -> str:
    """How long the positronic server waits for an openpi subprocess to become ready."""
    import subprocess
    return subprocess.run("f=$(find /positronic -name server_utils.py | grep -v .venv | head -1); echo $f; "
                          "grep -nE 'timeout|elapsed|ready|def ' $f | head -40",
                          shell=True, capture_output=True, text=True).stdout


@app.function(image=crane_image, cpu=2, memory=4096, timeout=1800, secrets=[dh])
def ince(base_tag: str = "ikili-b-mb-v1", tag: str = "ikili-b-mb-v2") -> str:
    import json
    import subprocess
    import tarfile
    import urllib.request

    user, pw = os.environ["DH_U"], os.environ["DH_P"]

    def sh(*a, inp=None):
        p = subprocess.run(list(a), capture_output=True, text=True, input=inp)
        if p.returncode != 0:
            raise SystemExit(f"{a[:2]} failed: {p.stderr[-800:]}")
        return p.stdout.strip()

    with tarfile.open("/tmp/ince.tar", "w") as t:
        t.add("/src/molmobot_ws.py", arcname="frn/molmobot_ws.py")
    sh("crane", "auth", "login", "index.docker.io", "-u", user, "--password-stdin", inp=pw)
    ref = f"docker.io/{os.environ['DH_NS']}/frn-policy"
    base = f"{ref}@{sh('crane', 'digest', f'{ref}:{base_tag}')}"
    sh("crane", "append", "-b", base, "-f", "/tmp/ince.tar", "-t", f"{ref}:{tag}")
    digest = sh("crane", "digest", f"{ref}:{tag}")
    cfg = json.loads(sh("crane", "config", f"{ref}:{tag}"))["config"]
    man = json.loads(sh("crane", "manifest", f"{ref}:{tag}"))
    tok = json.loads(urllib.request.urlopen(urllib.request.Request(
        "https://hub.docker.com/v2/users/login", data=json.dumps({"username": user, "password": pw}).encode(),
        headers={"Content-Type": "application/json"})).read())["token"]
    info = json.loads(urllib.request.urlopen(urllib.request.Request(
        f"https://hub.docker.com/v2/repositories/{os.environ['DH_NS']}/frn-policy/", headers={"Authorization": f"JWT {tok}"})).read())
    return json.dumps({"image": f"{ref}@{digest}", "base": base, "layers": len(man["layers"]),
                       "compressed_gb": round(sum(x["size"] for x in man["layers"]) / 1e9, 1),
                       "entrypoint": cfg.get("Entrypoint"), "private": info.get("is_private")}, indent=1)


@app.local_entrypoint()
def ince_main(base_tag: str = "ikili-b-mb-v1", tag: str = "ikili-b-mb-v2"):
    print(oku.remote())
    print(ince.remote(base_tag, tag))
