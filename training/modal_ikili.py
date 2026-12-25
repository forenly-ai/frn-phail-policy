"""FRN · two-model box ("ikili kutu"): B (pi0.5 blend) for every set, MolmoBot-Pi0-DROID for MolmoSpaces home.

Why: MolmoBot scored 0.44 on molmo.stage_2 (22/50) where our best (B) scores 0.20; on the other three sets
MolmoBot is near 0. The competition prompts are fixed per task, and the MolmoSpaces home prompts use the
MolmoSpaces templates ("pick up the X.", "... and place it next to ..."), so the box can pick the model by prompt.

Step 1 (this file, `incele`): look inside the B image, no GPU:
  - unpacked size (limit 55 GB unpacked / 50 GB compressed)
  - which Python envs exist and whether the openpi env already has torch / transformers (MolmoBot-Pi0 is an
    openpi PyTorch model: if the env can load it, the box only grows by the 7 GB of weights)

Run:  DOCKERHUB_USER=... DOCKERHUB_TOKEN_RW=... modal run modal_ikili.py::incele_main \
          --tag blend-e10e9-a04-b02
"""

import os

import modal

reg = modal.Secret.from_dict({
    "REGISTRY_USERNAME": os.environ.get("DOCKERHUB_USER", ""),
    "REGISTRY_PASSWORD": os.environ.get("DOCKERHUB_TOKEN_RW", ""),
})
TAG = os.environ.get("IKILI_TAG", "blend-e10e9-a04-b02")
USER = os.environ.get("DOCKERHUB_USER", "")
NS = os.environ.get("DOCKERHUB_NS") or USER  # registry namespace; defaults to your own account
app = modal.App("kapi-ikili")

b_image = modal.Image.from_registry(f"docker.io/{NS}/frn-policy:{TAG}", secret=reg, add_python="3.11").entrypoint([])


@app.function(image=b_image, cpu=2, memory=4096, timeout=1800)
def incele():
    import json
    import subprocess

    def sh(cmd):
        p = subprocess.run(["bash", "-lc", cmd], capture_output=True, text=True)
        return (p.stdout + p.stderr).strip()[-3000:]

    out = {
        "env": sh("env | grep -E '^(CHECKPOINTS_DIR|UV_|PYTHONPATH|OPENPI|VIRTUAL_ENV|PATH)=' | sort"),
        "du_top": sh("du -xsh /* 2>/dev/null | sort -h | tail -12"),
        "du_total": sh("du -xsb --exclude=/proc --exclude=/sys --exclude=/dev / 2>/dev/null | tail -1"),
        "venvs": sh("ls -d /.venv /*/.venv /opt/*/.venv /positronic/.venv 2>/dev/null"),
        "big_dirs": sh("du -xsh /.venv /positronic/.venv /opt/* /root/.cache 2>/dev/null"),
        "ckpt": sh("ls -la $CHECKPOINTS_DIR $CHECKPOINTS_DIR/* 2>/dev/null | head -20; du -sh $CHECKPOINTS_DIR"),
        "find_openpi": sh("find / -xdev -maxdepth 6 -type d -name openpi -path '*site-packages*' 2>/dev/null | head"),
    }
    probe = (
        "import importlib,sys;print(sys.version);"
        "[print(m, getattr(importlib.import_module(m),'__version__','?')) for m in ('torch','transformers','jax','openpi')]"
    )
    for py in ("/.venv/bin/python", "/positronic/.venv/bin/python"):
        out[f"mods {py}"] = sh(f"{py} -c \"{probe}\" 2>&1 | tail -8")
    out["openpi_pytorch"] = sh(
        "for d in $(find / -xdev -maxdepth 7 -type d -name openpi -path '*site-packages*' 2>/dev/null); do "
        "echo $d; ls $d/models_pytorch 2>/dev/null | head; ls $d/models_pytorch/transformers_replace 2>/dev/null | head -3; done")
    out["openpi_dist"] = sh("ls -d $(find / -xdev -maxdepth 6 -type d -name 'openpi*.dist-info' 2>/dev/null) 2>/dev/null;"
                            " cat $(find / -xdev -maxdepth 6 -name direct_url.json -path '*openpi*' 2>/dev/null | head -1) 2>/dev/null")
    out["nvidia_libs"] = sh("du -xsh $(find / -xdev -maxdepth 6 -type d -name nvidia -path '*site-packages*' 2>/dev/null) 2>/dev/null")
    return json.dumps(out, indent=1)


@app.function(image=b_image, cpu=2, memory=4096, timeout=900)
def incele2():
    """The openpi checkout and the positronic server code inside the B image."""
    import json
    import subprocess

    def sh(cmd):
        p = subprocess.run(["bash", "-lc", cmd], capture_output=True, text=True)
        return (p.stdout + p.stderr).strip()

    return json.dumps({
        "openpi_tree": sh("ls /openpi /openpi/src/openpi /openpi/src/openpi/models_pytorch 2>&1 | head -60"),
        "openpi_git": sh("cd /openpi && (git log -1 --format='%H %cd' 2>&1 || true); grep -m3 -n 'version\\|name' pyproject.toml"),
        "tf_replace": sh("ls /openpi/src/openpi/models_pytorch/transformers_replace 2>&1 | head; "
                         "grep -c 'adarms\\|ada_rms' /.venv/lib/python3.11/site-packages/transformers/models/gemma/modeling_gemma.py"),
        "torch_arch": sh("/.venv/bin/python -c 'import torch;print(torch.__version__, torch._C._cuda_getArchFlags())'"),
        "server_py": sh("cat /positronic/positronic/vendors/openpi/server.py | sed -n 75,170p"),
        "cmd": sh("cat /proc/1/cmdline 2>/dev/null | tr '\\0' ' '; echo; ls /positronic"),
    }, indent=1)


crane_image = (
    modal.Image.debian_slim(python_version="3.11").apt_install("curl", "ca-certificates")
    .run_commands("curl -sL https://github.com/google/go-containerregistry/releases/download/v0.20.2/"
                  "go-containerregistry_Linux_x86_64.tar.gz | tar -xz -C /usr/local/bin crane")
)
dh = modal.Secret.from_dict({"DH_U": USER, "DH_NS": NS, "DH_P": os.environ.get("DOCKERHUB_TOKEN_RW", "")})


@app.function(image=crane_image, cpu=4, memory=8192, timeout=3600, secrets=[dh])
def boyut(tag: str):
    """Unpacked size of our image: the flattened filesystem tar, and its biggest top folders."""
    import json
    import subprocess

    subprocess.run(["crane", "auth", "login", "index.docker.io", "-u", os.environ["DH_U"], "--password-stdin"],
                   input=os.environ["DH_P"], text=True, capture_output=True, check=True)
    ref = f"docker.io/{os.environ['DH_NS']}/frn-policy:{tag}"
    script = (f"crane export {ref} - | tar -tv 2>/dev/null | "
              "awk '{s+=$3; split($6,p,\"/\"); k=p[1]\"/\"p[2]\"/\"p[3]; d[k]+=$3} END {print \"TOTAL\", s; "
              "for (k in d) if (d[k]>3e8) print k, d[k]}' | sort -k2 -n")
    p = subprocess.run(["bash", "-c", script], capture_output=True, text=True)
    return json.dumps({"out": p.stdout[-4000:], "err": p.stderr[-800:]})


@app.function(image=crane_image, cpu=1, memory=2048, timeout=600, secrets=[dh])
def ayar(tag: str):
    import subprocess

    subprocess.run(["crane", "auth", "login", "index.docker.io", "-u", os.environ["DH_U"], "--password-stdin"],
                   input=os.environ["DH_P"], text=True, capture_output=True, check=True)
    ref = f"docker.io/{os.environ['DH_NS']}/frn-policy:{tag}"
    return subprocess.run(["crane", "config", ref], capture_output=True, text=True).stdout


@app.local_entrypoint()
def ayar_main(tag: str = TAG):
    import json
    c = json.loads(ayar.remote(tag))["config"]
    print(json.dumps({k: c.get(k) for k in ("Entrypoint", "Cmd", "WorkingDir", "Env", "ExposedPorts")}, indent=1))


@app.local_entrypoint()
def boyut_main(tag: str = TAG):
    print(boyut.remote(tag))


@app.local_entrypoint()
def incele_main(tag: str = TAG):
    print(incele.remote())


@app.local_entrypoint()
def incele2_main():
    print(incele2.remote())


# ---------------------------------------------------------------------------------------------------------------
# Step 2 · `kur`: build the MolmoBot layer on top of the B image (CPU), test it on CPU, write it to the volume.
#   /frn/mb/site   torch 2.7.1 cu128 (sm_120), torchvision 0.22.1, h5py, decord, beaker-py, omegaconf (only what
#                  /.venv lacks), transformers 4.53.2 + openpi@54cbaee transformers_replace, openpi@54cbaee,
#                  molmobot_pi0@be82891  -> first on PYTHONPATH for the MolmoBot subprocess only
#   /frn/mb/ckpt   allenai/MolmoBot-Pi0-DROID (7 GB)
#   /frn/frn_ikili.py, /frn/molmobot_ws.py
# Step 3 · `kutula`: crane append the layer on B, new entrypoint, privacy check.
# ---------------------------------------------------------------------------------------------------------------
VOL = "/vol"
vol = modal.Volume.from_name("kapi-e8")
OPENPI_MB = "54cbaee6ae0c010a1ed431871cdaa8f4684ac709"
MOLMOBOT = "be82891b50437fb081589fe3be353567241053da"
HERE = os.path.dirname(os.path.abspath(__file__))
kur_image = (
    b_image.run_commands("/usr/local/bin/python -m pip install -q uv==0.9.5 huggingface_hub==0.35.3")
    .add_local_dir(os.path.join(HERE, "..", "policy", "ikili"), "/src/ikili")
)

PRUNE = r'''
import importlib.metadata as md, pathlib, sys, shutil
site = pathlib.Path(sys.argv[1])
have = {d.metadata["Name"].lower().replace("_", "-") for d in md.distributions(path=["/.venv/lib/python3.11/site-packages"])}
keep = ("torch", "torchvision", "triton", "transformers")
for d in list(md.distributions(path=[str(site)])):
    n = d.metadata["Name"].lower().replace("_", "-")
    if n in keep or n.startswith("nvidia-") or n not in have:
        continue
    for f in d.files or []:
        p = site / f
        if p.is_file() or p.is_symlink():
            p.unlink()
    print("pruned", n)
for p in sorted(site.rglob("*"), key=lambda x: -len(x.parts)):
    if p.is_dir() and not any(p.iterdir()):
        p.rmdir()
'''

CPU_TEST = r'''
import os, sys, time, pickle, dataclasses, inspect
os.environ.setdefault("JAX_ENABLE_X64", "0")
import numpy as np, torch, transformers, openpi
import molmobot_pi0.config_openpi  # noqa
from transformers.models.gemma import modeling_gemma
from openpi.policies import policy_config
ck = sys.argv[1]
print("torch", torch.__version__, torch._C._cuda_getArchFlags())
print("openpi", openpi.__file__, "| transformers", transformers.__version__, transformers.__file__)
print("patched gemma:", "adarms" in inspect.getsource(modeling_gemma).lower())
tok = os.path.join(os.environ.get("OPENPI_DATA_HOME", ""), "big_vision", "paligemma_tokenizer.model")
print("tokenizer offline:", os.path.isfile(tok), tok)
cfg = pickle.load(open(os.path.join(ck, "assets", "train_config.pkl"), "rb"))
cfg = dataclasses.replace(cfg, model=dataclasses.replace(cfg.model, pytorch_compile_mode=None))
t = time.time()
pol = policy_config.create_trained_policy(cfg, ck, pytorch_device="cpu")
print("loaded", cfg.name, round(time.time() - t), "s")
obs = {"observation/exterior_image_1_left": np.zeros((224, 224, 3), np.uint8),
       "observation/wrist_image_left": np.zeros((224, 224, 3), np.uint8),
       "observation/joint_position": np.zeros(7, np.float32), "observation/gripper_position": np.zeros(1, np.float32),
       "prompt": "pick up the bowl."}
t = time.time()
out = pol.infer(obs)
print("CPU_TEST_OK actions", np.asarray(out["actions"]).shape, round(time.time() - t), "s")
'''


@app.function(image=kur_image, cpu=8, memory=49152, timeout=3 * 3600, volumes={VOL: vol})
def kur(name: str = "ikili-mb-v1"):
    import json
    import pathlib
    import shutil
    import subprocess
    import tarfile
    import urllib.request

    out = pathlib.Path("/out")
    site = out / "frn/mb/site"
    ck = out / "frn/mb/ckpt"
    site.mkdir(parents=True, exist_ok=True)
    env = {k: v for k, v in os.environ.items() if k not in ("UV_OFFLINE", "UV_NO_SYNC", "HF_HUB_OFFLINE",
                                                             "TRANSFORMERS_OFFLINE", "UV_PROJECT_ENVIRONMENT")}
    log = []

    def sh(*cmd, e=env):
        p = subprocess.run(list(cmd), capture_output=True, text=True, env=e)
        log.append(f"$ {' '.join(cmd)[:200]}\n{(p.stdout + p.stderr)[-1500:]}")
        if p.returncode != 0:
            raise SystemExit("\n".join(log[-3:]))
        return p.stdout

    uv = "/usr/local/bin/uv"
    sh(uv, "pip", "install", "--python", "/.venv/bin/python", "--target", str(site),
       "--index-url", "https://download.pytorch.org/whl/cu128", "--extra-index-url", "https://pypi.org/simple",
       "--index-strategy", "unsafe-best-match",
       "torch==2.7.1", "torchvision==0.22.1", "h5py", "decord", "omegaconf")
    sh("/.venv/bin/python", "-c", PRUNE, str(site))
    # molmobot_pi0.utils imports beaker (Ai2's cluster client) only for training; the real package needs a newer
    # protobuf than /.venv has (02.12 CPU test), so a stub with the two names it imports
    (site / "beaker").mkdir(exist_ok=True)
    (site / "beaker/__init__.py").write_text("class Beaker:  # FRN stub, training only\n    pass\n")
    (site / "beaker/exceptions.py").write_text("class BeakerConfigurationError(Exception):\n    pass\n")
    sh(uv, "pip", "install", "--python", "/.venv/bin/python", "--target", str(site), "--no-deps", "transformers==4.53.2")

    def fetch(repo, rev, dst):
        tgz = f"/tmp/{dst}.tgz"
        urllib.request.urlretrieve(f"https://codeload.github.com/{repo}/tar.gz/{rev}", tgz)
        with tarfile.open(tgz) as t:
            t.extractall(f"/tmp/{dst}")
        return next(pathlib.Path(f"/tmp/{dst}").iterdir())

    op = fetch("Physical-Intelligence/openpi", OPENPI_MB, "openpi")
    shutil.copytree(op / "src/openpi", site / "openpi")
    rep = site / "openpi/models_pytorch/transformers_replace"
    for item in rep.iterdir():  # same as MolmoBot scripts/install_openpi_extras.py
        target = site / "transformers" / item.name
        if item.is_dir():
            shutil.copytree(item, target, dirs_exist_ok=True)
        else:
            shutil.copy2(item, target)
    mb = fetch("allenai/MolmoBot", MOLMOBOT, "molmobot")
    shutil.copytree(mb / "MolmoBot-Pi0/molmobot_pi0", site / "molmobot_pi0")

    os.environ["HF_HUB_OFFLINE"] = "0"  # the image is offline by design; the build needs the network
    from huggingface_hub import snapshot_download
    snapshot_download("allenai/MolmoBot-Pi0-DROID", local_dir=str(ck))
    shutil.rmtree(ck / ".cache", ignore_errors=True)
    for f in ("frn_ikili.py", "molmobot_ws.py"):
        shutil.copy2(f"/src/ikili/{f}", out / "frn" / f)

    # CPU test: the MolmoBot subprocess environment, without network-only shortcuts for the tokenizer check
    test_env = {**os.environ, "PYTHONPATH": f"{site}:{os.environ.get('PYTHONPATH', '')}", "JAX_PLATFORMS": "cpu"}
    p = subprocess.run(["/.venv/bin/python", "-c", CPU_TEST, str(ck)], capture_output=True, text=True, env=test_env)
    test = (p.stdout + p.stderr)[-3000:]
    sizes = sh("du", "-sh", str(site), str(ck), str(out / "frn"))
    if "CPU_TEST_OK" not in test:
        return json.dumps({"ok": False, "test": test, "sizes": sizes, "log": log[-4:]}, indent=1)

    layer = pathlib.Path(f"{VOL}/paket/{name}.katman.tar")
    layer.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(layer, "w") as t:
        t.add(out / "frn", arcname="frn")
    vol.commit()
    return json.dumps({"ok": True, "test": test, "sizes": sizes, "layer": str(layer),
                       "layer_gb": round(layer.stat().st_size / 1e9, 2)}, indent=1)


@app.local_entrypoint()
def kur_main(name: str = "ikili-mb-v1"):
    print(kur.remote(name))


ENTRY = ('exec /positronic/.venv/bin/python /frn/frn_ikili.py droid_jointpos '
         '--model.checkpoints_dir="$CHECKPOINTS_DIR" "$@"')


@app.function(image=crane_image, cpu=4, memory=16384, timeout=3600, volumes={VOL: vol}, secrets=[dh])
def kutula(name: str, base_tag: str, tag: str):
    import json
    import subprocess
    import urllib.request

    user, pw = os.environ["DH_U"], os.environ["DH_P"]

    def sh(*a, inp=None):
        p = subprocess.run(list(a), capture_output=True, text=True, input=inp)
        if p.returncode != 0:
            raise SystemExit(f"{a[:2]} failed: {p.stderr[-800:]}")
        return p.stdout.strip()

    sh("crane", "auth", "login", "index.docker.io", "-u", user, "--password-stdin", inp=pw)
    ref = f"docker.io/{os.environ['DH_NS']}/frn-policy"
    base = f"{ref}@{sh('crane', 'digest', f'{ref}:{base_tag}')}"
    ara = f"{ref}:{tag}-ara"
    # 02.12: the first run appended the layer and then failed at mutate; do not upload 13,7 GB twice
    if subprocess.run(["crane", "digest", ara], capture_output=True).returncode != 0:
        sh("crane", "append", "-b", base, "-f", f"{VOL}/paket/{name}.katman.tar", "-t", ara)
    # 02.12: --entrypoint is read as CSV: the field with quotes must be quoted, its quotes doubled
    field = '"' + ENTRY.replace('"', '""') + '"'
    sh("crane", "mutate", ara, f"--entrypoint=/bin/sh,-c,{field},--", "-t", f"{ref}:{tag}")
    digest = sh("crane", "digest", f"{ref}:{tag}")
    man = json.loads(sh("crane", "manifest", f"{ref}:{tag}"))
    cfg = json.loads(sh("crane", "config", f"{ref}:{tag}"))["config"]
    tok = json.loads(urllib.request.urlopen(urllib.request.Request(
        "https://hub.docker.com/v2/users/login", data=json.dumps({"username": user, "password": pw}).encode(),
        headers={"Content-Type": "application/json"})).read())["token"]
    info = json.loads(urllib.request.urlopen(urllib.request.Request(
        f"https://hub.docker.com/v2/repositories/{os.environ['DH_NS']}/frn-policy/", headers={"Authorization": f"JWT {tok}"})).read())
    return json.dumps({"image": f"{ref}@{digest}", "base": base, "layers": len(man["layers"]),
                       "compressed_gb": round(sum(x["size"] for x in man["layers"]) / 1e9, 1),
                       "entrypoint": cfg.get("Entrypoint"), "private": info.get("is_private")}, indent=1)


@app.local_entrypoint()
def kutula_main(name: str = "ikili-mb-v1", base_tag: str = TAG, tag: str = "ikili-b-mb-v1"):
    print(kutula.remote(name, base_tag, tag))
