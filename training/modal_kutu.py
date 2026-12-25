"""FRN · build the policy image ("kutu") on Modal, no Docker needed.

in the repo; this file is that recipe, written down so every new checkpoint can be boxed the same way.

Recipe (same as E9, frnlyai/frn-policy:e9-jointpos-v1, sha256:ec29320a...):
  base   positro/pi05-droid@sha256:5a575e84...  (positronic's `pi05_droid_jointpos` image, the 0.338 one)
  layer  volume kapi-e8: paket/<src>.katman.tar  (from modal_paketle.py::paketle_tam, bf16 params at
         /opt/positronic/checkpoints/frn/0)
  env    CHECKPOINTS_DIR=/opt/positronic/checkpoints/frn

`crane append` pushes only the new layer; the base layers are mounted from positro/pi05-droid.
The repository must stay PRIVATE: the step checks it and stops if it is public.

Run (Docker Hub user + RW token are read from the local environment, never printed):
    DOCKERHUB_USER=... DOCKERHUB_TOKEN_RW=... modal run \
        training/modal_kutu.py --src frn_pi05_jointpos_full_e9_full_1000_999 --tag e9-yeniden
"""

import os

import modal

BASE = "positro/pi05-droid@sha256:5a575e84fb891bdc9b63a200c217aabaf076e7437cfbc9541a4b952a34648e6e"
REPO = "frn-policy"
CKPT_DIR = "/opt/positronic/checkpoints/frn"
CRANE = "https://github.com/google/go-containerregistry/releases/download/v0.20.2/go-containerregistry_Linux_x86_64.tar.gz"
VOL = "/vol"

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("curl", "ca-certificates")
    .run_commands(f"curl -sL {CRANE} | tar -xz -C /usr/local/bin crane")
)
app = modal.App("kapi-kutu", image=image)
vol = modal.Volume.from_name("kapi-e8")
secret = modal.Secret.from_dict({
    "DH_U": os.environ.get("DOCKERHUB_USER", ""),
    "DH_NS": os.environ.get("DOCKERHUB_NS") or os.environ.get("DOCKERHUB_USER", ""),  # defaults to your own account
    "DH_P": os.environ.get("DOCKERHUB_TOKEN_RW", ""),
})


@app.function(cpu=4, memory=16384, timeout=3600, volumes={VOL: vol}, secrets=[secret])
def kutula(src: str, tag: str):
    import json
    import subprocess
    import urllib.request

    user, pw = os.environ["DH_U"], os.environ["DH_P"]
    if not user or not pw:
        raise SystemExit("DOCKERHUB_USER / DOCKERHUB_TOKEN_RW missing")
    layer = f"{VOL}/paket/{src}.katman.tar"
    if not os.path.isfile(layer):
        raise SystemExit(f"layer not found: {layer}")

    def sh(*a, secret_arg=None):
        p = subprocess.run(list(a), capture_output=True, text=True,
                           input=secret_arg)
        if p.returncode != 0:
            raise SystemExit(f"{a[:2]} failed: {p.stderr[-800:]}")
        return p.stdout.strip()

    sh("crane", "auth", "login", "index.docker.io", "-u", user, "--password-stdin", secret_arg=pw)
    ref = f"docker.io/{os.environ['DH_NS']}/{REPO}"
    ara = f"{ref}:{tag}-ara"
    sh("crane", "append", "-b", BASE, "-f", layer, "-t", ara)
    sh("crane", "mutate", ara, "--env", f"CHECKPOINTS_DIR={CKPT_DIR}", "-t", f"{ref}:{tag}")
    digest = sh("crane", "digest", f"{ref}:{tag}")
    man = json.loads(sh("crane", "manifest", f"{ref}:{tag}"))
    top = man["layers"][-1]["digest"]
    env = json.loads(sh("crane", "config", f"{ref}:{tag}"))["config"].get("Env", [])

    # privacy check: a new repository on Docker Hub can come up public (30.11, 18:58-19:05)
    tok = json.loads(urllib.request.urlopen(urllib.request.Request(
        "https://hub.docker.com/v2/users/login", data=json.dumps({"username": user, "password": pw}).encode(),
        headers={"Content-Type": "application/json"})).read())["token"]
    info = json.loads(urllib.request.urlopen(urllib.request.Request(
        f"https://hub.docker.com/v2/repositories/{os.environ['DH_NS']}/{REPO}/", headers={"Authorization": f"JWT {tok}"})).read())
    return json.dumps({"image": f"{ref}@{digest}", "top_layer": top, "layers": len(man["layers"]),
                       "env_ckpt": [e for e in env if e.startswith("CHECKPOINTS_DIR")],
                       "private": info.get("is_private")})


@app.function(cpu=1, memory=2048, timeout=600, secrets=[secret])
def karsilastir(a: str, b: str):
    """Compare two tags of our repo: digest, top layer, env."""
    import json
    import subprocess

    user, pw = os.environ["DH_U"], os.environ["DH_P"]
    subprocess.run(["crane", "auth", "login", "index.docker.io", "-u", user, "--password-stdin"],
                   input=pw, text=True, capture_output=True, check=True)
    out = {}
    for t in (a, b):
        r = f"docker.io/{os.environ['DH_NS']}/{REPO}:{t}"
        m = json.loads(subprocess.run(["crane", "manifest", r], capture_output=True, text=True, check=True).stdout)
        c = json.loads(subprocess.run(["crane", "config", r], capture_output=True, text=True, check=True).stdout)
        out[t] = {"digest": subprocess.run(["crane", "digest", r], capture_output=True, text=True).stdout.strip(),
                  "layers": [x["digest"][:19] for x in m["layers"]],
                  "env_ckpt": [e for e in c["config"].get("Env", []) if e.startswith("CHECKPOINTS_DIR")]}
    return json.dumps(out)


@app.local_entrypoint()
def main(src: str = "", tag: str = "", a: str = "", b: str = ""):
    if a and b:
        print(karsilastir.remote(a, b))
    else:
        print(kutula.remote(src, tag))
