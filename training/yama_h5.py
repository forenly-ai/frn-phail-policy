"""FRN · E10: write obs/sensor_data/<camera> into our generated h5 files (runs in the MolmoBot venv on Modal).

name as uint8 bytes. MolmoSpaces v0.2.9 generation leaves sensor_data empty, so training stopped with
KeyError 'wrist_camera_zed_mini'. This copies Ai2's exact format (taken from a reference file).

Usage: python yama_h5.py <ai2_ref.h5> <dir> [<dir> ...]   (each dir holds house_*/trajectories_*.h5)
"""

import json
import pathlib
import sys

import h5py
import numpy as np

CAMS = ["droid_shoulder_light_randomization", "randomized_gopro_analogue_1", "randomized_zed2_analogue_1",
        "randomized_zed2_analogue_2", "wrist_camera_zed_mini", "wrist_camera_zed_mini_depth"]


def main():
    # --idx-koru: keep an existing valid_trajectory_index.json (E12, 02.12: the HF copy of our uret h5 files
    # lacks the E10 patch; their index is the one E11 trained on, so it stays)
    koru = "--idx-koru" in sys.argv
    args = [a for a in sys.argv[1:] if a != "--idx-koru"]
    ref, dirs = args[0], args[1:]
    with h5py.File(ref, "r") as f:
        r = f["traj_0"]["obs"]["sensor_data"]["wrist_camera_zed_mini"]
        raw = bytes(r[()])
        print("AI2_REF", r.shape, r.dtype, raw, flush=True)
    width = r.shape[0]
    pad = raw[len(raw.rstrip(b"\x00")):][:1] or b"\x00"
    n, bad = 0, []
    for d in dirs:
        eksik = 0
        for h5 in sorted(pathlib.Path(d).glob("house_*/*.h5")):
            batch = h5.stem.replace("trajectories_", "")
            with h5py.File(h5, "a") as f:
                for t in [k for k in f.keys() if k.startswith("traj_")]:
                    sd = f[t]["obs"].require_group("sensor_data")
                    i = int(t.split("_")[1])
                    for cam in CAMS:
                        name = f"episode_{i:08d}_{cam}_{batch}.mp4"
                        if cam in sd or not (h5.parent / name).is_file():
                            continue
                        b = name.encode()
                        b = b + pad * max(0, width - len(b))
                        sd.create_dataset(cam, data=np.frombuffer(b, dtype=np.uint8))
                        n += 1
                    if "wrist_camera_zed_mini" not in sd:
                        eksik += 1
        if eksik:  # a cut run (killed shard) left trajectories without videos: keep the folder out of training
            bad.append(d)
            print("EKSIK", d, eksik, flush=True)
        idx = pathlib.Path(d) / "valid_trajectory_index.json"
        if idx.is_file() and not koru:  # built before the patch: rebuild
            idx.rename(idx.with_suffix(".eski"))
    print("YAMA", n, flush=True)
    print("KOTU " + json.dumps(bad), flush=True)


if __name__ == "__main__":
    main()
