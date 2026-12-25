# FRN policy — Nebius × Positronic Physical AI Competition

Code for team **FRN**'s final entry in the Nebius × Positronic Physical AI Competition (stage 2,
`competition.sim_stage_2_v5`):

| | |
|---|---|
| Final entry | run `3edc3402d5a5228e` (Total 0.4837); the same image scored 0.5559 as run `131ec93c085b3cdd` |
| Image | `docker.io/forenlyai/frn-policy@sha256:b35391dfe3ca67e532a8f470b410a49221e6830ebc547d757e67b5aebec1767f` ("v2p") |
| Method write-up | [`WRITEUP.md`](WRITEUP.md) |
| Model B weights | [`ForenlyAI/frn-phail-policy`](https://huggingface.co/ForenlyAI/frn-phail-policy) on Hugging Face (Orbax; the checkpoint packed into v2p after the bf16 cast) |
| Licence | Code: Apache-2.0 ([`LICENSE`](LICENSE), [`NOTICE`](NOTICE)). Weights: Gemma Terms of Use (a Gemma Model Derivative; see the model card) |

The policy is a two-model box inside the standard openpi policy server: a weight-blended π0.5 DROID fine-tune
("B") for every task, Ai2's MolmoBot-Pi0-DROID for MolmoSpaces home tasks (chosen by prompt), and per-model FIFO
locks instead of the server-wide inference lock.

## Layout

| Path | What |
|---|---|
| `policy/ikili/frn_ikili.py` | two-model server: starts a second backend for MolmoBot and routes each call by prompt |
| `policy/ikili/molmobot_ws.py` | MolmoBot-Pi0 websocket backend (runs in the MolmoBot Python overlay) |
| `policy/ikili/frn_ikili_par.py` | "v2p": per-backend FIFO locks instead of the server-wide lock (`FRN_PAR=1`) |
| `policy/ikili/test_frn_ikili_par.py` | CPU-only tests against a copy of the upstream server (`fixtures/`) |
| `training/` | data generation, fine-tuning (openpi JAX + Ai2 loader), weight blending, packaging and image builds (Modal) |
| `build/v2p.sh` | rebuilds v2p from v2 (one layer + entrypoint) with `crane` |
| `simbench/` | analysis scripts used to compare runs and gate regressions |

## Build chain

1. `training/modal_uret.py` — generate drawer open/close and move episodes with MolmoSpaces (`training/frn_move_configs.py`, `training/yama_h5.py`).
2. `training/modal_e8.py` — E9: full fine-tune of `pi05_droid_jointpos` on MolmoBot-Data pick-and-place (config in `training/config_frn.py`, glue in `training/train_frn_jax.py`).
3. `training/modal_e10.py` — E10: same recipe on the weighted mixture (`training/frn_mix.py`).
4. `training/modal_karistir.py` — blend: B = 0.4·base + 0.4·E10 + 0.2·E9.
5. `training/modal_paketle.py` + `training/modal_kutu.py` — cast to bf16 and append onto `positro/pi05-droid`.
6. `training/modal_ikili.py` — add MolmoBot-Pi0-DROID and the router (box v1).
7. `training/modal_ikili_olc.py` (`ince`) — warm-up before the port opens (v2, `sha256:ff607f7b…`).
8. `build/v2p.sh` — v2p (`sha256:b35391df…`).

Scripts read registry credentials from the environment and never print them. The model B weights are public (see
below). Our generated data and images are not public. The base model, MolmoBot-Pi0-DROID and MolmoBot-Data are
available from their owners.
Details and results: [`WRITEUP.md`](WRITEUP.md).

## Reproduce v2p from the published weights

The weights on Hugging Face are the blended model B (`0.4·base + 0.4·E10 + 0.2·E9`, Orbax; the frozen
image encoder is stored in bf16, everything else in fp32). This is the
checkpoint that steps 1–4 produce and that v2p serves after the bf16 cast. To rebuild the image without retraining:

You need a Modal account, `crane`, and a Docker Hub account with a **private** `frn-policy` repository. The Modal steps
are CPU-only, but Modal bills them. Run everything from the repository root:

```bash
export DOCKERHUB_USER=<login> DOCKERHUB_TOKEN_RW=<token>   # add DOCKERHUB_NS=<org> to push to an organisation

# 1. download the checkpoint and put it in the volume the scripts use
hf download ForenlyAI/frn-phail-policy --include "checkpoint/*" --local-dir frn-b
modal volume create kapi-e8
modal volume put kapi-e8 frn-b/checkpoint /ckpt/frn_b

# 2. cast to bf16, write the layer, append it onto positro/pi05-droid
modal run training/modal_paketle.py --src frn_b --tam
modal run training/modal_kutu.py --src frn_b --tag frn-b

# 3. add MolmoBot-Pi0-DROID and the router (v1), then the warm-up layer (v2)
export IKILI_TAG=frn-b
modal run training/modal_ikili.py::kur_main
modal run training/modal_ikili.py::kutula_main --base-tag frn-b --tag ikili-b-mb-v1
modal run training/modal_ikili_olc.py::ince_main

# 4. add the per-backend locks (v2p); BASE is the image digest printed by the previous command
BASE=docker.io/<namespace>/frn-policy@sha256:<digest> DEST=docker.io/<namespace>/frn-policy:v2p bash build/v2p.sh
```

A rebuilt image has the same weights and code but not the same digest, because layer timestamps differ. We evaluated v2p
on `competition.sim_stage_2_v5`; the same image scored 0.5559 and 0.4837 in two runs (run-to-run noise about ±0.04).

**What we checked (25 December 2026, CPU only).** All 38 files download without credentials and match their published
hashes. All 51 arrays (3,353,433,872 parameters) are finite, have the same names and shapes as `pi05_droid_jointpos`, and
cast to bf16 without overflow. The frozen image-encoder arrays we compared equal the base model's exactly. `build/v2p.sh`
was run against a local registry with a stand-in base image.

**Rebuild check (25 December 2026).** We then ran steps 2–4 end to end from the published weights, using separate image
tags. The only change to step 1 was that the checkpoint was downloaded directly on Modal instead of through a local
machine. The rebuilt image has the same configuration and number of layers (53) as the submitted v2p. The router tests
(T1–T4, below) passed in three out of three runs on 8 CPU cores, with a T3 maximum of 129–131 ms against the 150 ms
bound. On one L40S GPU, model B opened its port in 44 s, answered a single client in about 86 ms, and answered 60 of 60
requests from 12 concurrent sessions (p95 988 ms). MolmoBot inference was **not** run on a GPU in this check, and the
rebuilt image was not scored on the competition benchmark.

The weights are a Gemma Model Derivative: use and redistribution follow the Gemma Terms of Use and its Prohibited Use
Policy. MolmoBot-Pi0-DROID is not redistributed; get it from [allenai/MolmoBot-Pi0-DROID](https://huggingface.co/allenai/MolmoBot-Pi0-DROID).

## Tests

```
# needs a Python with positronic 0.4.13 and positronic_model_server installed (e.g. `uv tool install positronic`)
python policy/ikili/test_frn_ikili_par.py --out result.json
```

Result on a 2-vCPU host (20.12.2026): T1 routing/actions identical to v2 PASS, T2 FIFO order PASS, T4 faults under
load PASS; T3 safety, isolation and no-regression checks PASS, but its wall-clock head-of-line threshold failed on one
outlier (v2p B max 182 ms vs. the 150 ms bound; B p95 127 ms vs. 486 ms for v2). The thresholds assume an idle
multi-core machine.
