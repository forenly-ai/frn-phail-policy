# FRN policy — Nebius × Positronic Physical AI Competition

Code for team **FRN**'s final entry in the Nebius × Positronic Physical AI Competition (stage 2,
`competition.sim_stage_2_v5`):

| | |
|---|---|
| Final entry | run `3edc3402d5a5228e` (Total 0.4837); the same image scored 0.5559 as run `131ec93c085b3cdd` |
| Image | `docker.io/forenlyai/frn-policy@sha256:b35391dfe3ca67e532a8f470b410a49221e6830ebc547d757e67b5aebec1767f` ("v2p") |
| Method write-up | [`WRITEUP.md`](WRITEUP.md) |
| Model B weights | [`ForenlyAI/frn-phail-policy`](https://huggingface.co/ForenlyAI/frn-phail-policy) on Hugging Face (fp32 Orbax, the exact checkpoint packed into v2p) |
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

The weights on Hugging Face are the blended model B (`0.4·base + 0.4·E10 + 0.2·E9`, fp32 Orbax). This is the
checkpoint that steps 1–4 produce and that v2p serves after the bf16 cast. To rebuild the image without retraining:

1. Download the checkpoint:
   `hf download ForenlyAI/frn-phail-policy --include "checkpoint/*" --local-dir frn-b`
2. Put it in the Modal volume the scripts use (`kapi-e8`, or change `VOL` in `training/modal_e8.py`):
   `modal volume put kapi-e8 frn-b/checkpoint ckpt/frn_b`
3. Cast it to bf16 and pack it as a layer:
   `modal run training/modal_paketle.py --src frn_b --tam`
4. Run build-chain steps 5–8:
   - `training/modal_kutu.py` appends the layer onto `positro/pi05-droid`.
   - `training/modal_ikili.py` adds MolmoBot-Pi0-DROID and the router.
   - `training/modal_ikili_olc.py` adds the warm-up.
   - `build/v2p.sh` adds the per-backend locks.
5. Evaluate the image with `positronic eval run` on `competition.sim_stage_2_v5`. Run-to-run noise on the platform was
   about ±0.04 Total; the same v2p image scored 0.5559 and 0.4837 in two runs.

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
