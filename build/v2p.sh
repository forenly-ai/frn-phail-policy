#!/usr/bin/env bash
# Rebuild the final-entry image "v2p" from the "v2" image: one added file and a new entrypoint.
#
#   v2   docker.io/forenlyai/frn-policy@sha256:ff607f7b01416847b7840eef7260535878602635ca47f272d0554f3f00c7018e
#   v2p  docker.io/forenlyai/frn-policy@sha256:b35391dfe3ca67e532a8f470b410a49221e6830ebc547d757e67b5aebec1767f
#        = v2 + layer {/frn/frn_ikili_par.py} + ENTRYPOINT below + ENV FRN_PAR=1
#        (submitted as stage-2 runs 131ec93c085b3cdd and 3edc3402d5a5228e; the latter is the final entry)
#
# The images are private (they hold fine-tuned weights); to rebuild from scratch, follow the chain in
# README.md (training -> blend -> box -> two-model box v1 -> v2) and pass your own v2 as BASE.
# Needs: crane (go-containerregistry), registry login for BASE and DEST.
# Usage: BASE=<registry/repo@sha256:...> DEST=<registry/repo:tag> bash build/v2p.sh
set -euo pipefail
: "${BASE:?set BASE to the v2 image (by digest)}"
: "${DEST:?set DEST to the target tag}"
here="$(cd "$(dirname "$0")/.." && pwd)"
work="$(mktemp -d)"; trap 'rm -rf "$work"' EXIT
mkdir -p "$work/frn"
# The in-image file differs from policy/ikili/frn_ikili_par.py only in its docstring (see the file header).
cp "$here/policy/ikili/frn_ikili_par.py" "$work/frn/frn_ikili_par.py"
tar -C "$work" --owner=0 --group=0 -czf "$work/layer.tgz" frn
crane append -b "$BASE" -f "$work/layer.tgz" -t "$DEST.tmp"
# crane reads --entrypoint as CSV: the field with quotes is quoted and its quotes are doubled.
crane mutate "$DEST.tmp" -t "$DEST" \
  --env FRN_PAR=1 \
  --entrypoint '/bin/sh,-c,"exec /positronic/.venv/bin/python /frn/frn_ikili_par.py droid_jointpos --model.checkpoints_dir=""$CHECKPOINTS_DIR"" ""$@""",--'
crane digest "$DEST"
