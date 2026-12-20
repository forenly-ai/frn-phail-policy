"""FRN two-model policy server (port 8000): B for every task, MolmoBot-Pi0-DROID for MolmoSpaces home tasks.

Byte-identical to /frn/frn_ikili.py in the submitted images v2 and v2p, except this line (an internal note was removed).

Drop-in for `python -m positronic.vendors.openpi.server droid_jointpos ...`: the same deployment, codec and wire.
Two patches only:
  1. When the B openpi subprocess starts (port 8001), a second one starts for MolmoBot (port 8002), served by
     molmobot_ws.py in the image's openpi Python with the overlay /frn/mb/site first on PYTHONPATH
     (torch cu128 with sm_120, patched transformers, openpi@54cbaee, molmobot_pi0).
  2. Each inference picks the subprocess by prompt. The MolmoSpaces home prompts use the MolmoSpaces templates;
     checked against all 209 competition prompts (02.12): 50/50 home prompts match, 0 of the 159 others do.
"""

import logging
import os
import re
import sys

from positronic.vendors import openpi
from positronic.vendors.openpi import server as _server

log = logging.getLogger("frn_ikili")

MB_DIR = os.environ.get("FRN_MB_DIR", "/frn/mb/ckpt")
MB_SITE = os.environ.get("FRN_MB_SITE", "/frn/mb/site")
MB_PY = os.environ.get("FRN_MB_PYTHON", "/.venv/bin/python")
MB_ADAPTER = os.environ.get("FRN_MB_ADAPTER", "/frn/molmobot_ws.py")
MB_PORT = int(os.environ.get("FRN_MB_PORT", "8002"))

HOME_PROMPT = re.compile(
    r"^(pick up the [^.]+\.|pick up the .+ and place it on the [^.]+\.|open the [^.]+\.|close the [^.]+\.)$"
    r"|^Pick up the .+ and place it (next to|in or on) the .+[^.]$"
)


def is_home_prompt(prompt) -> bool:
    return isinstance(prompt, str) and HOME_PROMPT.match(prompt.strip()) is not None


_mb = {"sub": None}
_seen: set[str] = set()
_orig_start = _server.OpenpiSubprocess.start


def _mb_command(self) -> list[str]:
    pythonpath = ":".join([MB_SITE, os.environ.get("PYTHONPATH", "")])
    return ["/usr/bin/env", f"PYTHONPATH={pythonpath}", "JAX_PLATFORMS=cpu", "JAX_ENABLE_X64=0",
            MB_PY, MB_ADAPTER, "--port", str(MB_PORT), "--dir", MB_DIR]


def _start(self):
    _orig_start(self)
    if _mb["sub"] is None and os.path.isdir(MB_DIR):
        mb = _server.OpenpiSubprocess(checkpoint_dir=MB_DIR, config_name="molmobot_pi0_droid",
                                      infer_timeout=self.infer_timeout, ws_port=MB_PORT)
        mb._build_command = _mb_command.__get__(mb)
        _mb["sub"] = mb
        log.info("frn_ikili: starting MolmoBot subprocess on port %d", MB_PORT)
        print(f"frn_ikili: starting MolmoBot on {MB_PORT}", flush=True)
        mb.start()
        # first inference outside any rig deadline
        warm = openpi.warm_observation()
        warm[openpi.PROMPT] = "pick up the bowl."
        mb.client.infer(warm)
        print("frn_ikili: MolmoBot warm", flush=True)


def _call(self, obs, *, session_id: str):
    prompt = obs.get(openpi.PROMPT) if hasattr(obs, "get") else None
    use_mb = _mb["sub"] is not None and is_home_prompt(prompt)
    if prompt not in _seen:
        _seen.add(prompt)
        print(f"frn_ikili: route {'MolmoBot' if use_mb else 'B'} <- {prompt!r}", flush=True)
    sub = _mb["sub"] if use_mb else self._subproc
    response = sub.client.infer(obs)
    actions = response[openpi.ACTIONS]
    if self._transform_actions is not None:
        actions = self._transform_actions(actions)
    return [{_server.ACTION: a} for a in actions]


def _stop(self):
    self._subproc.stop()
    if _mb["sub"] is not None:
        _mb["sub"].stop()
        _mb["sub"] = None


_server.OpenpiSubprocess.start = _start
_server.OpenpiModel.__call__ = _call
_server.OpenpiModel.close = _stop

if __name__ == "__main__":
    sys.argv = ["positronic.vendors.openpi.server", *sys.argv[1:]]
    _server.init_logging()
    _server.ensure_paligemma_tokenizer()
    with _server.pos3.mirror():
        _server.cfn.cli(_server.COMMANDS)
