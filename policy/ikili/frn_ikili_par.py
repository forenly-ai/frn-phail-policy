"""FRN two-model policy server, latency variant "v2p": same weights, same routing as frn_ikili.py (v2).

Built 04.12.2026 as frn-policy:ikili-b-mb-v2p @sha256:b35391dfe3ca67e532a8f470b410a49221e6830ebc547d757e67b5aebec1767f
= v2 (@sha256:ff607f7b…) + this file at /frn/frn_ikili_par.py + FRN_PAR=1 entrypoint. Submitted as stage-2 runs
131ec93c085b3cdd and 3edc3402d5a5228e (final entry). The code below is byte-identical to the file in that image;
only this docstring paragraph differs.

Why (evidence, corrected 04.12): the openpi vendor server is positronic.offboard.server.PolicyServer
(positronic 0.4.12 @ fcec6e5; the official policy.log line "(server.py:211) Connected to ..." is that class).
It serializes EVERY session's inference behind one server-wide `asyncio.Lock` (`self._infer_lock`, held from
before the worker thread starts until the result returns; its wait is reported as TIMING_QUEUED). The lock exists
because "sessions may share one backend client, which concurrent calls would corrupt". In v2 the two models
have two separate backend clients, so a B call (MolmoSpaces Lab, RoboLab) waits for a running MolmoBot call
(MolmoSpaces Standard) only because of that one lock. Under the official wall-time charge the wait is episode time.
_(Historical 04.12 draft: it blamed `ThreadPoolExecutor(max_workers=1)` in positronic_model_server/server.py.
That executor belongs to ModelServer, which the openpi vendor does not use, so widening it changed nothing.)_

What changes (on top of frn_ikili.py, nothing else):
  1. PolicyServer's server-wide lock becomes a no-op (class-level property; FRN_PAR=0 keeps the original lock,
     so the same image can be measured both ways).
  2. Each backend client gets its own FIFO lock inside the model call, so calls to ONE model stay serial and in
     arrival order (its websocket client is synchronous and not thread-safe, and reconnects under the same lock),
     while a B call no longer waits for a MolmoBot call.
Unchanged: checkpoints, routing regex and decision (frn_ikili.is_home_prompt), action transform, codec (server codec
`ordered=False`, stateless), wire, port, session protocol, per-call deadline (infer_timeout).
Not solved here: both models still share one GPU, so their kernels time-slice. Unmeasured until a paid test.
"""

import os
import sys
import threading
from collections import deque

import frn_ikili  # noqa: F401  applies v2's patches (second subprocess, routing, close)
from positronic.offboard import server as _offboard
from positronic.vendors.openpi import server as _server

PARALLEL = os.environ.get("FRN_PAR", "1") != "0"


class FifoLock:
    """A thread lock that admits waiters in arrival order (threading.Lock gives no order, so a session could starve)."""

    def __init__(self) -> None:
        self._cond = threading.Condition()
        self._queue: deque[object] = deque()

    def __enter__(self):
        me = object()
        with self._cond:
            self._queue.append(me)
            while self._queue[0] is not me:
                self._cond.wait()
        return self

    def __exit__(self, *exc) -> None:
        with self._cond:
            self._queue.popleft()
            self._cond.notify_all()


class _NoLock:
    """Stands in for PolicyServer's server-wide asyncio.Lock: the per-model FifoLock does the serializing."""

    async def acquire(self) -> bool:
        return True

    def release(self) -> None:
        pass

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc) -> None:
        pass


_NO_LOCK = _NoLock()
_locks: dict[int, FifoLock] = {}
_locks_guard = threading.Lock()


def lock_for(sub) -> FifoLock:
    with _locks_guard:
        return _locks.setdefault(id(sub), FifoLock())


def route(model, obs):
    """The subprocess v2 picks for this observation; the decision is frn_ikili's, unchanged."""
    prompt = obs.get(frn_ikili.openpi.PROMPT) if hasattr(obs, "get") else None
    use_mb = frn_ikili._mb["sub"] is not None and frn_ikili.is_home_prompt(prompt)
    with _locks_guard:
        first = prompt not in frn_ikili._seen
        frn_ikili._seen.add(prompt)
    if first:
        print(f"frn_ikili: route {'MolmoBot' if use_mb else 'B'} <- {prompt!r}", flush=True)
    return frn_ikili._mb["sub"] if use_mb else model._subproc


def _call(self, obs, *, session_id: str):
    sub = route(self, obs)
    with lock_for(sub):
        response = sub.client.infer(obs)  # `client` may reconnect after a deadline failure: keep it under the lock
    actions = response[frn_ikili.openpi.ACTIONS]
    if self._transform_actions is not None:
        actions = self._transform_actions(actions)
    return [{_server.ACTION: a} for a in actions]


def install(parallel: bool = PARALLEL) -> None:
    _server.OpenpiModel.__call__ = _call
    if parallel:
        # A data descriptor on the class: PolicyServer.__init__'s `self._infer_lock = asyncio.Lock()` is dropped.
        _offboard.PolicyServer._infer_lock = property(lambda self: _NO_LOCK, lambda self, value: None)
    elif isinstance(getattr(_offboard.PolicyServer, "_infer_lock", None), property):
        del _offboard.PolicyServer._infer_lock
    print(f"frn_ikili_par: server-wide lock {'off' if parallel else 'on'}, one FIFO lock per subprocess", flush=True)


install()

if __name__ == "__main__":
    sys.argv = ["positronic.vendors.openpi.server", *sys.argv[1:]]
    _server.init_logging()
    _server.ensure_paligemma_tokenizer()
    with _server.pos3.mirror():
        _server.cfn.cli(_server.COMMANDS)
