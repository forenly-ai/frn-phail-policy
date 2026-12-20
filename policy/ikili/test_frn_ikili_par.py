"""Free concurrency test of the v2p latency variant: no GPU, no models, no network.

Runs the REAL session loop of the official policy image's server (positronic.offboard.server.PolicyServer
@ fcec6e5, fixtures/offboard_server_fcec6e5.py) with stub backend clients that sleep, once with v2 (server-wide
lock) and once with v2p (lock off, one FIFO lock per backend client).

Run (needs the positronic tool Python, which has positronic 0.4.13 + positronic_model_server):
  python policy/ikili/test_frn_ikili_par.py [--out result.json]

Checks (PASS/FAIL each; exit 0 only if all pass):
  T1 routing and action output of v2p are identical to v2 (same subprocess, same actions, same transform)
  T2 FifoLock admits waiters in arrival order
  T3 12 concurrent sessions, three B/MolmoBot mixes, sustained back-to-back queues: per-model calls never overlap
     (thread safety), every session gets its own answers in its own order (isolation), no errors, no 15 s misses;
     v2p B latency no longer includes MolmoBot service time; B-only traffic is not slower than v2
  T4 faults inside 12-session mixed load (v2p): a model exception, a backend deadline (TimeoutError + reconnect),
     a session cancelled mid-inference, a wrong session id. Each affects only its own session/call; the lock is
     released; later calls succeed
Limits: stub service times, one process, no GPU contention, no wire/codec cost. GPU behaviour is not covered.
"""

import argparse
import asyncio
import importlib.util
import json
import statistics
import sys
import threading
import time
import types
from functools import partial
from pathlib import Path

HERE = Path(__file__).resolve().parent
MB_S, B_S = 0.060, 0.020  # stub service seconds per call (ratio ~3:1, as measured 03.12: MolmoBot 1.33 s vs B 0.51 s)
CALLS = 10
DEADLINE_S = 15.0
TIMEOUT_S = 0.15  # stub backend deadline (infer_timeout) for T4

# ---------------------------------------------------------------- stubs: openpi vendor, backend clients


class _Client:
    """Stands in for DeadlineWebsocketClientPolicy: synchronous, NOT thread-safe, closes itself on a deadline."""

    def __init__(self, name, secs):
        self.name, self.secs = name, secs
        self.active = self.max_active = self.calls = 0
        self.open = True
        self._g = threading.Lock()

    def infer(self, obs):
        with self._g:
            self.active += 1
            self.max_active = max(self.max_active, self.active)
            self.calls += 1
        try:
            fault = obs.get("fault")
            if fault == "raise":
                raise RuntimeError("stub model failure")
            if fault == "hang":
                time.sleep(TIMEOUT_S)
                self.open = False  # the real client closes the socket: a late result would answer the next call
                raise TimeoutError(f"no inference result within infer_timeout={TIMEOUT_S}s")
            time.sleep(obs.get("secs", self.secs))
            return {"actions": [[self.name, obs["sid"], obs["seq"]]]}
        finally:
            with self._g:
                self.active -= 1


class _Sub:
    def __init__(self, name, secs):
        self.name, self.secs, self.reconnects = name, secs, 0
        self._client = _Client(name, secs)

    @property
    def client(self):
        if not self._client.open:  # OpenpiSubprocess.client: a closed connection gets a new one
            old = self._client
            self._client = _Client(self.name, self.secs)
            self._client.max_active, self._client.calls = old.max_active, old.calls
            self.reconnects += 1
        return self._client

    def start(self):
        pass

    def stop(self):
        pass


def _install_stubs():
    import positronic.vendors  # real, empty package

    spec = importlib.util.spec_from_file_location("positronic.offboard.server", HERE / "fixtures/offboard_server_fcec6e5.py")
    offboard = importlib.util.module_from_spec(spec)
    sys.modules["positronic.offboard.server"] = offboard
    spec.loader.exec_module(offboard)
    import positronic.offboard

    positronic.offboard.server = offboard

    openpi = types.ModuleType("positronic.vendors.openpi")
    openpi.PROMPT, openpi.ACTIONS = "prompt", "actions"
    srv = types.ModuleType("positronic.vendors.openpi.server")
    srv.ACTION = "action"

    class OpenpiSubprocess:
        start = _Sub.start

    class OpenpiModel:
        def __init__(self):
            self._subproc, self._transform_actions = _Sub("B", B_S), None

    srv.OpenpiSubprocess, srv.OpenpiModel = OpenpiSubprocess, OpenpiModel
    openpi.server = srv
    positronic.vendors.openpi = openpi
    sys.modules.update({"positronic.vendors.openpi": openpi, "positronic.vendors.openpi.server": srv})
    sys.path.insert(0, str(HERE))
    return offboard, srv


# ---------------------------------------------------------------- fake wire connection (one session)


class _Conn:
    """A client that sends one observation, waits for its answer, then sends the next (max_in_flight 1)."""

    def __init__(self, proto, wire, sid, obs_list, bad_sid_at=None):
        self.proto, self.wire, self.sid = proto, wire, sid
        self.obs_list, self.bad_sid_at = obs_list, bad_sid_at
        self.i, self.sent_at, self.lat, self.answers = 0, None, [], []
        self._answered = asyncio.Event()
        self._answered.set()
        self.peer = sid

    async def receive(self):
        await self._answered.wait()
        self._answered.clear()
        if self.i >= len(self.obs_list):
            return self.proto.serialise({"session_id": self.sid, "end_session": True})
        obs = self.obs_list[self.i]
        sid = "someone-else" if self.i == self.bad_sid_at else self.sid
        self.i += 1
        self.sent_at = time.perf_counter()
        return self.proto.serialise({"session_id": sid, "observation": obs})

    async def send(self, message):
        self.lat.append(time.perf_counter() - self.sent_at)
        self.answers.append(self.proto.deserialise(message))
        self._answered.set()


def _server_obj(offboard):
    s = offboard.PolicyServer.__new__(offboard.PolicyServer)
    s._last_activity = time.monotonic()
    s._infer_lock = asyncio.Lock()  # what __init__ does; v2p's class property drops it
    return s


MB_PROMPT, B_PROMPT = "pick up the bowl.", "Put the banana in the basket"


def _obs(sid, seq, prompt, **kw):
    return {"prompt": prompt, "sid": sid, "seq": seq, **kw}


async def _run_sessions(offboard, model, plan, cancel=None):
    """plan: list of (sid, prompt, obs_list, bad_sid_at). Returns {sid: conn}, {sid: outcome}."""
    server = _server_obj(offboard)
    conns, tasks = {}, {}
    for sid, prompt, obs_list, bad in plan:
        conn = _Conn(_proto, None, sid, obs_list, bad)
        conns[sid] = conn
        tasks[sid] = asyncio.create_task(server._answer_observations(conn, partial(model, session_id=sid), sid))
    if cancel:
        sid, after = cancel
        await asyncio.sleep(after)
        tasks[sid].cancel()
    done = await asyncio.wait_for(asyncio.gather(*tasks.values(), return_exceptions=True), timeout=60)
    return conns, {sid: (type(r).__name__ if isinstance(r, BaseException) else "ok") for sid, r in zip(tasks, done)}


def _pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(q * (len(xs) - 1))))] if xs else float("nan")


def _stats(xs):
    return {"n": len(xs), "p50_ms": round(_pct(xs, .5) * 1e3, 1), "p95_ms": round(_pct(xs, .95) * 1e3, 1),
            "p99_ms": round(_pct(xs, .99) * 1e3, 1), "max_ms": round(max(xs) * 1e3, 1) if xs else None}


# ---------------------------------------------------------------- tests


def t1_identical(srv, v2_call, par, frn_ikili):
    import numpy as np

    rng = np.random.default_rng(0)
    model = srv.OpenpiModel()
    model._transform_actions = lambda a: [[x if isinstance(x, str) else x * 2 for x in row] for row in a]
    prompts = [MB_PROMPT, "close the drawer.", "open the cabinet.", "pick up the mug and place it on the table.",
               "Pick up the apple and place it next to the plate", B_PROMPT, "Close the top drawer",
               "Take the banana and put it on the table", "pick up the bowl", "", None]
    ok, rows = True, []
    for i, p in enumerate(prompts * 3):
        o = _obs("t1", int(rng.integers(1000)), p, secs=0)
        a, b = v2_call(model, dict(o), session_id="x"), par._call(model, dict(o), session_id="x")
        r2 = frn_ikili._mb["sub"] if (frn_ikili._mb["sub"] is not None and frn_ikili.is_home_prompt(p)) else model._subproc
        same = a == b and par.route(model, o) is r2
        ok &= same
        if i < len(prompts):
            rows.append({"prompt": p, "model": a[0]["action"][0], "same": same})
    return ok, {"cases": len(prompts) * 3, "routes": rows}


def t2_fifo(par):
    lock, order, arrived = par.FifoLock(), [], []

    def worker(i):
        arrived.append(i)
        with lock:
            order.append(i)
            time.sleep(0.004)

    with lock:  # hold, so every waiter queues
        ths = []
        for i in range(20):
            t = threading.Thread(target=worker, args=(i,))
            t.start()
            ths.append(t)
            time.sleep(0.003)
    [t.join() for t in ths]
    return order == arrived, {"arrival": arrived, "service": order}


async def t3_mix(offboard, model, mb_sessions, b_sessions):
    plan = []
    for k in range(mb_sessions):
        sid = f"mb{k}"
        plan.append((sid, MB_PROMPT, [_obs(sid, i, MB_PROMPT) for i in range(CALLS)], None))
    for k in range(b_sessions):
        sid = f"b{k}"
        plan.append((sid, B_PROMPT, [_obs(sid, i, B_PROMPT) for i in range(CALLS)], None))
    t = time.perf_counter()
    conns, outcomes = await _run_sessions(offboard, model, plan)
    wall = time.perf_counter() - t
    lat = {"MolmoBot": [], "B": []}
    isolated, errors = True, 0
    for sid, prompt, obs_list, _ in plan:
        c = conns[sid]
        lat["MolmoBot" if prompt == MB_PROMPT else "B"].extend(c.lat)
        for i, ans in enumerate(c.answers):
            if "error" in ans:
                errors += 1
                continue
            got = ans["result"][0]["action"]
            isolated &= got[1] == sid and got[2] == i
        isolated &= len(c.answers) == CALLS
    return {"wall_s": round(wall, 2), "errors": errors, "isolated": isolated,
            "outcomes_ok": all(v == "ok" for v in outcomes.values()),
            "deadline_misses": sum(x > DEADLINE_S for v in lat.values() for x in v),
            "throughput_calls_s": round(sum(len(v) for v in lat.values()) / wall, 1),
            **{m: _stats(v) for m, v in lat.items() if v}}


async def t4_faults(offboard, model):
    plan = []
    for k in range(6):
        sid = f"mb{k}"
        plan.append((sid, MB_PROMPT, [_obs(sid, i, MB_PROMPT) for i in range(CALLS)], None))
    for k in range(6):
        sid = f"b{k}"
        obs = [_obs(sid, i, B_PROMPT) for i in range(CALLS)]
        if k == 0:
            obs[2]["fault"] = "raise"
        if k == 1:
            obs[3]["fault"] = "hang"
        plan.append((sid, B_PROMPT, obs, 4 if k == 2 else None))
    b_reconnects0 = model._subproc.reconnects
    conns, outcomes = await _run_sessions(offboard, model, plan, cancel=("mb5", MB_S * 2.5))
    errs = {sid: [i for i, a in enumerate(c.answers) if "error" in a] for sid, c in conns.items()}
    checks = {
        "exception: b0 call 2 is an ERROR answer, b0 finishes all calls": errs["b0"] == [2] and len(conns["b0"].answers) == CALLS and outcomes["b0"] == "ok",
        "deadline: b1 call 3 is an ERROR answer, client reconnected once, later calls ok": errs["b1"] == [3] and model._subproc.reconnects - b_reconnects0 == 1 and len(conns["b1"].answers) == CALLS,
        "wrong session id: only b2 ends (ValueError) after 4 answers": outcomes["b2"] == "ValueError" and len(conns["b2"].answers) == 4,
        "cancel: mb5 ends CancelledError, its running call finished (MolmoBot idle after)": outcomes["mb5"] == "CancelledError" and frn_ikili_mb_client().active == 0,
        "others unaffected: 8 sessions ok, no errors, all answers": all(outcomes[s] == "ok" and not errs[s] and len(conns[s].answers) == CALLS for s in ["mb0", "mb1", "mb2", "mb3", "mb4", "b3", "b4", "b5"]),
        "thread safety: per-model calls never overlapped": frn_ikili_mb_client().max_active == 1 and model._subproc.client.max_active == 1,
    }
    after = await t3_mix(offboard, model, 6, 6)  # the server still works after the faults
    checks["recovery: a clean 12-session run right after is error-free"] = after["errors"] == 0 and after["isolated"]
    return all(checks.values()), {"checks": checks, "errors_by_session": {k: v for k, v in errs.items() if v}, "outcomes": outcomes}


def frn_ikili_mb_client():
    import frn_ikili

    return frn_ikili._mb["sub"].client


_proto = None


def main() -> int:
    global _proto
    ap = argparse.ArgumentParser()
    ap.add_argument("--out")
    args = ap.parse_args()
    offboard, srv = _install_stubs()
    from positronic.offboard import protocol as proto

    _proto = proto
    import frn_ikili

    v2_call = srv.OpenpiModel.__call__
    import frn_ikili_par as par

    frn_ikili._mb["sub"] = _Sub("MolmoBot", MB_S)
    report, ok = {"stub_service_s": {"MolmoBot": MB_S, "B": B_S}, "calls_per_session": CALLS}, True

    def check(name, passed, detail):
        nonlocal ok
        ok &= bool(passed)
        report[name] = {"pass": bool(passed), **detail}
        print(f"{name}: {'PASS' if passed else 'FAIL'}")

    passed, d = t1_identical(srv, v2_call, par, frn_ikili)
    check("T1 identical routing and actions", passed, d)
    passed, d = t2_fifo(par)
    check("T2 FIFO lock order", passed, d)

    mixes = {"6MB+6B": (6, 6), "2MB+10B": (2, 10), "0MB+12B": (0, 12)}
    t3 = {}
    for variant in ("v2", "v2p"):
        par.install(parallel=variant == "v2p")
        srv.OpenpiModel.__call__ = par._call if variant == "v2p" else v2_call
        for name, (m, b) in mixes.items():
            frn_ikili._mb["sub"]._client.max_active = 0
            model = srv.OpenpiModel()
            r = asyncio.run(t3_mix(offboard, model, m, b))
            r["max_concurrent"] = {"B": model._subproc.client.max_active, "MolmoBot": frn_ikili._mb["sub"].client.max_active}
            t3[f"{variant} {name}"] = r
            print(f"  {variant:3} {name:8} wall {r['wall_s']:5.2f} s  B p50/p95/max {r['B']['p50_ms']}/{r['B']['p95_ms']}/{r['B']['max_ms']} ms"
                  + (f"  MB p95 {r['MolmoBot']['p95_ms']} ms" if "MolmoBot" in r else ""))
    base = all(r["errors"] == 0 and r["isolated"] and r["outcomes_ok"] and r["deadline_misses"] == 0
               and r["max_concurrent"]["B"] <= 1 and r["max_concurrent"]["MolmoBot"] <= 1 for r in t3.values())
    hol = t3["v2p 6MB+6B"]["B"]["max_ms"] < (6 * B_S + 0.5 * MB_S) * 1e3 < t3["v2 6MB+6B"]["B"]["p95_ms"]
    hol2 = t3["v2p 2MB+10B"]["B"]["p95_ms"] < t3["v2 2MB+10B"]["B"]["p95_ms"]
    no_regress = t3["v2p 0MB+12B"]["B"]["p95_ms"] <= 1.25 * t3["v2 0MB+12B"]["B"]["p95_ms"] + 5
    mb_ok = t3["v2p 6MB+6B"]["MolmoBot"]["p95_ms"] <= 1.1 * t3["v2 6MB+6B"]["MolmoBot"]["p95_ms"] + 5
    check("T3 12-session mixed load", base and hol and hol2 and no_regress and mb_ok,
          {"safety_isolation_errors_ok": base, "v2p_B_free_of_MolmoBot_wait": hol and hol2,
           "B_only_not_slower": no_regress, "MolmoBot_not_slower": mb_ok, "runs": t3})

    par.install(parallel=True)
    srv.OpenpiModel.__call__ = par._call
    frn_ikili._mb["sub"] = _Sub("MolmoBot", MB_S)
    passed, d = asyncio.run(t4_faults(offboard, srv.OpenpiModel()))
    for k, v in d["checks"].items():
        print(f"  {'ok ' if v else 'BAD'} {k}")
    check("T4 faults under load", passed, d)

    print("ALL PASS" if ok else "FAILED")
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=1, default=str))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
