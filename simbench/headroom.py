"""Score headroom from two official runs, with the official per-episode scoring (no sim, no network).

Usage: python headroom.py <episodes.csv> <failures.csv> <runA dir> <out.json> [--names A,B]

Episode score = 1 on success, else mean_subtask_score (RoboLab partial credit; MolmoSpaces is binary).
Overall = mean over all episodes of the 4 sets (each episode weighs 1/N; matches the official total).
Scenarios:
  oracle           per-episode max(A, B): the run-to-run spread, NOT a reachable policy
  set_pick         per-set best run
  mslab_recovered  A with MS-lab episodes at B's score (A's routing kept)
  rl_one_more      A + one more completed subtask in each RoboLab both-zero episode that grabbed an object
  convert_k        A + k both-zero MolmoSpaces episodes that got furthest (held/touched) turned into successes
"""

import csv
import json
import sys
from pathlib import Path

import pyarrow.parquet as pq


def subtasks(ep: Path) -> int | None:
    """Number of subtasks of a RoboLab episode: the subtask row is [time, s1..sn]."""
    p = ep / "subtask.parquet"
    if not p.is_file():
        return None
    v = pq.read_table(p, columns=["value"]).column("value").to_pylist()
    return len(v[-1]) - 1 if v and isinstance(v[-1], list) else None


def main() -> int:
    args = [a for a in sys.argv[1:] if not a.startswith("--names")]
    names = next((a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith("--names=")), "A,B").split(",")
    a, b = names
    rows = list(csv.DictReader(open(args[0])))
    fails = {(r["set"], r["task"]): r for r in csv.DictReader(open(args[1]))}
    run = Path(args[2])
    n = len(rows)
    sa = {(r["set"], r["task"]): float(r[f"{a}_score"]) for r in rows}
    sb = {(r["set"], r["task"]): float(r[f"{b}_score"]) for r in rows}
    total = lambda d: round(sum(d.values()) / n, 4)  # noqa: E731
    sets = sorted({k[0] for k in sa})
    per_set = {s: {a: sum(v for k, v in sa.items() if k[0] == s), b: sum(v for k, v in sb.items() if k[0] == s)}
               for s in sets}
    out = {"episodes": n, a: total(sa), b: total(sb),
           "oracle": total({k: max(sa[k], sb[k]) for k in sa}),
           "set_pick": round(sum(max(v.values()) for v in per_set.values()) / n, 4),
           "mslab_recovered": total({k: (sb[k] if k[0] == "molmo.lab_v5" else sa[k]) for k in sa})}
    # RoboLab: one more subtask in each both-zero episode that grabbed an object
    eps = {}
    for st in run.glob("robolab.*/attempts/*/episodes/*/*/static.json"):
        j = json.loads(st.read_text())
        eps[(st.parts[len(run.parts)], j.get("eval.task_id") or j.get("eval.task") or "")] = st.parent
    gain, used = 0.0, 0
    for k, f in fails.items():
        if k[0].startswith("robolab") and "grabbed" in f[f"{a}_stage"] and k in eps:
            m = subtasks(eps[k])
            if m:
                gain += 1 / m
                used += 1
    out["rl_one_more"] = {"episodes": used, "score": round(total(sa) + gain / n, 4)}
    near = [k for k, f in fails.items() if k[0].startswith("molmo") and f[f"{a}_stage"][0] in "123"]
    out["ms_near_misses"] = len(near)
    out["convert_k"] = {k: round(total(sa) + k / n, 4) for k in (1, 5, 10, len(near))}
    out["one_ms_episode"] = round(1 / n, 4)
    Path(args[3]).write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
