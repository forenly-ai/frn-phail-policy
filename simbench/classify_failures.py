"""Classify the episodes that score 0 in both official runs by how far the robot got (no sim, no network).

Usage: python classify_failures.py <runA dir> <runB dir> <episodes.csv from compare_runs.py> <out dir> [--names A,B]

Reads each episode's own metric parquets (the provider's labeler signals, not our guesses):
  MolmoSpaces Standard  task_metrics.robot_contact / strict_v1.lift_m / strict_v1.held_steps / reward
  MolmoSpaces Lab       task_metrics.held / placed / released / at_rest
  RoboLab               gt_state.objects.*.gripper_contact, gt_state.progress.* milestones, subtask
Stage reached = the furthest signal that was ever true (max over the episode). Writes failures.csv and
failures.md (counts per set x stage for each run, and the stage pair A/B).
"""

import csv
import json
import sys
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq

LIFT_M = 0.01  # a lift below 1 cm counts as no lift


def _max(path: Path) -> float | None:
    """The largest scalar value of one signal parquet, or None when it is absent or not scalar."""
    if not path.is_file():
        return None
    col = pq.read_table(path, columns=["value"]).column("value").to_pylist()
    vals = [float(v) for v in col if isinstance(v, (bool, int, float))]
    return max(vals) if vals else None


def stage(set_name: str, ep: Path) -> str:
    if set_name == "molmo.stage_2":
        contact = _max(ep / "task_metrics.robot_contact.parquet") or 0
        lift = _max(ep / "task_metrics.strict_v1.lift_m.parquet") or 0
        held = _max(ep / "task_metrics.strict_v1.held_steps.parquet") or 0
        reward = _max(ep / "task_metrics.reward.parquet") or 0
        if held > 0:
            return "3 held, not long enough / not placed"
        if lift >= LIFT_M:
            return "2 lifted, not held"
        if contact > 0:
            return "1 touched, no lift"
        return "0 no contact" if reward <= 0 else "0 no contact (reward>0)"
    if set_name == "molmo.lab_v5":
        sig = {k: _max(ep / f"task_metrics.{k}.parquet") or 0 for k in ("held", "placed", "released", "at_rest")}
        if sig["placed"] > 0:
            return "3 placed, not released at rest"
        if sig["held"] > 0:
            return "2 held, not placed"
        return "0 never held"
    # RoboLab
    contact = max((_max(p) or 0 for p in ep.glob("gt_state.objects.*.gripper_contact.parquet")), default=0)
    miles = sorted(ep.glob("gt_state.progress.*.parquet"))
    done = sum(1 for p in miles if (_max(p) or 0) > 0)
    grabbed = any((_max(p) or 0) > 0 for p in miles if p.name.endswith("object_grabbed.parquet"))
    if done and done < len(miles):
        return f"3 some milestones ({'grabbed' if grabbed else 'no grab'})"
    if contact > 0:
        return "1 touched, no milestone"
    return "0 no contact"


def episodes(run: Path) -> dict:
    eps = {}
    for st in run.glob("*/attempts/*/episodes/*/*/static.json"):
        j = json.loads(st.read_text())
        key = (j.get("eval.task_id") or j.get("eval.task") or "").removeprefix("molmospaces-bench-v1/")
        eps[(st.parts[len(run.parts)], key)] = st.parent
    return eps


def main() -> int:
    args = [a for a in sys.argv[1:] if not a.startswith("--names")]
    names = next((a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith("--names=")), "A,B").split(",")
    ra, rb, rows_csv, out = Path(args[0]), Path(args[1]), Path(args[2]), Path(args[3])
    out.mkdir(parents=True, exist_ok=True)
    ea, eb = episodes(ra), episodes(rb)
    rows = [r for r in csv.DictReader(rows_csv.open()) if r["class"] == "both_zero"]
    res = []
    for r in rows:
        k = (r["set"], r["task"])
        sa = stage(r["set"], ea[k]) if k in ea else "missing"
        sb = stage(r["set"], eb[k]) if k in eb else "missing"
        res.append({"set": r["set"], "task": r["task"], "instruction": r["instruction"], "route": r["route"],
                    f"{names[0]}_stage": sa, f"{names[1]}_stage": sb, f"{names[0]}_outcome": r["v2_outcome"],
                    f"{names[1]}_outcome": r["B_outcome"], "limit_s": r["limit_s"]})
    with (out / "failures.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(res[0].keys()))
        w.writeheader()
        w.writerows(res)
    lines = [f"# Both-zero episodes by stage reached ({len(res)} episodes)", ""]
    for s in sorted({r["set"] for r in res}):
        sub = [r for r in res if r["set"] == s]
        lines += [f"## {s} ({len(sub)})", "", f"| Stage | {names[0]} | {names[1]} |", "|---|---|---|"]
        ca, cb = Counter(r[f"{names[0]}_stage"] for r in sub), Counter(r[f"{names[1]}_stage"] for r in sub)
        for st in sorted(set(ca) | set(cb)):
            lines.append(f"| {st} | {ca[st]} | {cb[st]} |")
        oc = Counter((r[f"{names[0]}_outcome"], r[f"{names[1]}_outcome"]) for r in sub)
        lines += ["", "Outcomes: " + ", ".join(f"{a}/{b}: {n}" for (a, b), n in oc.items()), ""]
    (out / "failures.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
