#!/usr/bin/env python3
"""Deterministic evaluator-configuration diff between runs (official downloads or internal outputs).

Usage: provenance_diff.py <name>=<run dir> [<name>=<run dir> ...] [--out file.json]
For each set folder (molmo.stage_2, ...) or any folder holding episodes, collects every static.json key whose value
is constant within the run (configuration, not per-episode state) plus the episode writer's git commit and version,
and reports the keys whose constant values differ between runs, or that exist in only some runs.
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

SKIP = ("urdf", "meshes")
PER_EPISODE = ("eval.task", "task", "eval.task_id", "eval.meta.", "eval.assignment_id", "eval.run_id", "eval.trial_index",
               "inference.policy.session_id", "inference.policy.eval.schedule.", "eval.success", "eval.terminated",
               "eval.outcome", "molmo.episode_index", "molmo.scene_dataset", "molmo.task_config", "molmo.task_horizon",
               "robolab.episode_length", "eval.timeout", "molmo.episode_cameras", "molmo.exterior_sides", "gt_state")


def consts(run: Path) -> dict:
    out = {}
    sets = sorted({p.relative_to(run).parts[0] for p in run.rglob("static.json")})
    for s in sets:
        vals = defaultdict(set)
        n = 0
        for st in run.rglob("static.json"):
            if st.relative_to(run).parts[0] != s:
                continue
            n += 1
            j = json.loads(st.read_text())
            for k, v in j.items():
                if k in SKIP or k.startswith(PER_EPISODE):
                    continue
                vals[k].add(json.dumps(v, sort_keys=True)[:300])
            m = st.parent / "meta.json"
            if m.is_file():
                w = json.loads(m.read_text()).get("writer", {})
                vals["writer.git.commit"].add(w.get("git", {}).get("commit", "?"))
                vals["writer.version"].add(str(w.get("version")))
                vals["writer.platform"].add(str(w.get("platform")))
        out[s] = {"episodes": n, "values": {k: sorted(v) for k, v in vals.items()}}
    return out


def main():
    args = [a for a in sys.argv[1:] if "=" in a and not a.startswith("--")]
    runs = {a.split("=", 1)[0]: consts(Path(a.split("=", 1)[1])) for a in args}
    names = list(runs)
    report = {}
    for s in sorted({s for r in runs.values() for s in r}):
        keys = sorted({k for r in runs.values() for k in r.get(s, {}).get("values", {})})
        diff = {}
        for k in keys:
            vs = {n: runs[n].get(s, {}).get("values", {}).get(k) for n in names}
            if len({json.dumps(v) for v in vs.values()}) > 1:
                diff[k] = vs
        report[s] = {"episodes": {n: runs[n].get(s, {}).get("episodes") for n in names}, "differs": diff}
    txt = json.dumps(report, indent=1)
    if "--out" in sys.argv:
        Path(sys.argv[sys.argv.index("--out") + 1]).write_text(txt)
    print(txt)


if __name__ == "__main__":
    main()
