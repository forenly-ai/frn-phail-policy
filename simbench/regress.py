#!/usr/bin/env python3
"""Regression gate between a baseline and a candidate, from per-task result files.

Input: two JSON files shaped like our per-task exports: {set: {task_key: {"success_rate", "mean_subtask_score", ...}}}
(sets: molmo.stage_2, molmo.lab_v5, robolab.stage_2, robolab.lab_v5). Also accepts a partial candidate, for example a
practice run that covers only some tasks: only the tasks present in BOTH files are compared.
Pure analysis, no compute. Thresholds are PROVISIONAL and the data is one attempt per task, so
a flip of a single task is noise; read family totals, not single cells.

Usage: regress.py BASELINE.json CANDIDATE.json [--set-drop 0.10] [--total-drop 0.03]
Exit code: 0 = PASS or WARN, 1 = FAIL (regression), 2 = no overlap (UNDECIDED)
"""
import argparse
import collections
import json
import re
import sys

W = {"molmo.stage_2": 50, "molmo.lab_v5": 55, "robolab.stage_2": 50, "robolab.lab_v5": 55}


def score(r):
    s = r.get("mean_subtask_score")
    return r["success_rate"] if s is None else s


def family(setname, key):
    p = key.split("/")
    if setname == "molmo.stage_2" and len(p) > 2:
        return p[2]
    if setname == "molmo.lab_v5" and len(p) > 1:
        return p[1]
    return re.sub(r"Task$", "", p[-1])[:40]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("base"); ap.add_argument("cand")
    ap.add_argument("--set-drop", type=float, default=0.10)
    ap.add_argument("--total-drop", type=float, default=0.03)
    a = ap.parse_args()
    b, c = json.load(open(a.base)), json.load(open(a.cand))
    out, verdict, tot_b, tot_c, covered = [], "PASS", {}, {}, 0
    for s in W:
        kb, kc = b.get(s, {}), c.get(s, {})
        common = sorted(set(kb) & set(kc))
        if not common:
            continue
        covered += len(common)
        sb = sum(score(kb[k]) for k in common) / len(common)
        sc = sum(score(kc[k]) for k in common) / len(common)
        tot_b[s], tot_c[s] = sb, sc
        lost = [k for k in common if score(kb[k]) > score(kc[k])]
        gained = [k for k in common if score(kb[k]) < score(kc[k])]
        fam = collections.defaultdict(lambda: [0.0, 0.0, 0])
        for k in common:
            f = family(s, k); fam[f][0] += score(kb[k]); fam[f][1] += score(kc[k]); fam[f][2] += 1
        out.append(f"## {s}: {len(common)} common tasks   base {sb:.3f}  cand {sc:.3f}  delta {sc - sb:+.3f}   lost {len(lost)}  gained {len(gained)}")
        for f, (x, y, n) in sorted(fam.items(), key=lambda t: (t[1][1] - t[1][0])):
            if abs(y - x) > 0:
                out.append(f"   {f}: {x:.1f} -> {y:.1f} of {n}")
        if sb - sc > a.set_drop:
            verdict = "FAIL"
        elif sb - sc > 0.03 and verdict == "PASS":
            verdict = "WARN"
    if not covered:
        print("UNDECIDED: no common tasks"); sys.exit(2)
    # official-weighted total over the sets present in both files
    wsum = sum(W[s] for s in tot_b)
    tb = sum(tot_b[s] * W[s] for s in tot_b) / wsum
    tc = sum(tot_c[s] * W[s] for s in tot_c) / wsum
    out.append(f"## weighted over {len(tot_b)} set(s), {covered} tasks: base {tb:.3f} cand {tc:.3f} delta {tc - tb:+.3f}")
    if tb - tc > a.total_drop:
        verdict = "FAIL"
    print("\n".join(out)); print(f"VERDICT: {verdict}  (provisional thresholds: set drop {a.set_drop}, total drop {a.total_drop})")
    sys.exit(1 if verdict == "FAIL" else 0)


if __name__ == "__main__":
    main()
