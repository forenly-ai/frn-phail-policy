#!/usr/bin/env python3
"""Deterministic per-episode comparison of two official runs downloaded with `positronic eval download`.

Usage: compare_runs.py <dir A> <dir B> <out dir> [--names A,B]
Reads only result.json, static.json and policy.log (no simulation, no network). Writes:
  episodes.csv   one row per (set, task) present in both runs
  summary.json   per-set score, recomputed score check, provenance, counts, routing, timing
  report.md      readable tables
Episode score = 1.0 on success, else the task's mean_subtask_score (RoboLab partial credit), else 0
(positronic_evals ROBOLAB scoring: EpisodeScore(use_subtask_score=True)). Set weights: episodes per set.
"""
import csv
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

SETS = ["molmo.stage_2", "molmo.lab_v5", "robolab.stage_2", "robolab.lab_v5"]
ROUTE = re.compile(r'frn_ikili: route (\S+) <- ([\'"])(.*)\2$')


def ep_score(pt: dict) -> float:
    if pt.get("success_rate"):
        return float(pt["success_rate"])
    return float(pt.get("mean_subtask_score") or 0.0)


def load(run: Path) -> dict:
    out = {}
    for s in SETS:
        d = run / s
        if not (d / "result.json").is_file():
            continue
        res = json.loads((d / "result.json").read_text())
        sc = res["scores"]
        simt = {x["task"]: x for x in sc.get("sim_time", [])}
        routes = Counter()
        route_of = {}
        if (d / "policy.log").is_file():
            for ln in (d / "policy.log").read_text(errors="replace").splitlines():
                m = ROUTE.search(ln)
                if m:
                    routes[m.group(1)] += 1
                    route_of[m.group(3)] = m.group(1)
        eps = {}
        prov = Counter()
        for st in d.glob("attempts/*/episodes/*/*/static.json"):
            j = json.loads(st.read_text())
            meta = st.parent / "meta.json"
            git = json.loads(meta.read_text())["writer"]["git"]["commit"][:8] if meta.is_file() else "?"
            key = (j.get("eval.task_id") or j.get("eval.task") or "").removeprefix("molmospaces-bench-v1/")
            prov[(git, j.get("inference.policy.server.positronic_version"), (j.get("molmo.env_hook") or "")[-12:],
                  j.get("molmo.success_profile") or "")] += 1
            eps[key] = {
                "instruction": j.get("task", ""),
                "outcome": j.get("eval.outcome"),
                "terminated": j.get("eval.terminated"),
                "late_p90_ms": j.get("inference.policy.eval.schedule.late_p90_ms"),
                "hold_max_ms": j.get("inference.policy.eval.schedule.hold_max_ms"),
                "dropped": j.get("inference.policy.eval.schedule.dropped"),
                "emitted": j.get("inference.policy.eval.schedule.emitted"),
                "milestones": sorted({p.name.split(".", 3)[-1].rsplit(".parquet", 1)[0]
                                      for p in st.parent.glob("gt_state.progress.*.parquet")}),
            }
        per = {}
        for k, pt in sc["per_task"].items():
            kk = k.removeprefix("molmospaces-bench-v1/")
            t = simt.get(k, {})
            e = eps.get(kk) or eps.get(k) or {}
            per[kk] = {"score": ep_score(pt), "success": bool(pt.get("successes")),
                       "subtask": pt.get("mean_subtask_score"), "sim_s": t.get("sim_s"), "limit_s": t.get("limit_s"),
                       "route": route_of.get(e.get("instruction", ""), ""), **e}
        out[s] = {"primary": sc.get("primary"), "episodes": sc.get("episodes"), "started_at": res.get("started_at"),
                  "per": per, "routes": dict(routes), "n_static": len(eps),
                  "provenance": [list(k) + [v] for k, v in prov.most_common()]}
    return out


def _avg(v):
    v = [x for x in v if isinstance(x, (int, float))]
    return round(sum(v) / len(v), 1) if v else None


def write_report(out: Path, rows: list, summ: dict, na: str, nb: str):
    W = {"molmo.stage_2": 50, "molmo.lab_v5": 55, "robolab.stage_2": 50, "robolab.lab_v5": 55}
    L = [f"# {na} vs {nb}: official per-episode comparison", ""]
    L += ["| Set | matched | " + f"{na} | {nb} | delta | weighted delta |", "|---|---|---|---|---|---|"]
    tot = 0.0
    for s, d in summ["sets"].items():
        wd = (d[f"{na}_recomputed"] - d[f"{nb}_recomputed"]) * W[s] / 210
        tot += wd
        L.append(f"| {s} | {d['matched']} | {d[f'{na}_recomputed']} | {d[f'{nb}_recomputed']} | "
                 f"{round(d[f'{na}_recomputed'] - d[f'{nb}_recomputed'], 4)} | {round(wd, 4)} |")
    L += [f"| total (episode-weighted) | | | | | {round(tot, 4)} |", ""]
    L += ["## Classes and routing", "", "| Set | class counts | delta by route (episodes, score sum) | "
          f"{na} late p90 ms | {nb} late p90 ms | {na} hold max ms | {nb} hold max ms |", "|---|---|---|---|---|---|---|"]
    for s, d in summ["sets"].items():
        rs = [r for r in rows if r["set"] == s]
        L.append(f"| {s} | {d['classes']} | {d['delta_by_route']} | {_avg(r[f'{na}_late_p90_ms'] for r in rs)} | "
                 f"{_avg(r[f'{nb}_late_p90_ms'] for r in rs)} | {_avg(r[f'{na}_hold_max_ms'] for r in rs)} | "
                 f"{_avg(r[f'{nb}_hold_max_ms'] for r in rs)} |")
    L += ["", "## Provenance (writer git, positronic, env hook, success profile, episodes)", ""]
    for s, d in summ["sets"].items():
        L.append(f"- {s}: {na} {d[f'{na}_provenance']} started {d[f'{na}_started'][:16]}; "
                 f"{nb} {d[f'{nb}_provenance']} started {d[f'{nb}_started'][:16]}")
    for s in summ["sets"]:
        rs = sorted((r for r in rows if r["set"] == s), key=lambda r: r["delta"])
        L += ["", f"## {s}: every episode that changed, plus both-failed", "",
              f"| task | instruction | route | {na} | {nb} | delta | {na} sim s | {nb} sim s | limit | {na} outcome | {nb} outcome |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in rs:
            if r["delta"] != 0 or r["class"] == "both_zero":
                L.append(f"| {r['task'][-45:]} | {r['instruction'][:60]} | {r['route']} | {round(r[f'{na}_score'], 3)} | "
                         f"{round(r[f'{nb}_score'], 3)} | {r['delta']} | {r[f'{na}_sim_s']} | {r[f'{nb}_sim_s']} | "
                         f"{r['limit_s']} | {r[f'{na}_outcome']} | {r[f'{nb}_outcome']} |")
    (out / "report.md").write_text("\n".join(L) + "\n")


def main():
    a_dir, b_dir, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    na, nb = (sys.argv[sys.argv.index("--names") + 1].split(",") if "--names" in sys.argv else ["A", "B"])
    A, B = load(a_dir), load(b_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows, summ = [], {"names": [na, nb], "sets": {}}
    for s in SETS:
        if s not in A or s not in B:
            continue
        pa, pb = A[s]["per"], B[s]["per"]
        common = sorted(set(pa) & set(pb))
        cls = Counter()
        route_delta = defaultdict(lambda: [0, 0.0])
        for k in common:
            x, y = pa[k], pb[k]
            d = round(x["score"] - y["score"], 4)
            c = ("both_success" if x["success"] and y["success"] else
                 "both_zero" if x["score"] == 0 and y["score"] == 0 else
                 f"{na}_better" if d > 0 else f"{nb}_better" if d < 0 else "same_partial")
            cls[c] += 1
            r = x["route"] or y["route"] or "-"
            route_delta[r][0] += 1
            route_delta[r][1] += d
            rows.append({"set": s, "task": k, "instruction": x.get("instruction") or y.get("instruction", ""),
                         "route": r, f"{na}_score": x["score"], f"{nb}_score": y["score"], "delta": d, "class": c,
                         f"{na}_success": x["success"], f"{nb}_success": y["success"],
                         f"{na}_subtask": x["subtask"], f"{nb}_subtask": y["subtask"],
                         f"{na}_sim_s": x["sim_s"], f"{nb}_sim_s": y["sim_s"], "limit_s": x["limit_s"] or y["limit_s"],
                         f"{na}_outcome": x.get("outcome"), f"{nb}_outcome": y.get("outcome"),
                         f"{na}_late_p90_ms": x.get("late_p90_ms"), f"{nb}_late_p90_ms": y.get("late_p90_ms"),
                         f"{na}_hold_max_ms": x.get("hold_max_ms"), f"{nb}_hold_max_ms": y.get("hold_max_ms"),
                         "milestones": ";".join(x.get("milestones") or y.get("milestones") or [])})
        n = len(common)
        mean = lambda p: round(sum(p[k]["score"] for k in common) / n, 4) if n else None  # noqa: E731
        summ["sets"][s] = {
            "matched": n, f"{na}_episodes_static": A[s]["n_static"], f"{nb}_episodes_static": B[s]["n_static"],
            f"{na}_primary": A[s]["primary"], f"{nb}_primary": B[s]["primary"],
            f"{na}_recomputed": mean(pa), f"{nb}_recomputed": mean(pb),
            "classes": dict(cls),
            "delta_by_route": {r: {"episodes": v[0], "score_delta_sum": round(v[1], 4)} for r, v in route_delta.items()},
            f"{na}_started": A[s]["started_at"], f"{nb}_started": B[s]["started_at"],
            f"{na}_provenance": A[s]["provenance"], f"{nb}_provenance": B[s]["provenance"],
            f"{na}_routes": A[s]["routes"], f"{nb}_routes": B[s]["routes"],
        }
    with open(out / "episodes.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    (out / "summary.json").write_text(json.dumps(summ, indent=1))
    write_report(out, rows, summ, na, nb)
    print(json.dumps({s: {k: v for k, v in d.items() if "provenance" not in k} for s, d in summ["sets"].items()},
                     indent=1))


if __name__ == "__main__":
    main()
