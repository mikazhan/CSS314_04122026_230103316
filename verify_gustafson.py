#!/usr/bin/env python3
"""Hash auditor, 95-minute runtime gate and ASCII summary for the Gustafson lab.

    python3 verify_gustafson.py | tee RESULTS.txt

Checks:
  * logs/task1..4.jsonl exist and every trial record has the required telemetry
  * trials of the same (task, mode, p) produce the same deterministic digest
  * Task 4: digest(ipc) == digest(shm) for every p
  * cumulative recorded execution (trials + calibration runs) >= --min-seconds
Then prints p, W(p)/W1, Tp, alpha_p, E_weak, S_scaled per task.
If a log holds several runs (e.g. an early smoke test), the latest run is used.
"""
import argparse
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
TASKS = [("task1", "Monte Carlo (embarrassingly parallel)", 3),
         ("task2", "Memory bandwidth / cache contention", 2),
         ("task3", "Parallel extract + serial merge", 2),
         ("task4", "N-body N(p)=sqrt(p)*N1 (ipc vs shm)", 1)]
REQUIRED = ["parent_pid", "worker_pids", "wall_ns", "T_p_s", "t_setup_s", "t_parallel_s",
            "t_reduce_s", "rusage_parent", "rusage_children", "workers", "digest", "p",
            "w_ratio", "alpha_p", "E_weak", "S_scaled"]
RUSAGE_KEYS = ["utime_s", "stime_s", "maxrss_kb", "nvcsw", "nivcsw"]
PS = [1, 2, 4, 8]


def load(task):
    path = os.path.join(HERE, "logs", task + ".jsonl")
    if not os.path.exists(path):
        return None, path
    recs = []
    with open(path) as f:
        for ln, line in enumerate(f, 1):
            line = line.strip()
            if line:
                try:
                    recs.append(json.loads(line))
                except json.JSONDecodeError as e:
                    raise SystemExit(f"{path}:{ln}: invalid JSON ({e})")
    runs = [r["run_id"] for r in recs if r.get("record") == "trial"]
    if not runs:
        return [], path
    latest = runs[-1]
    return [r for r in recs if r.get("run_id") == latest], path


def mean(xs):
    return sum(xs) / len(xs) if xs else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-seconds", type=float, default=5700.0)
    a = ap.parse_args()

    errors, warnings = [], []
    cumulative = 0.0
    tables = []
    hosts = set()

    for task, title, want_trials in TASKS:
        recs, path = load(task)
        if recs is None:
            errors.append(f"{task}: missing {os.path.relpath(path, HERE)}")
            continue
        trials = [r for r in recs if r.get("record") == "trial"]
        calib = [r for r in recs if r.get("record") == "calibration"]
        if not trials:
            errors.append(f"{task}: no trial records")
            continue
        for r in recs:
            if r.get("record") == "session":
                hosts.add(r["host"]["hostname"])

        for i, r in enumerate(trials):
            miss = [k for k in REQUIRED if k not in r]
            if miss:
                errors.append(f"{task} trial #{i + 1}: missing fields {miss}")
                continue
            for blk in ("rusage_parent", "rusage_children"):
                if any(k not in r[blk] for k in RUSAGE_KEYS):
                    errors.append(f"{task} trial #{i + 1}: incomplete {blk}")
            if len(r["digest"]) != 64:
                errors.append(f"{task} trial #{i + 1}: digest is not SHA-256 hex")
            if len(r["worker_pids"]) != r["p"] or not r.get("distinct_workers", True):
                warnings.append(f"{task} p={r['p']}: workers were not {r['p']} distinct processes")
            parts = r["t_setup_s"] + r["t_parallel_s"] + r["t_reduce_s"]
            if abs(parts - r["T_p_s"]) > 0.05 + 0.01 * r["T_p_s"]:
                errors.append(f"{task} trial #{i + 1}: phase timings do not add up to Tp")

        cumulative += sum(r["T_p_s"] for r in trials)
        cumulative += sum(r.get("seconds", 0.0) for r in calib)

        groups = {}
        for r in trials:
            groups.setdefault((r.get("mode", "-"), r["p"]), []).append(r)
        for (mode, p), rs in groups.items():
            if len({r["digest"] for r in rs}) != 1:
                errors.append(f"{task} mode={mode} p={p}: digests differ between trials")
        for mode in sorted({m for m, _ in groups}):
            for p in PS:
                n = len(groups.get((mode, p), []))
                if n < want_trials:
                    warnings.append(f"{task} mode={mode} p={p}: {n} trial(s), expected {want_trials}")

        if task == "task4":
            for p in sorted({p for _, p in groups}):
                d_ipc = {r["digest"] for r in groups.get(("ipc", p), [])}
                d_shm = {r["digest"] for r in groups.get(("shm", p), [])}
                if not d_ipc or not d_shm:
                    errors.append(f"task4 p={p}: need both ipc and shm runs")
                elif d_ipc != d_shm:
                    errors.append(f"task4 p={p}: ipc and shm digests DIFFER")

        rows = []
        for mode in sorted({m for m, _ in groups}):
            t1 = mean([r["T_p_s"] for r in groups.get((mode, 1), [])])
            for p in sorted(p for m, p in groups if m == mode):
                rs = groups[(mode, p)]
                tp = mean([r["T_p_s"] for r in rs])
                alpha = mean([r["alpha_p"] for r in rs])
                rows.append({"mode": mode, "p": p, "n": len(rs),
                             "w": mean([r["w_ratio"] for r in rs]), "tp": tp,
                             "tset": mean([r["t_setup_s"] for r in rs]),
                             "tred": mean([r["t_reduce_s"] for r in rs]),
                             "alpha": alpha, "E": t1 / tp, "S": p - alpha * (p - 1),
                             "Semp": p * t1 / tp,
                             "digest": rs[0]["digest"][:12]})
        tables.append((task, title, rows))

    # ---------------- output ----------------
    bar = "=" * 108
    print(bar)
    print(" GUSTAFSON'S LAW - WEAK-SCALING VERIFICATION REPORT")
    print(f" generated : {time.strftime('%Y-%m-%d %H:%M:%S %Z')}")
    print(f" host(s)   : {', '.join(sorted(hosts)) or '?'}   cpus: {os.cpu_count()}")
    print(" alpha_p = (T_setup + T_reduce)/Tp   E_weak = T1/Tp   S_scaled = p - alpha_p*(p-1)"
          "   S_emp = p*T1/Tp")
    print(bar)
    hdr = (f" {'mode':<5}{'p':>3}{'n':>3}{'W(p)/W1':>9}{'Tp [s]':>11}{'Tsetup':>9}{'Treduce':>10}"
           f"{'alpha_p':>10}{'E_weak':>9}{'S_scaled':>10}{'S_emp':>8}  {'digest':<12}")
    for task, title, rows in tables:
        print(f"\n [{task}] {title}")
        print(" " + "-" * 106)
        print(hdr)
        print(" " + "-" * 106)
        for r in rows:
            print(f" {r['mode']:<5}{r['p']:>3}{r['n']:>3}{r['w']:>9.3f}{r['tp']:>11.2f}{r['tset']:>9.3f}"
                  f"{r['tred']:>10.3f}{r['alpha']:>10.5f}{r['E']:>9.3f}{r['S']:>10.3f}{r['Semp']:>8.3f}"
                  f"  {r['digest']:<12}")

    print("\n" + bar)
    print(f" cumulative recorded execution : {cumulative:10.1f} s ({cumulative / 60:.1f} min)"
          f"   gate >= {a.min_seconds:.0f} s")
    if cumulative < a.min_seconds:
        errors.append(f"cumulative runtime {cumulative:.0f} s < {a.min_seconds:.0f} s")

    if os.path.isdir(os.path.join(HERE, ".git")):
        try:
            out = subprocess.run(["git", "-C", HERE, "log", "--format=%ct"], capture_output=True,
                                 text=True, check=True).stdout.split()
            ts = sorted(int(x) for x in out)
            span = ts[-1] - ts[0] if ts else 0
            print(f" git commits so far            : {len(ts)}   span {span / 60:.1f} min"
                  "   (final RESULTS commit not yet included)")
            if len(ts) < 5:
                warnings.append(f"only {len(ts)} commits before RESULTS commit (need >= 6 total)")
        except (OSError, subprocess.CalledProcessError):
            warnings.append("could not read git log")
    else:
        warnings.append("no .git directory found")

    for w in warnings:
        print(f" WARN : {w}")
    for e in errors:
        print(f" FAIL : {e}")
    print(f" VERDICT : {'PASS' if not errors else 'FAIL'}")
    print(bar)
    sys.exit(0 if not errors else 1)


if __name__ == "__main__":
    main()
