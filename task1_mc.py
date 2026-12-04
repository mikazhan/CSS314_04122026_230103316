#!/usr/bin/env python3
"""Task 1 - Calibration + embarrassingly parallel Monte Carlo weak scaling.

Kernel: Feynman-Kac path integral for the harmonic potential V(x) = x^2/2,
    I = E[ exp(-1/2 * integral_0^T B_t^2 dt) ],  exact value 1/sqrt(cosh T).
Each sample is one discretised Brownian trajectory (STEPS steps). Every worker
draws N1 trajectories, so the total work is W(p) = p * N1 (weak scaling).

Usage:  python3 task1_mc.py                 # full run (calibration + 4 x 3 trials)
        python3 task1_mc.py --target 3 --trials 1   # quick smoke test
"""
import argparse
import hashlib
import json
import math
import multiprocessing as mp
import os
import platform
import random
import resource
import sys
import time
from concurrent.futures import ProcessPoolExecutor

TASK = "task1"
HERE = os.path.dirname(os.path.abspath(__file__))
LOG_PATH = os.path.join(HERE, "logs", TASK + ".jsonl")
RUN_ID = "%d-%d" % (int(time.time()), os.getpid())

STEPS = 32
HORIZON = 1.0
EXACT = 1.0 / math.sqrt(math.cosh(HORIZON))
BLOCK = 4096


# ----------------------------------------------------------------------------
# Telemetry helpers (the same block is repeated in every task script)
# ----------------------------------------------------------------------------
def machine_identity():
    node = os.uname().nodename
    try:
        login = os.getlogin()
    except OSError:
        login = os.environ.get("USER") or os.environ.get("LOGNAME") or str(os.getuid())
    return node, login


def worker_seed_hex(worker_id):
    node, login = machine_identity()
    return hashlib.sha256(f"{node}:{login}:{worker_id}".encode()).hexdigest()


def rusage(who=resource.RUSAGE_SELF):
    r = resource.getrusage(who)
    rss_kb = r.ru_maxrss / 1024.0 if sys.platform == "darwin" else float(r.ru_maxrss)
    return {"utime_s": r.ru_utime, "stime_s": r.ru_stime, "maxrss_kb": rss_kb,
            "nvcsw": r.ru_nvcsw, "nivcsw": r.ru_nivcsw}


def rusage_delta(a, b):
    d = {k: b[k] - a[k] for k in ("utime_s", "stime_s", "nvcsw", "nivcsw")}
    d["maxrss_kb"] = b["maxrss_kb"]
    return d


def host_info():
    node, login = machine_identity()
    try:
        phys = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (ValueError, OSError):
        phys = None
    return {"hostname": node, "login": login, "platform": platform.platform(),
            "python": platform.python_version(), "cpu_count": os.cpu_count(),
            "phys_mem_bytes": phys, "start_method": mp.get_start_method()}


def append_log(rec):
    os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
    rec = dict(rec)
    rec.setdefault("task", TASK)
    rec["run_id"] = RUN_ID
    rec["unix_time"] = time.time()
    with open(LOG_PATH, "a") as f:
        f.write(json.dumps(rec, sort_keys=True) + "\n")
        f.flush()
        os.fsync(f.fileno())


def _ping(delay):
    time.sleep(delay)
    return os.getpid()


def gustafson_metrics(p, T, t_setup, t_reduce, T1):
    alpha = (t_setup + t_reduce) / T
    return {"alpha_p": alpha, "S_scaled": p - alpha * (p - 1),
            "E_weak": T1 / T, "S_scaled_empirical": p * T1 / T, "T1_ref_s": T1}


def run_trial(p, fn, args_list, reduce_fn):
    """Spawn a fresh pool of p workers, run one task per worker, reduce, tear down."""
    ch0, me0 = rusage(resource.RUSAGE_CHILDREN), rusage(resource.RUSAGE_SELF)
    t0 = time.perf_counter_ns()
    ex = ProcessPoolExecutor(max_workers=p)
    warm = list(ex.map(_ping, [0.05] * p))          # force all workers to exist
    t1 = time.perf_counter_ns()
    results = list(ex.map(fn, args_list))           # the parallel phase
    t2 = time.perf_counter_ns()
    reduced = reduce_fn(results)                    # serial reduction in parent
    t3 = time.perf_counter_ns()
    ex.shutdown(wait=True)
    t4 = time.perf_counter_ns()
    ch1, me1 = rusage(resource.RUSAGE_CHILDREN), rusage(resource.RUSAGE_SELF)
    pids = [r["pid"] for r in results]
    rec = {
        "parent_pid": os.getpid(), "worker_pids": pids,
        "warmup_pids": sorted(set(warm)), "distinct_workers": len(set(pids)) == p,
        "wall_ns": t3 - t0, "T_p_s": (t3 - t0) / 1e9,
        "t_setup_s": (t1 - t0) / 1e9, "t_parallel_s": (t2 - t1) / 1e9,
        "t_reduce_s": (t3 - t2) / 1e9, "t_shutdown_s": (t4 - t3) / 1e9,
        "rusage_parent": rusage_delta(me0, me1),
        "rusage_children": rusage_delta(ch0, ch1),
        "workers": [{k: v for k, v in r.items() if k != "payload"} for r in results],
    }
    rec.update(reduced)
    return rec


# ----------------------------------------------------------------------------
# Monte Carlo kernel
# ----------------------------------------------------------------------------
def mc_kernel(worker_id, n):
    rng = random.Random(int(worker_seed_hex(worker_id), 16))
    gauss, exp, fsum = rng.gauss, math.exp, math.fsum
    dt = HORIZON / STEPS
    sd = math.sqrt(dt)
    half_dt = 0.5 * dt
    sums, sums2, blk, blk2 = [], [], [], []
    steps = range(STEPS)
    for _ in range(n):
        x = 0.0
        acc = 0.0
        for _s in steps:
            x += sd * gauss(0.0, 1.0)
            acc += x * x
        w = exp(-half_dt * acc)
        blk.append(w)
        blk2.append(w * w)
        if len(blk) == BLOCK:
            sums.append(fsum(blk))
            sums2.append(fsum(blk2))
            blk.clear()
            blk2.clear()
    if blk:
        sums.append(fsum(blk))
        sums2.append(fsum(blk2))
    return fsum(sums), fsum(sums2)


def mc_worker(args):
    worker_id, n = args
    t0 = time.perf_counter_ns()
    s, s2 = mc_kernel(worker_id, n)
    t1 = time.perf_counter_ns()
    return {"worker_id": worker_id, "pid": os.getpid(), "ppid": os.getppid(), "n": n,
            "sum_w": s, "sum_w2": s2, "t_compute_s": (t1 - t0) / 1e9,
            "seed_sha256": worker_seed_hex(worker_id), "rusage": rusage()}


def mc_reduce(results):
    results = sorted(results, key=lambda r: r["worker_id"])
    n = sum(r["n"] for r in results)
    s = math.fsum(r["sum_w"] for r in results)
    s2 = math.fsum(r["sum_w2"] for r in results)
    est = s / n
    var = max(s2 / n - est * est, 0.0)
    state = json.dumps([[r["worker_id"], r["n"], repr(r["sum_w"]), repr(r["sum_w2"])]
                        for r in results] + [repr(est)])
    return {"samples_total": n, "estimate": est, "std_error": math.sqrt(var / n),
            "exact_continuum": EXACT, "abs_error": abs(est - EXACT),
            "digest": hashlib.sha256(state.encode()).hexdigest()}


# ----------------------------------------------------------------------------
# Calibration: find N1 with T1(N1) in [lo, hi]
# ----------------------------------------------------------------------------
def calibrate(target, lo, hi):
    probe_min = min(max(2.0, 0.02 * target), 0.25 * target)
    n = 500
    while True:
        t0 = time.perf_counter_ns()
        mc_kernel(0, n)
        t = (time.perf_counter_ns() - t0) / 1e9
        append_log({"record": "calibration", "phase": "probe", "n": n, "seconds": t})
        print(f"  probe  N={n:>10d}  {t:8.2f} s")
        if t >= probe_min:
            break
        n *= 2
    n1 = max(1, int(n * target / t))
    for attempt in range(1, 4):
        t0 = time.perf_counter_ns()
        mc_kernel(0, n1)
        t = (time.perf_counter_ns() - t0) / 1e9
        ok = lo <= t <= hi
        append_log({"record": "calibration", "phase": "verify", "attempt": attempt,
                    "n": n1, "seconds": t, "in_window": ok, "window_s": [lo, hi]})
        print(f"  verify N1={n1:>9d}  {t:8.2f} s  {'OK' if ok else 'rescale'}")
        if ok:
            break
        n1 = max(1, int(n1 * target / t))
    return n1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--target", type=float, default=195.0, help="target T1 seconds (default 195)")
    ap.add_argument("--trials", type=int, default=3)
    ap.add_argument("--ps", default="1,2,4,8")
    ap.add_argument("--n1", type=int, default=None, help="skip calibration and use this N1")
    a = ap.parse_args()
    ps = [int(x) for x in a.ps.split(",")]
    lo, hi = a.target * 180 / 195, a.target * 210 / 195

    info = host_info()
    append_log({"record": "session", "host": info, "args": vars(a), "steps": STEPS})
    print(f"[{TASK}] host={info['hostname']} cpus={info['cpu_count']} run_id={RUN_ID}")

    if a.n1:
        n1 = a.n1
    else:
        print(f"[{TASK}] calibrating N1 for T1 in [{lo:.0f}, {hi:.0f}] s ...")
        n1 = calibrate(a.target, lo, hi)
    print(f"[{TASK}] N1 = {n1}")

    t1_samples = []
    for p in ps:
        for trial in range(1, a.trials + 1):
            args = [(w, n1) for w in range(p)]
            rec = run_trial(p, mc_worker, args, mc_reduce)
            if p == 1:
                t1_samples.append(rec["T_p_s"])
            T1 = sum(t1_samples) / len(t1_samples) if t1_samples else rec["T_p_s"]
            rec.update(gustafson_metrics(p, rec["T_p_s"], rec["t_setup_s"], rec["t_reduce_s"], T1))
            rec.update({"record": "trial", "p": p, "trial": trial, "W1": n1,
                        "W_p": p * n1, "w_ratio": float(p)})
            append_log(rec)
            print(f"  p={p} trial={trial}  Tp={rec['T_p_s']:8.2f}s  setup={rec['t_setup_s']:.3f}s "
                  f"reduce={rec['t_reduce_s']:.4f}s  a_p={rec['alpha_p']:.5f}  "
                  f"E={rec['E_weak']:.3f}  S={rec['S_scaled']:.3f}  I={rec['estimate']:.6f}")
    print(f"[{TASK}] done -> {LOG_PATH}")


if __name__ == "__main__":
    main()
