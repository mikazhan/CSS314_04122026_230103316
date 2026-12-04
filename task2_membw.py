#!/usr/bin/env python3
"""Task 2 - Memory bandwidth & cache contention under weak scaling.

Every worker owns a private array('Q') of M1 64-bit integers (well beyond the
per-core L2) and performs PASSES pseudo-random-stride read-modify-write sweeps
over it. Total footprint is p * M1 * 8 bytes. There is no algorithmic serial
work (alpha_p ~ 0); any growth of Tp with p comes from shared L3 / DRAM /
scheduler contention.

Usage:  python3 task2_membw.py                    # full run (4 x 2 trials)
        python3 task2_membw.py --target 3 --trials 1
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
from array import array
from concurrent.futures import ProcessPoolExecutor

TASK = "task2"
HERE = os.path.dirname(os.path.abspath(__file__))
LOG_PATH = os.path.join(HERE, "logs", TASK + ".jsonl")
RUN_ID = "%d-%d" % (int(time.time()), os.getpid())

PASSES = 40
MIN_ELEMS = 1 << 20          # 8 MiB: larger than any per-core L2
MASK = (1 << 64) - 1
LCG_A = 6364136223846793005
MEM_FRACTION = 0.5           # never let p_max * M1 * 8 exceed half of RAM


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
# Memory kernel
# ----------------------------------------------------------------------------
def membw_kernel(worker_id, m, passes):
    rng = random.Random(int(worker_seed_hex(worker_id), 16))
    t0 = time.perf_counter_ns()
    buf = array("Q", bytes(8 * m))                 # private, fully touched buffer
    t1 = time.perf_counter_ns()
    gcd = math.gcd
    for ps in range(passes):
        stride = rng.randrange(m // 3, m) | 1      # large stride -> cache-hostile walk
        while gcd(stride, m) != 1:
            stride += 2
            if stride >= m:
                stride = 1
        idx = rng.randrange(m)
        for _ in range(m):                         # visits every element exactly once
            buf[idx] = (buf[idx] * LCG_A + idx + ps) & MASK
            idx += stride
            if idx >= m:
                idx -= m
    t2 = time.perf_counter_ns()
    digest = hashlib.sha256(buf.tobytes()).hexdigest()
    return digest, (t1 - t0) / 1e9, (t2 - t1) / 1e9


def membw_worker(args):
    worker_id, m, passes = args
    digest, t_alloc, t_sweep = membw_kernel(worker_id, m, passes)
    bytes_touched = 2 * 8 * m * passes             # one read + one write per element-pass
    return {"worker_id": worker_id, "pid": os.getpid(), "ppid": os.getppid(),
            "elements": m, "buffer_bytes": 8 * m, "passes": passes,
            "t_alloc_s": t_alloc, "t_sweep_s": t_sweep,
            "effective_bw_MBps": bytes_touched / t_sweep / 1e6 if t_sweep else None,
            "ns_per_update": t_sweep * 1e9 / (m * passes),
            "buffer_sha256": digest, "rusage": rusage()}


def membw_reduce(results):
    results = sorted(results, key=lambda r: r["worker_id"])
    state = "|".join(f"{r['worker_id']}:{r['buffer_sha256']}" for r in results)
    bw = [r["effective_bw_MBps"] for r in results if r["effective_bw_MBps"]]
    return {"aggregate_bw_MBps": sum(bw), "mean_worker_bw_MBps": sum(bw) / len(bw),
            "total_footprint_bytes": sum(r["buffer_bytes"] for r in results),
            "peak_worker_rss_kb": max(r["rusage"]["maxrss_kb"] for r in results),
            "digest": hashlib.sha256(state.encode()).hexdigest()}


# ----------------------------------------------------------------------------
# Calibration: M1 such that T1 ~ target, capped by available RAM
# ----------------------------------------------------------------------------
def calibrate(target, p_max, phys):
    probe_min = min(max(2.0, 0.02 * target), 0.25 * target)
    m, passes = MIN_ELEMS // 4, 1
    while True:
        _, _, t = membw_kernel(0, m, passes)
        append_log({"record": "calibration", "phase": "probe", "elements": m,
                    "passes": passes, "seconds": t})
        print(f"  probe  M={m:>10d} passes={passes:>3d}  {t:8.2f} s")
        if t >= probe_min:
            break
        passes *= 2
    c = t / (m * passes)                           # seconds per element-update
    m1 = max(MIN_ELEMS, int(target / (PASSES * c)))
    passes1 = PASSES
    if phys:
        cap = int(MEM_FRACTION * phys / (8 * p_max))
        if m1 > cap:
            m1 = max(MIN_ELEMS, cap)
    passes1 = max(1, round(target / (c * m1)))     # == PASSES unless capped / tiny target
    append_log({"record": "calibration", "phase": "result", "elements": m1,
                "passes": passes1, "sec_per_update": c,
                "predicted_T1_s": c * m1 * passes1})
    return m1, passes1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--target", type=float, default=150.0, help="target T1 seconds (default 150)")
    ap.add_argument("--trials", type=int, default=2)
    ap.add_argument("--ps", default="1,2,4,8")
    ap.add_argument("--m1", type=int, default=None, help="skip calibration: elements per worker")
    ap.add_argument("--passes", type=int, default=PASSES)
    a = ap.parse_args()
    ps = [int(x) for x in a.ps.split(",")]

    info = host_info()
    append_log({"record": "session", "host": info, "args": vars(a)})
    print(f"[{TASK}] host={info['hostname']} cpus={info['cpu_count']} run_id={RUN_ID}")

    if a.m1:
        m1, passes = a.m1, a.passes
    else:
        print(f"[{TASK}] calibrating M1 for T1 ~ {a.target:.0f} s ...")
        m1, passes = calibrate(a.target, max(ps), info["phys_mem_bytes"])
    print(f"[{TASK}] M1 = {m1} elements ({8 * m1 / 2**20:.1f} MiB/worker), passes = {passes}, "
          f"max footprint = {8 * m1 * max(ps) / 2**30:.2f} GiB")

    t1_samples = []
    for p in ps:
        for trial in range(1, a.trials + 1):
            args = [(w, m1, passes) for w in range(p)]
            rec = run_trial(p, membw_worker, args, membw_reduce)
            if p == 1:
                t1_samples.append(rec["T_p_s"])
            T1 = sum(t1_samples) / len(t1_samples) if t1_samples else rec["T_p_s"]
            rec.update(gustafson_metrics(p, rec["T_p_s"], rec["t_setup_s"], rec["t_reduce_s"], T1))
            rec.update({"record": "trial", "p": p, "trial": trial, "W1": m1, "passes": passes,
                        "W_p": p * m1, "w_ratio": float(p)})
            append_log(rec)
            print(f"  p={p} trial={trial}  Tp={rec['T_p_s']:8.2f}s  a_p={rec['alpha_p']:.5f}  "
                  f"E={rec['E_weak']:.3f}  S={rec['S_scaled']:.3f}  "
                  f"aggBW={rec['aggregate_bw_MBps']:.0f} MB/s  peakRSS={rec['peak_worker_rss_kb'] / 1024:.0f} MiB")
    print(f"[{TASK}] done -> {LOG_PATH}")


if __name__ == "__main__":
    main()
