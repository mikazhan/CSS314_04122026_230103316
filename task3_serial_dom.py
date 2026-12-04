#!/usr/bin/env python3
"""Task 3 - Non-negligible serial aggregation & expanding alpha_p.

Parallel phase: each of p workers walks K1 SHA-256 hash chains (ROUNDS rounds
each) and keeps the ~1/8 whose digest starts with three zero bits as candidate
"collision tuples" (prefix64, worker_id, index).

Serial phase (parent only, T_reduce): collect all p*K1/8 candidates, strengthen
each with VERIFY_ROUNDS extra hash rounds, deduplicate, sort with a pure-Python
bottom-up merge sort, and cross-correlate neighbours (near-collisions on the
leading 24 bits, cross-worker matches, minimum XOR distance).
Parallel work per worker is constant, serial work grows like p*K1*log(p*K1),
so alpha_p = (T_setup + T_reduce) / Tp grows and S_scaled bends below p.

Usage:  python3 task3_serial_dom.py                 # full run (4 x 2 trials)
        python3 task3_serial_dom.py --target 3 --trials 1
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

TASK = "task3"
HERE = os.path.dirname(os.path.abspath(__file__))
LOG_PATH = os.path.join(HERE, "logs", TASK + ".jsonl")
RUN_ID = "%d-%d" % (int(time.time()), os.getpid())

ROUNDS = 256          # hash rounds per candidate in the parallel phase
KEEP_BELOW = 32       # first digest byte < 32  -> keep 1/8 of candidates
VERIFY_ROUNDS = 32    # extra serial rounds per candidate in the parent
NEAR_BITS = 24        # near-collision = equal leading 24 bits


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
# Parallel extraction
# ----------------------------------------------------------------------------
def extract_kernel(worker_id, k):
    sha = hashlib.sha256
    seed = bytes.fromhex(worker_seed_hex(worker_id))
    out = []
    append = out.append
    rounds = range(ROUNDS)
    for i in range(k):
        h = seed + i.to_bytes(8, "little")
        for _ in rounds:
            h = sha(h).digest()
        if h[0] < KEEP_BELOW:
            append((int.from_bytes(h[:8], "big"), worker_id, i))
    return out


def extract_worker(args):
    worker_id, k = args
    t0 = time.perf_counter_ns()
    cands = extract_kernel(worker_id, k)
    t1 = time.perf_counter_ns()
    return {"worker_id": worker_id, "pid": os.getpid(), "ppid": os.getppid(), "k": k,
            "candidates": len(cands), "t_compute_s": (t1 - t0) / 1e9,
            "rusage": rusage(), "payload": cands}


# ----------------------------------------------------------------------------
# Serial aggregation (parent only)
# ----------------------------------------------------------------------------
def merge_sort(a):
    """Deterministic bottom-up merge sort, pure Python, O(n log n)."""
    n = len(a)
    src, dst = list(a), [None] * n
    width = 1
    while width < n:
        for lo in range(0, n, 2 * width):
            mid = min(lo + width, n)
            hi = min(lo + 2 * width, n)
            i, j, k = lo, mid, lo
            while i < mid and j < hi:
                if src[j] < src[i]:
                    dst[k] = src[j]
                    j += 1
                else:
                    dst[k] = src[i]
                    i += 1
                k += 1
            while i < mid:
                dst[k] = src[i]
                i += 1
                k += 1
            while j < hi:
                dst[k] = src[j]
                j += 1
                k += 1
        src, dst = dst, src
        width *= 2
    return src


def serial_aggregate(cand_lists):
    sha = hashlib.sha256
    # 1) collect
    allc = []
    for lst in cand_lists:
        allc.extend(lst)
    collected = len(allc)
    # 2) strengthen each candidate (serial hashing)
    strengthened = []
    vr = range(VERIFY_ROUNDS)
    for key, wid, idx in allc:
        h = key.to_bytes(8, "big") + wid.to_bytes(2, "big") + idx.to_bytes(6, "big")
        for _ in vr:
            h = sha(h).digest()
        strengthened.append((int.from_bytes(h[:8], "big"), wid, idx))
    # 3) deduplicate on the strengthened 64-bit fingerprint
    seen = {}
    for t in strengthened:
        if t[0] not in seen:
            seen[t[0]] = t
    unique = list(seen.values())
    # 4) deterministic merge sort
    ordered = merge_sort(unique)
    # 5) cross-correlation of neighbours
    shift = 64 - NEAR_BITS
    near = cross = 0
    min_xor, min_pair = None, None
    for a, b in zip(ordered, ordered[1:]):
        x = a[0] ^ b[0]
        if min_xor is None or x < min_xor:
            min_xor, min_pair = x, (a, b)
        if (a[0] >> shift) == (b[0] >> shift):
            near += 1
            if a[1] != b[1]:
                cross += 1
    h = sha()
    for fp, wid, idx in ordered:
        h.update(fp.to_bytes(8, "big"))
        h.update(wid.to_bytes(2, "big"))
        h.update(idx.to_bytes(6, "big"))
    return {"candidates_collected": collected, "candidates_unique": len(ordered),
            "near_collisions_24bit": near, "cross_worker_near_collisions": cross,
            "min_xor_distance": min_xor,
            "min_xor_pair": [list(min_pair[0]), list(min_pair[1])] if min_pair else None,
            "digest": h.hexdigest()}


def reduce_results(results):
    results = sorted(results, key=lambda r: r["worker_id"])
    return serial_aggregate([r["payload"] for r in results])


# ----------------------------------------------------------------------------
# Calibration: K1 such that T1 (parallel + reduce at p=1) ~ target
# ----------------------------------------------------------------------------
def calibrate(target):
    probe_min = min(max(2.0, 0.02 * target), 0.25 * target)
    k = 200
    while True:
        t0 = time.perf_counter_ns()
        cands = extract_kernel(0, k)
        t1 = time.perf_counter_ns()
        serial_aggregate([cands])
        t2 = time.perf_counter_ns()
        t = (t2 - t0) / 1e9
        append_log({"record": "calibration", "phase": "probe", "k": k, "seconds": t,
                    "t_extract_s": (t1 - t0) / 1e9, "t_reduce_s": (t2 - t1) / 1e9})
        print(f"  probe  K={k:>9d}  {t:8.2f} s  (reduce {(t2 - t1) / 1e9:.3f} s)")
        if t >= probe_min:
            break
        k *= 2
    k1 = max(8, int(k * target / t))
    append_log({"record": "calibration", "phase": "result", "k": k1})
    return k1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--target", type=float, default=150.0, help="target T1 seconds (default 150)")
    ap.add_argument("--trials", type=int, default=2)
    ap.add_argument("--ps", default="1,2,4,8")
    ap.add_argument("--k1", type=int, default=None, help="skip calibration: candidates per worker")
    a = ap.parse_args()
    ps = [int(x) for x in a.ps.split(",")]

    info = host_info()
    append_log({"record": "session", "host": info, "args": vars(a), "rounds": ROUNDS,
                "verify_rounds": VERIFY_ROUNDS})
    print(f"[{TASK}] host={info['hostname']} cpus={info['cpu_count']} run_id={RUN_ID}")

    if a.k1:
        k1 = a.k1
    else:
        print(f"[{TASK}] calibrating K1 for T1 ~ {a.target:.0f} s ...")
        k1 = calibrate(a.target)
    print(f"[{TASK}] K1 = {k1}")

    t1_samples = []
    for p in ps:
        for trial in range(1, a.trials + 1):
            args = [(w, k1) for w in range(p)]
            rec = run_trial(p, extract_worker, args, reduce_results)
            if p == 1:
                t1_samples.append(rec["T_p_s"])
            T1 = sum(t1_samples) / len(t1_samples) if t1_samples else rec["T_p_s"]
            rec.update(gustafson_metrics(p, rec["T_p_s"], rec["t_setup_s"], rec["t_reduce_s"], T1))
            rec.update({"record": "trial", "p": p, "trial": trial, "W1": k1,
                        "W_p": p * k1, "w_ratio": float(p)})
            append_log(rec)
            print(f"  p={p} trial={trial}  Tp={rec['T_p_s']:8.2f}s  Tpar={rec['t_parallel_s']:.2f}s "
                  f"Tred={rec['t_reduce_s']:.2f}s  a_p={rec['alpha_p']:.4f}  "
                  f"E={rec['E_weak']:.3f}  S={rec['S_scaled']:.3f}")
    print(f"[{TASK}] done -> {LOG_PATH}")


if __name__ == "__main__":
    main()
