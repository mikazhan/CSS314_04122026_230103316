#!/usr/bin/env python3
"""Task 4 - Iso-work N-body weak scaling, N(p) = round(sqrt(p) * N1).

Direct all-pairs softened gravity, leapfrog (kick-drift-kick), STEPS timesteps.
Total pair interactions per step = N(p)^2 ~ p * N1^2, so each of the p workers
keeps ~N1^2 interactions per step (constant work per worker).

Two state-exchange mechanisms, run for every p:
  (a) "ipc": a persistent multiprocessing.Pool; at EVERY timestep the parent
      pickles the full coordinate arrays to every worker through Pool.map,
      workers return accelerations for their slice, parent integrates.
  (b) "shm": positions/velocities/accelerations live in one zero-copy
      multiprocessing.shared_memory.SharedMemory block; p persistent worker
      processes integrate their own slice and synchronise with Barrier(p).
Both modes perform bit-identical floating-point operations per particle, so
their final-state SHA-256 digests must match.

Usage:  python3 task4_nbody_weak.py                # full run (4 p x 2 modes)
        python3 task4_nbody_weak.py --target 3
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
from multiprocessing import shared_memory

TASK = "task4"
HERE = os.path.dirname(os.path.abspath(__file__))
LOG_PATH = os.path.join(HERE, "logs", TASK + ".jsonl")
RUN_ID = "%d-%d" % (int(time.time()), os.getpid())

DT = 1e-3
EPS2 = 1e-4           # Plummer softening^2 (also makes the j == i term exactly 0)
STEPS_DEFAULT = 25
NFIELDS = 10          # x y z vx vy vz ax ay az m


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
# Physics (shared by both modes -> identical floating-point results)
# ----------------------------------------------------------------------------
def initial_state(n):
    rng = random.Random(int(worker_seed_hex("nbody-init"), 16))
    xs = array("d", (rng.random() for _ in range(n)))
    ys = array("d", (rng.random() for _ in range(n)))
    zs = array("d", (rng.random() for _ in range(n)))
    vx = array("d", (0.1 * (rng.random() - 0.5) for _ in range(n)))
    vy = array("d", (0.1 * (rng.random() - 0.5) for _ in range(n)))
    vz = array("d", (0.1 * (rng.random() - 0.5) for _ in range(n)))
    m = array("d", [1.0 / n] * n)
    return xs, ys, zs, vx, vy, vz, m


def accel_slice(xs, ys, zs, ms, lo, hi):
    """Accelerations of particles lo..hi-1 from all particles (lists in, lists out)."""
    sqrt = math.sqrt
    eps2 = EPS2
    pts = list(zip(xs, ys, zs, ms))
    ax, ay, az = [], [], []
    for i in range(lo, hi):
        xi, yi, zi = xs[i], ys[i], zs[i]
        sx = sy = sz = 0.0
        for xj, yj, zj, mj in pts:
            dx = xj - xi
            dy = yj - yi
            dz = zj - zi
            r2 = dx * dx + dy * dy + dz * dz + eps2
            inv = mj / (r2 * sqrt(r2))
            sx += dx * inv
            sy += dy * inv
            sz += dz * inv
        ax.append(sx)
        ay.append(sy)
        az.append(sz)
    return ax, ay, az


def kick(v, a, lo, hi, h):
    for i in range(lo, hi):
        v[i] = v[i] + h * a[i]


def drift(x, v, lo, hi, dt):
    for i in range(lo, hi):
        x[i] = x[i] + dt * v[i]


def state_digest(fields):
    h = hashlib.sha256()
    for f in fields:
        h.update(array("d", f).tobytes())
    return h.hexdigest()


def momentum(vx, vy, vz, m):
    return [math.fsum(a * b for a, b in zip(v, m)) for v in (vx, vy, vz)]


def bounds(n, p, k):
    return k * n // p, (k + 1) * n // p


# ----------------------------------------------------------------------------
# Mode (a): Pool.map, full coordinate arrays serialised every timestep
# ----------------------------------------------------------------------------
_MASSES = None


def _pool_init(masses):
    global _MASSES
    _MASSES = masses


def _pool_task(args):
    xs, ys, zs, lo, hi = args
    t0 = time.perf_counter_ns()
    ax, ay, az = accel_slice(xs, ys, zs, _MASSES, lo, hi)
    return lo, hi, ax, ay, az, os.getpid(), (time.perf_counter_ns() - t0) / 1e9


def _pool_rusage(_):
    time.sleep(0.05)
    return os.getpid(), rusage()


def run_ipc(p, n, steps):
    ch0, me0 = rusage(resource.RUSAGE_CHILDREN), rusage(resource.RUSAGE_SELF)
    t0 = time.perf_counter_ns()
    xs, ys, zs, vx, vy, vz, m = initial_state(n)
    ax, ay, az = array("d", bytes(8 * n)), array("d", bytes(8 * n)), array("d", bytes(8 * n))
    pool = mp.Pool(p, initializer=_pool_init, initargs=(m.tolist(),))
    pool.map(_ping, [0.05] * p, chunksize=1)
    t1 = time.perf_counter_ns()

    slices = [bounds(n, p, k) for k in range(p)]
    pids, t_ser, t_integrate, t_worker = set(), 0, 0, 0.0

    def compute_acc():
        nonlocal t_ser, t_worker
        ts = time.perf_counter_ns()
        X, Y, Z = xs.tolist(), ys.tolist(), zs.tolist()
        out = pool.map(_pool_task, [(X, Y, Z, lo, hi) for lo, hi in slices], chunksize=1)
        for lo, hi, a1, a2, a3, pid, tw in out:
            ax[lo:hi], ay[lo:hi], az[lo:hi] = array("d", a1), array("d", a2), array("d", a3)
            pids.add(pid)
            t_worker += tw
        t_ser += time.perf_counter_ns() - ts

    h = 0.5 * DT
    compute_acc()
    for _ in range(steps):
        ti = time.perf_counter_ns()
        for v, a in ((vx, ax), (vy, ay), (vz, az)):
            kick(v, a, 0, n, h)
        for x, v in ((xs, vx), (ys, vy), (zs, vz)):
            drift(x, v, 0, n, DT)
        t_integrate += time.perf_counter_ns() - ti
        compute_acc()
        ti = time.perf_counter_ns()
        for v, a in ((vx, ax), (vy, ay), (vz, az)):
            kick(v, a, 0, n, h)
        t_integrate += time.perf_counter_ns() - ti
    t2 = time.perf_counter_ns()
    digest = state_digest((xs, ys, zs, vx, vy, vz))
    mom = momentum(vx, vy, vz, m)
    t3 = time.perf_counter_ns()
    workers = [{"pid": pid, "rusage": ru} for pid, ru in pool.map(_pool_rusage, range(p), chunksize=1)]
    pool.close()
    pool.join()
    t4 = time.perf_counter_ns()
    ch1, me1 = rusage(resource.RUSAGE_CHILDREN), rusage(resource.RUSAGE_SELF)
    return {
        "parent_pid": os.getpid(), "worker_pids": sorted(pids),
        "distinct_workers": len(pids) == p, "workers": workers,
        "wall_ns": t3 - t0, "T_p_s": (t3 - t0) / 1e9,
        "t_setup_s": (t1 - t0) / 1e9, "t_parallel_s": (t2 - t1) / 1e9,
        "t_reduce_s": (t3 - t2) / 1e9, "t_shutdown_s": (t4 - t3) / 1e9,
        "t_ipc_roundtrip_s": t_ser / 1e9, "t_parent_integrate_s": t_integrate / 1e9,
        "t_worker_compute_sum_s": t_worker,
        "rusage_parent": rusage_delta(me0, me1), "rusage_children": rusage_delta(ch0, ch1),
        "digest": digest, "momentum": mom,
    }


# ----------------------------------------------------------------------------
# Mode (b): SharedMemory + Barrier(p)
# ----------------------------------------------------------------------------
def _attach(name):
    try:
        return shared_memory.SharedMemory(name=name, track=False)   # Python >= 3.13
    except TypeError:
        return shared_memory.SharedMemory(name=name)


def _shm_worker(name, n, p, k, steps, barrier, outq):
    t0 = time.perf_counter_ns()
    shm = _attach(name)
    buf = shm.buf.cast("d")
    v = [buf[f * n:(f + 1) * n] for f in range(NFIELDS)]
    X, Y, Z, VX, VY, VZ, AX, AY, AZ, M = v
    ms = M.tolist()
    lo, hi = bounds(n, p, k)
    h = 0.5 * DT
    t_wait = 0

    def compute_acc():
        a1, a2, a3 = accel_slice(X.tolist(), Y.tolist(), Z.tolist(), ms, lo, hi)
        for i, (q1, q2, q3) in enumerate(zip(a1, a2, a3), lo):
            AX[i], AY[i], AZ[i] = q1, q2, q3

    def wait():
        nonlocal t_wait
        tw = time.perf_counter_ns()
        barrier.wait()
        t_wait += time.perf_counter_ns() - tw

    compute_acc()
    wait()
    for _ in range(steps):
        kick(VX, AX, lo, hi, h); kick(VY, AY, lo, hi, h); kick(VZ, AZ, lo, hi, h)
        drift(X, VX, lo, hi, DT); drift(Y, VY, lo, hi, DT); drift(Z, VZ, lo, hi, DT)
        wait()                      # all positions updated
        compute_acc()
        wait()                      # all accelerations updated before anyone drifts again
        kick(VX, AX, lo, hi, h); kick(VY, AY, lo, hi, h); kick(VZ, AZ, lo, hi, h)
    t1 = time.perf_counter_ns()
    for mv in v:
        mv.release()
    buf.release()
    shm.close()
    outq.put({"worker_id": k, "pid": os.getpid(), "ppid": os.getppid(), "slice": [lo, hi],
              "t_compute_s": (t1 - t0) / 1e9, "t_barrier_wait_s": t_wait / 1e9,
              "rusage": rusage()})


def run_shm(p, n, steps):
    ch0, me0 = rusage(resource.RUSAGE_CHILDREN), rusage(resource.RUSAGE_SELF)
    t0 = time.perf_counter_ns()
    fields = initial_state(n)
    shm = shared_memory.SharedMemory(create=True, size=8 * NFIELDS * n)
    buf = shm.buf.cast("d")
    for f, arr in zip((0, 1, 2, 3, 4, 5, 9), fields):
        buf[f * n:(f + 1) * n] = arr
    barrier = mp.Barrier(p)
    outq = mp.Queue()
    procs = [mp.Process(target=_shm_worker, args=(shm.name, n, p, k, steps, barrier, outq))
             for k in range(p)]
    for pr in procs:
        pr.start()
    t1 = time.perf_counter_ns()
    workers = [outq.get() for _ in range(p)]
    for pr in procs:
        pr.join()
    t2 = time.perf_counter_ns()
    snap = [buf[f * n:(f + 1) * n].tolist() for f in range(NFIELDS)]
    digest = state_digest(snap[:6])
    mom = momentum(snap[3], snap[4], snap[5], snap[9])
    t3 = time.perf_counter_ns()
    buf.release()
    shm.close()
    shm.unlink()
    t4 = time.perf_counter_ns()
    ch1, me1 = rusage(resource.RUSAGE_CHILDREN), rusage(resource.RUSAGE_SELF)
    workers.sort(key=lambda w: w["worker_id"])
    return {
        "parent_pid": os.getpid(), "worker_pids": [w["pid"] for w in workers],
        "distinct_workers": len({w["pid"] for w in workers}) == p, "workers": workers,
        "exit_codes": [pr.exitcode for pr in procs],
        "wall_ns": t3 - t0, "T_p_s": (t3 - t0) / 1e9,
        "t_setup_s": (t1 - t0) / 1e9, "t_parallel_s": (t2 - t1) / 1e9,
        "t_reduce_s": (t3 - t2) / 1e9, "t_shutdown_s": (t4 - t3) / 1e9,
        "t_barrier_wait_max_s": max(w["t_barrier_wait_s"] for w in workers),
        "rusage_parent": rusage_delta(me0, me1), "rusage_children": rusage_delta(ch0, ch1),
        "digest": digest, "momentum": mom,
    }


# ----------------------------------------------------------------------------
# Calibration: N1 such that T1 (25 steps, one worker) ~ target
# ----------------------------------------------------------------------------
def calibrate(target, steps):
    probe_min = min(max(2.0, 0.02 * target), 0.25 * target)
    n = 100
    while True:
        xs, ys, zs, *_rest, m = initial_state(n)
        X, Y, Z, M = xs.tolist(), ys.tolist(), zs.tolist(), m.tolist()
        t0 = time.perf_counter_ns()
        for _ in range(2):
            accel_slice(X, Y, Z, M, 0, n)
        t = (time.perf_counter_ns() - t0) / 1e9
        append_log({"record": "calibration", "phase": "probe", "n": n, "evals": 2, "seconds": t})
        print(f"  probe  N={n:>7d}  {t:8.2f} s (2 force evaluations)")
        if t >= probe_min:
            break
        n = int(n * 1.5)
    c = t / (2 * n * n)
    n1 = max(8, int(math.sqrt(target / ((steps + 1) * c))))
    append_log({"record": "calibration", "phase": "result", "n": n1, "sec_per_pair": c})
    return n1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--target", type=float, default=160.0, help="target T1 seconds (default 160)")
    ap.add_argument("--steps", type=int, default=STEPS_DEFAULT)
    ap.add_argument("--ps", default="1,2,4,8")
    ap.add_argument("--n1", type=int, default=None, help="skip calibration: particles at p=1")
    a = ap.parse_args()
    ps = [int(x) for x in a.ps.split(",")]

    info = host_info()
    append_log({"record": "session", "host": info, "args": vars(a), "dt": DT, "eps2": EPS2})
    print(f"[{TASK}] host={info['hostname']} cpus={info['cpu_count']} run_id={RUN_ID}")

    if a.n1:
        n1 = a.n1
    else:
        print(f"[{TASK}] calibrating N1 for T1 ~ {a.target:.0f} s over {a.steps} steps ...")
        n1 = calibrate(a.target, a.steps)
    print(f"[{TASK}] N1 = {n1}")

    T1 = {}
    all_ok = True
    for p in ps:
        n = int(round(math.sqrt(p) * n1))
        digests = {}
        for mode, fn in (("ipc", run_ipc), ("shm", run_shm)):
            rec = fn(p, n, a.steps)
            if p == 1:
                T1[mode] = rec["T_p_s"]
            rec.update(gustafson_metrics(p, rec["T_p_s"], rec["t_setup_s"], rec["t_reduce_s"],
                                         T1.get(mode, rec["T_p_s"])))
            rec.update({"record": "trial", "mode": mode, "p": p, "trial": 1, "N1": n1, "N_p": n,
                        "steps": a.steps, "W1": n1 * n1, "W_p": n * n,
                        "w_ratio": (n * n) / (n1 * n1)})
            digests[mode] = rec["digest"]
            if mode == "shm":
                rec["hash_match_ipc_shm"] = digests["ipc"] == digests["shm"]
                all_ok &= rec["hash_match_ipc_shm"]
            append_log(rec)
            print(f"  p={p} N={n:>6d} {mode}  Tp={rec['T_p_s']:8.2f}s  setup={rec['t_setup_s']:.2f}s  "
                  f"a_p={rec['alpha_p']:.4f}  E={rec['E_weak']:.3f}  S={rec['S_scaled']:.3f}  "
                  f"digest={rec['digest'][:12]}")
        print(f"  p={p} hash match ipc==shm: {digests['ipc'] == digests['shm']}")
    print(f"[{TASK}] done -> {LOG_PATH}  (all hashes match: {all_ok})")
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
