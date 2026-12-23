"""Clock test: what does a higher clock limit bring, and how hot does the processor get?

The same fixed job at several limits: the voting maps of step 10 on 54 children, one process per
core, no graphics card and no model. For every limit the job runs again and again for --minutes.
Only the second half counts, because then the processor is as warm as it gets.

- The test goes from slow to fast and stops when a limit gets hotter than --max-temp.
- Every round must give the same groups to the last bit. If not, the processor makes mistakes at
  this clock (cooling, voltage or memory) and no result from it can be trusted.
- At the end the lowest limit with at least 97% of the top speed is set, until the next restart: the
  last few percent cost the most heat and power. After Ctrl+C the old limit is set again.

  python evals/bench_clock.py                       # 4.2, 4.6, 4.8 and 5.0 GHz, about 16 minutes
  python evals/bench_clock.py --limits 4.4,5.2 --minutes 3 --max-temp 85

Needs Linux and the sudo password (the limit and the power meter belong to root). Close other
programs first. Results for git: results/bench/clock_<time>.md and .json
"""
import argparse
import datetime as dt
import json
import multiprocessing as mp
import os
import signal
import statistics
import subprocess
import sys
import time
import zlib

import numpy as np

AGENTS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, AGENTS)
import machine  # noqa: E402
import movement_lab as lab  # noqa: E402

POWER = "/sys/class/powercap/intel-rapl:0"           # the name is the same on AMD
DATA = {}


def load():
    signal.signal(signal.SIGINT, signal.SIG_IGN)     # Ctrl+C is for the main program
    X, y, child = lab.load("rqa", os.path.join(AGENTS, "data", "movement_dev.npz"))
    X, te = lab.own_scale(X, child), lab.folds(child, 1)[0]
    DATA["fold"] = lab.standardize(X[np.setdiff1d(np.arange(len(y)), te)], X[te])


def job(seed):
    """One fixed piece of work. Returns a fingerprint of the groups."""
    a, b = lab.vote_links(*DATA["fold"], seed, maps=30, size=8, passes=100)
    return zlib.crc32(np.concatenate([a, b]).astype(np.int64).tobytes())


def energy():
    """Joules the processor has used so far, or None. Only root may read it."""
    if not os.path.exists(f"{POWER}/energy_uj"):
        return None
    try:
        return int(machine.as_root(["cat", f"{POWER}/energy_uj"])) / 1e6
    except (OSError, ValueError, subprocess.CalledProcessError):
        return None


def watts(before, after, seconds):
    if before is None or after is None:
        return None
    if after < before:                               # the meter starts again at zero every few minutes
        after += int(machine.read(f"{POWER}/max_energy_range_uj") or 0) / 1e6
    return round((after - before) / seconds) if after > before else None


def one_limit(pool, ghz, jobs, minutes, too_hot=95):
    """Runs the job at one limit. Returns (row of the table, the fingerprints of every round)."""
    machine.set_limit(ghz)
    t0, times, prints, half = time.time(), [], [], None
    with machine.Watch(every=2) as watch:
        while time.time() - t0 < 60 * minutes or len(times) < 2:
            if half is None and time.time() - t0 >= 30 * minutes:
                half, joules, since = len(times), energy(), time.time()
            t = time.time()
            prints.append(pool.map(job, range(jobs), chunksize=1))
            times.append(time.time() - t)
            now = watch.mean(10)["temp"]
            print(f"\r{ghz} GHz: {len(times)} rounds, {times[-1]:.2f} s, {now or '?'} °C   ", end="", flush=True)
            if now and now >= too_hot:
                break
        if half is None or half == len(times):       # it was stopped early: only the last round counts
            half, joules, since = len(times) - 1, None, t
        seconds = time.time() - since
        heat, power = watch.mean(seconds), watts(joules, energy() if joules else None, seconds)
    print()
    return {"limit_ghz": ghz, "clock_ghz": heat["clock"], "round_s": round(statistics.median(times[half:]), 3), "rounds": len(times),
            "temp_c": heat["temp"], "hottest_c": heat["hottest"], "watts": power}, prints


def table(rows):
    """Markdown. The speed is compared with the first limit."""
    L = ["| Limit | Real clock | One round | Speed | Temperature, mean (highest) | Power | Same groups |", "|---|---|---|---|---|---|---|"]
    return L + [f"| {r['limit_ghz']} GHz | {r['clock_ghz'] or '?'} GHz | {r['round_s']:.2f} s | {rows[0]['round_s'] / r['round_s']:.2f} | "
                f"{r['temp_c'] or '?'} °C ({r['hottest_c'] or '?'}) | {r['watts'] or '?'} W | "
                f"{'yes' if r['same_groups'] else '**NO**'} |" for r in rows]


def fine(r, max_temp):
    return r["same_groups"] and r["temp_c"] is not None and r["temp_c"] <= max_temp


def choose(rows, max_temp, enough=0.97):
    """The lowest limit that is fine and has nearly the top speed, or None."""
    good = [r for r in rows if fine(r, max_temp)]
    top = min((r["round_s"] for r in good), default=0)
    return next((r["limit_ghz"] for r in good if r["round_s"] * enough <= top), None)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--limits", default="4.2,4.6,4.8,5.0", help="GHz")
    ap.add_argument("--minutes", type=float, default=4, help="per limit; the second half counts")
    ap.add_argument("--max-temp", type=float, default=88, help="highest mean temperature that is fine (a busy graphics card adds a little)")
    ap.add_argument("--processes", type=int, default=machine.cores())
    ap.add_argument("--jobs", type=int, default=6, help="jobs per process in one round")
    ap.add_argument("--out", default=os.path.join(AGENTS, "results", "bench"))
    a = ap.parse_args()
    limits, before = sorted(float(x) for x in a.limits.split(",")), machine.limit_ghz()
    if before is None:
        raise SystemExit("This machine has no clock limit. The test needs Linux on real hardware (the PC).")
    if machine.temperature() is None:
        raise SystemExit("No temperature sensor found (k10temp). Without it nobody would notice the heat.")
    print(f"{a.processes} processes, {a.minutes:g} minutes per limit. The limit was {before} GHz.")
    os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")          # one process per core, no threads inside
    rows, want, now = [], None, before
    try:
        with mp.get_context("spawn").Pool(a.processes, initializer=load) as pool:
            for ghz in limits:
                row, prints = one_limit(pool, ghz, a.processes * a.jobs, a.minutes)
                want = want or prints[0]
                rows.append({**row, "same_groups": all(p == want for p in prints)})
                if not fine(rows[-1], a.max_temp):
                    break
        now = choose(rows, a.max_temp) or limits[0]
    finally:
        machine.set_limit(now)
    when, last = dt.datetime.now(), rows[-1]
    cpu = next((x.split(":")[1].strip() for x in machine.read("/proc/cpuinfo").splitlines() if x.startswith("model name")), "unknown processor")
    L = [f"# Clock test {when:%Y-%m-%d %H:%M}", "", f"{cpu}, {a.processes} processes, {a.minutes:g} minutes per limit, the second half counts. One round: "
         f"{a.processes * a.jobs} times the voting maps of step 10 (30 maps, 8 x 8 nodes, 100 passes) on one fold.", "", *table(rows), ""]
    if not last["same_groups"]:
        L += [f"**At {last['limit_ghz']} GHz the same job gave different groups. The processor makes mistakes there. Do not use this clock.**", ""]
    elif not fine(last, a.max_temp):
        L += [f"{last['limit_ghz']} GHz was hotter than {a.max_temp:g} °C, so the test stopped there.", ""]
    if len(rows) > 1 and rows[-2]["round_s"] < 1.01 * last["round_s"]:
        L += [f"{last['limit_ghz']} GHz is not faster than {rows[-2]['limit_ghz']} GHz: the processor is at its power or heat limit.", ""]
    L += [f"Set now: **{now} GHz**, the lowest limit with at least 97% of the top speed. A restart removes it. To set it again: `python machine.py --limit {now}`", ""]
    os.makedirs(a.out, exist_ok=True)
    name = os.path.join(a.out, f"clock_{when:%Y%m%d-%H%M%S}")
    for end, text in ((".md", "\n".join(L)), (".json", json.dumps({"date": when.isoformat(timespec="seconds"), "cpu": cpu, "processes": a.processes, "minutes": a.minutes,
                                                                  "jobs": a.jobs, "max_temp": a.max_temp, "set": now, "rows": rows}, indent=1) + "\n")):
        with open(name + end, "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
    print("\n" + "\n".join(L[2:]) + f"\nSaved: {name}.md")


if __name__ == "__main__":
    main()
