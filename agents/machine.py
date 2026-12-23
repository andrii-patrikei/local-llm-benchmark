"""Clock limit, real clock and temperature of the processor. Run times mean little without them.

The PC gets too hot at full speed, so its processor runs with a clock limit. The limit changes
from day to day, and a restart removes it. So every run saves it next to its times
(code_version in step5_agent.py), and step 10 also notes the real clock and the temperature.

  python machine.py               # what is it now?
  python machine.py --limit 4.6   # set the limit in GHz, asks for the sudo password

evals/bench_clock.py measures what a limit costs and brings. Linux only: on Windows every
value is None and nothing is saved.
"""
import argparse
import glob
import os
import statistics
import subprocess
import threading
import time

CPU, SENSORS, STAT = "/sys/devices/system/cpu", "/sys/class/hwmon", "/proc/stat"
CHIPS = ("k10temp", "zenpower", "coretemp")          # AMD, AMD, Intel


def read(path):
    try:
        with open(path) as f:
            return f.read().strip()
    except OSError:
        return ""


def clocks(name):
    """{thread: GHz} for scaling_max_freq, scaling_cur_freq or cpuinfo_max_freq."""
    values = {os.path.basename(os.path.dirname(os.path.dirname(p))): read(p) for p in glob.glob(f"{CPU}/cpu[0-9]*/cpufreq/{name}")}
    return {k: int(v) / 1e6 for k, v in values.items() if v.isdigit()}


def work():
    """{thread: (ticks of work, all ticks) since the machine was started}"""
    rows = [x.split() for x in read(STAT).splitlines() if x.startswith("cpu") and not x.startswith("cpu ")]
    ticks = {r[0]: [int(x) for x in r[1:9]] for r in rows}
    return {k: (sum(v) - v[3] - v[4], sum(v)) for k, v in ticks.items()}          # 3 and 4: idle, waiting for the disk


def limit_ghz():
    """The clock limit, or None where it is unknown. Without a limit: the highest clock of the processor."""
    v = clocks("scaling_max_freq")
    return round(max(v.values()), 2) if v else None


def clock_ghz(before):
    """The real clock of the threads that worked nearly all the time since `before`, an earlier work().
    None if there was no such thread: an idle one says nothing about the clock under load."""
    now, busy = work(), []
    for k, ghz in clocks("scaling_cur_freq").items():
        did, all_ticks = (now.get(k, (0, 0))[i] - before.get(k, (0, 0))[i] for i in (0, 1))
        if all_ticks > 0 and did >= 0.8 * all_ticks:
            busy.append(ghz)
    return round(sum(busy) / len(busy), 2) if busy else None


def temperature():
    """The hottest sensor of the processor in degrees Celsius, or None."""
    for d in glob.glob(f"{SENSORS}/hwmon*"):
        if read(f"{d}/name") in CHIPS:
            v = [int(x) / 1000 for x in map(read, glob.glob(f"{d}/temp*_input")) if x.lstrip("-").isdigit()]
            if v:
                return round(max(v), 1)
    return None


def cores():
    """Real cores, without the second thread of each."""
    pairs = {read(p) for p in glob.glob(f"{CPU}/cpu[0-9]*/topology/thread_siblings_list")} - {""}
    return len(pairs) or max(1, (os.cpu_count() or 2) // 2)


def as_root(cmd, text=None):
    """Runs a command as root and returns what it prints. Asks for the password when needed."""
    sudo = [] if hasattr(os, "geteuid") and os.geteuid() == 0 else ["sudo"]
    return subprocess.run(sudo + cmd, input=text, stdout=subprocess.PIPE, text=True, check=True).stdout


def set_limit(ghz):
    files = glob.glob(f"{CPU}/cpu[0-9]*/cpufreq/scaling_max_freq")
    if not files:
        raise SystemExit("The clock limit of this machine cannot be set (Linux only).")
    if not 1 <= ghz <= 6:
        raise SystemExit(f"{ghz} GHz makes no sense. Example: --limit 4.6")
    as_root(["tee", *files], f"{round(ghz * 1e6)}\n")


class Watch:
    """Notes clock and temperature every few seconds, in the background.

    With warn_at it says so when the processor stays that hot for a minute, at most every ten minutes."""

    def __init__(self, every=5.0, warn_at=None):
        self.every, self.warn_at, self.rows, self.warned = every, warn_at, [], 0.0
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self.run, daemon=True)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.stop.set()
        self.thread.join()

    def run(self):
        before = work()
        while not self.stop.is_set():
            t = temperature()
            if t is not None:
                self.rows.append((time.time(), clock_ghz(before), t))
                self.check()
            before = work()
            self.stop.wait(self.every)

    def check(self):
        now = time.time()
        minute = [t for when, _, t in self.rows if when > now - 60]
        if self.warn_at and now - self.warned > 600 and now - self.rows[0][0] >= 60 and sum(minute) / len(minute) >= self.warn_at:
            self.warned = now
            print(f"[machine] The processor has been at {sum(minute) / len(minute):.0f} °C for a minute (limit {limit_ghz()} GHz). "
                  f"Cooler: python machine.py --limit {max(1.0, (limit_ghz() or 5) - 0.3):.1f}", flush=True)

    def mean(self, seconds=None):
        """{clock (median), temp (mean), hottest} over the last seconds (at least one value), or over everything. None where nothing is known."""
        rows = [r for r in self.rows if seconds is None or r[0] > time.time() - seconds] or self.rows[-1:]
        if not rows:
            return {"clock": None, "temp": None, "hottest": None}
        clock = [c for _, c, _ in rows if c]
        return {"clock": round(statistics.median(clock), 2) if clock else None, "temp": round(sum(r[2] for r in rows) / len(rows), 1),
                "hottest": max(r[2] for r in rows)}

    def text(self):
        """One sentence for a summary, empty where nothing is known."""
        m, limit = self.mean(), limit_ghz()
        if limit is None and m["temp"] is None:
            return ""
        return (f"Processor: limit {limit or '?'} GHz" + (f", really {m['clock']} GHz under load" if m["clock"] else "")
                + (f", {m['temp']:.0f} °C on average, {m['hottest']:.0f} °C at most" if m["temp"] is not None else "") + ".")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--limit", type=float, default=None, metavar="GHZ", help="set the clock limit, for example 4.6. A restart removes it")
    a = ap.parse_args()
    if a.limit:
        set_limit(a.limit)
    limit, top = limit_ghz(), clocks("cpuinfo_max_freq")
    if limit is None:
        return print("Clock and temperature are unknown here (Linux only).")
    before = work()
    time.sleep(0.5)
    clock = clock_ghz(before)
    print(f"Limit {limit} GHz" + (" (no limit is set)" if top and limit >= round(max(top.values()), 2) else "")
          + f", {f'{clock} GHz under load' if clock else 'idle'}, {temperature()} °C, {cores()} cores.")


if __name__ == "__main__":
    main()
