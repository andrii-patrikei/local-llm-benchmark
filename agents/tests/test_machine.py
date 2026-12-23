"""machine.py and the clock test, on a made-up processor in a temporary folder."""
import json
import sys
import time

import pytest

import machine
from step5_agent import code_version

sys.path.insert(0, f"{machine.os.path.dirname(machine.__file__)}/evals")
import bench_clock  # noqa: E402


@pytest.fixture
def pc(tmp_path, monkeypatch):
    """Four threads on two cores. The temperature follows the limit, as set by heat[GHz]."""
    cpu, chip, power = tmp_path / "cpu", tmp_path / "hwmon" / "hwmon3", tmp_path / "rapl"
    for i in range(4):
        (cpu / f"cpu{i}" / "cpufreq").mkdir(parents=True)
        (cpu / f"cpu{i}" / "topology").mkdir()
        (cpu / f"cpu{i}" / "topology" / "thread_siblings_list").write_text(f"{i % 2},{i % 2 + 2}\n")
        for name, v in (("scaling_max_freq", 5750000), ("cpuinfo_max_freq", 5750000), ("scaling_cur_freq", 5600000 if i < 2 else 600000)):
            (cpu / f"cpu{i}" / "cpufreq" / name).write_text(f"{v}\n")
    chip.mkdir(parents=True)
    power.mkdir()
    (chip / "name").write_text("k10temp\n")
    (chip / "temp1_input").write_text("41250\n")
    (chip / "temp3_input").write_text("39000\n")
    (tmp_path / "hwmon" / "hwmon1").mkdir()
    (tmp_path / "hwmon" / "hwmon1" / "name").write_text("nvme\n")
    (tmp_path / "hwmon" / "hwmon1" / "temp1_input").write_text("99000\n")
    (power / "energy_uj").write_text("5000000\n")
    monkeypatch.setattr(machine, "CPU", str(cpu))
    monkeypatch.setattr(machine, "SENSORS", str(tmp_path / "hwmon"))
    monkeypatch.setattr(machine, "STAT", str(tmp_path / "stat"))
    monkeypatch.setattr(bench_clock, "POWER", str(power))
    ticks, read = [0], machine.read

    def growing(path):
        """The first two threads work all the time, the others 1 tick in 100."""
        if path == machine.STAT:
            ticks[0] += 100
            n = ticks[0]
            return "cpu  1 1 1 1 0 0 0 0 0 0\n" + "".join(f"cpu{i} {n if i < 2 else n // 100} 0 0 {0 if i < 2 else n - n // 100} 0 0 0 0 0 0\n" for i in range(4)) + "intr 5\n"
        return read(path)
    monkeypatch.setattr(machine, "read", growing)
    heat = {4.2: 61, 4.6: 74, 4.8: 86, 5.0: 93}

    def as_root(cmd, text=None):
        if cmd[0] == "tee":
            for p in cmd[1:]:
                open(p, "w").write(text)
            ghz = int(text) / 1e6
            for i in range(2):
                (cpu / f"cpu{i}" / "cpufreq" / "scaling_cur_freq").write_text(text)
            (chip / "temp1_input").write_text(f"{heat.get(ghz, 40) * 1000}\n")
            return text
        used = int((power / "energy_uj").read_text()) + 90_000_000
        (power / "energy_uj").write_text(str(used))
        return str(used)
    monkeypatch.setattr(machine, "as_root", as_root)
    return tmp_path


def test_clock_and_temperature_are_read(pc, capsys, monkeypatch):
    assert (machine.limit_ghz(), machine.clock_ghz(machine.work()), machine.temperature(), machine.cores()) == (5.75, 5.6, 41.2, 2)
    assert machine.clock_ghz({}) == 5.6                                     # the idle threads at 0.6 GHz do not count
    monkeypatch.setattr(sys, "argv", ["x"])
    machine.main()
    assert "Limit 5.75 GHz (no limit is set)" in capsys.readouterr().out
    monkeypatch.setattr(sys, "argv", ["x", "--limit", "4.6"])
    machine.main()
    assert "Limit 4.6 GHz, 4.6 GHz under load, 74.0 °C, 2 cores." in capsys.readouterr().out
    monkeypatch.setattr(machine, "work", lambda: {"cpu0": (5, 100)})        # nobody works: the clock is not known, and not 0.6
    machine.main()
    assert "Limit 4.6 GHz, idle, 74.0 °C" in capsys.readouterr().out
    assert code_version()["clock_limit_ghz"] == 4.6                         # so it is saved with every result
    with pytest.raises(SystemExit, match="makes no sense"):
        machine.set_limit(4600)


def test_nothing_is_claimed_where_nothing_is_known(tmp_path, monkeypatch):
    """Windows, or a cloud machine such as GitHub Actions."""
    monkeypatch.setattr(machine, "CPU", str(tmp_path))
    monkeypatch.setattr(machine, "SENSORS", str(tmp_path))
    monkeypatch.setattr(machine, "STAT", str(tmp_path / "none"))
    assert machine.limit_ghz() is None and machine.clock_ghz(machine.work()) is None and machine.temperature() is None and machine.cores() >= 1
    assert "clock_limit_ghz" not in code_version()
    with machine.Watch(every=0.01) as w:
        time.sleep(0.05)
    assert w.text() == ""
    with pytest.raises(SystemExit):
        machine.set_limit(5.0)


def test_watch_notes_the_heat_and_warns_once(pc, capsys):
    machine.set_limit(5.0)
    with machine.Watch(every=0.01, warn_at=90) as w:
        time.sleep(0.1)
        w.rows.insert(0, (time.time() - 70, 5.0, 91.0))                     # as if it had been hot for more than a minute
        time.sleep(0.1)
    assert w.text() == "Processor: limit 5.0 GHz, really 5.0 GHz under load, 93 °C on average, 93 °C at most."
    out = capsys.readouterr().out
    assert out.count("has been at 93 °C") == 1 and "--limit 4.7" in out


class Pool:
    """Does the work at once. From `wrong` GHz on it makes a mistake."""
    wrong = 9

    def __init__(self, *_, **__):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *_):
        pass

    def map(self, f, seeds, chunksize=1):
        time.sleep(0.2 / machine.limit_ghz())
        return [s + (machine.limit_ghz() >= self.wrong) for s in seeds]


def run(tmp_path, monkeypatch, *args):
    for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
        monkeypatch.setenv(k, "1")
    monkeypatch.setattr(sys, "argv", ["x", "--minutes", "0.002", "--out", str(tmp_path / "bench"), *args])
    bench_clock.main()
    f = next((tmp_path / "bench").glob("*.json"))
    return json.loads(f.read_text()), f.with_suffix(".md").read_text()


def rows(*seconds, temp=(63, 76, 82, 84), wrong=()):
    return [{"limit_ghz": g, "round_s": s, "temp_c": t, "same_groups": g not in wrong} for g, s, t in zip((4.2, 4.6, 4.8, 5.0), seconds, temp)]


def test_the_lowest_limit_with_nearly_the_top_speed_is_taken():
    measured = 11.09, 10.19, 9.93, 9.90                                     # the PC on Dec 22: at its power limit from 4.8 GHz on
    assert bench_clock.choose(rows(*measured), 88) == 4.6
    assert bench_clock.choose(rows(11.0, 10.0, 9.6, 9.2), 88) == 5.0        # every step helps
    assert bench_clock.choose(rows(11.0, 10.0, 9.6, 9.2), 83) == 4.8        # 5.0 GHz gets too hot
    assert bench_clock.choose(rows(*measured, wrong=(4.6,)), 88) == 4.8
    assert bench_clock.choose(rows(*measured, temp=(90, 91, 92, 93)), 88) is None


def test_clock_test_stops_at_the_limit_that_gets_too_hot(pc, monkeypatch):
    monkeypatch.setattr(bench_clock.mp, "get_context", lambda _: type("C", (), {"Pool": Pool}))
    got, text = run(pc, monkeypatch)
    assert [r["limit_ghz"] for r in got["rows"]] == [4.2, 4.6, 4.8, 5.0] and [r["temp_c"] for r in got["rows"]] == [61, 74, 86, 93]
    assert got["set"] == machine.limit_ghz() and got["set"] in (4.6, 4.8)       # the made-up times are not exact
    assert all(r["same_groups"] and r["watts"] and r["clock_ghz"] == r["limit_ghz"] for r in got["rows"])
    assert "| 4.2 GHz | 4.2 GHz |" in text and "| 1.00 | 61.0 °C (61.0) |" in text and "5.0 GHz was hotter than 88 °C" in text
    assert f"`python machine.py --limit {got['set']}`" in text


def test_clock_test_notices_a_processor_that_makes_mistakes(pc, monkeypatch):
    monkeypatch.setattr(bench_clock.mp, "get_context", lambda _: type("C", (), {"Pool": Pool}))
    monkeypatch.setattr(Pool, "wrong", 4.6)
    got, text = run(pc, monkeypatch)
    assert [r["same_groups"] for r in got["rows"]] == [True, False] and got["set"] == machine.limit_ghz() == 4.2
    assert "**NO**" in text and "Do not use this clock" in text


def test_clock_test_sets_the_old_limit_again_when_it_is_stopped(pc, monkeypatch):
    class Stopped(Pool):
        def map(self, *_, **__):
            raise KeyboardInterrupt
    machine.set_limit(4.4)
    monkeypatch.setattr(bench_clock.mp, "get_context", lambda _: type("C", (), {"Pool": Stopped}))
    with pytest.raises(KeyboardInterrupt):
        run(pc, monkeypatch)
    assert machine.limit_ghz() == 4.4


def test_the_real_job_gives_the_same_groups_in_every_process(pc, monkeypatch):
    got, _ = run(pc, monkeypatch, "--limits", "4.2", "--processes", "2", "--jobs", "1")
    assert got["rows"][0]["same_groups"] and got["rows"][0]["rounds"] >= 2 and got["rows"][0]["round_s"] > 0.05
