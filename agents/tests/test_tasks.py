"""Tasks are self-contained and the agent picks the right one."""
import json
import os

import numpy as np
import pytest

import fractal_lab as fl
import step5_agent
from conftest import AGENTS, tool_call
from tasks import list_tasks, load_task


def test_tasks_load_and_are_complete():
    assert {"som_iris", "fractals"} <= set(list_tasks())
    for name in list_tasks():
        t = load_task(name)
        assert t.context.strip() and t.api.strip() and t.coder_notes.strip()
        assert t.files and all(os.path.exists(f) for f in t.files)
        assert t.lab_module and any(f.endswith(t.lab_module + ".py") for f in t.files)
        if name != "movement_own":                                         # that one stands on movement and has no claims of its own
            assert json.load(open(t.evals))["task"] == name
        assert t.research_angles


def test_a_task_can_stand_on_another_one():
    own, base = load_task("movement_own"), load_task("movement")
    assert own.api == base.api and own.context != base.context and "compared with itself" in own.context.lower()
    assert own.improve["scale"] == "own" and base.improve["scale"] == "all" and own.improve["keep"] != base.improve["keep"]


def test_unknown_task_is_a_clear_error():
    with pytest.raises(SystemExit):
        load_task("no_such_task")


def test_task_notes_go_into_v6_prompt_only():
    som, fr = load_task("som_iris"), load_task("fractals")
    text, _, h1 = step5_agent.load_system_prompt(step5_agent.DEFAULT_PROMPT, 60, 12, som)
    assert "QE 0.3706" in text and "som_lab draws" in text
    text2, _, h2 = step5_agent.load_system_prompt(step5_agent.DEFAULT_PROMPT, 60, 12, fr)
    assert "escape_count(1, 0, 500) must be 3" in text2 and "QE 0.3706" not in text2
    assert h1 != h2
    old, _, _ = step5_agent.load_system_prompt(
        os.path.join(AGENTS, "prompts", "coder_agent_v5.3.md"), 60, 12, som)
    assert "Task notes" not in old          # older prompts stay exactly as they were


def test_generic_prompt_has_no_som_words():
    text = open(os.path.join(AGENTS, "prompts", "coder_agent_v6.0.md")).read()
    for word in ("som_lab", "iris", "QE 0.3706", "Self-Organizing"):
        assert word not in text


def test_fractal_lab_hand_checked_points():
    assert fl.escape_count(0, 0, 100) == 100
    assert fl.escape_count(-1, 0, 100) == 100          # period 2
    assert fl.escape_count(1, 0, 100) == 3             # 0, 1, 2, 5
    assert fl.escape_count(2, 0, 100) == 2             # 0, 2, 6
    assert fl.escape_count(-2, 0, 100) == 100          # |z| stays exactly 2, rule is > 2
    assert fl.escape_count_decimal("1", "0", 100) == 3


def test_fractal_grid_matches_point_loop():
    rng = np.random.default_rng(1)
    pts = rng.uniform([-2, -1.25], [0.5, 1.25], (200, 2))
    g = fl.escape_grid(np.zeros(200), np.zeros(200), pts[:, 0], pts[:, 1], 200)
    s = [fl.escape_count(x, y, 200) for x, y in pts]
    assert np.array_equal(g, s)


def test_fractal_grid_layout():
    img = fl.mandelbrot(-2, 0.5, -1.25, 1.25, 11, 11, 50)
    assert img.shape == (11, 11)
    assert img[5, 4] == fl.escape_count(-1.0, 0.0, 50)      # row = imaginary, col = real
    re, im = fl.grid(-2, 0.5, -1.25, 1.25, 11, 11)
    assert re[0, 0] == -2 and im[0, 0] == -1.25 and im[-1, 0] == 1.25


def test_float32_really_is_single_precision():
    v = fl.zoom_view(-0.743643887037151, 0.131825904205330, 1e-5)
    a = fl.mandelbrot(*v, 40, 40, 300, np.float64)
    b = fl.mandelbrot(*v, 40, 40, 300, np.float32)
    assert (a != b).mean() > 0.2


def test_agent_runs_the_fractal_task(fake_server, config_file, tmp_path):
    steps = [("run_python", {"code": "import fractal_lab as f; print(f.escape_count(1, 0, 500))"}),
             ("submit_verdict", {"verdict": "SUPPORTED", "evidence": "escape count 3"})]

    def reply(body, srv):
        if "tools" not in body:
            return {"role": "assistant", "content": '{"status": "OK", "issues": []}'}
        i = srv.state.get("c", 0)
        srv.state["c"] = i + 1
        return tool_call(*steps[min(i, 1)], i)
    with fake_server(reply) as srv:
        config_file(srv.url)
        from test_agent import run_agent
        rec, out, run_dir = run_agent(tmp_path, ["--task", "fractals"])
        first = [r for r in srv.requests if "tools" in r][0]["messages"]
    assert rec["task"] == "fractals" and rec["result"]["verdict"] == "SUPPORTED"
    assert os.path.exists(os.path.join(run_dir, "fractal_lab.py"))
    assert not os.path.exists(os.path.join(run_dir, "som_lab.py"))
    assert "Module fractal_lab" in first[1]["content"]
    assert "escape_count(1, 0, 500) must be 3" in first[0]["content"]
    assert "3" in open(os.path.join(run_dir, "scripts", "step01_output.txt")).read()


def test_fractal_answer_key_still_holds():
    """The expected verdicts in evals/fractals_v1.json, recomputed (about 5 s)."""
    C = (-0.743643887037151, 0.131825904205330)
    assert fl.escape_count(-1, 0, 10000) == 10000                         # minus1_inside
    assert fl.escape_count(0.26, 0, 1000) == 30                           # cusp_026
    assert fl.escape_count(-2, 0, 1000) == 1000                           # minus2_boundary
    assert fl.escape_count(-0.75, 0.01, 1000) == 315                      # neck_above_300
    a100, a1000 = fl.area_estimate(100, 600), fl.area_estimate(1000, 600)
    assert a1000 < a100 and abs(a1000 - 1.5066) / 1.5066 < 0.01           # area items
    img = fl.mandelbrot(*fl.FULL_VIEW, 401, 401, 300)
    assert int((img != img[::-1]).sum()) == 2                             # symmetry_exact
    v = fl.zoom_view(*C, 1e-2)
    agree = (fl.mandelbrot(*v, 200, 200, 500) == fl.mandelbrot(*v, 200, 200, 500, np.float32)).mean()
    assert agree < 0.95                                                   # float32_shallow_95
    c, z, back = complex(-0.1225611668766536, 0.7448617666197442), 0j, []
    for n in range(1, 13):
        z = z * z + c
        if n % 3 == 0:
            back.append(abs(z))
    assert max(back) < 1e-6                                               # period3_orbit
    share = fl.inside_share(fl.julia(0, 0, -2, 2, -2, 2, 401, 401, 200), 200)
    assert abs(share - np.pi / 16) / (np.pi / 16) < 0.01                  # julia0_disk


def test_findings_reach_researchers_but_not_evals():
    t = load_task("som_iris")
    assert "Established findings" in t.findings and "Established findings" not in t.context
    assert "Established findings" in step5_agent.task_intro(t)
    assert "Established findings" not in step5_agent.task_intro(t, findings=False)
    assert "Baseline results" in step5_agent.task_intro(t, findings=False)
    import evals.run_eval as ev
    seen = []

    class Done:
        returncode = 0
    import tempfile
    from unittest import mock
    with mock.patch.object(ev.subprocess, "run", lambda cmd, **k: seen.append(cmd) or Done()):
        for show in (False, True):
            ev.run_item({"id": "x", "hypothesis": "h", "accept": ["REJECTED"], "best": "REJECTED"},
                        1, tempfile.mkdtemp(), [], 5, findings=show)
    assert "--no-findings" in seen[0] and "--no-findings" not in seen[1]
