"""evals/plot_exam.py: the pictures, the code check, and the counting with a model that sees everything and one that is blind."""
import base64
import json
import sys

import pytest

pytest.importorskip("matplotlib")
import llm  # noqa: E402
from evals import plot_exam as p  # noqa: E402

N = len(p.EXAM)


@pytest.fixture(scope="module")
def code():
    return p.by_code()


@pytest.fixture(scope="module")
def pictures():
    out = {}
    for n in range(N):
        for good in (False, True):
            fig, text = p.draw(n, good)
            out[n, good] = (p.picture(fig), text)
            p.plt.close(fig)
    return out


def test_every_mistake_changes_the_picture_and_the_good_twins_are_good(code, pictures):
    assert N == 24 and {k for _, _, k in p.EXAM} == set(p.KINDS) and len({m for _, m, _ in p.EXAM}) == N
    assert len({png for png, _ in pictures.values()}) == 2 * N                                   # no two pictures are the same
    for n in range(N):
        assert pictures[n, True][1] == pictures[n, False][1], p.EXAM[n]                          # the text must not give it away
        assert code[n, True] == [], p.EXAM[n]
    found = {p.EXAM[n][1] for n in range(N) if code[n, False]}
    assert found == {"long names", "title cut off", "one line hides another", "legend on the data", "points hide each other", "row names cut off", "texts on each other"}


def run(monkeypatch, fake_server, config_file, tmp_path, reply, vision=True):
    monkeypatch.setattr(p, "RESULTS", str(tmp_path))
    monkeypatch.setattr(llm.Model, "server_info", lambda self: {"model_path": "/m/Eagle-30B-IQ3_XXS-00001-of-00002.gguf", "modalities": {"vision": vision}})
    monkeypatch.setattr(sys, "argv", ["x", "--jobs", "2"])
    with fake_server(reply) as srv:
        config_file(srv.url)
        p.main()
        return srv.requests


def test_a_model_with_good_eyes_and_a_blind_one(monkeypatch, fake_server, config_file, tmp_path, capsys, pictures):
    known = {base64.b64encode(png).decode(): key for key, (png, _) in pictures.items()}

    def eagle(body, srv):
        n, good = known[body["messages"][1]["content"][1]["image_url"]["url"].split(",", 1)[1]]
        return {"role": "assistant", "content": json.dumps({"seen": "x", "ok": good, "kind": "none" if good else p.EXAM[n][2], "mistake": "" if good else p.EXAM[n][1]})}
    asked = run(monkeypatch, fake_server, config_file, tmp_path, eagle)
    assert len(asked) == 2 * N and not any(m in json.dumps([a["messages"][1]["content"][0] for a in asked]) for _, m, _ in p.EXAM)
    text = capsys.readouterr().out
    assert "| Eagle-30B-IQ3_XXS | **24 of 24** | 24 | 17 of 17 | 0 of 24 | 24 of 24 |" in text and "**Eagle-30B-IQ3_XXS: worth it.**" in text and "WRONG" not in text
    (folder,) = tmp_path.glob("plots_v1_*_Eagle-30B-IQ3_XXS")
    folder.rename(tmp_path / "plots_v1_20261223-000000_Eagle-30B-IQ3_XXS")

    def mole(body, srv):
        srv.state["n"] = n = srv.state.get("n", 0) + 1
        return {"role": "assistant", "content": "I cannot see" if n == 1 else '{"ok": true, "kind": "none"}'}
    run(monkeypatch, fake_server, config_file, tmp_path, mole)
    text = capsys.readouterr().out
    assert "| **0 of 24** | 0 | 0 of 17 | 0 of 24 | 7 of 24 |" in text and "not worth it.** 1 answers could not be read." in text and "**24 of 24**" in text      # both models in one table


def test_a_model_without_eyes_is_not_asked(monkeypatch, fake_server, config_file, tmp_path):
    with pytest.raises(SystemExit, match="cannot see"):
        run(monkeypatch, fake_server, config_file, tmp_path, lambda b, s: {"role": "assistant", "content": ""}, vision=False)
