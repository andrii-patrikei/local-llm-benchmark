"""The agent's tools: running code, reading files, images, limits."""
import json
import os

from step5_agent import Toolbox, cut


def box(run_dir, **kw):
    return Toolbox(run_dir, timeout=kw.pop("timeout", 30), sandbox_mode="none", **kw)


def test_run_python_ok_and_som_lab_importable(run_dir):
    b = box(run_dir)
    text, info = b.run_python("import som_lab; X, Xz, y = som_lab.load_iris(); print(Xz.shape)")
    assert info["exit_code"] == 0 and "(150, 4)" in text
    assert os.path.exists(os.path.join(run_dir, "scripts", "step01.py"))
    assert os.path.exists(os.path.join(run_dir, "scripts", "step01_output.txt"))


def test_run_python_error_goes_back_to_the_model(run_dir):
    text, info = box(run_dir).run_python("print(undefined_name)")
    assert info["exit_code"] == 1 and "NameError" in text


def test_run_python_timeout(run_dir):
    text, info = box(run_dir, timeout=2).run_python("import time; time.sleep(10)")
    assert info["exit_code"] is None and "TIMEOUT" in text


def test_scripts_are_numbered(run_dir):
    b = box(run_dir)
    b.run_python("print(1)")
    _, info = b.run_python("print(2)")
    assert info["script"] == "scripts/step02.py"


def test_read_file_inside_only(run_dir, tmp_path):
    b = box(run_dir)
    text, _ = b.read_file("som_lab.py")
    assert "def train_som" in text
    (tmp_path / "secret.txt").write_text("key")
    text, _ = b.read_file("../secret.txt")
    assert "Not allowed" in text
    text, _ = b.read_file("nope.py")
    assert "No such file" in text and "som_lab.py" in text


def test_view_image_rules(run_dir):
    b = box(run_dir, vision=True)
    os.makedirs(os.path.join(run_dir, "plots"))
    png = os.path.join(run_dir, "plots", "a.png")
    with open(png, "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n" + b"0" * 100)
    text, info = b.view_image("plots/a.png")
    assert info == {"image": "plots/a.png"} and b.pending_images[0][1].startswith("data:image/png;base64,")
    assert "missing" in b.view_image("../../etc/passwd")[1].get("error", "")
    with open(os.path.join(run_dir, "big.png"), "wb") as f:
        f.write(b"0" * 2_000_000)
    assert b.view_image("big.png")[1]["error"] == "too big"


def test_tools_offered_depend_on_options(run_dir):
    names = lambda b: {t["function"]["name"] for t in b.available()}
    assert names(box(run_dir)) == {"run_python", "read_file", "submit_verdict"}
    assert "view_image" in names(box(run_dir, vision=True))
    assert "search_library" in names(box(run_dir, rag=("index", "embedder")))


def test_bad_arguments_never_crash(run_dir):
    b = box(run_dir)
    assert "not valid JSON" in b.call("run_python", "{oops")[0]
    assert "Unknown tool" in b.call("rm_rf", "{}")[0]
    assert "not available" in b.call("search_library", json.dumps({"query": "x"}))[0]


def test_cut_keeps_start_and_end():
    s = "A" * 3000 + "B" * 3000
    c = cut(s, 1000)
    assert c.startswith("A") and c.endswith("B") and "characters cut" in c and len(c) < 1100
    assert cut("short") == "short"
