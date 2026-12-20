"""Lab notebook (rag/notebook.py): loading, linking agent runs to items, leave-one-out."""
import json

import step7_lead_rag as lr
from rag.notebook import Notebook, similarity

ITEMS = [
    {"id": "steps_20k", "hypothesis": "Training for 20,000 steps instead of 10,000 lowers the mean QE over seeds 0-4.",
     "best": "SUPPORTED", "accept": ["SUPPORTED"], "facts": "QE 0.3711 -> 0.3540, 5/5 seeds."},
    {"id": "grid44", "hypothesis": "A 4x4 grid gives higher purity than the 8x5 grid, over seeds 0-9.",
     "best": "REJECTED", "accept": ["REJECTED"], "facts": "Purity 0.93 vs 0.96."},
    {"id": "init_pca", "hypothesis": "PCA initialisation gives exactly the same QE as data-row initialisation.",
     "best": "SUPPORTED", "accept": ["SUPPORTED"], "facts": "Max QE difference 0.0."},
]


def write_runs(tmp_path, runs):
    for n, (hyp, verdict, evidence) in enumerate(runs):
        d = tmp_path / "agent_runs" / f"2026121{n}-000000_run"
        d.mkdir(parents=True)
        (d / "record.json").write_text(json.dumps({
            "hypothesis": {"hypothesis": hyp}, "result": {"verdict": verdict, "evidence": evidence}}))
    return str(tmp_path / "agent_runs" / "*" / "record.json")


def make(tmp_path, runs=()):
    ev = tmp_path / "set.json"
    ev.write_text(json.dumps({"name": "s", "task": "som_iris", "items": ITEMS}))
    return Notebook.load("som_iris", [str(ev)], runs_glob=write_runs(tmp_path, runs))


def test_numbers_with_commas_count_as_the_same_word():
    assert similarity("10,000 steps", "10000 steps") == 1.0


def test_leave_one_out_drops_own_facts(tmp_path):
    nb = make(tmp_path)
    kept, dropped = nb.select(ITEMS[0])
    assert [e["item"] for e in kept] == ["grid44", "init_pca"]
    assert dropped[0][1] == "same item"


def test_agent_run_of_the_same_claim_is_linked_and_dropped(tmp_path):
    nb = make(tmp_path, runs=[
        ("Increasing the number of training steps from 10,000 to 20,000 will improve convergence.",
         "SUPPORTED", "dQE -0.017 over 3 seeds"),
        ("Decreasing the grid size from 8x5 to 4x4 will increase the average purity.",
         "REJECTED", "0.92 vs 0.97"),
        ("The seed changes TE more than QE.", "SUPPORTED", "std TE 0.016 > std QE 0.007"),
    ])
    runs = [e for e in nb.entries if e["item"] is None]
    assert [e.get("related") for e in runs] == ["steps_20k", "grid44", None]
    kept, dropped = nb.select(ITEMS[0])
    texts = [e["hypothesis"] for e in kept]
    assert not any("training steps" in t for t in texts)          # same claim: gone
    assert any("grid size" in t for t in texts)                    # other claim: kept
    assert any("seed changes TE" in t for t in texts)              # unlinked run: kept
    assert {why for _, why in dropped} == {"same item", "agent run of the same claim"}


def test_unfinished_and_dry_runs_are_skipped(tmp_path):
    nb = make(tmp_path, runs=[("Claim A", None, ""), ("Claim B", "SUPPORTED", "dry run: see step03")])
    assert all(e["item"] for e in nb.entries)


def test_k_keeps_the_most_relevant(tmp_path):
    nb = make(tmp_path)
    kept, _ = nb.select({"id": "x", "hypothesis": "PCA initialisation of the weights"}, k=1)
    assert [e["item"] for e in kept] == ["init_pca"]


def test_build_prompt_adds_notebook_without_the_item(tmp_path):
    nb = make(tmp_path)
    user, log = lr.build_prompt(ITEMS[2], None, 4, notebook=nb)
    assert "Lab notebook" in user and "[N1]" in user
    assert "Max QE difference 0.0" not in user                     # its own answer is hidden
    assert len(log["notebook"]) == 2 and len(log["notebook_dropped"]) == 1


def test_hybrid_keyword_query_has_no_topic(monkeypatch):
    seen = {}

    class FakeIndex:
        def search(self, qvec, k, query_text, mode):
            seen.update(query_text=query_text, mode=mode)
            return []

    class FakeEmb:
        def embed_query(self, q):
            seen["vector_query"] = q
            return [0.0]

    lr.build_prompt(ITEMS[2], (FakeIndex(), FakeEmb()), 4, mode="hybrid", topic="SOM")
    assert seen["vector_query"].startswith("SOM: ")
    assert not seen["query_text"].startswith("SOM")
