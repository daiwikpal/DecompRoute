import json
from types import SimpleNamespace

import pytest

from decomposer import Decomposer, DecomposerConfig
from warmstart.decompose_pool import check_meta, main, planner_settings, read_jsonl, run, select

PLAN = json.dumps({"subtasks": [
    {"id": "s1", "description": "a", "task_type": "lookup", "output_name": "x", "output_type": "text",
     "depends_on": [], "complexity": 1},
    {"id": "s2", "description": "use {x}", "task_type": "reasoning", "output_name": "y", "output_type": "text",
     "depends_on": ["s1"], "complexity": 2},
]})


class FakeClient:
    """OpenAI stand-in keyed on the query text, so it is safe to call from threads."""

    def __init__(self, down=(), garbage=()):
        self.down, self.garbage = set(down), set(garbage)
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, messages, **kwargs):
        query = messages[-1]["content"].removeprefix("Question: ").removesuffix("\nPlan:")
        if query in self.down:
            raise ConnectionError("connection refused")
        content = "not json" if query in self.garbage else PLAN
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))],
                               usage=SimpleNamespace(prompt_tokens=100, completion_tokens=20))


def pool_items(n):
    sources = ["mmlu_pro", "math", "gsm8k", "hotpotqa"]
    return [{"qid": f"q{i}", "source": sources[i % 4], "split": "fit" if i % 2 else "val",
             "task_format": "open", "scorer": "qa", "query": f"question {i}", "answer": str(i)}
            for i in range(n)]


def decomposer(**kw):
    return Decomposer(DecomposerConfig(max_attempts=2), client=FakeClient(**kw))


def test_run_writes_plans_skips_transport_failures_and_keeps_fallbacks(tmp_path):
    out = tmp_path / "plans.jsonl"
    items = pool_items(6)
    stats = run(items, decomposer(down={"question 1"}, garbage={"question 2"}), out, workers=3, max_failures=10)
    rows = {r["qid"]: r for r in read_jsonl(out)}
    # The current planner falls back when question numbers are missing from the
    # plan ("question i" digits) or the output can't be parsed, so every written
    # row here is a single-node fallback.
    assert stats["written"] == 5 and stats["failed"] == 1 and stats["fallback"] == 5
    assert "q1" not in rows
    assert rows["q2"]["is_fallback"] and rows["q2"]["n_subtasks"] == 1
    r = rows["q0"]
    assert (r["n_subtasks"], r["is_fallback"], r["answer"]) == (1, True, "0")
    assert r["plan"]["terminal_id"] == "s1" and r["plan"]["query"] == "question 0"
    assert r["prompt_tokens"] == 200 and r["calls"][0]["raw_output"] == PLAN


def test_run_aborts_when_server_is_down(tmp_path):
    items = pool_items(20)
    stats = run(items, decomposer(down={it["query"] for it in items}), tmp_path / "p.jsonl",
                workers=1, max_failures=3)
    assert stats["failed"] == 3 and stats["written"] == 0


def test_select_filters_resumes_and_mixes_sources():
    items = pool_items(40)
    picked = select(items, done={"q0", "q1"}, splits={"fit"}, sources=None, limit=8, seed=0)
    assert len(picked) == 8 and all(it["split"] == "fit" for it in picked)
    assert "q1" not in {it["qid"] for it in picked}
    assert len({it["source"] for it in picked}) > 1
    assert picked == select(items, {"q0", "q1"}, {"fit"}, None, 8, 0)
    assert {it["source"] for it in select(items, set(), None, {"gsm8k"}, None, 0)} == {"gsm8k"}


def test_read_jsonl_skips_truncated_last_line(tmp_path):
    path = tmp_path / "x.jsonl"
    path.write_text('{"qid": "a"}\n{"qid": "b"}\n{"qid": "c"')
    assert [r["qid"] for r in read_jsonl(path)] == ["a", "b"]
    assert read_jsonl(tmp_path / "missing.jsonl") == []


def test_check_meta_refuses_changed_planner(tmp_path):
    meta = tmp_path / "plans.jsonl.meta.json"
    old = planner_settings(DecomposerConfig(model="qwen2.5:3b"))
    meta.write_text(json.dumps({"planner": old}))
    check_meta(meta, dict(old, base_url="http://elsewhere/v1"), resuming=True)
    with pytest.raises(SystemExit, match="model"):
        check_meta(meta, planner_settings(DecomposerConfig(model="qwen2.5:7b")), resuming=True)
    check_meta(meta, planner_settings(DecomposerConfig(model="qwen2.5:7b")), resuming=False)


def test_main_resumes(tmp_path, monkeypatch):
    pool = tmp_path / "pool.jsonl"
    pool.write_text("".join(json.dumps(it) + "\n" for it in pool_items(10)))
    out = tmp_path / "out" / "plans.jsonl"
    monkeypatch.setattr("warmstart.decompose_pool.Decomposer", lambda cfg: decomposer())
    assert main(["--pool", str(pool), "--out", str(out), "--limit", "4", "--workers", "2"]) == 0
    assert len(read_jsonl(out)) == 4
    assert main(["--pool", str(pool), "--out", str(out)]) == 0
    rows = read_jsonl(out)
    assert sorted(r["qid"] for r in rows) == sorted(f"q{i}" for i in range(10))
    meta = json.loads((out.parent / "plans.jsonl.meta.json").read_text())
    assert meta["planner"]["model"] and len(meta["pool_sha256"]) == 64
