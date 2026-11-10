import json
import threading

import pytest

from warmstart.decompose_pool import read_jsonl
from warmstart.executor import (
    FORMAT_HINTS,
    Call,
    CallCache,
    GenSettings,
    direct_messages,
    execute_plan,
    extract_answer,
    step_messages,
)
from warmstart.swap_runs import in_shard, iter_calls, merge, run, run_query, score_record


def test_shards_partition_qids_and_merge(tmp_path):
    qids = [f"q{i}" for i in range(500)]
    shards = [[q for q in qids if in_shard(q, (i, 5))] for i in range(5)]
    assert sorted(sum(shards, [])) == sorted(qids)
    assert all(60 < len(s) < 140 for s in shards)
    paths = []
    for i, s in enumerate(shards):
        paths.append(tmp_path / f"s{i}.jsonl")
        paths[-1].write_text("".join(json.dumps({"qid": q}) + "\n" for q in s))
    assert merge(paths + paths[:1], tmp_path / "all.jsonl") == 500


def subtask(sid, deps, desc=None):
    return {"id": sid, "description": desc or f"do {sid}", "output_name": f"out_{sid}", "depends_on": deps}


def plan(*subtasks, terminal):
    return {"query": "What is 6 times 7?", "subtasks": list(subtasks), "terminal_id": terminal}


CHAIN = plan(subtask("s1", []), subtask("s2", ["s1"], "use {out_s1}"), subtask("s3", ["s2"]), terminal="s3")
DIAMOND = plan(subtask("s1", []), subtask("s2", ["s1"]), subtask("s3", ["s1"]), subtask("s4", ["s2", "s3"]),
               terminal="s4")


class FakeChat:
    """Small tier is wrong and its error propagates; medium and large are right."""

    def __init__(self, cache=None):
        self.calls, self.cache, self._lock = [], cache, threading.Lock()

    def __call__(self, tier, messages):
        key = CallCache.key(tier, messages, GenSettings())
        if self.cache and (hit := self.cache.get(key)):
            return Call(**{**hit, "cached": True})
        with self._lock:
            self.calls.append((tier, messages))
        user = messages[-1]["content"]
        bad = tier == "small" or "bad" in user
        terminal = any(h in messages[0]["content"] for h in FORMAT_HINTS.values())
        answer = ("7" if bad else "42") if terminal else ("bad" if bad else "ok")
        call = Call(tier, f"m-{tier}", f"work\nANSWER: {answer}", answer, 10, 5, 0.1, 0.02, 0.08, False)
        if self.cache:
            self.cache.put(key, call.to_dict())
        return call


def row(p, qid="q1"):
    return {"qid": qid, "source": "gsm8k", "split": "fit", "scorer": "numeric", "answer": "42", "plan": p}


@pytest.mark.parametrize("p, swap_calls", [(CHAIN, 3 + 2 + 1), (DIAMOND, 4 + 3 + 1 + 1)])
def test_call_counts_match_protocol(p, swap_calls):
    chat = FakeChat()
    rec = run_query(row(p), chat, "large", ["small", "medium"], ["small", "medium", "large"])
    n = len(p["subtasks"])
    assert len(chat.calls) == n + 2 * swap_calls + 3 == len(list(iter_calls(rec)))
    assert sum(t == "small" for t, _ in chat.calls) == n + 1


def test_labels_and_downstream_reexecution():
    rec = score_record(run_query(row(DIAMOND), FakeChat(), "large", ["small", "medium"], ["small", "large"]),
                       DIAMOND["query"])
    assert rec["reference"]["q"] == 1
    assert rec["labels"] == {s: {"small": 0, "medium": 1, "large": 1} for s in ("s1", "s2", "s3", "s4")}
    swap = rec["swaps"]["small"]["s2"]
    assert swap["node_call"]["tier"] == "small"
    assert list(swap["downstream"]) == ["s4"] and swap["downstream"]["s4"]["tier"] == "large"
    assert list(rec["swaps"]["small"]["s1"]["downstream"]) == ["s2", "s3", "s4"]
    assert rec["swaps"]["small"]["s4"]["downstream"] == {}
    assert (rec["direct"]["small"]["q"], rec["direct"]["large"]["q"]) == (0, 1)
    assert [n["descendants"] for n in rec["nodes"]] == [["s2", "s3", "s4"], ["s4"], ["s4"], []]


def test_cache_dedupes_and_makes_reruns_free(tmp_path):
    cache = CallCache(tmp_path / "c.sqlite")
    chat = FakeChat(cache)
    run_query(row(CHAIN), chat, "large", ["small", "medium"], ["small", "medium", "large"])
    first = len(chat.calls)
    # medium matches large here, so its downstream prompts repeat the reference ones
    assert first < 3 + 2 * 6 + 3
    run_query(row(CHAIN), chat, "large", ["small", "medium"], ["small", "medium", "large"])
    assert len(chat.calls) == first


def test_run_writes_resumable_jsonl(tmp_path):
    out = tmp_path / "swaps.jsonl"
    rows = [row(CHAIN, f"q{i}") for i in range(5)]
    stats = run(rows, FakeChat(), out, "large", ["small"], ["small", "large"], workers=3, max_failures=5)
    recs = read_jsonl(out)
    assert stats["written"] == 5 and len(recs) == 5 and stats["subtasks"] == 15
    assert stats["flips"] == 15  # every small swap breaks the answer
    assert all(set(r["labels"]["s1"]) == {"small", "large"} for r in recs)
    json.dumps(recs)


def test_run_counts_failures(tmp_path):
    def broken(tier, messages):
        raise ConnectionError("down")

    stats = run([row(CHAIN, f"q{i}") for i in range(10)], broken, tmp_path / "s.jsonl", "large", ["small"],
                [], workers=1, max_failures=3)
    assert stats["failed"] == 3 and stats["written"] == 0


def test_step_messages_fill_refs_and_show_query_only_at_terminal():
    calls = {}

    def chat(tier, messages):
        calls[messages[-1]["content"]] = messages
        return Call(tier, "m", "ANSWER: 6", "6", 1, 1, 0, 0, 0, False)

    execute_plan(CHAIN, chat, dict.fromkeys(["s1", "s2", "s3"], "large"), "numeric")
    users = list(calls)
    assert users[0] == "do s1"
    assert "Your task:\nuse 6" in users[1] and "- out_s1: 6" in users[1] and "Original question" not in users[1]
    assert users[2].startswith("Original question:\nWhat is 6 times 7?")
    assert FORMAT_HINTS["numeric"] in calls[users[2]][0]["content"]


def test_single_node_plan_shares_prompt_with_direct_call():
    q = "What is 6 times 7?"
    assert step_messages(q, [], query=q, scorer="numeric") == direct_messages(q, "numeric")


@pytest.mark.parametrize("text, answer", [
    ("6*7=42\nANSWER: 42", "42"),
    ("**Answer:** B", "B"),
    ("ANSWER:\n\\frac{1}{2}", "\\frac{1}{2}"),
    ("<think>\nhmm\n</think>\nANSWER: Paris", "Paris"),
    ("Answer: 1\nAnswer: 2", "2"),
    ("so \\boxed{12}", "12"),
    ("just text\nlast line", "last line"),
])
def test_extract_answer(text, answer):
    assert extract_answer(text) == answer
