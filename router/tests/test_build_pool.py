import random
from collections import Counter

import pytest

from warmstart.build_pool import (
    assign_splits,
    format_mc,
    gsm8k_answer,
    hotpot_query,
    last_boxed,
    parse_counts,
    sample,
)


def test_format_mc_matches_hybridflow_layout():
    assert format_mc("Pick one.", ["10^-8 eV", " 10^-4 eV "]) == "Pick one.\n\nA. 10^-8 eV\nB. 10^-4 eV"


@pytest.mark.parametrize(
    "solution, gold",
    [
        ("so the answer is $\\boxed{5}$.", "5"),
        ("$\\boxed{\\frac{1}{2}}$", "\\frac{1}{2}"),
        ("first \\boxed{1}, then \\boxed{\\sqrt{2}}", "\\sqrt{2}"),
        ("\\fbox{x^{2}+1}", "x^{2}+1"),
        ("no box here", None),
        ("\\boxed{unbalanced", None),
    ],
)
def test_last_boxed(solution, gold):
    assert last_boxed(solution) == gold


@pytest.mark.parametrize(
    "solution, gold",
    [
        ("48/2 = <<48/2=24>>24\n#### 72", "72"),
        ("... #### 1,234", "1234"),
        ("#### -3.5", "-3.5"),
        ("no marker", None),
    ],
)
def test_gsm8k_answer(solution, gold):
    assert gsm8k_answer(solution) == gold


def test_hotpot_query_drops_distractors_but_keeps_support():
    titles = ["D1", "S1", "D2", "S2"]
    sentences = [["a " * 50], ["b " * 50], ["c " * 50], ["d " * 50]]
    text = hotpot_query("Q?", titles, sentences, {"S1", "S2"}, max_words=120)
    assert text.startswith("Q?\n\nContext paragraphs:\n\n")
    assert "S1:" in text and "S2:" in text
    assert "D2:" not in text and "D1:" not in text


def test_hotpot_query_keeps_everything_under_budget():
    text = hotpot_query("Q?", ["A", "B"], [["One.", " Two."], ["Three."]], {"A"})
    assert text == "Q?\n\nContext paragraphs:\n\nA: One. Two.\n\nB: Three."


def test_sample_dedupes_and_is_seeded():
    items = [{"query": f"q{i}"} for i in range(20)] + [{"query": "Q0 "}]
    a = sample(items, 10, random.Random("s"))
    b = sample(items, 10, random.Random("s"))
    assert a == b
    assert len({it["query"].strip().lower() for it in a}) == 10
    with pytest.raises(ValueError):
        sample(items, 21, random.Random(0))


@pytest.mark.parametrize("n, expected", [(800, (560, 120, 120)), (400, (280, 60, 60)), (7, (5, 1, 1))])
def test_assign_splits_70_15_15(n, expected):
    items = [{"qid": i} for i in range(n)]
    assign_splits(items, random.Random(0))
    c = Counter(it["split"] for it in items)
    assert (c["fit"], c["val"], c["test"]) == expected


def test_parse_counts():
    assert parse_counts("gsm8k=3, math=2") == {"gsm8k": 3, "math": 2}
    with pytest.raises(Exception):
        parse_counts("nope=1")
