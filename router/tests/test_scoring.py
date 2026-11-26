import pytest

from warmstart.scoring import mc_letter, normalize_qa, score

MC_QUERY = "Which is a fruit?\n\nA. Carrot\nB. Apple\nC. Potato\nD. Leek"


@pytest.mark.parametrize("pred, letter", [
    ("B", "B"),
    ("(B)", "B"),
    ("B. Apple", "B"),
    ("**B**", "B"),
    ("The answer is (B)", "B"),
    ("Option: B", "B"),
    ("Apple", "B"),
    ("apple.", "B"),
    ("I think B", "B"),
    ("A or B", None),
    ("none of them", None),
    ("J", None),  # not one of this question's options
])
def test_mc_letter(pred, letter):
    assert mc_letter(pred, MC_QUERY) == letter


@pytest.mark.parametrize("scorer, gold, pred, expected", [
    ("mc", "B", "B", True),
    ("mc", "B", "C. Potato", False),
    ("mc", "B", "unsure", None),
    ("numeric", "72", "72", True),
    ("numeric", "72", "$72.00", True),
    ("numeric", "1234", "1,234 dollars", True),
    ("numeric", "-3.5", "-3.5", True),
    ("numeric", "72", "Total: 70", False),
    ("numeric", "72", "seventy-two", None),
    ("math", "\\frac{1}{2}", "\\frac{1}{2}", True),
    ("math", "\\frac{1}{2}", "0.5", True),
    ("math", "\\dfrac{1}{2}", "\\frac12", True),
    ("math", "12", "\\boxed{12}", True),
    ("math", "2\\sqrt{3}", "\\sqrt{12}", True),
    ("math", "(1,2)", "(1, 2)", True),
    ("math", "12", "13", False),
    ("qa", "Bart Conner", "Bart Conner", True),
    ("qa", "Bart Conner", "bart conner.", True),
    ("qa", "the Beatles", "Beatles", True),
    ("qa", "Bart Conner", "It was Bart Conner, a gymnast", True),
    ("qa", "yes", "no", False),
    ("qa", "no", "not known", False),
    ("qa", "Paris", "", None),
])
def test_score(scorer, gold, pred, expected):
    assert score(scorer, gold, pred, MC_QUERY) is expected


@pytest.mark.parametrize("scorer", ["mc", "numeric", "math", "qa"])
def test_score_none_pred(scorer):
    # a failed call has no final answer -> unparsed, not a crash
    assert score(scorer, "x", None, MC_QUERY) is None


def test_normalize_qa():
    assert normalize_qa("The  Eiffel Tower!") == "eiffel tower"


def test_unknown_scorer():
    with pytest.raises(ValueError):
        score("code", "x", "x")
