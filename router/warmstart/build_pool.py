"""Build the warm-start query pool: questions with gold answers, split fit/val/test.

Downloads MMLU-Pro, MATH (train), GSM8K (train) and HotpotQA (distractor, train)
from the Hugging Face Hub, samples a fixed number of questions from each, and
writes:

  <out-dir>/pool.jsonl    one question per line (schema below)
  <out-dir>/splits.json   seed, counts, dataset revisions and the qids per split

Each source is split 70/15/15 into fit/val/test on its own (stratified by
source), so every split has the same source mix. Splits are by query: the
subtasks of one query never land in different splits.

Pool item:
  {"qid": "gsm8k-00042", "source": "gsm8k", "task_format": "open", "scorer": "numeric",
   "query": "...", "answer": "72", "split": "fit", "meta": {...}}

`query` is the full text handed to the decomposer. For multiple choice it is the
question followed by lettered options; `answer` is then the gold letter.

Usage (from router/):
  python -m warmstart.build_pool
  python -m warmstart.build_pool --counts mmlu_pro=20,math=10,gsm8k=10,hotpotqa=10 --out-dir data/smoke
"""
from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter
from collections.abc import Callable, Iterable
from pathlib import Path

LETTERS = "ABCDEFGHIJ"
SPLITS = (("fit", 0.70), ("val", 0.15), ("test", 0.15))
DEFAULT_COUNTS = {"mmlu_pro": 800, "math": 400, "gsm8k": 400, "hotpotqa": 400}
MATH_SUBJECTS = (
    "algebra",
    "counting_and_probability",
    "geometry",
    "intermediate_algebra",
    "number_theory",
    "prealgebra",
    "precalculus",
)
# Rough cap on HotpotQA context, ~1,500 tokens at ~1.33 tokens per English word.
HOTPOT_MAX_CONTEXT_WORDS = 1100


# ---------------------------------------------------------------- formatting / gold


def format_mc(question: str, options: list[str]) -> str:
    """HybridFlow's multiple-choice layout: question, blank line, 'A. ...' per option."""
    lines = [f"{LETTERS[i]}. {opt.strip()}" for i, opt in enumerate(options)]
    return f"{question.strip()}\n\n" + "\n".join(lines)


def last_boxed(text: str) -> str | None:
    """Content of the last \\boxed{...} (or \\fbox{...}) in a MATH solution, braces balanced."""
    start = max(text.rfind("\\boxed"), text.rfind("\\fbox"))
    if start < 0:
        return None
    i = text.find("{", start)
    if i < 0:
        return None
    depth = 0
    for j in range(i, len(text)):
        if text[j] == "{":
            depth += 1
        elif text[j] == "}":
            depth -= 1
            if depth == 0:
                return text[i + 1 : j].strip() or None
    return None


def gsm8k_answer(solution: str) -> str | None:
    """Number after the final '####', commas removed."""
    if "####" not in solution:
        return None
    ans = solution.rsplit("####", 1)[1].strip().replace(",", "")
    return ans or None


def hotpot_query(question: str, titles: list[str], sentences: list[list[str]],
                 supporting_titles: set[str], max_words: int = HOTPOT_MAX_CONTEXT_WORDS) -> str:
    """Question followed by its context paragraphs.

    Paragraphs stay in dataset order. If the context is over `max_words`,
    distractor paragraphs are dropped from the end; supporting paragraphs are
    always kept so the question stays answerable.
    """
    paras = [(t, "".join(s).strip()) for t, s in zip(titles, sentences)]
    keep = [True] * len(paras)
    words = sum(len(p.split()) for _, p in paras)
    for i in reversed(range(len(paras))):
        if words <= max_words:
            break
        if paras[i][0] not in supporting_titles:
            keep[i] = False
            words -= len(paras[i][1].split())
    context = "\n\n".join(f"{t}: {p}" for (t, p), k in zip(paras, keep) if k)
    return f"{question.strip()}\n\nContext paragraphs:\n\n{context}"


# ---------------------------------------------------------------- sampling / splitting


def sample(items: list[dict], n: int, rng: random.Random) -> list[dict]:
    """Dedupe by query text, then draw n items without replacement."""
    seen, unique = set(), []
    for it in items:
        key = " ".join(it["query"].split()).lower()
        if key not in seen:
            seen.add(key)
            unique.append(it)
    if n > len(unique):
        raise ValueError(f"asked for {n} items but only {len(unique)} are available")
    return rng.sample(unique, n)


def assign_splits(items: list[dict], rng: random.Random) -> None:
    """Shuffle one source's items and tag them fit/val/test (70/15/15) in place."""
    order = list(range(len(items)))
    rng.shuffle(order)
    n_val = round(len(items) * SPLITS[1][1])
    n_test = round(len(items) * SPLITS[2][1])
    n_fit = len(items) - n_val - n_test
    for rank, idx in enumerate(order):
        items[idx]["split"] = "fit" if rank < n_fit else "val" if rank < n_fit + n_val else "test"


# ---------------------------------------------------------------- loaders


def _load(repo: str, config: str | None, split: str, revision: str):
    from datasets import load_dataset

    return load_dataset(repo, config, split=split, revision=revision)


def load_mmlu_pro(revision: str) -> list[dict]:
    # MMLU-Pro has no train split. The pool is drawn from `test`; the evaluation
    # pool must be the remaining test questions (ids are recorded in splits.json).
    out = []
    for r in _load("TIGER-Lab/MMLU-Pro", None, "test", revision):
        options = [o for o in r["options"] if o.strip() and o.strip() != "N/A"]
        idx = int(r["answer_index"])
        if len(options) != len(r["options"]) or LETTERS[idx] != r["answer"]:
            continue
        out.append({
            "qid": f"mmlu_pro-{int(r['question_id']):05d}",
            "source": "mmlu_pro",
            "task_format": "mc",
            "scorer": "mc",
            "query": format_mc(r["question"], options),
            "answer": r["answer"],
            "meta": {"question_id": int(r["question_id"]), "category": r["category"], "src": r["src"],
                     "answer_text": options[idx], "num_options": len(options)},
        })
    return out


def load_math(revision: str) -> list[dict]:
    # Train split only: MATH-500 (an evaluation set) is drawn from MATH's test split.
    out = []
    for subject in MATH_SUBJECTS:
        for i, r in enumerate(_load("EleutherAI/hendrycks_math", subject, "train", revision)):
            gold = last_boxed(r["solution"])
            if gold is None:
                continue
            out.append({
                "qid": f"math-{subject}-{i:04d}",
                "source": "math",
                "task_format": "open",
                "scorer": "math",
                "query": r["problem"].strip(),
                "answer": gold,
                "meta": {"subject": subject, "type": r["type"], "level": r["level"], "row": i},
            })
    return out


def load_gsm8k(revision: str) -> list[dict]:
    out = []
    for i, r in enumerate(_load("openai/gsm8k", "main", "train", revision)):
        gold = gsm8k_answer(r["answer"])
        if gold is None:
            continue
        out.append({
            "qid": f"gsm8k-{i:05d}",
            "source": "gsm8k",
            "task_format": "open",
            "scorer": "numeric",
            "query": r["question"].strip(),
            "answer": gold,
            "meta": {"row": i},
        })
    return out


def load_hotpotqa(revision: str) -> list[dict]:
    out = []
    for r in _load("hotpotqa/hotpot_qa", "distractor", "train", revision):
        support = set(r["supporting_facts"]["title"])
        out.append({
            "qid": f"hotpotqa-{r['id']}",
            "source": "hotpotqa",
            "task_format": "open",
            "scorer": "qa",
            "query": hotpot_query(r["question"], r["context"]["title"], r["context"]["sentences"], support),
            "answer": r["answer"].strip(),
            "meta": {"id": r["id"], "question": r["question"].strip(), "type": r["type"], "level": r["level"],
                     "supporting_titles": sorted(support)},
        })
    return out


SOURCES: dict[str, tuple[str, Callable[[str], list[dict]]]] = {
    "mmlu_pro": ("TIGER-Lab/MMLU-Pro", load_mmlu_pro),
    "math": ("EleutherAI/hendrycks_math", load_math),
    "gsm8k": ("openai/gsm8k", load_gsm8k),
    "hotpotqa": ("hotpotqa/hotpot_qa", load_hotpotqa),
}


# ---------------------------------------------------------------- main


def build_pool(counts: dict[str, int], seed: int, revisions: dict[str, str]) -> list[dict]:
    pool = []
    for source, n in counts.items():
        _, loader = SOURCES[source]
        candidates = loader(revisions[source])
        rng = random.Random(f"{seed}-{source}")
        chosen = sample(candidates, n, rng)
        assign_splits(chosen, rng)
        print(f"{source:<9} {len(candidates):>6} candidates -> {n} sampled")
        pool.extend(sorted(chosen, key=lambda it: it["qid"]))
    qids = [it["qid"] for it in pool]
    assert len(qids) == len(set(qids)), "duplicate qids in pool"
    return pool


def resolve_revisions(sources: Iterable[str]) -> dict[str, str]:
    """Pin each dataset to its current commit so the pool is reproducible."""
    from huggingface_hub import HfApi

    api = HfApi()
    return {s: api.dataset_info(SOURCES[s][0]).sha for s in sources}


def parse_counts(text: str) -> dict[str, int]:
    counts = {}
    for part in text.split(","):
        name, _, n = part.partition("=")
        name = name.strip()
        if name not in SOURCES:
            raise argparse.ArgumentTypeError(f"unknown source {name!r}; choose from {sorted(SOURCES)}")
        counts[name] = int(n)
    return counts


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", type=Path, default=Path("data"))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--counts", type=parse_counts, default=DEFAULT_COUNTS,
                    help="comma-separated source=N (default: %(default)s)")
    args = ap.parse_args(argv)

    revisions = resolve_revisions(args.counts)
    pool = build_pool(args.counts, args.seed, revisions)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    with open(args.out_dir / "pool.jsonl", "w") as f:
        for it in pool:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")

    split_counts = Counter((it["source"], it["split"]) for it in pool)
    splits = {
        "seed": args.seed,
        "counts": args.counts,
        "datasets": {s: {"repo": SOURCES[s][0], "revision": revisions[s]} for s in args.counts},
        "split_counts": {s: {sp: split_counts[(s, sp)] for sp, _ in SPLITS} for s in args.counts},
        # Exclude these from any MMLU-Pro evaluation run.
        "mmlu_pro_pool_question_ids": sorted(it["meta"]["question_id"] for it in pool if it["source"] == "mmlu_pro"),
        **{sp: [it["qid"] for it in pool if it["split"] == sp] for sp, _ in SPLITS},
    }
    (args.out_dir / "splits.json").write_text(json.dumps(splits, indent=1) + "\n")

    print(f"wrote {len(pool)} queries to {args.out_dir}/pool.jsonl")
    for s, row in splits["split_counts"].items():
        print(f"  {s:<9} " + "  ".join(f"{sp}={n}" for sp, n in row.items()))


if __name__ == "__main__":
    main()
