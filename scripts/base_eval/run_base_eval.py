#!/usr/bin/env python3
"""Sequential, resumable standalone-model benchmark runner for DecompRoute.

Runs Ollama models over the same frozen Hugging Face samples, stores each
question-level result immediately, and exports common cross-model summaries.

Code benchmark note: MBPP/HumanEval execute model-generated Python. The
resource-limited subprocess below is NOT a security sandbox. Only enable code
execution on an isolated, no-sensitive-data compute environment and follow
PACE policy. For stronger isolation, run this script inside an approved
Apptainer/Singularity container with no network and read-only mounts.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import random
import re
import shlex
import signal
import statistics
import string
import subprocess
import sys
import tempfile
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests

try:
    from datasets import load_dataset
except ImportError:  # allow --help and local scorer smoke tests without HF extras
    load_dataset = None

PROMPT_VERSION = "decomproute-base-eval-v1.0"
ANSWER_RE = re.compile(r"^[\s*#>_-]*answer[\s*_]*:[\s*_]*(.*)$", re.I | re.M)
THINK_RE = re.compile(r"<think>.*?</think>", re.I | re.S)
NUMBER_RE = re.compile(r"-?\d[\d,]*(?:\.\d+)?|-?\.\d+")


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def slug(value: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_.-]+", "_", value).strip("_.-").lower()


def sha256_json(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def append_jsonl(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
        f.flush()
        os.fsync(f.fileno())


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise RuntimeError(f"Malformed JSONL at {path}:{line_no}: {exc}") from exc
    return rows


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(value, f, indent=2, ensure_ascii=False, default=str)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


def load_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as f:
        return json.load(f)


# ---------------------------------------------------------------------------
# Dataset loading and normalization
# ---------------------------------------------------------------------------

MATH_CONFIGS = [
    "algebra", "counting_and_probability", "geometry", "intermediate_algebra",
    "number_theory", "prealgebra", "precalculus",
]


def safe_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    return str(value)


def format_hotpot_context(context: Any) -> str:
    chunks: list[str] = []
    if isinstance(context, dict):
        titles = context.get("title", []) or []
        sentences = context.get("sentences", []) or []
        for title, sentence_list in zip(titles, sentences):
            body = " ".join(safe_text(s) for s in (sentence_list or []))
            chunks.append(f"Title: {title}\n{body}")
    elif isinstance(context, list):
        for item in context:
            if isinstance(item, dict):
                title = item.get("title", "")
                sentences = item.get("sentences", item.get("paragraph_text", ""))
                if isinstance(sentences, list):
                    body = " ".join(safe_text(s) for s in sentences)
                else:
                    body = safe_text(sentences)
                chunks.append(f"Title: {title}\n{body}")
            else:
                chunks.append(safe_text(item))
    return "\n\n".join(chunks)


def format_musique_context(paragraphs: Any) -> str:
    chunks: list[str] = []
    for item in paragraphs or []:
        if not isinstance(item, dict):
            continue
        title = item.get("title", "")
        body = item.get("paragraph_text", item.get("text", ""))
        chunks.append(f"Title: {title}\n{body}")
    return "\n\n".join(chunks)


def normalize_record(dataset_key: str, row: dict[str, Any], row_index: int) -> dict[str, Any]:
    """Convert one HF row into a stable, task-agnostic evaluation record."""
    if dataset_key == "gsm8k":
        gold_raw = safe_text(row.get("answer", ""))
        match = re.findall(r"####\s*([-+]?\d[\d,]*(?:\.\d+)?)", gold_raw)
        gold = match[-1].replace(",", "") if match else (NUMBER_RE.findall(gold_raw)[-1].replace(",", "") if NUMBER_RE.findall(gold_raw) else "")
        return {
            "sample_id": f"gsm8k:{row_index}",
            "question": safe_text(row.get("question", "")),
            "gold_answer": gold,
            "scorer": "numeric",
            "prompt_kind": "math_word_problem",
        }

    if dataset_key == "math":
        gold = safe_text(row.get("solution", ""))
        return {
            "sample_id": f"math:{row.get('_subset', 'unknown')}:{row.get('_source_index', row_index)}",
            "question": safe_text(row.get("problem", "")),
            "gold_answer": gold,
            "scorer": "math_equivalence",
            "prompt_kind": "advanced_math",
            "subject": safe_text(row.get("type", row.get("_subset", ""))),
            "level": safe_text(row.get("level", "")),
        }

    if dataset_key == "hotpotqa":
        context = format_hotpot_context(row.get("context"))
        return {
            "sample_id": f"hotpotqa:{safe_text(row.get('id', row_index))}",
            "question": safe_text(row.get("question", "")),
            "context": context,
            "gold_answer": safe_text(row.get("answer", "")),
            "gold_aliases": [],
            "scorer": "qa",
            "prompt_kind": "multi_hop_qa",
        }

    if dataset_key == "musique":
        return {
            "sample_id": f"musique:{safe_text(row.get('id', row_index))}",
            "question": safe_text(row.get("question", "")),
            "context": format_musique_context(row.get("paragraphs")),
            "gold_answer": safe_text(row.get("answer", "")),
            "gold_aliases": [safe_text(x) for x in (row.get("answer_aliases") or [])],
            "scorer": "qa",
            "prompt_kind": "multi_hop_qa",
            "question_decomposition": row.get("question_decomposition", []),
        }

    if dataset_key == "mbpp":
        return {
            "sample_id": f"mbpp:{safe_text(row.get('task_id', row_index))}",
            "question": safe_text(row.get("text", row.get("prompt", ""))),
            "gold_answer": safe_text(row.get("code", "")),
            "scorer": "python_tests",
            "prompt_kind": "code_generation",
            "test_setup_code": safe_text(row.get("test_setup_code", row.get("test_imports", ""))),
            "test_list": row.get("test_list", []) or [],
            "challenge_test_list": row.get("challenge_test_list", []) or [],
        }

    if dataset_key == "humaneval":
        return {
            "sample_id": f"humaneval:{safe_text(row.get('task_id', row_index))}",
            "question": safe_text(row.get("prompt", "")),
            "gold_answer": safe_text(row.get("canonical_solution", "")),
            "scorer": "python_tests",
            "prompt_kind": "code_completion",
            "test_code": safe_text(row.get("test", "")),
            "entry_point": safe_text(row.get("entry_point", "")),
        }

    if dataset_key == "sst2":
        labels = {0: "negative", 1: "positive", "0": "negative", "1": "positive"}
        label = row.get("label")
        return {
            "sample_id": f"sst2:{row.get('idx', row.get('index', row_index))}",
            "question": safe_text(row.get("sentence", "")),
            "gold_answer": labels.get(label, ""),
            "scorer": "classification",
            "prompt_kind": "sentiment",
            "label_set": ["negative", "positive"],
        }

    if dataset_key == "ag_news":
        labels = {0: "world", 1: "sports", 2: "business", 3: "sci_tech",
                  "0": "world", "1": "sports", "2": "business", "3": "sci_tech"}
        label = row.get("label")
        return {
            "sample_id": f"ag_news:{row.get('id', row_index)}",
            "question": safe_text(row.get("text", "")),
            "gold_answer": labels.get(label, ""),
            "scorer": "classification",
            "prompt_kind": "news_topic",
            "label_set": ["world", "sports", "business", "sci_tech"],
        }

    raise KeyError(f"Unsupported dataset key: {dataset_key}")


def load_hf_rows(dataset_key: str, cfg: dict[str, Any], cache_dir: Path) -> list[dict[str, Any]]:
    """Load configured held-out split(s); returns normalized records."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    if load_dataset is None:
        raise RuntimeError("Missing dependency 'datasets'. Install scripts/base_eval/requirements.txt.")
    records: list[dict[str, Any]] = []

    if dataset_key == "math":
        for subset in cfg.get("subsets", MATH_CONFIGS):
            dataset = load_dataset(cfg["path"], subset, split=cfg["split"], cache_dir=str(cache_dir))
            for idx, row in enumerate(dataset):
                raw = dict(row)
                raw["_subset"] = subset
                raw["_source_index"] = idx
                records.append(normalize_record(dataset_key, raw, len(records)))
        return records

    kwargs: dict[str, Any] = {"split": cfg["split"], "cache_dir": str(cache_dir)}
    if cfg.get("config"):
        kwargs["name"] = cfg["config"]
    # MBPP's Hugging Face repository requires its dataset loading script.
    # Keep this exception narrow: do not trust remote code for other datasets.
    if dataset_key == "mbpp":
        kwargs["trust_remote_code"] = True
    print(
        f"[dataset] loading {dataset_key}; "
        f"trust_remote_code={kwargs.get('trust_remote_code', False)}",
        flush=True,
    )
    dataset = load_dataset(cfg["path"], **kwargs)
    for idx, row in enumerate(dataset):
        records.append(normalize_record(dataset_key, dict(row), idx))
    return records


def freeze_samples(
    datasets_cfg: dict[str, Any], dataset_keys: list[str], cache_dir: Path,
    seed: int, limit_override: int | None,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    all_samples: dict[str, list[dict[str, Any]]] = {}
    manifest: dict[str, Any] = {
        "created_at_utc": utc_now(),
        "sampling_seed": seed,
        "prompt_version": PROMPT_VERSION,
        "datasets": {},
    }
    for key in dataset_keys:
        cfg = datasets_cfg[key]
        rows = load_hf_rows(key, cfg, cache_dir)
        if not rows:
            raise RuntimeError(f"Dataset {key} loaded zero rows.")
        requested = limit_override if limit_override is not None else cfg.get("max_samples", 50)
        rng = random.Random(seed)
        if requested is None or requested <= 0 or requested >= len(rows):
            selected_indices = list(range(len(rows)))
        else:
            selected_indices = sorted(rng.sample(range(len(rows)), requested))
        selected = [rows[i] for i in selected_indices]
        if any(not s.get("gold_answer") for s in selected):
            bad = [s["sample_id"] for s in selected if not s.get("gold_answer")]
            raise RuntimeError(f"Empty gold answers in {key}: {bad[:5]}")
        all_samples[key] = selected
        manifest["datasets"][key] = {
            "path": cfg["path"],
            "config": cfg.get("config"),
            "split": cfg["split"],
            "loaded_rows": len(rows),
            "evaluated_rows": len(selected),
            "sample_ids": [s["sample_id"] for s in selected],
            "sample_ids_sha256": sha256_json([s["sample_id"] for s in selected]),
        }
        print(f"[dataset] {key}: loaded={len(rows)} selected={len(selected)}", flush=True)
    manifest["manifest_sha256"] = sha256_json(manifest["datasets"])
    return all_samples, manifest


# ---------------------------------------------------------------------------
# Prompts and answer extraction
# ---------------------------------------------------------------------------

SYSTEM_PROMPTS = {
    "math_word_problem": (
        "You are solving a benchmark question. Work carefully and check the arithmetic. "
        "Give a concise explanation, then end with exactly one line: ANSWER: <final numeric answer>. "
        "Do not put any other numbers after that line."
    ),
    "advanced_math": (
        "Solve the mathematical problem. Show enough reasoning to make the solution clear. "
        "End with exactly one line: ANSWER: <final answer>. Use a LaTeX expression when appropriate."
    ),
    "multi_hop_qa": (
        "Answer the question using the supplied context. Combine evidence across passages when needed. "
        "Give a concise answer, not a long explanation. End with exactly one line: ANSWER: <short answer>."
    ),
    "code_generation": (
        "Write a correct Python solution for the programming task. Return only Python code. "
        "Do not include Markdown fences, explanations, sample output, or tests."
    ),
    "code_completion": (
        "Complete the Python function shown in the prompt. Continue directly from the provided function "
        "prefix; do not repeat the existing prefix. Return only Python code, without Markdown fences or explanation."
    ),
    "sentiment": (
        "Classify the sentiment of the sentence. Respond with exactly one word: positive or negative."
    ),
    "news_topic": (
        "Classify the news article into exactly one category: world, sports, business, or sci_tech. "
        "Respond with only the category label."
    ),
}


def make_messages(sample: dict[str, Any]) -> list[dict[str, str]]:
    kind = sample["prompt_kind"]
    question = sample["question"].strip()
    if kind == "multi_hop_qa":
        context = sample.get("context", "")
        # Context is part of the benchmark input. Cap it to avoid accidental
        # truncation on small GPUs; keep the first passages in source order.
        context = context[:48000]
        user = f"Context:\n{context}\n\nQuestion:\n{question}"
    elif kind == "code_completion":
        user = (
            "Complete the function below. The code prefix is already present; output only the continuation.\n\n"
            + question
        )
    elif kind == "code_generation":
        user = f"Programming task:\n{question}\n\nWrite the function needed to solve this task."
    elif kind in {"sentiment", "news_topic"}:
        user = f"Text to classify:\n{question}"
    else:
        user = f"Problem:\n{question}"
    return [
        {"role": "system", "content": SYSTEM_PROMPTS[kind]},
        {"role": "user", "content": user},
    ]


def extract_answer(text: str) -> str:
    text = THINK_RE.sub("", text or "").strip()
    matches = list(ANSWER_RE.finditer(text))
    if matches:
        match = matches[-1]
        answer = match.group(1).strip()
        if not answer:
            answer = text[match.end():].strip().split("\n", 1)[0]
        return answer.strip().strip("*_`").strip()
    boxed = extract_last_boxed(text)
    if boxed:
        return boxed
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return lines[-1].strip("*_`").strip() if lines else ""


def extract_last_boxed(text: str) -> str | None:
    starts = [m.start() for m in re.finditer(r"\\boxed\s*\{", text or "")]
    if not starts:
        return None
    start = starts[-1]
    brace = (text or "").find("{", start)
    depth = 0
    for idx in range(brace, len(text)):
        if text[idx] == "{":
            depth += 1
        elif text[idx] == "}":
            depth -= 1
            if depth == 0:
                return text[brace + 1:idx].strip()
    return None


def strip_code_fences(text: str) -> str:
    # Preserve leading indentation for HumanEval, where the model continues
    # an existing function signature and its first line may be indented.
    text = (text or "").rstrip()
    match = re.search(r"```(?:python|py)?\s*(.*?)```", text, flags=re.I | re.S)
    if match:
        return match.group(1).rstrip("\n")
    return text.lstrip("\n")


def extract_class_label(text: str, labels: list[str]) -> str | None:
    cleaned = THINK_RE.sub("", text or "").lower().strip()
    cleaned = re.sub(r"^[\s*#>_-]*answer\s*:\s*", "", cleaned, flags=re.I)
    # Match the full label first, allowing category punctuation around it.
    hits: list[tuple[int, str]] = []
    aliases = {"sci_tech": ["sci_tech", "sci/tech", "science and technology", "science & technology", "technology"]}
    for label in labels:
        for alias in [label, *aliases.get(label, [])]:
            for m in re.finditer(rf"(?<![a-z]){re.escape(alias)}(?![a-z])", cleaned):
                hits.append((m.start(), label))
    if not hits:
        return None
    unique = {label for _, label in hits}
    if len(unique) == 1:
        return next(iter(unique))
    # If an answer is prefixed by "ANSWER:" use the first label after it.
    return min(hits, key=lambda item: item[0])[1]


def normalize_qa(text: str) -> str:
    text = (text or "").lower()
    text = "".join(ch for ch in text if ch not in set(string.punctuation))
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def qa_em_f1(prediction: str, golds: list[str]) -> tuple[float, float]:
    pred_tokens = normalize_qa(prediction).split()
    if not pred_tokens:
        return 0.0, 0.0
    best_em = 0.0
    best_f1 = 0.0
    for gold in golds:
        gold_tokens = normalize_qa(gold).split()
        if pred_tokens == gold_tokens:
            best_em = 1.0
        if not gold_tokens:
            continue
        overlap: dict[str, int] = {}
        for token in pred_tokens:
            overlap[token] = overlap.get(token, 0) + 1
        common = 0
        for token in gold_tokens:
            if overlap.get(token, 0) > 0:
                common += 1
                overlap[token] -= 1
        if common:
            precision = common / len(pred_tokens)
            recall = common / len(gold_tokens)
            f1 = 2 * precision * recall / (precision + recall)
            best_f1 = max(best_f1, f1)
    return best_em, best_f1


def numeric_value(text: str) -> float | None:
    text = text or ""
    # Prefer the last explicit ANSWER line if present.
    ans = extract_answer(text)
    numbers = NUMBER_RE.findall(ans if ans else text)
    if not numbers:
        return None
    try:
        return float(numbers[-1].replace(",", ""))
    except ValueError:
        return None


def math_equivalent(gold: str, pred: str) -> bool | None:
    pred_answer = extract_last_boxed(pred) or extract_answer(pred)
    if not pred_answer:
        return None
    gold_answer = extract_last_boxed(gold) or extract_answer(gold)
    if not gold_answer:
        gold_answer = gold.strip()
    # Exact normalized-string equality is a cheap first pass.
    norm = lambda s: re.sub(r"\\(left|right|!|,|;|displaystyle)", "", s).replace("dfrac", "frac").replace("tfrac", "frac").replace("$", "").replace(" ", "").rstrip(".")
    if norm(pred_answer) == norm(gold_answer):
        return True
    try:
        from math_verify import parse, verify
        parsed_pred = parse(f"${pred_answer}$")
        parsed_gold = parse(f"${gold_answer}$")
        if not parsed_pred or not parsed_gold:
            return None
        return bool(verify(parsed_gold, parsed_pred))
    except Exception:
        return None


def score_sample(sample: dict[str, Any], raw_output: str, code_execution: bool,
                 timeout_s: int, memory_mb: int) -> dict[str, Any]:
    scorer = sample["scorer"]
    answer = extract_answer(raw_output)
    result: dict[str, Any] = {"extracted_answer": answer, "is_correct": None, "parse_success": bool(answer)}
    if scorer == "numeric":
        pred_num = numeric_value(raw_output)
        try:
            gold_num = float(sample["gold_answer"].replace(",", ""))
        except (ValueError, AttributeError):
            gold_num = None
        result["predicted_numeric"] = pred_num
        result["gold_numeric"] = gold_num
        result["parse_success"] = pred_num is not None
        if pred_num is not None and gold_num is not None:
            result["is_correct"] = abs(pred_num - gold_num) <= max(1e-6, 1e-4 * abs(gold_num))
    elif scorer == "math_equivalence":
        result["is_correct"] = math_equivalent(sample["gold_answer"], raw_output)
        result["parse_success"] = bool(answer)
    elif scorer == "qa":
        aliases = [sample.get("gold_answer", ""), *(sample.get("gold_aliases") or [])]
        em, f1 = qa_em_f1(answer, aliases)
        result["exact_match"] = em
        result["token_f1"] = f1
        result["is_correct"] = bool(em)
        result["parse_success"] = bool(answer)
    elif scorer == "classification":
        pred = extract_class_label(raw_output, sample["label_set"])
        result["predicted_label"] = pred
        result["is_correct"] = None if pred is None else pred == sample["gold_answer"]
        result["parse_success"] = pred is not None
    elif scorer == "python_tests":
        code = strip_code_fences(raw_output)
        result["generated_code"] = code
        result["parse_success"] = bool(code.strip())
        if code_execution:
            passed, detail, elapsed = execute_code_tests(sample, code, timeout_s, memory_mb)
            result["is_correct"] = passed
            result["code_test_detail"] = detail
            result["code_test_latency_s"] = elapsed
        else:
            result["code_test_detail"] = "not_run: pass --enable-code-execution to execute generated code"
    else:
        raise ValueError(f"Unknown scorer: {scorer}")
    return result


def _apply_resource_limits(memory_mb: int) -> None:
    """POSIX resource limits for generated-code test subprocess (not a sandbox)."""
    try:
        import resource
        resource.setrlimit(resource.RLIMIT_CPU, (5, 5))
        memory_bytes = memory_mb * 1024 * 1024
        resource.setrlimit(resource.RLIMIT_AS, (memory_bytes, memory_bytes))
        resource.setrlimit(resource.RLIMIT_FSIZE, (5 * 1024 * 1024, 5 * 1024 * 1024))
        resource.setrlimit(resource.RLIMIT_NOFILE, (32, 32))
        if hasattr(resource, "RLIMIT_NPROC"):
            resource.setrlimit(resource.RLIMIT_NPROC, (16, 16))
    except Exception:
        pass


def execute_code_tests(sample: dict[str, Any], generated_code: str,
                       timeout_s: int, memory_mb: int) -> tuple[bool, str, float]:
    if not generated_code.strip():
        return False, "empty generated code", 0.0
    if sample["prompt_kind"] == "code_generation":
        setup = sample.get("test_setup_code", "") or ""
        tests = sample.get("test_list", []) or []
        challenge_tests = sample.get("challenge_test_list", []) or []
        test_lines = [str(x) for x in tests]
        # Keep the official MBPP test_list as the primary metric. Challenge
        # tests are recorded as extra tests, not silently mixed into pass@1.
        payload = setup + "\n" + generated_code + "\n" + "\n".join(test_lines) + "\n"
    else:
        payload = (
            sample["question"] + "\n" + generated_code + "\n" +
            sample.get("test_code", "") + "\n" +
            f"check({sample.get('entry_point', '')})\n"
        )
    start = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="dr-code-eval-") as tmp:
        script = Path(tmp) / "candidate.py"
        script.write_text(payload, encoding="utf-8")
        try:
            proc = subprocess.run(
                [sys.executable, "-I", str(script)],
                cwd=tmp,
                capture_output=True,
                text=True,
                timeout=timeout_s,
                check=False,
                preexec_fn=lambda: _apply_resource_limits(memory_mb) if os.name == "posix" else None,
                env={"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "PYTHONIOENCODING": "utf-8"},
            )
            elapsed = time.perf_counter() - start
            detail = (proc.stderr or proc.stdout or "").strip()[-3000:]
            if proc.returncode == 0:
                return True, "all official tests passed", elapsed
            return False, detail or f"exit_code={proc.returncode}", elapsed
        except subprocess.TimeoutExpired:
            return False, f"timeout after {timeout_s}s", time.perf_counter() - start
        except Exception as exc:
            return False, f"test harness error: {type(exc).__name__}: {exc}", time.perf_counter() - start


# ---------------------------------------------------------------------------
# Ollama model manager and streamed client
# ---------------------------------------------------------------------------

class OllamaClient:
    def __init__(self, base_url: str, timeout_s: int, options: dict[str, Any]):
        self.base_url = base_url.rstrip("/")
        self.timeout_s = timeout_s
        self.options = options
        self.session = requests.Session()

    def health(self) -> dict[str, Any]:
        response = self.session.get(f"{self.base_url}/api/version", timeout=15)
        response.raise_for_status()
        return response.json()

    def list_models(self) -> list[dict[str, Any]]:
        response = self.session.get(f"{self.base_url}/api/tags", timeout=30)
        response.raise_for_status()
        return response.json().get("models", [])

    def show_model(self, model: str) -> dict[str, Any]:
        response = self.session.post(
            f"{self.base_url}/api/show", json={"model": model}, timeout=60
        )
        response.raise_for_status()
        return response.json()

    def warmup(self, model: str) -> dict[str, Any]:
        body = {
            "model": model,
            "messages": [{"role": "user", "content": "Reply with READY only."}],
            "stream": False,
            "think": False,
            "keep_alive": -1,
            "options": {**self.options, "num_predict": 8},
        }
        started = time.perf_counter()
        response = self.session.post(f"{self.base_url}/api/chat", json=body, timeout=self.timeout_s)
        response.raise_for_status()
        data = response.json()
        return {
            "warmup_wall_latency_s": time.perf_counter() - started,
            "load_duration_s": data.get("load_duration", 0) / 1e9,
            "prompt_tokens": data.get("prompt_eval_count"),
            "completion_tokens": data.get("eval_count"),
            "response": (data.get("message") or {}).get("content", ""),
            "timestamp_utc": utc_now(),
        }

    def generate(self, model: str, messages: list[dict[str, str]], max_tokens: int) -> dict[str, Any]:
        body = {
            "model": model,
            "messages": messages,
            "stream": True,
            "think": False,
            "keep_alive": -1,
            "options": {**self.options, "num_predict": max_tokens},
        }
        started = time.perf_counter()
        first_content_at: float | None = None
        chunks: list[str] = []
        thinking: list[str] = []
        final: dict[str, Any] = {}
        with self.session.post(
            f"{self.base_url}/api/chat", json=body, stream=True,
            timeout=(20, self.timeout_s),
        ) as response:
            response.raise_for_status()
            for line in response.iter_lines(decode_unicode=True):
                if not line:
                    continue
                if isinstance(line, bytes):
                    line = line.decode("utf-8", errors="replace")
                try:
                    part = json.loads(line)
                except json.JSONDecodeError:
                    continue
                message = part.get("message") or {}
                content = message.get("content") or ""
                thought = message.get("thinking") or ""
                if (content or thought) and first_content_at is None:
                    first_content_at = time.perf_counter()
                if content:
                    chunks.append(content)
                if thought:
                    thinking.append(thought)
                if part.get("done"):
                    final = part
        wall = time.perf_counter() - started
        eval_duration_s = (final.get("eval_duration") or 0) / 1e9
        prompt_duration_s = (final.get("prompt_eval_duration") or 0) / 1e9
        completion_tokens = final.get("eval_count")
        return {
            "raw_output": "".join(chunks),
            "thinking": "".join(thinking),
            "wall_latency_s": wall,
            "ttft_s": (first_content_at - started) if first_content_at else None,
            "prompt_tokens": final.get("prompt_eval_count"),
            "completion_tokens": completion_tokens,
            "total_tokens": (
                final.get("prompt_eval_count", 0) + completion_tokens
                if final.get("prompt_eval_count") is not None and completion_tokens is not None else None
            ),
            "eval_duration_s": eval_duration_s,
            "prompt_eval_duration_s": prompt_duration_s,
            "load_duration_s": (final.get("load_duration") or 0) / 1e9,
            "generation_tokens_per_s": (completion_tokens / eval_duration_s)
                if completion_tokens and eval_duration_s > 0 else None,
            "done_reason": final.get("done_reason"),
            "truncated": final.get("done_reason") == "length",
            "timestamp_utc": utc_now(),
        }


def pull_model(model: str, ollama_host: str, log_path: Path) -> None:
    env = os.environ.copy()
    env["OLLAMA_HOST"] = ollama_host
    log_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"[model] pulling/verifying {model}", flush=True)
    with log_path.open("a", encoding="utf-8") as log:
        ollama_bin = env.get("OLLAMA_BIN", "ollama")
        proc = subprocess.run(
            [ollama_bin, "pull", model], env=env, stdout=log, stderr=subprocess.STDOUT,
            text=True, check=False,
        )
    if proc.returncode != 0:
        raise RuntimeError(f"ollama pull failed for {model}; see {log_path}")


def unload_model(model: str, ollama_host: str) -> None:
    env = os.environ.copy()
    env["OLLAMA_HOST"] = ollama_host
    subprocess.run([env.get("OLLAMA_BIN", "ollama"), "stop", model], env=env, capture_output=True, text=True, check=False)


def verify_model_digest(client: OllamaClient, tag: str) -> str | None:
    for item in client.list_models():
        if item.get("name") == tag or item.get("model") == tag:
            return item.get("digest")
    return None


# ---------------------------------------------------------------------------
# Metrics / exports
# ---------------------------------------------------------------------------


def percentile(values: list[float], p: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * p
    low = math.floor(position)
    high = math.ceil(position)
    if low == high:
        return ordered[low]
    return ordered[low] * (high - position) + ordered[high] * (position - low)


def summarize_records(records: list[dict[str, Any]], expected: int,
                       model: str, dataset: str) -> dict[str, Any]:
    # A failed sample is retried on resume. Keep the latest outcome per sample
    # for accuracy/completion, but retain every attempt for call/failure counts.
    latest_by_id: dict[str, dict[str, Any]] = {}
    for record in records:
        latest_by_id[record["sample_id"]] = record
    latest = list(latest_by_id.values())
    completed = [r for r in latest if r.get("run_status") == "completed"]
    scored = [r for r in completed if r.get("is_correct") is not None]
    latencies = [float(r["wall_latency_s"]) for r in completed if r.get("wall_latency_s") is not None]
    prompt_tokens = [int(r["prompt_tokens"]) for r in completed if r.get("prompt_tokens") is not None]
    completion_tokens = [int(r["completion_tokens"]) for r in completed if r.get("completion_tokens") is not None]
    total_tokens = [int(r["total_tokens"]) for r in completed if r.get("total_tokens") is not None]
    eval_durations = [float(r["eval_duration_s"]) for r in completed if r.get("eval_duration_s") is not None]
    correct = sum(bool(r.get("is_correct")) for r in scored)
    parse_success_count = sum(bool(r.get("parse_success")) for r in completed)
    qa_f1 = [float(r["token_f1"]) for r in completed if r.get("token_f1") is not None]
    code_latency = [float(r["code_test_latency_s"]) for r in completed if r.get("code_test_latency_s") is not None]
    failed_attempts = sum(r.get("run_status") != "completed" for r in records)
    return {
        "model": model,
        "dataset": dataset,
        "expected_samples": expected,
        "attempted_samples": len(latest),
        "completed_samples": len(completed),
        "failed_sample_count": max(0, len(latest) - len(completed)),
        "failed_request_attempts": failed_attempts,
        "request_attempt_count": len(records),
        "scored_samples": len(scored),
        "correct_samples": correct,
        "accuracy_pct": (100 * correct / len(scored)) if scored else None,
        "parse_success_pct": (100 * parse_success_count / len(completed)) if completed else None,
        "completion_rate_pct": (100 * len(completed) / expected) if expected else None,
        "failure_rate_pct": (100 * (expected - len(completed)) / expected) if expected else None,
        "avg_prompt_tokens": statistics.mean(prompt_tokens) if prompt_tokens else None,
        "avg_completion_tokens": statistics.mean(completion_tokens) if completion_tokens else None,
        "avg_total_tokens": statistics.mean(total_tokens) if total_tokens else None,
        "total_prompt_tokens": sum(prompt_tokens),
        "total_completion_tokens": sum(completion_tokens),
        "total_tokens": sum(total_tokens),
        "avg_latency_s": statistics.mean(latencies) if latencies else None,
        "p50_latency_s": percentile(latencies, 0.50),
        "p95_latency_s": percentile(latencies, 0.95),
        "avg_ttft_s": statistics.mean([r["ttft_s"] for r in completed if r.get("ttft_s") is not None])
            if any(r.get("ttft_s") is not None for r in completed) else None,
        "throughput_tokens_per_s": (sum(completion_tokens) / sum(eval_durations))
            if eval_durations and sum(eval_durations) > 0 else None,
        "avg_qa_token_f1": statistics.mean(qa_f1) if qa_f1 else None,
        "avg_code_test_latency_s": statistics.mean(code_latency) if code_latency else None,
        "model_call_count": len(records),
        "summary_created_at_utc": utc_now(),
    }


def flatten_record(record: dict[str, Any]) -> dict[str, Any]:
    # Keep the common cross-model schema flat and stable. Dataset-specific
    # extras remain in the raw JSONL record and are preserved for inspection.
    keys = [
        "run_id", "model", "model_digest", "model_family", "model_parameter_size",
        "model_quantization", "hardware_gpu", "dataset", "split", "sample_id", "scorer",
        "gold_answer", "extracted_answer", "predicted_label", "is_correct", "parse_success",
        "exact_match", "token_f1", "run_status", "error_category", "error_message",
        "prompt_tokens", "completion_tokens", "total_tokens", "wall_latency_s", "ttft_s",
        "eval_duration_s", "prompt_eval_duration_s", "load_duration_s",
        "generation_tokens_per_s", "truncated", "code_test_latency_s",
    ]
    return {key: record.get(key) for key in keys} | {"raw_output": record.get("raw_output", "")}


def export_outputs(out_dir: Path) -> None:
    """Rebuild shared exports from every model directory, including prior jobs."""
    manifest_path = out_dir / "sample_manifest.json"
    if not manifest_path.exists():
        return
    manifest = load_json(manifest_path)
    expected_by_dataset = {
        key: int(value["evaluated_rows"]) for key, value in manifest.get("datasets", {}).items()
    }
    all_attempts: list[dict[str, Any]] = []
    latest_records: list[dict[str, Any]] = []
    summaries: list[dict[str, Any]] = []
    models_root = out_dir / "models"
    if not models_root.exists():
        return
    for model_dir in sorted(p for p in models_root.iterdir() if p.is_dir()):
        meta_path = model_dir / "run_meta.json"
        model_name = load_json(meta_path).get("model", model_dir.name) if meta_path.exists() else model_dir.name
        model_summaries: list[dict[str, Any]] = []
        for dataset, expected in expected_by_dataset.items():
            path = model_dir / f"{slug(dataset)}.jsonl"
            if not path.exists():
                continue
            rows = read_jsonl(path)
            all_attempts.extend(rows)
            latest_by_id: dict[str, dict[str, Any]] = {}
            for row in rows:
                latest_by_id[row["sample_id"]] = row
            latest_rows = list(latest_by_id.values())
            latest_records.extend(latest_rows)
            summary = summarize_records(rows, expected, model_name, dataset)
            summaries.append(summary)
            model_summaries.append(summary)
        if model_summaries:
            write_json(model_dir / "summary.json", model_summaries)

    sample_csv = out_dir / "sample_results.csv"
    if latest_records:
        flattened = [flatten_record(r) for r in latest_records]
        fields = list(flattened[0].keys())
        with sample_csv.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(flattened)
    attempts_csv = out_dir / "request_attempts.csv"
    if all_attempts:
        flattened_attempts = [flatten_record(r) for r in all_attempts]
        fields = list(flattened_attempts[0].keys())
        with attempts_csv.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(flattened_attempts)
    summary_csv = out_dir / "model_dataset_summary.csv"
    if summaries:
        fields = list(summaries[0].keys())
        with summary_csv.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(summaries)
    write_json(out_dir / "comparison_summary.json", summaries)


def load_existing(path: Path, signature: str) -> dict[str, dict[str, Any]]:
    rows = read_jsonl(path)
    existing: dict[str, dict[str, Any]] = {}
    for row in rows:
        if row.get("run_signature") != signature:
            raise RuntimeError(
                f"Existing results at {path} use a different run signature. "
                "Use a new output directory or move the old result file; do not mix benchmark settings."
            )
        if row.get("run_status") == "completed":
            existing[row["sample_id"]] = row
    return existing


# ---------------------------------------------------------------------------
# Main runner
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Sequential, resumable Ollama base-model evaluation")
    parser.add_argument("--models", default="", help="Comma-separated Ollama tags; default is all configured models")
    parser.add_argument("--datasets", default="", help="Comma-separated dataset keys; default is all eight")
    parser.add_argument("--limit", type=int, default=None, help="Override sample count for every selected dataset")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", default=os.environ.get("BASE_EVAL_OUT", "artifacts/base_eval"))
    parser.add_argument("--config-dir", default=str(here / "configs"))
    parser.add_argument("--ollama-host", default=os.environ.get("OLLAMA_HOST", "127.0.0.1:11434"))
    parser.add_argument("--num-ctx", type=int, default=8192)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--request-timeout", type=int, default=900)
    parser.add_argument("--code-timeout", type=int, default=5)
    parser.add_argument("--code-memory-mb", type=int, default=512)
    parser.add_argument("--enable-code-execution", action="store_true",
                        help="Execute generated MBPP/HumanEval code. See security warning in README.")
    parser.add_argument("--skip-pull", action="store_true", help="Do not call ollama pull; require tags already installed")
    parser.add_argument("--no-unload", action="store_true", help="Do not unload each model after its datasets finish")
    parser.add_argument("--dry-run", action="store_true", help="Load/freeze datasets and print plan without pulling models")
    return parser.parse_args()


def normalize_ollama_host(host: str) -> tuple[str, str]:
    if host.startswith("http://") or host.startswith("https://"):
        base = host.rstrip("/")
        host_value = host.split("://", 1)[1]
    else:
        host_value = host
        base = f"http://{host_value}"
    return base, host_value


def shutil_which(command: str) -> str | None:
    """Small PATH lookup without importing an extra dependency."""
    for directory in os.environ.get("PATH", "").split(os.pathsep):
        candidate = Path(directory) / command
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return str(candidate)
    return None


def main() -> int:
    args = parse_args()
    config_dir = Path(args.config_dir).resolve()
    out_dir = Path(args.out).expanduser().resolve()
    model_cfg = load_json(config_dir / "models.json")
    dataset_cfg = load_json(config_dir / "datasets.json")

    models = model_cfg["models"]
    dataset_keys = list(dataset_cfg["datasets"].keys())
    if args.models:
        wanted = {x.strip() for x in args.models.split(",") if x.strip()}
        models = [m for m in models if m["tag"] in wanted]
        missing = wanted - {m["tag"] for m in models}
        if missing:
            raise SystemExit(f"Unknown model tag(s): {sorted(missing)}")
    if args.datasets:
        wanted_ds = [x.strip() for x in args.datasets.split(",") if x.strip()]
        missing = set(wanted_ds) - set(dataset_keys)
        if missing:
            raise SystemExit(f"Unknown dataset key(s): {sorted(missing)}")
        dataset_keys = wanted_ds
    if not models or not dataset_keys:
        raise SystemExit("Select at least one model and one dataset.")
    if args.limit is not None and args.limit <= 0:
        raise SystemExit("--limit must be a positive integer.")

    # Persist HF caches with model outputs, rather than filling node-local /tmp.
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(os.environ.get("HF_DATASETS_CACHE", str(out_dir / "hf_cache"))).expanduser()
    cache_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("HF_DATASETS_CACHE", str(cache_dir))
    os.environ.setdefault("HF_HOME", str(out_dir / "hf_home"))

    print("[setup] loading and freezing benchmark samples", flush=True)
    samples, sample_manifest = freeze_samples(
        dataset_cfg["datasets"], dataset_keys, cache_dir, args.seed, args.limit
    )
    manifest_path = out_dir / "sample_manifest.json"
    if manifest_path.exists():
        previous = load_json(manifest_path)
        if previous.get("manifest_sha256") != sample_manifest.get("manifest_sha256"):
            raise RuntimeError(
                f"Frozen sample manifest changed at {manifest_path}. Use a new output directory "
                "or intentionally archive the old benchmark run before changing samples."
            )
    else:
        write_json(manifest_path, sample_manifest)

    base_url, ollama_host_value = normalize_ollama_host(args.ollama_host)
    options = {"temperature": args.temperature, "seed": args.seed, "num_ctx": args.num_ctx}
    run_settings = {
        "prompt_version": PROMPT_VERSION,
        "temperature": args.temperature,
        "seed": args.seed,
        "num_ctx": args.num_ctx,
        "dataset_manifest_sha256": sample_manifest["manifest_sha256"],
        "code_execution_enabled": args.enable_code_execution,
        "code_timeout_s": args.code_timeout,
        "code_memory_mb": args.code_memory_mb,
        "dataset_configs": {
            key: {
                "path": dataset_cfg["datasets"][key]["path"],
                "config": dataset_cfg["datasets"][key].get("config"),
                "subsets": dataset_cfg["datasets"][key].get("subsets"),
                "split": dataset_cfg["datasets"][key]["split"],
                "max_output_tokens": dataset_cfg["datasets"][key].get("max_output_tokens", 1024),
            }
            for key in dataset_keys
        },
    }
    run_signature = sha256_json(run_settings)
    write_json(out_dir / "run_manifest.json", {
        "created_at_utc": utc_now(),
        "run_signature": run_signature,
        "settings": run_settings,
        "ollama_host": base_url,
        "models": models,
        "datasets": sample_manifest["datasets"],
        "python": sys.version,
        "hostname": os.uname().nodename if hasattr(os, "uname") else "unknown",
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
    })

    if args.dry_run:
        print("\nDRY RUN: no model pulls or inference will be performed.")
        print(f"Models ({len(models)}): " + ", ".join(m["tag"] for m in models))
        for key in dataset_keys:
            print(f"  {key}: {len(samples[key])} fixed samples")
        print(f"Output: {out_dir}")
        return 0

    client = OllamaClient(base_url, args.request_timeout, options)
    health = client.health()
    gpu_name = None
    if shutil_which("nvidia-smi"):
        try:
            gpu_result = subprocess.run(
                ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                capture_output=True, text=True, timeout=15, check=False,
            )
            if gpu_result.returncode == 0:
                gpu_name = gpu_result.stdout.strip().splitlines()[0] if gpu_result.stdout.strip() else None
        except Exception:
            pass
    runtime_metadata = {
        "ollama_server": health,
        "ollama_host": base_url,
        "gpu_name": gpu_name,
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "slurm_partition": os.environ.get("SLURM_JOB_PARTITION"),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "python": sys.version,
        "hostname": os.uname().nodename if hasattr(os, "uname") else "unknown",
    }
    write_json(out_dir / "runtime_metadata.json", runtime_metadata)
    print(f"[ollama] server version={health.get('version', 'unknown')} host={base_url} gpu={gpu_name}", flush=True)

    total_requests = sum(len(samples[k]) for k in dataset_keys) * len(models)
    print(f"[plan] {len(models)} models x {sum(len(samples[k]) for k in dataset_keys)} samples/model "
          f"= up to {total_requests} requests", flush=True)

    for model_index, model_cfg_item in enumerate(models, 1):
        model = model_cfg_item["tag"]
        model_dir = out_dir / "models" / slug(model)
        model_dir.mkdir(parents=True, exist_ok=True)
        print(f"\n[model {model_index}/{len(models)}] {model}", flush=True)
        pull_log = out_dir / "pull_logs" / f"{slug(model)}.log"
        if not args.skip_pull:
            pull_model(model, ollama_host_value, pull_log)
        else:
            print(f"[model] --skip-pull set; assuming {model} is already installed", flush=True)

        digest = verify_model_digest(client, model)
        if digest is None:
            raise RuntimeError(f"Model {model} not visible in Ollama /api/tags after pull.")
        model_details = client.show_model(model)
        details = model_details.get("details", {}) or {}
        model_info = {
            "model": model,
            "digest": digest,
            "family": details.get("family"),
            "families": details.get("families"),
            "parameter_size": details.get("parameter_size"),
            "quantization_level": details.get("quantization_level"),
            "ollama_show": model_details,
        }
        write_json(model_dir / "model_info.json", model_info)
        warmup_path = model_dir / "warmup.json"
        if not warmup_path.exists():
            print(f"[model] warmup {model}", flush=True)
            warmup = client.warmup(model)
            warmup.update({"model": model, "model_digest": digest})
            write_json(warmup_path, warmup)

        model_run_signature = sha256_json({"run_signature": run_signature, "model": model, "digest": digest})
        model_meta_path = model_dir / "run_meta.json"
        if model_meta_path.exists():
            previous = load_json(model_meta_path)
            if previous.get("run_signature") != model_run_signature:
                raise RuntimeError(f"Run settings/model digest mismatch in {model_meta_path}; will not mix runs.")
        else:
            write_json(model_meta_path, {
                "model": model, "model_digest": digest,
                "run_signature": model_run_signature,
                "settings": run_settings,
                "started_at_utc": utc_now(),
            })

        for dataset_key in dataset_keys:
            dataset_samples = samples[dataset_key]
            dataset_path = model_dir / f"{slug(dataset_key)}.jsonl"
            existing = load_existing(dataset_path, model_run_signature)
            todo = [s for s in dataset_samples if s["sample_id"] not in existing]
            print(f"[dataset] {dataset_key}: {len(existing)} already saved; {len(todo)} remaining", flush=True)
            max_tokens = int(dataset_cfg["datasets"][dataset_key].get("max_output_tokens", 1024))
            for sample_index, sample in enumerate(todo, 1):
                started_utc = utc_now()
                print(f"  [{sample_index}/{len(todo)}] {sample['sample_id']}", flush=True)
                base_record: dict[str, Any] = {
                    "run_id": os.environ.get("SLURM_JOB_ID", f"manual-{datetime.now().strftime('%Y%m%d%H%M%S')}"),
                    "run_signature": model_run_signature,
                    "model": model,
                    "model_digest": digest,
                    "model_family": details.get("family"),
                    "model_parameter_size": details.get("parameter_size"),
                    "model_quantization": details.get("quantization_level"),
                    "hardware_gpu": gpu_name,
                    "dataset": dataset_key,
                    "split": dataset_cfg["datasets"][dataset_key]["split"],
                    "sample_id": sample["sample_id"],
                    "scorer": sample["scorer"],
                    "gold_answer": sample["gold_answer"],
                    "prompt_version": PROMPT_VERSION,
                    "started_at_utc": started_utc,
                    "max_output_tokens": max_tokens,
                }
                try:
                    call = client.generate(model, make_messages(sample), max_tokens)
                    scored = score_sample(
                        sample, call["raw_output"], args.enable_code_execution,
                        args.code_timeout, args.code_memory_mb,
                    )
                    base_record.update(call)
                    base_record.update(scored)
                    base_record["run_status"] = "completed"
                    base_record["error_category"] = None
                    base_record["error_message"] = None
                except Exception as exc:
                    base_record.update({
                        "run_status": "failed",
                        "is_correct": None,
                        "parse_success": False,
                        "error_category": type(exc).__name__,
                        "error_message": str(exc)[:2000],
                        "traceback": traceback.format_exc(limit=8),
                    })
                base_record["finished_at_utc"] = utc_now()
                append_jsonl(dataset_path, base_record)
                # Persist a small live status file for PACE logs/monitoring.
                write_json(out_dir / "status.json", {
                    "updated_at_utc": utc_now(),
                    "current_model": model,
                    "current_dataset": dataset_key,
                    "current_sample": sample["sample_id"],
                    "total_models": len(models),
                    "completed_model_index": model_index,
                })
            rows = read_jsonl(dataset_path)
            summary = summarize_records(rows, len(dataset_samples), model, dataset_key)
            print(
                f"[summary] {model} | {dataset_key} | accuracy={summary['accuracy_pct']} "
                f"tokens={summary['total_tokens']} p50={summary['p50_latency_s']}s "
                f"p95={summary['p95_latency_s']}s "
                f"failed_samples={summary['failed_sample_count']} "
                f"failed_attempts={summary['failed_request_attempts']}",
                flush=True,
            )
            export_outputs(out_dir)

        write_json(model_dir / "finished.json", {"model": model, "finished_at_utc": utc_now()})
        if not args.no_unload:
            print(f"[model] unloading {model}", flush=True)
            unload_model(model, ollama_host_value)
        export_outputs(out_dir)

    write_json(out_dir / "finished.json", {
        "finished_at_utc": utc_now(),
        "models_completed": [m["tag"] for m in models],
        "datasets_completed": dataset_keys,
        "run_signature": run_signature,
    })
    print(f"\n[DONE] Results saved under: {out_dir}", flush=True)
    print(f"  - {out_dir / 'sample_results.csv'}")
    print(f"  - {out_dir / 'model_dataset_summary.csv'}")
    print(f"  - {out_dir / 'comparison_summary.json'}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\nInterrupted. Completed samples are saved; rerun the same command to resume.", file=sys.stderr)
        raise SystemExit(130)
