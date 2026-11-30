"""Sample queries from benchmark datasets and run the DecompRoute pipeline."""
import argparse, json, os, random, re, subprocess, sys, tempfile, time, traceback
from pathlib import Path

from datasets import load_dataset

ROOT = Path(__file__).resolve().parent
while not (ROOT / "decomposer").is_dir() and ROOT != ROOT.parent:
    ROOT = ROOT.parent
for _p in ["decomposer", "router/src", "executor", "shared_context", "combiner-mcp/src"]:
    _full = str(ROOT / _p)
    if _full not in sys.path:
        sys.path.insert(0, _full)

ANSWER_FORMAT = {
    "gsm8k":     "numeric",
    "math":      "math",
    "hotpotqa":  "qa",
    "musique":   "qa",
    "mmlu_pro":  "mc",
    "sst2":      "sentiment",
    "ag_news":   "topic",
    "mbpp":      "code",
    "humaneval": "code",
}

SUCCESS_STATUSES = {"succeeded", "success", "completed"}


def _paras_hotpot(ctx):
    return "\n".join(f"[{t}] {' '.join(s)}" for t, s in zip(ctx["title"], ctx["sentences"]))


def _paras_musique(paras):
    return "\n".join(f"[{p['title']}] {p['paragraph_text']}" for p in paras)


def _gsm8k(ex, use_ctx):
    return ex["question"], ex["answer"].split("####")[-1].strip().replace(",", "")


def _math(ex, use_ctx):
    return ex["problem"], str(ex["answer"])


def _hotpot(ex, use_ctx):
    q = ex["question"]
    if use_ctx:
        q = f"Answer the question using these passages.\n{_paras_hotpot(ex['context'])}\n\nQuestion: {q}"
    return q, ex["answer"]


def _musique(ex, use_ctx):
    q = ex["question"]
    if use_ctx:
        q = f"Answer the question using these passages.\n{_paras_musique(ex['paragraphs'])}\n\nQuestion: {q}"
    return q, ex["answer"]


def _mbpp(ex, use_ctx):
    return f"{ex['text']} Your code should pass this test: {ex['test_list'][0]}", json.dumps(ex["test_list"])


def _humaneval(ex, use_ctx):
    gold = json.dumps({"test": ex["test"], "entry_point": ex["entry_point"], "prompt": ex["prompt"]})
    return f"Complete this Python function:\n{ex['prompt']}", gold


def _sst2(ex, use_ctx):
    return (f"Classify the sentiment of this sentence as 'positive' or 'negative': "
            f"{ex['sentence']}"), ["negative", "positive"][ex["label"]]


AG_LABELS = ["World", "Sports", "Business", "Sci/Tech"]


def _agnews(ex, use_ctx):
    return (f"Classify this news article as one of World, Sports, Business, Sci/Tech: "
            f"{ex['text']}"), AG_LABELS[ex["label"]]


LETTERS = "ABCDEFGHIJ"


def _mmlu_pro(ex, use_ctx):
    opts = "\n".join(f"{LETTERS[i]}. {o}" for i, o in enumerate(ex["options"]))
    q = (f"Answer this multiple-choice question with the letter of the correct option.\n\n"
         f"Question: {ex['question']}\n\nOptions:\n{opts}")
    return q, ex["answer"]


DATASETS = {
    "gsm8k":     (("openai/gsm8k", "main"), "test", _gsm8k, "number"),
    "math":      (("HuggingFaceH4/MATH-500", None), "test", _math, "string"),
    "hotpotqa":  (("hotpotqa/hotpot_qa", "distractor"), "validation", _hotpot, "contains"),
    "musique":   (("dgslibisey/MuSiQue", None), "validation", _musique, "contains"),
    "mbpp":      (("google-research-datasets/mbpp", "full"), "test", _mbpp, "exec_mbpp"),
    "humaneval": (("openai/openai_humaneval", None), "test", _humaneval, "exec_humaneval"),
    "sst2":      (("stanfordnlp/sst2", None), "validation", _sst2, "label"),
    "ag_news":   (("fancyzhx/ag_news", None), "test", _agnews, "label"),
    "mmlu_pro":  (("TIGER-Lab/MMLU-Pro", None), "test", _mmlu_pro, "letter"),
}


def norm(s):
    return re.sub(r"[^a-z0-9]+", " ", str(s).lower()).strip()


def last_number(text):
    nums = re.findall(r"-?\d[\d,]*\.?\d*", str(text))
    return float(nums[-1].replace(",", "")) if nums else None


def _extract_code(pred):
    m = re.findall(r"```(?:python)?\n(.*?)```", str(pred), re.S)
    return m[0] if m else str(pred)


def _run(program, timeout=10):
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "t.py")
        with open(p, "w") as f:
            f.write(program)
        try:
            r = subprocess.run([sys.executable, p], capture_output=True,
                               text=True, timeout=timeout, cwd=d)
            return r.returncode == 0
        except subprocess.TimeoutExpired:
            return False


def score(kind, pred, gold):
    if kind is None or pred is None:
        return None
    if kind == "number":
        p, g = last_number(pred), last_number(gold)
        return p is not None and g is not None and abs(p - g) < 1e-6
    if kind == "string":
        return norm(pred) == norm(gold)
    if kind in ("contains", "label"):
        return norm(gold) in norm(pred)
    if kind == "letter":
        t = str(pred).strip()
        m = (re.match(r"^\(?([A-J])\)?(?:[\.\):]|\s|$)", t)
             or re.search(r"answer is:?\s*\(?([A-J])\b", t))
        letter = m.group(1) if m else (re.findall(r"\b([A-J])\b", t) or [None])[-1]
        return letter is not None and letter == str(gold).strip().upper()
    if kind == "exec_humaneval":
        g = json.loads(gold)
        code = _extract_code(pred)
        if f"def {g['entry_point']}" not in code:
            code = g["prompt"] + code
        return _run(f"{code}\n\n{g['test']}\n\ncheck({g['entry_point']})\n")
    if kind == "exec_mbpp":
        return _run(_extract_code(pred) + "\n\n" + "\n".join(json.loads(gold)) + "\n")
    return None


def sample_items(name, n, seed, use_ctx):
    (path, cfg), split, adapter, _ = DATASETS[name]
    ds = load_dataset(path, cfg, split=split) if cfg else load_dataset(path, split=split)
    idx = list(range(len(ds)))
    random.Random(seed).shuffle(idx)
    items = []
    for i in idx[:n]:
        query, gold = adapter(ds[i], use_ctx)
        items.append({"dataset": name, "index": i, "id": f"{name}-{i}", "query": query, "gold": gold})
    return items


def read_rows(path):
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


def latest_by_id(rows):
    latest = {}
    for r in rows:
        latest[r["id"]] = r
    return latest


def _dur(window):
    return window[1] - window[0] if window else None


def main():
    from decomposer.planner import Decomposer
    from router.routing import Router
    from execution.workflow_executor import execute_workflow
    from shared_context.store import SharedContext

    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=list(DATASETS), choices=list(DATASETS))
    ap.add_argument("--n", type=int, default=5, help="queries per dataset")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--concurrency", type=int, default=1)
    ap.add_argument("--query-context", nargs="?", const="all", default="none",
                    choices=["none", "terminal", "all"],
                    help="which nodes get the original question")
    ap.add_argument("--no-passages", action="store_true", help="omit HotpotQA/MuSiQue passages")
    ap.add_argument("--out", required=True, help="output folder; use a new one per model/config")
    ap.add_argument("--runs-dir", default=str(ROOT / "shared_context/runs"))
    ap.add_argument("--format-hints", action="store_true")
    ap.add_argument("--combiner", action="store_true", help="enable the Combiner")
    ap.add_argument("--no-retry-crashed", action="store_true",
                    help="skip previously crashed queries instead of retrying them")
    args = ap.parse_args()

    decomp_model = os.environ.get("DECOMP_MODEL")
    if not decomp_model:
        sys.exit("DECOMP_MODEL is not set. Source .decomproute.env first.")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    results_path = out / "results.jsonl"

    config = {
        "decomp_model": decomp_model,
        "ollama_host": os.environ.get("OLLAMA_HOST"),
        "query_context": args.query_context,
        "format_hints": args.format_hints,
        "combiner": args.combiner,
        "concurrency": args.concurrency,
        "seed": args.seed,
        "n": args.n,
        "passages": not args.no_passages,
    }
    config_path = out / "config.json"
    if config_path.exists():
        prev = json.loads(config_path.read_text())
        diff = {k: (prev.get(k), v) for k, v in config.items()
                if k not in ("n", "ollama_host") and prev.get(k) != v}
        if diff:
            sys.exit(f"{out} was created with a different config: {diff}. Use a new --out folder.")
    config_path.write_text(json.dumps(config, indent=2))

    latest = latest_by_id(read_rows(results_path))
    done = {i for i, r in latest.items()
            if args.no_retry_crashed or r.get("status") != "crashed"}

    print(f"DECOMP_MODEL={decomp_model}  OLLAMA_HOST={config['ollama_host']}  "
          f"combiner={args.combiner}  query_context={args.query_context}  "
          f"format_hints={args.format_hints}")

    decomposer = Decomposer()
    router = Router.load()

    for name in args.datasets:
        scorer = DATASETS[name][3]
        try:
            items = sample_items(name, args.n, args.seed, not args.no_passages)
        except Exception:
            print(f"[{name}] could not load dataset")
            traceback.print_exc()
            continue

        for item in items:
            if item["id"] in done:
                continue
            row = {**item, **config, "scorer": scorer, "status": None, "prediction": None,
                   "correct": None, "error": None}

            row["t_start"] = time.time()
            try:
                a = time.time()
                dec = decomposer.decompose(item["query"])
                row["win_decompose"] = [a, time.time()]

                ctx = SharedContext.from_decomposition(dec, run_dir=args.runs_dir)
                row["plan_path"] = str(ctx.path)

                a = time.time()
                decisions = router.route_plan(ctx.plan)
                ctx.record_routing(decisions, router)
                row["win_route"] = [a, time.time()]

                a = time.time()
                wf = execute_workflow(
                    ctx.plan, ctx.tiers(),
                    output_dir=str(out / "workflows"),
                    enable_combiner=args.combiner,
                    stop_on_review=False,
                    max_concurrent_nodes=args.concurrency,
                    include_query_context=args.query_context,
                    answer_format=ANSWER_FORMAT[name] if args.format_hints else None,
                )
                row["win_execute"] = [a, time.time()]
                ctx.record_execution(wf)

                pred = wf["final_answer"]
                row.update({
                    "status": wf["status"],
                    "needs_review": wf["needs_review"],
                    "prediction": pred if isinstance(pred, (str, int, float, bool, list, dict, type(None))) else str(pred),
                    "correct": score(scorer, pred, item["gold"]),
                    "n_subtasks": len(ctx.plan["subtasks"]),
                    "run_id": wf["run_id"],
                    "plan_path": str(ctx.path),
                    "summary": wf["execution_summary"],
                    "error": wf["error"],
                })
            except Exception as exc:
                row.update({"status": "crashed", "error": f"{type(exc).__name__}: {exc}"})
                traceback.print_exc()
            row["t_end"] = time.time()
            row["total_wall_s"] = row["t_end"] - row["t_start"]
            row["decompose_s"] = _dur(row.get("win_decompose"))
            row["route_s"] = _dur(row.get("win_route"))
            row["execute_s"] = _dur(row.get("win_execute"))

            with results_path.open("a") as f:
                f.write(json.dumps(row, default=str) + "\n")
            print(f"{row['id']}: {row['status']} correct={row['correct']} "
                  f"pred={str(row['prediction'])[:60]!r} gold={str(item['gold'])[:40]!r} "
                  f"{row['total_wall_s']:.1f}s")

    latest = latest_by_id(read_rows(results_path))
    print(f"\nDataset summary ({decomp_model}, combiner={args.combiner}):")
    for name in args.datasets:
        rs = [r for r in latest.values() if r["dataset"] == name]
        if not rs:
            continue
        scored = [r for r in rs if r["correct"] is not None]
        acc = (f"{sum(bool(r['correct']) for r in scored)}/{len(scored)}"
               if scored else "n/a (not auto-scored)")
        ok = sum(str(r["status"]).lower() in SUCCESS_STATUSES for r in rs)
        crashed = sum(r["status"] == "crashed" for r in rs)
        statuses = sorted({str(r["status"]) for r in rs})
        print(f"  {name}: succeeded={ok}/{len(rs)} crashed={crashed} accuracy={acc} "
              f"avg_wall={sum(r['total_wall_s'] for r in rs)/len(rs):.1f}s statuses={statuses}")


if __name__ == "__main__":
    main()