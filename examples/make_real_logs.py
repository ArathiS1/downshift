"""Create REAL Downshift logs from public datasets, answered by a real model.

This gives you realistic production-style traffic when you don't have an app with users yet.
Every answer comes from the model you choose; the inputs come from public Hugging Face datasets.

    pip install -e ".[llm,data]"
    python examples/make_real_logs.py --model gpt-4.1 --n 150 --out real_logs.jsonl
    python examples/make_real_logs.py --model ollama/qwen3:14b --n 80   # free, runs locally

Tasks (pick with --tasks):
  intent    banking customer messages -> one of 77 intents (label)       dataset: mteb/banking77
  sql       question + table schema -> SQL query (text)                  dataset: b-mc2/sql-create-context
  summary   news article -> 2-sentence summary (text)                    dataset: abisee/cnn_dailymail
  extract   news article -> JSON of people, organisations, places (json) dataset: abisee/cnn_dailymail

Cost: about 4 calls x n x (avg prompt size). With --n 150 on a frontier API this is usually a few dollars;
check your provider's prices first. With Ollama it is free but slower.
"""
from __future__ import annotations

import argparse
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from downshift.capture import Recorder  # noqa: E402


def _load(name, *args, split="train"):
    try:
        from datasets import load_dataset
    except ImportError:
        sys.exit('Install the datasets library first:  pip install -e ".[data]"')
    return load_dataset(name, *args, split=split)


def intent_tasks(n, rng):
    ds = _load("mteb/banking77", split="test")
    labels = sorted(ds.unique("label_text"))
    rows = rng.sample(range(len(ds)), min(n, len(ds)))
    label_list = ", ".join(labels)
    for i in rows:
        text = ds[i]["text"]
        yield "intent_classification", [
            {"role": "system", "content": "You classify banking customer messages. Reply with the intent name only, "
                                          "exactly as written in the list, nothing else."},
            {"role": "user", "content": f"Intents: {label_list}\n\nMessage: {text}"}]


def sql_tasks(n, rng):
    ds = _load("b-mc2/sql-create-context")
    for i in rng.sample(range(len(ds)), n):
        row = ds[i]
        yield "text_to_sql", [
            {"role": "system", "content": "You write SQLite queries. Reply with the SQL query only, no explanation."},
            {"role": "user", "content": f"Schema:\n{row['context']}\n\nQuestion: {row['question']}"}]


def _articles(n, rng):
    ds = _load("abisee/cnn_dailymail", "3.0.0", split="validation")
    return [ds[i]["article"][:3000] for i in rng.sample(range(len(ds)), n)]


def summary_tasks(n, rng):
    for art in _articles(n, rng):
        yield "news_summary", [
            {"role": "system", "content": "Summarise news articles in exactly two plain sentences."},
            {"role": "user", "content": art}]


def extract_tasks(n, rng):
    for art in _articles(n, random.Random(rng.random())):
        yield "entity_extraction", [
            {"role": "system", "content": 'Extract entities as JSON: {"people": [...], "organizations": [...], '
                                          '"locations": [...]}. Use full names as written. Reply with JSON only.'},
            {"role": "user", "content": art}]


TASKS = {"intent": intent_tasks, "sql": sql_tasks, "summary": summary_tasks, "extract": extract_tasks}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="Your 'current' model, e.g. gpt-4.1 or ollama/qwen3:14b")
    ap.add_argument("--n", type=int, default=100, help="Requests per task")
    ap.add_argument("--tasks", default="intent,sql,summary,extract")
    ap.add_argument("--out", default="real_logs.jsonl")
    ap.add_argument("--workers", type=int, default=6, help="Parallel calls (use 1-2 for Ollama)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    jobs = []
    for name in args.tasks.split(","):
        name = name.strip()
        if name not in TASKS:
            sys.exit(f"unknown task {name!r}; choose from {', '.join(TASKS)}")
        print(f"Loading {name} inputs...")
        jobs += list(TASKS[name](args.n, rng))
    rng.shuffle(jobs)

    rec = Recorder(args.out, temperature=0)
    print(f"Calling {args.model} for {len(jobs)} requests -> {args.out}")
    done = failed = 0
    start = time.time()

    def call(job):
        task, messages = job
        return rec.completion(args.model, messages, task=task)

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(call, j) for j in jobs]
        for f in as_completed(futures):
            try:
                f.result()
                done += 1
            except Exception as exc:  # keep going; report at the end
                failed += 1
                if failed <= 3:
                    print(f"  error: {str(exc)[:200]}")
            if (done + failed) % 25 == 0:
                print(f"  {done + failed}/{len(jobs)}  ({time.time() - start:.0f}s)")
    print(f"Done: {done} logged, {failed} failed. Next:\n"
          f"  downshift run {args.out} -c <cheaper models> --judge {args.model} --group-by task --prices prices.json")


if __name__ == "__main__":
    main()
