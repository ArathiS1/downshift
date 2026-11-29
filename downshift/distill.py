"""Turn KEEP/RISKY task types into fine-tuning datasets, labelled by the current (stronger) model.

The frozen eval set is held out so the trained model is later proven on examples it never saw.
Output is OpenAI chat fine-tuning JSONL, which most trainers accept (OpenAI, Together, Fireworks,
Unsloth/TRL via `messages` format).
"""
from __future__ import annotations

import json
import random
from pathlib import Path

from .ingest import load_logs


def export(out_dir: str | Path, logs_path: str | Path | None = None, min_examples: int = 50,
           val_frac: float = 0.1, seed: int = 0) -> list[dict]:
    out = Path(out_dir)
    results = json.loads((out / "results.json").read_text(encoding="utf-8"))
    assignments = json.loads((out / "assignments.json").read_text(encoding="utf-8"))
    logs_path = logs_path or results.get("logs_path")
    if not logs_path:
        raise SystemExit("Pass --logs: results.json does not record the log file path.")
    records = {r.id: r for r in load_logs(logs_path)}
    eval_rows = [json.loads(line) for line in (out / "evalset.jsonl").read_text(encoding="utf-8").splitlines() if line]
    held_out = {row["id"] for row in eval_rows}
    # also drop exact-duplicate prompts, so templated traffic can't leak eval examples into training
    held_prompts = {"\n".join(str(m.get("content", "")) for m in row["messages"] if m.get("role") != "assistant")
                    for row in eval_rows}

    rng = random.Random(seed)
    summary = []
    dist = out / "distill"
    dist.mkdir(exist_ok=True)
    for c in results["clusters"]:
        if c["recommended_verdict"] == "SAFE":
            continue
        ids = [i for i, cid in assignments.items() if cid == c["id"] and i not in held_out]
        examples = [records[i] for i in ids if i in records and records[i].prompt_text not in held_prompts]
        row = {"task": c["name"], "available": len(examples), "baseline": c["baseline_model"]}
        if len(examples) < min_examples:
            row["status"] = f"skipped: needs >= {min_examples} examples"
            summary.append(row)
            continue
        rng.shuffle(examples)
        n_val = max(1, int(len(examples) * val_frac))
        folder = dist / c["name"]
        folder.mkdir(exist_ok=True)
        for name, part in (("val.jsonl", examples[:n_val]), ("train.jsonl", examples[n_val:])):
            with open(folder / name, "w", encoding="utf-8") as fh:
                for r in part:
                    msgs = [m for m in r.messages if m.get("role") != "assistant"]
                    fh.write(json.dumps({"messages": msgs + [{"role": "assistant", "content": r.response}]}) + "\n")
        row.update(status="exported", train=len(examples) - n_val, val=n_val, folder=str(folder))
        summary.append(row)

    lines = ["# Distillation export", "",
             "Each folder is a fine-tuning dataset for one task type that no off-the-shelf cheap model passed.",
             "Labels are your current model's answers. The eval set is held out.", "",
             "| Task type | Examples | Status |", "| --- | --- | --- |"]
    lines += [f"| {s['task']} | {s['available']} | {s['status']} |" for s in summary]
    lines += ["", "## Next steps", "",
              "1. Fine-tune a small model on `train.jsonl` with any trainer (OpenAI, Together, Fireworks, Unsloth).",
              "2. Prove it on your traffic: `downshift run <logs> -c <your-fine-tuned-model> --prices prices.json`.",
              "3. Only a SAFE verdict routes traffic to it, and `GuardedRouter` keeps watching it live."]
    (dist / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary
