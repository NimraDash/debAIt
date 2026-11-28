"""Phase 1 runner: Single CoT + self-consistency (k=3, k=6) over a question set.

Append-only JSONL logging with resume: every (question, condition) is written
as it finishes, and re-running skips whatever is already logged, so a dropped
Colab session costs you only the calls that were in flight.

Examples
--------
Offline pipeline check (no keys, no network):
    python src/run_phase1.py --provider mock --data data/smoke10.jsonl \
        --conditions single,sc3,sc6 --out logs/phase1_mock.jsonl

Real smoke test on 10 real questions:
    python src/run_phase1.py --provider groq --data data/gsm8k_200.jsonl \
        --limit 10 --conditions single,sc3,sc6 --out logs/phase1.jsonl

Full Phase 1 run:
    python src/run_phase1.py --provider groq --data data/gsm8k_200.jsonl \
        --conditions single,sc3,sc6 --out logs/phase1.jsonl
"""
import argparse
import json
import math
import os
import sys
import time

sys.path.insert(0, os.path.dirname(__file__))
from config import (TEMPERATURE, MAX_TOKENS, DEFAULT_GROQ_MODEL,   # noqa: E402
                    DEFAULT_GEMINI_MODEL, CONDITIONS)
from providers import call_model                                   # noqa: E402
from conditions import run_condition                               # noqa: E402

try:
    from dotenv import load_dotenv
    load_dotenv()
except Exception:
    pass


def load_questions(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def done_keys(out_path):
    keys = set()
    if os.path.exists(out_path):
        with open(out_path) as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    keys.add((r["id"], r["condition"]))
    return keys


def append(out_path, record):
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "a") as f:
        f.write(json.dumps(record) + "\n")


def default_model(provider):
    return {"groq": DEFAULT_GROQ_MODEL,
            "gemini": DEFAULT_GEMINI_MODEL}.get(provider, "mock")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--provider", default="groq")
    ap.add_argument("--model", default=None)
    ap.add_argument("--data", default="data/gsm8k_200.jsonl")
    ap.add_argument("--out", default="logs/phase1.jsonl")
    ap.add_argument("--conditions", default="single,sc3,sc6")
    ap.add_argument("--limit", type=int, default=None,
                    help="only the first N questions (use for smoke tests)")
    a = ap.parse_args()

    model = a.model or default_model(a.provider)
    conds = [c.strip() for c in a.conditions.split(",") if c.strip()]
    for c in conds:
        if c not in CONDITIONS:
            sys.exit(f"Unknown condition '{c}'. Known: {list(CONDITIONS)}")

    questions = load_questions(a.data)
    if a.limit:
        questions = questions[:a.limit]
    done = done_keys(a.out)

    planned = len(questions) * len(conds)
    todo = planned - sum((q["id"], c) in done for q in questions for c in conds)
    print(f"provider={a.provider} model={model} temp={TEMPERATURE}")
    print(f"{len(questions)} questions x {len(conds)} conditions = {planned} "
          f"units; {planned - todo} already logged, {todo} to run.\n")

    t0 = time.time()
    for q in questions:
        for c in conds:
            if (q["id"], c) in done:
                continue
            res = run_condition(q["question"], q["gold"], a.provider, model,
                                CONDITIONS[c], TEMPERATURE, call_model)
            append(a.out, {
                "id": q["id"], "condition": c,
                "provider": a.provider, "model": model,
                "temperature": TEMPERATURE,
                "question": q["question"], "gold": q["gold"],
                "ts": time.time(), **res,
            })
            flag = "OK " if res["correct"] else "   "
            print(f"  {flag}{q['id']} {c:<6} pred={res['final_answer']} "
                  f"gold={q['gold']} tok={res['total_tokens']}")

    print(f"\nDone in {time.time() - t0:.0f}s. Summary:\n")
    summarize(a.out, conds)


def summarize(out_path, conds=None):
    rows = load_questions(out_path)
    by = {}
    for r in rows:
        by.setdefault(r["condition"], []).append(r)
    order = conds or list(by)
    print(f"  {'condition':<8} {'n':>4} {'acc':>7} {'95% CI':>16} "
          f"{'calls':>7} {'tokens':>9} {'extract_fail':>12}")
    for c in order:
        rs = by.get(c, [])
        if not rs:
            continue
        n = len(rs)
        k = sum(r["correct"] for r in rs)
        p = k / n
        half = 1.96 * math.sqrt(p * (1 - p) / n) if n else 0
        lo, hi = max(0, p - half), min(1, p + half)
        calls = sum(r["n_calls"] for r in rs)
        toks = sum(r["total_tokens"] for r in rs)
        fails = sum(r["extraction_failures"] for r in rs)
        print(f"  {c:<8} {n:>4} {p:>7.3f} [{lo:>5.3f},{hi:>5.3f}]  "
              f"{calls:>7} {toks:>9} {fails:>12}")


if __name__ == "__main__":
    main()
