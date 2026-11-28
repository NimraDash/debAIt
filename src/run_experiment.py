"""Unified experiment runner for DebAIt (full project).

Runs any subset of the factorial in config.CONDITION_SPECS over a question
set, with Groq debaters/samplers and a Gemini judge. Append-only JSONL
logging with resume; separate Groq / Gemini call and token accounting so the
cost of the judge is never hidden. Offline-testable with --provider mock.

Examples
--------
Offline pipeline check (no keys, no network):
    python src/run_experiment.py --provider mock --data data/smoke10.jsonl \
        --conditions single,sc6,sc6_judge,debate_vote,debate_judge \
        --out logs/experiment_mock.jsonl

Real smoke test (5 questions, all conditions):
    python src/run_experiment.py --data data/gsm8k_200.jsonl --limit 5 \
        --out logs/experiment.jsonl

Full run:
    python src/run_experiment.py --data data/gsm8k_200.jsonl \
        --out logs/experiment.jsonl
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(__file__))
import config as C                                      # noqa: E402
from providers import call_model                        # noqa: E402
from conditions import collect_samples                  # noqa: E402
from debate import run_debate, final_answers, final_texts  # noqa: E402
from judge import aggregate_vote, aggregate_judge        # noqa: E402
from extract import is_correct                           # noqa: E402

try:
    from dotenv import load_dotenv
    load_dotenv()
except Exception:
    pass


def _groq_model(provider, override):
    if override:
        return override
    return C.DEFAULT_GROQ_MODEL if provider != "mock" else "mock"


def _debater_models(spec, provider, groq_model):
    which = spec.get("models", "homo")
    base = C.DEBATE_MODELS_HOMO if which == "homo" else C.DEBATE_MODELS_HETERO
    # In mock mode every seat is the mock model; keep the seat count.
    return ["mock"] * len(base) if provider == "mock" else (
        [groq_model] * C.N_DEBATE_AGENTS if which == "homo" else base)


def _sum(items, field):
    return sum(x.get(field, 0) or 0 for x in items)


def run_one(cond, spec, q, provider, groq_model, judge_provider, judge_model):
    """Execute a single condition on a single question -> a record dict."""
    question, gold = q["question"], q["gold"]
    groq_samples, judge_rec = [], None

    if spec["kind"] == "sample":
        groq_samples = collect_samples(question, gold, provider, groq_model,
                                       spec["k"], C.TEMPERATURE, call_model)
        cand_answers = [s["answer"] for s in groq_samples]
        cand_texts = [s["text"] for s in groq_samples]
        debater_models = [groq_model]
        rounds = None
    else:  # debate
        models = _debater_models(spec, provider, groq_model)
        rounds = run_debate(question, gold, models, C.N_DEBATE_ROUNDS,
                            C.TEMPERATURE, call_model, provider=provider)
        cand_answers = final_answers(rounds)
        cand_texts = final_texts(rounds)
        debater_models = models
        groq_samples = [s for rnd in rounds for s in rnd]  # for token totals

    if spec["agg"] == "vote":
        final, _ = aggregate_vote(cand_answers)
    else:
        jp = "mock" if provider == "mock" else judge_provider
        final, judge_rec = aggregate_judge(question, cand_texts, jp, judge_model,
                                           C.JUDGE_TEMPERATURE, call_model, gold=gold,
                                           candidate_answers=cand_answers)

    groq_calls = len(groq_samples)
    groq_tokens = _sum(groq_samples, "total_tokens")
    gem_calls = 1 if judge_rec else 0
    gem_tokens = judge_rec["total_tokens"] if judge_rec else 0

    rec = {
        "id": q["id"], "condition": cond, "kind": spec["kind"],
        "agg": spec["agg"], "debater_models": debater_models,
        "judge_model": judge_model if judge_rec else None,
        "temperature": C.TEMPERATURE, "question": question, "gold": gold,
        "final_answer": final, "correct": is_correct(final, gold),
        "groq_calls": groq_calls, "gemini_calls": gem_calls,
        "n_calls": groq_calls + gem_calls,
        "groq_tokens": groq_tokens, "gemini_tokens": gem_tokens,
        "total_tokens": groq_tokens + gem_tokens,
        "extraction_failures": _sum(
            [{"total_tokens": 1} for s in groq_samples if s["answer"] is None],
            "total_tokens"),
        "judge": judge_rec, "ts": time.time(),
    }
    errs = [x["error"] for x in groq_samples if x.get("error")]
    if judge_rec and judge_rec.get("error"):
        errs.append("judge: " + judge_rec["error"])
    rec["errors"] = errs
    if rounds is not None:
        rec["rounds"] = rounds
    else:
        rec["samples"] = groq_samples
    return rec


def preflight(provider, groq_model, judge_provider, judge_model, need_judge):
    """One tiny real call per provider BEFORE the big run, so a bad key, a
    retired model name or a blocked library fails loudly in seconds instead of
    silently producing 1,800 empty answers."""
    if provider == "mock":
        return
    checks = [(provider, groq_model)]
    if need_judge:
        checks.append((judge_provider, judge_model))
    for prov, model in checks:
        try:
            r = call_model(prov, model,
                           [{"role": "user", "content": "Reply with just: 7"}],
                           temperature=0.0, max_tokens=16, max_retries=1)
            print(f"  preflight OK  {prov}/{model} -> {r['text'].strip()[:20]!r}")
        except Exception as e:  # noqa: BLE001
            sys.exit(f"\nPREFLIGHT FAILED for {prov}/{model}:\n"
                     f"  {type(e).__name__}: {e}\n"
                     f"Fix this first (wrong key? retired model name in "
                     f"src/config.py? blocked library?). Nothing was logged.")


def done_keys(out_path):
    keys = set()
    if os.path.exists(out_path):
        with open(out_path) as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    keys.add((r["id"], r["condition"]))
    return keys


def append(out_path, rec):
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "a") as f:
        f.write(json.dumps(rec) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--provider", default="groq",
                    help="debater/sample provider: groq or mock")
    ap.add_argument("--groq-model", default=None)
    ap.add_argument("--judge-model", default=None)
    ap.add_argument("--data", default="data/gsm8k_200.jsonl")
    ap.add_argument("--out", default="logs/experiment.jsonl")
    ap.add_argument("--conditions",
                    default=",".join(C.CONDITION_SPECS.keys()))
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()

    groq_model = _groq_model(a.provider, a.groq_model)
    judge_model = a.judge_model or (
        "mock" if a.provider == "mock" else C.JUDGE_MODEL)
    conds = [c.strip() for c in a.conditions.split(",") if c.strip()]
    for c in conds:
        if c not in C.CONDITION_SPECS:
            sys.exit(f"Unknown condition '{c}'. Known: {list(C.CONDITION_SPECS)}")

    with open(a.data) as f:
        questions = [json.loads(line) for line in f if line.strip()]
    if a.limit:
        questions = questions[:a.limit]
    done = done_keys(a.out)

    planned = len(questions) * len(conds)
    print(f"provider={a.provider} groq={groq_model} judge={judge_model} "
          f"temp={C.TEMPERATURE}")
    print(f"{len(questions)} questions x {len(conds)} conditions = {planned}; "
          f"{sum((q['id'], c) in done for q in questions for c in conds)} "
          f"already logged.\n")

    need_judge = any(C.CONDITION_SPECS[c]["agg"] == "judge" for c in conds)
    preflight(a.provider, groq_model, C.JUDGE_PROVIDER, judge_model, need_judge)

    t0 = time.time()
    consecutive_bad = 0
    for q in questions:
        for c in conds:
            if (q["id"], c) in done:
                continue
            rec = run_one(c, C.CONDITION_SPECS[c], q, a.provider, groq_model,
                          C.JUDGE_PROVIDER, judge_model)
            if rec["errors"]:
                # Never log a unit that had API errors: it would be skipped on
                # resume and poison the results. Re-running retries it.
                consecutive_bad += 1
                print(f"  !! {q['id']} {c}: {len(rec['errors'])} call error(s), "
                      f"NOT logged. First: {rec['errors'][0][:200]}")
                if consecutive_bad >= 3:
                    sys.exit("\nStopping: 3 units in a row failed. Fix the "
                             "error above, then re-run the same command.")
                continue
            consecutive_bad = 0
            append(a.out, rec)
            flag = "OK " if rec["correct"] else "   "
            print(f"  {flag}{q['id']} {c:<20} pred={rec['final_answer']} "
                  f"gold={q['gold']} groq={rec['groq_calls']} "
                  f"gem={rec['gemini_calls']} tok={rec['total_tokens']}")
    print(f"\nDone in {time.time() - t0:.0f}s. "
          f"Run: python src/analyze.py --log {a.out}")


if __name__ == "__main__":
    main()
