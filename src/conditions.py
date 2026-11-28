"""The baseline conditions: Single CoT and self-consistency.

Single CoT is just self-consistency with k=1, so one function covers both.
Every intermediate sample (raw text + extracted answer + token counts) is
returned so nothing has to be recomputed or re-called later.
"""
from extract import extract_answer, majority_vote, is_correct

SYSTEM = (
    "You are a careful assistant that solves grade-school math word problems. "
    "Work through the problem step by step. Then, on the final line, write "
    "exactly '#### ' followed by the final answer as a plain integer, with no "
    "commas, units, or extra words."
)


def _messages(question):
    return [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": question}]


def collect_samples(question, gold, provider, model, k, temperature, call_fn):
    """Draw k independent samples for a question. Returns a list of sample dicts.

    A single failed sample (after the caller's own retries) is recorded as an
    error and sampling continues, so one bad call never loses a whole question
    (risk register). Shared by the Phase-1 runner and the full experiment.
    """
    samples = []
    for _ in range(k):
        try:
            r = call_fn(provider, model, _messages(question),
                        temperature=temperature, gold=gold)
            samples.append({
                "text": r["text"], "answer": extract_answer(r["text"]),
                "prompt_tokens": r["prompt_tokens"],
                "completion_tokens": r["completion_tokens"],
                "total_tokens": r["total_tokens"], "error": None,
            })
        except Exception as e:  # noqa: BLE001 - we want to log, not crash
            samples.append({
                "text": "", "answer": None, "prompt_tokens": 0,
                "completion_tokens": 0, "total_tokens": 0,
                "error": f"{type(e).__name__}: {e}",
            })
    return samples


def run_condition(question, gold, provider, model, k, temperature, call_fn):
    """Single CoT / self-consistency with majority vote (Phase-1 runner)."""
    samples = collect_samples(question, gold, provider, model, k,
                              temperature, call_fn)
    final = majority_vote([s["answer"] for s in samples])
    return {
        "final_answer": final,
        "correct": is_correct(final, gold),
        "n_calls": k,
        "prompt_tokens": sum(s["prompt_tokens"] for s in samples),
        "completion_tokens": sum(s["completion_tokens"] for s in samples),
        "total_tokens": sum(s["total_tokens"] for s in samples),
        "extraction_failures": sum(1 for s in samples if s["answer"] is None),
        "samples": samples,
    }
