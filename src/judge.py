"""Aggregation: turn several candidate answers into one final answer.

Two interchangeable aggregators, so aggregation is a controlled factor:
  - vote:  majority vote over the extracted candidate answers (free, no call)
  - judge: a separate Gemini model reads the candidates and decides (1 call)

The judge is deliberately a different model from the Groq debaters, and never
sees the gold answer (real providers ignore the `gold` argument; it only
reaches the offline mock). Keeping the judge model fixed across every
judge-aggregated condition is what makes "judge vs vote" a fair comparison
rather than a smuggled model upgrade.
"""
from extract import extract_answer, majority_vote
import re

JUDGE_SYSTEM = (
    "You are an impartial judge. You did not take part in the debate. Read the "
    "candidate answers and their reasoning, then decide the single best final "
    "answer. If they disagree, say which reasoning is most convincing. End with "
    "'VERDICT: <candidate number>' on its own line, where the number identifies"
    "WHICH candidate you endorse (1, 2, 3...) -- not the numeric answer itself."
)

def resolve_verdict(judge_text, candidate_answers):
    """'VERDICT: 2' means candidate 2 is right, NOT that the answer is 2."""
    m = re.search(r"VERDICT:\s*([0-9]+)", judge_text or "", re.I)
    v = int(m.group(1)) if m else None
    if v is not None and 1 <= v <= len(candidate_answers):
        if candidate_answers[v - 1] is not None:
            return candidate_answers[v - 1]
    return extract_answer(judge_text)

def aggregate_vote(candidate_answers):
    """Majority vote over already-extracted answers. Returns (answer, None)."""
    return majority_vote(candidate_answers), None


def aggregate_judge(question, candidate_texts, provider, model,
                    temperature, call_fn, gold=None, candidate_answers=None):
    """Gemini judge over the candidates' full reasoning. Returns (answer, rec)."""
    block = "\n\n".join(f"Candidate {i + 1}:\n{t}"
                        for i, t in enumerate(candidate_texts))
    user = (
        f"Question:\n{question}\n\n"
        f"{len(candidate_texts)} AI agents answered this problem. Their answers "
        f"with reasoning:\n\n{block}\n\n"
        "Decide the single best final answer."
    )
    messages = [{"role": "system", "content": JUDGE_SYSTEM},
                {"role": "user", "content": user}]
    try:
        r = call_fn(provider, model, messages, temperature=temperature, gold=gold)
        answer = (resolve_verdict(r["text"], candidate_answers)
                  if candidate_answers is not None
                  else extract_answer(r["text"]))
        rec = {"text": r["text"], "answer": answer,
               "prompt_tokens": r["prompt_tokens"],
               "completion_tokens": r["completion_tokens"],
               "total_tokens": r["total_tokens"],
               "provider": provider, "model": model, "error": None}
    except Exception as e:  # noqa: BLE001
        rec = {"text": "", "answer": None, "prompt_tokens": 0,
               "completion_tokens": 0, "total_tokens": 0,
               "provider": provider, "model": model,
               "error": f"{type(e).__name__}: {e}"}
    return rec["answer"], rec
