"""Multi-agent debate protocol (debaters on Groq).

Faithful to the original MAD protocol: each agent answers independently
(round 0), then for N rounds every agent sees the other agents' latest
answers and revises its own. Every agent's answer at every round is kept,
so the flip matrix and conformity rate (analyze.py) need no re-runs.

The judge is NOT here -- aggregation (vote or Gemini judge) is applied to the
final-round answers by the experiment runner, so the same debate transcript
can be aggregated either way.
"""
from extract import extract_answer

AGENT_SYSTEM = (
    "You are one debater in a multi-agent debate solving a math word problem. "
    "Show brief step-by-step reasoning, then end with 'Final answer: <integer>' "
    "on its own line. Change your answer only for a real reason, never merely "
    "because the other agents disagree."
)


def _initial_messages(question):
    return [{"role": "system", "content": AGENT_SYSTEM},
            {"role": "user", "content": question}]


def _revise_messages(question, own_prev, others_prev):
    others = "\n\n".join(f"Agent {i + 1} answered:\n{a}"
                         for i, a in enumerate(others_prev))
    user = (
        f"Question:\n{question}\n\n"
        f"Your previous answer:\n{own_prev}\n\n"
        f"The other agents this round:\n{others}\n\n"
        "Reconsider in light of their reasoning. If you still disagree, hold "
        "your position and say why. End with 'Final answer: <integer>' on its "
        "own line."
    )
    return [{"role": "system", "content": AGENT_SYSTEM},
            {"role": "user", "content": user}]


def _sample(call_fn, provider, model, messages, temperature, gold):
    try:
        r = call_fn(provider, model, messages, temperature=temperature, gold=gold)
        return {"model": model, "text": r["text"],
                "answer": extract_answer(r["text"]),
                "prompt_tokens": r["prompt_tokens"],
                "completion_tokens": r["completion_tokens"],
                "total_tokens": r["total_tokens"], "error": None}
    except Exception as e:  # noqa: BLE001
        return {"model": model, "text": "", "answer": None,
                "prompt_tokens": 0, "completion_tokens": 0,
                "total_tokens": 0, "error": f"{type(e).__name__}: {e}"}


def run_debate(question, gold, models, n_rounds, temperature,
               call_fn, provider="groq"):
    """Return `rounds`: a list of length n_rounds+1, each a list over agents.

    rounds[0] = independent answers; rounds[-1] = final answers. models is one
    entry per agent seat (same model repeated = homogeneous; distinct = het).
    """
    rounds = []

    # Round 0 -- independent
    rounds.append([
        _sample(call_fn, provider, m, _initial_messages(question),
                temperature, gold)
        for m in models
    ])

    # Rounds 1..N -- revise after seeing the others
    for _ in range(n_rounds):
        prev = rounds[-1]
        cur = []
        for i, m in enumerate(models):
            others = [prev[j]["text"] for j in range(len(models)) if j != i]
            cur.append(_sample(call_fn, provider, m,
                               _revise_messages(question, prev[i]["text"], others),
                               temperature, gold))
        rounds.append(cur)

    return rounds


def final_answers(rounds):
    return [s["answer"] for s in rounds[-1]]


def final_texts(rounds):
    return [s["text"] for s in rounds[-1]]
