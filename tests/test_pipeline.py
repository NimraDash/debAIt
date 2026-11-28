"""Offline end-to-end checks for debate + judge + analysis, via the mock.
Run:  python tests/test_pipeline.py
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from extract import extract_answer                       # noqa: E402
from providers import call_model                         # noqa: E402
from debate import run_debate, final_answers             # noqa: E402
from judge import aggregate_vote, aggregate_judge        # noqa: E402
from analyze import wilson, mcnemar                       # noqa: E402


def test_extract_verdict_and_final():
    assert extract_answer("blah\nVERDICT: 42") == "42"
    assert extract_answer("reasoning\nFinal answer: 7") == "7"
    # verdict wins over an earlier final-answer line
    assert extract_answer("Final answer: 3\nVERDICT: 9") == "9"


def test_debate_shape_and_logging():
    rounds = run_debate("q?", gold="12", models=["mock", "mock", "mock"],
                        n_rounds=2, temperature=0.7, call_fn=call_model,
                        provider="mock")
    assert len(rounds) == 3           # round 0 + 2 revision rounds
    assert all(len(r) == 3 for r in rounds)   # 3 agents each round
    assert all("answer" in s and "total_tokens" in s
               for r in rounds for s in r)     # every answer logged


def test_aggregators():
    ans, rec = aggregate_vote(["7", "7", "8"])
    assert ans == "7" and rec is None
    ans, rec = aggregate_judge("q?", ["Final answer: 5", "Final answer: 5"],
                               provider="mock", model="mock", temperature=0.0,
                               call_fn=call_model, gold="5")
    assert rec is not None and "total_tokens" in rec   # judge call accounted


def test_wilson_and_mcnemar():
    p, lo, hi = wilson(8, 10)
    assert 0 <= lo <= p <= hi <= 1
    a = {"q1": True, "q2": True, "q3": False, "q4": True}
    b = {"q1": True, "q2": False, "q3": False, "q4": False}
    bb, cc, stat, pv, _ = mcnemar(a, b)
    assert bb == 2 and cc == 0        # A right/B wrong on q2 and q4
    assert 0 <= pv <= 1


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print(f"  PASS  {fn.__name__}")
    print(f"\nAll {len(fns)} tests passed.")
