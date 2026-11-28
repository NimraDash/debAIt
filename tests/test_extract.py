"""Offline unit tests for extraction, grading, gold parsing, and voting.

These prove the pure logic the whole project rests on, without any API calls.
Run:  python tests/test_extract.py
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from extract import (extract_answer, parse_gold,          # noqa: E402
                    is_correct, majority_vote)


def test_extract_hash_format():
    assert extract_answer("blah blah\n#### 42") == "42"
    assert extract_answer("work\n#### 1,234") == "1234"
    assert extract_answer("#### -7") == "-7"
    assert extract_answer("#### 18.0") == "18"      # X.0 collapses to X


def test_extract_natural_language():
    assert extract_answer("So the answer is 18.") == "18"
    assert extract_answer("Answer: 250 dollars") == "250"
    assert extract_answer("the total is 9 apples") == "9"


def test_extract_fallback_last_number():
    assert extract_answer("He had 3 then bought 5 more, so 8") == "8"


def test_extract_failure():
    assert extract_answer("no numbers here") is None
    assert extract_answer("") is None
    assert extract_answer(None) is None


def test_parse_gold():
    assert parse_gold("Reasoning ...\n#### 72") == "72"
    assert parse_gold("x\n#### 1,000") == "1000"


def test_is_correct():
    assert is_correct("18", "18")
    assert is_correct("18.0", "18")
    assert is_correct("1000", "1000")
    assert not is_correct("18", "19")
    assert not is_correct(None, "18")


def test_majority_vote():
    assert majority_vote(["7", "7", "8"]) == "7"
    assert majority_vote([None, "5", None]) == "5"
    assert majority_vote([None, None]) is None
    # tie between 7 and 8: earliest-appearing wins
    assert majority_vote(["8", "7", "8", "7"]) == "8"
    assert majority_vote(["7", "8", "7", "8"]) == "7"


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print(f"  PASS  {fn.__name__}")
    print(f"\nAll {len(fns)} tests passed.")
