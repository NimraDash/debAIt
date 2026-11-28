"""Answer extraction, grading, and majority vote.

GSM8K gold answers are integers. We prompt the model to end with a line
'#### <int>' (the dataset's own format), so extraction is reliable; the
regex falls back progressively if the model doesn't comply. Extraction
failures return None and are logged, never silently dropped (risk register).
"""
import re
from collections import Counter

# A number, possibly negative, with thousands commas and/or a decimal part.
_NUM = r"-?\d[\d,]*(?:\.\d+)?"


def extract_answer(text):
    """Pull the final numeric answer out of a model response. None on failure."""
    if not text:
        return None

    # 1) Judge verdict format: 'VERDICT: 42'. Highest priority — when a judge
    #    output is present this is the decided answer.
    m = re.findall(r"VERDICT\s*[:\-]?\s*(" + _NUM + r")", text, re.IGNORECASE)
    if m:
        return _normalize(m[-1])

    # 2) Our instructed CoT format: '#### 42'.
    m = re.findall(r"####\s*(" + _NUM + r")", text)
    if m:
        return _normalize(m[-1])

    # 3) Debater format: 'Final answer: 42'.
    m = re.findall(r"final\s*answer\s*[:\-]?\s*(" + _NUM + r")", text, re.IGNORECASE)
    if m:
        return _normalize(m[-1])

    # 4) Natural-language fallbacks: 'the answer is 42', 'total: 42'.
    m = re.findall(r"(?:answer|total)\b[^0-9\-]{0,15}(" + _NUM + r")", text, re.IGNORECASE)
    if m:
        return _normalize(m[-1])

    # 5) Last resort: the last number anywhere in the text.
    m = re.findall(_NUM, text)
    if m:
        return _normalize(m[-1])

    return None


def _normalize(s):
    """Canonicalise a numeric string: drop commas/trailing dot, collapse X.0 -> X."""
    if s is None:
        return None
    s = s.replace(",", "").rstrip(".")
    try:
        f = float(s)
    except ValueError:
        return None
    return str(int(f)) if f == int(f) else str(f)


def parse_gold(answer_field):
    """GSM8K gold lives after '####' in the dataset's answer field."""
    tail = answer_field.split("####")[-1]
    return _normalize(tail.strip())


def is_correct(pred, gold):
    """Exact numeric match with a tiny tolerance."""
    if pred is None or gold is None:
        return False
    try:
        return abs(float(pred) - float(gold)) < 1e-6
    except ValueError:
        return str(pred).strip() == str(gold).strip()


def majority_vote(answers):
    """Mode over non-None answers. Tie-break: earliest-appearing answer."""
    valid = [a for a in answers if a is not None]
    if not valid:
        return None
    counts = Counter(valid)
    top = max(counts.values())
    tied = {a for a, c in counts.items() if c == top}
    for a in valid:            # preserves input order -> earliest tied wins
        if a in tied:
            return a
    return None
