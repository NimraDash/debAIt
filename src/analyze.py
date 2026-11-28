"""Analysis for DebAIt. Reads the experiment log, writes result tables.

All of this is computed offline from the log -- no API calls. Produces:
  - results/metrics.csv       per-condition accuracy (Wilson 95% CI), cost,
                              accuracy per 1k tokens
  - results/pairwise.csv      paired McNemar tests between key conditions
  - results/flip_matrix.csv   per debate condition: wrong<->right transitions
                              from round 0 to final, and the conformity rate

Stats notes
-----------
* Conditions are evaluated on the SAME questions, so comparisons are PAIRED.
  The correct significance test for paired binary outcomes is McNemar's, not
  two independent-sample proportions -- that pairing is a point worth making
  in the report.
* Wilson score interval is used for per-condition accuracy (well-behaved at
  small n and near 0/1, unlike the normal approximation).
* McNemar uses the continuity-corrected chi-square (df=1); for a small number
  of discordant pairs (b+c < 25) prefer the exact binomial -- flagged in the
  output.
"""
import argparse
import csv
import json
import math
import os
from collections import defaultdict

import sys
sys.path.insert(0, os.path.dirname(__file__))
from extract import is_correct   # noqa: E402

Z = 1.959963984540054  # 97.5th percentile of the standard normal


def wilson(k, n, z=Z):
    if n == 0:
        return (0.0, 0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = (z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / d
    return p, max(0.0, centre - half), min(1.0, centre + half)


def mcnemar(a_correct, b_correct):
    """Paired test. Inputs: dicts id->bool for conditions A and B.
    Returns (b, c, statistic, p_value, note) where b = A right & B wrong,
    c = A wrong & B right."""
    ids = set(a_correct) & set(b_correct)
    b = sum(1 for i in ids if a_correct[i] and not b_correct[i])
    c = sum(1 for i in ids if not a_correct[i] and b_correct[i])
    disc = b + c
    if disc == 0:
        return b, c, 0.0, 1.0, "no discordant pairs"
    stat = (abs(b - c) - 1) ** 2 / disc            # continuity-corrected
    p = math.erfc(math.sqrt(stat / 2))             # chi-square df=1 survival
    note = "exact binomial recommended (b+c<25)" if disc < 25 else ""
    return b, c, stat, p, note


def load(log_path):
    with open(log_path) as f:
        return [json.loads(line) for line in f if line.strip()]


def metrics(rows):
    by = defaultdict(list)
    for r in rows:
        by[r["condition"]].append(r)
    out = []
    for cond, rs in by.items():
        n = len(rs)
        k = sum(r["correct"] for r in rs)
        p, lo, hi = wilson(k, n)
        groq_calls = sum(r["groq_calls"] for r in rs)
        gem_calls = sum(r.get("gemini_calls", 0) for r in rs)
        toks = sum(r["total_tokens"] for r in rs)
        fails = sum(r.get("extraction_failures", 0) for r in rs)
        out.append({
            "condition": cond, "n": n, "accuracy": round(p, 4),
            "ci_low": round(lo, 4), "ci_high": round(hi, 4),
            "groq_calls": groq_calls, "gemini_calls": gem_calls,
            "total_tokens": toks,
            "acc_per_1k_tokens": round(1000 * p / (toks / n), 4) if toks else 0,
            "extract_failures": fails,
        })
    out.sort(key=lambda d: d["accuracy"])
    return out


# Pairwise comparisons that answer the project's research questions.
PAIRS = [
    ("sc6", "debate_vote"),          # does debate beat matched sampling?
    ("sc6", "sc6_judge"),            # does a judge beat voting on samples?
    ("debate_vote", "debate_judge"),  # does a judge beat voting on a debate?
    ("sc6", "debate_judge"),         # full stack vs the fair baseline
    ("debate_judge", "debate_hetero_judge"),  # does debater heterogeneity help?
]


def pairwise(rows):
    correct = defaultdict(dict)
    for r in rows:
        correct[r["condition"]][r["id"]] = bool(r["correct"])
    out = []
    for a, b in PAIRS:
        if a in correct and b in correct:
            bb, cc, stat, p, note = mcnemar(correct[a], correct[b])
            out.append({"A": a, "B": b, "A_right_B_wrong": bb,
                        "A_wrong_B_right": cc, "mcnemar_chi2": round(stat, 3),
                        "p_value": round(p, 4), "note": note})
    return out


def flip_and_conformity(rows):
    """For each debate condition: round-0 -> final transitions per agent, graded,
    plus the conformity rate (abandoned an initially-correct answer under
    disagreement)."""
    out = []
    by = defaultdict(list)
    for r in rows:
        if r.get("kind") == "debate" and "rounds" in r:
            by[r["condition"]].append(r)
    for cond, rs in by.items():
        wr = rw = rr = ww = 0
        conf_num = conf_den = 0
        for r in rs:
            gold = r["gold"]
            rounds = r["rounds"]
            r0, rf = rounds[0], rounds[-1]
            r0_answers = [s["answer"] for s in r0]
            for i in range(len(r0)):
                a0 = is_correct(r0[i]["answer"], gold)
                af = is_correct(rf[i]["answer"], gold)
                if a0 and af:
                    rr += 1
                elif a0 and not af:
                    rw += 1
                elif not a0 and af:
                    wr += 1
                else:
                    ww += 1
                # conformity: agent correct at r0, >=1 other agent disagreed
                others = [r0_answers[j] for j in range(len(r0)) if j != i]
                disagreement = any(o != r0[i]["answer"] for o in others)
                if a0 and disagreement:
                    conf_den += 1
                    if not af:               # abandoned the correct answer
                        conf_num += 1
        out.append({
            "condition": cond,
            "wrong_to_right": wr, "right_to_wrong": rw,
            "right_to_right": rr, "wrong_to_wrong": ww,
            "net_flip_gain": wr - rw,
            "conformity_denominator": conf_den,
            "conformity_abandoned": conf_num,
            "conformity_rate": round(conf_num / conf_den, 4) if conf_den else 0,
        })
    return out


def write_csv(path, rows):
    if not rows:
        return
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", default="logs/experiment.jsonl")
    ap.add_argument("--outdir", default="results")
    a = ap.parse_args()
    rows = load(a.log)

    m = metrics(rows)
    pw = pairwise(rows)
    fc = flip_and_conformity(rows)
    write_csv(os.path.join(a.outdir, "metrics.csv"), m)
    write_csv(os.path.join(a.outdir, "pairwise.csv"), pw)
    write_csv(os.path.join(a.outdir, "flip_matrix.csv"), fc)

    print("=== Accuracy & cost (sorted by accuracy) ===")
    print(f"  {'condition':<20} {'n':>4} {'acc':>7} {'95% CI':>16} "
          f"{'groq':>6} {'gem':>5} {'tokens':>9} {'acc/1k':>8}")
    for d in m:
        print(f"  {d['condition']:<20} {d['n']:>4} {d['accuracy']:>7.3f} "
              f"[{d['ci_low']:>5.3f},{d['ci_high']:>5.3f}] "
              f"{d['groq_calls']:>6} {d['gemini_calls']:>5} "
              f"{d['total_tokens']:>9} {d['acc_per_1k_tokens']:>8.3f}")

    print("\n=== Paired McNemar tests ===")
    for d in pw:
        sig = "*" if d["p_value"] < 0.05 else " "
        print(f"  {d['A']:<14} vs {d['B']:<18} "
              f"b={d['A_right_B_wrong']:>3} c={d['A_wrong_B_right']:>3} "
              f"chi2={d['mcnemar_chi2']:>6} p={d['p_value']:.4f} {sig} {d['note']}")

    if fc:
        print("\n=== Debate flip matrix & conformity ===")
        for d in fc:
            print(f"  {d['condition']:<20} W->R={d['wrong_to_right']:>3} "
                  f"R->W={d['right_to_wrong']:>3} net={d['net_flip_gain']:>+3} "
                  f"conformity={d['conformity_rate']:.3f} "
                  f"(n={d['conformity_denominator']})")
    print(f"\nWrote metrics.csv, pairwise.csv, flip_matrix.csv to {a.outdir}/")


if __name__ == "__main__":
    main()
