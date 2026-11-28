"""Build the frozen 200-question GSM8K sample.

Run ONCE, then commit data/gsm8k_200.jsonl so the test set is fixed before any
model touches it. Re-running reproduces the identical sample because the seed
is fixed in config.py.

    python src/prepare_data.py --n 200 --out data/gsm8k_200.jsonl
"""
import argparse
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(__file__))
from config import SEED                         # noqa: E402
from extract import parse_gold                  # noqa: E402


URL = ("https://raw.githubusercontent.com/openai/grade-school-math/"
       "master/grade_school_math/data/test.jsonl")


def load_gsm8k_test():
    """Download the GSM8K test split as plain JSONL (no pyarrow/datasets needed,
    so it works on locked-down PCs). Falls back to `datasets` if the download
    fails."""
    try:
        import urllib.request
        with urllib.request.urlopen(URL, timeout=60) as r:
            text = r.read().decode("utf-8")
        rows = [json.loads(line) for line in text.splitlines() if line.strip()]
        if len(rows) < 1000:
            raise ValueError(f"unexpected row count {len(rows)}")
        return rows
    except Exception as e:                       # noqa: BLE001
        print(f"Direct download failed ({e}); trying `datasets`...")
        from datasets import load_dataset
        return list(load_dataset("gsm8k", "main", split="test"))


def build(n, out_path):
    ds = load_gsm8k_test()
    idx = list(range(len(ds)))
    random.Random(SEED).shuffle(idx)
    idx = idx[:n]

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w") as f:
        for i, j in enumerate(idx):
            row = ds[j]
            f.write(json.dumps({
                "id": f"gsm8k_{i:04d}",
                "source_index": j,
                "question": row["question"],
                "gold": parse_gold(row["answer"]),
            }) + "\n")
    print(f"Wrote {len(idx)} questions to {out_path} (seed={SEED}).")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--out", default="data/gsm8k_200.jsonl")
    a = ap.parse_args()
    build(a.n, a.out)
