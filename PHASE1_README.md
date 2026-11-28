# DebAIt — Phase 1 (core infra + baselines)

Implements the Single CoT and self-consistency (k=3, k=6) conditions with a
unified provider layer, reliable answer extraction, exact-match grading, and
append-only checkpointed logging that resumes after an interruption.

## Layout

```
src/
  config.py        seed, temperature, model names, condition sizes  (freeze these)
  providers.py     call_model(): Groq / Gemini via OpenAI-compatible endpoints,
                   retry+backoff, plus an offline 'mock' provider
  extract.py       answer extraction, gold parsing, grading, majority vote
  conditions.py    run_condition(): single CoT == self-consistency with k=1
  prepare_data.py  build the frozen 200-question GSM8K sample (run once)
  run_phase1.py    orchestrator: logging, resume, summary
tests/
  test_extract.py  offline unit tests for the pure logic
data/
  smoke10.jsonl    10 tiny problems for the offline pipeline check
logs/              append-only JSONL, one line per (question, condition)
```

## 0. Install

```bash
pip install -r requirements.txt
cp .env.example .env     # then paste your GROQ_API_KEY and GEMINI_API_KEY
```

## 1. Prove the logic offline (no keys, no network)

```bash
python tests/test_extract.py
python src/run_phase1.py --provider mock --data data/smoke10.jsonl \
    --conditions single,sc3,sc6 --out logs/phase1_mock.jsonl
```

The mock is ~70% correct per sample, so you should see `sc6` accuracy land
noticeably above `single` — that's self-consistency working, and it confirms
the whole pipeline (calling, extracting, voting, logging, summarising) runs.
Run the second command again: it should report everything already logged and
do nothing — that's the resume path.

## 2. Build the frozen test set (run once, then commit it)

```bash
python src/prepare_data.py --n 200 --out data/gsm8k_200.jsonl
git add data/gsm8k_200.jsonl && git commit -m "Freeze 200-question GSM8K sample"
```

## 3. Real smoke test (10 questions on Groq)

```bash
python src/run_phase1.py --provider groq --data data/gsm8k_200.jsonl \
    --limit 10 --conditions single,sc3,sc6 --out logs/phase1.jsonl
```

Check that predictions look sane and `extract_fail` is 0 (or close) before
spending quota on the full run.

## 4. Full Phase 1 run

```bash
python src/run_phase1.py --provider groq --data data/gsm8k_200.jsonl \
    --conditions single,sc3,sc6 --out logs/phase1.jsonl
```

~2,000 Groq calls (200 × (1+3+6)). Well inside the small-model daily ceiling.
If it drops, just run the same command again — it resumes from the log.

## Notes

- **All conditions run at the same temperature** (`config.TEMPERATURE = 0.7`).
  Single CoT is one sample at that temperature; self-consistency is k samples
  voted. Same temperature everywhere keeps the comparison fair.
- **Every sample's raw text and token counts are logged**, so Phase 4 analysis
  and the Phase 5 bandit replay need zero new API calls.
- **Phase 1 uses Groq only.** Your Gemini key is already wired into
  `providers.py` for the heterogeneous-debate condition in Phase 2.
- Default Groq model is `llama-3.1-8b-instant` (small on purpose, for the high
  daily request ceiling). Change it with `--model` or in `config.py`.
