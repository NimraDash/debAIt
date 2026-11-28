# DebAIt

Evaluating multi-agent LLM debate against compute-matched baselines, with
aggregation (majority vote vs. an LLM judge) as a controlled factor.

- **Debaters / samplers run on Groq**; the **judge runs on Gemini** (a separate
  model family, so the decider never also argued a side).
- Read **`PROJECT.md`** for the research design, the factorial of conditions,
  the threats-to-validity argument, and the metrics. That document is the spine
  of the report.

## Quick start

```bash
pip install -r requirements.txt
cp .env.example .env            # paste GROQ_API_KEY and GEMINI_API_KEY

# 1. Prove the whole pipeline offline — no keys, no network:
python tests/test_extract.py
python tests/test_pipeline.py
python src/run_experiment.py --provider mock --data data/smoke10.jsonl \
    --out logs/experiment_mock.jsonl
python src/analyze.py --log logs/experiment_mock.jsonl

# 2. Freeze the test set (once), then commit it:
python src/prepare_data.py --n 200 --out data/gsm8k_200.jsonl

# 3. Real smoke test — 5 questions, all conditions:
python src/run_experiment.py --data data/gsm8k_200.jsonl --limit 5 \
    --out logs/experiment.jsonl
python src/analyze.py --log logs/experiment.jsonl

# 4. Full run (resumes if interrupted — just re-run the same command):
python src/run_experiment.py --data data/gsm8k_200.jsonl \
    --out logs/experiment.jsonl
python src/analyze.py --log logs/experiment.jsonl
```

## Conditions (set with `--conditions`, default = all)

| name | strategy | aggregation | ~Groq calls | Gemini calls |
|---|---|---|---|---|
| `single` | 1 sample | — | 1 | 0 |
| `sc3` | self-consistency k=3 | vote | 3 | 0 |
| `sc6` | self-consistency k=6 | vote | 6 | 0 |
| `sc6_judge` | self-consistency k=6 | **judge** | 6 | 1 |
| `debate_vote` | 3 agents × 2 rounds | vote | 9 | 0 |
| `debate_judge` | 3 agents × 2 rounds | **judge** | 9 | 1 |
| `debate_hetero_judge` | 3 *different* Groq models | **judge** | 9 | 1 |

(Debate is 3 rounds of calls total — round 0 plus 2 revision rounds — hence 9.)

## Switching models

All in `src/config.py`:

- `DEFAULT_GROQ_MODEL` — the sampler / homogeneous-debate model.
- `DEBATE_MODELS_HETERO` — the distinct Groq models for `debate_hetero_judge`.
- `JUDGE_MODEL` — the Gemini judge.
- `N_DEBATE_AGENTS`, `N_DEBATE_ROUNDS`, `TEMPERATURE`, `SEED`.

Model names change — verify Groq names at `console.groq.com/docs/models` and
the Gemini model in Google AI Studio before a full run. Both providers are
reached through their OpenAI-compatible endpoints, so adding a third is one row
in `PROVIDER_CONFIG`.

## Cost / free-tier fit (200 questions, all conditions)

- **Groq:** ~7,600 calls total — use a *small* model (`llama-3.1-8b-instant`)
  so the high daily request ceiling applies. Spread across runs if needed; the
  logger resumes.
- **Gemini (judge only):** ~600 calls — inside the daily cap, but the
  per-minute limit binds, so let the judge-aggregated conditions pace
  themselves and don't run them all in one burst.

## Phase status

- **Phases 1–4 (baselines, debate, judge, analysis): implemented here.**
- **Phase 5 (learned router / contextual bandit):** `src/bandit.py` — trains
  offline by replaying `logs/experiment.jsonl`; no extra API calls. (Next.)

`PHASE1_README.md` documents the baseline-only runner (`run_phase1.py`), which
still works and is subsumed by `run_experiment.py`.
