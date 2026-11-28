# DebAIt — Project Design

**An evaluation of multi-agent LLM debate against compute-matched baselines, with aggregation (majority vote vs. LLM judge) as a controlled factor and a learned per-question routing policy.**

Nimra and Harikrishnan R · MSc Artificial Intelligence · Emerging Topics in AI

---

## 1. Motivation

Multi-agent debate (MAD) is widely reported to improve LLM reasoning: several
model instances answer a question, critique each other over rounds, and
converge. The original result showed large gains over a single model call.

The problem is the comparison. A 3-agent, 2-round debate costs roughly six
model calls; it was compared against **one**. That confounds two effects —
agents *critiquing* each other, and simply *sampling the model more times*. A
single-agent method already spends the same budget: **self-consistency**
(sample k times, take the majority). Several replications find that, at a
matched budget, debate does **not** reliably beat self-consistency, and that
majority voting accounts for most of the apparent gain.

DebAIt runs that comparison fairly, and extends it with a second question the
example prototype raised: if a separate **LLM judge** decides the final answer
instead of a majority vote, does *that* help — and for which strategy?

## 2. Research questions

- **RQ1.** Does multi-agent debate outperform compute-matched self-consistency
  at equal call budget?
- **RQ2.** Does an independent LLM judge aggregate a set of candidate answers
  better than a majority vote — on independent samples, and on a debate?
- **RQ3.** Does *debater heterogeneity* (different base models in the seats)
  change the outcome?
- **RQ4.** Can a lightweight **learned policy** pick the best strategy per
  question and beat any single fixed strategy at equal cost? *(Phase 5;
  trained offline from the logs, no extra API calls.)*

## 3. Experimental design

A factorial over two axes, both holding compute roughly constant:

| | **Aggregation: majority vote** | **Aggregation: Gemini judge** |
|---|---|---|
| **Independent samples (self-consistency, k=6)** | `sc6` *(the fair baseline)* | `sc6_judge` |
| **Debate (3 agents × 2 rounds)** | `debate_vote` *(classic MAD)* | `debate_judge` |

Plus `single` (1 call) and `sc3` as reference floors, and
`debate_hetero_judge` (distinct Groq models in the debate seats) for RQ3.

Each cell answers a specific question by differencing:

- `sc6` → `debate_vote`: **does debating help?** (RQ1 — strategy, aggregation fixed)
- `sc6` → `sc6_judge`: **does a judge beat voting on independent samples?** (RQ2)
- `debate_vote` → `debate_judge`: **does a judge beat voting on a debate?** (RQ2)
- `debate_judge` → `debate_hetero_judge`: **does heterogeneity help?** (RQ3)

### Infrastructure split

- **Debaters / samplers: Groq** — fast, cheap open models, so running several
  agents over several rounds stays inside the free tier.
- **Judge: Gemini** — a *separate* model family, so the model that decides the
  final answer never also argued for one of the sides.

## 4. Threats to validity (why the design is shaped this way)

The whole project exists to avoid an unfair comparison, so introducing a
Gemini judge creates an obvious trap that must be managed, not ignored:

1. **The judge as a smuggled upgrade.** If *only* the debate condition were
   judged by Gemini, any gain would confound (a) more compute, (b) debate
   structure, and (c) a stronger/different aggregator. We therefore treat the
   judge as a **controlled factor**: it is applied to *both* `sc6` and the
   debate (`sc6_judge`, `debate_judge`), using the **same judge model**, so
   "judge vs vote" is isolated and "debate vs sampling" stays clean.
2. **Compute matching.** All core conditions spend ~6 Groq calls. The judge
   adds exactly one Gemini call wherever it is used; Groq and Gemini calls and
   tokens are logged **separately** so that extra cost is always visible and
   never hidden inside a single "tokens" number.
3. **Judge blindness.** The judge never receives the gold answer. (In code the
   `gold` argument only reaches the offline mock; real providers ignore it.)
4. **Paired evaluation.** Every condition is run on the *same* frozen question
   set, so comparisons are **paired**. The report uses **McNemar's test** for
   paired binary outcomes rather than treating the conditions as independent
   samples — the statistically correct choice, and a point to make explicitly.
5. **Frozen test set.** The 200-question GSM8K sample is drawn with a fixed
   seed and committed *before* any model is run, so the evaluation cannot drift
   toward what a model turns out to be good at.
6. **Base-model dependence.** Results of this kind depend on debater strength;
   the exact model names are recorded in every log record.

## 5. Metrics

- **Accuracy** per condition with **Wilson 95% confidence intervals**.
- **Cost**: Groq calls, Gemini calls, and total tokens, logged separately.
- **Accuracy per 1,000 tokens** — the figure that decides whether a condition
  is worth its cost.
- **Paired McNemar tests** between the condition pairs above.
- **Flip matrix** (debate): per agent, round-0 → final transition graded as
  wrong→right / right→wrong / right→right / wrong→wrong, and the **net flip
  gain**. If debate helps and harms in equal measure, aggregate accuracy hides
  it; the flip matrix does not.
- **Conformity rate** (debate): how often an agent that was correct at round 0,
  but faced disagreement, abandoned its correct answer. This is the mechanism
  that would explain a null or negative debate result.

## 6. Pipeline

```
prepare_data.py   ->  freeze 200-question GSM8K sample (once, committed)
run_experiment.py ->  run the factorial; append-only JSONL log, resumable
analyze.py        ->  metrics.csv, pairwise.csv, flip_matrix.csv  (offline)
bandit.py (P5)    ->  learned router, trained by offline replay of the logs
```

Everything after `run_experiment.py` is offline: the logs hold every sample,
every round, and every judge verdict with token counts, so the analysis and
the Phase-5 router need **zero** additional API calls.

## 7. Module map

| File | Role |
|---|---|
| `src/config.py` | seed, temperature, models, debate size, the condition factorial |
| `src/providers.py` | `call_model()` — Groq + Gemini via OpenAI-compatible endpoints, retry/backoff; offline `mock` |
| `src/extract.py` | answer extraction (`####`, `Final answer:`, `VERDICT:`, fallbacks), grading, majority vote |
| `src/conditions.py` | independent-sample collection (single / self-consistency) |
| `src/debate.py` | the MAD protocol; logs every agent's answer every round |
| `src/judge.py` | the two aggregators: `vote` and the Gemini `judge` |
| `src/run_experiment.py` | unified runner over the factorial; split cost accounting; resume |
| `src/analyze.py` | Wilson CIs, McNemar, flip matrix, conformity |
| `tests/` | offline unit + pipeline tests (no network) |

## 8. Expected outcomes

The project is designed so that **every outcome is reportable**. If debate
beats matched self-consistency, that contradicts several recent results and is
worth reporting with the McNemar test behind it. If it does not, the project
reproduces an important negative result on a public benchmark and *explains*
it through the flip matrix and conformity rate. The judge axis is informative
either way: a judge that beats voting is a cheap, reusable improvement; a judge
that does not is evidence that aggregation is not where the value is. No
conclusion depends on the result landing a particular way.
