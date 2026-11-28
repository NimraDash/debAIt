"""Central configuration for DebAIt.

Everything that must stay identical across conditions (seed, temperature,
model names) lives here so it can't drift between runs. Freezing these is
what lets you claim the comparison is fair.
"""

# Fixed sample seed. Record this in the report; never change it once the
# 200-question set has been built, or the test set is no longer frozen.
SEED = 20261118

# All conditions run at the SAME temperature (proposal 4.2). Self-consistency
# needs temperature > 0 to produce diverse samples, and Single CoT is then just
# one sample at the same temperature, which keeps the comparison honest.
TEMPERATURE = 0.7

# Max tokens per completion. GSM8K chain-of-thought fits comfortably in ~512;
# 1024 leaves headroom. Counts toward your per-minute token budget.
MAX_TOKENS = 1024

# Default models. Phase 1 uses Groq only; Gemini is wired up for Phase 2.
# A SMALL Groq model is chosen on purpose so the ~14,400 req/day ceiling
# applies rather than the ~1-2k/day ceiling on 70B-class models.
DEFAULT_GROQ_MODEL = "openai/gpt-oss-20b"
DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"

# Condition name -> number of samples. single == self-consistency with k=1.
# (Used by the Phase-1 runner; the full experiment runner uses CONDITION_SPECS.)
CONDITIONS = {
    "single": 1,  # Single chain-of-thought
    "sc3": 3,     # Self-consistency, k=3
    "sc6": 6,     # Self-consistency, k=6 (the budget-matched baseline)
}

# --- Debate + judge settings (full experiment) -----------------------------

N_DEBATE_AGENTS = 3     # 3 agents x 2 rounds ~= 6 Groq calls, matches sc6
N_DEBATE_ROUNDS = 2

# Debaters run on Groq. Homogeneous = the same model in every seat;
# heterogeneous = distinct Groq models (the judge stays on Gemini either way).
# VERIFY these names at https://console.groq.com/docs/models before a run.
DEBATE_MODELS_HOMO = [DEFAULT_GROQ_MODEL] * N_DEBATE_AGENTS
DEBATE_MODELS_HETERO = [
    "openai/gpt-oss-20b",
    "openai/gpt-oss-120b",
    "qwen/qwen3.8-27b",
][:N_DEBATE_AGENTS]

# The judge is a SEPARATE model on Gemini, so the model that decides the final
# answer never also argued for one side. Held constant across every
# judge-aggregated condition, so "judge vs vote" is a clean comparison.
JUDGE_PROVIDER = "gemini"
JUDGE_MODEL = DEFAULT_GEMINI_MODEL
JUDGE_TEMPERATURE = 0.0   # judge is deterministic

# The full factorial of conditions. kind x aggregation is the design:
#   kind  = how the ~6 Groq calls are spent (independent samples vs debate)
#   agg   = how the candidate answers become one answer (vote vs Gemini judge)
# Keeping the judge as a controlled factor is what stops the comparison
# becoming unfair (see PROJECT.md, "Threats to validity").
CONDITION_SPECS = {
    "single":              {"kind": "sample", "k": 1, "agg": "vote"},
    "sc3":                 {"kind": "sample", "k": 3, "agg": "vote"},
    "sc6":                 {"kind": "sample", "k": 6, "agg": "vote"},
    "sc6_judge":           {"kind": "sample", "k": 6, "agg": "judge"},
    "debate_vote":         {"kind": "debate", "models": "homo",   "agg": "vote"},
    "debate_judge":        {"kind": "debate", "models": "homo",   "agg": "judge"},
    "debate_hetero_judge": {"kind": "debate", "models": "hetero", "agg": "judge"},
}
