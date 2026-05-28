# Python implementation — Part A + Part B

Original research implementation of the LLM-as-Judge persona-evaluation experiment. Includes both single-turn quality (Part A) and multi-turn persona drift (Part B).

For the high-level overview see the [top-level README](../README.md).

## Install

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
export ANTHROPIC_API_KEY=sk-ant-...
```

The `sentence-transformers` dependency is only required for embedding-based drift (`drift.py`). If you only need Part A and the judge-based drift (`drift_judge.py`), you can skip it.

## Run

End-to-end pipeline:

```bash
python main.py --repeats 3
```

This will:

1. **Part A** — generate `3 × 30 = 90` single-turn replies per variant (V1/V2/V3), score every reply with the judge model across 4 dimensions, run one-way ANOVA + pairwise Welch t-tests + Cohen's d.
2. **Part B** — replay a fixed 20-turn user script under each variant, score each turn, and analyze drift over time.

Individual stages can also be run directly: `generate.py`, `judge.py`, `drift_judge.py`, `analyze.py`, `make_figs.py`.

## Files

| File | Role |
|---|---|
| `config.py` | Persona definition, the three system-prompt variants, the 30 single-turn inputs, the 20-turn drift script. **All controlled variables live here.** |
| `generate.py` | Calls Claude to produce assistant replies (single-turn and multi-turn). |
| `judge.py` | LLM-as-Judge scorer for Part A. Uses a separate Claude model for self-bias reduction; `temperature=0` for determinism. |
| `drift.py` | Embedding-based drift metric (cosine similarity to a persona-anchor centroid). Kept for reference — see Methodology Note below. |
| `drift_judge.py` | Judge-based per-turn drift scoring. **This is the metric used in the published results.** |
| `analyze.py` | ANOVA, pairwise Welch t-test, Cohen's d, 95% CI, plotting. |
| `make_figs.py` | Standalone figure regeneration from existing CSVs (no API calls). |
| `main.py` | Orchestrates the full Part A + Part B pipeline. |
| `requirements.txt` | Python deps. |
| `results/` | Reference outputs (CSV + PNG + JSON) from one full pipeline run. |

## Methodology note — why two drift implementations

The first drift metric tried (`drift.py`, embedding similarity to a persona-anchor centroid) had a topic confound: when the conversation drifted onto topics that happened to share vocabulary with the anchor sentences, similarity rose for reasons unrelated to persona fidelity. The judge-based per-turn metric (`drift_judge.py`) does not have that confound and is what the published results use.

The embedding implementation is kept in the repo as a worked example of *how to diagnose and replace an unreliable LLM-eval metric*, which is itself a useful pattern.

## Outputs

Everything lands in `results/`:

| File | What |
|---|---|
| `part_a_scored.csv` | every (variant, input, repeat) reply + per-dimension judge scores |
| `part_a_quality.png` | per-dimension bar chart with 95% confidence intervals |
| `part_b_judge_scored.csv` | per-turn judge scores under each variant |
| `part_b_judge.png` | per-turn line chart, all three variants |
| `part_b_judge_summary.json` | regression slopes + per-variant means |
| `summary.json` | Part A statistics (ANOVA, pairwise t-tests, Cohen's d) |

## Reproducibility

- All raw responses + scores are persisted as CSV — re-analysis never requires re-calling the API.
- `judge.py` uses `temperature=0` (deterministic).
- Generation model and judge model are different (see `GEN_MODEL` / `JUDGE_MODEL` in `config.py`) to reduce self-bias.
- All controlled variables (persona, prompts, inputs, scripts, scoring rubric) live in `config.py` and `judge.py` and are version-controlled with the code.
