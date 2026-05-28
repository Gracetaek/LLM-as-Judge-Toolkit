# TypeScript implementation — Part A

Production-style runner for the LLM-as-Judge persona-evaluation experiment. Calls the Anthropic SDK directly; designed to drop into a TypeScript service.

For the high-level overview see the [top-level README](../README.md).

Part B (multi-turn drift) is not implemented here — use the [Python version](../python/) for that.

## Install

```bash
cd typescript
cp .env.example .env       # then edit .env to add your ANTHROPIC_API_KEY
npm install
```

## Run

Three stages, run in order. Each writes to `results/<RUN_ID>-*.{jsonl,json}`.

```bash
# 1. Generate replies (75 API calls = 3 variants × 25 prompts at the default n=25)
npx tsx src/run-experiment.ts

# 2. Score every reply with the LLM-as-Judge (another 75 calls)
npx tsx src/judge.ts <RUN_ID>

# 3. Aggregate per-variant stats + pairwise Welch t-tests + Cohen's d
npx tsx src/analyze.ts <RUN_ID>
```

`RUN_ID` is the ISO timestamp printed at the start of stage 1.

If any judge calls fail (network errors, etc.), re-score only those rows without redoing the rest:

```bash
npx tsx src/judge-retry.ts <RUN_ID>
```

## Files

| File | Role |
|---|---|
| `src/prompts.ts` | The three system-prompt variants (V1/V2/V3) and the 25 user prompts. Edit freely. |
| `src/run-experiment.ts` | Generation phase. Calls Claude with each variant on every prompt. Writes raw replies as JSONL. |
| `src/judge.ts` | Scoring phase. A separate Claude call with `temperature=0` and a fixed rubric. |
| `src/judge-retry.ts` | Re-runs only the rows that errored on the first judge pass. Idempotent. |
| `src/analyze.ts` | Aggregates `*-judge.jsonl` into mean ± std per variant + Welch t-test + Cohen's d. No external statistical dependencies — Welch t-test and incomplete-beta are implemented inline. |

## Customizing

To swap personas:

1. Edit `src/prompts.ts` — change `VARIANTS[].relationship` and `VARIANTS[].memories`, and replace the `USER_PROMPTS` array.
2. Edit `src/judge.ts` — update the `JUDGE_RUBRIC` constant so the scorer knows what to look for.
3. (Optional) Edit `buildSystem()` in `src/run-experiment.ts` if your service composes its system prompt differently from the default `relationship` + `memories` two-part shape.

The statistics in `analyze.ts` are persona-agnostic and need no changes.

## Cost reference

At the default `N_PER_VARIANT=25`, one full pipeline run uses **~150 API calls**:

- 75 for generation (3 variants × 25 prompts)
- 75 for judging (1 call per generated reply)

You can dial `N_PER_VARIANT` via env var. Lower it for quick iteration, raise it for tighter confidence intervals.

## Sample output

A reference run lives in [`examples/results-option1/`](examples/results-option1/) — the same data the top-level README's headline table is computed from. Inspect it to see the JSONL shape produced by each stage.
