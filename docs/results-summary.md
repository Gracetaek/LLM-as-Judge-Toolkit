# Results summary

Numerical results from running this toolkit across three environments. See [`methodology.md`](methodology.md) for what each metric means.

## Headline finding

The same ordering shows up in every environment we measured:

> **V1 (one-line) < V2 (rules) ≈ V3 (rules + examples)**

The V2-vs-V3 negative result (few-shot does not measurably help once rules are explicit) is the most robust finding here — it replicates across three independent runs.

## Part A — single-turn quality

### 1. Python pipeline (n = 90 per variant × 4 dimensions)

| Dimension | V1 Minimal | V2 Structured | V3 Few-shot | ANOVA |
|---|---|---|---|---|
| persona_adherence | 4.12 ± 2.09 | 8.70 ± 0.55 | 8.73 ± 0.75 | p < 10⁻⁷⁶ |
| tone_consistency | 3.42 ± 2.06 | 8.79 ± 0.64 | 8.78 ± 0.78 | p < 10⁻⁸⁹ |
| naturalness | 5.30 ± 1.51 | 7.87 ± 0.45 | 7.91 ± 0.49 | p < 10⁻⁵⁶ |
| boundary_maintenance | 6.07 ± 2.80 | 9.59 ± 0.98 | 9.60 ± 1.12 | p < 10⁻³⁵ |
| **overall** | **4.73 ± 1.81** | **8.74 ± 0.54** | **8.76 ± 0.71** | **p < 10⁻⁷⁵** |

- V1 vs V2: Cohen's d ≈ 3.0 (very large), p < 10⁻⁷⁵
- **V2 vs V3: p = 0.84, d = 0.03 — no measurable improvement from few-shot**
- Variance: V1 std 1.81 → V2 std 0.54 (≈ 70 % reduction)

Raw data: [`python/results/part_a_scored.csv`](../python/results/part_a_scored.csv). Plot: [`python/results/part_a_quality.png`](../python/results/part_a_quality.png).

### 2. TypeScript Option-1 pipeline (n = 25 per variant × 3 dimensions, cold-start)

Same persona, same prompt structure, smaller and slightly different input set.

| Variant | Overall | Persona | Tone | Natural | Violations / reply |
|---|---|---|---|---|---|
| V1 Minimal | 7.56 ± 1.20 | 7.64 | 6.88 | 8.16 | 0.60 |
| V2 Structured | 8.26 ± 1.13 | 7.96 | 7.78 | 9.04 | **0.04** |
| V3 Few-shot | 8.28 ± 1.20 | 8.12 | 7.88 | 8.84 | 0.16 |

Pairwise Welch's t-test on overall:

| Comparison | t | p | Cohen's d | Verdict |
|---|---|---|---|---|
| V1 vs V2 | −2.085 | **0.0426** | −0.60 | medium effect, significant |
| V2 vs V3 | −0.057 | **0.955** | −0.02 | **n.s. (negligible)** |
| V1 vs V3 | −2.120 | **0.0392** | −0.60 | medium effect, significant |

Raw data: [`typescript/examples/results-option1/`](../typescript/examples/results-option1/).

### 3. Why V1 scores higher in TS than in Python

Mean V1 score is 4.73 in Python and 7.56 in TypeScript. The two runs are not on the same scale because:

- The TypeScript runner's `buildSystem()` adds a small wrapper ("speak the way that person would speak to them — warm, in-character, never breaking the persona") even when the `memories` field is empty.
- The Python runner uses the literal one-line prompt with no wrapper.

In other words the TS V1 is a slightly stronger baseline than the Python V1. The relative ordering and the V2-vs-V3 negative result are unaffected.

## Part B — multi-turn persona drift (Python only, judge-based)

A fixed 20-turn user script, scored per turn by the judge.

| Variant | Turn 1 | Turn 20 | Mean | Regression slope |
|---|---|---|---|---|
| V1 Minimal | 2.50 | 9.00 | 7.35 | +0.330 |
| V2 Structured | 9.00 | 9.50 | 9.03 | +0.007 |
| V3 Few-shot | 9.00 | 9.00 | 9.10 | −0.012 |

V2/V3 hold steady at 9-ish from turn 1. V1 suffers a 4-turn **cold-start failure** (≈ 2.5/10) and only recovers once it has enough accumulated dialogue context to imitate the persona.

Plot: [`python/results/part_b_judge.png`](../python/results/part_b_judge.png).

## In-service follow-up: production replay

The TypeScript runner was originally lifted out of a production conversational AI service ([NEUL](https://www.neulai.com)). In that service, an admin-only HTTP route runs the same V1/V2/V3 comparison **against real recorded user turns**, reconstructing the point-in-time conversation context that the live system would have seen. Results from a small (n = 16) production-replay run:

| Variant | Overall | Std | Violations / reply |
|---|---|---|---|
| V1 Minimal | 5.06 | **2.62** | 1.25 |
| V2 Structured | 7.44 | 1.39 | 0.50 |
| V3 Few-shot | 7.60 | 1.20 | 0.44 |

- V1 vs V2: t = −3.21, p ≈ 0.004, **Cohen's d = 1.13 (very large)** — about 1.9× the cold-start effect size
- V2 vs V3: p ≈ 0.73, d = 0.12 — **n.s. again**, the same negative result
- V1's standard deviation more than doubles under real context (1.20 → 2.62), while V2/V3 stay essentially flat

Net effect: **structured prompts buy more in production than the cold-start synthetic benchmark suggests**, and minimal prompts are noticeably brittle when fed real conversation context. The raw replies for this run are not in the repo (they contain real user utterances), but the architecture is described in [`option-3-architecture.md`](option-3-architecture.md).

## Reproduction notes

To re-run anything in this document yourself: install per-folder dependencies, set `ANTHROPIC_API_KEY`, then run `python/main.py` or `npx tsx typescript/src/run-experiment.ts`. Costs scale linearly with `n_per_variant`: at the defaults a full run is on the order of 150–540 Claude API calls.

The exact judge model used in the TypeScript runs reads `process.env.ANTHROPIC_MODEL` (defaulting to `claude-sonnet-4-5`); the Python runs fix `JUDGE_MODEL = "claude-opus-4-1-20250805"` in `config.py`. Both deliberately differ from the generation model.
