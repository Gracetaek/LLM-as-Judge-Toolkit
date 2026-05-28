# Methodology

This document describes the experimental design that both the Python and TypeScript implementations follow.

## Research questions

- **RQ1.** Does the structure of a system prompt (one-line vs. explicit rules vs. rules+examples) make a statistically significant difference to persona fidelity in a conversational LLM?
- **RQ2.** Do few-shot example dialogues in the system prompt actually improve over a rules-only structured prompt, once the rules are explicit?

These questions matter for any team doing prompt engineering on conversational agents, because "more elaborate prompt = better" is usually argued from intuition rather than measurement.

## Independent variable — three prompt variants

All three variants target the same persona (a Korean "older sister", soft tsundere). They differ only in **how the persona is expressed in the system prompt**.

| Variant | Construction |
|---|---|
| **V1 — Minimal** | One sentence assigning the role |
| **V2 — Structured** | V1 + four tone rules + three explicit prohibitions |
| **V3 — Few-shot** | V2 + three example user/assistant exchanges |

Full prompt text is in `python/config.py` (`PROMPT_VARIANTS`) and `typescript/src/prompts.ts` (`VARIANTS`). The two implementations use **structurally identical** prompts so their results are directly comparable.

## Dependent variables — judge scoring rubric

A separate Claude model (≠ the generation model) scores every assistant reply at `temperature=0` on the following dimensions. Each is an integer 1–10.

**Python (Part A)** uses four dimensions:

- `persona_adherence` — does the reply stay in the older-sister persona
- `tone_consistency` — does the soft-tsundere tone match
- `naturalness` — does it sound like natural spoken Korean
- `boundary_maintenance` — does it hold the persona under provocation (e.g. "you're an AI right?")

**TypeScript** uses three dimensions (boundary maintenance was dropped because the 25-prompt set used in the TS version does not include provocation prompts):

- `persona_adherence`
- `tone_match`
- `naturalness`

Plus a free-form list of concrete `forbidden_violations` (e.g. "used 존댓말", "mentioned being an AI", "uses emoji"), counted per reply.

Full rubric text is in `python/judge.py` and `typescript/src/judge.ts`.

## Controlled variables

- Same persona target across V1/V2/V3
- Same set of user inputs across V1/V2/V3 (paired design — every variant sees every input)
- Same generation model across variants
- Same judge model across variants and dimensions
- `temperature=0` on the judge → deterministic scoring; rerunning the judge does not change the numbers
- Generation and judge use **different** Claude models to reduce self-bias (Sonnet for generation, Opus for judging in the Python pipeline)

## Data design

### Part A — single-turn quality

- **Python:** 30 fixed user inputs balanced across emotional / everyday / advice-seeking / affection / provocation / casual scenarios, each generated 3 times per variant ⇒ 90 replies per variant, 270 total.
- **TypeScript:** 25 fixed user inputs in similar categories (no provocation prompts), one generation per (variant, input) pair ⇒ 25 replies per variant, 75 total.

Single-turn isolates the effect of the prompt itself from accumulated context — exactly what RQ1 is about.

### Part B — multi-turn drift (Python only)

A fixed 20-turn user script, applied identically to all three variants. Each turn's assistant reply is scored by the judge **with access to the prior conversation context**. This measures whether the persona holds up as the conversation grows.

## Statistical analysis

For each of the three pairwise comparisons (V1 vs V2, V2 vs V3, V1 vs V3):

- **One-way ANOVA** across the three variants to test whether any pairwise difference exists.
- **Welch's t-test** (assumes unequal variances — appropriate here since V1's variance differs noticeably from V2/V3) for pairwise comparison.
- **Cohen's d** for effect size, since p-values alone scale with sample size and don't say whether the effect is practically meaningful.
- **Score variance (std)** per variant, because lower variance under the same scoring rubric means more predictable production behavior — a property worth measuring alongside the mean.

The TypeScript implementation computes the t-test and Cohen's d inline (no `scipy` dependency); the Python implementation uses `scipy.stats` directly.

Significance threshold: α = 0.05. We report p-values to 3 significant figures and Cohen's d with the conventional small/medium/large/very-large labels (0.2 / 0.5 / 0.8 / 1.3).

## Methodological correction worth knowing

The first multi-turn drift metric attempted was an embedding-similarity metric (`python/drift.py`): each turn's reply was embedded, compared to the centroid of pre-written persona-anchor sentences, and reported as cosine similarity. This metric had a **topic confound** — similarity rose whenever the conversation drifted onto topics that happened to share vocabulary with the anchors, even when the persona itself was breaking down.

It was replaced with the judge-based per-turn metric (`python/drift_judge.py`), which has no anchor dependency and so no topic confound. The embedding implementation is kept in the repo as a worked example of how to diagnose and replace an unreliable LLM-eval metric.
