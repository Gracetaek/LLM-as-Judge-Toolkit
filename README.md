# LLM-as-Judge Toolkit

A reproducible toolkit for measuring **how system-prompt structure affects persona fidelity** in conversational LLMs, using a separate LLM as the judge.

Two implementations of the same methodology, deliberately kept in sync:

| Language | Path | What it offers |
|---|---|---|
| **Python** | [`python/`](python/) | Original research implementation. Part A (single-turn quality) **and** Part B (multi-turn persona drift, both embedding-based and judge-based). Includes plotting and statistical analysis. |
| **TypeScript** | [`typescript/`](typescript/) | Production-style runner. Part A only, designed to drop into a TypeScript service that already uses the Anthropic SDK. Calls Claude directly and persists results as JSONL. |

Both implementations share the same prompt variants, judge rubric, and statistical tests, so their results are directly comparable.

## What this measures

Three persona-prompt variants for the same target character (a Korean "older sister", soft tsundere) — but the methodology applies to any persona:

| Variant | Design |
|---|---|
| **V1 — Minimal** | One-line role assignment ("you are the user's older sister") |
| **V2 — Structured** | Explicit tone rules + forbidden behaviors |
| **V3 — Few-shot** | V2 + 3 example exchanges |

Each reply is scored on three independent dimensions (1–10) by a deterministic LLM-as-Judge (`temperature=0`):

- **persona_adherence** — does it stay in character
- **tone_match** — does the casual / soft-tsundere tone match
- **naturalness** — does it sound like spoken language

Plus a list of concrete violations (e.g. "used formal speech", "mentioned being an AI").

## Headline findings (from the sample runs in this repo)

| Variant | Overall (mean ± std, n=25) | Violations / reply |
|---|---|---|
| V1 Minimal | 7.56 ± 1.20 | 0.60 |
| V2 Structured | **8.26 ± 1.13** | **0.04** |
| V3 Few-shot | 8.28 ± 1.20 | 0.16 |

- **Structured beats minimal by a very large margin** (Cohen's d ≈ 0.6 to 3.0 depending on the environment, Welch t-test p < 0.05 in every run).
- **Few-shot adds nothing measurable over rule-based structured prompts** (V2 vs V3: p ≈ 0.73 – 0.96, d < 0.13). This is a useful negative result: it argues against paying the token/latency cost of few-shot when explicit rules already exist.
- **Structured prompts also reduce variance and prevent cold-start failures** — see [`docs/results-summary.md`](docs/results-summary.md) for the full numbers, including a production-replay validation against real user turns from a deployed conversational AI ([NEUL](https://www.neulai.com)).

## Quick start

### Python (Part A + Part B)

```bash
cd python
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
export ANTHROPIC_API_KEY=sk-ant-...
python main.py --repeats 3
```

Outputs go to `python/results/`. See [`python/README.md`](python/README.md) for details.

### TypeScript (Part A)

```bash
cd typescript
cp .env.example .env        # then edit .env to add your ANTHROPIC_API_KEY
npm install
npx tsx src/run-experiment.ts          # writes results/<RUN_ID>-v{1,2,3}.jsonl
npx tsx src/judge.ts <RUN_ID>          # scores every reply
npx tsx src/analyze.ts <RUN_ID>        # per-variant stats + pairwise Welch t-test
```

See [`typescript/README.md`](typescript/README.md) for details.

## Repository layout

```
.
├── README.md                          this file
├── LICENSE                            MIT
├── docs/
│   ├── methodology.md                 experimental design, judge rubric, statistics
│   ├── results-summary.md             all numerical results across runs
│   └── option-3-architecture.md       sketch of how to integrate into a live web service
├── python/                            Python implementation (Part A + Part B)
│   ├── README.md
│   ├── config.py                      persona, prompt variants, fixed inputs
│   ├── generate.py                    Anthropic API calls
│   ├── judge.py                       single-turn scoring
│   ├── drift.py                       embedding-based multi-turn drift
│   ├── drift_judge.py                 judge-based multi-turn drift
│   ├── analyze.py                     ANOVA, Welch t, Cohen's d, plots
│   ├── make_figs.py                   figure regeneration
│   ├── main.py                        pipeline orchestrator
│   ├── requirements.txt
│   └── results/                       reference outputs (CSV, PNG, JSON)
└── typescript/                        TypeScript implementation (Part A only)
    ├── README.md
    ├── package.json
    ├── tsconfig.json
    ├── .env.example
    ├── src/
    │   ├── prompts.ts                 V1/V2/V3 + 25 user prompts
    │   ├── judge.ts                   LLM-as-Judge scorer
    │   ├── judge-retry.ts             re-score only failed judge calls
    │   ├── run-experiment.ts          generate replies with each variant
    │   └── analyze.ts                 statistics (Welch t-test, Cohen's d)
    └── examples/
        └── results-option1/           sample run output (jsonl + summary)
```

## Why both Python and TypeScript?

The Python implementation came first as a standalone research project. The TypeScript implementation was extracted from a production conversational AI service (NEUL) where the same evaluation is run against the live prompt-assembly code path. Keeping both versions in this repo:

- lets researchers reach for the language they prefer,
- documents that the same methodology was reproduced across two independent codebases (the V1 < V2 ≈ V3 finding shows up in both),
- shows what an in-service evaluation route looks like in practice (see [`docs/option-3-architecture.md`](docs/option-3-architecture.md)).

## Adapting the toolkit to your persona

The fastest path:

1. Edit `python/config.py` or `typescript/src/prompts.ts` to change the persona name, the three prompt variants, and the test inputs.
2. Edit the judge rubric (`python/judge.py` `RUBRIC` constant or `typescript/src/judge.ts` `JUDGE_RUBRIC` constant) to describe what your persona should and shouldn't do.
3. Run.

The statistical analysis (one-way ANOVA, pairwise Welch t-test, Cohen's d, score variance) is persona-agnostic and will work unchanged.

## License

MIT. See [LICENSE](LICENSE).

## Citation

If this toolkit was useful in your work, please cite the repository directly. The methodology applied here (a separate LLM as the judge, persona-prompt structure as the independent variable) builds on prior work in LLM-as-a-Judge evaluation; the specific contribution of this repo is a reproducible, small-footprint implementation with both research and production paths.
