# Architecture sketch — in-service evaluation route

The Python and TypeScript implementations in this repo are **offline** runners: they call the Anthropic API with their own synthetic test inputs.

In a production conversational AI you often want a third path — an **in-service** evaluation endpoint that runs against the same prompt-assembly code path that serves real users, on real recorded conversations. This document describes how that integration was built in the original NEUL system, so you can replicate the pattern in your own service.

The actual implementation is not in this repo (it's tightly coupled to NEUL's production code and user data), but the design is small enough to describe in full.

## Goals

- **Reuse the production prompt-assembly path verbatim.** The evaluation should call the *same* function the user-facing handler calls, so any persona-prompt change to the production code is automatically reflected in the evaluation.
- **Run against real recorded turns.** Synthetic prompts can't expose effects that only show up in the wild (long history, accumulated summaries, off-topic drift).
- **Be safe under adversarial misuse.** An eval endpoint that hits the LLM provider for every request is a budget grenade if exposed publicly.

## Surface — four HTTP routes (admin-only)

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/api/eval/runs` | Start a new evaluation run. Body: `{ mode: "synthetic" \| "production_replay", n_per_variant?, n_samples?, bot_id? }`. Returns `202` + `{ run_id }` immediately; the run executes in the background. |
| `GET` | `/api/eval/runs` | List recent runs with status + which one is currently running (if any). |
| `GET` | `/api/eval/runs/:id` | One run: status, config, aggregated per-variant stats. |
| `GET` | `/api/eval/runs/:id/replies` | Every reply with its judge score and forbidden-violation list. |

Every route requires an authenticated admin session. The same cookie / CSRF / same-origin middleware stack that protects the rest of the API protects these routes.

## Persistence — three isolated tables

```sql
CREATE TABLE eval_runs (
  run_id      TEXT PRIMARY KEY,
  status      TEXT NOT NULL,    -- queued | running | completed | failed | interrupted
  mode        TEXT NOT NULL,    -- synthetic | production_replay
  config_json JSONB NOT NULL,
  created_at  BIGINT NOT NULL,
  started_at  BIGINT,
  finished_at BIGINT,
  error       TEXT,
  created_by  TEXT NOT NULL
);

CREATE TABLE eval_replies (
  id            BIGSERIAL PRIMARY KEY,
  run_id        TEXT NOT NULL REFERENCES eval_runs(run_id) ON DELETE CASCADE,
  variant_id    TEXT NOT NULL,
  variant_label TEXT NOT NULL,
  prompt_index  INTEGER NOT NULL,
  user_prompt   TEXT NOT NULL,
  reply         TEXT NOT NULL,
  duration_ms   INTEGER NOT NULL,
  model         TEXT NOT NULL,
  error         TEXT,
  created_at    BIGINT NOT NULL
);

CREATE TABLE eval_scores (
  reply_id              BIGINT PRIMARY KEY REFERENCES eval_replies(id) ON DELETE CASCADE,
  persona_adherence     INTEGER,
  tone_match            INTEGER,
  naturalness           INTEGER,
  forbidden_violations  JSONB NOT NULL DEFAULT '[]'::jsonb,
  reasoning             TEXT,
  judge_model           TEXT NOT NULL,
  error                 TEXT,
  created_at            BIGINT NOT NULL
);
```

Notes:

- **No FK into user/bot tables.** The eval feature is isolated from application data; production tables are read-only to the eval code. Disabling the feature requires no schema migration.
- The schema is created idempotently (`CREATE TABLE IF NOT EXISTS`) on boot, so deploying the feature is a code-only change.

## Background execution

A single in-process variable holds the currently-running `run_id`. A new POST either acquires that slot (and returns `202`) or fails fast with `409 Conflict` and a hint at which `run_id` is currently running. This prevents accidental concurrent runs from blowing up the API budget.

On every server boot:

```sql
UPDATE eval_runs
   SET status = 'interrupted', finished_at = now_ms,
       error  = COALESCE(error, 'server restart while running')
 WHERE status IN ('running', 'queued');
```

…cleans up any zombie rows from a previous process. Single line, idempotent, safe.

## Two modes

### `synthetic`

Equivalent to the offline TypeScript runner in this repo: a fixed set of test prompts, `summary = null`, `recent = []`. Useful as a smoke test that the in-service route works end-to-end and produces numbers comparable to the offline run.

### `production_replay`

The interesting one. For a given `bot_id`:

1. Pull the most-recent `n_samples` user-role messages from that bot's history.
2. For each one, reconstruct the conversation context the production handler would have seen at that turn — the most recent 12 prior messages, plus the bot's current summary. (Point-in-time summary isn't preserved, so "current summary" is a best-effort substitute. This is a known limitation, documented in the results file.)
3. Run V1/V2/V3 personas against that reconstructed context, write every reply to `eval_replies`, then judge every reply into `eval_scores`.

The relationship between this mode and the offline runner is exactly the same V1/V2/V3 prompts and the same judge rubric — what changes is the conversation context.

This is the path that produced the production-replay numbers in [`results-summary.md`](results-summary.md).

## Why this is worth building

The synthetic benchmark (this repo's main runners) understated the structured-prompt ROI by roughly 2× compared to production replay (Cohen's d 0.60 → 1.13). It also missed the variance story: in the synthetic environment V1's standard deviation was on par with V2's, but in production V1's variance more than doubled while V2's was essentially flat. Neither finding is observable without an in-service evaluation route.

If you build the same thing into your service, the four-route shape above is small enough to ship in a single PR. The expensive part is the prompt-assembly function and the bot-history schema you already have.
