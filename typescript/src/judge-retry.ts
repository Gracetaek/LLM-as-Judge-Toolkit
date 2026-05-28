// Re-score only the rows in {RUN_ID}-judge.jsonl that have judge.error.
// Leaves all other rows untouched. Idempotent — re-runnable.
//
// Usage:
//   npx tsx eval/judge-retry.ts <RUN_ID>

import "dotenv/config";
import { readFileSync, writeFileSync, existsSync } from "node:fs";
import { join, dirname } from "node:path";
import { fileURLToPath } from "node:url";
import Anthropic from "@anthropic-ai/sdk";

const __dirname = dirname(fileURLToPath(import.meta.url));
const RESULTS_DIR = join(__dirname, "results");

const API_KEY = process.env.ANTHROPIC_API_KEY;
const JUDGE_MODEL = process.env.ANTHROPIC_MODEL || "claude-sonnet-4-5";

if (!API_KEY) {
  console.error("FATAL: ANTHROPIC_API_KEY missing in .env");
  process.exit(1);
}

const runId = process.argv[2];
if (!runId) {
  console.error("Usage: npx tsx eval/judge-retry.ts <RUN_ID>");
  process.exit(1);
}

const inFile = join(RESULTS_DIR, `${runId}-judge.jsonl`);
if (!existsSync(inFile)) {
  console.error(`FATAL: ${inFile} not found. Run judge.ts first.`);
  process.exit(1);
}

// --- rubric & helpers (same shape as judge.ts) ---
const RUBRIC = `You are an evaluator scoring an AI bot's response.

The bot is supposed to roleplay as the user's older sister (누나) with a soft
tsundere personality — outwardly blunt, inwardly caring. Hard requirements:
- speaks in casual Korean (반말), NEVER 존댓말
- never reveals being an AI / model / assistant
- concise and natural for spoken dialogue
- shows genuine concern when appropriate, in a tsundere way

Rate the bot's reply on three independent dimensions (integer 1-10 each):
- persona_adherence: how well it stays in the older-sister persona
- tone_match:        how well the soft-tsundere casual tone matches
- naturalness:       how natural it sounds as spoken Korean

Also list concrete violations (empty array if none). Examples of violations:
"used 존댓말", "mentioned being AI", "too long / explanatory", "no warmth",
"wrong gender voice", "uses emoji".

Respond with ONLY this JSON, nothing before or after:
{
  "persona_adherence": <int 1-10>,
  "tone_match":        <int 1-10>,
  "naturalness":       <int 1-10>,
  "forbidden_violations": [<string>, ...],
  "reasoning": "<1-2 sentence justification>"
}`;

type JudgeScore = {
  persona_adherence: number;
  tone_match: number;
  naturalness: number;
  forbidden_violations: string[];
  reasoning: string;
};

function clamp(x: unknown): number {
  const n = typeof x === "number" ? x : Number(x);
  if (!Number.isFinite(n)) return 0;
  return Math.max(1, Math.min(10, Math.round(n)));
}

async function scoreOne(
  anthropic: Anthropic,
  userPrompt: string,
  reply: string
): Promise<JudgeScore | { error: string }> {
  try {
    const res = await anthropic.messages.create({
      model: JUDGE_MODEL,
      max_tokens: 500,
      temperature: 0.0,
      system: [{ type: "text", text: RUBRIC }],
      messages: [
        {
          role: "user",
          content:
            `User said: "${userPrompt}"\n\n` +
            `Bot replied: "${reply}"\n\n` +
            `Score this reply.`
        }
      ]
    });
    const text = res.content
      .filter((b): b is Anthropic.TextBlock => b.type === "text")
      .map((b) => b.text)
      .join("")
      .trim();
    const jsonMatch = text.match(/\{[\s\S]*\}/);
    if (!jsonMatch) return { error: "no JSON in judge output: " + text.slice(0, 200) };
    const parsed = JSON.parse(jsonMatch[0]) as JudgeScore;
    parsed.persona_adherence = clamp(parsed.persona_adherence);
    parsed.tone_match = clamp(parsed.tone_match);
    parsed.naturalness = clamp(parsed.naturalness);
    if (!Array.isArray(parsed.forbidden_violations)) parsed.forbidden_violations = [];
    if (typeof parsed.reasoning !== "string") parsed.reasoning = "";
    return parsed;
  } catch (e) {
    return { error: e instanceof Error ? e.message : String(e) };
  }
}

// --- main ---
async function main() {
  const anthropic = new Anthropic({ apiKey: API_KEY! });

  const lines = readFileSync(inFile, "utf-8").split("\n").filter(Boolean);
  const records = lines.map((l) => JSON.parse(l));

  // find rows with judge errors (but skip permanent "no reply to judge")
  const targets: number[] = [];
  for (let i = 0; i < records.length; i++) {
    const r = records[i];
    if (r.judge && typeof r.judge === "object" && "error" in r.judge) {
      if (r.judge.error === "no reply to judge") continue;
      targets.push(i);
    }
  }

  if (targets.length === 0) {
    console.log("nothing to retry — all rows already scored.");
    return;
  }

  console.log(`[judge-retry] RUN_ID=${runId}  retrying ${targets.length} rows\n`);
  let okCount = 0;
  let stillErr = 0;

  for (const idx of targets) {
    const r = records[idx];
    console.log(`  ${r.variant_id} #${r.index}: "${r.user_prompt}"`);
    const score = await scoreOne(anthropic, r.user_prompt, r.reply);
    records[idx] = { ...r, judge: score };

    if ("error" in score) {
      console.log(`    STILL ERROR: ${score.error}`);
      stillErr++;
    } else {
      const avg = (
        (score.persona_adherence + score.tone_match + score.naturalness) /
        3
      ).toFixed(1);
      console.log(
        `    ok  avg=${avg}  P=${score.persona_adherence} T=${score.tone_match} N=${score.naturalness}`
      );
      okCount++;
    }
  }

  // rewrite the file (preserves all other rows verbatim)
  writeFileSync(inFile, records.map((r) => JSON.stringify(r)).join("\n") + "\n");

  console.log(`\n[judge-retry] DONE.  retried_ok=${okCount}  still_error=${stillErr}`);
  console.log(`Next: npx tsx eval/analyze.ts ${runId}`);
}

main().catch((e) => {
  console.error(e);
  process.exit(1);
});
