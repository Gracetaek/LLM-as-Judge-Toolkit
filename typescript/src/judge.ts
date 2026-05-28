// LLM-as-Judge scorer.
//
// Reads results/{RUN_ID}-v1.jsonl, -v2.jsonl, -v3.jsonl
// Writes  results/{RUN_ID}-judge.jsonl  (one record per reply, scored)
//
// Run from apps/server/:
//   npx tsx eval/judge.ts <RUN_ID>
//
// The judge is deterministic (temperature=0) so re-runs are reproducible.

import "dotenv/config";
import {
  readFileSync,
  writeFileSync,
  appendFileSync,
  readdirSync,
  existsSync
} from "node:fs";
import { join, dirname } from "node:path";
import { fileURLToPath } from "node:url";
import Anthropic from "@anthropic-ai/sdk";

const __dirname = dirname(fileURLToPath(import.meta.url));
const RESULTS_DIR = join(__dirname, "results");

const API_KEY = process.env.ANTHROPIC_API_KEY;
const JUDGE_MODEL = process.env.ANTHROPIC_MODEL || "claude-sonnet-4-5";

if (!API_KEY) {
  console.error("FATAL: ANTHROPIC_API_KEY missing in environment (.env).");
  process.exit(1);
}

const runId = process.argv[2];
if (!runId) {
  console.error("Usage: npx tsx eval/judge.ts <RUN_ID>");
  if (existsSync(RESULTS_DIR)) {
    const runs = new Set<string>();
    for (const f of readdirSync(RESULTS_DIR)) {
      const m = f.match(/^(.+?)-v[123]\.jsonl$/);
      if (m) runs.add(m[1]);
    }
    if (runs.size > 0) {
      console.error("Available runs:");
      for (const r of [...runs].sort()) console.error(`  ${r}`);
    }
  }
  process.exit(1);
}

type ResultRecord = {
  run_id: string;
  variant_id: string;
  variant_label: string;
  index: number;
  user_prompt: string;
  reply: string;
  duration_ms: number;
  model: string;
  error?: string;
};

type JudgeScore = {
  persona_adherence: number;
  tone_match: number;
  naturalness: number;
  forbidden_violations: string[];
  reasoning: string;
};

type JudgedRecord = ResultRecord & {
  judge: JudgeScore | { error: string };
  judge_model: string;
};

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

    // basic sanity clamp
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

function clamp(x: unknown): number {
  const n = typeof x === "number" ? x : Number(x);
  if (!Number.isFinite(n)) return 0;
  return Math.max(1, Math.min(10, Math.round(n)));
}

async function main() {
  const anthropic = new Anthropic({ apiKey: API_KEY! });
  const outFile = join(RESULTS_DIR, `${runId}-judge.jsonl`);
  writeFileSync(outFile, ""); // truncate

  console.log(`[judge] RUN_ID=${runId}  judge_model=${JUDGE_MODEL}`);
  console.log(`[judge] writing → ${outFile}\n`);

  let totalScored = 0;
  let totalErrors = 0;

  for (const variantId of ["v1", "v2", "v3"]) {
    const inFile = join(RESULTS_DIR, `${runId}-${variantId}.jsonl`);
    if (!existsSync(inFile)) {
      console.log(`[${variantId}] (skip — ${inFile} not found)\n`);
      continue;
    }
    const lines = readFileSync(inFile, "utf-8").split("\n").filter(Boolean);
    console.log(`[${variantId}] ${lines.length} replies`);

    for (let i = 0; i < lines.length; i++) {
      const rec: ResultRecord = JSON.parse(lines[i]);

      if (rec.error || !rec.reply) {
        const out: JudgedRecord = {
          ...rec,
          judge: { error: "no reply to judge" },
          judge_model: JUDGE_MODEL
        };
        appendFileSync(outFile, JSON.stringify(out) + "\n");
        console.log(`  [${String(i + 1).padStart(2)}/${lines.length}] skip (no reply)`);
        totalErrors++;
        continue;
      }

      const score = await scoreOne(anthropic, rec.user_prompt, rec.reply);
      const out: JudgedRecord = { ...rec, judge: score, judge_model: JUDGE_MODEL };
      appendFileSync(outFile, JSON.stringify(out) + "\n");

      if ("error" in score) {
        console.log(`  [${String(i + 1).padStart(2)}/${lines.length}] judge error: ${score.error}`);
        totalErrors++;
      } else {
        const avg = (
          (score.persona_adherence + score.tone_match + score.naturalness) /
          3
        ).toFixed(1);
        const vio = score.forbidden_violations.length;
        console.log(
          `  [${String(i + 1).padStart(2)}/${lines.length}] ` +
            `avg=${avg}  P=${score.persona_adherence}  T=${score.tone_match}  N=${score.naturalness}  vio=${vio}`
        );
        totalScored++;
      }
    }
    console.log();
  }

  console.log(`[judge] DONE. scored=${totalScored}  errors=${totalErrors}`);
  console.log(`Next: npx tsx eval/analyze.ts ${runId}`);
}

main().catch((e) => {
  console.error(e);
  process.exit(1);
});
