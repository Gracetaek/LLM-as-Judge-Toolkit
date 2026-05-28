// Offline experiment harness — generic Anthropic API version.
//
// Calls Anthropic Claude directly with each of the V1/V2/V3 personas and
// writes raw replies as JSONL. The persona is injected by composing a
// minimal system prompt from `relationship` + `memories` (see buildSystem()
// below); this mirrors how production conversational systems typically
// assemble a persona prompt at request time.
//
// Run from this folder:
//   npx tsx src/run-experiment.ts
//
// Required env (see .env.example):
//   ANTHROPIC_API_KEY
//   ANTHROPIC_MODEL  (optional; default claude-sonnet-4-5)

import "dotenv/config";
import Anthropic from "@anthropic-ai/sdk";
import { mkdirSync, existsSync, appendFileSync } from "node:fs";
import { join, dirname } from "node:path";
import { fileURLToPath } from "node:url";

import { VARIANTS, USER_PROMPTS, type Variant } from "./prompts.js";

const __dirname = dirname(fileURLToPath(import.meta.url));

const API_KEY = process.env.ANTHROPIC_API_KEY;
const MODEL = process.env.ANTHROPIC_MODEL || "claude-sonnet-4-5";
const LOCALE = process.env.LOCALE || "ko-KR";
const N_PER_VARIANT = Number(process.env.N_PER_VARIANT) || 25;

if (!API_KEY) {
  console.error("FATAL: ANTHROPIC_API_KEY missing in environment (.env).");
  process.exit(1);
}

const RESULTS_DIR = join(__dirname, "..", "results");
if (!existsSync(RESULTS_DIR)) mkdirSync(RESULTS_DIR, { recursive: true });

const RUN_ID = new Date().toISOString().replace(/[:.]/g, "-");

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

/**
 * Compose the system prompt that gets sent to Claude.
 *
 * This is the part you'd adapt to your own system. The toolkit defaults
 * to a simple two-part structure: a one-line "you are roleplaying as ..."
 * statement plus an optional free-form memories/rules block, joined into
 * the system message. Production systems typically do something similar.
 */
function buildSystem(variant: Variant, locale: string): string {
  const lines: string[] = [];
  lines.push(
    `You are roleplaying as the user's ${variant.relationship}. ` +
      `Speak the way that person would speak to them — warm, in-character, never breaking the persona.`
  );
  if (variant.memories && variant.memories.trim().length > 0) {
    lines.push(
      `Background memories you share with the user (use naturally when relevant, never quote verbatim):\n${variant.memories.trim()}`
    );
  }
  lines.push(`Respond in ${locale}.`);
  lines.push(`Be concise and natural for spoken dialogue.`);
  lines.push(`Do not use emoji, emoticons, or pictographic characters of any kind.`);
  return lines.join(" ");
}

async function generateOne(
  anthropic: Anthropic,
  variant: Variant,
  userPrompt: string,
  index: number
): Promise<ResultRecord> {
  const t0 = Date.now();
  try {
    const res = await anthropic.messages.create({
      model: MODEL,
      max_tokens: 700,
      temperature: 0.6,
      system: [{ type: "text", text: buildSystem(variant, LOCALE) }],
      messages: [{ role: "user", content: userPrompt }]
    });
    const text = res.content
      .filter((b): b is Anthropic.TextBlock => b.type === "text")
      .map((b) => b.text)
      .join("")
      .trim();
    return {
      run_id: RUN_ID,
      variant_id: variant.id,
      variant_label: variant.label,
      index,
      user_prompt: userPrompt,
      reply: text,
      duration_ms: Date.now() - t0,
      model: MODEL
    };
  } catch (e) {
    const msg = e instanceof Error ? e.message : String(e);
    return {
      run_id: RUN_ID,
      variant_id: variant.id,
      variant_label: variant.label,
      index,
      user_prompt: userPrompt,
      reply: "",
      duration_ms: Date.now() - t0,
      model: MODEL,
      error: msg
    };
  }
}

async function main() {
  if (USER_PROMPTS.length < N_PER_VARIANT) {
    console.error(
      `FATAL: need at least ${N_PER_VARIANT} prompts in prompts.ts, got ${USER_PROMPTS.length}`
    );
    process.exit(1);
  }
  const prompts = USER_PROMPTS.slice(0, N_PER_VARIANT);

  console.log(`[run-experiment] RUN_ID=${RUN_ID}`);
  console.log(`[run-experiment] model=${MODEL}  locale=${LOCALE}  n=${N_PER_VARIANT}/variant`);
  console.log(`[run-experiment] variants=${VARIANTS.map((v) => v.id).join(",")}`);
  console.log(`[run-experiment] results dir=${RESULTS_DIR}`);

  const anthropic = new Anthropic({ apiKey: API_KEY! });

  for (const variant of VARIANTS) {
    const outFile = join(RESULTS_DIR, `${RUN_ID}-${variant.id}.jsonl`);
    console.log(`\n[${variant.id} - ${variant.label}] → ${outFile}`);
    for (let i = 0; i < prompts.length; i++) {
      const userPrompt = prompts[i];
      const preview = userPrompt.length > 24 ? userPrompt.slice(0, 24) + "…" : userPrompt;
      process.stdout.write(`  [${String(i + 1).padStart(2)}/${prompts.length}] "${preview}" `);
      const rec = await generateOne(anthropic, variant, userPrompt, i);
      appendFileSync(outFile, JSON.stringify(rec) + "\n");
      if (rec.error) {
        console.log(`ERROR: ${rec.error}`);
      } else {
        console.log(`ok  ${rec.duration_ms}ms  ${rec.reply.length}c`);
      }
    }
  }

  console.log(`\n[run-experiment] DONE.`);
  console.log(`Next: npx tsx src/judge.ts ${RUN_ID}`);
}

main().catch((e) => {
  console.error(e);
  process.exit(1);
});
