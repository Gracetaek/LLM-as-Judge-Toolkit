// Aggregate judge scores into per-variant statistics + pairwise t-test.
//
// Reads  results/{RUN_ID}-judge.jsonl
// Writes results/{RUN_ID}-summary.json + prints a readable table.
//
// Run from apps/server/:
//   npx tsx eval/analyze.ts <RUN_ID>

import { readFileSync, writeFileSync, existsSync } from "node:fs";
import { join, dirname } from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = dirname(fileURLToPath(import.meta.url));
const RESULTS_DIR = join(__dirname, "results");

const runId = process.argv[2];
if (!runId) {
  console.error("Usage: npx tsx eval/analyze.ts <RUN_ID>");
  process.exit(1);
}

const inFile = join(RESULTS_DIR, `${runId}-judge.jsonl`);
if (!existsSync(inFile)) {
  console.error(`FATAL: ${inFile} not found. Run judge.ts first.`);
  process.exit(1);
}

type JudgeScore = {
  persona_adherence: number;
  tone_match: number;
  naturalness: number;
  forbidden_violations: string[];
  reasoning: string;
};

type JudgedRecord = {
  variant_id: string;
  variant_label: string;
  index: number;
  user_prompt: string;
  reply: string;
  judge: JudgeScore | { error: string };
};

const lines = readFileSync(inFile, "utf-8").split("\n").filter(Boolean);
const records: JudgedRecord[] = lines.map((l) => JSON.parse(l));

type Per = {
  variant_id: string;
  variant_label: string;
  n: number;
  errors: number;
  overall: number[];
  persona: number[];
  tone: number[];
  natural: number[];
  violations: number[];
};

const buckets = new Map<string, Per>();
for (const r of records) {
  if (!buckets.has(r.variant_id)) {
    buckets.set(r.variant_id, {
      variant_id: r.variant_id,
      variant_label: r.variant_label,
      n: 0,
      errors: 0,
      overall: [],
      persona: [],
      tone: [],
      natural: [],
      violations: []
    });
  }
  const b = buckets.get(r.variant_id)!;
  if ("error" in r.judge) {
    b.errors++;
    continue;
  }
  b.n++;
  const j = r.judge;
  b.persona.push(j.persona_adherence);
  b.tone.push(j.tone_match);
  b.natural.push(j.naturalness);
  b.overall.push((j.persona_adherence + j.tone_match + j.naturalness) / 3);
  b.violations.push(j.forbidden_violations.length);
}

function mean(xs: number[]): number {
  if (xs.length === 0) return NaN;
  return xs.reduce((a, b) => a + b, 0) / xs.length;
}
function std(xs: number[]): number {
  if (xs.length < 2) return 0;
  const m = mean(xs);
  return Math.sqrt(xs.reduce((s, x) => s + (x - m) ** 2, 0) / (xs.length - 1));
}

// Welch's t-test (two-sided), assuming unequal variances.
// Returns { t, df, p_approx } using a simple Student-t survival approximation
// (Hill's algorithm — no external deps).
function welchT(a: number[], b: number[]): { t: number; df: number; p: number; d: number } {
  const ma = mean(a),
    mb = mean(b);
  const va = std(a) ** 2,
    vb = std(b) ** 2;
  const na = a.length,
    nb = b.length;
  if (na < 2 || nb < 2) return { t: NaN, df: NaN, p: NaN, d: NaN };
  const se = Math.sqrt(va / na + vb / nb);
  const t = (ma - mb) / se;
  const df =
    (va / na + vb / nb) ** 2 /
    ((va / na) ** 2 / (na - 1) + (vb / nb) ** 2 / (nb - 1));
  const p = 2 * studentTSurvival(Math.abs(t), df);
  // Cohen's d (pooled SD)
  const sPooled = Math.sqrt(((na - 1) * va + (nb - 1) * vb) / (na + nb - 2));
  const d = sPooled === 0 ? 0 : (ma - mb) / sPooled;
  return { t, df, p, d };
}

// Hill's approximation to the survival function (one-tailed) of Student's t.
// Accurate to ~3 decimal places for df>=5, good enough for reporting.
function studentTSurvival(t: number, df: number): number {
  if (!Number.isFinite(t) || !Number.isFinite(df) || df <= 0) return NaN;
  const x = df / (df + t * t);
  return 0.5 * incompleteBeta(df / 2, 0.5, x);
}

// Regularized incomplete beta function via continued fraction (Lentz).
function incompleteBeta(a: number, b: number, x: number): number {
  if (x <= 0) return 0;
  if (x >= 1) return 1;
  const bt = Math.exp(
    lgamma(a + b) - lgamma(a) - lgamma(b) + a * Math.log(x) + b * Math.log(1 - x)
  );
  if (x < (a + 1) / (a + b + 2)) return (bt * betacf(a, b, x)) / a;
  return 1 - (bt * betacf(b, a, 1 - x)) / b;
}
function betacf(a: number, b: number, x: number): number {
  const MAX = 200,
    EPS = 3e-7,
    FPMIN = 1e-30;
  const qab = a + b,
    qap = a + 1,
    qam = a - 1;
  let c = 1,
    d = 1 - (qab * x) / qap;
  if (Math.abs(d) < FPMIN) d = FPMIN;
  d = 1 / d;
  let h = d;
  for (let m = 1; m <= MAX; m++) {
    const m2 = 2 * m;
    let aa = (m * (b - m) * x) / ((qam + m2) * (a + m2));
    d = 1 + aa * d;
    if (Math.abs(d) < FPMIN) d = FPMIN;
    c = 1 + aa / c;
    if (Math.abs(c) < FPMIN) c = FPMIN;
    d = 1 / d;
    h *= d * c;
    aa = (-(a + m) * (qab + m) * x) / ((a + m2) * (qap + m2));
    d = 1 + aa * d;
    if (Math.abs(d) < FPMIN) d = FPMIN;
    c = 1 + aa / c;
    if (Math.abs(c) < FPMIN) c = FPMIN;
    d = 1 / d;
    const del = d * c;
    h *= del;
    if (Math.abs(del - 1) < EPS) break;
  }
  return h;
}
// Lanczos log-gamma.
function lgamma(z: number): number {
  const g = 7;
  const c = [
    0.99999999999980993, 676.5203681218851, -1259.1392167224028, 771.32342877765313,
    -176.61502916214059, 12.507343278686905, -0.13857109526572012, 9.9843695780195716e-6,
    1.5056327351493116e-7
  ];
  if (z < 0.5) return Math.log(Math.PI / Math.sin(Math.PI * z)) - lgamma(1 - z);
  z -= 1;
  let x = c[0];
  for (let i = 1; i < g + 2; i++) x += c[i] / (z + i);
  const t = z + g + 0.5;
  return 0.5 * Math.log(2 * Math.PI) + (z + 0.5) * Math.log(t) - t + Math.log(x);
}

// -------- report --------
const order = ["v1", "v2", "v3"];
const summary: Record<string, unknown> = { run_id: runId, per_variant: {}, pairwise: {} };

console.log(`\n========== ${runId} ==========\n`);
console.log("Per-variant statistics (mean ± std):");
console.log(
  "variant  n   errors   overall          persona         tone            natural         avg_violations"
);
for (const id of order) {
  const b = buckets.get(id);
  if (!b) {
    console.log(`${id}       (no data)`);
    continue;
  }
  const fmt = (xs: number[]) => `${mean(xs).toFixed(2)} ± ${std(xs).toFixed(2)}`;
  console.log(
    `${id} ${b.variant_label.padEnd(9)} ${String(b.n).padStart(2)}  ${String(b.errors).padStart(2)}     ` +
      `${fmt(b.overall).padEnd(15)} ${fmt(b.persona).padEnd(15)} ${fmt(b.tone).padEnd(15)} ${fmt(b.natural).padEnd(15)} ${mean(b.violations).toFixed(2)}`
  );
  (summary.per_variant as Record<string, unknown>)[id] = {
    label: b.variant_label,
    n: b.n,
    errors: b.errors,
    overall_mean: mean(b.overall),
    overall_std: std(b.overall),
    persona_mean: mean(b.persona),
    persona_std: std(b.persona),
    tone_mean: mean(b.tone),
    tone_std: std(b.tone),
    naturalness_mean: mean(b.natural),
    naturalness_std: std(b.natural),
    avg_violations: mean(b.violations)
  };
}

console.log("\nPairwise Welch's t-test on overall score:");
console.log("comparison    t        df       p          Cohen_d   verdict");
const pairs: [string, string][] = [
  ["v1", "v2"],
  ["v2", "v3"],
  ["v1", "v3"]
];
for (const [aId, bId] of pairs) {
  const a = buckets.get(aId)?.overall ?? [];
  const b = buckets.get(bId)?.overall ?? [];
  const { t, df, p, d } = welchT(a, b);
  const sig = p < 0.001 ? "***" : p < 0.01 ? "**" : p < 0.05 ? "*" : "n.s.";
  console.log(
    `${aId}_vs_${bId}    ${fmtNum(t, 3).padEnd(8)} ${fmtNum(df, 1).padEnd(8)} ${fmtNum(p, 4).padEnd(10)} ${fmtNum(d, 3).padEnd(9)} ${sig}`
  );
  (summary.pairwise as Record<string, unknown>)[`${aId}_vs_${bId}`] = {
    t,
    df,
    p,
    cohen_d: d,
    significance: sig
  };
}

const outFile = join(RESULTS_DIR, `${runId}-summary.json`);
writeFileSync(outFile, JSON.stringify(summary, null, 2));
console.log(`\nsaved → ${outFile}\n`);

function fmtNum(x: number, digits: number): string {
  if (!Number.isFinite(x)) return "NaN";
  return x.toFixed(digits);
}
