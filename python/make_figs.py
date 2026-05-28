"""Regenerate clean, report-quality figures from the REAL uploaded data."""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.spines.right"] = False

VARIANTS = ["V1_minimal", "V2_structured", "V3_fewshot"]
COLORS = ["#A8BDC9", "#5C6B73", "#1F3864"]
DIMS = ["persona_adherence", "tone_consistency", "naturalness", "boundary_maintenance"]

# ── Figure 1: Part A grouped bars with 95% CI ──────────────
df_a = pd.read_csv("part_a_scored.csv")
x = np.arange(len(DIMS)); width = 0.26
fig, ax = plt.subplots(figsize=(9, 5))
for k, v in enumerate(VARIANTS):
    means, cis = [], []
    for d in DIMS:
        vals = df_a[df_a["variant"] == v][d].values
        means.append(vals.mean())
        cis.append(stats.sem(vals) * stats.t.ppf(0.975, len(vals) - 1))
    ax.bar(x + k*width, means, width, yerr=cis, capsize=4, label=v, color=COLORS[k])
ax.set_xticks(x + width)
ax.set_xticklabels([d.replace("_", "\n") for d in DIMS], fontsize=9)
ax.set_ylabel("LLM-Judge Score (0–10)")
ax.set_ylim(0, 10.5)
ax.set_title("Persona Quality by Prompt Variant (single-turn, n=90 each, 95% CI)", fontsize=11)
ax.legend(frameon=False, fontsize=9)
ax.grid(axis="y", alpha=0.25)
fig.tight_layout()
fig.savefig("fig_partA.png", dpi=200)
plt.close(fig)

# ── Figure 2: Part A overall with variance annotation ──────
fig, ax = plt.subplots(figsize=(7, 4.5))
overall_means, overall_stds = [], []
for v in VARIANTS:
    sub = df_a[df_a["variant"] == v][DIMS].mean(axis=1)
    overall_means.append(sub.mean()); overall_stds.append(sub.std())
bars = ax.bar(VARIANTS, overall_means, yerr=overall_stds, capsize=6, color=COLORS, width=0.55)
for i, (m, s) in enumerate(zip(overall_means, overall_stds)):
    ax.text(i, m + s + 0.2, f"{m:.2f}\n±{s:.2f}", ha="center", fontsize=9)
ax.set_ylabel("Overall Persona Score (0–10)")
ax.set_ylim(0, 10.5)
ax.set_title("Overall Quality + Variance (error bar = SD)", fontsize=11)
ax.grid(axis="y", alpha=0.25)
fig.tight_layout()
fig.savefig("fig_partA_overall.png", dpi=200)
plt.close(fig)

# ── Figure 3: Part B judge-scored drift ────────────────────
df_b = pd.read_csv("part_b_judge_scored.csv")
fig, ax = plt.subplots(figsize=(9, 5))
for k, v in enumerate(VARIANTS):
    rows = df_b[df_b["variant"] == v].sort_values("turn")
    t = rows["turn"].values.astype(float)
    s = rows["persona_score"].values.astype(float)
    slope, intc = np.polyfit(t, s, 1)
    ax.plot(t, s, marker="o", color=COLORS[k], label=f"{v} (mean={s.mean():.2f}, slope={slope:+.3f})")
    ax.plot(t, slope*t + intc, "--", color=COLORS[k], alpha=0.35)
ax.set_xlabel("Conversation Turn"); ax.set_ylabel("Judge Persona Score (0–10)")
ax.set_ylim(0, 10.5)
ax.set_title("Persona Maintenance over 20-Turn Conversation (judge-scored)", fontsize=11)
ax.legend(frameon=False, fontsize=9, loc="lower right")
ax.grid(alpha=0.25)
fig.tight_layout()
fig.savefig("fig_partB.png", dpi=200)
plt.close(fig)

print("figures generated:", )
import os
for f in ["fig_partA.png","fig_partA_overall.png","fig_partB.png"]:
    print(" ", f, os.path.getsize(f), "bytes")
