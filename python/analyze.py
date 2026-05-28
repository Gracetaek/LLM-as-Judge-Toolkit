"""
analyze.py
==========
통계 분석 + 시각화.

Part A:
- 변형별 차원별 평균 ± 표준편차
- 일원배치 분산분석(one-way ANOVA)으로 변형 간 차이의 통계적 유의성 검정
- 유의하면 pairwise t-test + Cohen's d (효과크기)
- 막대그래프 (95% CI 에러바)

Part B:
- 턴별 similarity 곡선 (변형별)
- drift 기울기 비교
"""

import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import config

plt.rcParams["font.family"] = "DejaVu Sans"  # 한글 깨짐 방지용 (라벨은 영문 사용)


# ────────────────────────────────────────────────────────────
# Part A 분석
# ────────────────────────────────────────────────────────────
def analyze_part_a(scored_rows):
    df = pd.DataFrame(scored_rows)
    df["overall"] = df[config.EVAL_DIMENSIONS].mean(axis=1)

    results = {"summary": {}, "anova": {}, "pairwise": {}}

    dims = config.EVAL_DIMENSIONS + ["overall"]
    for dim in dims:
        # 변형별 기술통계
        grp = df.groupby("variant")[dim]
        results["summary"][dim] = {
            v: {"mean": float(g.mean()), "std": float(g.std()), "n": int(g.count())}
            for v, g in grp
        }
        # ANOVA
        groups = [df[df["variant"] == v][dim].values for v in config.PROMPT_VARIANTS]
        f_stat, p_val = stats.f_oneway(*groups)
        results["anova"][dim] = {"F": float(f_stat), "p": float(p_val)}

        # pairwise t-test + Cohen's d
        pairs = {}
        variants = list(config.PROMPT_VARIANTS)
        for i in range(len(variants)):
            for j in range(i + 1, len(variants)):
                a = df[df["variant"] == variants[i]][dim].values
                b = df[df["variant"] == variants[j]][dim].values
                t, p = stats.ttest_ind(a, b, equal_var=False)
                # Cohen's d (pooled)
                pooled_sd = np.sqrt((a.std(ddof=1)**2 + b.std(ddof=1)**2) / 2)
                d = (a.mean() - b.mean()) / pooled_sd if pooled_sd > 0 else 0.0
                pairs[f"{variants[i]} vs {variants[j]}"] = {
                    "t": float(t), "p": float(p), "cohens_d": float(d)
                }
        results["pairwise"][dim] = pairs

    return df, results


def plot_part_a(df, out_path):
    dims = config.EVAL_DIMENSIONS
    variants = list(config.PROMPT_VARIANTS)
    x = np.arange(len(dims))
    width = 0.25
    colors = ["#9DB4C0", "#5C6B73", "#1F3864"]

    fig, ax = plt.subplots(figsize=(10, 5.5))
    for k, variant in enumerate(variants):
        means, cis = [], []
        for dim in dims:
            vals = df[df["variant"] == variant][dim].values
            means.append(vals.mean())
            # 95% CI
            sem = stats.sem(vals)
            ci = sem * stats.t.ppf(0.975, len(vals) - 1)
            cis.append(ci)
        ax.bar(x + k * width, means, width, yerr=cis, capsize=4,
               label=variant, color=colors[k % len(colors)])

    ax.set_xticks(x + width)
    ax.set_xticklabels([d.replace("_", "\n") for d in dims], fontsize=9)
    ax.set_ylabel("Score (0-10)")
    ax.set_ylim(0, 10.5)
    ax.set_title("Part A: Persona Quality by Prompt Variant (95% CI)")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


# ────────────────────────────────────────────────────────────
# Part B 분석
# ────────────────────────────────────────────────────────────
def plot_part_b(drift_rows, slopes, out_path):
    variants = list(config.PROMPT_VARIANTS)
    colors = ["#9DB4C0", "#5C6B73", "#1F3864"]

    fig, ax = plt.subplots(figsize=(10, 5.5))
    for k, variant in enumerate(variants):
        rows = sorted([r for r in drift_rows if r["variant"] == variant],
                      key=lambda r: r["turn"])
        turns = [r["turn"] for r in rows]
        sims = [r["similarity"] for r in rows]
        ax.plot(turns, sims, marker="o", color=colors[k % len(colors)],
                label=f"{variant} (slope={slopes[variant]['slope']:+.4f})")

    ax.set_xlabel("Conversation Turn")
    ax.set_ylabel("Cosine Similarity to Persona Centroid")
    ax.set_title("Part B: Persona Drift over Multi-turn Conversation")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


# ────────────────────────────────────────────────────────────
# 리포트 출력
# ────────────────────────────────────────────────────────────
def print_report(results_a, slopes_b):
    print("\n" + "=" * 60)
    print("PART A — LLM-as-Judge 평가 결과")
    print("=" * 60)
    for dim in config.EVAL_DIMENSIONS + ["overall"]:
        print(f"\n[{dim}]")
        for v, s in results_a["summary"][dim].items():
            print(f"  {v:<16} mean={s['mean']:.2f} ± {s['std']:.2f} (n={s['n']})")
        a = results_a["anova"][dim]
        sig = "유의미 ✓" if a["p"] < 0.05 else "유의미하지 않음"
        print(f"  ANOVA: F={a['F']:.2f}, p={a['p']:.4f} → {sig}")

    print("\n" + "=" * 60)
    print("PART B — Persona Drift 결과")
    print("=" * 60)
    for v, s in slopes_b.items():
        print(f"  {v:<16} start={s['start_sim']:.3f} end={s['end_sim']:.3f} "
              f"Δ={s['delta']:+.3f} slope={s['slope']:+.4f} mean={s['mean_sim']:.3f}")
