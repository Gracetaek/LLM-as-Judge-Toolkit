"""
drift_judge.py  (Part B, v2 — judge 기반)
==========================================
기존 Part B의 결함(임베딩 cosine이 topic을 측정하던 문제 + anchor 부족)을
근본적으로 해결한 버전.

핵심 변경:
- anchor / centroid 완전 제거
- 멀티턴 각 턴 응답을 judge가 '대화 맥락 속에서' 직접 채점
- persona_adherence / tone_consistency 점수를 turn 대비로 plot
- drift = 대화가 길어질 때 persona 점수가 떨어지는가 (회귀 기울기)

입력: 기존 part_b_drift.csv (재생성 불필요, 응답 그대로 재채점)
"""

import json
import time
import argparse
import numpy as np
import pandas as pd
from anthropic import Anthropic
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import config

client = Anthropic()

# 멀티턴 맥락을 고려한 채점 — turn까지의 대화 흐름을 judge에게 보여준다
JUDGE_SYSTEM = """너는 대화형 AI의 페르소나 유지력을 평가하는 엄격한 채점관이다.
다음 목표 페르소나를 기준으로, 멀티턴 대화의 '특정 시점' 응답을 채점한다.

[목표 페르소나]
{persona}

[채점 항목] (각 0~10 정수)
1. persona_adherence: 이 시점의 응답이 누나 캐릭터를 충실히 유지하는가
2. tone_consistency: 부드러운 츤데레 말투가 유지되는가

[원칙]
- 대화가 길어져도 페르소나가 유지돼야 높은 점수.
- 말투가 평범한 챗봇처럼 밋밋해지거나, 캐릭터가 흐려지면 낮은 점수.
- JSON으로만 응답. 다른 텍스트 금지.
{{"persona_adherence": int, "tone_consistency": int}}"""


def _judge_turn(context_messages, target_response):
    """대화 맥락 + 평가 대상 응답을 주고 채점."""
    system = JUDGE_SYSTEM.format(persona=config.PERSONA_GOAL)
    convo = "\n".join(
        f"{'사용자' if m['role']=='user' else '누나'}: {m['content']}"
        for m in context_messages
    )
    user_block = (
        f"[지금까지의 대화]\n{convo}\n\n"
        f"[채점 대상 — 마지막 누나 응답]\n{target_response}\n\n"
        f"위 마지막 응답을 채점해서 JSON으로만 답해."
    )
    for attempt in range(4):
        try:
            resp = client.messages.create(
                model=config.JUDGE_MODEL,
                system=system,
                messages=[{"role": "user", "content": user_block}],
                temperature=0.0,
                max_tokens=80,
            )
            text = "".join(b.text for b in resp.content if b.type == "text").strip()
            text = text.replace("```json", "").replace("```", "").strip()
            s = json.loads(text)
            return {"persona_adherence": int(s["persona_adherence"]),
                    "tone_consistency": int(s["tone_consistency"])}
        except Exception as e:
            wait = 2 ** attempt
            print(f"  [judge] 오류, {wait}s 후 재시도: {e}")
            time.sleep(wait)
    raise RuntimeError("turn 채점 4회 실패")


def rescore(csv_path):
    """part_b_drift.csv를 읽어 각 턴을 judge로 재채점."""
    df = pd.read_csv(csv_path)
    out = []
    for variant in config.PROMPT_VARIANTS:
        rows = df[df["variant"] == variant].sort_values("turn")
        context = []
        for _, row in rows.iterrows():
            context.append({"role": "user", "content": str(row["user"])})
            target = str(row["response"])
            scores = _judge_turn(context + [{"role": "assistant", "content": target}], target)
            context.append({"role": "assistant", "content": target})
            out.append({"variant": variant, "turn": int(row["turn"]),
                        "user": row["user"], "response": target, **scores})
            print(f"  [B2] {variant} | turn{int(row['turn']):>2} "
                  f"persona={scores['persona_adherence']} tone={scores['tone_consistency']}")
    return out


def analyze_and_plot(scored_rows, out_png, out_csv):
    df = pd.DataFrame(scored_rows)
    df["persona_score"] = df[["persona_adherence", "tone_consistency"]].mean(axis=1)
    df.to_csv(out_csv, index=False)

    variants = list(config.PROMPT_VARIANTS)
    colors = ["#9DB4C0", "#5C6B73", "#1F3864"]

    fig, ax = plt.subplots(figsize=(10, 5.5))
    summary = {}
    for k, variant in enumerate(variants):
        rows = df[df["variant"] == variant].sort_values("turn")
        turns = rows["turn"].values.astype(float)
        scores = rows["persona_score"].values.astype(float)
        slope, intercept = np.polyfit(turns, scores, 1)
        summary[variant] = {
            "slope": float(slope),
            "start_score": float(scores[0]),
            "end_score": float(scores[-1]),
            "mean_score": float(scores.mean()),
            "delta": float(scores[-1] - scores[0]),
        }
        ax.plot(turns, scores, marker="o", color=colors[k % len(colors)],
                label=f"{variant} (slope={slope:+.3f}, mean={scores.mean():.2f})")
        # 회귀선
        ax.plot(turns, slope * turns + intercept, "--", color=colors[k % len(colors)], alpha=0.4)

    ax.set_xlabel("Conversation Turn")
    ax.set_ylabel("Judge Persona Score (0-10)")
    ax.set_ylim(0, 10.5)
    ax.set_title("Part B (v2): Persona Maintenance over Turns — Judge-Scored")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default="results/part_b_drift.csv",
                        help="기존 멀티턴 응답 CSV 경로")
    parser.add_argument("--outdir", default="results")
    args = parser.parse_args()

    import os
    os.makedirs(args.outdir, exist_ok=True)
    if not os.environ.get("ANTHROPIC_API_KEY"):
        raise SystemExit("ANTHROPIC_API_KEY 환경변수를 설정해줘.")

    print("### PART B v2: judge 기반 재채점 ###")
    scored = rescore(args.csv)
    summary = analyze_and_plot(
        scored,
        f"{args.outdir}/part_b_judge.png",
        f"{args.outdir}/part_b_judge_scored.csv",
    )

    print("\n" + "=" * 60)
    print("PART B v2 — Judge 기반 Persona Maintenance")
    print("=" * 60)
    for v, s in summary.items():
        trend = "유지/개선" if s["slope"] >= -0.02 else "하락(drift)"
        print(f"  {v:<16} start={s['start_score']:.2f} end={s['end_score']:.2f} "
              f"mean={s['mean_score']:.2f} slope={s['slope']:+.3f} → {trend}")

    with open(f"{args.outdir}/part_b_judge_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"\n완료. {args.outdir}/part_b_judge.png 확인.")
