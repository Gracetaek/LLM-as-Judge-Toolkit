"""
main.py
=======
전체 실험 파이프라인 실행.

사용법:
    export ANTHROPIC_API_KEY=sk-ant-...
    python main.py --repeats 3

단계:
    1. Part A: 단일턴 응답 생성 → LLM judge 채점 → 통계분석 → 그래프
    2. Part B: 멀티턴 응답 생성 → 임베딩 drift 측정 → 그래프
    3. 모든 raw 데이터 CSV 저장 (재현성)

결과물:
    results/part_a_scored.csv
    results/part_b_drift.csv
    results/part_a_quality.png
    results/part_b_drift.png
    results/summary.json
"""

import os
import json
import argparse
import pandas as pd

import config
import generate
import judge
import drift
import analyze


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeats", type=int, default=3,
                        help="Part A에서 각 (변형×입력) 반복 생성 횟수")
    parser.add_argument("--skip-a", action="store_true")
    parser.add_argument("--skip-b", action="store_true")
    parser.add_argument("--outdir", default="results")
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    summary = {}

    if not os.environ.get("ANTHROPIC_API_KEY"):
        raise SystemExit("ANTHROPIC_API_KEY 환경변수를 설정해줘.")

    # ── Part A ───────────────────────────────────────────────
    if not args.skip_a:
        print("\n### PART A: 단일턴 생성 ###")
        gen_a = generate.generate_single_turn(n_repeats=args.repeats)
        print("\n### PART A: LLM judge 채점 ###")
        scored = judge.judge_all(gen_a)
        pd.DataFrame(scored).to_csv(f"{args.outdir}/part_a_scored.csv", index=False)

        df_a, results_a = analyze.analyze_part_a(scored)
        analyze.plot_part_a(df_a, f"{args.outdir}/part_a_quality.png")
        summary["part_a"] = results_a
    else:
        results_a = None

    # ── Part B ───────────────────────────────────────────────
    if not args.skip_b:
        print("\n### PART B: 멀티턴 생성 ###")
        gen_b = generate.generate_multiturn()
        print("\n### PART B: drift 측정 ###")
        drift_rows = drift.compute_drift(gen_b)
        pd.DataFrame(drift_rows).to_csv(f"{args.outdir}/part_b_drift.csv", index=False)

        slopes = drift.drift_slope(drift_rows)
        analyze.plot_part_b(drift_rows, slopes, f"{args.outdir}/part_b_drift.png")
        summary["part_b"] = slopes
    else:
        slopes = None

    # ── 리포트 ───────────────────────────────────────────────
    with open(f"{args.outdir}/summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    if results_a and slopes:
        analyze.print_report(results_a, slopes)

    print(f"\n완료. 결과는 '{args.outdir}/' 에 저장됨.")


if __name__ == "__main__":
    main()
