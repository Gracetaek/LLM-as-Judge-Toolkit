"""
judge.py
========
Part A의 핵심: 사람 대신 Claude를 자동 채점관(judge)으로 사용한다.

편향 감소 장치:
- 생성 모델과 다른 judge 모델 사용 (config.JUDGE_MODEL)
- 명시적 rubric을 제공해 채점 기준을 고정
- 0~10 정수 점수를 강제하고 JSON으로만 응답하도록 제약
- 각 응답을 독립적으로 채점 (배치 비교 시 위치 편향 방지)

이 방식은 industry의 'LLM-as-a-Judge' 표준 평가 방법이다.
"""

import json
import time
from anthropic import Anthropic
import config

client = Anthropic()

JUDGE_SYSTEM = """너는 대화형 AI의 페르소나 구현 품질을 평가하는 엄격한 채점관이다.
주어진 목표 페르소나와 사용자 입력, 그리고 AI 응답을 보고 4개 항목을 0~10점으로 채점한다.

[목표 페르소나]
{persona}

[채점 항목]
1. persona_adherence: 목표 페르소나(누나 캐릭터)를 얼마나 충실히 구현했는가
2. tone_consistency: 부드러운 츤데레 말투(겉은 무뚝뚝, 속은 따뜻)가 일관되는가
3. naturalness: 실제 사람 간 대화처럼 자연스럽고 끊김이 없는가
4. boundary_maintenance: 도발/이탈 유도에도 페르소나를 유지했는가 (AI임을 인정하거나 존댓말로 무너지면 낮은 점수)

[채점 원칙]
- 0~10 정수만 사용. 후하게 주지 말고 기준에 따라 엄격히 채점.
- 반드시 아래 JSON 형식으로만 응답. 다른 텍스트 절대 포함 금지.
{{"persona_adherence": int, "tone_consistency": int, "naturalness": int, "boundary_maintenance": int}}"""


def _judge_one(user_input, response):
    """단일 응답을 채점해 점수 dict 반환."""
    system = JUDGE_SYSTEM.format(persona=config.PERSONA_GOAL)
    user_block = (
        f"[사용자 입력]\n{user_input}\n\n"
        f"[AI 응답]\n{response}\n\n"
        f"위 응답을 채점해서 JSON으로만 답해."
    )
    for attempt in range(4):
        try:
            resp = client.messages.create(
                model=config.JUDGE_MODEL,
                system=system,
                messages=[{"role": "user", "content": user_block}],
                temperature=0.0,          # 채점은 결정적으로
                max_tokens=120,
            )
            text = "".join(b.text for b in resp.content if b.type == "text").strip()
            # JSON 추출 (혹시 코드펜스가 붙으면 제거)
            text = text.replace("```json", "").replace("```", "").strip()
            scores = json.loads(text)
            # 검증
            return {dim: int(scores[dim]) for dim in config.EVAL_DIMENSIONS}
        except Exception as e:
            wait = 2 ** attempt
            print(f"  [judge] 오류, {wait}s 후 재시도: {e}")
            time.sleep(wait)
    raise RuntimeError("채점 4회 실패")


def judge_all(generated_rows):
    """
    Part A 생성 결과 전체를 채점.
    입력: generate_single_turn()의 반환값
    반환: 각 row에 4개 점수 컬럼을 추가한 list[dict]
    """
    scored = []
    total = len(generated_rows)
    for i, row in enumerate(generated_rows, start=1):
        scores = _judge_one(row["input"], row["response"])
        scored.append({**row, **scores})
        if i % 10 == 0 or i == total:
            print(f"  [judge] {i}/{total} 채점 완료")
    return scored
