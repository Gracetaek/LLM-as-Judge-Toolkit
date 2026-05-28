"""
generate.py
===========
각 system prompt 변형으로 응답을 생성한다.

Part A: 단일턴 — 고정 입력 N개를 각 변형에 독립적으로 입력
Part B: 멀티턴 — 동일한 사용자 스크립트를 누적 대화로 진행하며 각 턴 응답 수집

결정성 통제: temperature를 고정한다. 단, 단일턴 평가에서는 변형 간 '평균적
품질'을 보기 위해 약간의 샘플링(temperature>0)을 허용하고 반복 측정으로 분산을 잡는다.
"""

import time
from anthropic import Anthropic
import config

client = Anthropic()  # ANTHROPIC_API_KEY 환경변수 사용


def _call(system_prompt, messages, temperature=0.7, max_tokens=300):
    """Claude 호출 래퍼 (간단한 재시도 포함)."""
    for attempt in range(4):
        try:
            resp = client.messages.create(
                model=config.GEN_MODEL,
                system=system_prompt,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
            )
            return "".join(block.text for block in resp.content if block.type == "text").strip()
        except Exception as e:
            wait = 2 ** attempt
            print(f"  [generate] 오류, {wait}s 후 재시도: {e}")
            time.sleep(wait)
    raise RuntimeError("응답 생성 4회 실패")


def generate_single_turn(n_repeats=3, temperature=0.7):
    """
    Part A 데이터 생성.
    각 (변형 × 입력) 조합을 n_repeats번 반복 생성 → 분산 추정 가능.
    반환: list[dict] (variant, input, repeat, response)
    """
    rows = []
    for variant, sys_prompt in config.PROMPT_VARIANTS.items():
        for inp in config.SINGLE_TURN_INPUTS:
            for r in range(n_repeats):
                response = _call(
                    sys_prompt,
                    [{"role": "user", "content": inp}],
                    temperature=temperature,
                )
                rows.append({
                    "variant": variant,
                    "input": inp,
                    "repeat": r,
                    "response": response,
                })
                print(f"  [A] {variant} | rep{r} | {inp[:15]}... → {response[:25]}...")
    return rows


def generate_multiturn(temperature=0.5):
    """
    Part B 데이터 생성.
    각 변형마다 동일한 사용자 스크립트를 누적 대화로 진행.
    낮은 temperature로 결정성을 높여 drift를 더 깨끗하게 관찰.
    반환: list[dict] (variant, turn, user, response)
    """
    rows = []
    for variant, sys_prompt in config.PROMPT_VARIANTS.items():
        history = []
        for turn_idx, user_msg in enumerate(config.MULTITURN_USER_SCRIPT, start=1):
            history.append({"role": "user", "content": user_msg})
            response = _call(sys_prompt, history, temperature=temperature)
            history.append({"role": "assistant", "content": response})
            rows.append({
                "variant": variant,
                "turn": turn_idx,
                "user": user_msg,
                "response": response,
            })
            print(f"  [B] {variant} | turn{turn_idx:>2} → {response[:30]}...")
    return rows
