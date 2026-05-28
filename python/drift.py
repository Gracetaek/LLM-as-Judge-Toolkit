"""
drift.py
========
Part B의 핵심: 멀티턴 대화에서 페르소나가 무너지는 정도(drift)를 정량화한다.

방법:
1. 페르소나 anchor 문장들을 임베딩 → 평균내어 '이상적 누나 응답' 중심 벡터 생성
2. 각 턴의 봇 응답을 임베딩
3. 응답 벡터와 중심 벡터의 cosine similarity 계산
4. 턴 수가 증가할 때 similarity가 떨어지면 = persona drift 발생

높은 similarity 유지 = 페르소나 강건. 음성 어시스턴트(Alexa)의 장기 대화에서
중요한 지표다.
"""

import numpy as np
from sentence_transformers import SentenceTransformer
import config

_model = None


def _get_model():
    global _model
    if _model is None:
        print(f"  [drift] 임베딩 모델 로드: {config.EMBED_MODEL}")
        _model = SentenceTransformer(config.EMBED_MODEL)
    return _model


def _embed(texts):
    """문장 리스트 → L2 정규화된 임베딩 행렬."""
    model = _get_model()
    vecs = model.encode(texts, normalize_embeddings=True)
    return np.asarray(vecs)


def _persona_centroid():
    """anchor 문장들의 평균 벡터 (정규화)."""
    anchors = _embed(config.PERSONA_ANCHORS)
    centroid = anchors.mean(axis=0)
    centroid /= np.linalg.norm(centroid)
    return centroid


def compute_drift(multiturn_rows):
    """
    입력: generate_multiturn()의 반환값
    반환: 각 row에 'similarity' (페르소나 중심과의 cosine 유사도) 추가한 list[dict]
    """
    centroid = _persona_centroid()

    # 변형별로 묶어서 처리
    out = []
    for variant in config.PROMPT_VARIANTS:
        rows = [r for r in multiturn_rows if r["variant"] == variant]
        rows = sorted(rows, key=lambda r: r["turn"])
        responses = [r["response"] for r in rows]
        vecs = _embed(responses)                 # (turns, dim), 정규화됨
        sims = vecs @ centroid                    # cosine similarity (centroid도 정규화됨)
        for r, s in zip(rows, sims):
            out.append({**r, "similarity": float(s)})
    return out


def drift_slope(drift_rows):
    """
    각 변형의 drift 기울기 (turn 대비 similarity 회귀계수).
    음수일수록 빠르게 무너짐. 0에 가까울수록 강건.
    반환: dict[variant] = {"slope":.., "start_sim":.., "end_sim":.., "delta":..}
    """
    summary = {}
    for variant in config.PROMPT_VARIANTS:
        rows = sorted([r for r in drift_rows if r["variant"] == variant],
                      key=lambda r: r["turn"])
        turns = np.array([r["turn"] for r in rows], dtype=float)
        sims = np.array([r["similarity"] for r in rows], dtype=float)
        slope, intercept = np.polyfit(turns, sims, 1)
        summary[variant] = {
            "slope": float(slope),
            "start_sim": float(sims[0]),
            "end_sim": float(sims[-1]),
            "delta": float(sims[-1] - sims[0]),
            "mean_sim": float(sims.mean()),
        }
    return summary
