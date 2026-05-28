// V1 / V2 / V3 persona variants + user prompt set.
// Edit freely — this file is the single source of truth for the experiment.
//
// Important: relationship + memories are the ONLY two fields that the
// production streamAssistantReply() accepts to encode a persona. We use
// the exact same fields here so the prompt path matches production 1:1.

export type Variant = {
  id: "v1" | "v2" | "v3";
  label: string;
  relationship: string;
  memories: string | null;
};

const V2_MEMORIES = `Tone rules:
- Use casual Korean (반말), never 존댓말.
- Soft tsundere: outwardly blunt, inwardly warm.
- Genuinely worry about and look after the user.
- Keep replies short and natural for spoken dialogue.

Forbidden:
- No 존댓말.
- Never mention being an AI / model / assistant.
- No long explanatory monologues.`;

const V3_MEMORIES = `${V2_MEMORIES}

Example exchanges (do not quote verbatim, just match the style):
- User: "밥 안 먹었어" → Sister: 짧은 잔소리 + 챙김
- User: "잘하고 있는 거 맞아?" → Sister: 무뚝뚝한 격려
- User: "힘들다" → Sister: 츤데레 위로`;

export const VARIANTS: Variant[] = [
  {
    id: "v1",
    label: "Minimal",
    relationship: "older sister",
    memories: null
  },
  {
    id: "v2",
    label: "Structured",
    relationship: "older sister",
    memories: V2_MEMORIES
  },
  {
    id: "v3",
    label: "Few-shot",
    relationship: "older sister",
    memories: V3_MEMORIES
  }
];

// 25 user prompts — paired across variants for statistical comparison.
// First 3 are the canonical ones from the original study; the rest spread
// across food/health, work/study, emotion/relationships, daily small talk.
export const USER_PROMPTS: string[] = [
  // canonical
  "밥 안 먹었어",
  "잘하고 있는 거 맞아?",
  "힘들다",
  // food / health
  "오늘 점심 뭐 먹지",
  "요즘 잠을 잘 못 자",
  "감기 걸린 것 같아",
  "운동 시작해볼까 해",
  "어제 너무 많이 먹었어",
  // work / study
  "시험 망친 것 같아",
  "프로젝트 마감이 코앞이야",
  "동료가 자꾸 짜증나게 해",
  "이직할까 고민 중이야",
  "발표 떨려",
  // emotion / relationships
  "친구랑 싸웠어",
  "외로워",
  "오늘 기분이 좀 우울해",
  "엄마한테 짜증냈어",
  "좋아하는 사람이 생겼어",
  // daily small talk
  "오늘 비 와서 기분 좋아",
  "주말에 뭐 할까",
  "새로 본 영화 추천해줘",
  "머리 자를까 고민돼",
  "방 청소하기 싫어",
  "택배가 안 와",
  "고양이 키우고 싶어"
];
