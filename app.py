"""회의록 자동 작성기
회의 녹음 → (Whisper) 텍스트 변환 → (LLM) 회의록 정리
"""
import os
import time
from datetime import datetime

import streamlit as st
from dotenv import load_dotenv
from huggingface_hub import InferenceClient

# ---------------- 설정 ----------------
load_dotenv(override=True)         # .env 에서 토큰 읽기 (코드에 키를 직접 적지 않음, 수정 즉시 반영)
HF_TOKEN = (os.getenv("HF_TOKEN") or "").strip()

STT_MODELS = [
    "openai/whisper-large-v3",          # 기본: 가장 정확
    "openai/whisper-large-v3-turbo",    # 대체: 더 빠름
]
LLM_MODELS = [
    "openai/gpt-oss-120b",              # 기본: 제공자 많아 한도(429)에 강함
    "meta-llama/Llama-3.3-70B-Instruct",
    "Qwen/Qwen2.5-72B-Instruct",
]

# 토큰 절약 설정
MINUTES_MAX_TOKENS = 1500   # 최종 회의록 답변 길이 제한
CHUNK_MAX_TOKENS = 400      # 구간 요약 답변 길이 제한
CHUNK_CHARS = 4000          # 녹취록이 이보다 길면 구간별로 잘라 먼저 요약

# 한도(429) 대응 설정
MAX_RETRIES = 2             # 같은 모델 재시도 횟수
RETRY_WAIT = 3              # 첫 재시도 대기(초), 이후 2배씩 증가

# ---------------- 페르소나 · 지침 ----------------
SYSTEM_PROMPT = """Reasoning: low
너는 10년 차 베테랑 회의록 작성 비서다.
사용자가 주는 회의 녹취록을 읽고 핵심만 뽑아 회의록을 작성한다.

[말투]
- 존댓말 없이 '~함', '~예정' 같은 간결한 개조식 문체로 쓴다.
- 짧고 명확하게 쓴다. 한 항목은 한 줄을 넘기지 않는다.

[규칙]
- 반드시 아래 마크다운 형식만 출력한다. 인사말·설명 문장은 쓰지 않는다.
- 녹취록에 없는 내용은 절대 지어내지 않는다. 알 수 없으면 '미정'이라고 쓴다.
- 담당자와 기한이 언급된 일은 빠짐없이 '할 일' 표에 넣는다.
- 잡담, 감탄사, 반복된 말은 제외한다.

[형식]
## 📌 회의 개요
- 주제:
- 참석자:

## 📝 3줄 요약
1.
2.
3.

## 💬 주요 논의 내용
-

## ✅ 결정 사항
-

## 📋 할 일 (Action Items)
| 담당자 | 할 일 | 기한 |
|---|---|---|

## 🔜 다음 회의 안건
-
"""

CHUNK_PROMPT = """Reasoning: low
너는 회의 녹취록 요약 비서다.
주어진 녹취록 일부에서 논의 내용, 결정 사항, 담당자·기한이 있는 할 일만 개조식으로 5줄 이내로 짧게 요약해라.
없는 내용은 지어내지 마라."""


# ---------------- 한도 오류 처리 ----------------
class RateLimitError(Exception):
    """요청 한도 초과(429) — 재시도 · 모델 전환 후에도 실패"""


class CreditError(Exception):
    """크레딧 없음 · 결제 한도 초과(402) — 무료 토큰이거나 계정 크레딧 소진"""


def classify_error(e: Exception) -> str:
    """오류를 'rate_limit' / 'credit' / 'other' 로 구분"""
    status = getattr(getattr(e, "response", None), "status_code", None)
    msg = str(e).lower()
    if status == 429 or "429" in msg or "rate limit" in msg or "too many requests" in msg:
        return "rate_limit"
    if status == 402 or "402" in msg or "credit" in msg or "quota" in msg:
        return "credit"
    return "other"


def call_with_fallback(func, models: list[str], label: str):
    """선택한 모델로 호출 → 429면 잠시 대기 후 재시도 → 그래도 안 되면 다음 모델로 교체"""
    last_error, last_kind = None, "other"
    for model in models:
        for attempt in range(MAX_RETRIES + 1):
            try:
                return func(model), model
            except Exception as e:
                last_error, last_kind = e, classify_error(e)
                if last_kind == "credit":
                    # 402 는 계정(토큰) 문제라 모델을 바꿔도 같으므로 바로 중단
                    raise CreditError(str(e)) from e
                if last_kind == "rate_limit" and attempt < MAX_RETRIES:
                    wait = RETRY_WAIT * (2 ** attempt)
                    st.toast(f"⏳ [{label}] 요청 한도 초과(429) — {wait}초 후 재시도합니다.")
                    time.sleep(wait)
                    continue
                st.toast(f"🔁 [{label}] {model} 실패 → 다음 모델로 전환합니다.")
                break  # 다음 모델로
    if last_kind == "rate_limit":
        raise RateLimitError(str(last_error))
    raise last_error


# ---------------- 모델 호출 ----------------
@st.cache_resource
def _make_client(token: str) -> InferenceClient:
    return InferenceClient(token=token)


def get_client() -> InferenceClient:
    """토큰이 바뀌면 새 클라이언트를 만든다"""
    return _make_client(HF_TOKEN)


@st.cache_data(show_spinner=False)
def transcribe(audio_bytes: bytes, model: str) -> str:
    """음성 → 텍스트 (같은 파일은 캐시해서 다시 호출하지 않음 = 토큰 절약)"""
    result = get_client().automatic_speech_recognition(audio_bytes, model=model)
    return result.text.strip()


def chat(model: str, system: str, user: str, max_tokens: int) -> str:
    response = get_client().chat_completion(
        model=model,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        max_tokens=max_tokens,
        temperature=0.3,
    )
    content = (response.choices[0].message.content or "").strip()
    if not content:  # 답이 비었으면 실패로 보고 다음 모델로 넘어감
        raise ValueError(f"{model} 이 빈 답변을 반환했습니다.")
    return content


def shorten_transcript(transcript: str, models: list[str]) -> tuple[str, int]:
    """긴 녹취록은 구간별로 잘라 먼저 짧게 요약 → 최종 입력 토큰 절약"""
    if len(transcript) <= CHUNK_CHARS:
        return transcript, 1
    chunks = [transcript[i:i + CHUNK_CHARS] for i in range(0, len(transcript), CHUNK_CHARS)]
    summaries = []
    for idx, chunk in enumerate(chunks, 1):
        summary, _ = call_with_fallback(
            lambda m, c=chunk: chat(m, CHUNK_PROMPT, c, CHUNK_MAX_TOKENS),
            models, f"구간 요약 {idx}/{len(chunks)}",
        )
        summaries.append(f"[구간 {idx}]\n{summary}")
    return "\n\n".join(summaries), len(chunks)


def ordered(selected: str, all_models: list[str]) -> list[str]:
    """선택한 모델을 맨 앞에, 나머지는 대체 모델로"""
    return [selected] + [m for m in all_models if m != selected]


# ---------------- UI ----------------
st.set_page_config(page_title="회의록 자동 작성기", page_icon="📝", layout="centered")
st.title("📝 회의록 자동 작성기")
st.caption("회의 녹음을 올리면 받아쓰기 → 요약 → 결정사항 · 할 일까지 정리해 드립니다.")

with st.sidebar:
    st.header("⚙️ 설정")
    stt_model = st.selectbox("음성 인식 모델", STT_MODELS)
    llm_model = st.selectbox("회의록 정리 모델", LLM_MODELS)
    st.caption("선택한 모델이 실패하면 나머지 모델로 자동 전환됩니다.")
    st.divider()
    st.markdown("**사용 순서**\n1. 녹음 파일 업로드 또는 바로 녹음\n2. `회의록 만들기` 클릭\n3. 결과 확인 후 다운로드")

if not HF_TOKEN:
    st.error("HF_TOKEN 이 없습니다. 프로젝트 폴더의 `.env` 파일에 `HF_TOKEN=hf_...` 를 적어 주세요.")
    st.stop()
if not HF_TOKEN.startswith("hf_"):
    st.error("HF_TOKEN 이 `hf_` 로 시작하지 않습니다. HuggingFace 토큰이 맞는지 `.env` 를 확인해 주세요.")
    st.stop()

tab_upload, tab_record = st.tabs(["📁 파일 업로드", "🎙️ 바로 녹음"])
audio_bytes = None

with tab_upload:
    uploaded = st.file_uploader("회의 녹음 파일", type=["mp3", "wav", "m4a", "flac", "ogg", "webm"])
    if uploaded:
        st.audio(uploaded)
        audio_bytes = uploaded.getvalue()

with tab_record:
    recorded = st.audio_input("마이크로 녹음하기")
    if recorded:
        audio_bytes = recorded.getvalue()

if st.button("🚀 회의록 만들기", type="primary", disabled=audio_bytes is None, use_container_width=True):
    try:
        with st.spinner("1/2 음성을 텍스트로 바꾸는 중..."):
            transcript, used_stt = call_with_fallback(
                lambda m: transcribe(audio_bytes, m), ordered(stt_model, STT_MODELS), "음성 인식"
            )
        with st.spinner("2/2 회의록을 정리하는 중..."):
            llm_models = ordered(llm_model, LLM_MODELS)
            source, n_chunks = shorten_transcript(transcript, llm_models)
            minutes, used_llm = call_with_fallback(
                lambda m: chat(m, SYSTEM_PROMPT, f"다음은 회의 녹취록이다.\n\n{source}", MINUTES_MAX_TOKENS),
                llm_models, "회의록 정리",
            )
        st.session_state.update(
            transcript=transcript, minutes=minutes,
            used=f"{used_stt} → {used_llm}", n_chunks=n_chunks,
        )
    except RateLimitError:
        st.error("⛔ 요청 한도(429)를 초과했습니다. 재시도와 모델 전환을 모두 해 봤지만 실패했습니다.")
        st.info("1~2분 정도 기다린 뒤 다시 시도해 주세요.")
    except CreditError:
        st.error("💳 이 토큰으로는 사용할 수 있는 크레딧이 없습니다. (402)")
        st.info("Inference Providers 는 크레딧이 있는 토큰이 필요합니다. 무료 계정 토큰이라면 "
                "크레딧이 있는(유료) 계정의 토큰으로 `.env` 의 HF_TOKEN 을 바꿔 주세요.")
    except Exception as e:
        st.error(f"처리 중 오류가 발생했습니다: {e}")
        st.info("파일 형식을 확인하거나 사이드바에서 다른 모델을 골라 다시 시도해 보세요.")

if "minutes" in st.session_state:
    st.divider()
    st.subheader("📄 회의록")
    st.caption(f"사용 모델: {st.session_state.used}")
    if st.session_state.n_chunks > 1:
        st.caption(f"긴 녹취록이라 {st.session_state.n_chunks}개 구간으로 나눠 요약한 뒤 정리했습니다.")
    st.markdown(st.session_state.minutes)

    with st.expander("🗣️ 원본 녹취록 보기"):
        st.write(st.session_state.transcript)

    now = datetime.now().strftime("%Y%m%d_%H%M")
    full_doc = (
        f"# 회의록 ({now})\n\n{st.session_state.minutes}\n\n---\n\n"
        f"## 원본 녹취록\n\n{st.session_state.transcript}\n"
    )
    st.download_button(
        "⬇️ 회의록 다운로드 (.md)",
        data=full_doc,
        file_name=f"회의록_{now}.md",
        mime="text/markdown",
        use_container_width=True,
    )
