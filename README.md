# 261216_bucheon_huggingface_kdm

> 📝 **회의록 자동 작성기** — 회의 녹음을 올리면 **받아쓰기 → 요약 → 결정사항 · 할 일(담당자/기한)** 까지 자동으로 정리해 주는 Streamlit 웹 서비스

## 기능
- 🎧 녹음 파일 업로드 (mp3, wav, m4a, flac, ogg, webm) 또는 브라우저에서 바로 녹음
- 🗣️ Whisper 로 음성 → 텍스트 변환
- 📋 LLM 으로 회의록 정리: 회의 개요 / 3줄 요약 / 주요 논의 / 결정 사항 / 할 일 표 / 다음 안건
- ⬇️ 회의록 + 원본 녹취록을 마크다운(.md) 파일로 다운로드
- 🔁 요청 한도(429) 초과 시 자동 재시도 → 다른 모델로 자동 전환

## 파일 구성
```
261216_bucheon_huggingface_kdm/
├─ app.py            # Streamlit 웹 앱 (음성 인식 + 회의록 정리)
├─ requirements.txt  # 필요한 라이브러리
├─ README.md         # 사용 설명서
├─ .gitignore        # .env 등 업로드 제외 목록
└─ .env              # HF_TOKEN 저장 (직접 생성, 깃허브에 올리지 않음)
```

## 설치
```bash
git clone https://github.com/kkimniu/261216_bucheon_huggingface_kdm.git
cd 261216_bucheon_huggingface_kdm
pip install -r requirements.txt
```

## HF 토큰 설정 (HF_TOKEN)
> ⚠️ **크레딧이 있는(유료) 계정의 토큰이 필요합니다.** 무료 계정 토큰은 Inference Providers 호출 시 `402` 오류가 납니다.

1. https://huggingface.co/settings/tokens 에서 **Create new token**
2. **Fine-grained** 선택 → **Make calls to Inference Providers** 권한 체크 → 생성
3. 프로젝트 폴더에 `.env` 파일을 만들고 아래처럼 작성

```
HF_TOKEN=hf_xxxxxxxxxxxxxxxx
```

- 코드에서는 `load_dotenv()` + `os.getenv("HF_TOKEN")` 으로만 읽습니다. 코드에 키를 직접 적지 않습니다.
- `.env` 는 `.gitignore` 에 등록되어 있어 깃허브에 올라가지 않습니다.

## 실행
```bash
streamlit run app.py
```

브라우저에 웹페이지(http://localhost:8501)가 열립니다.
1. **📁 파일 업로드** 탭에서 녹음 파일을 올리거나 **🎙️ 바로 녹음** 탭에서 녹음
2. **🚀 회의록 만들기** 클릭
3. 회의록 확인 후 **⬇️ 회의록 다운로드 (.md)**

## 동작 흐름도 (Flowchart)
```mermaid
flowchart TD
    A[🎧 회의 녹음<br/>파일 업로드 / 바로 녹음] --> B[🗣️ 음성 인식<br/>whisper-large-v3]
    B -->|429 · 실패| B2[🔁 재시도 → whisper-large-v3-turbo]
    B --> C[📝 녹취록 텍스트]
    B2 --> C
    C --> D{4,000자 초과?}
    D -->|예| E[✂️ 구간별로 잘라 먼저 요약]
    D -->|아니오| F[📋 회의록 정리<br/>gpt-oss-120b]
    E --> F
    F -->|429 · 실패| F2[🔁 재시도 → Llama-3.3-70B → Qwen2.5-72B]
    F --> G[📄 회의록 화면 표시<br/>요약 · 결정사항 · 할 일 표]
    F2 --> G
    G --> H[⬇️ .md 파일 다운로드]
```

## 실행 화면
![실행 화면](images/screenshot.png)

## 사용 모델
| 역할 | 기본 모델 | 대체 모델 |
|---|---|---|
| 음성 인식 | [`openai/whisper-large-v3`](https://huggingface.co/openai/whisper-large-v3) | `openai/whisper-large-v3-turbo` |
| 회의록 정리 | [`openai/gpt-oss-120b`](https://huggingface.co/openai/gpt-oss-120b) | `meta-llama/Llama-3.3-70B-Instruct`, `Qwen/Qwen2.5-72B-Instruct` |

- 모두 `huggingface_hub` 의 `InferenceClient` 로 **HuggingFace Inference Providers** 를 통해 호출합니다.
- `whisper-large-v3`: 한국어 인식 정확도가 가장 높은 Whisper 모델
- `gpt-oss-120b`: 여러 제공자(9곳)가 서비스해 요청 한도에 강하고, 회의 내용 정리·표 작성 능력이 좋음
- 사이드바에서 모델을 고를 수 있고, 선택한 모델이 실패하면 나머지 모델로 자동 전환됩니다.

---

## 🚦 토큰 한도(Rate Limit) 대응
| 상황 | 대응 |
|---|---|
| 모든 오류 | `try/except` 로 잡아 화면에 안내 메시지 표시 (앱이 멈추지 않음) |
| **429 Too Many Requests** (요청 한도 초과) | 오류를 따로 구분 → 3초, 6초 기다렸다 **자동 재시도** (최대 2회) |
| 재시도 후에도 실패 | **다른 모델로 자동 전환** → 그래도 실패하면 "1~2분 뒤 다시 시도" 안내 |
| **402 Payment Required** (크레딧 없음 · 결제 한도 초과) | 429와 따로 구분. 계정(토큰) 문제라 모델을 바꿔도 같으므로 **전환 없이 바로 중단** → "크레딧이 있는 토큰으로 교체" 안내 |

## 💰 토큰 절약 방법
- **max_tokens 설정**: 최종 회의록 `1500`, 구간 요약 `400` 토큰으로 답변 길이 제한
- **생각 짧게**: gpt-oss 모델에 `Reasoning: low` 지시로 추론 토큰 사용량 줄이기
- **긴 녹취록 자르기·요약**: 4,000자가 넘으면 구간별로 잘라 먼저 짧게 요약한 뒤, 요약본으로만 회의록 작성
- **짧게 답하라는 지시**: system 프롬프트에 "개조식, 한 항목은 한 줄, 인사말 금지" 규칙
- **캐시**: 같은 녹음 파일은 음성 인식 결과를 재사용해 API를 다시 호출하지 않음 (`st.cache_data`)

## 🤖 페르소나 · 지침 (system 메시지)
- **역할**: "너는 10년 차 베테랑 회의록 작성 비서다"
- **말투**: '~함', '~예정' 같은 간결한 개조식 문체
- **규칙**: 정해진 마크다운 형식만 출력 / 녹취록에 없는 내용 지어내기 금지 / 모르면 '미정' / 담당자·기한 있는 일은 반드시 할 일 표에 포함
