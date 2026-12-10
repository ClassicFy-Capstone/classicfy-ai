# 사용자 취향 임베딩 계산 API

백엔드가 전달한 시대별 고정 A/B 초기값과 현재 좋아요 전체로 64차원 사용자 취향을 계산한다.
DB 조회·저장, requestVersion 증가, debounce, 오래된 결과 폐기는 백엔드 책임이다.
이 모듈에는 DB 연결, 학습 모델 로딩, MIDI 처리, 사용자별 상태 저장이 없다.

계약 기준은 [백엔드 PR #9](https://github.com/ClassicFy-Capstone/classicfy-backend/pull/9)의
`150987d8a2746b00888adc5874422e72f33e2776`과
[Notion API 명세](https://app.notion.com/p/API-424da1cd5d96800abebbe19f70625650)의 수정된 합집합 정책이다.
위 SHA는 초기 계약 검증의 기준이다. 이후 백엔드 PR #9는 2026-12-01 KST,
[Cold Start PR #10](https://github.com/ClassicFy-Capstone/classicfy-backend/pull/10)은
2026-12-02 KST에 각각 main에 병합됐다. 실제 서버 연동 결과는 아래 검증 기록을 참고한다.

## 설치와 실행

EC2 생성부터 Docker 실행·SSH 터널·백엔드 연결까지는
[EC2 배포 안내](../../../deploy/user-embeddings/README.md)를 참고한다.

저장소 루트에서 Python 3.12로 전용 환경을 만든다. 기존 학습용 requirements와 독립적이다.

```bash
python3.12 -m venv .venv-user-embeddings
.venv-user-embeddings/bin/python -m pip install -r requirements/api-test.txt
cd classicfy-ai
PYTHONPATH=src ../.venv-user-embeddings/bin/python -m uvicorn user_embeddings.api:app --host 127.0.0.1 --port 8001
```

서빙만 필요하면 `requirements/api.txt`를 설치한다. Windows에서는 가상환경의
`Scripts/python.exe`를 사용하고 PowerShell에서 `$env:PYTHONPATH="src"`를 설정한다.

- Health: `GET http://127.0.0.1:8001/health`
- Swagger: `http://127.0.0.1:8001/docs`
- OpenAPI: `http://127.0.0.1:8001/openapi.json`
- 백엔드 설정: `CLASSICFY_AI_SERVER_URL=http://127.0.0.1:8001` (같은 호스트에서 실행할 때)
- 현재 서버 간 인증은 구현하지 않았다. 위 명령은 로컬 접속용이며, 배포 시 인증·TLS·접속 범위를
  백엔드와 함께 확정해야 한다. 백엔드 PR #9도 인증 헤더를 보내지 않는다.

## HTTP 계약

`POST /user-embeddings/calculate`, `Content-Type: application/json`.

| 요청 | 의미 |
| --- | --- |
| `userID` | UUID 문자열; 응답에 그대로 반환 |
| `requestVersion` | 0 이상 정수; 증가시키지 않고 그대로 반환 |
| `abProfiles` | `{eraGroup, embedding}` 배열; 최대 3개, 시대 중복 금지 |
| `likes` | `{performanceID, compositionID, eraGroup, performanceEmbedding, createdAt}` 배열 |

시대는 `baroque`, `classical_transition`, `romantic_impressionist`다.
`abProfiles.embedding`은 고정된 최초 A/B 벡터이며 현재 사용자 벡터로 대체하면 안 된다.
좋아요는 A/B 완료 여부와 무관하게 모두 전달한다. 중복 performanceID는 거부하지만 같은 작품의
서로 다른 연주는 허용한다. ID의 실제 존재·작품 및 시대 대응 관계는 백엔드가 보장한다.

벡터는 숫자 64개, 유한값, 비영벡터, `abs(L2 norm - 1) <= 0.001`이어야 한다.
허용 오차 내 입력은 재정규화한다. 문자열 숫자·불리언·NULL·NaN·Infinity는 거부한다.
`createdAt`은 시간대가 있는 ISO-8601 문자열이며 내부에서는 UTC 시각으로 비교한다.
필수 필드 누락·알 수 없는 필드도 422로 거부한다.

응답은 감싸는 `data` 없이 최상위에 `userID`, `requestVersion`, `computedAt`, `eraEmbeddings`를 둔다.
`computedAt`은 계산 완료 UTC 시각이다. 시대별 항목은
`{eraGroup, embedding, likeCount, workCount, abWeight}`이며, 벡터를 두 자리로 반올림하지 않는다.
결과 시대는 **A/B 시대와 좋아요 시대의 합집합**이다. 배열 순서에 의존하지 말고 eraGroup으로 구분한다.
두 입력 모두 빈 배열이면 200과 빈 eraEmbeddings를 반환한다(백엔드는 보통 이 요청 자체를 생략한다).

| 상태 | 응답 |
| --- | --- |
| 전체 시대 계산 성공 | 200, CalculationResponse |
| 입력 위반 | 422, `{"detail":"invalid calculation request"}` |
| 중간 평균·최종 혼합 정규화 불가 | 422, `{"detail":"calculated vector cannot be normalized"}` |
| 예기치 않은 내부 오류 | 500, `{"detail":"internal calculation error"}` |

일부 시대만 성공한 결과는 반환하지 않는다. 입력 오류 응답에 제출된 벡터·사용자 값을 넣지 않는다.
Python API는 `CalculationRequest.model_validate(body)` 후 `calculate(request)`를 호출한다.
JSON 직렬화는 `response.model_dump(mode="json", by_alias=True)`로 한다.

## 계산 정책

1. 시대별로 독립 계산한다.
2. 같은 compositionID의 연주 벡터를 단순 평균한 뒤 L2 정규화한다. 작품 안에서는 시각별 가중치가 없다.
3. 작품의 시각은 현재 남아 있는 좋아요 중 가장 최근 createdAt이다.
4. 작품을 시각 내림차순, 동률이면 compositionID 문자열 오름차순으로 정렬한다.
5. `1, 0.95, 0.95², ...`로 작품 벡터의 가중평균을 구하고 정규화한다. 실제 경과 시간은 쓰지 않는다.
6. 아래 A/B 혼합 비중을 적용하고 정규화한다.

| A/B 초기값 | 좋아요 작품 수 | abWeight | 최종 계산 |
| --- | --- | --- | --- |
| 없음 | 0 | 해당 없음 | 시대 제외 |
| 없음 | 1 이상 | 0.0 | 좋아요 취향 |
| 있음 | 0 | 1.0 | A/B 초기값 |
| 있음 | 1 | 0.3 | A/B 30% + 좋아요 취향 70% |
| 있음 | 2 이상 | 0.0 | 좋아요 취향 |

likeCount는 연주 수, workCount는 해당 시대의 서로 다른 작품 수다. 같은 작품의 연주를 추가해도
작품 수는 증가하지 않는다. 취소·재등록 후에는 새 snapshot 전체로 다시 계산한다.
중간 평균 또는 혼합 결과의 L2 norm이 `1e-12` 이하이면 422로 처리한다.
백엔드는 좋아요 배열을 오래된 순서로 보낼 수 있으므로 전달 순서를 감쇠 순서로 사용하지 않는다.

## 검증

`classicfy-ai` 디렉터리에서:

```bash
PYTHONPATH=src ../.venv-user-embeddings/bin/python -m unittest discover -s tests/unit/user_embeddings -t tests -v
```

기존 전체 테스트를 학습용 `.venv`에서 실행하려면 그 환경에도
`requirements/api-test.txt`가 필요하다. 전용 환경에는 기존 모델 테스트의 Torch 등은 없다.

테스트는 직교 벡터의 해석적 정답, 작품별 정규화, 감쇠, A/B 복귀, 시대 분리, UTC 동률,
입력 순서 불변, 평균의 영벡터 임계값, 엄격한 입력 검증, HTTP 오류 및 사용자 동시 요청을 확인한다.

백엔드 checkout의 실제 요청 생성·응답 검증과 비교하려면:

```bash
PYTHONPATH=src ../.venv-user-embeddings/bin/python scripts/verify_user_embedding_backend_contract.py --backend-src /path/to/classicfy-backend/src
```

이 스크립트는 지정한 로컬 백엔드 Python 코드를 import한다. 세 시대의 A/B 유무와
작품 수 0/1/2를 조합한 216개 요청을 AI의 HTTP 계층으로 전달하고 백엔드 검증기로 확인한다.
실제 DB·외부 AI 서버에 접속하지 않는다. 별도 실행한 호환성 검증은 위 고정 SHA를 기준으로 기록한다.

2026-12-01 KST, Python 3.12 전용 환경에서 확인한 결과:

- 신규 단위·HTTP 테스트 45개 통과(실패·skip 없음).
- PR #9 고정 SHA의 실제 `schemas/ai.py`, `eras.py`, `schemas/catalog.py`로 216개 계약 조합 통과.
  백엔드 요청 생성 → AI ASGI HTTP 처리 → 백엔드 응답 검증이며 DB 저장 테스트는 아니다.
- 실제 Uvicorn을 loopback 임시 포트에 실행해 health·계산 200 응답·OpenAPI 조회 확인 후 종료.
- `pip check` 통과. HTTPX 기반 Starlette TestClient의 deprecation 경고 1종이 남아 있다.
- 기존 학습·데이터셋 전체 테스트는 이번 변경에서 재실행하지 않았다.

### 이후 수행한 실제 서버 연동 검증

다음은 백엔드 PR의 개발 환경 검증 기록이며, 위 216개 계약 조합과 구분한다.

- [백엔드 PR #9](https://github.com/ClassicFy-Capstone/classicfy-backend/pull/9):
  EC2의 실제 AI 서버를 SSH 터널로 연결했다. 독립 기준 계산과 17/17 일치했고,
  실제 Backend–AI–Supabase E2E 확인 항목 43/43을 통과했다.
- [Cold Start PR #10](https://github.com/ClassicFy-Capstone/classicfy-backend/pull/10):
  실제 Cold Start–AI–Supabase D0~D5 검증을 통과했고, AI 계산 요청 5/5이 성공했다.

실제 DB 연동 검증은 전용 계정의 바로크 시나리오를 대상으로 했다.
운영 통신 경로·인증·TLS, 지연 시간·부하, 실제 AI 장애·재시도와 추천 품질은 후속 검증 대상이다.

구현 참고: [Pydantic validators](https://docs.pydantic.dev/latest/concepts/validators/),
[FastAPI 오류 처리](https://fastapi.tiangolo.com/tutorial/handling-errors/).
