# Classicfy AI

클래식 피아노 연주의 해석 차이를 분석하고, 사용자의 취향에 가까운 연주를 찾기 위한 AI 파이프라인입니다.
같은 작품의 여러 연주를 비교하고, 다른 작품 사이의 표현 유사성을 탐색하며, A/B 선택과 좋아요를 사용자 취향 벡터로 연결합니다.

이 저장소에는 **MIDI·악보 전처리, 연주 특징 분석, 임베딩 학습, 청취 비교 도구, 사용자 취향 임베딩 API**가 있습니다.

- [Backend](https://github.com/ClassicFy-Capstone/classicfy-backend): 사용자·카탈로그·좋아요·Cold Start·DB 저장 및 AI 호출
- [Android](https://github.com/ClassicFy-Capstone/classicfy-android): 사용자 앱

## 주요 기능

| 영역 | 구현 내용 |
| --- | --- |
| 전처리 | ASAP·ATEPP 데이터 연결, MIDI 음표·페달 로딩, 악보–연주 정렬 및 MusicXML 맥락 구성 |
| 표현 특징 | Tempo, Rubato, Dynamics, Articulation, Pedaling 추출과 작품 공통 패턴 제거·정규화 |
| 임베딩 | 악보 조건부 공통 AE 사전학습, 시대별 G 거리 학습, 64차원 검색 벡터 생성 |
| 청취 비교 | A/X/Y 문항 구성, YouTube 대표구간 재생, 선택 후 결과 공개 및 응답 내보내기 |
| 사용자 취향 | 고정 A/B 초기값과 현재 좋아요 전체를 사용한 시대별 취향 임베딩 계산 |

## 전체 흐름

### 연주 임베딩 생성

```mermaid
flowchart LR
    A[ASAP / ATEPP<br/>악보·연주 MIDI] --> B[정렬·표현 특징 추출]
    B --> C[MusicXML 맥락 + 음표별 연주 특징]
    C --> D[공통 조건부 AE<br/>복원 사전학습]
    D --> E[시대별 모델<br/>G 거리 학습 + 보존항]
    E --> F[64차원 L2 정규화 임베딩]
    F --> G[같은 시대 내 유사도 검색·청취 비교]
```

### 사용자 취향 갱신

```mermaid
flowchart LR
    A[Android<br/>A/B 선택·좋아요] --> B[Backend<br/>현재 목록·고정 A/B 초기값 구성]
    B --> C[AI API<br/>시대별 취향 계산]
    C --> D[Backend<br/>요청 버전 확인·DB 저장]
```

연주 임베딩 생성에는 악보·MIDI와 학습 모델을 사용합니다.
사용자 취향 API는 이미 계산된 연주 임베딩을 집계하므로 GPU·모델 체크포인트·데이터셋 없이 실행할 수 있습니다.

## 최종 모델

MusicXML 악보 맥락과 음표별 연주 특징 R11을 입력받는 `NotePerformanceAutoencoder`를 사용합니다.
공통 AE를 복원 학습한 뒤 가중치를 세 시대 모델로 복사하고, 각 시대 안에서 표현 특징 기반 G 거리와 순서를 학습합니다.
대표구간의 윈도 잠재벡터를 관측 음표 수로 가중평균한 후 스타일 head와 L2 정규화를 적용합니다.

최종 대표구간 데이터는 **ATEPP 479작품·악장, 5,082개 구간**입니다. 원본 ATEPP 전수나 서로 다른 연주 5,082개를 뜻하지 않습니다.

| 시대 키 | 구분 | 작품·악장 | 대표구간 | 최종 G 기울기 상한 |
| --- | --- | ---: | ---: | ---: |
| `baroque` | 바로크 | 103 | 558 | 100% |
| `classical_transition` | 고전·고전–낭만 전환 | 132 | 2,303 | 50% |
| `romantic_impressionist` | 낭만·후기 낭만·인상주의 | 244 | 2,221 | 100% |

최종 시대별 추가 학습의 목적함수는 다음과 같습니다.

```text
L_final = λ_effective × L_G + 0.05 × L_z_anchor + 0.01 × L_head_shift
```

직접 복원 loss의 계수는 0이며, 현재 모델·배치의 복원 gradient를 G 기울기 상한의 기준으로 사용합니다.
전체·그룹·채널별 복원 오차, 잠재벡터 변화, 임베딩 분산과 유효 랭크를 보존 기준으로 확인했습니다.
검색에는 **같은 시대 그룹 내부의 64차원 단위 벡터 `e`**를 사용합니다.

- [모델 구조·입력·학습 및 추론 안내](classicfy-ai/src/embedding/ERA_NOTE_AE.md)
- [최종 G 상한 선택과 전체 자료 재학습 결과](classicfy-ai/analysis/era_g_budget/comparison.md)
- [분리된 test 평가 결과와 해석 범위](classicfy-ai/analysis/era_g_budget/test_comparison.md)
- [공통 AE·G loss 실험 보고서](classicfy-ai/analysis/era_g_loss_report/README.md)

## 빠른 시작: 사용자 취향 API

아래 명령은 macOS/Linux의 저장소 루트 기준이며, API 검증 환경은 **Python 3.12**입니다.
Windows 실행 방법과 전체 계약은 [API 안내](classicfy-ai/src/user_embeddings/README.md)에 있습니다.

### 설치 및 실행

```bash
python3.12 -m venv .venv-user-embeddings
.venv-user-embeddings/bin/python -m pip install -r requirements-user-embeddings.txt
PYTHONPATH=classicfy-ai/src .venv-user-embeddings/bin/python -m uvicorn user_embeddings.api:app --host 127.0.0.1 --port 8001
```

| 경로 | 용도 |
| --- | --- |
| `GET /health` | 프로세스 상태 확인 |
| `POST /user-embeddings/calculate` | 사용자 취향 임베딩 계산 |
| `/docs` | Swagger UI·요청 실행 |
| `/openapi.json` | OpenAPI 명세 |

실행 후 `http://127.0.0.1:8001/docs`에서 요청 모델을 확인할 수 있습니다.
별도 터미널에서 상태를 확인합니다.

```bash
curl --fail http://127.0.0.1:8001/health
```

### 요청·응답 계약

- 요청: `userID`, `requestVersion`, `abProfiles`, `likes`
- 좋아요 항목: `performanceID`, `compositionID`, `eraGroup`, `performanceEmbedding`, `createdAt`
- 응답: `userID`, `requestVersion`, `computedAt`, `eraEmbeddings`
- 시대별 결과: `eraGroup`, `embedding`, `likeCount`, `workCount`, `abWeight`

응답은 최상위 JSON이며 `data` wrapper를 사용하지 않습니다.
입력 벡터는 유한한 숫자 64개로 구성된 비영 단위 벡터여야 하며, 시간대가 포함된 좋아요 시각을 전달합니다.
입력 위반·정규화 불가 결과는 422, 예기치 않은 내부 오류는 500으로 처리합니다.

### 취향 계산 정책

1. 시대별로 독립 계산합니다. A/B 초기값이 있는 시대와 좋아요가 있는 시대의 합집합이 대상입니다.
2. 같은 작품의 좋아요 연주 벡터를 단순 평균한 뒤 L2 정규화합니다.
3. 작품 내 최신 좋아요 시각을 기준으로 작품을 정렬하고, 동률이면 `compositionID` 문자열 오름차순을 사용합니다.
4. 최신 작품부터 `1, 0.95, 0.95², ...`로 가중평균한 뒤 L2 정규화합니다.
5. 아래 정책으로 고정 A/B 초기값을 혼합하고 최종 정규화합니다.

| A/B 초기값 | 좋아요 작품 수 | 결과 |
| --- | --- | --- |
| 없음 | 0개 | 시대 제외 |
| 없음 | 1개 이상 | 좋아요 기반 취향 100% |
| 있음 | 0개 | A/B 초기값 100% |
| 있음 | 1개 | A/B 30% + 좋아요 기반 취향 70% 후 정규화 |
| 있음 | 2개 이상 | 좋아요 기반 취향 100% |

같은 작품의 서로 다른 연주를 좋아요 해도 작품 수는 1개입니다.
좋아요 취소·재등록 때는 현재 전체 목록으로 다시 계산합니다. 두 입력이 모두 비어 있으면 빈 `eraEmbeddings`를 반환합니다.

AI는 입력 검증과 계산을 담당하며 `userID`, `requestVersion`을 그대로 반환합니다.
백엔드는 DB 조회·저장·삭제, 버전 증가, debounce, 재시도와 오래된 응답 차단을 담당합니다.
API에서 사용하는 A/B 벡터는 최초 고정 초기값이며, 갱신된 사용자 취향 벡터로 대체하지 않습니다.

### 백엔드 연결 및 배포

백엔드가 같은 호스트에서 직접 실행될 때의 설정입니다.

```bash
export CLASSICFY_AI_SERVER_URL=http://127.0.0.1:8001
```

EC2 배포는 [Docker·Compose·SSH 터널 안내](deploy/user-embeddings/README.md)를 따릅니다.
개발 환경은 loopback 포트와 SSH 터널을 사용합니다. 백엔드를 컨테이너나 다른 서버에서 실행할 때는 해당 환경에서 접근 가능한 주소를 설정해야 합니다.
현재 AI API 자체의 서버 간 인증은 구현하지 않았으며, 운영 통신 경로·HTTPS·인증은 별도 구성 대상입니다.

## A/X/Y 청취 비교 실행

Python 표준 라이브러리로 서버를 실행합니다. 영상 재생에는 인터넷 연결이 필요합니다.
아래 두 도구는 모델과 문항 선정 조건이 다르므로 각 실행 안내를 확인합니다.

| 도구 | 구성 | 실행 안내 |
| --- | --- | --- |
| G 상한 완화판 | 최종 상한 모델의 임베딩 거리로 선정한 3/3/4문항 | [README](classicfy-ai/tools/ae_selected_era_listening_relaxed/README.md) |
| G·악보 구조 검수판 | G 유효성·거리 순서·악장 유형·악보 밀도를 함께 확인한 문항 | [README](classicfy-ai/tools/ae_selected_era_listening/README.txt) |

```bash
python3 classicfy-ai/tools/ae_selected_era_listening_relaxed/serve.py --port 8771
```

`http://localhost:8771/`에 접속합니다.
X/Y 선택 후 모델의 거리·순서를 공개하고, 응답을 JSON으로 내보낼 수 있습니다.
이 문항은 거리 차이와 조건을 기준으로 선정한 사례이며 전체 카탈로그의 무작위 평가 표본은 아닙니다.
영상의 재생 가능 여부와 구간 경계 검수 범위는 각 도구의 기록을 확인합니다.

## 학습·분석 환경과 데이터

연구 코드의 의존성은 루트 `requirements.txt`와 작업별 requirements 파일로 관리합니다.
ATEPP 처리에는 `requirements-atepp.txt`, 정렬 비교에는 `requirements-alignment.txt` 또는 `requirements-alignment-openvino.txt`를 함께 확인합니다.
학습·추론에 필요한 입력 준비와 실행 명령은 [모델 안내](classicfy-ai/src/embedding/ERA_NOTE_AE.md)와 [데이터 인계 안내](classicfy-ai/analysis/dataset_compatibility/README.md)를 따릅니다.

원본 데이터셋과 대용량 캐시는 기본적으로 저장소와 같은 상위 폴더의 `datasets/`에 둡니다.
모델 체크포인트와 최종 임베딩 배열도 별도로 준비해야 합니다.
일부 인계용 캐시는 Git LFS를 사용하므로 `.gitattributes`와 해당 작업의 인계 문서를 확인합니다.

## 검증

### API 테스트 실행

```bash
.venv-user-embeddings/bin/python -m pip install -r requirements-user-embeddings-test.txt
PYTHONPATH=classicfy-ai/src .venv-user-embeddings/bin/python -m unittest discover -s classicfy-ai/tests/unit/user_embeddings -t classicfy-ai/tests -v
```

전체 연구 코드의 테스트 방법과 실제 데이터 의존성은 [테스트 안내](classicfy-ai/tests/README.md)를 참고합니다.

### 개발·연동 단계의 검증 기록

| 범위 | 기록 | 근거 |
| --- | --- | --- |
| 사용자 취향 API | 단위·HTTP 테스트 45개, 백엔드 계약 조합 216개 통과 | [AI API PR #55](https://github.com/ClassicFy-Capstone/classicfy-ai/pull/55) |
| 실제 Backend–AI–Supabase | 계산 기준값 대조 17/17, E2E 확인 항목 43/43 통과 | [Backend PR #9](https://github.com/ClassicFy-Capstone/classicfy-backend/pull/9) |
| Cold Start 실연동 | D0~D5 통과, 실제 AI 계산 요청 5/5 성공 | [Backend PR #10](https://github.com/ClassicFy-Capstone/classicfy-backend/pull/10) |
| G 상한·모델 보존 | validation 상한 선택, 분리된 test 평가, 전체 자료 재학습 및 임베딩 재로딩 확인 | [모델 비교 PR #50](https://github.com/ClassicFy-Capstone/classicfy-ai/pull/50) |

위 수치는 각 개발 단계의 기록이며, 단일 전체 테스트 실행 결과를 합산한 수치가 아닙니다.
216개 계약 조합 검증은 DB에 접속하지 않습니다. 실제 DB 연동은 백엔드 측 검증 기록으로 구분합니다.
PR #50에는 Windows 심볼릭 링크 권한 문제로 HTTP 테스트 3개가 준비 단계에서 실패한 기록이 있습니다.

### 해석 범위와 후속 작업

- G는 관측 표현 특징에 기반한 대리 지표입니다. 복원·거리 지표와 실제 사용자 청취 선호는 구분합니다.
- 평가용 분할의 test 결과와 전체 자료로 재학습한 최종 모델의 진단을 구분합니다.
- 새로운 작품·다른 seed·실제 사용자에 대한 추천 품질 평가는 후속 작업입니다.
- 대량 좋아요·동시 요청·실제 AI 장애와 재시도·운영 인증 및 통신 경로 검증이 남아 있습니다.
- 현재 서빙 API의 범위는 사용자 취향 벡터 계산입니다. 추천 후보 생성·순위 API는 별도 구현 범위입니다.

## 저장소 구조

```text
.
├── README.md
├── requirements*.txt                # 연구·정렬·API 환경별 의존성
├── classicfy-ai/
│   ├── src/
│   │   ├── preprocessing/           # MIDI·데이터셋·악보 입력
│   │   ├── features/                # 표현 특징·정규화·분석
│   │   ├── embedding/               # 조건부 AE·시대별 임베딩
│   │   └── user_embeddings/         # FastAPI·취향 계산·요청/응답 검증
│   ├── scripts/                     # 전처리·학습·평가·보고서 생성
│   ├── analysis/                    # 실험 보고서·그림·집계 결과
│   ├── tools/                       # 청취 비교 도구
│   └── tests/                       # 단위·통합·HTTP 테스트
└── deploy/user-embeddings/           # Docker·Compose·EC2 배포 안내
```

## 문서 안내

| 주제 | 문서 |
| --- | --- |
| 전처리·표현 특징 | [전처리](classicfy-ai/src/preprocessing/README.md) · [표현 특징](classicfy-ai/src/features/README.md) |
| 데이터 확장·정렬 | [ATEPP 확장](classicfy-ai/analysis/atepp/README.md) · [정렬 비교](classicfy-ai/analysis/alignment_comparison/README.md) · [ASAP–ATEPP 인계](classicfy-ai/analysis/dataset_compatibility/README.md) |
| 최종 모델 | [시대별 AE](classicfy-ai/src/embedding/ERA_NOTE_AE.md) · [G 상한 선택](classicfy-ai/analysis/era_g_budget/comparison.md) |
| 초기 모델·실험 | [시계열 CNN](classicfy-ai/src/embedding/README.md) · [음표별 조건부 AE](classicfy-ai/src/embedding/NOTE_AUTOENCODER.md) · [G 프로필·Triplet](classicfy-ai/src/embedding/STYLE_TRIPLETS.md) |
| 분석 자료 전체 | [분석 목록](classicfy-ai/analysis/README.md) |
| API·배포 | [사용자 취향 API](classicfy-ai/src/user_embeddings/README.md) · [EC2 배포](deploy/user-embeddings/README.md) |

## 개발 규칙

- `main`: 검토된 결과를 반영하는 안정 브랜치
- `develop`: 기능을 통합하는 개발 브랜치
- 작업 브랜치: `feat/#이슈번호-title`, `fix/#이슈번호-title`, `refac/#이슈번호-title`
- 기능 PR은 `develop`을 대상으로 작성하고, 최종 통합은 `develop → main` PR로 반영합니다.
- 커밋 형식: `type/#이슈번호: 설명` (`feat`, `fix`, `docs`, `style`, `refactor`, `chore`, `ci`)
- Python 코드는 기존 모듈의 명명·타입·예외 처리 관례를 따릅니다.
- 이슈에는 목적·TODO·참고 사항을, PR에는 관련 이슈·요약·작업 내용·검증 방법과 한계를 적습니다.
- 데이터셋·대용량 실행 결과·자격 증명은 소스 변경과 분리하고 분석에는 입력·설정·재현 명령을 기록합니다.
