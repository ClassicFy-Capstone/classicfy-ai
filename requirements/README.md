# Python 의존성

설치 목적에 맞는 파일을 선택한다. 아래 명령은 저장소 루트에서 실행한다.
연구 환경과 사용자 취향 API 환경은 별도 가상환경으로 관리한다.

| 파일 | 용도 | 함께 필요한 목록 |
| --- | --- | --- |
| `research.txt` | MIDI·표현 특징 분석, PyTorch 모델 학습·평가 | 연구 환경의 기본 목록 |
| `atepp.txt` | ATEPP 처리, MusicXML·추가 분석 도구 | `research.txt` |
| `alignment.txt` | DualDTW·TheGlueNote 정렬 비교 | `research.txt`, `atepp.txt` |
| `alignment-openvino.txt` | Intel CPU/GPU용 선택적 OpenVINO 실행 | 정렬 환경에 추가 설치 |
| `api.txt` | FastAPI 사용자 취향 계산 서비스 | 독립 설치 |
| `api-test.txt` | 사용자 취향 API 단위·HTTP 테스트 | 내부에서 `api.txt` 포함 |

## 사용자 취향 API

Python 3.12로 검증한 경량 환경이다. 모델 학습 패키지와 데이터셋은 필요하지 않다.

```bash
python3.12 -m venv .venv-user-embeddings
.venv-user-embeddings/bin/python -m pip install -r requirements/api.txt
```

테스트까지 실행할 때는 다음 목록을 설치한다. 실행용 목록을 따로 설치할 필요는 없다.

```bash
.venv-user-embeddings/bin/python -m pip install -r requirements/api-test.txt
```

실행·테스트 명령과 요청 계약은 [API 안내](../classicfy-ai/src/user_embeddings/README.md),
컨테이너 배포는 [EC2 배포 안내](../deploy/user-embeddings/README.md)를 참고한다.
Docker 이미지와 배포 묶음에는 `api.txt`만 포함한다.

## 연구·ATEPP 환경

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements/research.txt -r requirements/atepp.txt
```

ASAP 특징 분석과 초기 시계열 실험 등 ATEPP 도구가 필요 없는 작업은
`requirements/research.txt`만 설치할 수 있다. 데이터와 모델별 실행 조건은
[데이터 인계](../classicfy-ai/analysis/dataset_compatibility/README.md)와
[시대별 모델 안내](../classicfy-ai/src/embedding/ERA_NOTE_AE.md)를 확인한다.

## 정렬 비교 환경

연구·ATEPP 환경에 정렬 패키지를 추가한다.

```bash
.venv/bin/python -m pip install -r requirements/alignment.txt
```

Intel 가속 경로가 필요한 환경에서만 OpenVINO 목록을 추가한다.

```bash
.venv/bin/python -m pip install -r requirements/alignment-openvino.txt
```

실행 옵션과 검증 범위는 [정렬 비교 보고서](../classicfy-ai/analysis/alignment_comparison/README.md)를 참고한다.

## 관리 방법

- 파일의 패키지 버전은 기존 검증 환경의 고정값을 유지한다.
- API에 필요한 패키지는 `api.txt`, 테스트에만 필요한 패키지는 `api-test.txt`에 기록한다.
- `-r api.txt` 같은 내부 참조는 이 폴더를 기준으로 해석된다.
- 버전을 바꾸면 해당 환경의 테스트와 배포 경로를 확인하고 검증 환경을 함께 기록한다.
- 과거 분석의 provenance에 기록된 파일명·해시는 당시 입력 기록으로 보존한다.
