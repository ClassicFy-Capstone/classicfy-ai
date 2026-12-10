# EC2에 사용자 임베딩 API 배포하기

현재 서비스는 이미 계산된 연주 임베딩을 받아 사용자 취향 벡터를 집계한다.
CPU로 실행하며 GPU, 학습 체크포인트, MIDI 데이터셋, Supabase 자격 증명은 필요하지 않다.
추천 순위 API는 아직 이 컨테이너에 포함되어 있지 않다.

호출 경로는 `Android → Backend → AI API → Backend의 DB 저장`이다.
AI API의 사용자 인증·snapshot 작성은 Backend가 책임진다.
초기 검증에서는 AI EC2의 8001 포트를 loopback에만 게시하고 SSH 터널로 연결한다.

## 1. EC2 생성 (사용자가 AWS 콘솔에서 수행)

신규 개발 서버의 시작 구성 제안이며 처리량·성능을 측정한 권장 사양은 아니다.

| 항목 | 시작 설정 |
| --- | --- |
| 리전 | 백엔드와 같은 리전. 아직 없으면 서울 ap-northeast-2 |
| 이름 | classicfy-ai-dev |
| AMI | Canonical의 Ubuntu Server 24.04 LTS, x86_64 |
| 인스턴스 | t3.small (2 vCPU, 2 GiB), CPU Credit은 개발 용도에 맞춰 확인 |
| 저장소 | 암호화된 gp3 20 GiB |
| 키 페어 | 새 키 또는 본인 소유 키. PEM 파일은 로컬에 보관 |
| 네트워크 | 인터넷 게이트웨이 경로가 있는 퍼블릭 서브넷, 퍼블릭 IPv4 할당 |
| 인바운드 | SSH TCP 22, 소스는 접속할 본인 공인 IP/32 |
| 8001 포트 | 초기 단계에는 인바운드 규칙을 추가하지 않음 |
| 아웃바운드 | 기본 아웃바운드로 패키지·컨테이너 다운로드 허용 |

EC2 콘솔에서 인스턴스 시작 → 위 항목 선택 → 비용·구성 확인 후 시작한다.
프리 티어 적용을 가정하지 않는다. 인스턴스·EBS·퍼블릭 IPv4 비용은 시작 전 콘솔에서 확인한다.
이 작업의 로컬 파일 준비는 AWS 리소스를 만들지 않는다.

참고: [T3 사양](https://aws.amazon.com/ec2/instance-types/t3/),
[AWS 보안 그룹 규칙](https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/security-group-rules-reference.html).

## 2. SSH 접속

Mac 터미널에서 키 경로와 EC2 퍼블릭 IP를 실제 값으로 바꾼다.

```bash
chmod 400 /path/to/classicfy-ai.pem
ssh -i /path/to/classicfy-ai.pem ubuntu@EC2_PUBLIC_IP
```

처음 접속하면 SSH 호스트 키를 확인한다. 키나 AWS 자격 증명을 코드·채팅에 붙여 넣지 않는다.
접속 실패 시 인스턴스 상태 검사, 퍼블릭 IP, 본인 IP의 22번 허용, 사용자명 ubuntu를 확인한다.
AWS 콘솔 연결을 쓸 경우 [EC2 Instance Connect 연결 요건](https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/ec2-instance-connect-methods.html)을 별도로 확인한다.

## 3. Docker Engine과 Compose 설치

다음은 새 Ubuntu 서버 안에서 실행한다. 기존 서버에 Docker가 설치되어 있으면 먼저
`sudo docker version`과 `sudo docker compose version`으로 확인한다.
설치 방법은 [Docker 공식 Ubuntu 안내](https://docs.docker.com/engine/install/ubuntu/)를 따른다.

```bash
sudo apt update
sudo apt install -y ca-certificates curl
sudo install -m 0755 -d /etc/apt/keyrings
sudo curl -fsSL https://download.docker.com/linux/ubuntu/gpg -o /etc/apt/keyrings/docker.asc
sudo chmod a+r /etc/apt/keyrings/docker.asc
sudo tee /etc/apt/sources.list.d/docker.sources > /dev/null <<EOF
Types: deb
URIs: https://download.docker.com/linux/ubuntu
Suites: $(. /etc/os-release && echo "${UBUNTU_CODENAME:-$VERSION_CODENAME}")
Components: stable
Architectures: $(dpkg --print-architecture)
Signed-By: /etc/apt/keyrings/docker.asc
EOF
sudo apt update
sudo apt install -y docker-ce docker-ce-cli containerd.io docker-buildx-plugin docker-compose-plugin
sudo systemctl enable --now docker
sudo docker run --rm hello-world
sudo docker compose version
```

## 4. 배포 묶음 전송

API 실행에 필요한 소스와 배포 설정만 묶어 전송한다.
로컬 저장소 루트에서 생성한다(모델·분석 산출물·.env·Git 이력·키는 포함하지 않음).

```bash
.venv/bin/python deploy/user-embeddings/build_bundle.py
scp -i /path/to/classicfy-ai.pem dist/user-embeddings/classicfy-ai-deploy.tar.gz dist/user-embeddings/classicfy-ai-deploy.tar.gz.sha256 ubuntu@EC2_PUBLIC_IP:~/
```

EC2 터미널에서:

```bash
sha256sum -c classicfy-ai-deploy.tar.gz.sha256
tar -xzf classicfy-ai-deploy.tar.gz
cd classicfy-ai-deploy/deploy/user-embeddings
cp .env.example .env
sudo docker compose config
sudo docker compose up -d --build --wait --wait-timeout 120
sudo docker compose ps
curl --fail http://127.0.0.1:8001/health
```

`{"status":"ok"}`가 반환되면 API 프로세스가 응답하는 것이다.
빌드는 EC2에서 실행하므로 Mac의 ARM CPU에서 빌드한 이미지를 x86 EC2로 옮기는 문제가 없다.
컨테이너는 비루트 사용자, 읽기 전용 파일시스템, loopback 포트 게시로 실행한다.
`restart: unless-stopped`는 프로세스 종료·호스트 재시작 시 복구용이다.
healthcheck의 unhealthy 판정 자체만으로 Docker가 자동 재시작하지는 않는다.

## 5. 로컬에서 API와 Swagger 확인

Mac에서 별도 터미널을 열고 아래 SSH 연결을 유지한다.

```bash
ssh -i /path/to/classicfy-ai.pem -N -o ExitOnForwardFailure=yes -o ServerAliveInterval=30 -L 127.0.0.1:8001:127.0.0.1:8001 ubuntu@EC2_PUBLIC_IP
```

이제 Mac 브라우저의 `http://127.0.0.1:8001/docs`는 EC2의 AI API로 연결된다.
로컬 8001이 이미 사용 중이면 왼쪽 포트만 18001로 바꾸고 접속 URL도 18001로 바꾼다.
터널을 연 컴퓨터에서 다음 요청으로 실제 계산을 확인한다.

```bash
python3 - <<'PY'
import json
import urllib.request

body = {
    "userID": "550e8400-e29b-41d4-a716-446655440000",
    "requestVersion": 1,
    "abProfiles": [],
    "likes": [{
        "performanceID": "smoke-performance",
        "compositionID": "smoke-composition",
        "eraGroup": "baroque",
        "performanceEmbedding": [1.0] + [0.0] * 63,
        "createdAt": "2026-12-01T00:00:00Z",
    }],
}
request = urllib.request.Request(
    "http://127.0.0.1:8001/user-embeddings/calculate",
    data=json.dumps(body).encode(), headers={"Content-Type": "application/json"},
)
with urllib.request.urlopen(request, timeout=15) as response:
    result = json.load(response)
    assert response.status == 200
    assert result["requestVersion"] == 1
    assert result["eraEmbeddings"][0]["abWeight"] == 0.0
    print(json.dumps(result, ensure_ascii=False, indent=2))
PY
```

이 요청은 합성 벡터를 사용하는 AI 단독 smoke이며 DB를 변경하지 않는다.

## 6. 백엔드 연결

[백엔드 PR #9](https://github.com/ClassicFy-Capstone/classicfy-backend/pull/9)의
AI 연동 코드는 2026-12-01 KST에 백엔드 main에 병합됐다.
해당 변경이 포함된 백엔드 코드로 실행한다.

백엔드가 터널을 연 컴퓨터에서 직접 실행 중이면 시작 환경에 아래 값을 넣고 재시작한다.

```bash
export CLASSICFY_AI_SERVER_URL=http://127.0.0.1:8001
```

PowerShell에서는 `$env:CLASSICFY_AI_SERVER_URL="http://127.0.0.1:8001"`이다.
다른 팀원의 컴퓨터에서 백엔드를 실행한다면 그 컴퓨터에서도 접속 권한·SSH 터널이 필요하다.
본인의 개인 PEM을 공유하는 대신 각 담당자에게 별도 SSH 접근 권한을 부여한다.
백엔드가 Docker 안에 있으면 127.0.0.1은 그 컨테이너 자신이므로 이 값을 그대로 사용할 수 없다.
같은 Docker 네트워크의 서비스 이름 또는 접근 가능한 EC2 private IP를 사용해야 한다.

공동 검증 흐름은 실제 좋아요 변경 → debounce → AI 200 → 백엔드 검증 → DB 저장이다.
백엔드 PR #9에는 SSH 터널을 통한 실제 Backend–AI–Supabase E2E 확인 항목
43/43 통과 기록이 있다. AI의 health 응답만 확인한 경우에는 이 전체 흐름을 검증한 것으로 보지 않는다.

## 7. 백엔드도 EC2로 배포된 이후

두 서버가 같은 VPC에서 통신할 수 있다면 SSH 터널 대신 private IP를 사용한다.

1. AI EC2 보안 그룹의 TCP 8001 소스를 백엔드 보안 그룹으로 한정한다.
2. AI 서버의 `.env`에서 `AI_BIND_ADDRESS`를 AI EC2의 실제 private IPv4로 바꾼다.
3. AI 서버에서 `sudo docker compose up -d --wait`로 포트 매핑을 갱신한다.
4. 백엔드에 `CLASSICFY_AI_SERVER_URL=http://AI_PRIVATE_IP:8001`을 설정한다.
5. 백엔드 서버에서 AI health와 실제 요청을 확인한다.

외부 인터넷에 제공할 경우 HTTPS와 서버 간 인증을 먼저 구현하고 백엔드 호출도 함께 변경해야 한다.
현재 API는 Supabase 사용자 Access Token을 받거나 검증하는 공개 앱용 API가 아니다.

## 운영 명령과 검증 범위

모두 EC2의 `classicfy-ai-deploy/deploy/user-embeddings`에서 실행한다.

```bash
sudo docker compose logs --tail=100 ai
sudo docker compose restart ai
sudo docker compose down
```

새 버전은 이전 배포 디렉터리를 보존하고 새 묶음을 별도 디렉터리에 풀어 검증한 뒤 교체한다.
EC2 Stop 이후에도 EBS 등의 비용은 남을 수 있다. 실습 종료 후 자원 수명은 AWS 콘솔에서 관리한다.

초기 가이드 작성 시에는 로컬 Docker·AWS CLI가 없어 컨테이너 빌드·EC2 실행을 검증하지 않았다.
이후 EC2 배포와 SSH 터널 연결을 진행했으며, 검증 기록은 다음과 같다.

- AI 저장소: 단위·HTTP 45개, 백엔드 계약 조합 216개 및 실제 Uvicorn loopback 검증 통과.
- [백엔드 PR #9](https://github.com/ClassicFy-Capstone/classicfy-backend/pull/9):
  EC2의 실제 AI 알고리즘 17/17, Backend–AI–Supabase E2E 확인 항목 43/43 통과.
- [Cold Start PR #10](https://github.com/ClassicFy-Capstone/classicfy-backend/pull/10):
  실제 Cold Start–AI–Supabase D0~D5 통과, AI 계산 요청 5/5 성공.

실제 DB 연동은 전용 계정의 바로크 시나리오에서 검증했다.
운영 통신 경로·인증·TLS·부하 및 실제 AI 장애·재시도는 별도 검증 대상이다.
새 배포 묶음을 만들 때에는 파일 목록과 묶음에서 불러온 API 응답을 다시 확인한다.
