# 13.SEOHYEON Analyzer (PoC)

아이스하키 중계 영상에서 사람을 식별해 사람별 등장 구간 태그를 만드는
분석기의 PoC다. 설계 기준은 `docs/` 아래 문서를 본다.

- 전체 스펙: `docs/13_SEOHYEON_Hockey_Video_AI_Master_Spec_v2_2026-12-14.html`
- 선수 분류 계획: `docs/plans/2026-12-19-player-classification-plan.md`

## 실행 환경

Linux, macOS, Windows에서 같은 코드로 실행한다. Python 3.11 또는 3.12가
필요하다. 운영체제에 묶이는 기능은 쓰지 않는다.

| 운영체제 | 확인 상태 |
|---|---|
| Linux (x86_64) | 테스트 통과 확인 |
| macOS (arm64) | 테스트 통과 확인 (2026-12-19, Python 3.12.16) |
| Windows | 미확인. 위와 같다 |

## 설치

Linux / macOS:

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest
```

Windows (PowerShell):

```powershell
py -3.12 -m venv .venv
.venv\Scripts\pip install -r requirements.txt
.venv\Scripts\python -m pytest
```

### uv로 설치하기

`python3.12` 명령이 없는 기기에서는 [uv](https://docs.astral.sh/uv/)로
Python까지 한 번에 받을 수 있다. macOS(arm64)에서 확인했다.

uv 설치:

| 운영체제 | 명령 |
|---|---|
| macOS (Homebrew) | `brew install uv` |
| Windows | `winget install astral-sh.uv` |
| 그 밖 | uv 문서의 설치 안내를 따른다 |

Linux / macOS:

```bash
uv python install 3.12
uv venv --seed --python 3.12 .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest
```

Windows (PowerShell):

```powershell
uv python install 3.12
uv venv --seed --python 3.12 .venv
.venv\Scripts\pip install -r requirements.txt
.venv\Scripts\python -m pytest
```

`--seed`는 가상환경에 pip을 넣는 선택 항목이다. 빼면 `.venv/bin/pip`이
없어 위 명령이 동작하지 않는다.

`.venv`는 기기마다 새로 만든다. 다른 기기에서 복사해 온 `.venv`는
동작하지 않으므로 `uv venv`에 `--clear`를 붙여 다시 만든다.

`requirements.txt`의 버전에 맞는 설치 파일이 없다는 오류가 나면 해당
줄의 버전 고정(`==...`)을 지우고 다시 설치한다.

## 폴더 구성

| 경로 | 내용 |
|---|---|
| `seohyeon_analyzer/` | 분석 코드 |
| `tests/` | 테스트. 영상은 테스트가 직접 만들어 쓴다 |
| `configs/` | 경기별 설정 파일. `example_match.yaml`을 복사해 쓴다 |
| `data/` | 내려받은 영상과 중간 결과. 저장소에 넣지 않는다 |
| `models/` | 모델 가중치 파일. 저장소에 넣지 않는다 |
| `tools/` | 준비용 도구. 등번호 모델을 ONNX로 바꾸는 도구가 있다 |

## 현재 구현된 것

| 모듈 | 내용 |
|---|---|
| `frame_source.py` | 영상 파일에서 프레임과 시각을 읽는다. 표본 추출, 구간 지정, 영상 영역 잘라내기 |
| `video_area.py` | 위아래·좌우 검은 띠를 뺀 실제 영상 영역을 찾는다 |
| `match_config.py` | 경기별 설정(영상, YouTube 시각 차이, 영상·점수판 영역, 팀 색, 로스터) 읽기와 검증 |
| `geometry.py` | 화면 영역 사각형 |
| `youtube_link.py` | YouTube 주소에서 영상 ID 뽑기, 재생 시각이 붙은 주소 만들기 |
| `match_lookup.py` | YouTube 주소로 경기 설정과 영상 파일 찾기, 설정 자동 생성, 프레임 입력 열기, 미리보기 이미지 |
| `youtube_download.py` | YouTube 주소의 영상을 `data/`에 내려받기(yt-dlp) |
| `__main__.py` | 명령줄 실행. 주소의 영상을 받아 상태를 확인한다 |
| `models.py` | 모델 가중치 파일 받기와 내용 확인(SHA-256), 이용조건 표 |
| `person_detector.py` | S1 사람 검출. YOLOX ONNX 모델, 화면을 나눠 먼 사람까지 찾는다 |
| `ice_mask.py` | S2 경기 인원 필터. 빙판 영역 찾기, 발 아래가 빙판인지로 빙판 위 여부 판정 |
| `scene.py` | S0 장면 유형. 색 분포 변화로 컷 찾기, wide/close/other 분류 |
| `m1.py` | M1 실행. 위 세 단계를 영상 구간에 돌려 JSON과 확인용 이미지를 쓴다 |
| `tracker.py` | S3 Tracking. ByteTrack으로 프레임별 박스를 이어 Track 조각을 만든다 |
| `camera_motion.py` | 카메라 움직임 추정. Track의 예측 위치를 카메라가 움직인 만큼 옮긴다 |
| `m2.py` | M2 실행. M1 위에 Tracking을 돌려 Track 목록과 확인용 이미지를 쓴다 |
| `team.py` | S5 팀 분류. Track의 상의 색을 세 묶음(두 팀, 그 외)으로 나누고 프레임 투표로 정한다 |
| `jersey.py` | S6 등번호 인식. 등 부분을 잘라 번호를 읽고 Track 안에서 가중 투표한다 |
| `identity.py` | S7 신원 확정과 S8 사람별 태그. 같은 번호·이어지는 Track을 한 사람으로 묶고 등장 구간을 만든다 |
| `m5.py` | M3~M5 실행. M2 위에 팀 분류, 등번호 인식, 묶기를 돌려 사람 목록을 쓴다 |
| `edits.py` | 사람이 직접 지정한 팀·번호. 수정 내용을 따로 저장하고 사람 목록에 반영한다 |
| `run.py` | 한 번에 실행. 영상 받기부터 재생 화면까지 차례로 돌린다 |
| `viewer.py`, `viewer_template.html` | 사람별 재생 화면. 분석 결과를 재생기와 사람 목록으로 보여 준다 |

## YouTube 주소로 분석하기

YouTube 주소를 넣으면 영상을 내려받아 분석 입력으로 쓴다.

```bash
.venv/bin/python -m seohyeon_analyzer "https://youtu.be/c24OipW5j-M" \
  --preview data/preview --out data/summary.json
```

내려받기에는 자바스크립트 실행 환경(node 또는 deno)이 설치되어 있어야
한다. yt-dlp가 YouTube 주소를 푸는 데 쓴다. 없으면 받는 도중 403 오류가
난다. macOS는 `brew install node`, Windows는
`winget install OpenJS.NodeJS.LTS`로 설치한다.

이 명령이 하는 일:

1. 주소에서 영상 ID를 뽑아 `configs/`에서 `video.youtube_id`가 같은
   경기 설정을 찾는다. 없으면 `configs/<영상 ID>.yaml`을 만든다. 팀
   이름, 색, 로스터는 이 파일에 직접 채운다.
2. 설정의 `video.path`에 영상 파일이 없으면 YouTube에서 내려받는다.
   소리 없는 영상만 받고, H.264 1080p를 먼저 고른다. 이미 있으면 받지
   않는다.
3. 영상 요약(길이, 크기, 초당 프레임 수)을 JSON으로 낸다. `--preview`를
   주면 영상 전체에서 고르게 뽑은 프레임을 이미지로 쓰고, 그 프레임에서
   찾은 영상 영역(검은 띠 제외)을 요약에 넣는다.

| 선택 항목 | 내용 |
|---|---|
| `--no-download` | 설정을 만들거나 영상을 받지 않고 확인만 한다 |
| `--max-height 720` | 받을 영상의 최대 세로 크기. 기본 1080 |
| `--preview 폴더` | 미리보기 이미지를 쓸 폴더 |
| `--preview-count 6` | 미리보기 프레임 수 |
| `--out 파일` | 요약을 쓸 JSON 파일. 없으면 화면에 낸다 |
| `--configs 폴더` | 경기별 설정 폴더. 기본 `configs` |

종료 값은 0 정상, 1 영상 파일 없음(`--no-download`일 때), 2 주소가
틀렸거나 경기 설정 없음, 3 내려받기 실패다. 받는 주소 형태는
`watch?v=`, `youtu.be/`, `/live/`, `/shorts/`, `/embed/`와 11자 영상
ID다.

내려받은 영상의 취급:

- PoC 내부 검증에만 쓴다. `data/` 아래에만 두고 저장소에 넣거나 밖으로
  내보내지 않는다. 영상을 잘라 만든 파일을 제공하지 않는다.
- 서비스에 넣기 전에 YouTube 이용조건과 권리자 허락을 따로 검토해야
  한다(스펙 15번·18번).
- 주최 측·촬영자에게서 받은 원본 파일이 있으면 설정의 `video.path`
  위치에 두면 된다. 그 파일을 그대로 쓰고 내려받지 않는다. 원본이
  YouTube 영상과 시작 시각이 다르면 `video.youtube_offset_sec`를 적는다.

코드에서 쓸 때:

```python
from seohyeon_analyzer.match_lookup import (
  find_match_config,
  open_match_source,
)
from seohyeon_analyzer.youtube_download import download_source_video

config = find_match_config("https://youtu.be/c24OipW5j-M", "configs")
download_source_video(config)  # 파일이 있으면 아무것도 하지 않는다
source = open_match_source(config, sample_fps=5)
for frame in source.frames():
  link = config.youtube_url_at(frame.time_sec)  # 그 장면의 재생 주소
```

## M1 실행 (장면 유형, 사람 검출, 경기 인원 필터)

영상을 먼저 받아 둔 뒤(위 절) 구간을 지정해 돌린다. 로스터와 팀 색은
이 단계에서 쓰지 않는다.

```bash
.venv/bin/python -m seohyeon_analyzer.models     # 모델 받기 (최초 1회)
.venv/bin/python -m seohyeon_analyzer.m1 "https://youtu.be/c24OipW5j-M" \
  --start 600 --end 900
```

결과는 `data/m1/<경기 ID>/`에 쓴다.

| 파일 | 내용 |
|---|---|
| `m1_result.json` | 프레임별 사람 박스·검출 점수·빙판 위 여부(`on_ice`/`off_ice`/`unknown`)·장면 유형·YouTube 재생 주소, 컷 단위 구간, 단계별 요약 수치 |
| `overlay/*.jpg` | 확인용 이미지. 초록 박스는 빙판 위, 빨강은 빙판 밖, 노랑은 미판정, 파란 선은 빙판 경계, 회색 상자는 점수판 영역 |

| 선택 항목 | 내용 |
|---|---|
| `--start`, `--end` | 처리할 구간(초). 없으면 처음부터 끝까지 |
| `--fps 2` | 초당 처리할 프레임 수 |
| `--overlay-every 10` | 표본 프레임 몇 장마다 확인용 이미지를 쓸지. 0이면 쓰지 않는다 |
| `--model yolox_s` | 사람 검출 모델. 기본 `yolox_m`. `yolox_s`는 빠르고 덜 정확하다 |
| `--no-tiles` | 화면을 나누지 않고 통째로 검출한다. 빠르지만 먼 사람을 놓친다 |
| `--out 폴더` | 결과 폴더 |

각 단계가 하는 일:

- S1 사람 검출: 전체 화면 한 번, 가로로 겹치게 나눈 조각마다 한 번씩
  검출해 합친다. 점수판 영역 안의 박스는 버린다.
- S2 경기 인원 필터: 밝고 채도가 낮은 큰 영역을 빙판으로 보고, 사람
  박스의 발 바로 아래가 빙판이면 `on_ice`다. 발이 화면 아래로 잘렸거나
  빙판 경계에 걸리면 `unknown`이다.
- S0 장면 유형: 이웃 프레임의 색 분포가 크게 바뀌면 컷으로 나눈다.
  빙판이 거의 없으면 `other`, 빙판 위 사람이 화면에 크게 잡히면
  `close`, 나머지는 `wide`다.

M1의 한계:

- 정답 라벨이 없어 정확도(precision/recall, 장면 유형 정확도)는 재지
  못했다. 요약 수치는 검출 수와 비율뿐이다. 기준값은 초기값이다.
- 리플레이 판별과 점수판의 피리어드·경기 시계 읽기는 하지 않는다.
- 다른 선수에게 발이 가려진 선수, 골대 안의 골리는 `off_ice`로 잘못
  나올 수 있다. Tracking(M2) 뒤에 Track 전체의 비율로 다시 판정한다.
- 처리 속도는 M 계열 Mac에서 초당 약 18장이다(`yolox_m`, 화면 나누기
  사용, CoreML 가속). 가속 실행기가 없는 기기에서는 CPU로 돌고 초당
  약 1.4장이다.

모델 이용조건: YOLOX(Megvii-BaseDetection/YOLOX)의 코드와 가중치는
Apache-2.0이다. COCO 2017로 학습되었고, COCO 주석은 CC BY 4.0, 사진은
Flickr 이용조건을 따른다.

## M2 실행 (Tracking)

사람마다 Track 조각을 만든다. Track 하나는 한 사람이 화면에 이어서
잡힌 구간이다.

```bash
.venv/bin/python -m seohyeon_analyzer.m2 "https://youtu.be/c24OipW5j-M" \
  --start 600 --end 900
```

결과는 `data/m2/<경기 ID>/`에 쓴다.

| 파일 | 내용 |
|---|---|
| `m2_result.json` | Track 목록(시작·끝 시각, 빙판 위 비율, 프레임별 박스), 컷 단위 구간, 요약 수치 |
| `overlay/*.jpg` | 확인용 이미지. 박스와 Track 번호. 빙판 위는 굵은 선, 그 밖은 가는 선 |

| 선택 항목 | 내용 |
|---|---|
| `--start`, `--end` | 처리할 구간(초) |
| `--fps 10` | 초당 처리할 프레임 수. 낮으면 Track이 자주 끊긴다 |
| `--overlay-every 50` | 표본 프레임 몇 장마다 확인용 이미지를 쓸지 |
| `--model`, `--no-tiles`, `--out` | M1과 같다 |

방법과 한계:

- ByteTrack을 쓴다. 점수가 높은 박스를 먼저 짝짓고, 남은 Track에
  점수가 낮은 박스를 붙인다. 카메라가 움직인 만큼 예측 위치를 옮긴다.
- 놓친 Track은 1초까지만 기다린다. 확신 없는 연결은 끊어 두고 뒤
  단계에서 번호·팀 근거로 묶기 위해서다. 컷 경계와 `other` 화면에서는
  모든 Track을 끊는다.
- 빙판 밖으로 판정된 박스도 Tracking에 넣고, Track 전체에서 빙판
  위였던 비율이 절반 이상이면 빙판 위 Track으로 본다.
- Track은 "한 사람"이 아니다. 같은 선수가 화면에서 나갔다 들어오거나
  가려지면 다른 Track이 된다. 참고 영상 5분 구간에서 빙판 위 Track이
  500~600개, 길이 중앙값이 2~3초였다. 같은 선수의 Track을 묶는 것은
  팀 분류와 등번호 인식 뒤(S7)의 일이다.
- 정답 라벨이 없어 ID 바뀜 횟수는 재지 못했다.

## 한 번에 실행하기

주소 하나로 영상 받기, 분석, 재생 화면까지 이어서 실행한다.

```bash
.venv/bin/python -m seohyeon_analyzer.run "https://youtu.be/gpQ2iJriMJM" \
  --start 1200 --end 1500
```

경기 설정이 없으면 만들고, 영상과 사람 검출 모델이 없으면 받고,
M5까지 분석한 뒤 `http://127.0.0.1:8765/`에 사람별 재생 화면을 띄운다.
등번호 모델(`models/parseq.onnx`)은 미리 만들어 두어야 한다(아래
"등번호 모델 준비"). 없으면 `--no-numbers`로 번호 없이 돌릴 수 있다.

| 선택 항목 | 내용 |
|---|---|
| `--start`, `--end` | 분석할 구간(초). 없으면 영상 전체 |
| `--no-numbers` | 등번호를 읽지 않는다 |
| `--no-viewer` | 분석만 하고 재생 화면을 띄우지 않는다 |
| `--port 8765` | 재생 화면 서버 번호 |

같은 경기를 다시 실행하면 이전 분석 결과(`data/m5/<경기 ID>/`)를
덮어쓴다. 초당 약 10장을 처리하므로 영상 5분에 5분쯤 걸린다
(macOS, CoreML 가속 기준).

## M3~M5 실행 (팀 분류, 등번호 인식, 같은 사람 묶기)

Track 조각을 "사람"으로 묶는다. M2까지 한 번에 다시 돌리면서 프레임
마다 상의 색과 등번호를 뽑는다.

```bash
.venv/bin/python -m seohyeon_analyzer.m5 "https://youtu.be/gpQ2iJriMJM" \
  --start 1200 --end 1500
```

결과는 `data/m5/<경기 ID>/m5_result.json`이다. M2 결과에 Track별
팀·번호(`team`, `number`, `number_status`, `number_votes`)와 사람
목록(`people`)이 더해진다. 등번호를 읽으려면 `models/parseq.onnx`가
있어야 한다(아래 "등번호 모델 준비").

### 등번호 모델 준비

등번호는 PARSeq 글자 인식 모델로 읽는다. 공개된 ONNX 파일이 없어
가중치를 받아 직접 바꾼다. 바꾸는 데에만 PyTorch가 필요하므로
분석기의 `.venv`와 다른 환경에서 한 번만 한다.

```bash
uv venv --python 3.12 /tmp/parseq-tool
uv pip install --python /tmp/parseq-tool/bin/python \
  torch timm onnx onnxruntime nltk
git clone --depth 1 https://github.com/baudm/parseq /tmp/parseq
# 가중치: github.com/baudm/parseq 릴리스의 parseq-bb5792a6.pt
/tmp/parseq-tool/bin/python tools/export_parseq_onnx.py \
  --parseq-dir /tmp/parseq --weights <받은 가중치 파일> \
  --out models/parseq.onnx --license "Apache-2.0"
```

도구는 바꾼 파일이 원래 모델과 같은 값을 내는지 확인하고 차이를
찍는다. 가중치 파일은 값만 읽는 방식(`weights_only`)으로만 연다.

- 이용조건: PARSeq 코드와 가중치는 Apache-2.0이다. 학습 데이터는 공개
  글자 인식 데이터 여러 개이며 데이터마다 조건이 다르다.
- 이 PoC에서 실제로 쓴 가중치는 등번호 연구 저장소
  (mkoshkina/jersey-number-pipeline)가 "Original model weights"로
  올려 둔 원본 PARSeq 가중치다. PARSeq 릴리스의 파일과 같은 것인지
  내용을 견주어 보지는 않았다.
- 같은 저장소에 하키 등번호로 학습한 가중치가 있으나 쓰지 않았다.
  비상업 조건(CC BY-NC 3.0)이고, 가중치 파일이 값만 읽는 방식으로
  열리지 않는다.

| 선택 항목 | 내용 |
|---|---|
| `--start`, `--end`, `--fps`, `--model` | M2와 같다 |
| `--overlay-every N` | 확인용 이미지를 N장마다 쓴다(기본 0: 안 씀) |
| `--no-numbers` | 등번호를 읽지 않는다. 팀 분류와 시간·위치 묶기만 한다 |

단계별 방법:

- 팀 분류(M3): 상의 영역의 색 특징(어두운·밝은 화소 비율, 색 성분)을
  Track 단위로 세 묶음으로 나눈다. 경기 설정에 두 팀의 `colors`가
  있으면 그 색에 가까운 묶음이 그 팀이고, 없으면 화면에 오래 잡힌 두
  묶음을 "A팀", "B팀"으로 부른다. 나머지 묶음은 "그 외"(심판 등)다.
  Track의 프레임 80% 이상이 같은 묶음이어야 확정하고 아니면 팀
  미상이다.
- 옮겨 붙은 추적 나누기: 두 선수가 겹쳐 지나갈 때 추적이 다른
  선수로 옮겨 붙으면 한 Track에 두 사람이 든다. 프레임별 팀이 한
  팀에서 다른 팀으로 넘어가는 Track은 그 자리에서 둘로 나눈다(경계
  앞 1초와 뒤 1초가 각각 80% 이상 서로 다른 팀일 때). 근처에 놓친
  구간이 있으면 거기서 자른다. 둘째 영상에서 나눈 29개 중 14개를
  눈으로 보았고 모두 앞뒤가 다른 사람이었다.
- 등번호 인식(M4): 박스 높이 150픽셀 이상인 프레임에서 등 가운데를
  바짝 자른 조각을 읽어 1~2자리 숫자면 그 프레임의 답으로 쓴다.
  Track 안에서 점수 가중 투표를 해 3장 이상·득표 70% 이상이면
  `confirmed`, 아니면 `weak`다. 로스터가 있으면 로스터에 없는 번호는
  `not_in_roster`가 되어 쓰지 않는다. 한 자리 번호는 5장 이상 읽히고
  그 숫자가 든 두 자리 번호가 한 번도 읽히지 않았을 때만 확정한다.
- 묶기(M5): 같은 팀·같은 번호의 Track을 한 사람으로 묶는다(확정
  번호와 3장 이상 읽힌 약한 번호만). 번호가 없는 Track은 앞 Track이
  끝난 자리 근처에서 1.5초 안에 시작했고 서로 유일한 짝일 때만 이어
  붙인다(번호 전파, `propagated`). 같은 번호가 같은 시각에 두 Track에
  있으면 `REVIEW_NEEDED`다. 사람마다 등장 구간을 만든다(2초 안의
  간격은 합치고 1초 미만은 버린다).

상태는 `CONFIRMED_CANDIDATE`(확정 후보), `CANDIDATE`(후보),
`REVIEW_NEEDED`(확인 필요), `UNKNOWN`(미확인)이다. 자동 결과는 확정
후보까지만 올린다.

참고 영상 5분 구간(초당 10장) 결과:

| 항목 | 첫 영상 (10~15분) | 둘째 영상 (20~25분) |
|---|---|---|
| 빙판 위 Track (팀 바뀜으로 나눈 뒤) | 637개 | 563개 |
| 팀이 중간에 바뀌어 나눈 횟수 | 25번 | 29번 |
| 팀 분류: 두 팀 / 그 외 / 팀 미상 | 482 / 115 / 40개 | 445 / 71 / 47개 |
| 번호가 한 장이라도 읽힌 Track | 137개 | 156개 |
| 번호 `confirmed` / `weak` Track | 23 / 114개 | 66 / 90개 |
| 묶은 뒤 사람 수 | 343명 | 291명 |
| 번호가 붙은 사람 (그중 확정 후보) | 20명 (10명) | 22명 (21명) |
| 번호가 붙은 사람에 든 Track | 66개 | 122개 |
| 번호가 붙은 사람의 등장 시간 / 전체 | 557초 / 1,971초 | 916초 / 2,572초 |
| 미확인 인물 (그중 Track 여러 개가 이어진 사람) | 323명 (88명) | 269명 (72명) |

Track 637개가 사람 343명으로, 563개가 291명으로 줄었다. 한 선수가
가장 많이 묶인 예는 둘째 영상의 "B팀 15번"으로 Track 16개가 구간
7개(146초)가 되었다.

등번호 모델을 바꾸기 전(v0.8.0, PP-OCRv4 영어 인식 모델)과 견주면
번호 `confirmed` Track이 7 → 24개, 33 → 63개로 늘었다(Track을
나누기 전 기준). 늘어난 것이 맞게 읽은 것인지는 정답 라벨이 없어
모른다.

알아 둘 것:

- 정답 라벨이 없어 팀 분류 정확도, 번호 정확도, 잘못 묶인 비율은 재지
  못했다. 위 수치는 "얼마나 묶였는가"이지 "얼마나 맞았는가"가 아니다.
- 등번호 인식률은 아직 낮다. 번호가 확정된 Track이 4~12%다. 눈으로
  정답을 확인한 Track 6개(7번 셋, 72번, 23번, 77번)는 30초 구간 시험
  에서 모두 1위 득표가 정답이었지만, 이 6개는 자르는 범위를 정할 때 본
  것이라 다른 구간의 정확도를 말해 주지 않는다. "확정 후보"에도 틀린
  번호가 있을 수 있다. 결과에 "1번", "2번" 같은 한 자리 후보가 있는데
  두 자리 번호의 일부이거나 무늬를 읽은 것일 수 있다.
- 번호가 읽힌 Track이 적어 대부분의 사람은 여전히 "미확인"이고, 같은
  선수가 여러 미확인 인물로 나뉘어 있다.
- 팀을 모르는 Track의 번호는 팀을 아는 같은 번호와 묶지 않는다(어느
  팀의 그 번호인지 모른다). 그래서 둘째 영상에서 "B팀 17번"과 "팀 미상
  17번"처럼 같은 선수로 보이는 사람이 둘로 남아 있다. 팀 미상은
  등번호가 크게 잡히거나 가려진 프레임이 "그 외" 묶음으로 쏠릴 때
  생긴다.
- 같은 팀 선수끼리 추적이 옮겨 붙은 경우는 나누지 못한다. 색으로는
  구별되지 않는다. 이런 Track은 한 사람에 두 선수가 섞여 있다.
- 역할 분류(M6)가 없어 심판은 "그 외" 묶음으로만 걸러지고, 골리는
  장비 색 때문에 팀이 틀릴 수 있다.

## 사람별 재생 화면

분석 결과를 재생기와 사람 목록으로 본다. 영상을 잘라 만든 파일은
없고, 재생기가 그 사람의 구간으로 이동해 재생한다.

```bash
.venv/bin/python -m seohyeon_analyzer.viewer "https://youtu.be/gpQ2iJriMJM"
```

M5 결과(`data/m5/<경기 ID>/m5_result.json`)가 있으면 그것을, 없으면
M2 결과를 쓴다. 결과 파일 옆에 `viewer.html`을 만들고
`http://127.0.0.1:8765/`로 띄워 브라우저를 연다. 이 컴퓨터 안에서만
접속된다. 끝내려면 Ctrl+C.

- 영상 위에 사람 박스와 이름표(번호 또는 "?사람 번호")가 그려진다.
  사람을 누르면 그 사람이 골라지고 지금 구간의 처음부터 재생된다.
  빈 곳을 누르면 재생·멈춤이다.
- 오른쪽 목록은 사람 단위다("화이트샤크스 7번 · 구간 3개"). 사람을
  누르면 첫 구간부터 재생하고, 구간이 끝나면 다음 구간으로 넘어간다
  ("구간 끝에서"로 멈춤·계속 재생을 고를 수 있다). 고른 사람의 구간
  목록에서 구간을 눌러 바로 갈 수도 있다.
- "번호 있는 사람만", "고른 사람만 표시", "빙판 위만", 최소 길이로
  걸러 볼 수 있다.
- M2 결과로 띄우면 Track 하나가 한 사람으로 나온다.

### 팀·번호 직접 지정

자동 인식이 못 읽었거나(팀 미상, 미확인) 틀리게 읽은 사람의 팀과
번호를 화면에서 직접 고칠 수 있다.

1. 영상이나 목록에서 사람을 고른다.
2. 위쪽 칸의 "직접 지정"에서 팀을 고르고 번호를 적은 뒤 "팀·번호
   지정"을 누른다. 번호를 비우면 팀만 지정한다.
3. 화면이 같은 자리에서 다시 열리고 그 사람이 "확정(직접 지정)"으로
   바뀐다.

- 같은 팀·번호로 지정한 사람들은 한 사람으로 합쳐진다. 자동으로 같은
  팀·번호가 된 사람도 거기에 합쳐진다. "미확인 12"와 "미확인 40"에
  같은 번호를 주면 한 사람의 구간 목록이 된다.
- "지정 해제"를 누르면 직접 지정한 값을 지우고 자동 결과로 돌아간다.
- 수정 내용은 결과 파일 옆의 `edits.json`에 따로 저장된다. 분석 결과
  파일은 바뀌지 않는다.
- 수정 대상은 Track 번호가 아니라 "그 시각 화면의 그 자리"로
  기억한다. 같은 구간을 다시 분석해 Track 번호가 바뀌어도 수정이
  남는다. 그 자리에 사람이 잡히지 않으면 그 수정은 건너뛴다.
- 서버로 띄운 화면에서 M5 결과일 때만 고칠 수 있다. 파일을 직접 연
  화면(file://)에서는 입력란이 나오지 않는다.
- 아직 없는 것: 한 사람에 잘못 묶인 Track 일부만 떼어 내기, 선수
  이름 지정, 되돌리기 이력.
- 글쇠: 스페이스 재생·멈춤, 좌우 화살표 2초 이동.

| 선택 항목 | 내용 |
|---|---|
| `--port 8765` | 서버 번호. 이미 쓰는 중이면 다른 번호를 준다 |
| `--no-open` | 브라우저를 자동으로 열지 않는다 |
| `--no-serve` | 화면 파일만 만들고 끝낸다 |
| `--result 파일` | 다른 결과 파일(`m5_result.json`, `m2_result.json`)을 쓴다 |

주소 뒤에 `?t=630&person=3&player=local&play=1`처럼 붙여 시작 시각,
고를 사람, 재생기, 자동 재생을 정할 수 있다.

재생기는 두 가지다.

- YouTube 재생기(기본): YouTube 영상을 구간 이동으로 재생한다.
- 받은 영상 파일: `data/`의 파일을 그대로 재생한다. YouTube 재생기를
  쓸 수 없으면 자동으로 이쪽으로 넘어간다.

알아 둘 것:

- 채널 소유자가 다른 사이트에서의 재생을 막아 둔 영상은 YouTube
  재생기로 볼 수 없다(오류 150). 첫 참고 영상(`c24OipW5j-M`)이 그렇다.
  두 번째 참고 영상(`gpQ2iJriMJM`)은 허용되어 있다.
- 화면 파일을 직접 열면(file://) YouTube 재생기가 동작하지 않아 받은
  영상 파일로 재생한다.
- 화면 없는 Chrome으로 확인한 범위: 받은 파일 재생기의 영상·박스 표시,
  사람 선택과 구간 목록, 재생기 자동 전환. YouTube 재생기는 오류 없이 뜨는 것까지만
  확인했고 실제 재생과 사람 누르기는 브라우저에서 직접 확인해야 한다.

## 코드 규칙

- 들여쓰기 2칸, 한 줄 80자 이내, 주석은 한글(UTF-8)
- 파일 경로는 `pathlib`로 다룬다
- 결과 확인용 출력은 화면 창이 아니라 파일(이미지, JSON)로 만든다.
  어느 운영체제에서든 같은 방법으로 열어 볼 수 있다

## 변경 이력

| 버전 | 날짜 | 내용 |
|---|---|---|
| v0.1.0 | 2026-12-19 | 프레임 입력부, 영상 영역 찾기, 경기별 설정 추가 |
| v0.2.0 | 2026-12-19 | YouTube 주소로 경기 지정(영상 ID → 경기 설정 → 원본 파일), 명령줄 실행, uv 설치 안내 추가. macOS 테스트 통과 확인 |
| v0.3.0 | 2026-12-19 | YouTube 주소의 영상 내려받기(yt-dlp), 경기 설정 자동 생성, 확인용 미리보기 이미지 추가. 입력 방식을 "원본 파일"에서 "YouTube 주소 내려받기"로 변경 |
| v0.4.0 | 2026-12-19 | M1 추가: S0 장면 유형, S1 사람 검출(YOLOX), S2 경기 인원 필터, 확인용 덧그림 이미지와 요약 수치. 모델 받기. 예시 설정을 실제 영상 화면에 맞게 수정 |
| v0.5.0 | 2026-12-19 | M2 추가: S3 Tracking(ByteTrack, 카메라 움직임 보정). 태그별 재생 화면(사람·태그를 눌러 구간 재생). 사람 검출에 CoreML 가속 사용. scipy 의존성 추가 |
| v0.6.0 | 2026-12-19 | M3 추가: S5 팀 분류(상의 색 묶음, Track 투표) |
| v0.7.0 | 2026-12-19 | M4 추가: S6 등번호 인식(PP-OCRv4 영어 인식 모델, Track 가중 투표, 로스터 검증). rapidocr 의존성 추가 |
| v0.8.0 | 2026-12-19 | M5 추가: S7 같은 사람 묶기(번호, 시간·위치 연속성, 충돌 검사), S8 사람별 등장 구간. 재생 화면을 사람 단위로 변경(구간 목록, 다음 구간으로 이동). 예시 설정의 가짜 로스터를 비움 |
| v0.9.0 | 2026-12-19 | 등번호 모델을 PARSeq(ONNX, Apache-2.0)로 교체하고 등 가운데를 바짝 잘라 읽게 변경. 변환 도구(`tools/export_parseq_onnx.py`) 추가. rapidocr 의존성 제거. 한 번에 실행하는 명령(`run.py`) 추가 |
| v0.10.0 | 2026-12-19 | 재생 화면에서 팀·번호 직접 지정(팀 미상, 미확인 포함). 같은 팀·번호는 한 사람으로 합침. 수정 내용은 `edits.json`에 따로 저장하고 재분석 뒤에도 남음 |
| v0.11.0 | 2026-12-19 | 팀이 중간에 바뀐 Track(다른 선수로 옮겨 붙은 추적)을 그 자리에서 나눔. 데스크톱 앱 제공 계획 검토안 추가(`docs/plans/`) |
