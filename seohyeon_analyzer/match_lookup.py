"""영상 파일로 경기 찾기.

영상 파일(또는 경기 ID) → 경기별 설정 → 영상 파일 순서로 잇는다.
영상 파일은 사용자가 이미 가지고 있는 것이다. 이 프로그램은 영상을
내려받지 않는다(2026-12-19 결정).

분석 단계가 프레임 입력을 여는 곳은 open_match_source 하나로 둔다.
입력 종류가 늘어나면 이 함수만 고친다.
"""

import json
import re
from pathlib import Path

import cv2

from .frame_source import VideoFileSource
from .match_config import ConfigError, MatchConfig, load_match_config
from .video_area import detect_video_area

_CONFIG_PATTERNS = ("*.yaml", "*.yml")


class MatchLookupError(LookupError):
  """영상 파일이나 경기 ID에 맞는 경기를 정할 수 없을 때."""


class SourceVideoMissing(FileNotFoundError):
  """경기 설정은 찾았지만 영상 파일이 없을 때."""


_NEW_CONFIG = """\
# 영상 파일로 자동 생성한 경기 설정. 팀 이름, 색, 로스터를 채운다.
# 항목 설명은 example_match.yaml을 본다.
match_id: {match_id}

video:
  path: {video_path}

teams:
  our:
    name: 우리 팀
    colors: []
    roster: []
  opponent:
    name: 상대 팀
    colors: []
    roster: []
"""


def match_id_of(video_path) -> str:
  """영상 파일 이름으로 경기 ID를 만든다.

  경기 ID는 설정 파일과 결과 폴더의 이름이 되므로 글자, 숫자, "-",
  "_", "."만 남기고 나머지는 "_"로 바꾼다.
  """
  name = re.sub(r"[^\w.-]+", "_", Path(video_path).stem).strip("._")
  return name or "match"


def create_match_config(video_path, configs_dir) -> Path:
  """영상 파일로 새 경기 설정 파일을 만든다.

  경기 ID는 영상 파일 이름에서 만들고(match_id_of) 설정 파일 이름은
  "<경기 ID>.yaml"이다. 영상 경로는 절대 경로로 적는다. 같은 이름의
  설정 파일이 있으면 FileExistsError를 낸다.
  """
  video_path = Path(video_path)
  if not video_path.is_file():
    raise MatchLookupError(f"영상 파일이 없다: {video_path}")
  match_id = match_id_of(video_path)
  configs_dir = Path(configs_dir)
  configs_dir.mkdir(parents=True, exist_ok=True)
  path = configs_dir / f"{match_id}.yaml"
  # 따옴표를 붙여 숫자처럼 보이는 이름이나 특수 문자가 든 경로도
  # 글자로 읽히게 한다.
  text = _NEW_CONFIG.format(
    match_id=json.dumps(match_id, ensure_ascii=False),
    video_path=json.dumps(
      video_path.resolve().as_posix(), ensure_ascii=False
    ),
  )
  # "x"는 파일이 이미 있으면 실패한다. 채워 둔 설정을 덮어쓰지 않는다.
  with open(path, "x", encoding="utf-8") as f:
    f.write(text)
  return path


def _config_files(configs_dir):
  configs_dir = Path(configs_dir)
  if not configs_dir.is_dir():
    raise MatchLookupError(f"설정 폴더가 없다: {configs_dir}")
  files = set()
  for pattern in _CONFIG_PATTERNS:
    files.update(configs_dir.glob(pattern))
  return sorted(files)


def find_match_config(target, configs_dir) -> MatchConfig:
  """영상 파일 경로(또는 경기 ID)에 해당하는 경기 설정을 찾는다.

  target이 있는 파일이면 configs_dir 바로 아래의 설정 가운데
  video.path가 그 파일인 것을, 아니면 match_id가 target인 것을
  고른다. 없거나 둘 이상이면 MatchLookupError를 낸다.
  """
  target = str(target)
  video = Path(target) if Path(target).is_file() else None
  found = []
  broken = []
  for path in _config_files(configs_dir):
    try:
      config = load_match_config(path)
    except ConfigError as e:
      # 다른 경기의 설정이 틀렸다고 이 경기를 막지는 않는다.
      broken.append(f"{path.name}: {e}")
      continue
    if video is not None:
      same = (
        config.video_path.is_file() and config.video_path.samefile(video)
      )
    else:
      same = config.match_id == target
    if same:
      found.append((path, config))

  what = f"영상 파일 {target}" if video is not None else f"'{target}'"
  if len(found) == 1:
    return found[0][1]
  if found:
    names = ", ".join(path.name for path, _ in found)
    raise MatchLookupError(f"{what}에 해당하는 설정이 여러 개다: {names}")
  message = f"{what}에 해당하는 경기 설정이 {Path(configs_dir)}에 없다"
  if video is None:
    message += ". 그 경로에 영상 파일도 없다"
  if broken:
    message += ". 읽지 못한 설정: " + "; ".join(broken)
  raise MatchLookupError(message)


def prepare_match_config(target, configs_dir) -> MatchConfig:
  """경기 설정을 찾고, 없는데 target이 영상 파일이면 새로 만든다.

  새로 만든 설정 파일의 이름은 "<경기 ID>.yaml"이다.
  """
  try:
    return find_match_config(target, configs_dir)
  except MatchLookupError:
    if not Path(str(target)).is_file() or not Path(configs_dir).is_dir():
      raise
  try:
    create_match_config(target, configs_dir)
  except FileExistsError as e:
    # 같은 이름의 설정이 다른 영상을 가리키거나 읽히지 않는다.
    raise MatchLookupError(
      f"설정 파일 {e.filename}이 이미 있는데 이 영상의 설정이 아니다. "
      "영상 파일 이름을 바꾸거나 그 설정의 video.path를 고친다"
    )
  return find_match_config(target, configs_dir)


def open_match_source(config: MatchConfig, **options) -> VideoFileSource:
  """경기 설정의 영상 파일로 프레임 입력을 연다.

  options는 VideoFileSource에 그대로 넘긴다(sample_fps, start_sec,
  end_sec). video_area는 따로 주지 않으면 설정의 값을 쓴다.
  """
  if not config.video_path.is_file():
    raise SourceVideoMissing(
      f"경기 '{config.match_id}'의 영상 파일이 없다: "
      f"{config.video_path}. 영상 파일을 이 위치에 두거나 설정의 "
      "video.path를 고친다"
    )
  options.setdefault("video_area", config.video_area)
  return VideoFileSource(config.video_path, **options)


def describe_match(config: MatchConfig) -> dict:
  """경기와 영상 파일의 상태 요약. JSON으로 바로 쓸 수 있다."""
  summary = {
    "match_id": config.match_id,
    "youtube_id": config.youtube_id,
    "youtube_url": config.youtube_url_at(None),
    "youtube_offset_sec": config.youtube_offset_sec,
    "video_path": str(config.video_path),
    "video_found": config.video_path.is_file(),
    "teams": {
      t.key: {"name": t.name, "roster_size": len(t.roster)}
      for t in config.teams
    },
  }
  if summary["video_found"]:
    source = open_match_source(config)
    width, height = source.frame_size
    summary["video"] = {
      "fps": source.fps,
      "width": width,
      "height": height,
      "duration_sec": round(source.duration_sec, 3),
    }
  return summary


def write_preview(config: MatchConfig, out_dir, count: int = 6) -> dict:
  """영상 전체에서 고르게 뽑은 프레임을 이미지 파일로 쓴다.

  받은 영상이 맞는지, 검은 띠가 있는지 눈으로 확인하는 용도다.
  설정의 video_area를 적용하지 않은 전체 화면을 쓴다. 쓴 파일
  목록과, 뽑은 프레임들로 찾은 영상 영역을 돌려준다.
  """
  if count <= 0:
    raise ValueError(f"count는 0보다 커야 한다: {count}")
  out_dir = Path(out_dir)
  out_dir.mkdir(parents=True, exist_ok=True)
  duration = open_match_source(config, video_area=None).duration_sec

  frames = []
  images = []
  for i in range(count):
    # 구간을 count개로 나눈 각 조각의 가운데 시각
    time_sec = duration * (i + 0.5) / count
    source = open_match_source(config, video_area=None, start_sec=time_sec)
    frame = next(source.frames(), None)
    if frame is None:
      continue
    name = f"{config.match_id}_{int(frame.time_sec):05d}s.jpg"
    # 한글 경로에서도 쓰이도록 imwrite 대신 직접 부호화해 쓴다.
    ok, data = cv2.imencode(".jpg", frame.image)
    if not ok:
      raise ValueError(f"이미지를 만들 수 없다: {name}")
    (out_dir / name).write_bytes(data.tobytes())
    images.append(frame.image)
    frames.append(
      {
        "file": name,
        "time_sec": round(frame.time_sec, 3),
        "youtube_url": config.youtube_url_at(frame.time_sec),
      }
    )

  area = detect_video_area(images)
  return {
    "dir": str(out_dir),
    "frames": frames,
    "detected_video_area": None if area is None else {
      "x": area.x, "y": area.y, "w": area.w, "h": area.h,
    },
  }
