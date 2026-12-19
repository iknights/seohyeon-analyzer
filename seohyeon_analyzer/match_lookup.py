"""YouTube 주소로 경기 찾기.

주소 → 영상 ID → 경기별 설정 → 영상 파일 순서로 잇는다. 영상 파일은
YouTube에서 내려받은 것(youtube_download.py)이거나 주최 측·촬영자에게서
받은 원본이다. 어느 쪽이든 설정의 video.path 위치에 둔다.

분석 단계가 프레임 입력을 여는 곳은 open_match_source 하나로 둔다.
입력 종류가 늘어나면 이 함수만 고친다.
"""

from pathlib import Path

import cv2

from .frame_source import VideoFileSource
from .match_config import ConfigError, MatchConfig, load_match_config
from .video_area import detect_video_area
from .youtube_link import parse_youtube_id

_CONFIG_PATTERNS = ("*.yaml", "*.yml")


class MatchLookupError(LookupError):
  """주소에 맞는 경기를 정할 수 없을 때."""


class SourceVideoMissing(FileNotFoundError):
  """경기 설정은 찾았지만 영상 파일이 없을 때."""


_NEW_CONFIG = """\
# YouTube 주소로 자동 생성한 경기 설정. 팀 이름, 색, 로스터를 채운다.
# 항목 설명은 example_match.yaml을 본다.
match_id: "{video_id}"

video:
  # YouTube에서 내려받은 파일. 시각 차이가 없으므로 0이다.
  path: {video_path}
  youtube_id: "{video_id}"
  youtube_offset_sec: 0.0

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


def create_match_config(link, configs_dir, data_dir="../data") -> Path:
  """YouTube 주소로 새 경기 설정 파일을 만든다.

  파일 이름은 "<영상 ID>.yaml"이고 영상은 data_dir 아래
  "<영상 ID>.mp4"로 잡는다. data_dir가 상대 경로이면 설정 폴더
  기준이다. 같은 이름의 파일이 있으면 FileExistsError를 낸다.
  """
  video_id = parse_youtube_id(link)
  configs_dir = Path(configs_dir)
  configs_dir.mkdir(parents=True, exist_ok=True)
  path = configs_dir / f"{video_id}.yaml"
  video_path = (Path(data_dir) / f"{video_id}.mp4").as_posix()
  text = _NEW_CONFIG.format(video_id=video_id, video_path=video_path)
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


def find_match_config(link, configs_dir) -> MatchConfig:
  """YouTube 주소(또는 영상 ID)에 해당하는 경기 설정을 찾는다.

  configs_dir 바로 아래의 설정 파일 가운데 video.youtube_id가 같은
  것을 고른다. 없거나 둘 이상이면 MatchLookupError를 낸다.
  주소 형식이 틀리면 YoutubeLinkError를 낸다.
  """
  video_id = parse_youtube_id(link)
  found = []
  broken = []
  for path in _config_files(configs_dir):
    try:
      config = load_match_config(path)
    except ConfigError as e:
      # 다른 경기의 설정이 틀렸다고 이 경기를 막지는 않는다.
      broken.append(f"{path.name}: {e}")
      continue
    if config.youtube_id == video_id:
      found.append((path, config))

  if len(found) == 1:
    return found[0][1]
  if found:
    names = ", ".join(path.name for path, _ in found)
    raise MatchLookupError(
      f"영상 ID {video_id}를 쓰는 설정이 여러 개다: {names}"
    )
  message = (
    f"영상 ID {video_id}에 해당하는 경기 설정이 "
    f"{Path(configs_dir)}에 없다"
  )
  if broken:
    message += ". 읽지 못한 설정: " + "; ".join(broken)
  raise MatchLookupError(message)


def open_match_source(config: MatchConfig, **options) -> VideoFileSource:
  """경기 설정의 영상 파일로 프레임 입력을 연다.

  options는 VideoFileSource에 그대로 넘긴다(sample_fps, start_sec,
  end_sec). video_area는 따로 주지 않으면 설정의 값을 쓴다.
  """
  if not config.video_path.is_file():
    raise SourceVideoMissing(
      f"경기 '{config.match_id}'의 영상 파일이 없다: "
      f"{config.video_path}. download_source_video로 내려받거나 "
      "받아 둔 원본 파일을 이 위치에 둔다"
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
