"""경기별 설정.

영상마다 카메라 구성, 유니폼 색, 점수판 위치가 다르므로 이 값들은
코드에 넣지 않고 경기마다 설정 파일(YAML)로 받는다.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import yaml

from .geometry import Rect
from .youtube_link import is_video_id, watch_url

TEAM_KEYS = ("our", "opponent")


class ConfigError(ValueError):
  """설정 파일 내용이 잘못되었을 때."""


@dataclass(frozen=True)
class Player:
  number: int
  name: str = ""


@dataclass(frozen=True)
class Team:
  key: str
  name: str
  # 유니폼 대표 색. (R, G, B) 0~255. 팀 분류의 초기 기준으로 쓴다.
  colors: Tuple[Tuple[int, int, int], ...]
  roster: Tuple[Player, ...]

  def numbers(self):
    """이 팀 로스터의 등번호 집합."""
    return frozenset(p.number for p in self.roster)

  def player(self, number) -> Optional[Player]:
    for p in self.roster:
      if p.number == number:
        return p
    return None


@dataclass(frozen=True)
class MatchConfig:
  match_id: str
  video_path: Path
  youtube_id: Optional[str]
  # YouTube 시각 = 원본 파일 시각 + youtube_offset_sec
  youtube_offset_sec: float
  video_area: Optional[Rect]
  scoreboard_area: Optional[Rect]
  teams: Tuple[Team, ...]

  def team(self, key) -> Team:
    for t in self.teams:
      if t.key == key:
        return t
    raise KeyError(key)

  def to_youtube_time(self, file_time_sec: float) -> float:
    """원본 파일 시각을 YouTube 재생 시각으로 바꾼다."""
    return file_time_sec + self.youtube_offset_sec

  def youtube_url_at(self, file_time_sec=None) -> Optional[str]:
    """원본 파일 시각에 해당하는 YouTube 재생 주소.

    file_time_sec가 None이면 영상 처음 주소다. youtube_id가 없거나
    그 시각이 YouTube 영상 시작보다 앞이면 None을 돌려준다.
    """
    if self.youtube_id is None:
      return None
    if file_time_sec is None:
      return watch_url(self.youtube_id)
    time_sec = self.to_youtube_time(file_time_sec)
    if time_sec < 0:
      return None
    return watch_url(self.youtube_id, time_sec)


def _require(mapping, key, where):
  if not isinstance(mapping, dict) or key not in mapping:
    raise ConfigError(f"{where}에 '{key}' 항목이 필요하다")
  return mapping[key]


def _rect(value, where) -> Optional[Rect]:
  if value is None:
    return None
  if not isinstance(value, dict):
    raise ConfigError(f"{where}는 x, y, w, h를 가진 항목이어야 한다")
  try:
    return Rect(**{k: _require(value, k, where) for k in "xywh"})
  except ValueError as e:
    raise ConfigError(f"{where}: {e}") from e


def _color(value, where):
  ok = (
    isinstance(value, (list, tuple))
    and len(value) == 3
    and all(
      isinstance(c, int) and not isinstance(c, bool) and 0 <= c <= 255
      for c in value
    )
  )
  if not ok:
    raise ConfigError(f"{where}: 색은 0~255 정수 3개 [R, G, B]여야 한다")
  return tuple(value)


def _team(key, value) -> Team:
  where = f"teams.{key}"
  name = _require(value, "name", where)
  if not isinstance(name, str) or not name.strip():
    raise ConfigError(f"{where}.name은 비어 있지 않은 글자여야 한다")

  colors = value.get("colors") or []
  if not isinstance(colors, list):
    raise ConfigError(f"{where}.colors는 목록이어야 한다")
  colors = tuple(
    _color(c, f"{where}.colors[{i}]") for i, c in enumerate(colors)
  )

  roster = value.get("roster") or []
  if not isinstance(roster, list):
    raise ConfigError(f"{where}.roster는 목록이어야 한다")
  players = []
  seen = set()
  for i, item in enumerate(roster):
    item_where = f"{where}.roster[{i}]"
    number = _require(item, "number", item_where)
    if (
      isinstance(number, bool)
      or not isinstance(number, int)
      or not 0 <= number <= 99
    ):
      raise ConfigError(
        f"{item_where}.number는 0~99 정수여야 한다: {number!r}"
      )
    if number in seen:
      raise ConfigError(f"{where}.roster에 {number}번이 중복되었다")
    seen.add(number)
    players.append(Player(number=number, name=str(item.get("name", ""))))

  return Team(key=key, name=name, colors=colors, roster=tuple(players))


def parse_match_config(data, base_dir=".") -> MatchConfig:
  """읽어 들인 YAML 내용을 검증해 MatchConfig로 만든다.

  video.path가 상대 경로이면 base_dir 기준으로 푼다.
  영상 파일이 실제로 있는지는 여기서 확인하지 않는다.
  """
  if not isinstance(data, dict):
    raise ConfigError("설정 파일의 최상위는 항목 모음이어야 한다")

  match_id = _require(data, "match_id", "설정")
  if not isinstance(match_id, str) or not match_id.strip():
    raise ConfigError("match_id는 비어 있지 않은 글자여야 한다")

  video = _require(data, "video", "설정")
  path = _require(video, "path", "video")
  if not isinstance(path, str) or not path.strip():
    raise ConfigError("video.path는 비어 있지 않은 글자여야 한다")
  video_path = Path(path)
  if not video_path.is_absolute():
    video_path = Path(base_dir) / video_path

  youtube_id = video.get("youtube_id")
  if youtube_id is not None and not is_video_id(youtube_id):
    raise ConfigError(
      f"video.youtube_id는 11자 영상 ID여야 한다: {youtube_id!r}"
    )

  offset = video.get("youtube_offset_sec", 0.0)
  if isinstance(offset, bool) or not isinstance(offset, (int, float)):
    raise ConfigError("video.youtube_offset_sec는 숫자여야 한다")

  teams_data = _require(data, "teams", "설정")
  teams = tuple(
    _team(key, _require(teams_data, key, "teams")) for key in TEAM_KEYS
  )

  return MatchConfig(
    match_id=match_id,
    video_path=video_path,
    youtube_id=youtube_id,
    youtube_offset_sec=float(offset),
    video_area=_rect(data.get("video_area"), "video_area"),
    scoreboard_area=_rect(data.get("scoreboard_area"), "scoreboard_area"),
    teams=teams,
  )


def load_match_config(path) -> MatchConfig:
  """경기별 설정 파일(YAML)을 읽는다."""
  path = Path(path)
  with open(path, encoding="utf-8") as f:
    try:
      data = yaml.safe_load(f)
    except yaml.YAMLError as e:
      raise ConfigError(f"YAML 형식 오류: {path}: {e}") from e
  return parse_match_config(data, base_dir=path.parent)
