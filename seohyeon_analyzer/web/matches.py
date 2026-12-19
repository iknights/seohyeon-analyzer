"""경기 고치기와 지우기: 팀·로스터, 영상만 지우기, 경기 지우기.

팀 이름·색·로스터는 경기 설정 파일(YAML)에 있다. 화면에서 고치면 그
파일을 다시 쓴다. 명령으로 등록한 경기의 설정 파일은 사용자가 손으로
관리하는 파일(저장소의 configs/ 등)이라 건드리지 않고, 처음 고칠 때
data/web/configs/로 복사해 그 복사본을 쓴다.

지울 때도 화면에서 만든 것(data/web/ 아래의 영상·설정·분석 결과)만
지운다. 명령으로 등록한 경기는 목록에서만 빠지고 파일은 남는다.
"""

import shutil
from pathlib import Path

import yaml

from ..match_config import TEAM_KEYS, ConfigError, parse_match_config
from . import playback, retention
from .store import StoreError

# 결과 폴더에 두는 화면용 자료 파일 이름
VIEW_CACHE = "web_view.json"
_NAME_MAX = 40
_COLORS_MAX = 4
_TEAM_WORD = {"our": "우리 팀", "opponent": "상대 팀"}


def _inside(path: Path, folder: Path) -> bool:
  return folder.resolve() in path.resolve().parents


def _number(value):
  if isinstance(value, bool) or not isinstance(value, int) \
      or not 0 <= value <= 99:
    raise StoreError(f"등번호는 0~99 사이의 숫자여야 합니다: {value}")
  return value


def clean_teams(teams) -> dict:
  """화면에서 받은 두 팀의 값을 다듬는다. 맞지 않으면 StoreError."""
  if not isinstance(teams, dict):
    raise StoreError("팀 정보가 맞지 않습니다.")
  cleaned = {}
  for key in TEAM_KEYS:
    team = teams.get(key)
    word = _TEAM_WORD[key]
    if not isinstance(team, dict):
      raise StoreError(f"{word} 정보가 없습니다.")
    name = " ".join(str(team.get("name") or "").split())
    if not name:
      raise StoreError(f"{word} 이름을 적어 주세요.")
    if len(name) > _NAME_MAX:
      raise StoreError(f"팀 이름은 {_NAME_MAX}자까지 적을 수 있습니다.")
    colors = team.get("colors") or []
    if not isinstance(colors, list) or len(colors) > _COLORS_MAX:
      raise StoreError(f"팀 색은 {_COLORS_MAX}개까지 정할 수 있습니다.")
    for color in colors:
      ok = isinstance(color, list) and len(color) == 3 and all(
        isinstance(c, int) and not isinstance(c, bool) and 0 <= c <= 255
        for c in color
      )
      if not ok:
        raise StoreError("팀 색이 맞지 않습니다.")
    roster = team.get("roster") or []
    if not isinstance(roster, list) or len(roster) > 100:
      raise StoreError("로스터가 맞지 않습니다.")
    players = {}
    for item in roster:
      if not isinstance(item, dict):
        raise StoreError("로스터가 맞지 않습니다.")
      number = _number(item.get("number"))
      if number in players:
        raise StoreError(f"{name} 로스터에 {number}번이 두 번 있습니다.")
      player = " ".join(str(item.get("name") or "").split())
      if len(player) > _NAME_MAX:
        raise StoreError(
          f"선수 이름은 {_NAME_MAX}자까지 적을 수 있습니다."
        )
      players[number] = player
    cleaned[key] = {
      "name": name, "colors": colors,
      "roster": [
        {"number": n, "name": players[n]} for n in sorted(players)
      ],
    }
  if cleaned["our"]["name"] == cleaned["opponent"]["name"]:
    raise StoreError("두 팀의 이름이 같습니다.")
  return cleaned


def save_teams(app, match: dict, teams) -> None:
  """두 팀의 이름·색·로스터를 경기 설정에 적는다.

  분석이 돌고 있으면 조각마다 설정이 달라질 수 있어 받지 않는다.
  """
  store = app.store
  teams = clean_teams(teams)
  if store.match_busy(match["id"]):
    raise StoreError(
      "분석 중에는 팀·로스터를 고칠 수 없습니다. 분석이 끝난 뒤에"
      " 고쳐 주세요."
    )
  source = Path(match["config_path"])
  data = yaml.safe_load(source.read_text(encoding="utf-8"))
  old = parse_match_config(data, base_dir=source.parent)
  # 설정 파일이 다른 폴더로 가도 영상을 찾도록 절대 경로로 적는다.
  data["video"]["path"] = old.video_path.resolve().as_posix()
  data["teams"] = teams
  try:
    parse_match_config(data, base_dir=source.parent)
  except ConfigError as e:
    raise StoreError(f"팀 정보가 맞지 않습니다: {e}") from e
  folder = app.uploads.root / "configs"
  folder.mkdir(parents=True, exist_ok=True)
  target = folder / f"{match['id']}.yaml"
  temp = target.with_suffix(".tmp")
  temp.write_text(
    yaml.safe_dump(data, allow_unicode=True, sort_keys=False),
    encoding="utf-8",
  )
  temp.replace(target)
  if target.resolve() != source.resolve():
    store.set_config_path(match["id"], target.resolve())
  # 화면용 자료에 팀 이름과 선수 이름이 들어 있어 다시 만들게 한다.
  for analysis in match["analyses"]:
    if analysis["result_path"]:
      cache = Path(analysis["result_path"]).parent / VIEW_CACHE
      cache.unlink(missing_ok=True)


def video_state(app, match: dict) -> dict:
  """올린 영상의 보관 상태. 화면에서 올린 영상이 아니면 빈 값."""
  for video in app.store.uploaded_videos():
    if video["id"] == match["id"]:
      return {
        "uploaded": True, "delete_at": retention.delete_at(video),
        "after_review": retention.after_review(video),
        **playback.state(app.store, match["id"]),
      }
  return {
    "uploaded": False, "delete_at": None, "after_review": False,
    **playback.state(app.store, match["id"]),
  }


def delete_video(app, match: dict) -> None:
  """영상만 지운다("확인 끝내기"도 이것이다). 분석 결과는 남는다."""
  for video in app.store.uploaded_videos():
    if video["id"] == match["id"]:
      if not retention.remove_video(
        app.store, video, app.uploads.root / "videos"
      ):
        raise StoreError(
          "분석 중이거나 재생용 사본을 만드는 중인 영상은 지울 수"
          " 없습니다. 잠시 뒤에 다시 해 주세요."
        )
      return
  raise StoreError("화면에서 올린 영상만 지울 수 있습니다.")


def delete_match(app, match: dict) -> None:
  """경기를 지운다. 화면에서 만든 영상·설정·분석 결과도 함께 지운다."""
  root = app.uploads.root
  video = None
  try:
    video = app.config_of(match).video_path
  except (ConfigError, OSError):
    pass
  if app.store.playback(match["id"])["playback"] == playback.RUNNING:
    raise StoreError(
      "재생용 사본을 만드는 중입니다. 잠시 뒤에 다시 지워 주세요."
    )
  analysis_ids = app.store.delete_match(match["id"])
  playback.remove_copy(root, match["id"])
  for analysis_id in analysis_ids:
    shutil.rmtree(root / "analyses" / str(analysis_id), ignore_errors=True)
  if video is not None and _inside(video, root / "videos"):
    video.unlink(missing_ok=True)
  config = Path(match["config_path"])
  if _inside(config, root / "configs"):
    config.unlink(missing_ok=True)
