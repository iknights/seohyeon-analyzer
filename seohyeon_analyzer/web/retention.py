"""올린 영상의 보관 기간과 자동 삭제.

영상은 올린 사람의 보관 기간(관리자가 사용자마다 정한다)을 따른다.
  - N일: 올린 때부터 N일 뒤에 지운다.
  - 0일: 확인이 끝나면 지운다. 올린 사람이 경기 상세에서 "확인
    끝내기"를 눌러야 지워지고, 그 전에는 날짜로 지우지 않는다.
    (처음에는 "분석이 끝나면 바로 지움"이었다. 분석이 끝나자마자
    영상이 없어져 재생·확인을 할 수 없어서 바꿨다.)
  - 없음(None): 지우지 않는다.
영상 하나에 따로 정한 날짜(연장, 또는 보관 기간을 줄일 때 "앞으로
올리는 영상부터"를 골라 묶어 둔 날짜)가 있으면 그것이 우선이다.

영상을 지워도 분석 결과와 수정 내용은 남는다. 지우는 것은 화면에서
올린 영상(data/web/videos/ 안의 파일)뿐이다. 명령으로 등록한 경기의
영상은 사용자가 따로 가진 파일이라 건드리지 않는다.
"""

import threading
import time
from pathlib import Path
from typing import Optional

from ..match_config import ConfigError, load_match_config
from . import playback
from .store import Store

DAY = 24 * 3600
# "곧 지워질 영상"으로 보여 주는 기간(초)
SOON_SEC = 7 * DAY
# 한 번 연장할 때 늘리는 기간(초)
EXTEND_SEC = 30 * DAY
# "지우지 않음"으로 묶어 둘 때 쓰는 먼 시각(서기 2255년쯤)
FOREVER = 9e9
# 영상 하나를 "확인이 끝나면 지움"으로 묶어 둘 때 쓰는 값
AFTER_REVIEW = -1.0
# 자동 삭제를 돌리는 간격(초)
SWEEP_SEC = 3600


def delete_at(video: dict, retention_days=...) -> Optional[float]:
  """영상이 지워질 시각. 지우지 않으면 None.

  "확인이 끝나면 지움"인 영상은 날짜로 지우지 않으므로 None이다.
  retention_days를 주면 사용자의 보관 기간 대신 그 값으로 계산한다.
  """
  keep = video["video_keep_until"]
  if keep is not None:
    return None if keep >= FOREVER or keep == AFTER_REVIEW else keep
  days = video["retention_days"] if retention_days is ... \
    else retention_days
  if not days:
    return None
  return video["created"] + days * DAY


def after_review(video: dict) -> bool:
  """올린 사람이 확인을 끝내야 지워지는 영상인가."""
  keep = video["video_keep_until"]
  if keep is not None:
    return keep == AFTER_REVIEW
  return video["retention_days"] == 0


def describe(video: dict, now: Optional[float] = None) -> dict:
  """화면에 보낼 영상 한 줄."""
  when = delete_at(video)
  now = time.time() if now is None else now
  return {
    "match_id": video["id"], "title": video["title"],
    "owner_name": video["owner_name"], "bytes": video["video_bytes"],
    "delete_at": when, "after_review": after_review(video),
    "soon": when is not None and when - now <= SOON_SEC,
  }


def video_file(video: dict, videos_dir: Path) -> Optional[Path]:
  """지워도 되는 영상 파일. 올린 영상 폴더 밖이면 None."""
  try:
    path = load_match_config(video["config_path"]).video_path.resolve()
  except (ConfigError, OSError):
    return None
  if videos_dir.resolve() not in path.parents:
    return None
  return path


def remove_video(store: Store, video: dict, videos_dir, now=None) -> bool:
  """영상 파일과 재생용 사본을 지우고 지웠다고 적는다.

  분석 중이거나 사본을 만드는 중이면 지우지 않는다.
  """
  if video["busy"]:
    return False
  path = video_file(video, Path(videos_dir))
  if path is None:
    return False
  path.unlink(missing_ok=True)
  playback.remove_copy(Path(videos_dir).parent, video["id"])
  store.set_playback(video["id"], status=None)
  store.set_video(
    video["id"], deleted=time.time() if now is None else now
  )
  return True


def sweep(store: Store, videos_dir, now: Optional[float] = None) -> list:
  """보관 기간이 지난 영상을 지운다. 지운 경기 ID 목록을 돌려준다."""
  now = time.time() if now is None else now
  removed = []
  for video in store.uploaded_videos():
    when = delete_at(video)
    if when is not None and when <= now \
        and remove_video(store, video, videos_dir, now):
      removed.append(video["id"])
  return removed


def freeze_plan(store: Store, owner_id) -> list:
  """이 사용자가 이미 올린 영상의 지금 지워지는 날짜: [(경기, 시각)].

  보관 기간을 바꾸면서 "앞으로 올리는 영상부터 적용"을 골랐을 때
  쓴다. 보관 기간을 바꾸기 전에 불러 두고, 바꾼 뒤 freeze로 적는다.
  """
  plan = []
  for video in store.uploaded_videos(owner_id):
    if video["video_keep_until"] is not None:
      continue
    if after_review(video):
      plan.append((video["id"], AFTER_REVIEW))
      continue
    when = delete_at(video)
    plan.append((video["id"], FOREVER if when is None else when))
  return plan


def freeze(store: Store, plan):
  """freeze_plan으로 얻은 날짜를 영상마다 적어 묶어 둔다."""
  for match_id, when in plan:
    store.set_video(match_id, keep_until=when)


def extend(store: Store, video: dict, now: Optional[float] = None) -> float:
  """이 영상 하나의 지워지는 날짜를 EXTEND_SEC만큼 미룬다."""
  now = time.time() if now is None else now
  when = max(delete_at(video) or now, now) + EXTEND_SEC
  store.set_video(video["id"], keep_until=when)
  return when


class Sweeper:
  """보관 기간이 지난 영상을 주기적으로 지운다."""

  def __init__(self, store: Store, videos_dir, every_sec=SWEEP_SEC):
    self.store = store
    self.videos_dir = Path(videos_dir)
    self._every = every_sec
    self._stop = threading.Event()
    self._thread = None

  def start(self):
    self._thread = threading.Thread(target=self._loop, daemon=True)
    self._thread.start()

  def stop(self):
    self._stop.set()
    if self._thread is not None:
      self._thread.join()

  def _loop(self):
    while not self._stop.is_set():
      try:
        sweep(self.store, self.videos_dir)
      except Exception:  # 한 번의 실패로 청소가 멈추지 않게 한다.
        pass
      self._stop.wait(self._every)
