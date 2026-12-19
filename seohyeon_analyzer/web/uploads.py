"""영상 올리기 (P3).

큰 영상(보통 1GB 이상)을 조각으로 나눠 받는다. 조각마다 "여기부터"
자리를 함께 받아, 연결이 끊겨도 받은 데까지는 남고 같은 파일을 다시
고르면 이어서 받는다. 다 받으면 영상을 열어 보고 경기 설정을 만들어
경기로 등록한다.

파일은 저장소 파일 옆에 둔다(기본 data/web/).
  incoming/<올리기 번호>.part  받는 중인 파일
  videos/<경기 ID>.<확장자>     다 받은 영상
  configs/<경기 ID>.yaml        경기 설정
사용자가 보낸 파일 이름은 화면에 보여 주는 데만 쓰고 경로로 쓰지 않는다.
"""

import datetime
import secrets
import shutil
import threading
from pathlib import Path
from typing import Optional

import yaml

from ..match_config import ConfigError, load_match_config
from .store import Store, StoreError

# 받는 영상 형식
EXTENSIONS = (".mp4", ".mov", ".m4v")
# 한 번에 받는 조각의 최대 크기(바이트)
CHUNK_MAX = 8 << 20
# 화면이 한 번에 보내는 조각 크기(바이트)
CHUNK_SEND = 4 << 20
# 디스크에 늘 남겨 둘 공간(바이트). 분석 결과와 다른 일에 쓴다.
DISK_MARGIN = 5 << 30
_GB = 1 << 30
_PIECE = 1 << 16
_NAME_MAX = 40
_TEXT_MAX = 80


class OffsetMismatch(Exception):
  """조각의 자리가 서버가 받은 데와 다르다. received가 맞는 자리다."""

  def __init__(self, received):
    super().__init__("받은 자리가 다르다")
    self.received = received


def _text(value, limit, what, required=False) -> str:
  text = " ".join(str(value or "").split())
  if required and not text:
    raise StoreError(f"{what}을(를) 적어 주세요.")
  if len(text) > limit:
    raise StoreError(f"{what}은(는) {limit}자까지 적을 수 있습니다.")
  return text


def clean_info(info, required=True) -> dict:
  """화면에서 받은 경기 정보를 다듬는다. 맞지 않으면 StoreError."""
  if not isinstance(info, dict):
    raise StoreError("경기 정보가 맞지 않습니다.")
  our = _text(info.get("our"), _NAME_MAX, "우리 팀 이름", required)
  opponent = _text(
    info.get("opponent"), _NAME_MAX, "상대 팀 이름", required
  )
  if required and our == opponent:
    raise StoreError("두 팀의 이름이 같습니다.")
  date = _text(info.get("date"), 10, "경기 날짜", required)
  if date:
    try:
      datetime.date.fromisoformat(date)
    except ValueError:
      raise StoreError("경기 날짜가 맞지 않습니다.") from None
  title = _text(info.get("title"), _TEXT_MAX, "경기 이름")
  return {
    "our": our, "opponent": opponent, "date": date,
    "competition": _text(info.get("competition"), _TEXT_MAX, "대회 이름"),
    "title": title or (f"{our} vs {opponent}" if our and opponent else ""),
  }


def probe_video(path: Path) -> dict:
  """영상을 열어 크기와 길이를 읽는다. 열 수 없으면 StoreError."""
  import cv2

  cap = cv2.VideoCapture(str(path))
  try:
    fps = float(cap.get(cv2.CAP_PROP_FPS)) or 0.0
    frames = float(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    readable, _ = cap.read()
  finally:
    cap.release()
  if not readable or fps <= 0 or frames <= 0 or width <= 0 or height <= 0:
    raise StoreError(
      "영상을 열 수 없습니다. 파일이 깨졌거나 지원하지 않는 형식입니다."
    )
  return {
    "width": width, "height": height, "fps": round(fps, 2),
    "duration_sec": round(frames / fps, 1),
  }


class Uploads:
  """영상을 받아 경기로 등록한다."""

  def __init__(self, store: Store, root=None, disk_margin=DISK_MARGIN):
    self.store = store
    self.root = Path(root if root is not None else store.path.parent)
    self.disk_margin = disk_margin
    self._lock = threading.Lock()

  def _dir(self, name) -> Path:
    path = self.root / name
    path.mkdir(parents=True, exist_ok=True)
    return path

  # ---- 저장 공간 -----------------------------------------------------

  def space(self, user) -> dict:
    """이 사용자가 더 올릴 수 있는 크기와 보관 기간."""
    used = self.store.storage_used(user["id"])
    disk = shutil.disk_usage(self._dir("incoming")).free - self.disk_margin
    free = max(0, disk)
    quota = user.get("quota_gb")
    if quota is not None:
      free = max(0, min(free, int(quota * _GB) - used))
    return {
      "used_bytes": used, "free_bytes": free,
      "quota_bytes": None if quota is None else int(quota * _GB),
      "retention_days": user.get("retention_days"),
    }

  # ---- 받기 ----------------------------------------------------------

  def _mine(self, user, upload_id) -> dict:
    upload = self.store.upload(upload_id)
    # 남의 올리기는 없는 것과 똑같이 다룬다.
    if upload is None or upload["user_id"] != user["id"]:
      raise LookupError
    return upload

  def begin(self, user, name, size, rights) -> dict:
    """올리기를 시작한다. 올리다 만 같은 파일이 있으면 그것을 준다."""
    if rights is not True:
      raise StoreError("영상을 분석에 써도 되는지 확인해 주세요.")
    name = Path(str(name or "").replace("\\", "/")).name[:200]
    if Path(name).suffix.lower() not in EXTENSIONS:
      raise StoreError(
        f"{', '.join(e[1:] for e in EXTENSIONS)} 파일만 올릴 수 있습니다."
      )
    if not isinstance(size, int) or isinstance(size, bool) or size <= 0:
      raise StoreError("파일 크기가 맞지 않습니다.")
    with self._lock:
      old = self.store.find_upload(user["id"], name, size)
      if old is not None:
        return old
      if size > self.space(user)["free_bytes"]:
        raise StoreError("남은 저장 공간보다 큰 파일입니다.")
      incoming = self._dir("incoming")
      upload = self.store.add_upload(
        user["id"], name, size, lambda i: incoming / f"{i}.part"
      )
      Path(upload["path"]).write_bytes(b"")
      return upload

  def append(self, user, upload_id, offset, stream, length) -> int:
    """조각을 이어 붙이고 받은 크기를 돌려준다.

    offset이 받은 데와 다르면 OffsetMismatch(화면이 그 자리부터 다시
    보낸다). 받다가 끊기면 받은 데까지만 남긴다.
    """
    upload = self._mine(user, upload_id)
    with self._lock:
      upload = self.store.upload(upload_id)
      received = upload["received"]
      if offset != received:
        raise OffsetMismatch(received)
      if length <= 0 or received + length > upload["size"]:
        raise StoreError("조각 크기가 맞지 않습니다.")
      path = Path(upload["path"])
      with open(path, "r+b" if path.exists() else "wb") as f:
        # 지난번에 끊기면서 남은 반쪽 조각을 잘라 낸다.
        f.truncate(received)
        f.seek(received)
        left = length
        while left > 0:
          piece = stream.read(min(_PIECE, left))
          if not piece:
            break
          f.write(piece)
          left -= len(piece)
        if left:
          f.truncate(received)
          raise StoreError("조각을 다 받지 못했습니다.")
      received += length
      self.store.update_upload(upload_id, received=received)
      return received

  def save_info(self, user, upload_id, info):
    """올리는 동안 적은 경기 정보를 남겨 둔다(끊겨도 남도록)."""
    self._mine(user, upload_id)
    self.store.update_upload(upload_id, info=clean_info(info, False))

  def cancel(self, user, upload_id):
    upload = self._mine(user, upload_id)
    with self._lock:
      Path(upload["path"]).unlink(missing_ok=True)
      self.store.delete_upload(upload_id)

  # ---- 경기로 등록 ---------------------------------------------------

  def saved_teams(self, user) -> dict:
    """전에 쓴 팀: 이름 → {"colors", "roster"}. 최근 경기의 것이 남는다."""
    teams = {}
    for match in reversed(self.store.matches_for(user)):
      try:
        config = load_match_config(match["config_path"])
      except (ConfigError, OSError):
        continue
      for team in config.teams:
        teams[team.name] = {
          "colors": [list(c) for c in team.colors],
          "roster": [
            {"number": p.number, "name": p.name} for p in team.roster
          ],
        }
    return teams

  def finish(self, user, upload_id, info) -> dict:
    """다 받은 영상을 열어 보고 경기로 등록한다.

    {"match_id", "title", "video"}를 돌려준다. 영상을 열 수 없으면
    받은 파일을 지우고 StoreError를 낸다.
    """
    upload = self._mine(user, upload_id)
    info = clean_info(info)
    with self._lock:
      upload = self.store.upload(upload_id)
      if upload is None:
        raise LookupError
      if upload["received"] != upload["size"]:
        raise StoreError("영상이 아직 다 올라오지 않았습니다.")
      source = Path(upload["path"])
      try:
        video = probe_video(source)
      except StoreError:
        source.unlink(missing_ok=True)
        self.store.delete_upload(upload_id)
        raise
      match_id = "m{}-{}-{}".format(
        user["id"], info["date"].replace("-", ""), secrets.token_hex(3)
      )
      suffix = Path(upload["name"]).suffix.lower()
      target = self._dir("videos") / f"{match_id}{suffix}"
      source.replace(target)
      saved = self.saved_teams(user)
      empty = {"colors": [], "roster": []}
      config = {
        "match_id": match_id,
        "video": {"path": target.resolve().as_posix()},
        "teams": {
          key: {"name": info[key], **saved.get(info[key], empty)}
          for key in ("our", "opponent")
        },
      }
      config_file = self._dir("configs") / f"{match_id}.yaml"
      config_file.write_text(
        yaml.safe_dump(config, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
      )
      self.store.add_match(
        match_id, info["title"], user["id"], config_file.resolve(),
        info["date"], info["competition"] or None,
        video_bytes=upload["size"],
      )
      self.store.delete_upload(upload_id)
    video["size_bytes"] = upload["size"]
    return {"match_id": match_id, "title": info["title"], "video": video}


def upload_view(upload: Optional[dict]) -> Optional[dict]:
  """화면에 보낼 올리기 정보(서버 안의 경로는 뺀다)."""
  if upload is None:
    return None
  return {
    k: upload[k] for k in ("id", "name", "size", "received", "info")
  }
