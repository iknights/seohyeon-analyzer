"""재생용 사본: 브라우저에서 가볍게 재생하려고 따로 만들어 두는 영상.

분석은 원본으로 하고(등번호 인식은 화질이 높을수록 유리하다), 재생은
필요하면 사본으로 한다. 사본은 720p 이하, 초당 30장 이하, H.264,
일반 MP4다. 만드는 까닭:
  - 휴대폰에서 원본(1080p 60장, 높은 비트레이트)은 무겁다.
  - 원본이 브라우저가 못 여는 형식일 수 있다. 조각(DASH) MP4는
    WebKit(아이폰 Safari)이 길이를 2배로 읽고, HEVC는 못 여는
    브라우저가 있다.

사본은 경기 전체를 그대로 옮긴 것이다. 구간을 잘라 만들지 않고
내려받게 주지 않으며 원본과 함께 지운다.

사본은 ffmpeg로 만든다. ffmpeg가 없으면 만들지 않고 원본으로
재생한다. 파일은 data/web/playback/<경기 ID>.mp4에 둔다.
"""

import shutil
import struct
import subprocess
import threading
from pathlib import Path
from typing import Optional

from ..match_config import ConfigError, load_match_config
from .store import Store

# 사본의 세로 크기와 초당 장수의 위쪽 한계
MAX_HEIGHT = 720
MAX_FPS = 30
# 화질 값(작을수록 좋고 크다). 23이면 720p에서 1.3~2Mbps쯤 나온다.
CRF = 23
# 구간 이동이 빠르도록 2초마다 키 프레임을 둔다.
KEY_EVERY = 2 * MAX_FPS
DONE, RUNNING, FAILED = "done", "running", "failed"
# 브라우저가 두루 여는 영상 코덱(OpenCV가 알려 주는 네 글자)
_PLAIN_CODECS = ("h264", "avc1")
_PLAIN_SUFFIXES = (".mp4", ".m4v", ".mov")
_BOX_LIMIT = 64


def ffmpeg_path() -> Optional[str]:
  return shutil.which("ffmpeg")


def copy_dir(root) -> Path:
  return Path(root) / "playback"


def copy_path(root, match_id) -> Path:
  return copy_dir(root) / f"{match_id}.mp4"


def remove_copy(root, match_id):
  copy_path(root, match_id).unlink(missing_ok=True)


def is_fragmented(path) -> bool:
  """조각 MP4인가(파일 맨 위 상자들 가운데 moof가 있는가)."""
  try:
    with open(path, "rb") as f:
      size = Path(path).stat().st_size
      at = 0
      for _ in range(_BOX_LIMIT):
        f.seek(at)
        head = f.read(16)
        if len(head) < 8:
          return False
        length, kind = struct.unpack(">I4s", head[:8])
        if kind == b"moof":
          return True
        if length == 1 and len(head) == 16:
          length = struct.unpack(">Q", head[8:])[0]
        elif length == 0:
          return False  # 파일 끝까지인 상자
        if length < 8:
          return False
        at += length
        if at >= size:
          return False
  except OSError:
    return False
  return False


def plain_original(path) -> bool:
  """원본을 브라우저가 그대로 재생할 만한가."""
  path = Path(path)
  if path.suffix.lower() not in _PLAIN_SUFFIXES or is_fragmented(path):
    return False
  import cv2

  cap = cv2.VideoCapture(str(path))
  try:
    code = int(cap.get(cv2.CAP_PROP_FOURCC))
  finally:
    cap.release()
  name = "".join(chr((code >> 8 * i) & 255) for i in range(4)).lower()
  return name in _PLAIN_CODECS


def ffmpeg_command(ffmpeg, source, target) -> list:
  """원본을 재생용 사본으로 바꾸는 명령."""
  shrink = (
    f"scale=-2:'min({MAX_HEIGHT},ih)',"
    f"fps='min({MAX_FPS},source_fps)'"
  )
  return [
    ffmpeg, "-v", "error", "-y", "-i", str(source),
    # 영상 한 줄과, 있으면 소리 한 줄
    "-map", "0:v:0", "-map", "0:a:0?",
    "-vf", shrink,
    "-c:v", "libx264", "-preset", "veryfast", "-crf", str(CRF),
    "-g", str(KEY_EVERY), "-pix_fmt", "yuv420p",
    "-c:a", "aac", "-b:a", "96k",
    "-movflags", "+faststart", "-f", "mp4", str(target),
  ]


def state(store: Store, match_id) -> dict:
  """화면에 보낼 사본 상태: {"playback", "playback_bytes"}.

  playback은 done / running / waiting / failed / off(ffmpeg 없음).
  """
  row = store.playback(match_id)
  status = row["playback"]
  if status is None:
    status = "waiting" if ffmpeg_path() else "off"
  return {"playback": status, "playback_bytes": row["playback_bytes"]}


def choose(store: Store, root, match_id, original: Path, want, small):
  """보낼 영상 파일을 고른다.

  want: "orig"(원본), "play"(사본), 그 밖에는 자동. 자동일 때는 작은
  화면(small)이거나 원본을 브라우저가 못 열 만하면 사본을 준다.
  사본이 없으면 언제나 원본이다.
  """
  row = store.playback(match_id)
  copy = copy_path(root, match_id)
  if row["playback"] != DONE or not copy.is_file():
    return original
  if want == "orig" and original.is_file():
    return original
  if want == "play" or small or not row["video_plain"]:
    return copy
  return original if original.is_file() else copy


class Converter:
  """재생용 사본이 없는 경기를 찾아 하나씩 만든다."""

  def __init__(
    self, store: Store, root=None, command=None, poll_sec: float = 2.0,
  ):
    """command: (원본, 만들 파일)을 받아 실행할 명령을 주는 것.
    주지 않으면 ffmpeg를 쓰고, ffmpeg가 없으면 아무것도 하지 않는다.
    """
    self.store = store
    self.root = Path(root if root is not None else store.path.parent)
    self._command = command
    self._poll_sec = poll_sec
    self._stop = threading.Event()
    self._thread = None

  def _make_command(self, source, target):
    if self._command is not None:
      return self._command(source, target)
    ffmpeg = ffmpeg_path()
    return ffmpeg_command(ffmpeg, source, target) if ffmpeg else None

  def start(self):
    # 지난번에 서버가 꺼지면서 멈춘 것을 다시 만들게 한다.
    self.store.reset_playback_running()
    self._thread = threading.Thread(target=self._loop, daemon=True)
    self._thread.start()

  def stop(self):
    """멈춘다. 만들던 사본은 버리고 다음에 켤 때 다시 만든다."""
    self._stop.set()
    if self._thread is not None:
      self._thread.join()

  def _loop(self):
    while not self._stop.is_set():
      try:
        worked = self.run_once()
      except Exception:  # 한 번의 실패로 멈추지 않게 한다.
        worked = False
      if not worked:
        self._stop.wait(self._poll_sec)

  def run_once(self) -> bool:
    """사본이 없는 경기 하나를 처리한다. 할 일이 없었으면 False."""
    match = self.store.playback_todo()
    if match is None:
      return False
    match_id = match["id"]
    try:
      source = load_match_config(match["config_path"]).video_path
    except (ConfigError, OSError):
      source = None
    if source is None or not source.is_file():
      self.store.set_playback(match_id, status=FAILED)
      return True
    target = copy_path(self.root, match_id)
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = target.with_suffix(".tmp")
    command = self._make_command(source, temp)
    if command is None:
      return False  # ffmpeg가 없다. 생기면 그때 만든다.
    self.store.set_playback(match_id, status=RUNNING)
    process = subprocess.Popen(
      command, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
      stderr=subprocess.DEVNULL,
    )
    while process.poll() is None:
      if self._stop.wait(0.2):
        process.terminate()
        process.wait()
        temp.unlink(missing_ok=True)
        self.store.set_playback(match_id, status=None)
        return True
    if process.returncode != 0 or not temp.is_file() \
        or temp.stat().st_size == 0:
      temp.unlink(missing_ok=True)
      self.store.set_playback(match_id, status=FAILED)
      return True
    temp.replace(target)
    self.store.set_playback(
      match_id, status=DONE, size=target.stat().st_size,
      plain=plain_original(source),
    )
    return True
