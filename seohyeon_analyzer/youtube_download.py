"""YouTube 영상 내려받기.

PoC 내부 검증용이다. 받은 파일은 `data/` 아래에만 두고 저장소에
넣거나 밖으로 내보내지 않는다. 영상에서 잘라 낸 파일을 만들어
제공하지도 않는다(스펙 15번).

분석에는 화면만 필요하므로 소리 없는 영상만 받는다. OpenCV가 어느
운영체제에서나 읽을 수 있도록 H.264(avc1)를 먼저 고른다.

yt-dlp는 YouTube 주소를 풀기 위해 자바스크립트 실행 환경(deno, node
등)과 yt-dlp-ejs 꾸러미가 필요하다. 없으면 받는 도중 403 오류가 난다.
"""

import shutil
from pathlib import Path
from typing import Callable, Optional

from .match_config import MatchConfig
from .youtube_link import watch_url

DEFAULT_MAX_HEIGHT = 1080
# yt-dlp가 쓸 수 있는 자바스크립트 실행 환경. 설치된 것을 모두 넘긴다.
JS_RUNTIMES = ("deno", "node", "bun", "quickjs")


class DownloadError(RuntimeError):
  """영상을 내려받지 못했을 때."""


def format_selector(max_height: int = DEFAULT_MAX_HEIGHT) -> str:
  """yt-dlp 형식 선택식. 앞에서부터 가능한 것을 쓴다."""
  if max_height <= 0:
    raise ValueError(f"max_height는 0보다 커야 한다: {max_height}")
  limit = f"[height<={max_height}]"
  return "/".join(
    [
      f"bv[vcodec^=avc1][protocol=https]{limit}",
      f"bv[vcodec^=avc1]{limit}",
      f"bv{limit}",
      f"b{limit}",
    ]
  )


def find_js_runtimes(which=shutil.which) -> dict:
  """설치된 자바스크립트 실행 환경을 yt-dlp 설정 형태로 돌려준다."""
  found = {}
  for name in JS_RUNTIMES:
    path = which(name)
    if path:
      found[name] = {"path": path}
  return found


def _download_with_ytdlp(video_id, target: Path, max_height: int) -> dict:
  """yt-dlp로 target에 받는다. 받은 영상의 정보를 돌려준다."""
  try:
    import yt_dlp
  except ImportError as e:
    raise DownloadError(
      "yt-dlp가 설치되어 있지 않다. requirements.txt를 설치한다"
    ) from e

  runtimes = find_js_runtimes()
  if not runtimes:
    raise DownloadError(
      "자바스크립트 실행 환경이 없다. deno나 node를 설치한다 "
      "(README의 'YouTube 주소로 분석하기')"
    )

  options = {
    "format": format_selector(max_height),
    "js_runtimes": runtimes,
    # 확장자는 yt-dlp가 붙인다. 아래에서 target으로 이름을 맞춘다.
    "outtmpl": str(target.with_suffix("")) + ".%(ext)s",
    "noplaylist": True,
    "quiet": True,
    "no_warnings": True,
    "noprogress": True,
  }
  try:
    with yt_dlp.YoutubeDL(options) as ydl:
      info = ydl.extract_info(watch_url(video_id), download=True)
      saved = Path(ydl.prepare_filename(info))
  except yt_dlp.utils.DownloadError as e:
    raise DownloadError(f"영상을 내려받지 못했다: {video_id}: {e}") from e

  if not saved.is_file():
    raise DownloadError(f"받은 파일을 찾을 수 없다: {saved}")
  if saved != target:
    saved.replace(target)
  return {
    "title": info.get("title"),
    "duration_sec": info.get("duration"),
    "width": info.get("width"),
    "height": info.get("height"),
    "fps": info.get("fps"),
    "vcodec": info.get("vcodec"),
    "format_id": info.get("format_id"),
  }


def download_source_video(
  config: MatchConfig,
  max_height: int = DEFAULT_MAX_HEIGHT,
  overwrite: bool = False,
  downloader: Optional[Callable] = None,
) -> Optional[dict]:
  """경기 설정의 YouTube 영상을 config.video_path에 받는다.

  파일이 이미 있으면 받지 않고 None을 돌려준다(overwrite로 바꿈).
  받았으면 영상 정보(제목, 길이, 크기 등)를 돌려준다.
  downloader는 테스트에서 실제 내려받기를 바꿔 끼우는 데 쓴다.

  받은 파일은 YouTube 영상 그대로이므로 video.youtube_offset_sec는
  0이어야 한다. 0이 아니면 DownloadError를 낸다.
  """
  target = config.video_path
  # 받아 둔 원본 파일이 있는 경기는 시각 차이가 있어도 그대로 쓴다.
  if target.is_file() and not overwrite:
    return None
  if config.youtube_id is None:
    raise DownloadError(
      f"경기 '{config.match_id}' 설정에 video.youtube_id가 없다"
    )
  if config.youtube_offset_sec != 0:
    raise DownloadError(
      f"경기 '{config.match_id}'의 video.youtube_offset_sec가 "
      f"{config.youtube_offset_sec}이다. YouTube에서 받은 파일은 "
      "시각 차이가 없으므로 0으로 둔다"
    )
  target.parent.mkdir(parents=True, exist_ok=True)
  download = downloader or _download_with_ytdlp
  info = download(config.youtube_id, target, max_height)
  if not target.is_file():
    raise DownloadError(f"받은 파일이 없다: {target}")
  return info
