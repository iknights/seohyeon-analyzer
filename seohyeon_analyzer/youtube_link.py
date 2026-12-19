"""YouTube 주소 다루기.

경기 설정의 youtube_id(없어도 된다)를 확인하고, 재생 화면이 쓸 재생
주소를 만든다. 분석 입력은 영상 파일이며 YouTube 주소로 경기를
찾거나 영상을 내려받지 않는다(2026-12-19 결정). 이 모듈은 네트워크에
접속하지 않는다.
"""

import re
from typing import Optional
from urllib.parse import parse_qs, urlsplit

_VIDEO_ID = re.compile(r"^[A-Za-z0-9_-]{11}$")
_HOSTS = ("youtube.com", "youtube-nocookie.com")
_SHORT_HOST = "youtu.be"
# 주소 경로가 "/<종류>/<영상 ID>" 꼴인 것들
_PATH_KINDS = ("live", "shorts", "embed", "v")


class YoutubeLinkError(ValueError):
  """YouTube 주소에서 영상 ID를 찾을 수 없을 때."""


def is_video_id(text) -> bool:
  """11자 영상 ID 형식인지."""
  return isinstance(text, str) and bool(_VIDEO_ID.match(text))


def _candidate(text):
  """주소에서 영상 ID가 있을 자리의 글자를 꺼낸다. 없으면 None."""
  # "youtu.be/..."처럼 앞부분을 뺀 주소도 받는다.
  url = text if "://" in text else "https://" + text
  parts = urlsplit(url)
  host = (parts.hostname or "").lower()
  segments = [s for s in parts.path.split("/") if s]

  if host == _SHORT_HOST or host.endswith("." + _SHORT_HOST):
    return segments[0] if segments else None
  if not any(host == h or host.endswith("." + h) for h in _HOSTS):
    return None
  if segments and segments[0] == "watch":
    values = parse_qs(parts.query).get("v")
    return values[0] if values else None
  if len(segments) >= 2 and segments[0] in _PATH_KINDS:
    return segments[1]
  return None


def parse_youtube_id(text) -> str:
  """YouTube 주소 또는 영상 ID에서 11자 영상 ID를 뽑는다.

  받는 형태: 영상 ID 자체, watch?v=, youtu.be/, /live/, /shorts/,
  /embed/. 재생 시각(t=) 같은 나머지 값은 무시한다.
  """
  if not isinstance(text, str) or not text.strip():
    raise YoutubeLinkError("YouTube 주소가 비어 있다")
  text = text.strip()
  if is_video_id(text):
    return text
  try:
    video_id = _candidate(text)
  except ValueError:
    video_id = None
  if not is_video_id(video_id):
    raise YoutubeLinkError(
      f"YouTube 주소에서 영상 ID를 찾을 수 없다: {text!r}"
    )
  return video_id


def watch_url(video_id, time_sec: Optional[float] = None) -> str:
  """영상 재생 주소. time_sec를 주면 그 시각(초)부터 재생한다.

  초 아래는 버린다. 태그 구간의 시작이 잘리지 않게 하기 위해서다.
  """
  if not is_video_id(video_id):
    raise YoutubeLinkError(f"11자 영상 ID가 아니다: {video_id!r}")
  url = f"https://www.youtube.com/watch?v={video_id}"
  if time_sec is None:
    return url
  if time_sec < 0:
    raise ValueError(f"time_sec는 0 이상이어야 한다: {time_sec}")
  return f"{url}&t={int(time_sec)}s"
