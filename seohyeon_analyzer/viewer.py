"""사람별 재생 화면.

  python -m seohyeon_analyzer.viewer <YouTube 주소>

분석 결과로 재생 화면(viewer.html)을 만들고 이 컴퓨터 안에서만
열리는 주소로 띄운다. 사람으로 묶은 M5 결과(m5_result.json)가 있으면
그것을, 없으면 M2 결과(m2_result.json)를 쓴다. 화면에서 할 수 있는 일:

- 영상 위에 사람 박스가 겹쳐 그려진다. 사람을 누르면 그 사람이
  골라지고 지금 구간의 처음부터 재생된다.
- 오른쪽 목록에서 사람을 누르면 그 사람이 나온 구간을 차례로
  재생한다. 구간이 끝나면 다음 구간으로 넘어간다.

재생은 YouTube 재생기의 구간 이동으로 한다. 영상을 잘라 만든 파일은
없다. YouTube 재생기를 쓸 수 없으면(퍼가기 제한, 접속 불가) 받아 둔
영상 파일을 그대로 재생한다.

서버가 필요한 이유: YouTube 재생기는 파일을 직접 연 화면(file://)
에서 동작하지 않는다.
"""

import argparse
import json
import os
import sys
import webbrowser
from functools import partial
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .match_config import MatchConfig
from .match_lookup import MatchLookupError, find_match_config
from .youtube_link import YoutubeLinkError

_TEMPLATE = Path(__file__).with_name("viewer_template.html")
_PLACEHOLDER = "/*DATA*/null"
_CHUNK = 1 << 16


class ViewerError(RuntimeError):
  """재생 화면을 만들 수 없을 때."""


def _people(result: dict):
  """재생 화면의 사람 목록과 Track 번호 → 사람 번호.

  M5 결과면 묶인 사람을 쓴다. 사람으로 묶이지 않은 Track(빙판 밖,
  너무 짧은 것)과 M2 결과의 Track은 Track 하나가 한 사람이 된다.
  """
  people, owner = [], {}
  by_id = {t["track_id"]: t for t in result["tracks"]}
  for person in result.get("people", []):
    ids = [e["track_id"] for e in person["tracks"]]
    for track_id in ids:
      owner[track_id] = person["person_id"]
    number = person["number"]
    people.append({
      "id": person["person_id"],
      "label": person["label"],
      "short": f"{number}번" if number is not None
      else f"?{person['person_id']}",
      "team": person["team"],
      "number": number,
      "status": person["status"],
      "on": "on_ice",
      "tracks": ids,
      "segs": [
        [s["start_sec"], s["end_sec"], s["status"]]
        for s in person["segments"]
      ],
    })
  next_id = max((p["id"] for p in people), default=0) + 1
  for track_id, track in by_id.items():
    if track_id in owner:
      continue
    owner[track_id] = next_id
    people.append({
      "id": next_id,
      "label": f"T{track_id}",
      "short": f"T{track_id}",
      "team": None,
      "number": None,
      "status": None,
      "on": track["on_ice"],
      "tracks": [track_id],
      "segs": [[track["start_sec"], track["end_sec"], None]],
    })
    next_id += 1
  return people, owner


def viewer_data(result: dict, config: MatchConfig, html_dir) -> dict:
  """M2나 M5 결과를 재생 화면이 쓰는 형태로 줄인다."""
  people, owner = _people(result)
  size = result["frame_size"]
  offset = result["frame_offset"]
  tracks = result["tracks"]
  start = result["range"]["start_sec"]
  end = result["range"]["end_sec"]
  if end is None:
    end = max((t["end_sec"] for t in tracks), default=start)
  step = 1.0 / result["range"]["sample_fps"]
  return {
    "title": config.match_id,
    "youtubeId": result.get("youtube_id"),
    "youtubeOffset": result.get("youtube_offset_sec", 0.0),
    "range": {"start": start, "end": end},
    # 박스 좌표는 video_area를 잘라낸 화면 기준이다. 재생기는 영상
    # 전체를 보여 주므로 전체 크기와 잘라낸 위치를 함께 넘긴다.
    "video": dict(zip(("width", "height"), _full_size(config, size))),
    "offset": offset,
    # 이보다 길게 비는 구간에는 박스를 그리지 않는다.
    "maxGap": round(step * 2.5, 3),
    "videoUrl": "/video",
    # 화면 파일을 직접 열었을 때 쓰는 영상 파일의 상대 경로
    "videoFile": Path(
      os.path.relpath(config.video_path.resolve(), Path(html_dir).resolve())
    ).as_posix(),
    "tracks": [
      {
        "id": t["track_id"],
        "p": owner[t["track_id"]],
        "s": t["start_sec"],
        "e": t["end_sec"],
        "on": t["on_ice"],
        "ratio": t["on_ice_ratio"],
        "b": [[b["time_sec"], *b["box"]] for b in t["boxes"]],
      }
      for t in tracks
    ],
    # 사람으로 묶은 결과(M5)인지
    "grouped": "people" in result,
    "people": people,
  }


def default_result(match_id, data_dir="data") -> Path:
  """재생 화면에 쓸 결과 파일. 사람으로 묶은 M5 결과가 있으면 그것."""
  m5 = Path(data_dir) / "m5" / match_id / "m5_result.json"
  if m5.is_file():
    return m5
  return Path(data_dir) / "m2" / match_id / "m2_result.json"


def _full_size(config: MatchConfig, size):
  """영상 전체 크기. 잘라내지 않았으면 결과의 화면 크기 그대로다."""
  if config.video_area is None:
    return size["width"], size["height"]
  import cv2

  cap = cv2.VideoCapture(str(config.video_path))
  try:
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
  finally:
    cap.release()
  if width <= 0 or height <= 0:
    raise ViewerError(f"영상 크기를 읽을 수 없다: {config.video_path}")
  return width, height


def build_viewer(result_path, config: MatchConfig) -> Path:
  """결과 파일(m5_result.json, m2_result.json) 옆에 viewer.html을 만든다."""
  result_path = Path(result_path)
  if not result_path.is_file():
    raise ViewerError(
      f"분석 결과가 없다: {result_path}. "
      "python -m seohyeon_analyzer.m5로 먼저 만든다"
    )
  result = json.loads(result_path.read_text(encoding="utf-8"))
  data = viewer_data(result, config, result_path.parent)
  # "</script>"가 값 안에 있어도 화면이 깨지지 않게 "<"를 바꿔 쓴다.
  encoded = json.dumps(data, ensure_ascii=False).replace("<", "\\u003c")
  template = _TEMPLATE.read_text(encoding="utf-8")
  if template.count(_PLACEHOLDER) != 1:
    raise ViewerError("재생 화면 틀에서 값을 넣을 자리를 찾을 수 없다")
  out = result_path.with_name("viewer.html")
  out.write_text(
    template.replace(_PLACEHOLDER, encoded), encoding="utf-8"
  )
  return out


def parse_range(header, size):
  """Range 머리글에서 (시작, 끝)을 구한다. 끝은 포함한다.

  머리글이 없으면 None, 받아들일 수 없으면 ValueError.
  """
  if not header:
    return None
  unit, _, spec = header.partition("=")
  if unit.strip() != "bytes" or "," in spec:
    raise ValueError(header)
  first, _, last = spec.strip().partition("-")
  if first == "":
    # "-500": 끝에서 500바이트
    length = int(last)
    if length <= 0:
      raise ValueError(header)
    return max(0, size - length), size - 1
  start = int(first)
  end = int(last) if last else size - 1
  if start < 0 or start >= size or end < start:
    raise ValueError(header)
  return start, min(end, size - 1)


class _Handler(BaseHTTPRequestHandler):
  """화면 파일과 영상 파일 둘만 내준다. 다른 경로는 없다.

  영상은 Range 요청을 받는다. 브라우저가 영상의 중간으로 이동하려면
  필요하다.
  """

  def __init__(self, *args, html_path, video_path, **kwargs):
    self.html_path = html_path
    self.video_path = video_path
    super().__init__(*args, **kwargs)

  def log_message(self, format, *args):
    pass

  def do_HEAD(self):
    self._respond(body=False)

  def do_GET(self):
    self._respond(body=True)

  def _respond(self, body):
    path = self.path.split("?", 1)[0]
    if path in ("/", "/viewer.html"):
      self._send_file(self.html_path, "text/html; charset=utf-8", body)
    elif path == "/video":
      self._send_file(self.video_path, "video/mp4", body)
    else:
      self.send_error(HTTPStatus.NOT_FOUND)

  def _send_file(self, path, content_type, body):
    try:
      size = path.stat().st_size
    except OSError:
      self.send_error(HTTPStatus.NOT_FOUND)
      return
    try:
      span = parse_range(self.headers.get("Range"), size)
    except ValueError:
      self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
      self.send_header("Content-Range", f"bytes */{size}")
      self.end_headers()
      return
    start, end = span if span else (0, size - 1)
    self.send_response(
      HTTPStatus.PARTIAL_CONTENT if span else HTTPStatus.OK
    )
    self.send_header("Content-Type", content_type)
    self.send_header("Accept-Ranges", "bytes")
    self.send_header("Content-Length", str(max(0, end - start + 1)))
    self.send_header("Cache-Control", "no-store")
    if span:
      self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
    self.end_headers()
    if not body or size == 0:
      return
    try:
      with open(path, "rb") as f:
        f.seek(start)
        left = end - start + 1
        while left > 0:
          chunk = f.read(min(_CHUNK, left))
          if not chunk:
            break
          self.wfile.write(chunk)
          left -= len(chunk)
    except (BrokenPipeError, ConnectionResetError):
      # 브라우저가 이동하면서 받던 것을 끊는 것은 정상이다.
      pass


def make_server(html_path, video_path, port=0) -> ThreadingHTTPServer:
  """이 컴퓨터에서만 접속되는 서버를 만든다. port가 0이면 빈 번호."""
  handler = partial(
    _Handler, html_path=Path(html_path), video_path=Path(video_path)
  )
  return ThreadingHTTPServer(("127.0.0.1", port), handler)


def main(argv=None) -> int:
  parser = argparse.ArgumentParser(
    prog="python -m seohyeon_analyzer.viewer",
    description="분석 결과를 사람별 재생 화면으로 띄운다.",
  )
  parser.add_argument("link", help="YouTube 주소 또는 11자 영상 ID")
  parser.add_argument("--configs", default="configs", help="경기 설정 폴더")
  parser.add_argument(
    "--result",
    help="결과 파일 (기본: data/m5/<경기 ID>/m5_result.json, "
    "없으면 data/m2/<경기 ID>/m2_result.json)",
  )
  parser.add_argument("--port", type=int, default=8765, help="서버 번호")
  parser.add_argument(
    "--no-serve", action="store_true", help="화면 파일만 만들고 끝낸다"
  )
  parser.add_argument(
    "--no-open", action="store_true", help="브라우저를 자동으로 열지 않는다"
  )
  args = parser.parse_args(argv)

  try:
    config = find_match_config(args.link, args.configs)
    result = args.result or default_result(config.match_id)
    html = build_viewer(result, config)
  except (YoutubeLinkError, MatchLookupError, ViewerError) as e:
    print(f"오류: {e}", file=sys.stderr)
    return 2
  print(f"재생 화면: {html}")
  if args.no_serve:
    return 0

  try:
    server = make_server(html, config.video_path, args.port)
  except OSError as e:
    print(f"오류: {args.port}번을 쓸 수 없다: {e}", file=sys.stderr)
    return 2
  url = f"http://127.0.0.1:{server.server_address[1]}/"
  print(f"브라우저에서 연다: {url}  (끝내려면 Ctrl+C)")
  if not args.no_open:
    webbrowser.open(url)
  try:
    server.serve_forever()
  except KeyboardInterrupt:
    pass
  finally:
    server.server_close()
  return 0


if __name__ == "__main__":
  sys.exit(main())
