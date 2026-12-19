"""웹 화면 서버 (1차 범위).

  python -m seohyeon_analyzer.web serve

로그인(P1), 경기 목록(P2), 경기 상세(P4), 구간 선택(P5), 진행
상황(P6), 재생·확인(P7)을 내준다.
화면 구성은 docs/plans/2026-12-19-web-service-screens.md를 따른다.

표준 라이브러리의 HTTP 서버로 만들었다. 이 컴퓨터나 같은 공유기
안에서 시험하는 용도다. HTTPS가 없으므로 인터넷에 그대로 내놓으면
안 된다.

화면 파일(static/)은 로그인 없이 내주고, 자료는 모두 /api/ 아래에서
로그인한 사용자에게만, 그 사용자가 볼 수 있는 경기만 내준다.
"""

import json
import re
import threading
import time
from functools import partial
from http import HTTPStatus
from http.cookies import SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from .. import edits as edits_module
from .. import viewer
from ..match_config import ConfigError, load_match_config
from . import jobs as jobs_module
from . import manage
from . import matches as matches_module
from . import playback
from . import retention
from . import players as players_module
from . import uploads as uploads_module
from .store import (
  ACTIVE,
  CANCELED,
  FAILED,
  QUEUED,
  SESSION_SEC,
  Store,
  StoreError,
)

STATIC = Path(__file__).with_name("static")
_MATCH_ID = r"[A-Za-z0-9_-]{1,80}"
_COOKIE = "sid"
_MAX_BODY = 1 << 20
_CHUNK = 1 << 16
_TYPES = {
  ".html": "text/html; charset=utf-8",
  ".css": "text/css; charset=utf-8",
  ".js": "text/javascript; charset=utf-8",
}
# 화면 주소 → 화면 파일
_PAGES = [
  (re.compile(r"/login"), "login.html"),
  (re.compile(r"/"), "index.html"),
  (re.compile(r"/matches/new"), "new.html"),
  (re.compile(rf"/matches/{_MATCH_ID}"), "match.html"),
  (re.compile(rf"/matches/{_MATCH_ID}/view"), "view.html"),
  (re.compile(rf"/matches/{_MATCH_ID}/analyze"), "analyze.html"),
  (re.compile(rf"/matches/{_MATCH_ID}/players"), "players.html"),
  (re.compile(r"/jobs"), "jobs.html"),
  (re.compile(r"/settings"), "settings.html"),
  (re.compile(r"/admin/users"), "admin_users.html"),
  (re.compile(r"/admin/jobs"), "admin_jobs.html"),
  (re.compile(r"/invite/[\w-]{10,80}"), "invite.html"),
]
# 로그인하지 않아도 여는 화면
_OPEN_PAGES = ("login.html", "invite.html")
VIEW_CACHE = matches_module.VIEW_CACHE


def _with_config_names(result: dict, config, label) -> dict:
  """팀 이름을 지금 경기 설정의 것으로 바꾼 결과(원본은 그대로 둔다).

  결과 파일에는 분석할 때의 팀 이름이 들어 있다. 분석 뒤에 팀 이름을
  고칠 수 있으므로 화면에는 지금 이름과 그 이름으로 만든 이름표를
  보낸다.
  """
  teams = result.get("teams")
  if not teams or "names" not in teams:
    return result
  names = dict(teams["names"])
  for team in config.teams:
    if team.key in names:
      names[team.key] = team.name
  changed = {**result, "teams": {**teams, "names": names}}
  if "people" in result:
    changed["people"] = [
      {**person, "label": label(person, names)}
      for person in result["people"]
    ]
  return changed


class Views:
  """재생·확인 화면에 보낼 자료를 만들고 결과 폴더에 담아 둔다.

  결과 파일(수십 MB)을 요청마다 읽지 않으려고, 화면용으로 줄인
  자료(web_view.json)와 박스 조각(viewer_boxes/)을 결과 폴더에 만들어
  두고 결과나 직접 지정 내용이 바뀌었을 때만 다시 만든다.
  """

  def __init__(self):
    self._lock = threading.Lock()
    self._raw = None  # (결과 파일, 고친 시각, 내용)

  def raw(self, result_path: Path) -> dict:
    """결과 파일의 내용. 마지막으로 읽은 것 하나를 기억해 둔다."""
    stamp = result_path.stat().st_mtime
    if self._raw is None or self._raw[:2] != (result_path, stamp):
      self._raw = (
        result_path, stamp,
        json.loads(result_path.read_text(encoding="utf-8")),
      )
    return self._raw[2]

  def prepare(self, result_path, config) -> Path:
    """화면용 자료 파일의 위치. 낡았으면 다시 만든다."""
    from ..m5 import person_label

    result_path = Path(result_path)
    folder = result_path.parent
    cache = folder / VIEW_CACHE
    edits_file = viewer.edits_path(result_path)
    with self._lock:
      newest = result_path.stat().st_mtime
      if edits_file.is_file():
        newest = max(newest, edits_file.stat().st_mtime)
      boxes = folder / viewer.BOX_DIR
      boxes_old = (
        not boxes.is_dir()
        or boxes.stat().st_mtime < result_path.stat().st_mtime
      )
      if cache.is_file() and cache.stat().st_mtime >= newest \
          and not boxes_old:
        return cache
      raw = self.raw(result_path)
      result = edits_module.apply_edits(
        raw, edits_module.load_edits(edits_file), person_label
      )
      data = viewer.viewer_data(
        _with_config_names(result, config, person_label), config, folder
      )
      # 웹에서는 올린 영상 파일로만 재생한다(YouTube 재생기 없음).
      for key in ("videoFile", "videoUrl", "youtubeId", "youtubeOffset"):
        data.pop(key, None)
      if boxes_old:
        viewer.write_box_chunks(raw, folder)
      temp = cache.with_suffix(".tmp")
      temp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
      temp.replace(cache)
      return cache

  def edited(self, result_path) -> dict:
    """직접 지정한 팀·번호를 반영한 분석 결과 전체(내보내기용)."""
    from ..m5 import person_label

    result_path = Path(result_path)
    with self._lock:
      return edits_module.apply_edits(
        self.raw(result_path),
        edits_module.load_edits(viewer.edits_path(result_path)),
        person_label,
      )

  def edit(self, result_path, request: dict):
    """팀·번호 직접 지정을 edits.json에 반영한다."""
    result_path = Path(result_path)
    with self._lock:
      raw = self.raw(result_path)
      if "people" not in raw:
        raise edits_module.EditError(
          "사람으로 묶은 결과(M5)에서만 고칠 수 있다"
        )
      track_ids = request.get("tracks")
      if not isinstance(track_ids, list) or not track_ids or not all(
        isinstance(i, int) and not isinstance(i, bool) for i in track_ids
      ):
        raise edits_module.EditError("Track 번호 목록이 필요하다")
      path = viewer.edits_path(result_path)
      saved = edits_module.load_edits(path)
      if request.get("clear"):
        saved = edits_module.clear(raw, saved, track_ids)
      else:
        saved = edits_module.assign(
          raw, saved, track_ids, request.get("team"), request.get("number")
        )
      edits_module.save_edits(path, saved)


def video_info(path: Path) -> dict:
  """영상 파일의 크기·길이. 파일이 없으면 exists가 거짓이다."""
  if not path.is_file():
    return {"exists": False}
  import cv2

  cap = cv2.VideoCapture(str(path))
  try:
    fps = float(cap.get(cv2.CAP_PROP_FPS)) or 0.0
    frames = float(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    info = {
      "exists": True,
      "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
      "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
      "fps": round(fps, 2),
      "duration_sec": round(frames / fps, 1) if fps > 0 else None,
      "size_bytes": path.stat().st_size,
    }
  finally:
    cap.release()
  return info


def analysis_summary(result: dict) -> dict:
  """분석 결과에서 목록 화면에 보일 수치만 뽑는다."""
  identity = result.get("summary", {}).get("m5_identity", {})
  tracks = result.get("tracks", [])
  end = result["range"]["end_sec"]
  if end is None:
    end = max((t["end_sec"] for t in tracks), default=0.0)
  return {
    "start_sec": result["range"]["start_sec"],
    "end_sec": end,
    "people": identity.get("people"),
    "people_with_number": identity.get("people_with_number"),
    "people_confirmed": identity.get("people_confirmed"),
    "people_unknown": identity.get("people_unknown"),
    "tracks": len(tracks),
    "not_in_roster": result.get("summary", {}).get("m4_number", {}).get(
      "tracks_by_status", {}
    ).get("not_in_roster", 0),
  }


class App:
  """서버가 쓰는 것들: 저장소, 화면용 자료, 열어 본 영상 정보."""

  def __init__(self, store: Store):
    self.store = store
    self.views = Views()
    self.uploads = uploads_module.Uploads(store)
    self._videos = {}

  def config_of(self, match: dict):
    return load_match_config(match["config_path"])

  def video_of(self, config) -> dict:
    key = str(config.video_path)
    # 보관 기간이 지나 지워졌을 수 있으므로 파일이 있는지는 매번 본다.
    if not config.video_path.is_file():
      self._videos.pop(key, None)
      return {"exists": False}
    if key not in self._videos:
      self._videos[key] = video_info(config.video_path)
    return self._videos[key]

  def pick_analysis(self, match: dict, analysis_id=None):
    """볼 분석. 번호를 주지 않으면 끝난 것 중 가장 긴 구간의 것."""
    done = [
      a for a in match["analyses"]
      if a["status"] == "done" and a["result_path"]
      and Path(a["result_path"]).is_file()
    ]
    if analysis_id is not None:
      done = [a for a in done if a["id"] == analysis_id]
    if not done:
      return None
    return max(
      done,
      key=lambda a: (
        (a["summary"].get("end_sec") or 0) - a["start_sec"], a["created"]
      ),
    )

  def jobs_payload(self, user) -> dict:
    """진행 상황(P6)에 보낼 자료: 이 사용자가 볼 수 있는 경기의 분석.

    남은 시간은 앞에 선 분석(남의 것 포함)까지 더해 어림한다.
    """
    store = self.store
    speed = store.speed_factor(jobs_module.DEFAULT_SPEED)
    ahead = 0.0  # 이 분석이 시작될 때까지 남은 시간(초)
    position = 0
    shown = []
    perms = {}
    for job in store.jobs():
      guess = jobs_module.estimate(job, speed)
      active = job["status"] in ACTIVE
      wait = ahead if job["status"] == QUEUED else 0.0
      if active:
        position += 1
        ahead += guess["remaining_sec"]
      if job["match_id"] not in perms:
        match = store.match_for(job["match_id"], user)
        perms[job["match_id"]] = match["perm"] if match else None
      perm = perms[job["match_id"]]
      if perm is None:
        continue
      progress = job["progress"] or {}
      shown.append({
        "id": job["id"], "match_id": job["match_id"],
        "title": job["title"], "start_sec": job["start_sec"],
        "end_sec": job["end_sec"], "status": job["status"],
        "stage": progress.get("stage"),
        "done": progress.get("done", 0), "total": progress.get("total", 0),
        "percent": 100 if job["status"] == "done" else guess["percent"],
        "remaining_sec": guess["remaining_sec"] if active else 0,
        "wait_sec": round(wait),
        "position": position if active else None,
        "error": job["error"], "user_name": job["user_name"],
        "created": job["created"], "finished": job["finished"],
        "can_manage": perm == "owner",
      })
    return {
      "jobs": shown, "speed": speed, "wait_sec": round(ahead),
      "max_active": jobs_module.MAX_ACTIVE_JOBS,
      "min_range_sec": jobs_module.MIN_RANGE_SEC,
    }

  def match_payload(self, match: dict) -> dict:
    """경기 상세 화면(P4)에 보낼 자료."""
    config = self.config_of(match)
    active = self.pick_analysis(match)
    payload = {
      k: match[k]
      for k in (
        "id", "title", "match_date", "competition", "owner_name", "mine",
        "perm",
      )
    }
    payload["analyses"] = [
      {
        "id": a["id"], "start_sec": a["start_sec"],
        "end_sec": a["summary"].get("end_sec", a["end_sec"]),
        "status": a["status"], "created": a["created"],
        "summary": a["summary"],
        "active": active is not None and a["id"] == active["id"],
      }
      for a in match["analyses"]
    ]
    payload["teams"] = [
      {
        "key": t.key, "name": t.name,
        "colors": [list(c) for c in t.colors],
        "roster": [{"number": p.number, "name": p.name} for p in t.roster],
      }
      for t in config.teams
    ]
    payload["video"] = {
      **self.video_of(config), **matches_module.video_state(self, match),
    }
    payload["busy"] = self.store.match_busy(match["id"])
    if match["perm"] == "owner":
      payload["shares"] = self.store.shares(match["id"])
    return payload


class _Counted:
  """정해진 길이까지만 읽는 입력. 남은 것을 읽어 버릴 수 있다."""

  def __init__(self, stream, length):
    self._stream = stream
    self._left = length

  def read(self, size):
    data = self._stream.read(min(size, self._left))
    self._left -= len(data)
    return data

  def drain(self):
    while self._left > 0 and self.read(_CHUNK):
      pass


class Handler(BaseHTTPRequestHandler):
  server_version = "SeohyeonWeb"
  # 말없이 붙어만 있는 연결을 끊는다(초).
  timeout = 120

  def __init__(self, *args, app: App, **kwargs):
    self.app = app
    super().__init__(*args, **kwargs)

  def log_message(self, format, *args):
    pass

  # ---- 공통 ----------------------------------------------------------

  def _token(self):
    cookie = SimpleCookie(self.headers.get("Cookie") or "")
    return cookie[_COOKIE].value if _COOKIE in cookie else None

  def _user(self):
    return self.app.store.session_user(self._token())

  def _json(self, data, status=HTTPStatus.OK, headers=()):
    body = json.dumps(data, ensure_ascii=False).encode("utf-8")
    self.send_response(status)
    self.send_header("Content-Type", "application/json; charset=utf-8")
    self.send_header("Content-Length", str(len(body)))
    self.send_header("Cache-Control", "no-store")
    for name, value in headers:
      self.send_header(name, value)
    self.end_headers()
    if self.command != "HEAD":
      self.wfile.write(body)

  def _download(self, body: bytes, name, content_type):
    """받아 저장하는 파일로 보낸다. name은 영문·숫자 이름이어야 한다."""
    self.send_response(HTTPStatus.OK)
    self.send_header("Content-Type", content_type)
    self.send_header("Content-Length", str(len(body)))
    self.send_header(
      "Content-Disposition", f'attachment; filename="{name}"'
    )
    self.send_header("Cache-Control", "no-store")
    self.end_headers()
    if self.command != "HEAD":
      self.wfile.write(body)

  def _error(self, status, message):
    self._json({"error": message}, status)

  def _file(self, path: Path, content_type):
    """파일을 보낸다. Range 요청을 받는다(영상 이동에 필요)."""
    try:
      size = path.stat().st_size
    except OSError:
      self._error(HTTPStatus.NOT_FOUND, "없는 파일입니다.")
      return
    try:
      span = viewer.parse_range(self.headers.get("Range"), size)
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
    if self.command == "HEAD" or size == 0:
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
      pass  # 브라우저가 이동하면서 받던 것을 끊는 것은 정상이다.

  def _body(self) -> dict:
    """POST로 받은 JSON. 이 화면에서 보낸 요청만 받는다."""
    # 다른 웹사이트가 로그인된 브라우저로 몰래 보내는 요청을 막는다.
    # 브라우저는 다른 사이트의 요청에 이 머리글을 붙이지 못한다.
    if (
      self.headers.get("X-Requested-With") != "fetch"
      or "application/json" not in (self.headers.get("Content-Type") or "")
    ):
      raise PermissionError
    length = int(self.headers.get("Content-Length") or 0)
    if not 0 < length <= _MAX_BODY:
      raise ValueError("요청 크기가 맞지 않습니다.")
    data = json.loads(self.rfile.read(length))
    if not isinstance(data, dict):
      raise ValueError("요청 형식이 맞지 않습니다.")
    return data

  # ---- GET -----------------------------------------------------------

  def do_HEAD(self):
    self.do_GET()

  def do_GET(self):
    url = urlsplit(self.path)
    path = url.path.rstrip("/") or "/"
    if path.startswith("/api/"):
      self._api_get(path, parse_qs(url.query))
      return
    if path.startswith("/static/"):
      name = path[len("/static/"):]
      target = STATIC / name
      if re.fullmatch(r"[a-z0-9_.-]+", name) and target.suffix in _TYPES \
          and target.is_file():
        self._file(target, _TYPES[target.suffix])
      else:
        self._error(HTTPStatus.NOT_FOUND, "없는 주소입니다.")
      return
    for pattern, page in _PAGES:
      if pattern.fullmatch(path):
        if page not in _OPEN_PAGES and self._user() is None:
          self.send_response(HTTPStatus.FOUND)
          self.send_header("Location", "/login")
          self.end_headers()
          return
        self._file(STATIC / page, _TYPES[".html"])
        return
    self._error(HTTPStatus.NOT_FOUND, "없는 주소입니다.")

  def _api_get(self, path, query):
    user = self._user()
    answer = manage.get(self.app, user, path)
    if answer is not None:
      self._json(answer[1], answer[0])
      return
    if user is None:
      self._error(HTTPStatus.UNAUTHORIZED, "로그인이 필요합니다.")
      return
    store = self.app.store
    if path == "/api/jobs":
      self._json(self.app.jobs_payload(user))
      return
    if path == "/api/uploads":
      uploads = self.app.uploads
      self._json({
        "uploads": [
          uploads_module.upload_view(u)
          for u in store.uploads_for(user["id"])
        ],
        "space": uploads.space(user),
        "teams": sorted(uploads.saved_teams(user)),
        "extensions": list(uploads_module.EXTENSIONS),
        "chunk": uploads_module.CHUNK_SEND,
        "speed": store.speed_factor(jobs_module.DEFAULT_SPEED),
      })
      return
    if path == "/api/matches":
      matches = []
      # 올린 영상의 보관 상태: 경기 ID → 지워질 시각 등
      keeping = {
        v["id"]: {
          "delete_at": retention.delete_at(v),
          "after_review": retention.after_review(v),
        }
        for v in store.uploaded_videos()
      }
      for match in store.matches_for(user):
        active = self.app.pick_analysis(match)
        try:
          video = self.app.video_of(self.app.config_of(match))
        except (ConfigError, OSError):
          video = {"exists": False}
        matches.append({
          "id": match["id"], "title": match["title"],
          "match_date": match["match_date"],
          "competition": match["competition"],
          "owner_name": match["owner_name"], "mine": match["mine"],
          "perm": match["perm"],
          "analysis_count": len(match["analyses"]),
          "analysis": None if active is None else {
            "start_sec": active["start_sec"], **active["summary"],
          },
          "video": {
            **video, "delete_at": None, "after_review": False,
            **keeping.get(match["id"], {}),
          },
        })
      self._json({"matches": matches})
      return
    found = re.fullmatch(rf"/api/matches/({_MATCH_ID})(/.*)?", path)
    if not found:
      self._error(HTTPStatus.NOT_FOUND, "없는 주소입니다.")
      return
    match = store.match_for(found.group(1), user)
    if match is None:
      # 없는 경기와 볼 수 없는 경기를 구별해 알려 주지 않는다.
      self._error(HTTPStatus.NOT_FOUND, "없는 경기입니다.")
      return
    rest = found.group(2) or ""
    try:
      config = self.app.config_of(match)
    except (ConfigError, OSError) as e:
      self._error(HTTPStatus.INTERNAL_SERVER_ERROR, f"경기 설정 오류: {e}")
      return
    if rest == "":
      self._json(self.app.match_payload(match))
      return
    if rest == "/video":
      # q=orig 원본, q=play 재생용 사본, 그 밖에는 서버가 고른다.
      self._file(playback.choose(
        store, self.app.uploads.root, match["id"], config.video_path,
        query.get("q", [""])[0], query.get("small", [""])[0] == "1",
      ), "video/mp4")
      return
    if rest == "/log":
      self._json({"log": store.edit_log(match["id"])})
      return
    wanted = query.get("analysis", [None])[0]
    analysis = self.app.pick_analysis(
      match, int(wanted) if wanted and wanted.isdigit() else None
    )
    if analysis is None:
      self._error(HTTPStatus.NOT_FOUND, "끝난 분석이 없습니다.")
      return
    result_path = Path(analysis["result_path"])
    if rest == "/view":
      cache = self.app.views.prepare(result_path, config)
      data = json.loads(cache.read_text(encoding="utf-8"))
      data.update(
        title=match["title"], matchId=match["id"],
        analysisId=analysis["id"], perm=match["perm"],
        hasVideo=config.video_path.is_file(),
        playback=playback.state(store, match["id"])["playback"],
        teamsInfo=[
          {
            "key": t.key, "name": t.name,
            "roster": [
              {"number": p.number, "name": p.name} for p in t.roster
            ],
          }
          for t in config.teams
        ],
      )
      self._json(data)
      return
    if rest == "/players" or rest.startswith("/export/"):
      cache = self.app.views.prepare(result_path, config)
      table = players_module.player_table(
        json.loads(cache.read_text(encoding="utf-8")), config
      )
      if rest == "/players":
        for player in table["players"]:
          del player["segs"]
        table.update(
          title=match["title"], matchId=match["id"],
          analysisId=analysis["id"],
          range={
            "start": analysis["start_sec"],
            "end": analysis["summary"].get("end_sec", analysis["end_sec"]),
          },
        )
        self._json(table)
        return
      # 영상이나 영상을 잘라 만든 파일은 내보내지 않는다.
      name = rest[len("/export/"):]
      if name == "players.csv":
        body = players_module.summary_csv(table)
      elif name == "segments.csv":
        body = players_module.segments_csv(table)
      elif name == "result.json":
        body = json.dumps(
          self.app.views.edited(result_path), ensure_ascii=False
        ).encode("utf-8")
      else:
        self._error(HTTPStatus.NOT_FOUND, "없는 주소입니다.")
        return
      self._download(
        body, f"{match['id']}_{analysis['id']}_{name}",
        "application/json" if name.endswith(".json")
        else "text/csv; charset=utf-8",
      )
      return
    box = re.fullmatch(r"/boxes/(\d+\.js)", rest)
    if box:
      self.app.views.prepare(result_path, config)
      self._file(
        result_path.parent / viewer.BOX_DIR / box.group(1), _TYPES[".js"]
      )
      return
    self._error(HTTPStatus.NOT_FOUND, "없는 주소입니다.")

  # ---- POST ----------------------------------------------------------

  def _upload_action(self, user, upload_id, action, data):
    uploads = self.app.uploads
    try:
      if upload_id is None:
        upload = uploads.begin(
          user, data.get("name"), data.get("size"), data.get("rights")
        )
        self._json({"upload": uploads_module.upload_view(upload)})
      elif action == "info":
        uploads.save_info(user, int(upload_id), data.get("info"))
        self._json({})
      elif action == "cancel":
        uploads.cancel(user, int(upload_id))
        self._json({})
      else:
        self._json(uploads.finish(user, int(upload_id), data.get("info")))
    except LookupError:
      self._error(HTTPStatus.NOT_FOUND, "없는 올리기입니다.")
    except StoreError as e:
      self._error(HTTPStatus.BAD_REQUEST, str(e))

  def do_PUT(self):
    """영상 조각을 받는다: PUT /api/uploads/<번호>?offset=<자리>"""
    url = urlsplit(self.path)
    found = re.fullmatch(r"/api/uploads/(\d+)", url.path.rstrip("/"))
    try:
      length = int(self.headers.get("Content-Length") or 0)
      offset = int(parse_qs(url.query).get("offset", [""])[0])
    except ValueError:
      length = offset = -1
    # 이 화면에서 보낸 요청만 받는다(_body와 같은 이유).
    if not found or self.headers.get("X-Requested-With") != "fetch":
      self._error(HTTPStatus.FORBIDDEN, "받을 수 없는 요청입니다.")
      return
    if not 0 < length <= uploads_module.CHUNK_MAX or offset < 0:
      self._error(
        HTTPStatus.REQUEST_ENTITY_TOO_LARGE, "조각 크기가 맞지 않습니다."
      )
      return
    user = self._user()
    if user is None:
      self._error(HTTPStatus.UNAUTHORIZED, "로그인이 필요합니다.")
      return
    body = _Counted(self.rfile, length)
    try:
      try:
        received = self.app.uploads.append(
          user, int(found.group(1)), offset, body, length
        )
        answer = ({"received": received}, HTTPStatus.OK)
      except uploads_module.OffsetMismatch as e:
        answer = ({"received": e.received}, HTTPStatus.CONFLICT)
      except LookupError:
        answer = ({"error": "없는 올리기입니다."}, HTTPStatus.NOT_FOUND)
      except StoreError as e:
        answer = ({"error": str(e)}, HTTPStatus.BAD_REQUEST)
      # 받지 않은 조각을 마저 읽어야 브라우저가 답을 받는다.
      body.drain()
      self._json(*answer)
    except OSError:
      pass  # 올리다 끊겼다. 받은 데까지는 남아 있다.

  def _job_action(self, user, job_id, action):
    status, message = _job_action_impl(
      self.app.store, user, job_id, action
    )
    if message:
      self._error(status, message)
    else:
      self._json({})

  def do_POST(self):
    path = urlsplit(self.path).path.rstrip("/")
    try:
      data = self._body()
    except PermissionError:
      self._error(HTTPStatus.FORBIDDEN, "받을 수 없는 요청입니다.")
      return
    except ValueError as e:
      self._error(HTTPStatus.BAD_REQUEST, str(e))
      return
    store = self.app.store
    if path == "/api/login":
      try:
        done = store.login(data.get("email", ""), data.get("password", ""))
      except StoreError as e:
        self._error(HTTPStatus.UNAUTHORIZED, str(e))
        return
      keep = f"; Max-Age={SESSION_SEC}" if data.get("keep") else ""
      self._json(
        {"user": done["user"]},
        headers=[(
          "Set-Cookie",
          f"{_COOKIE}={done['token']}; Path=/; HttpOnly; SameSite=Lax"
          + keep,
        )],
      )
      return
    if path == "/api/logout":
      store.logout(self._token())
      self._json(
        {},
        headers=[(
          "Set-Cookie",
          f"{_COOKIE}=; Path=/; HttpOnly; SameSite=Lax; Max-Age=0",
        )],
      )
      return
    user = self._user()
    answer = manage.post(self.app, user, path, data, self._token())
    if answer is not None:
      self._json(answer[1], answer[0])
      return
    if user is None:
      self._error(HTTPStatus.UNAUTHORIZED, "로그인이 필요합니다.")
      return
    found = re.fullmatch(r"/api/jobs/(\d+)/(cancel|retry)", path)
    if found:
      self._job_action(user, int(found.group(1)), found.group(2))
      return
    found = re.fullmatch(
      r"/api/uploads(?:/(\d+)/(info|finish|cancel))?", path
    )
    if found:
      self._upload_action(user, found.group(1), found.group(2), data)
      return
    found = re.fullmatch(
      rf"/api/matches/({_MATCH_ID})"
      r"/(edit|share|analyses|teams|delete|video/delete)", path
    )
    match = store.match_for(found.group(1), user) if found else None
    if match is None:
      self._error(HTTPStatus.NOT_FOUND, "없는 경기입니다.")
      return
    try:
      if found.group(2) == "analyses":
        if match["perm"] != "owner":
          raise PermissionError
        video = self.app.video_of(self.app.config_of(match))
        if not video.get("exists"):
          raise StoreError("서버에 영상이 없어 분석할 수 없습니다.")
        if not video.get("duration_sec"):
          raise StoreError("영상 길이를 읽을 수 없어 분석할 수 없습니다.")
        ids = store.queue_analyses(
          match["id"], user, data.get("ranges") or [],
          video["duration_sec"],
        )
        self._json({"ids": ids})
        return
      if found.group(2) == "share":
        if match["perm"] != "owner":
          raise PermissionError
        perm = None if data.get("remove") else data.get("perm")
        store.share(match["id"], data.get("email", ""), perm)
        self._json({"shares": store.shares(match["id"])})
        return
      if found.group(2) in ("delete", "video/delete"):
        if match["perm"] != "owner":
          raise PermissionError
        if found.group(2) == "delete":
          matches_module.delete_match(self.app, match)
        else:
          matches_module.delete_video(self.app, match)
        self._json({})
        return
      if match["perm"] not in ("owner", "edit"):
        raise PermissionError
      if found.group(2) == "teams":
        matches_module.save_teams(self.app, match, data.get("teams"))
        store.log_edit(match["id"], user["id"], {"teams": True})
        self._json(self.app.match_payload(
          store.match_for(match["id"], user)
        ))
        return
      analysis = self.app.pick_analysis(match, data.get("analysis"))
      if analysis is None:
        raise StoreError("끝난 분석이 없습니다.")
      result_path = Path(analysis["result_path"])
      self.app.views.edit(result_path, data)
      store.log_edit(match["id"], user["id"], {
        k: data.get(k) for k in ("tracks", "team", "number", "clear")
        if data.get(k) is not None
      })
      cache = self.app.views.prepare(result_path, self.app.config_of(match))
      view = json.loads(cache.read_text(encoding="utf-8"))
      owner = next(
        (t["p"] for t in view["tracks"] if t["id"] == data["tracks"][0]),
        None,
      )
      self._json({"person": owner})
    except PermissionError:
      self._error(HTTPStatus.FORBIDDEN, "권한이 없습니다.")
    except (StoreError, edits_module.EditError, ValueError) as e:
      self._error(HTTPStatus.BAD_REQUEST, str(e))


def _job_action_impl(store, user, job_id, action):
  """분석을 취소하거나 다시 줄 세운다. 경기 주인(과 관리자)만 한다."""
  job = store.job(job_id)
  match = store.match_for(job["match_id"], user) if job else None
  if match is None:
    return HTTPStatus.NOT_FOUND, "없는 분석입니다."
  if match["perm"] != "owner":
    return HTTPStatus.FORBIDDEN, "권한이 없습니다."
  if action == "cancel":
    changed = store.update_job(
      job_id, only_if=ACTIVE, status=CANCELED, finished=time.time()
    )
  else:
    changed = store.update_job(
      job_id, only_if=(FAILED, CANCELED), status=QUEUED, error=None,
      finished=None,
    )
  if not changed:
    return HTTPStatus.BAD_REQUEST, "이미 끝났거나 상태가 바뀌었습니다."
  return HTTPStatus.OK, None


def make_server(store: Store, host="127.0.0.1", port=0):
  """서버를 만든다. port가 0이면 빈 번호를 쓴다."""
  return ThreadingHTTPServer(
    (host, port), partial(Handler, app=App(store))
  )
