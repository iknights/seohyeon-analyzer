import json
import threading
import urllib.error
import urllib.request

import pytest

from seohyeon_analyzer.match_lookup import create_match_config
from seohyeon_analyzer.web.server import analysis_summary, make_server
from seohyeon_analyzer.web.store import (
  LOCK_SEC,
  MAX_FAILS,
  SESSION_SEC,
  Store,
  StoreError,
)
from test_edits import ID, result as m5_result

PASSWORD = "testpass1"
SEND = {"Content-Type": "application/json", "X-Requested-With": "fetch"}


@pytest.fixture
def store(tmp_path):
  store = Store(tmp_path / "web" / "app.db")
  store.add_user("coach@test.local", "코치", PASSWORD, "coach")
  store.add_user("edit@test.local", "고치는 부모", PASSWORD)
  store.add_user("view@test.local", "보는 부모", PASSWORD)
  store.add_user("other@test.local", "남", PASSWORD)
  return store


@pytest.fixture
def site(tmp_path, store):
  """경기 하나와 M5 결과가 등록된 서버. (주소, 저장소, 결과 파일)"""
  video = tmp_path / "data" / f"{ID}.mp4"
  video.parent.mkdir(parents=True)
  video.write_bytes(bytes(range(256)) * 4)
  config_file = create_match_config(video, tmp_path / "configs")
  result_file = tmp_path / "data" / "m5" / ID / "m5_result.json"
  result_file.parent.mkdir(parents=True)
  data = m5_result()
  result_file.write_text(json.dumps(data), "utf-8")
  owner = store.user_by_email("coach@test.local")
  store.add_match(
    ID, "레드 vs 화이트", owner["id"], config_file, "2026-12-19",
    "시험 대회",
  )
  summary = analysis_summary(data)
  store.add_analysis(
    ID, summary["start_sec"], summary["end_sec"], result_file, summary
  )
  store.share(ID, "edit@test.local", "edit")
  store.share(ID, "view@test.local", "view")
  server = make_server(store)
  thread = threading.Thread(target=server.serve_forever, daemon=True)
  thread.start()
  yield f"http://127.0.0.1:{server.server_address[1]}", store, result_file
  server.shutdown()
  server.server_close()


def call(base, path, body=None, cookie=None, headers=None):
  """요청을 보내고 (상태, 머리글, 내용)을 돌려준다."""
  head = dict(SEND if headers is None else headers)
  if cookie:
    head["Cookie"] = cookie
  request = urllib.request.Request(
    base + path, headers=head,
    data=None if body is None else json.dumps(body).encode("utf-8"),
  )
  try:
    with urllib.request.urlopen(request) as response:
      return response.status, response.headers, response.read()
  except urllib.error.HTTPError as e:
    return e.code, e.headers, e.read()


def login(base, email):
  status, headers, _ = call(
    base, "/api/login", {"email": email, "password": PASSWORD}
  )
  assert status == 200
  return headers["Set-Cookie"].split(";")[0]


# ---- 저장소 ----------------------------------------------------------


def test_user_rules(store):
  with pytest.raises(StoreError):
    store.add_user("coach@test.local", "또", PASSWORD)
  with pytest.raises(StoreError):
    store.add_user("new@test.local", "짧은", "short")
  with pytest.raises(StoreError):
    store.add_user("new@test.local", "역할", PASSWORD, "owner")
  # 비밀번호 값은 사용자 정보에 실려 나오지 않는다.
  user = store.user_by_email("COACH@test.local ")
  assert user["role"] == "coach"
  assert not any("pw" in key for key in user)


def test_login_and_session(store):
  done = store.login("coach@test.local", PASSWORD, now=1000.0)
  assert store.session_user(done["token"], now=1001.0)["name"] == "코치"
  assert store.session_user("no-such-token") is None
  assert store.session_user(done["token"], now=1001.0 + SESSION_SEC) is None
  store.logout(done["token"])
  assert store.session_user(done["token"], now=1001.0) is None


def test_login_locks_after_repeated_failures(store):
  for i in range(MAX_FAILS):
    with pytest.raises(StoreError):
      store.login("coach@test.local", "wrong-pass", now=1000.0 + i)
  # 잠긴 동안에는 맞는 비밀번호도 받지 않는다.
  with pytest.raises(StoreError):
    store.login("coach@test.local", PASSWORD, now=1010.0)
  assert store.login("coach@test.local", PASSWORD, now=1010.0 + LOCK_SEC)
  with pytest.raises(StoreError):
    store.login("nobody@test.local", PASSWORD)


def test_matches_are_visible_only_to_owner_and_shared(site):
  _, store, _ = site
  seen = {}
  for name in ("coach", "edit", "view", "other"):
    user = store.user_by_email(f"{name}@test.local")
    seen[name] = [(m["id"], m["perm"]) for m in store.matches_for(user)]
  assert seen == {
    "coach": [(ID, "owner")], "edit": [(ID, "edit")],
    "view": [(ID, "view")], "other": [],
  }
  with pytest.raises(StoreError):
    store.share(ID, "nobody@test.local", "view")
  store.share(ID, "view@test.local", None)
  user = store.user_by_email("view@test.local")
  assert store.matches_for(user) == []


def test_admin_sees_every_match(site):
  _, store, _ = site
  store.add_user("admin@test.local", "관리자", PASSWORD, "admin")
  admin = store.user_by_email("admin@test.local")
  assert [m["id"] for m in store.matches_for(admin)] == [ID]


# ---- 서버 ------------------------------------------------------------


def test_pages_need_login(site):
  base = site[0]
  assert call(base, "/api/matches")[0] == 401
  assert call(base, f"/api/matches/{ID}/video")[0] == 401
  status, _, body = call(base, "/login")
  assert status == 200 and "로그인" in body.decode("utf-8")
  status, _, _ = call(
    base, "/api/login", {"email": "coach@test.local", "password": "nope"}
  )
  assert status == 401


def test_post_needs_marker_header(site):
  """다른 사이트가 보낼 수 있는 모양의 요청은 받지 않는다."""
  base = site[0]
  status, _, _ = call(
    base, "/api/login",
    {"email": "coach@test.local", "password": PASSWORD},
    headers={"Content-Type": "text/plain"},
  )
  assert status == 403


def test_match_list_and_detail(site):
  base = site[0]
  cookie = login(base, "coach@test.local")
  assert "HttpOnly" in call(
    base, "/api/login", {"email": "coach@test.local", "password": PASSWORD}
  )[1]["Set-Cookie"]
  matches = json.loads(call(base, "/api/matches", cookie=cookie)[2])
  assert [m["title"] for m in matches["matches"]] == ["레드 vs 화이트"]
  assert matches["matches"][0]["mine"] is True
  detail = json.loads(call(base, f"/api/matches/{ID}", cookie=cookie)[2])
  assert detail["perm"] == "owner"
  assert len(detail["analyses"]) == 1
  assert {s["email"] for s in detail["shares"]} == {
    "edit@test.local", "view@test.local",
  }
  # 남의 경기는 없는 경기와 똑같이 보인다.
  other = login(base, "other@test.local")
  assert call(base, f"/api/matches/{ID}", cookie=other)[0] == 404
  assert call(base, f"/api/matches/{ID}/view", cookie=other)[0] == 404
  assert call(base, f"/api/matches/{ID}/video", cookie=other)[0] == 404
  assert json.loads(call(base, "/api/matches", cookie=other)[2]) == {
    "matches": [],
  }


def test_view_boxes_and_video(site):
  base = site[0]
  cookie = login(base, "view@test.local")
  status, _, body = call(base, f"/api/matches/{ID}/view", cookie=cookie)
  view = json.loads(body)
  assert status == 200
  assert view["perm"] == "view" and view["hasVideo"] is True
  assert "youtubeId" not in view and "videoFile" not in view
  # 이름표의 팀 이름은 지금 경기 설정의 것이다(시험 설정의 기본 이름).
  assert [p["label"] for p in view["people"]][0] == "우리 팀 72번"
  status, _, body = call(base, f"/api/matches/{ID}/boxes/0.js", cookie=cookie)
  assert status == 200 and body.startswith(b"viewerBoxes(0,")
  status, headers, body = call(
    base, f"/api/matches/{ID}/video", cookie=cookie,
    headers={"Range": "bytes=10-19"},
  )
  assert status == 206 and body == bytes(range(10, 20))


def test_edit_needs_edit_permission(site):
  base, store, result_file = site
  request = {"tracks": [2, 3], "team": "our", "number": 9}
  viewer = login(base, "view@test.local")
  assert call(
    base, f"/api/matches/{ID}/edit", request, cookie=viewer
  )[0] == 403
  assert not (result_file.parent / "edits.json").exists()
  editor = login(base, "edit@test.local")
  status, _, body = call(
    base, f"/api/matches/{ID}/edit", request, cookie=editor
  )
  assert status == 200
  person_id = json.loads(body)["person"]
  view = json.loads(
    call(base, f"/api/matches/{ID}/view", cookie=viewer)[2]
  )
  person = next(p for p in view["people"] if p["id"] == person_id)
  assert (person["team"], person["number"]) == ("our", 9)
  assert person["status"] == "CONFIRMED" and person["manual"] is True
  # 누가 고쳤는지 남는다.
  log = store.edit_log(ID)
  assert log[0]["name"] == "고치는 부모"
  # 해제하면 자동 결과로 돌아간다.
  status, _, _ = call(
    base, f"/api/matches/{ID}/edit", {"tracks": [2, 3], "clear": True},
    cookie=editor,
  )
  assert status == 200
  view = json.loads(
    call(base, f"/api/matches/{ID}/view", cookie=viewer)[2]
  )
  assert not any(p["status"] == "CONFIRMED" for p in view["people"])
  # 틀린 요청
  assert call(
    base, f"/api/matches/{ID}/edit", {"tracks": [], "number": 1},
    cookie=editor,
  )[0] == 400


def test_share_only_by_owner(site):
  base = site[0]
  editor = login(base, "edit@test.local")
  body = {"email": "other@test.local", "perm": "view"}
  assert call(
    base, f"/api/matches/{ID}/share", body, cookie=editor
  )[0] == 403
  coach = login(base, "coach@test.local")
  status, _, got = call(
    base, f"/api/matches/{ID}/share", body, cookie=coach
  )
  assert status == 200 and len(json.loads(got)["shares"]) == 3
  other = login(base, "other@test.local")
  assert call(base, f"/api/matches/{ID}", cookie=other)[0] == 200
  assert call(
    base, f"/api/matches/{ID}/share",
    {"email": "nobody@test.local", "perm": "view"}, cookie=coach,
  )[0] == 400


def test_logout_ends_session(site):
  base = site[0]
  cookie = login(base, "coach@test.local")
  assert call(base, "/api/logout", {}, cookie=cookie)[0] == 200
  assert call(base, "/api/matches", cookie=cookie)[0] == 401
