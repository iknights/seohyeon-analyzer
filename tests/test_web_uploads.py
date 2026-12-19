import json
import urllib.error
import urllib.request
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

from seohyeon_analyzer.match_config import load_match_config
from seohyeon_analyzer.web.store import StoreError
from seohyeon_analyzer.web.uploads import Uploads, clean_info
from test_web import PASSWORD, call, login, site, store  # noqa: F401

INFO = {
  "our": "레드라이언", "opponent": "화이트샤크스", "date": "2026-12-19",
  "competition": "폴라리스 U15", "title": "",
}


@pytest.fixture(scope="module")
def video_bytes(tmp_path_factory):
  """읽을 수 있는 3초짜리 영상의 내용."""
  path = tmp_path_factory.mktemp("upload") / "clip.avi"
  writer = cv2.VideoWriter(
    str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (64, 48)
  )
  for i in range(30):
    writer.write(np.full((48, 64, 3), i * 8, np.uint8))
  writer.release()
  return path.read_bytes()


def put(base, upload_id, offset, data, cookie, marker=True):
  headers = {"Content-Type": "application/octet-stream", "Cookie": cookie}
  if marker:
    headers["X-Requested-With"] = "fetch"
  request = urllib.request.Request(
    f"{base}/api/uploads/{upload_id}?offset={offset}", data=data,
    headers=headers, method="PUT",
  )
  try:
    with urllib.request.urlopen(request) as response:
      return response.status, json.loads(response.read())
  except urllib.error.HTTPError as e:
    return e.code, json.loads(e.read() or b"{}")


def begin(base, cookie, name, size, rights=True):
  status, _, body = call(
    base, "/api/uploads", {"name": name, "size": size, "rights": rights},
    cookie=cookie,
  )
  return status, json.loads(body)


def send_all(base, cookie, name, data, step=1000):
  status, body = begin(base, cookie, name, len(data))
  assert status == 200
  upload_id = body["upload"]["id"]
  for offset in range(body["upload"]["received"], len(data), step):
    status, got = put(
      base, upload_id, offset, data[offset:offset + step], cookie
    )
    assert status == 200
  assert got["received"] == len(data)
  return upload_id


def test_clean_info():
  info = clean_info({**INFO, "our": "  레드   라이언 "})
  assert info["our"] == "레드 라이언"
  assert info["title"] == "레드 라이언 vs 화이트샤크스"
  for wrong in (
    {**INFO, "our": ""}, {**INFO, "opponent": INFO["our"]},
    {**INFO, "date": "2026-13-40"}, {**INFO, "our": "가" * 41}, "x",
  ):
    with pytest.raises(StoreError):
      clean_info(wrong)
  # 올리는 동안 적다 만 정보는 비어 있어도 받는다.
  assert clean_info({"our": "레드"}, required=False)["opponent"] == ""


def test_begin_rules(site):
  base, store, _ = site
  cookie = login(base, "coach@test.local")
  assert begin(base, cookie, "game.mp4", 5000, rights=False)[0] == 400
  assert begin(base, cookie, "game.exe", 5000)[0] == 400
  assert begin(base, cookie, "game.mp4", 0)[0] == 400
  assert begin(base, cookie, "game.mp4", "5000")[0] == 400
  status, body = begin(base, cookie, "../../etc/Game.MP4", 5000)
  assert status == 200
  # 파일 이름은 경로로 쓰지 않는다.
  assert body["upload"]["name"] == "Game.MP4"
  assert "path" not in body["upload"]
  saved = Path(store.upload(body["upload"]["id"])["path"])
  assert saved.parent.name == "incoming" and saved.suffix == ".part"
  # 같은 파일을 다시 고르면 같은 올리기가 나온다.
  assert begin(base, cookie, "Game.MP4", 5000)[1] == body
  listing = json.loads(call(base, "/api/uploads", cookie=cookie)[2])
  assert [u["name"] for u in listing["uploads"]] == ["Game.MP4"]
  assert listing["space"]["used_bytes"] == 5000


def test_quota_limits_upload(site):
  base, store, _ = site
  store.add_user(
    "small@test.local", "작은 한도", PASSWORD, quota_gb=0.000001
  )
  cookie = login(base, "small@test.local")
  status, body = begin(base, cookie, "game.mp4", 5000)
  assert status == 400 and "저장 공간" in body["error"]
  assert begin(base, cookie, "game.mp4", 500)[0] == 200
  # 올리는 중인 것도 쓴 공간에 든다.
  assert begin(base, cookie, "other.mp4", 800)[0] == 400


def test_disk_margin_limits_upload(site):
  _, store, _ = site
  uploads = Uploads(store, disk_margin=1 << 60)
  user = store.user_by_email("coach@test.local")
  assert uploads.space(user)["free_bytes"] == 0
  with pytest.raises(StoreError):
    uploads.begin(user, "game.mp4", 10, True)


def test_chunks_resume_and_reject_wrong_offset(site, video_bytes):
  base, store, _ = site
  cookie = login(base, "coach@test.local")
  size = len(video_bytes)
  upload_id = begin(base, cookie, "game.mp4", size)[1]["upload"]["id"]
  assert put(base, upload_id, 0, video_bytes[:1000], cookie) == (
    200, {"received": 1000},
  )
  # 자리가 다르면 받지 않고 맞는 자리를 알려 준다.
  assert put(base, upload_id, 0, video_bytes[:1000], cookie) == (
    409, {"received": 1000},
  )
  assert put(base, upload_id, 5000, b"x" * 10, cookie)[0] == 409
  # 파일 크기를 넘는 조각
  assert put(base, upload_id, 1000, b"x" * size, cookie)[0] == 400
  # 다른 사람, 표시 없는 요청, 로그인 없는 요청
  other = login(base, "other@test.local")
  assert put(base, upload_id, 1000, b"x", other)[0] == 404
  assert put(base, upload_id, 1000, b"x", cookie, marker=False)[0] == 403
  assert put(base, upload_id, 1000, b"x", "sid=nope")[0] == 401
  # 다 올리기 전에는 등록할 수 없다.
  status, _, body = call(
    base, f"/api/uploads/{upload_id}/finish", {"info": INFO}, cookie=cookie
  )
  assert status == 400
  # 다시 골라 이어 올린다.
  assert begin(base, cookie, "game.mp4", size)[1]["upload"]["received"] == 1000
  assert send_all(base, cookie, "game.mp4", video_bytes) == upload_id
  assert Path(store.upload(upload_id)["path"]).read_bytes() == video_bytes


def test_finish_registers_match(site, video_bytes):
  base, store, _ = site
  cookie = login(base, "edit@test.local")
  upload_id = send_all(base, cookie, "IMG_4821.MOV", video_bytes)
  call(
    base, f"/api/uploads/{upload_id}/info",
    {"info": {"our": "레드라이언"}}, cookie=cookie,
  )
  assert store.upload(upload_id)["info"]["our"] == "레드라이언"
  status, _, body = call(
    base, f"/api/uploads/{upload_id}/finish",
    {"info": {**INFO, "our": ""}}, cookie=cookie,
  )
  assert status == 400 and store.upload(upload_id) is not None
  status, _, body = call(
    base, f"/api/uploads/{upload_id}/finish", {"info": INFO}, cookie=cookie
  )
  done = json.loads(body)
  assert status == 200
  assert done["title"] == "레드라이언 vs 화이트샤크스"
  assert done["video"] == {
    "width": 64, "height": 48, "fps": 10.0, "duration_sec": 3.0,
    "size_bytes": len(video_bytes),
  }
  assert store.upload(upload_id) is None
  user = store.user_by_email("edit@test.local")
  assert store.storage_used(user["id"]) == len(video_bytes)
  match = store.match_for(done["match_id"], user)
  assert match["perm"] == "owner" and match["match_date"] == "2026-12-19"
  config = load_match_config(match["config_path"])
  assert config.video_path.read_bytes() == video_bytes
  assert config.video_path.suffix == ".mov"
  assert [t.name for t in config.teams] == ["레드라이언", "화이트샤크스"]
  # 올린 사람은 바로 볼 수 있고 분석을 줄 세울 수 있다.
  detail = json.loads(
    call(base, f"/api/matches/{done['match_id']}", cookie=cookie)[2]
  )
  assert detail["video"]["duration_sec"] == 3.0 and detail["analyses"] == []
  # 남에게는 보이지 않는다.
  other = login(base, "other@test.local")
  assert call(
    base, f"/api/matches/{done['match_id']}", cookie=other
  )[0] == 404


def test_saved_team_follows_by_name(site, video_bytes):
  base, store, _ = site
  cookie = login(base, "coach@test.local")
  first = send_all(base, cookie, "a.mp4", video_bytes)
  done = json.loads(call(
    base, f"/api/uploads/{first}/finish", {"info": INFO}, cookie=cookie
  )[2])
  user = store.user_by_email("coach@test.local")
  path = Path(store.match_for(done["match_id"], user)["config_path"])
  config = yaml.safe_load(path.read_text("utf-8"))
  config["teams"]["our"]["colors"] = [[200, 30, 40]]
  config["teams"]["our"]["roster"] = [{"number": 72, "name": "김선수"}]
  path.write_text(yaml.safe_dump(config, allow_unicode=True), "utf-8")
  listing = json.loads(call(base, "/api/uploads", cookie=cookie)[2])
  assert "레드라이언" in listing["teams"]
  second = send_all(base, cookie, "b.mp4", video_bytes + b"\0")
  info = {**INFO, "our": "블루윙스", "opponent": "레드라이언"}
  done = json.loads(call(
    base, f"/api/uploads/{second}/finish", {"info": info}, cookie=cookie
  )[2])
  config = load_match_config(
    store.match_for(done["match_id"], user)["config_path"]
  )
  assert config.team("opponent").colors == ((200, 30, 40),)
  assert config.team("opponent").numbers() == {72}
  assert config.team("our").colors == ()


def test_unreadable_video_is_removed(site):
  base, store, _ = site
  cookie = login(base, "coach@test.local")
  upload_id = send_all(base, cookie, "broken.mp4", b"not a video" * 300)
  path = Path(store.upload(upload_id)["path"])
  status, _, body = call(
    base, f"/api/uploads/{upload_id}/finish", {"info": INFO}, cookie=cookie
  )
  assert status == 400 and "열 수 없습니다" in json.loads(body)["error"]
  assert store.upload(upload_id) is None and not path.exists()
  user = store.user_by_email("coach@test.local")
  assert [m["id"] for m in store.matches_for(user)] == [
    m["id"] for m in store.matches_for(user) if not m["id"].startswith("m")
  ]


def test_cancel_removes_partial_file(site, video_bytes):
  base, store, _ = site
  cookie = login(base, "coach@test.local")
  upload_id = begin(base, cookie, "game.mp4", len(video_bytes))[1][
    "upload"
  ]["id"]
  put(base, upload_id, 0, video_bytes[:500], cookie)
  path = Path(store.upload(upload_id)["path"])
  other = login(base, "other@test.local")
  assert call(
    base, f"/api/uploads/{upload_id}/cancel", {}, cookie=other
  )[0] == 404
  assert path.exists()
  assert call(
    base, f"/api/uploads/{upload_id}/cancel", {}, cookie=cookie
  )[0] == 200
  assert not path.exists() and store.upload(upload_id) is None
  assert call(base, "/matches/new", cookie=cookie)[0] == 200
