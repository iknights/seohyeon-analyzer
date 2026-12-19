import json
import time
from pathlib import Path

import pytest

from seohyeon_analyzer.match_config import load_match_config
from seohyeon_analyzer.web import retention
from seohyeon_analyzer.web.store import (
  DONE,
  INVITE_SEC,
  QUEUED,
  StoreError,
)
from test_edits import ID
from test_web import PASSWORD, call, login, site, store  # noqa: F401
from test_web_uploads import INFO, send_all, video_bytes  # noqa: F401

DAY = retention.DAY


@pytest.fixture
def admin(site):
  base, store, _ = site
  store.add_user("admin@test.local", "관리자", PASSWORD, "admin")
  return login(base, "admin@test.local")


def post(base, path, body, cookie=None):
  status, _, got = call(base, path, body, cookie=cookie)
  return status, json.loads(got or b"{}")


def get(base, path, cookie=None):
  status, _, got = call(base, path, cookie=cookie)
  return status, json.loads(got or b"{}")


def upload_match(base, store, cookie, video, name="game.mp4"):
  """영상을 올려 경기를 만들고 (경기 ID, 영상 파일)을 돌려준다."""
  upload_id = send_all(base, cookie, name, video)
  status, done = post(
    base, f"/api/uploads/{upload_id}/finish", {"info": INFO}, cookie
  )
  assert status == 200
  owner = store.user(store.uploaded_videos()[-1]["owner_id"])
  config = load_match_config(
    store.match_for(done["match_id"], owner)["config_path"]
  )
  return done["match_id"], config.video_path


def age(store, match_id, days):
  """경기를 days일 전에 올린 것으로 바꾼다."""
  with store._db() as db:
    db.execute(
      "update matches set created=? where id=?",
      (time.time() - days * DAY, match_id),
    )


# ---- 관리자만 --------------------------------------------------------


def test_admin_api_is_admin_only(site, admin):
  base = site[0]
  coach = login(base, "coach@test.local")
  for path in ("/api/admin/users", "/api/admin/ops"):
    assert get(base, path, coach)[0] == 403
    assert get(base, path)[0] == 401
    assert get(base, path, admin)[0] == 200
  assert post(base, "/api/admin/users", {"name": "x"}, coach)[0] == 403
  assert post(base, "/api/admin/users/1", {"role": "admin"}, coach)[0] == 403
  assert post(base, "/api/admin/jobs/1/front", {}, coach)[0] == 403
  assert post(
    base, f"/api/admin/videos/{ID}/delete", {}, coach
  )[0] == 403
  for page in ("/admin/users", "/admin/jobs", "/settings"):
    assert call(base, page, cookie=coach)[0] == 200


# ---- 사용자 등록과 초대 ----------------------------------------------


def test_register_user_with_invite(site, admin):
  base, store, _ = site
  status, made = post(base, "/api/admin/users", {
    "name": "새 학부모", "email": "New@test.local", "role": "parent",
  }, admin)
  assert status == 200
  user, token = made["user"], made["invite"]
  # 역할의 기본값이 들어간다.
  assert (user["status"], user["retention_days"], user["quota_gb"]) == (
    "invited", 30, 20.0,
  )
  # 비밀번호를 정하기 전에는 로그인할 수 없다.
  assert post(base, "/api/login", {
    "email": "new@test.local", "password": PASSWORD,
  })[0] == 401
  # 초대 주소는 로그인 없이 연다.
  assert call(base, f"/invite/{token}")[0] == 200
  assert get(base, f"/api/invite/{token}") == (
    200, {"name": "새 학부모", "email": "new@test.local"},
  )
  assert get(base, "/api/invite/" + "x" * 32)[0] == 404
  assert post(base, f"/api/invite/{token}", {"password": "short"})[0] == 400
  assert post(
    base, f"/api/invite/{token}", {"password": "new-password"}
  )[0] == 200
  # 한 번만 쓸 수 있다.
  assert post(
    base, f"/api/invite/{token}", {"password": "other-password"}
  )[0] == 400
  assert get(base, f"/api/invite/{token}")[0] == 404
  assert post(base, "/api/login", {
    "email": "new@test.local", "password": "new-password",
  })[0] == 200
  listing = get(base, "/api/admin/users", admin)[1]
  found = next(u for u in listing["users"] if u["email"] == "new@test.local")
  assert found["status"] == "active" and found["last_login"]
  assert not any("pw" in key for key in found)
  # 같은 메일, 틀린 값은 받지 않고 반쯤 만든 사용자를 남기지 않는다.
  assert post(base, "/api/admin/users", {
    "name": "또", "email": "new@test.local",
  }, admin)[0] == 400
  assert post(base, "/api/admin/users", {
    "name": "틀림", "email": "bad@test.local", "retention_days": -3,
  }, admin)[0] == 400
  assert store.user_by_email("bad@test.local") is None


def test_invite_expires_and_reissue_for_forgotten_password(site, admin):
  base, store, _ = site
  coach = store.user_by_email("coach@test.local")
  old = store.create_invite(coach["id"], now=time.time() - INVITE_SEC - 1)
  assert store.invite_user(old) is None
  session = login(base, "coach@test.local")
  status, made = post(
    base, f"/api/admin/users/{coach['id']}/invite", {}, admin
  )
  assert status == 200
  # 새 주소를 쓰기 전까지는 예전 비밀번호로 계속 쓸 수 있다.
  assert get(base, "/api/me", session)[0] == 200
  first = made["invite"]
  second = post(
    base, f"/api/admin/users/{coach['id']}/invite", {}, admin
  )[1]["invite"]
  # 다시 만들면 앞의 주소는 못 쓴다.
  assert get(base, f"/api/invite/{first}")[0] == 404
  assert post(
    base, f"/api/invite/{second}", {"password": "brand-new-pw"}
  )[0] == 200
  # 비밀번호가 바뀌면 전의 로그인은 끊긴다.
  assert get(base, "/api/me", session)[0] == 401
  assert post(base, "/api/login", {
    "email": "coach@test.local", "password": "brand-new-pw",
  })[0] == 200


def test_edit_and_suspend_user(site, admin):
  base, store, _ = site
  viewer = store.user_by_email("view@test.local")
  session = login(base, "view@test.local")
  status, done = post(base, f"/api/admin/users/{viewer['id']}", {
    "name": "바뀐 이름", "role": "coach", "quota_gb": 50,
    "retention_days": None,
  }, admin)
  assert status == 200
  assert (done["user"]["name"], done["user"]["role"]) == ("바뀐 이름", "coach")
  assert (done["user"]["quota_gb"], done["user"]["retention_days"]) == (
    50, None,
  )
  assert post(
    base, f"/api/admin/users/{viewer['id']}", {"quota_gb": "많이"}, admin
  )[0] == 400
  assert post(
    base, f"/api/admin/users/{viewer['id']}",
    {"email": "coach@test.local"}, admin,
  )[0] == 400
  assert post(base, "/api/admin/users/9999", {"name": "x"}, admin)[0] == 404
  # 중지하면 로그인이 끊기고 막힌다. 올린 경기와 공유는 남는다.
  assert post(
    base, f"/api/admin/users/{viewer['id']}", {"status": "suspended"}, admin
  )[0] == 200
  assert get(base, "/api/me", session)[0] == 401
  assert post(base, "/api/login", {
    "email": "view@test.local", "password": PASSWORD,
  })[0] == 401
  assert any(s["email"] == "view@test.local" for s in store.shares(ID))
  assert post(
    base, f"/api/admin/users/{viewer['id']}", {"status": "active"}, admin
  )[0] == 200
  assert login(base, "view@test.local")


def test_last_admin_stays(site, admin):
  base, store, _ = site
  me = store.user_by_email("admin@test.local")
  for change in ({"status": "suspended"}, {"role": "coach"}):
    status, got = post(base, f"/api/admin/users/{me['id']}", change, admin)
    assert status == 400 and "마지막" in got["error"]
  # 관리자가 한 명 더 있으면 된다.
  store.add_user("admin2@test.local", "관리자 둘", PASSWORD, "admin")
  assert post(
    base, f"/api/admin/users/{me['id']}", {"role": "coach"}, admin
  )[0] == 200


# ---- 내 설정 ---------------------------------------------------------


def test_my_settings(site):
  base, store, _ = site
  cookie = login(base, "edit@test.local")
  other_device = login(base, "edit@test.local")
  me = get(base, "/api/me", cookie)[1]
  assert me["user"]["email"] == "edit@test.local"
  assert me["players"] == [] and me["soon"] == []
  assert me["space"]["used_bytes"] == 0
  assert post(base, "/api/me", {"name": "  새   이름 "}, cookie)[1][
    "user"
  ]["name"] == "새 이름"
  assert post(base, "/api/me", {"name": ""}, cookie)[0] == 400
  # 역할이나 한도는 스스로 바꿀 수 없다(이름만 받는다).
  post(base, "/api/me", {"name": "새 이름", "role": "admin"}, cookie)
  assert store.user_by_email("edit@test.local")["role"] == "parent"
  # 내 선수
  status, got = post(base, "/api/me/players", {
    "team": "레드라이언", "number": 17, "name": "박서준",
  }, cookie)
  assert status == 200 and got["players"][0]["number"] == 17
  assert post(base, "/api/me/players", {
    "team": "레드라이언", "number": 17,
  }, cookie)[0] == 400
  assert post(base, "/api/me/players", {
    "team": "레드라이언", "number": 123,
  }, cookie)[0] == 400
  player_id = got["players"][0]["id"]
  # 남의 선수는 뺄 수 없다.
  other = login(base, "other@test.local")
  post(base, f"/api/me/players/{player_id}/remove", {}, other)
  assert len(get(base, "/api/me", cookie)[1]["players"]) == 1
  assert post(
    base, f"/api/me/players/{player_id}/remove", {}, cookie
  )[1] == {"players": []}
  # 비밀번호
  assert post(base, "/api/me/password", {
    "current": "wrong-pass", "new": "new-password",
  }, cookie)[0] == 400
  assert post(base, "/api/me/password", {
    "current": PASSWORD, "new": "short",
  }, cookie)[0] == 400
  assert post(base, "/api/me/password", {
    "current": PASSWORD, "new": "new-password",
  }, cookie)[0] == 200
  # 바꾼 기기는 그대로, 다른 기기는 끊긴다.
  assert get(base, "/api/me", cookie)[0] == 200
  assert get(base, "/api/me", other_device)[0] == 401
  assert post(base, "/api/login", {
    "email": "edit@test.local", "password": "new-password",
  })[0] == 200


# ---- 영상 보관 -------------------------------------------------------


def video(**values):
  base = {
    "id": "m", "title": "t", "owner_name": "o", "video_bytes": 10,
    "created": 1000.0, "retention_days": 30, "video_keep_until": None,
    "analyzed": False, "busy": False,
  }
  return {**base, **values}


def test_delete_at_rules():
  assert retention.delete_at(video()) == 1000.0 + 30 * DAY
  assert retention.delete_at(video(retention_days=None)) is None
  # 확인이 끝나면 지움: 분석이 끝나도 날짜로는 지우지 않는다.
  assert retention.delete_at(video(retention_days=0)) is None
  assert retention.delete_at(video(retention_days=0, analyzed=True)) is None
  assert retention.after_review(video(retention_days=0))
  assert not retention.after_review(video())
  # 영상 하나에 묶어 둔 값이 사용자의 보관 기간보다 우선이다.
  kept = video(video_keep_until=retention.AFTER_REVIEW)
  assert retention.delete_at(kept) is None
  assert retention.after_review(kept)
  assert not retention.after_review(
    video(retention_days=0, video_keep_until=5000.0)
  )
  # 영상 하나에 따로 정한 날짜가 우선이다.
  assert retention.delete_at(video(video_keep_until=5000.0)) == 5000.0
  assert retention.delete_at(
    video(retention_days=0, analyzed=True,
          video_keep_until=retention.FOREVER)
  ) is None
  # 보관 기간을 바꿨을 때의 값
  assert retention.delete_at(video(), 7) == 1000.0 + 7 * DAY


def test_sweep_deletes_only_expired_uploads(site, video_bytes):
  base, store, _ = site
  cookie = login(base, "edit@test.local")  # 보관 기간이 없다(지우지 않음)
  editor = store.user_by_email("edit@test.local")
  match_id, path = upload_match(base, store, cookie, video_bytes)
  videos = path.parent
  assert retention.sweep(store, videos) == []
  store.update_user(editor["id"], retention_days=30)
  age(store, match_id, 10)
  assert retention.sweep(store, videos) == []
  listing = get(base, "/api/matches", cookie)[1]["matches"]
  mine = next(m for m in listing if m["id"] == match_id)
  assert mine["video"]["delete_at"] > time.time()
  age(store, match_id, 31)
  # 분석 중인 영상은 지우지 않는다.
  job_id, = store.queue_analyses(match_id, editor, [[0, 30]], 30.0)
  assert retention.sweep(store, videos) == []
  store.update_job(job_id, status=DONE)
  assert retention.sweep(store, videos) == [match_id]
  assert not path.exists()
  # 경기와 설정은 남고 영상만 없다. 저장 공간에서도 빠진다.
  detail = get(base, f"/api/matches/{match_id}", cookie)[1]
  assert detail["video"]["exists"] is False
  assert store.storage_used(editor["id"]) == 0
  assert store.uploaded_videos() == []
  # 명령으로 등록한 경기의 영상은 보관 대상이 아니다.
  assert all(v["id"] != ID for v in store.uploaded_videos())


def test_sweep_never_deletes_outside_upload_folder(site, video_bytes):
  base, store, result_file = site
  cookie = login(base, "edit@test.local")
  editor = store.user_by_email("edit@test.local")
  match_id, path = upload_match(base, store, cookie, video_bytes)
  store.update_user(editor["id"], retention_days=1)
  age(store, match_id, 5)
  # 올린 영상 폴더가 다른 곳이면(설정이 바뀌었거나 잘못됐으면) 안 지운다.
  assert retention.sweep(store, result_file.parent) == []
  assert path.exists()


def test_retention_change_asks_about_existing_videos(
  site, admin, video_bytes
):
  base, store, _ = site
  cookie = login(base, "coach@test.local")
  coach = store.user_by_email("coach@test.local")
  store.update_user(coach["id"], retention_days=90)
  old_id, old_path = upload_match(base, store, cookie, video_bytes)
  age(store, old_id, 40)
  user_path = f"/api/admin/users/{coach['id']}"
  # 줄이면 지워질 영상 수를 먼저 알려 준다.
  assert post(base, user_path + "/preview", {"retention_days": 30}, admin) \
    == (200, {"count": 1, "bytes": len(video_bytes)})
  assert post(base, user_path + "/preview", {"retention_days": 60}, admin)[
    1
  ]["count"] == 0
  # 앞으로 올리는 영상부터: 이미 올린 영상은 예전 날짜를 지킨다.
  assert post(base, user_path, {
    "retention_days": 30, "apply_existing": False,
  }, admin)[0] == 200
  assert old_path.exists()
  kept = store.uploaded_videos(coach["id"])[0]
  assert retention.delete_at(kept) == pytest.approx(
    kept["created"] + 90 * DAY
  )
  new_id, new_path = upload_match(
    base, store, cookie, video_bytes + b"\0", "b.mp4"
  )
  fresh = next(
    v for v in store.uploaded_videos(coach["id"]) if v["id"] == new_id
  )
  assert retention.delete_at(fresh) == pytest.approx(
    fresh["created"] + 30 * DAY
  )
  # 이미 올린 영상에도 적용: 기간이 지난 것은 바로 지운다.
  age(store, new_id, 10)
  assert post(base, user_path, {
    "retention_days": 7, "apply_existing": True,
  }, admin)[0] == 200
  assert not new_path.exists()
  assert old_path.exists()  # 묶어 둔 날짜는 그대로다.


def test_ops_extend_and_delete_video(site, admin, video_bytes):
  base, store, _ = site
  cookie = login(base, "coach@test.local")
  coach = store.user_by_email("coach@test.local")
  store.update_user(coach["id"], retention_days=30)
  match_id, path = upload_match(base, store, cookie, video_bytes)
  ops = get(base, "/api/admin/ops", admin)[1]
  assert ops["soon"] == [] and ops["videos"] == 1
  assert ops["top_users"][0]["name"] == "코치"
  assert ops["disk"]["total_bytes"] > 0
  age(store, match_id, 26)
  ops = get(base, "/api/admin/ops", admin)[1]
  assert [v["match_id"] for v in ops["soon"]] == [match_id]
  # 올린 사람의 내 설정에도 보인다.
  assert len(get(base, "/api/me", cookie)[1]["soon"]) == 1
  status, got = post(
    base, f"/api/admin/videos/{match_id}/extend", {}, admin
  )
  assert status == 200
  assert got["delete_at"] == pytest.approx(
    time.time() + 34 * DAY, abs=DAY / 2
  )
  assert get(base, "/api/admin/ops", admin)[1]["soon"] == []
  # 사용자의 보관 기간은 그대로다.
  assert store.user(coach["id"])["retention_days"] == 30
  assert post(
    base, f"/api/admin/videos/{match_id}/delete", {}, admin
  )[0] == 200
  assert not path.exists()
  assert post(
    base, f"/api/admin/videos/{match_id}/delete", {}, admin
  )[0] == 404
  # 명령으로 등록한 경기의 영상은 지울 수 없다.
  assert post(base, f"/api/admin/videos/{ID}/delete", {}, admin)[0] == 404


def test_admin_moves_job_to_front(site, admin):
  base, store, _ = site
  coach = store.user_by_email("coach@test.local")
  first, second, third = store.queue_analyses(
    ID, coach, [[0, 15], [20, 35], [40, 55]], 60.0
  )
  assert store.next_job()["id"] == first
  assert post(base, f"/api/admin/jobs/{third}/front", {}, admin)[0] == 200
  assert store.next_job()["id"] == third
  assert [j["id"] for j in store.jobs()] == [third, first, second]
  queue = get(base, "/api/admin/ops", admin)[1]["queue"]
  assert [(j["id"], j["position"]) for j in queue] == [
    (third, 1), (first, 2), (second, 3),
  ]
  assert all(j["status"] == QUEUED for j in queue)
  store.update_job(third, status=DONE)
  assert post(base, f"/api/admin/jobs/{third}/front", {}, admin)[0] == 400
  # 관리자는 남의 분석도 취소할 수 있다.
  assert post(base, f"/api/jobs/{first}/cancel", {}, admin)[0] == 200
  ops = get(base, "/api/admin/ops", admin)[1]
  assert [j["id"] for j in ops["failed"]] == [first]


def test_store_rules_for_users(store):
  user = store.user_by_email("coach@test.local")
  with pytest.raises(StoreError):
    store.update_user(user["id"], role="owner")
  with pytest.raises(StoreError):
    store.update_user(user["id"], retention_days=True)
  with pytest.raises(StoreError):
    store.update_user(user["id"], name="가" * 41)
  store.update_user(user["id"])  # 바꿀 것이 없으면 그대로다.
  assert store.user(user["id"])["name"] == "코치"
