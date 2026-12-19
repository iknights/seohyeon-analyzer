"""경기 고치기와 지우기: 팀·로스터, 확인 끝내기, 경기 지우기."""

from pathlib import Path

import pytest

from seohyeon_analyzer.match_config import load_match_config
from seohyeon_analyzer.web import matches, retention
from seohyeon_analyzer.web.store import DONE, StoreError
from test_edits import ID
from test_web import PASSWORD, call, login, site, store  # noqa: F401
from test_web_manage import get, post, upload_match
from test_web_uploads import video_bytes  # noqa: F401

TEAMS = {
  "our": {
    "name": "레드라이언", "colors": [[200, 30, 30]],
    "roster": [
      {"number": 17, "name": "이하늘"}, {"number": 7, "name": " 김서현 "},
    ],
  },
  "opponent": {"name": "화이트샤크스", "colors": [], "roster": []},
}


def test_clean_teams_rules():
  cleaned = matches.clean_teams(TEAMS)
  # 번호 순으로 놓고 이름의 앞뒤 빈칸을 뗀다.
  assert cleaned["our"]["roster"] == [
    {"number": 7, "name": "김서현"}, {"number": 17, "name": "이하늘"},
  ]
  def changed(**our):
    return {**TEAMS, "our": {**TEAMS["our"], **our}}
  for bad in (
    changed(name=" "),
    changed(name="화이트샤크스"),
    changed(colors=[[1, 2, 300]]),
    changed(colors=[[1, 2, 3]] * 5),
    changed(roster=[{"number": 100}]),
    changed(roster=[{"number": "7"}]),
    changed(roster=[{"number": 7}, {"number": 7}]),
    {"our": TEAMS["our"]},
    None,
  ):
    with pytest.raises(StoreError):
      matches.clean_teams(bad)


def test_edit_teams(site):
  base, store, result_file = site
  coach = store.user_by_email("coach@test.local")
  original = Path(store.match_for(ID, coach)["config_path"])
  before = original.read_text(encoding="utf-8")
  path = f"/api/matches/{ID}/teams"
  # 보기 권한과 남은 고칠 수 없다.
  assert post(base, path, {"teams": TEAMS},
              login(base, "view@test.local"))[0] == 403
  assert post(base, path, {"teams": TEAMS},
              login(base, "other@test.local"))[0] == 404
  # 화면용 자료를 만들어 둔다. 고치면 다시 만들어야 한다.
  editor = login(base, "edit@test.local")
  assert get(base, f"/api/matches/{ID}/view", editor)[0] == 200
  cache = result_file.parent / matches.VIEW_CACHE
  assert cache.is_file()
  status, detail = post(base, path, {"teams": TEAMS}, editor)
  assert status == 200
  assert [t["name"] for t in detail["teams"]] == [
    "레드라이언", "화이트샤크스",
  ]
  assert detail["teams"][0]["roster"][0] == {"number": 7, "name": "김서현"}
  assert not cache.exists()
  # 명령으로 등록한 경기의 설정 파일은 그대로 두고 복사본을 쓴다.
  assert original.read_text(encoding="utf-8") == before
  used = Path(store.match_for(ID, coach)["config_path"])
  assert used.parent == store.path.parent / "configs"
  config = load_match_config(used)
  assert config.team("our").colors == ((200, 30, 30),)
  assert config.team("our").player(17).name == "이하늘"
  assert config.video_path == load_match_config(original).video_path
  # 선수 요약과 재생 화면에 바로 반영된다.
  table = get(base, f"/api/matches/{ID}/players", editor)[1]
  assert "레드라이언" in str(table)
  view = get(base, f"/api/matches/{ID}/view", editor)[1]
  assert ["our", "레드라이언"] in view["teams"]
  assert "레드라이언 72번" in [p["label"] for p in view["people"]]
  # 맞지 않는 값은 받지 않고 설정은 그대로다.
  bad = {**TEAMS, "opponent": {**TEAMS["opponent"], "name": "레드라이언"}}
  status, answer = post(base, path, {"teams": bad}, editor)
  assert status == 400 and "같습니다" in answer["error"]
  assert load_match_config(used).team("opponent").name == "화이트샤크스"
  # 분석 중에는 고칠 수 없다.
  job_id, = store.queue_analyses(ID, coach, [[0, 30]], 30.0)
  status, answer = post(base, path, {"teams": TEAMS}, editor)
  assert status == 400 and "분석 중" in answer["error"]
  assert get(base, f"/api/matches/{ID}", editor)[1]["busy"] is True


def test_review_done_deletes_video(site, video_bytes):
  base, store, _ = site
  cookie = login(base, "edit@test.local")
  editor = store.user_by_email("edit@test.local")
  store.update_user(editor["id"], retention_days=0)
  match_id, path = upload_match(base, store, cookie, video_bytes)
  job_id, = store.queue_analyses(match_id, editor, [[0, 30]], 30.0)
  detail_path = f"/api/matches/{match_id}"
  video = get(base, detail_path, cookie)[1]["video"]
  assert video["uploaded"] and video["after_review"]
  assert video["delete_at"] is None
  # 분석 중에는 지울 수 없다.
  status, answer = post(base, detail_path + "/video/delete", {}, cookie)
  assert status == 400 and "분석 중" in answer["error"]
  # 분석이 끝나도 자동으로는 지워지지 않는다.
  store.update_job(job_id, status=DONE)
  assert retention.sweep(store, path.parent) == []
  assert path.exists()
  listing = get(base, "/api/matches", cookie)[1]["matches"]
  mine = next(m for m in listing if m["id"] == match_id)
  assert mine["video"]["after_review"] is True
  # 올린 사람만 확인을 끝낼 수 있다.
  store.share(match_id, "view@test.local", "edit")
  assert post(base, detail_path + "/video/delete", {},
              login(base, "view@test.local"))[0] == 403
  assert post(base, detail_path + "/video/delete", {}, cookie)[0] == 200
  assert not path.exists()
  video = get(base, detail_path, cookie)[1]["video"]
  assert video["exists"] is False and video["uploaded"] is False
  assert store.storage_used(editor["id"]) == 0
  # 이미 지운 영상과 명령으로 등록한 경기의 영상은 지울 것이 없다.
  assert post(base, detail_path + "/video/delete", {}, cookie)[0] == 400
  coach = login(base, "coach@test.local")
  assert post(base, f"/api/matches/{ID}/video/delete", {}, coach)[0] == 400


def test_after_review_survives_retention_change(site, video_bytes):
  base, store, _ = site
  cookie = login(base, "edit@test.local")
  editor = store.user_by_email("edit@test.local")
  store.update_user(editor["id"], retention_days=0)
  match_id, path = upload_match(base, store, cookie, video_bytes)
  # "앞으로 올리는 영상부터"로 바꾸면 이미 올린 영상은 그대로다.
  plan = retention.freeze_plan(store, editor["id"])
  store.update_user(editor["id"], retention_days=1)
  retention.freeze(store, plan)
  with store._db() as db:
    db.execute("update matches set created=created-864000")
  assert retention.sweep(store, path.parent) == []
  video = store.uploaded_videos(editor["id"])[0]
  assert retention.after_review(video)


def test_delete_uploaded_match(site, video_bytes):
  base, store, _ = site
  cookie = login(base, "edit@test.local")
  editor = store.user_by_email("edit@test.local")
  match_id, video = upload_match(base, store, cookie, video_bytes)
  root = store.path.parent
  config = root / "configs" / f"{match_id}.yaml"
  job_id, = store.queue_analyses(match_id, editor, [[0, 30]], 30.0)
  out = root / "analyses" / str(job_id)
  out.mkdir(parents=True)
  (out / "m5_result.json").write_text("{}", encoding="utf-8")
  store.share(match_id, "view@test.local", "edit")
  path = f"/api/matches/{match_id}/delete"
  # 올린 사람만 지운다. 분석 중에는 지울 수 없다.
  assert post(base, path, {}, login(base, "view@test.local"))[0] == 403
  status, answer = post(base, path, {}, cookie)
  assert status == 400 and "분석 중" in answer["error"]
  assert video.exists()
  store.update_job(job_id, status=DONE, result_path=str(out / "x.json"))
  assert post(base, path, {}, cookie)[0] == 200
  assert not video.exists() and not config.exists() and not out.exists()
  assert get(base, f"/api/matches/{match_id}", cookie)[0] == 404
  assert store.job(job_id) is None
  assert store.storage_used(editor["id"]) == 0
  # 다른 경기는 그대로다.
  coach = login(base, "coach@test.local")
  assert get(base, f"/api/matches/{ID}", coach)[0] == 200


def test_delete_registered_match_keeps_files(site):
  base, store, result_file = site
  coach = store.user_by_email("coach@test.local")
  cookie = login(base, "coach@test.local")
  match = store.match_for(ID, coach)
  config = Path(match["config_path"])
  video = load_match_config(config).video_path
  assert post(base, f"/api/matches/{ID}/delete", {}, cookie)[0] == 200
  assert get(base, "/api/matches", cookie)[1] == {"matches": []}
  # 명령으로 등록한 경기의 영상·설정·결과 파일은 지우지 않는다.
  assert video.exists() and config.exists() and result_file.exists()
  assert store.shares(ID) == [] and store.edit_log(ID) == []
