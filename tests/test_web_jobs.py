import json
import sys
import time

import pytest

from seohyeon_analyzer.web.jobs import (
  GROUPING,
  Runner,
  TRACKING,
  estimate,
  part_sec_for,
)
from seohyeon_analyzer.web.store import (
  CANCELED,
  DONE,
  FAILED,
  MAX_ACTIVE_JOBS,
  QUEUED,
  RUNNING,
  StoreError,
)
from test_edits import ID, result as m5_result
from test_web import call, login, site, store  # noqa: F401 (fixture)

# 가짜 분석: 진행 상황을 적고 결과 파일을 만든다(또는 실패하거나 멈춘다).
FAKE = """
import shutil, sys, time
out, source, mode = sys.argv[1:4]
print("구간 1/2 끝 (0~30초)", file=sys.stderr, flush=True)
if mode == "fail":
  print("오류: 영상 파일을 읽을 수 없다", file=sys.stderr)
  sys.exit(2)
if mode == "slow":
  time.sleep(60)
print("구간 2/2 끝 (30~60초)", file=sys.stderr, flush=True)
shutil.copy(source, out + "/m5_result.json")
"""


@pytest.fixture
def runner(tmp_path, site):
  """가짜 분석을 돌리는 실행기. mode를 바꿔 실패·지연을 흉내 낸다."""
  _, store, result_file = site
  script = tmp_path / "fake_analysis.py"
  script.write_text(FAKE, "utf-8")
  state = {"mode": "ok"}

  def command(job, out_dir):
    return [
      sys.executable, str(script), str(out_dir), str(result_file),
      state["mode"],
    ]

  made = Runner(
    store, out_root=tmp_path / "analyses", workers=2, command=command,
    poll_sec=0.05,
  )
  made.state = state
  yield made
  made.stop()


def wait_for(check, timeout=10.0):
  deadline = time.time() + timeout
  while time.time() < deadline:
    found = check()
    if found:
      return found
    time.sleep(0.05)
  raise AssertionError("기다린 상태가 되지 않았다")


def coach(store):
  return store.user_by_email("coach@test.local")


# ---- 줄 세우기 -------------------------------------------------------


def test_queue_rules(site):
  _, store, _ = site
  user = coach(store)
  with pytest.raises(StoreError):
    store.queue_analyses(ID, user, [], 60.0)
  with pytest.raises(StoreError):  # 10초보다 짧다
    store.queue_analyses(ID, user, [[0, 5]], 60.0)
  with pytest.raises(StoreError):  # 영상 밖
    store.queue_analyses(ID, user, [[70, 90]], 60.0)
  with pytest.raises(StoreError):  # 고른 구간끼리 겹친다
    store.queue_analyses(ID, user, [[0, 30], [20, 50]], 60.0)
  with pytest.raises(StoreError):
    store.queue_analyses(ID, user, [["a", 30]], 60.0)
  assert store.jobs() == []
  # 영상 끝을 조금 넘긴 값은 영상 끝으로 맞춘다.
  ids = store.queue_analyses(ID, user, [[30, 60.4], [0, 20]], 60.0)
  jobs = store.jobs()
  assert [(j["start_sec"], j["end_sec"]) for j in jobs] == [
    (0.0, 20.0), (30.0, 60.0),
  ]
  assert [j["id"] for j in jobs] == ids
  assert {j["status"] for j in jobs} == {QUEUED}
  assert jobs[0]["user_name"] == "코치"
  # 대기 중인 구간과 겹치는 것은 받지 않는다.
  with pytest.raises(StoreError):
    store.queue_analyses(ID, user, [[10, 25]], 60.0)
  # 한 사람이 줄 세울 수 있는 수를 넘지 못한다.
  assert MAX_ACTIVE_JOBS == 3
  with pytest.raises(StoreError):
    store.queue_analyses(ID, user, [[20, 30], [60, 80]], 100.0)
  store.queue_analyses(ID, user, [[20, 30]], 60.0)
  assert store.next_job()["id"] == ids[0]


def test_estimate_progress():
  job = {
    "start_sec": 0.0, "end_sec": 1000.0, "status": QUEUED, "progress": {},
    "started": None,
  }
  assert estimate(job, 0.5) == {"percent": 0, "remaining_sec": 500}
  job.update(status=RUNNING, started=1000.0, progress={
    "done": 0, "total": 4, "stage": TRACKING, "workers": 1,
  })
  # 조각이 끝나기 전에는 지난 시간으로 채우되 한 조각 몫을 넘지 않는다.
  assert estimate(job, 0.5, now=1050.0)["percent"] == 10
  assert estimate(job, 0.5, now=1400.0)["percent"] < 25
  job["progress"]["done"] = 2
  half = estimate(job, 0.5, now=1200.0)
  assert 47 <= half["percent"] <= 60
  # 끝난 조각이 있으면 실제 속도로 남은 시간을 어림한다.
  assert 150 <= half["remaining_sec"] <= 230
  job["progress"].update(done=4, stage=GROUPING)
  assert estimate(job, 0.5, now=1500.0)["percent"] >= 95


def test_part_length_fits_range():
  assert part_sec_for(3000, 4) == 300.0
  assert part_sec_for(300, 4) == 75.0
  assert part_sec_for(30, 4) == 60.0


# ---- 실행기 ----------------------------------------------------------


def test_runner_finishes_jobs_in_order(site, runner):
  _, store, _ = site
  ids = store.queue_analyses(ID, coach(store), [[0, 20], [30, 60]], 60.0)
  runner.start()
  wait_for(lambda: all(store.job(i)["status"] == DONE for i in ids))
  first, second = (store.job(i) for i in ids)
  assert first["finished"] <= second["started"]
  assert first["progress"]["done"] == first["progress"]["total"] == 2
  assert first["result_path"].endswith("m5_result.json")
  assert f"/{ids[0]}/" in first["result_path"].replace("\\", "/")
  assert store.speed_factor(9.0) < 9.0
  # 끝난 분석은 경기의 분석 목록에 사람 수와 함께 오른다.
  match = store.match_for(ID, coach(store))
  done = [a for a in match["analyses"] if a["id"] in ids]
  assert all(a["summary"]["tracks"] == 5 for a in done)


def test_runner_records_failure_and_retry(site, runner):
  base, store, _ = site
  runner.state["mode"] = "fail"
  job_id, = store.queue_analyses(ID, coach(store), [[0, 20]], 60.0)
  runner.start()
  wait_for(lambda: store.job(job_id)["status"] == FAILED)
  assert store.job(job_id)["error"] == "오류: 영상 파일을 읽을 수 없다"
  runner.state["mode"] = "ok"
  cookie = login(base, "coach@test.local")
  assert call(base, f"/api/jobs/{job_id}/retry", {}, cookie=cookie)[0] == 200
  wait_for(lambda: store.job(job_id)["status"] == DONE)
  assert store.job(job_id)["error"] is None


def test_cancel_stops_running_job(site, runner):
  base, store, _ = site
  runner.state["mode"] = "slow"
  job_id, = store.queue_analyses(ID, coach(store), [[0, 20]], 60.0)
  runner.start()
  wait_for(lambda: store.job(job_id)["progress"].get("done") == 1)
  cookie = login(base, "coach@test.local")
  started = time.time()
  assert call(base, f"/api/jobs/{job_id}/cancel", {}, cookie=cookie)[0] == 200
  assert store.job(job_id)["status"] == CANCELED
  # 실행기가 프로세스를 끝내고 다음 분석으로 넘어간다.
  runner.state["mode"] = "ok"
  next_id, = store.queue_analyses(ID, coach(store), [[30, 60]], 60.0)
  wait_for(lambda: store.job(next_id)["status"] == DONE)
  assert time.time() - started < 30
  assert store.job(job_id)["status"] == CANCELED
  # 이미 끝난 것은 취소할 수 없다.
  assert call(
    base, f"/api/jobs/{next_id}/cancel", {}, cookie=cookie
  )[0] == 400


def test_interrupted_job_is_queued_again(site, runner):
  _, store, _ = site
  job_id, = store.queue_analyses(ID, coach(store), [[0, 20]], 60.0)
  store.update_job(job_id, status=RUNNING, started=time.time())
  runner.start()  # 서버를 다시 켠 것과 같다.
  wait_for(lambda: store.job(job_id)["status"] == DONE)


# ---- 요청 ------------------------------------------------------------


def test_only_owner_starts_analysis(site):
  base, store, _ = site
  body = {"ranges": [[0, 20]]}
  editor = login(base, "edit@test.local")
  assert call(
    base, f"/api/matches/{ID}/analyses", body, cookie=editor
  )[0] == 403
  other = login(base, "other@test.local")
  assert call(
    base, f"/api/matches/{ID}/analyses", body, cookie=other
  )[0] == 404
  # 테스트의 가짜 영상은 길이를 읽을 수 없다. 주인이어도 사유를 알린다.
  owner = login(base, "coach@test.local")
  status, _, got = call(
    base, f"/api/matches/{ID}/analyses", body, cookie=owner
  )
  assert status == 400 and "영상 길이" in json.loads(got)["error"]
  assert store.jobs() == []


def test_owner_starts_analysis_on_real_video(site, tmp_path):
  """읽을 수 있는 영상이면 주인의 요청으로 분석이 줄 선다."""
  import cv2
  import numpy as np

  base, store, _ = site
  video = tmp_path / "data" / f"{ID}.mp4"
  video.unlink()
  writer = cv2.VideoWriter(
    str(video.with_suffix(".avi")), cv2.VideoWriter_fourcc(*"MJPG"), 10,
    (64, 48),
  )
  for _ in range(300):
    writer.write(np.zeros((48, 64, 3), np.uint8))
  writer.release()
  video.with_suffix(".avi").rename(video)
  owner = login(base, "coach@test.local")
  status, _, got = call(
    base, f"/api/matches/{ID}/analyses",
    {"ranges": [[0, 12], [15, 30]]}, cookie=owner,
  )
  assert status == 200 and len(json.loads(got)["ids"]) == 2
  assert [(j["start_sec"], j["end_sec"]) for j in store.jobs()] == [
    (0.0, 12.0), (15.0, 30.0),
  ]
  status, _, got = call(
    base, f"/api/matches/{ID}/analyses", {"ranges": [[5, 20]]},
    cookie=owner,
  )
  assert status == 400 and "겹칩니다" in json.loads(got)["error"]


def test_jobs_api_shows_only_visible_matches(site):
  base, store, _ = site
  ids = store.queue_analyses(ID, coach(store), [[0, 20], [30, 60]], 60.0)
  store.update_job(ids[0], status=RUNNING, started=time.time(), progress={
    "done": 1, "total": 2, "stage": TRACKING, "workers": 1,
  })
  cookie = login(base, "view@test.local")
  data = json.loads(call(base, "/api/jobs", cookie=cookie)[2])
  assert [j["status"] for j in data["jobs"]] == [RUNNING, QUEUED]
  running, queued = data["jobs"]
  assert running["percent"] >= 45 and running["can_manage"] is False
  assert queued["position"] == 2 and queued["wait_sec"] >= 0
  # 보기 권한으로는 취소하지 못한다.
  assert call(base, f"/api/jobs/{ids[0]}/cancel", {}, cookie=cookie)[0] == 403
  other = login(base, "other@test.local")
  data = json.loads(call(base, "/api/jobs", cookie=other)[2])
  assert data["jobs"] == []
  # 남의 분석은 없는 분석과 똑같이 보인다.
  assert call(base, f"/api/jobs/{ids[0]}/cancel", {}, cookie=other)[0] == 404
  assert call(base, "/api/jobs/9999/cancel", {}, cookie=other)[0] == 404
  for path in ("/jobs", f"/matches/{ID}/analyze"):
    assert call(base, path, cookie=cookie)[0] == 200
