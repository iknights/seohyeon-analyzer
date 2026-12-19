import copy
import json
import threading
import urllib.error
import urllib.request

import pytest

from seohyeon_analyzer import edits
from seohyeon_analyzer.edits import (
  EditError,
  anchor_of,
  apply_edits,
  assign,
  clear,
  find_track,
  load_edits,
  resolve,
  save_edits,
)
from seohyeon_analyzer.m5 import person_label
from seohyeon_analyzer.match_lookup import (
  create_match_config,
  find_match_config,
)
from seohyeon_analyzer.viewer import (
  build_viewer,
  edit_people,
  edits_path,
  load_result,
  make_server,
)

ID = "c24OipW5j-M"
NAMES = {
  "our": "레드", "opponent": "화이트", "other": "그 외",
  "unknown": "팀 미상",
}


def track(track_id, start, end, x=100, on_ice="on_ice"):
  count = int(round((end - start) * 10)) + 1
  return {
    "track_id": track_id, "start_sec": start, "end_sec": end,
    "on_ice": on_ice, "on_ice_ratio": 1.0, "scene_type": "wide",
    "person_id": None,
    "boxes": [
      {"time_sec": round(start + i / 10, 1),
       "box": [x, 100, x + 40, 200], "score": 0.9, "on_ice": on_ice}
      for i in range(count)
    ],
  }


def person(person_id, team, number, status, track_ids, tracks):
  by_id = {t["track_id"]: t for t in tracks}
  return {
    "person_id": person_id, "team": team, "number": number,
    "status": status, "label": person_label(
      {"team": team, "number": number, "person_id": person_id}, NAMES
    ),
    "tracks": [
      {"track_id": i, "source": "read" if number else "none",
       "status": status}
      for i in track_ids
    ],
    "segments": [
      {"start_sec": by_id[i]["start_sec"], "end_sec": by_id[i]["end_sec"],
       "scene_type": "wide", "status": status, "source": "none",
       "track_ids": [i]}
      for i in track_ids
    ],
  }


def result():
  """레드 72번(Track 1), 미확인 둘(Track 2·3, Track 4), 빙판 밖 Track 5."""
  tracks = [
    track(1, 0, 5), track(2, 10, 14, x=300), track(3, 15, 18, x=320),
    track(4, 30, 36, x=600), track(5, 40, 43, x=900, on_ice="off_ice"),
  ]
  people = [
    person(1, "our", 72, "CONFIRMED_CANDIDATE", [1], tracks),
    person(2, "unknown", None, "UNKNOWN", [2, 3], tracks),
    person(3, "opponent", None, "UNKNOWN", [4], tracks),
  ]
  for p in people:
    for entry in p["tracks"]:
      tracks[entry["track_id"] - 1]["person_id"] = p["person_id"]
  return {
    "match_id": ID, "youtube_id": ID, "youtube_offset_sec": 0.0,
    "range": {"start_sec": 0.0, "end_sec": 60.0, "sample_fps": 10.0},
    "frame_size": {"width": 1920, "height": 1080},
    "frame_offset": {"x": 0, "y": 0},
    "teams": {"names": NAMES, "clusters": []},
    "tracks": tracks, "people": people,
  }


def apply(data, saved):
  return apply_edits(data, saved, person_label)


def owner(data, track_id):
  for p in data["people"]:
    if any(e["track_id"] == track_id for e in p["tracks"]):
      return p
  return None


def test_no_edits_changes_nothing():
  data = result()
  assert apply(data, []) is data


def test_assign_team_and_number_to_unknown_person():
  data = result()
  before = copy.deepcopy(data)
  saved = assign(data, [], [2, 3], "opponent", 9)
  edited = apply(data, saved)
  assert data == before  # 원래 결과는 그대로다

  p = owner(edited, 2)
  assert p is owner(edited, 3)
  assert (p["team"], p["number"], p["label"]) == ("opponent", 9, "화이트 9번")
  assert p["status"] == "CONFIRMED" and p["manual"] is True
  assert all(e["source"] == "manual" for e in p["tracks"])
  assert [s["status"] for s in p["segments"]] == ["CONFIRMED"]
  # 번호가 있는 사람이 먼저 오고 번호가 다시 매겨진다.
  assert [x["label"] for x in edited["people"]] == [
    "화이트 9번", "레드 72번", "미확인 3 (화이트)",
  ]
  assert [x["person_id"] for x in edited["people"]] == [1, 2, 3]
  by_id = {t["track_id"]: t["person_id"] for t in edited["tracks"]}
  assert by_id == {1: 2, 2: 1, 3: 1, 4: 3, 5: None}


def test_same_team_number_merges_people():
  data = result()
  saved = assign(data, [], [2, 3], "our", 72)  # 자동 72번과 같은 번호
  saved = assign(data, saved, [4], "our", 72)
  edited = apply(data, saved)
  p = owner(edited, 1)
  assert [e["track_id"] for e in p["tracks"]] == [1, 2, 3, 4]
  assert len(edited["people"]) == 1
  assert p["status"] == "CONFIRMED" and p["manual"] is True
  # 자동으로 읽은 Track은 제 상태를 지킨다.
  assert p["tracks"][0]["status"] == "CONFIRMED_CANDIDATE"
  assert [s["track_ids"] for s in p["segments"]] == [[1], [2, 3], [4]]


def test_team_only_keeps_people_apart():
  data = result()
  saved = assign(data, [], [2, 3], "our", None)
  saved = assign(data, saved, [4], "our", None)
  edited = apply(data, saved)
  assert owner(edited, 2) is not owner(edited, 4)
  assert owner(edited, 2)["label"].endswith("(레드)")
  assert owner(edited, 2)["number"] is None
  assert owner(edited, 2)["manual"] is True


def test_later_edit_wins_and_fixes_wrong_number():
  data = result()
  saved = assign(data, [], [1], "our", 12)  # 자동 72번은 틀렸다
  assert owner(apply(data, saved), 1)["number"] == 12
  saved = assign(data, saved, [1], "opponent", 7)
  p = owner(apply(data, saved), 1)
  assert (p["team"], p["number"]) == ("opponent", 7)


def test_clear_restores_automatic_result():
  data = result()
  saved = assign(data, [], [2, 3], "opponent", 9)
  saved = assign(data, saved, [4], "our", 5)
  saved = clear(data, saved, [2, 3])
  edited = apply(data, saved)
  assert owner(edited, 2)["number"] is None
  assert owner(edited, 2)["manual"] is False
  assert owner(edited, 4)["number"] == 5
  assert clear(data, saved, [4]) == []


def test_track_without_person_can_be_assigned():
  data = result()
  saved = assign(data, [], [5], "other", None)
  p = owner(apply(data, saved), 5)
  assert p["team"] == "other" and p["manual"] is True


def test_edits_survive_reanalysis():
  data = result()
  saved = assign(data, [], [2, 3], "opponent", 9)
  # 다시 분석해 Track 번호가 바뀌고 박스가 조금 달라졌다.
  again = result()
  for t in again["tracks"]:
    t["track_id"] += 100
    for b in t["boxes"]:
      b["box"] = [v + 3 for v in b["box"]]
  for p in again["people"]:
    for e in p["tracks"]:
      e["track_id"] += 100
    for s in p["segments"]:
      s["track_ids"] = [i + 100 for i in s["track_ids"]]
  assert resolve(again, saved) == {
    102: {"team": "opponent", "number": 9},
    103: {"team": "opponent", "number": 9},
  }
  assert owner(apply(again, saved), 102)["label"] == "화이트 9번"


def test_find_track_needs_same_time_and_place():
  tracks = result()["tracks"]
  assert find_track(tracks, anchor_of(tracks[1])) == 2
  spot = anchor_of(tracks[1])
  assert find_track(tracks, {**spot, "time_sec": 25.0}) is None
  assert find_track(
    tracks, {**spot, "box": [800, 100, 840, 200]}
  ) is None
  # 분석 구간이 달라져 자리를 못 찾은 수정은 건너뛴다.
  assert resolve({"tracks": tracks[:1]}, [
    {"anchors": [spot], "team": "our", "number": 1}
  ]) == {}


@pytest.mark.parametrize("track_ids, team, number", [
  ([], "our", 7), ([99], "our", 7), ([2], "nobody", 7), ([2], None, 7),
  ([2], "our", 100), ([2], "our", -1), ([2], "our", "7"),
  ([2], "our", 7.0), ([2], "our", True),
])
def test_assign_rejects(track_ids, team, number):
  with pytest.raises(EditError):
    assign(result(), [], track_ids, team, number)


def test_save_and_load(tmp_path):
  path = tmp_path / "edits.json"
  assert load_edits(path) == []
  saved = assign(result(), [], [4], "our", 5)
  save_edits(path, saved)
  assert load_edits(path) == saved
  path.write_text('{"version": 99, "edits": []}', "utf-8")
  with pytest.raises(EditError):
    load_edits(path)


# ---- 재생 화면 서버 ------------------------------------------------


@pytest.fixture
def workspace(tmp_path):
  video = tmp_path / "data" / f"{ID}.mp4"
  video.parent.mkdir(parents=True)
  video.write_bytes(b"video")
  create_match_config(video, tmp_path / "configs")
  config = find_match_config(ID, tmp_path / "configs")
  path = tmp_path / "data" / "m5" / ID / "m5_result.json"
  path.parent.mkdir(parents=True)
  path.write_text(json.dumps(result(), ensure_ascii=False), "utf-8")
  return config, path


def test_edit_people_saves_and_rebuilds(workspace):
  config, path = workspace
  original = path.read_text("utf-8")
  answer = edit_people(
    path, config, {"tracks": [2, 3], "team": "opponent", "number": 9}
  )
  assert answer == {"person": 1}
  assert path.read_text("utf-8") == original  # 결과 파일은 그대로다
  assert len(load_edits(edits_path(path))) == 1
  assert owner(load_result(path), 2)["label"] == "화이트 9번"
  assert "화이트 9번" in path.with_name("viewer.html").read_text("utf-8")

  answer = edit_people(path, config, {"tracks": [2, 3], "clear": True})
  assert load_edits(edits_path(path)) == []
  assert owner(load_result(path), 2)["number"] is None


def test_edit_people_rejects_bad_requests(workspace):
  config, path = workspace
  for request in ({}, {"tracks": "2"}, {"tracks": [True]},
                  {"tracks": [2], "team": "our", "number": 300}):
    with pytest.raises(EditError):
      edit_people(path, config, request)
  assert not edits_path(path).exists()


@pytest.fixture
def server(workspace):
  config, path = workspace
  html = build_viewer(path, config)
  httpd = make_server(
    html, config.video_path, result_path=path, config=config
  )
  thread = threading.Thread(target=httpd.serve_forever, daemon=True)
  thread.start()
  yield f"http://127.0.0.1:{httpd.server_address[1]}", path
  httpd.shutdown()
  httpd.server_close()


def post(url, body, headers=None):
  base = {"Content-Type": "application/json", "X-Viewer-Edit": "1"}
  base.update(headers or {})
  base = {k: v for k, v in base.items() if v is not None}
  request = urllib.request.Request(
    url, data=json.dumps(body).encode(), headers=base, method="POST"
  )
  try:
    with urllib.request.urlopen(request) as response:
      return response.status, json.loads(response.read())
  except urllib.error.HTTPError as error:
    return error.code, error.read()


def test_server_edit(server):
  url, path = server
  status, answer = post(
    url + "/edit", {"tracks": [4], "team": "opponent", "number": 61}
  )
  assert (status, answer) == (200, {"person": 1})
  page = urllib.request.urlopen(url + "/").read().decode()
  assert "화이트 61번" in page

  status, answer = post(url + "/edit", {"tracks": [4], "team": "x"})
  assert status == 400


def test_server_edit_refuses_foreign_requests(server):
  url, path = server
  body = {"tracks": [4], "team": "opponent", "number": 61}
  # 다른 웹사이트가 보낼 수 있는 꼴의 요청은 받지 않는다.
  assert post(url + "/edit", body, {"X-Viewer-Edit": None})[0] == 403
  assert post(url + "/edit", body, {"Content-Type": "text/plain"})[0] == 403
  assert post(url + "/edit", body, {"Host": "evil.example"})[0] == 403
  assert post(url + "/other", body)[0] == 404
  assert not edits_path(path).exists()


def test_server_without_result_has_no_edit(workspace):
  config, path = workspace
  httpd = make_server(build_viewer(path, config), config.video_path)
  thread = threading.Thread(target=httpd.serve_forever, daemon=True)
  thread.start()
  try:
    url = f"http://127.0.0.1:{httpd.server_address[1]}/edit"
    assert post(url, {"tracks": [4], "team": "our"})[0] == 404
  finally:
    httpd.shutdown()
    httpd.server_close()
  assert edits is not None
