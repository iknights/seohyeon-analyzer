import json

import cv2
import pytest
import yaml

from seohyeon_analyzer.identity import CANDIDATE, CONFIRMED_CANDIDATE
from seohyeon_analyzer.jersey import JerseySettings
from seohyeon_analyzer.m5 import (
  RESULT_NAME,
  main,
  person_label,
  run_m5,
  run_m5_parts,
  split_switched_tracks,
)
from seohyeon_analyzer.match_config import load_match_config
from seohyeon_analyzer.person_detector import Detection
from seohyeon_analyzer.team import TeamSettings

from conftest import make_rink

ID = "c24OipW5j-M"
W, H = 640, 360
FPS = 10
ICE_TOP = 120
FRAMES = 60
RED = (40, 30, 200)  # BGR
WHITE = (245, 245, 245)
STRIPE = (20, 20, 20)

# (왼쪽 x, 색, 줄무늬 여부): 붉은 팀 2명, 흰 팀 2명, 심판 1명
PEOPLE = [
  (60, RED, False), (160, RED, False),
  (300, WHITE, False), (400, WHITE, False),
  (520, WHITE, True),
]
TOP, BOTTOM, WIDTH = 150, 330, 60
# 첫 번째 사람은 20~30번째 프레임에서 가려져 Track이 끊긴다.
HIDDEN = range(20, 30)


def draw(index):
  image = make_rink(W, H, ICE_TOP)
  for x, color, stripes in PEOPLE:
    cv2.rectangle(image, (x, TOP), (x + WIDTH, BOTTOM), color, -1)
    if stripes:
      for sx in range(x, x + WIDTH, 12):
        cv2.rectangle(image, (sx, TOP), (sx + 5, BOTTOM), STRIPE, -1)
  return image


class FixedDetector:
  def __init__(self):
    self.calls = 0

  def detect(self, image):
    index = self.calls
    self.calls += 1
    return [
      Detection(x, TOP, x + WIDTH, BOTTOM, 0.9)
      for i, (x, _, _) in enumerate(PEOPLE)
      if not (i == 0 and index in HIDDEN)
    ]


class FakeReader:
  """왼쪽에서 첫째 사람은 72번, 셋째 사람은 9번으로 읽는다."""

  settings = JerseySettings(min_box_height=100)

  def read(self, image, box):
    if box[0] < 100:
      return (72, 0.9)
    if 280 < box[0] < 350:
      return (9, 0.9)
    return None


class FakeBatchReader(FakeReader):
  """같은 답을 묶어 읽기로 준다. 한 번에 읽은 장수를 적어 둔다."""

  def __init__(self):
    self.batches = []

  def read(self, image, box):
    raise AssertionError("묶어 읽을 수 있으면 한 장씩 읽지 않는다")

  def prepare(self, image, box):
    return FakeReader.read(self, image, box) or "none"

  def read_prepared(self, blobs):
    self.batches.append(len(blobs))
    return [None if b == "none" else b for b in blobs]


@pytest.fixture(scope="module")
def video(tmp_path_factory):
  path = tmp_path_factory.mktemp("m5") / "teams.avi"
  writer = cv2.VideoWriter(
    str(path), cv2.VideoWriter_fourcc(*"MJPG"), FPS, (W, H)
  )
  assert writer.isOpened()
  for i in range(FRAMES):
    writer.write(draw(i))
  writer.release()
  return path


def write_config(folder, video, colors=True):
  data = {
    "match_id": "teams",
    "video": {"path": str(video), "youtube_id": ID},
    "teams": {
      "our": {"name": "레드", "colors": [[200, 30, 40]] if colors else []},
      "opponent": {
        "name": "화이트", "colors": [[240, 240, 240]] if colors else [],
      },
    },
  }
  path = folder / "teams.yaml"
  path.write_text(yaml.safe_dump(data, allow_unicode=True), "utf-8")
  return path


SETTINGS = dict(
  team_settings=TeamSettings(clusters=3),
  jersey_settings=JerseySettings(min_box_height=100),
)


def run(tmp_path, video, reader=FakeReader(), colors=True):
  config = load_match_config(write_config(tmp_path, video, colors))
  return run_m5(
    config, FixedDetector(), tmp_path / "out", reader=reader,
    sample_fps=FPS, overlay_every=0, max_lost_sec=0.3, **SETTINGS,
  )


def test_run_m5_groups_people(tmp_path, video):
  output = run(tmp_path, video)
  saved = json.loads(
    (tmp_path / "out" / RESULT_NAME).read_text(encoding="utf-8")
  )
  assert saved["people"] == output["people"]
  assert not (tmp_path / "out" / "m2_result.json").exists()

  tracks = output["tracks"]
  assert len(tracks) == 6  # 다섯 명 + 끊긴 뒤 다시 잡힌 한 명
  teams = sorted(t["team"] for t in tracks)
  assert teams == ["opponent", "opponent", "other", "our", "our", "our"]

  people = output["people"]
  assert [p["label"] for p in people] == [
    "화이트 9번", "레드 72번", "미확인 3 (화이트)", "미확인 4 (그 외)",
    "미확인 5 (레드)",
  ]
  # 끊긴 두 Track이 같은 번호로 한 사람이 된다.
  player = people[1]
  assert len(player["tracks"]) == 2
  assert player["status"] == CONFIRMED_CANDIDATE
  assert len(player["segments"]) == 1
  for entry in player["tracks"]:
    track = next(t for t in tracks if t["track_id"] == entry["track_id"])
    assert track["person_id"] == player["person_id"]
    assert track["number"] == 72

  summary = output["summary"]
  assert summary["m3_team"]["tracks_by_team"] == {
    "our": 3, "opponent": 2, "other": 1,
  }
  assert summary["m4_number"]["tracks_by_status"]["confirmed"] == 3
  assert summary["m5_identity"]["people"] == 5
  assert summary["m5_identity"]["people_with_number"] == 2
  assert output["teams"]["names"]["our"] == "레드"


def test_run_m5_without_reader_links_by_position(tmp_path, video):
  output = run(tmp_path, video, reader=None)
  people = output["people"]
  assert all(p["number"] is None for p in people)
  # 번호가 없어도 같은 자리에서 곧바로 다시 잡힌 Track은 이어진다.
  assert len(people) == 5
  assert sorted(len(p["tracks"]) for p in people) == [1, 1, 1, 1, 2]


def test_run_m5_without_team_colors(tmp_path, video):
  output = run(tmp_path, video, colors=False)
  labels = [p["label"] for p in output["people"]]
  assert any(label.startswith("A팀 ") for label in labels)
  assert any(label.startswith("B팀 ") for label in labels)


def test_person_label():
  names = {"our": "레드", "unknown": "팀 미상"}
  assert person_label(
    {"team": "our", "number": 7, "person_id": 1}, names
  ) == "레드 7번"
  assert person_label(
    {"team": "unknown", "number": None, "person_id": 12}, names
  ) == "미확인 12 (팀 미상)"
  assert CANDIDATE != CONFIRMED_CANDIDATE


def test_main_reports_missing_match(tmp_path, capsys):
  (tmp_path / "configs").mkdir()
  code = main([ID, "--configs", str(tmp_path / "configs")])
  assert code == 2
  assert "오류" in capsys.readouterr().err


class LabelModel:
  """색 특징이 [0]이면 A팀, [1]이면 B팀으로 보는 가짜 팀 묶음."""

  def classify(self, feature):
    return "A" if feature[0] < 0.5 else "B"


A, B = [0.0], [1.0]


def switched_track(gap=True):
  """3초는 A팀 선수, 놓친 뒤 2초는 B팀 선수를 따라간 Track."""
  times = [round(i / 10, 1) for i in range(30)]
  times += [round(3.0 + (0.8 if gap else 0.0) + i / 10, 1) for i in range(20)]
  track = {
    "track_id": 7, "start_sec": times[0], "end_sec": times[-1],
    "frame_count": len(times), "on_ice": "on_ice", "on_ice_ratio": 1.0,
    "scene_type": "wide", "mean_score": 0.9, "median_height": 100.0,
    "boxes": [
      {"time_sec": t, "box": [100, 100, 140, 200], "score": 0.9,
       "on_ice": "on_ice"}
      for t in times
    ],
  }
  colors = {7: [(t, A if i < 30 else B) for i, t in enumerate(times)]}
  reads = {7: [(1.0, 9, 0.9), (2.0, 9, 0.9), (4.5, 17, 0.9)]}
  return track, colors, reads


SPLIT = TeamSettings(smooth_frames=1)


def test_split_switched_track():
  track, colors, reads = switched_track()
  other = {**track, "track_id": 3, "on_ice": "off_ice"}
  tracks, count = split_switched_tracks(
    [other, track], colors, reads, LabelModel(), SPLIT
  )
  assert count == 1
  assert [t["track_id"] for t in tracks] == [3, 7, 8]
  first, second = tracks[1], tracks[2]
  assert (first["start_sec"], first["end_sec"]) == (0.0, 2.9)
  assert (second["start_sec"], second["end_sec"]) == (3.8, 5.7)
  assert first["frame_count"] == 30 and second["frame_count"] == 20
  assert first["split_from"] == 7 and second["split_from"] == 7
  assert second["scene_type"] == "wide"
  # 색과 번호 읽기도 같은 시각에서 나뉜다.
  assert all(feature == A for _, feature in colors[7])
  assert all(feature == B for _, feature in colors[8])
  assert [n for _, n, _ in reads[7]] == [9, 9]
  assert [n for _, n, _ in reads[8]] == [17]


def test_split_prefers_nearby_gap():
  track, colors, reads = switched_track()
  # 색은 놓친 구간보다 0.5초 먼저 바뀐 것으로 보이지만 놓친 구간에서
  # 나눈다.
  colors[7] = [
    (t, B if t >= 2.5 else A) for t, _ in colors[7]
  ]
  tracks, count = split_switched_tracks(
    [track], colors, reads, LabelModel(), SPLIT
  )
  assert count == 1
  assert tracks[0]["end_sec"] == 2.9 and tracks[1]["start_sec"] == 3.8


def test_split_without_gap_cuts_at_switch():
  track, colors, reads = switched_track(gap=False)
  tracks, count = split_switched_tracks(
    [track], colors, reads, LabelModel(), SPLIT
  )
  assert count == 1
  assert tracks[0]["end_sec"] == 2.9 and tracks[1]["start_sec"] == 3.0


def test_no_split_for_one_team_or_no_model():
  track, colors, reads = switched_track()
  assert split_switched_tracks([track], colors, reads, None) == (
    [track], 0,
  )
  colors[7] = [(t, A) for t, _ in colors[7]]
  tracks, count = split_switched_tracks(
    [track], colors, reads, LabelModel(), SPLIT
  )
  assert count == 0 and tracks == [track]


def test_split_twice():
  track, colors, reads = switched_track(gap=False)
  times = [t for t, _ in colors[7]]
  colors[7] = [
    (t, A if i < 15 else B if i < 32 else A)
    for i, t in enumerate(times)
  ]
  tracks, count = split_switched_tracks(
    [track], colors, reads, LabelModel(), SPLIT
  )
  assert count == 2
  assert [t["frame_count"] for t in tracks] == [15, 17, 18]
  assert [t["split_from"] for t in tracks] == [7, 7, 7]


def test_batched_reader_gives_same_result(tmp_path, video):
  """번호를 모아서 읽어도 결과가 한 장씩 읽을 때와 같다."""
  for name in ("a", "b"):
    (tmp_path / name).mkdir()
  single = run(tmp_path / "a", video)
  reader = FakeBatchReader()
  batched = run(tmp_path / "b", video, reader=reader)
  assert batched["people"] == single["people"]
  assert [t["number_votes"] for t in batched["tracks"]] == [
    t["number_votes"] for t in single["tracks"]
  ]
  # 32장씩 모아 읽고, 남은 것은 끝에서 읽는다.
  assert reader.batches and max(reader.batches) <= 32 + len(PEOPLE)
  assert sum(reader.batches) > 0


def people_view(output):
  """사람 번호와 Track 번호에 매이지 않는 사람 목록."""
  return sorted(
    (
      str(p["team"]), p["number"] or 0, p["status"],
      tuple((s["start_sec"], s["end_sec"]) for s in p["segments"]),
    )
    for p in output["people"]
  )


def test_run_m5_in_parts_matches_single_pass(tmp_path, video):
  """구간을 나눠 분석하고 이어 붙여도 한 번에 한 것과 같다."""
  for name in ("a", "b"):
    (tmp_path / name).mkdir()
  single = run(tmp_path / "a", video)
  config = load_match_config(write_config(tmp_path / "b", video))
  parted = run_m5(
    config, FixedDetector(), tmp_path / "b" / "out", reader=FakeReader(),
    sample_fps=FPS, overlay_every=0, max_lost_sec=0.3,
    part_sec=3.0, overlap_sec=1.0, **SETTINGS,
  )
  assert parted["summary"]["parts"]["count"] == 2
  # 경계(3초)에 걸친 다섯 사람이 모두 이어 붙는다.
  assert parted["summary"]["parts"]["tracks_joined_at_boundaries"] == 5
  assert len(parted["tracks"]) == len(single["tracks"])
  assert people_view(parted) == people_view(single)


def test_run_m5_parts_resumes_finished_parts(tmp_path, video):
  """끝난 구간의 기록이 있으면 다시 분석하지 않는다."""
  (tmp_path / "a").mkdir()
  single = run(tmp_path / "a", video)
  config = load_match_config(write_config(tmp_path, video))
  made = []

  def make_tools():
    made.append(FixedDetector())
    return made[-1], FakeReader()

  seen = []
  options = dict(
    sample_fps=FPS, part_sec=3.0, overlap_sec=1.0, workers=1,
    track_options={"max_lost_sec": 0.3}, **SETTINGS,
  )
  first = run_m5_parts(
    config, tmp_path / "out", make_tools,
    progress=lambda *step: seen.append(step), **options,
  )
  assert [step[:2] for step in seen] == [(1, 2), (2, 2)]
  assert made[0].calls == 70  # 40장 + 30장(겹친 10장 포함)
  assert people_view(first) == people_view(single)
  assert json.loads(
    (tmp_path / "out" / RESULT_NAME).read_text("utf-8")
  )["summary"]["parts"]["workers"] == 1
  second = run_m5_parts(config, tmp_path / "out", make_tools, **options)
  assert made[1].calls == 0
  assert people_view(second) == people_view(first)
