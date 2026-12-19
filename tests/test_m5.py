import json

import cv2
import pytest
import yaml

from seohyeon_analyzer.identity import CANDIDATE, CONFIRMED_CANDIDATE
from seohyeon_analyzer.jersey import JerseySettings
from seohyeon_analyzer.m5 import RESULT_NAME, main, person_label, run_m5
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
