import json

import cv2
import numpy as np
import pytest
import yaml

from seohyeon_analyzer.ice_mask import OFF_ICE, ON_ICE, UNKNOWN
from seohyeon_analyzer.m2 import (
  run_m2,
  summarize,
  summarize_track,
  track_color,
)
from seohyeon_analyzer.match_config import load_match_config
from seohyeon_analyzer.person_detector import Detection
from seohyeon_analyzer.scene import WIDE, Segment

from conftest import make_rink

ID = "c24OipW5j-M"
W, H = 640, 360
FPS = 10
ICE_TOP = 120
CUT_AT = 20


class MovingDetector:
  """프레임마다 오른쪽으로 가는 선수 한 명과 관중 한 명을 돌려준다.

  파란 그래픽 화면에서는 아무도 없다.
  """

  def __init__(self):
    self.calls = 0

  def detect(self, image):
    step = self.calls
    self.calls += 1
    if image[-10, W // 2].max() < 200:
      return []
    x = 100 + 6 * step
    return [
      Detection(x, 180, x + 40, 280, 0.9),  # 빙판 위 선수
      Detection(500, 30, 530, 80, 0.8),  # 관중석
    ]


@pytest.fixture(scope="module")
def rink_video(tmp_path_factory):
  """2초는 링크 화면, 1초는 파란 그래픽, 다시 1초는 링크 화면."""
  path = tmp_path_factory.mktemp("rink") / "rink.avi"
  writer = cv2.VideoWriter(
    str(path), cv2.VideoWriter_fourcc(*"MJPG"), FPS, (W, H)
  )
  assert writer.isOpened()
  graphic = np.zeros((H, W, 3), np.uint8)
  graphic[:] = (200, 60, 20)
  for i in range(40):
    is_rink = i < CUT_AT or i >= 30
    writer.write(make_rink(W, H, ICE_TOP) if is_rink else graphic)
  writer.release()
  return path


@pytest.fixture
def config(tmp_path, rink_video):
  data = {
    "match_id": "rink",
    "video": {"path": str(rink_video), "youtube_id": ID},
    "teams": {"our": {"name": "가"}, "opponent": {"name": "나"}},
  }
  path = tmp_path / "rink.yaml"
  path.write_text(yaml.safe_dump(data, allow_unicode=True), "utf-8")
  return load_match_config(path)


def box(t, on_ice=ON_ICE, score=0.9):
  return {
    "time_sec": t, "box": [10, 20, 50, 120], "score": score,
    "on_ice": on_ice, "scene_type": WIDE,
  }


def test_summarize_track():
  boxes = [box(1.0), box(1.1, OFF_ICE), box(1.2), box(1.3, UNKNOWN)]
  track = summarize_track(7, boxes)
  assert track["track_id"] == 7
  assert (track["start_sec"], track["end_sec"]) == (1.0, 1.3)
  assert track["frame_count"] == 4
  # 미판정을 뺀 3장 중 2장이 빙판 위다.
  assert track["on_ice_ratio"] == pytest.approx(0.667, abs=1e-3)
  assert track["on_ice"] == ON_ICE
  assert track["median_height"] == 100
  assert track["boxes"][0] == {
    "time_sec": 1.0, "box": [10, 20, 50, 120], "score": 0.9,
    "on_ice": ON_ICE,
  }


def test_track_on_ice_status():
  off = summarize_track(1, [box(0, OFF_ICE), box(1, OFF_ICE), box(2)])
  assert off["on_ice"] == OFF_ICE
  unknown = summarize_track(1, [box(0, UNKNOWN)])
  assert unknown["on_ice"] == UNKNOWN and unknown["on_ice_ratio"] is None


def test_track_color_is_stable():
  assert track_color(5) == track_color(5)
  assert track_color(5) != track_color(6)
  assert all(0 <= v <= 255 for v in track_color(123))


def test_run_m2(config, tmp_path):
  detector = MovingDetector()
  out = tmp_path / "결과"
  output = run_m2(config, detector, out, sample_fps=10, overlay_every=10)
  saved = json.loads((out / "m2_result.json").read_text("utf-8"))
  assert saved == output
  assert detector.calls == 40

  tracks = output["tracks"]
  # 그래픽 화면(2~3초)을 사이에 두고 Track이 끊긴다.
  on_ice = [t for t in tracks if t["on_ice"] == ON_ICE]
  assert [(t["start_sec"], t["end_sec"]) for t in on_ice] == [
    (0.0, 1.9), (3.0, 3.9),
  ]
  assert on_ice[0]["track_id"] != on_ice[1]["track_id"]
  assert on_ice[0]["frame_count"] == 20
  # 선수 박스가 프레임마다 오른쪽으로 간다.
  xs = [b["box"][0] for b in on_ice[0]["boxes"]]
  assert xs == sorted(xs) and xs[-1] - xs[0] == pytest.approx(114)
  off = [t for t in tracks if t["on_ice"] == OFF_ICE]
  assert len(off) == 2

  summary = output["summary"]
  assert summary["frames"] == 40 and summary["cuts"] == 2
  assert summary["tracks_by_on_ice"] == {ON_ICE: 2, OFF_ICE: 2}
  assert summary["on_ice_tracks"]["count"] == 2
  assert summary["on_ice_tracks"]["duration_max_sec"] == 1.9
  assert output["tracking"] == {
    "camera_motion": True, "max_lost_frames": 10, "min_track_frames": 3,
  }
  assert len(list((out / "overlay").glob("*.jpg"))) == 4


def test_short_tracks_are_dropped(config, tmp_path):
  output = run_m2(
    config, MovingDetector(), tmp_path / "o", end_sec=0.2,
    overlay_every=0,
  )
  # 0.0초, 0.1초 두 장뿐이라 기준(3장)에 못 미친다.
  assert output["tracks"] == []
  assert not (tmp_path / "o" / "overlay").exists()


def test_summarize_empty():
  summary = summarize([], [], 0)
  assert summary["tracks"] == 0
  assert summary["on_ice_tracks"]["duration_mean_sec"] == 0.0


def test_summarize_starts_per_minute():
  tracks = [
    {"on_ice": ON_ICE, "start_sec": 0.0, "end_sec": 4.0},
    {"on_ice": ON_ICE, "start_sec": 5.0, "end_sec": 7.0},
    {"on_ice": OFF_ICE, "start_sec": 0.0, "end_sec": 30.0},
  ]
  summary = summarize(tracks, [Segment(0.0, 30.0, WIDE, 300)], 300)
  assert summary["on_ice_tracks"] == {
    "count": 2, "duration_mean_sec": 3.0, "duration_median_sec": 3.0,
    "duration_max_sec": 4.0, "starts_per_minute": 4.0,
  }
