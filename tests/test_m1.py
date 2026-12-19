import json

import cv2
import numpy as np
import pytest
import yaml

from seohyeon_analyzer.geometry import Rect
from seohyeon_analyzer.ice_mask import OFF_ICE, ON_ICE, UNKNOWN
from seohyeon_analyzer.m1 import (
  analyze_frame,
  draw_overlay,
  run_m1,
  scoreboard_in_view,
  summarize,
)
from seohyeon_analyzer.match_config import load_match_config
from seohyeon_analyzer.person_detector import Detection
from seohyeon_analyzer.scene import CLOSE, OTHER, WIDE, Segment

from conftest import make_rink

ID = "c24OipW5j-M"
W, H = 640, 360
FPS = 10
ICE_TOP = 120
CUT_AT = 20  # 이 프레임부터 파란 그래픽 화면이다.


class FakeDetector:
  """정해 둔 박스를 돌려주는 검출기. 어두운 화면에서는 아무도 없다."""

  def __init__(self, boxes):
    self.boxes = boxes
    self.calls = 0

  def detect(self, image):
    self.calls += 1
    if image[-10, W // 2].max() < 200:
      return []
    return [Detection(*b, 0.9) for b in self.boxes]


BOXES = [
  (300, 180, 340, 280),  # 빙판 위
  (100, 30, 130, 80),  # 관중석
  (500, 250, 560, 360),  # 발이 화면 아래로 잘림
  (20, 10, 60, 50),  # 점수판 안
]


@pytest.fixture(scope="module")
def rink_video(tmp_path_factory):
  """2초는 링크 화면, 1초는 파란 그래픽 화면인 영상."""
  path = tmp_path_factory.mktemp("rink") / "rink.avi"
  writer = cv2.VideoWriter(
    str(path), cv2.VideoWriter_fourcc(*"MJPG"), FPS, (W, H)
  )
  assert writer.isOpened()
  graphic = np.zeros((H, W, 3), np.uint8)
  graphic[:] = (200, 60, 20)
  for i in range(30):
    writer.write(make_rink(W, H, ICE_TOP) if i < CUT_AT else graphic)
  writer.release()
  return path


@pytest.fixture
def config(tmp_path, rink_video):
  data = {
    "match_id": "rink",
    "video": {"path": str(rink_video), "youtube_id": ID},
    "scoreboard_area": {"x": 0, "y": 0, "w": 100, "h": 60},
    "teams": {"our": {"name": "가"}, "opponent": {"name": "나"}},
  }
  path = tmp_path / "rink.yaml"
  path.write_text(yaml.safe_dump(data, allow_unicode=True), "utf-8")
  return load_match_config(path)


def test_analyze_frame():
  board = Rect(0, 0, 100, 60)
  result, ice = analyze_frame(
    make_rink(W, H, ICE_TOP), FakeDetector(BOXES), board
  )
  # 점수판 안의 박스는 빠진다.
  assert [p["on_ice"] for p in result["people"]] == [
    ON_ICE, OFF_ICE, UNKNOWN,
  ]
  assert result["scene_type"] == WIDE
  assert result["ice_ratio"] == pytest.approx((H - ICE_TOP) / H, abs=0.03)
  assert ice.ratio == pytest.approx(result["ice_ratio"], abs=1e-3)


def test_close_scene_when_people_are_large():
  tall = [(250, 60, 400, 300)]
  result, _ = analyze_frame(make_rink(W, H, ICE_TOP), FakeDetector(tall))
  assert result["scene_type"] == CLOSE


def test_scoreboard_in_view(config):
  from dataclasses import replace

  assert scoreboard_in_view(config) == Rect(0, 0, 100, 60)
  assert scoreboard_in_view(replace(config, scoreboard_area=None)) is None
  # video_area로 위 40픽셀을 잘라내면 점수판은 20픽셀만 남는다.
  cropped = replace(config, video_area=Rect(0, 40, W, H - 40))
  assert scoreboard_in_view(cropped) == Rect(0, 0, 100, 20)
  gone = replace(config, video_area=Rect(0, 100, W, H - 100))
  assert scoreboard_in_view(gone) is None


def test_draw_overlay_keeps_input():
  image = make_rink(W, H, ICE_TOP)
  before = image.copy()
  result, ice = analyze_frame(image, FakeDetector(BOXES))
  canvas = draw_overlay(image, result, ice, Rect(0, 0, 100, 60), "t=1.0s")
  assert canvas.shape == image.shape
  assert (image == before).all()
  assert (canvas != image).any()


def test_run_m1_writes_result(config, tmp_path):
  detector = FakeDetector(BOXES)
  seen = []
  out = tmp_path / "결과"
  output = run_m1(
    config,
    detector,
    out,
    sample_fps=5,
    overlay_every=4,
    progress=lambda count, t: seen.append(count),
  )
  saved = json.loads((out / "m1_result.json").read_text("utf-8"))
  assert saved == output
  assert detector.calls == 15 and seen == list(range(1, 16))

  frames = output["frames"]
  assert [f["time_sec"] for f in frames[:3]] == [0.0, 0.2, 0.4]
  assert frames[5]["youtube_url"].endswith(f"v={ID}&t=1s")
  assert frames[0]["cut_distance"] is None
  assert len(frames[0]["people"]) == 3
  assert frames[-1]["people"] == [] and frames[-1]["scene_type"] == OTHER

  # 2초에서 컷. 앞은 wide, 뒤는 other.
  assert [
    (s["start_sec"], s["end_sec"], s["scene_type"])
    for s in output["segments"]
  ] == [(0.0, 1.8, WIDE), (2.0, 2.8, OTHER)]

  summary = output["summary"]
  assert summary["frames"] == 15
  assert summary["s0_scene"]["cuts"] == 1
  assert summary["s0_scene"]["frames_by_type"] == {WIDE: 10, OTHER: 5}
  assert summary["s1_detection"]["people"] == 30
  assert summary["s1_detection"]["frames_without_people"] == 5
  assert summary["s2_on_ice"] == {
    "on_ice": 10, "off_ice": 10, "unknown": 10,
    "unknown_ratio": pytest.approx(0.3333, abs=1e-4),
    "on_ice_per_frame_mean": pytest.approx(0.67, abs=0.01),
    "on_ice_per_frame_max": 1,
  }
  assert output["frame_size"] == {"width": W, "height": H}

  # 4장마다 한 장, 그리고 컷 바로 뒤 프레임(2.0초)을 쓴다.
  names = sorted(p.name for p in (out / "overlay").glob("*.jpg"))
  assert names == [
    "0000000.jpg", "0000008.jpg", "0000016.jpg", "0000020.jpg",
    "0000024.jpg",
  ]
  assert frames[10]["overlay"] == "overlay/0000020.jpg"
  assert "overlay" not in frames[1]


def test_run_m1_range_and_no_overlay(config, tmp_path):
  output = run_m1(
    config, FakeDetector(BOXES), tmp_path / "o",
    start_sec=0.5, end_sec=1.0, sample_fps=10, overlay_every=0,
  )
  assert [f["time_sec"] for f in output["frames"]] == pytest.approx(
    [0.5, 0.6, 0.7, 0.8, 0.9]
  )
  assert not (tmp_path / "o" / "overlay").exists()
  assert output["range"] == {
    "start_sec": 0.5, "end_sec": 1.0, "sample_fps": 10,
  }


def test_frame_offset_with_video_area(config, tmp_path):
  from dataclasses import replace

  cropped = replace(config, video_area=Rect(0, 40, W, H - 40))
  output = run_m1(
    cropped, FakeDetector([]), tmp_path / "o", end_sec=0.3,
    overlay_every=0,
  )
  assert output["frame_offset"] == {"x": 0, "y": 40}
  assert output["frame_size"] == {"width": W, "height": H - 40}


def test_summarize_empty():
  summary = summarize([], [])
  assert summary["frames"] == 0
  assert summary["s1_detection"]["people_per_frame_mean"] == 0.0
  assert summary["s2_on_ice"]["unknown_ratio"] == 0.0
  assert "speed" not in summary


def test_summarize_seconds_by_type():
  segments = [
    Segment(0.0, 10.0, WIDE, 21),
    Segment(10.5, 12.5, CLOSE, 5),
    Segment(13.0, 20.0, WIDE, 15),
  ]
  summary = summarize([], segments)
  assert summary["s0_scene"]["seconds_by_type"] == {WIDE: 17.0, CLOSE: 2.0}
  assert summary["s0_scene"]["cuts"] == 2
