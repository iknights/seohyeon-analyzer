import numpy as np
import pytest

from seohyeon_analyzer.scene import (
  CLOSE,
  OTHER,
  WIDE,
  SceneSettings,
  build_segments,
  classify_frame,
  frame_signature,
  signature_distance,
)

from conftest import make_rink


def test_signature_distance():
  rink = frame_signature(make_rink(640, 360))
  assert signature_distance(rink, rink) == pytest.approx(0.0, abs=1e-3)
  # 조금 밝아진 같은 장면은 가깝다.
  brighter = np.clip(make_rink(640, 360).astype(int) + 3, 0, 255)
  near = signature_distance(rink, frame_signature(brighter.astype(np.uint8)))
  # 전혀 다른 화면(파란 그래픽)은 멀다.
  graphic = np.zeros((360, 640, 3), np.uint8)
  graphic[:] = (200, 60, 20)
  far = signature_distance(rink, frame_signature(graphic))
  assert near < 0.45 <= far <= 1.0


def test_classify_frame():
  assert classify_frame(0.05, []) == OTHER
  assert classify_frame(0.05, [0.9]) == OTHER
  assert classify_frame(0.6, []) == WIDE
  assert classify_frame(0.6, [0.1, 0.2, 0.15]) == WIDE
  assert classify_frame(0.6, [0.5, 0.7, 0.2]) == CLOSE
  settings = SceneSettings(close_person_height=0.1, min_ice_ratio=0.7)
  assert classify_frame(0.8, [0.15], settings) == CLOSE
  assert classify_frame(0.6, [0.15], settings) == OTHER


def test_build_segments_splits_at_cuts():
  times = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5]
  types = [WIDE, WIDE, CLOSE, OTHER, OTHER, WIDE]
  distances = [None, 0.1, 0.2, 0.9, 0.1, 0.6]
  segments = build_segments(times, types, distances)
  assert [s.to_dict() for s in segments] == [
    # 다수결: wide 2, close 1
    {"start_sec": 0.0, "end_sec": 1.0, "scene_type": WIDE,
     "frame_count": 3},
    {"start_sec": 1.5, "end_sec": 2.0, "scene_type": OTHER,
     "frame_count": 2},
    {"start_sec": 2.5, "end_sec": 2.5, "scene_type": WIDE,
     "frame_count": 1},
  ]


def test_build_segments_edge_cases():
  assert build_segments([], [], []) == []
  one = build_segments([3.0], [CLOSE], [None])
  assert len(one) == 1 and one[0].scene_type == CLOSE
  with pytest.raises(ValueError):
    build_segments([0.0, 1.0], [WIDE], [None, 0.1])
  # 컷 기준을 높이면 나뉘지 않는다.
  loose = SceneSettings(cut_distance=0.95)
  assert len(build_segments(
    [0.0, 0.5], [WIDE, WIDE], [None, 0.9], loose
  )) == 1
