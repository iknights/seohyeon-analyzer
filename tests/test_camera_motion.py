import numpy as np
import pytest

from seohyeon_analyzer.camera_motion import CameraMotion
from seohyeon_analyzer.person_detector import Detection
from seohyeon_analyzer.tracker import ByteTracker

W, H = 960, 540


def textured(seed=0):
  """특징점이 많은 배경. 여백을 넉넉히 두고 만들어 잘라 쓴다."""
  rng = np.random.default_rng(seed)
  image = np.full((H + 200, W + 200, 3), 90, np.uint8)
  for _ in range(250):
    x, y = rng.integers(0, W + 180), rng.integers(0, H + 180)
    size = int(rng.integers(8, 24))
    image[y:y + size, x:x + size] = rng.integers(0, 255, 3)
  return image


def view(background, dx, dy):
  """카메라가 (dx, dy)만큼 움직였을 때 보이는 화면."""
  return background[100 + dy:100 + dy + H, 100 + dx:100 + dx + W]


def test_first_frame_has_no_motion():
  assert CameraMotion().update(view(textured(), 0, 0)) is None


def test_estimates_pan():
  background = textured()
  camera = CameraMotion()
  camera.update(view(background, 0, 0))
  # 카메라가 오른쪽 아래로 가면 배경은 화면에서 왼쪽 위로 간다.
  matrix = camera.update(view(background, 30, 12))
  assert matrix[:, 2] == pytest.approx([-30, -12], abs=1.5)
  assert matrix[:, :2] == pytest.approx(np.eye(2), abs=0.02)


def test_still_camera():
  background = textured()
  camera = CameraMotion()
  camera.update(view(background, 0, 0))
  matrix = camera.update(view(background, 0, 0))
  assert matrix == pytest.approx(np.eye(2, 3), abs=0.05)


def test_reset_forgets_previous_frame():
  background = textured()
  camera = CameraMotion()
  camera.update(view(background, 0, 0))
  camera.reset()
  assert camera.update(view(background, 30, 0)) is None


def test_no_motion_without_features():
  flat = np.full((H, W, 3), 200, np.uint8)
  camera = CameraMotion()
  camera.update(flat)
  assert camera.update(flat) is None


def test_ignores_points_inside_person_boxes():
  background = textured()
  first = view(background, 0, 0).copy()
  second = view(background, 20, 0).copy()
  # 화면 한가운데의 큰 사람이 배경과 반대로 움직인다.
  patch = textured(seed=5)[:300, :300]
  first[100:400, 300:600] = patch
  second[100:400, 340:640] = patch
  camera = CameraMotion()
  camera.update(first, [(300, 100, 600, 400)])
  matrix = camera.update(second, [(340, 100, 640, 400)])
  assert matrix[:, 2] == pytest.approx([-20, 0], abs=1.5)


def test_tracker_follows_camera_motion():
  def person(x):
    return Detection(x, 100, x + 40, 200, 0.9)

  shift = np.array([[1.0, 0.0, 150.0], [0.0, 1.0, 0.0]])
  # 보정이 없으면 한 번에 150픽셀 옮겨진 사람을 놓친다.
  plain = ByteTracker()
  plain.update([person(100)])
  plain.update([person(100)])
  assert [i for i, _ in plain.update([person(250)])] == [2]
  # 카메라 움직임을 알려 주면 같은 사람으로 잇는다.
  tracker = ByteTracker()
  tracker.update([person(100)])
  tracker.update([person(100)])
  assert [i for i, _ in tracker.update([person(250)], shift)] == [1]
