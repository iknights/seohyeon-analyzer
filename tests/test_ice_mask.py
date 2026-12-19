import numpy as np
import pytest

from seohyeon_analyzer.geometry import Rect
from seohyeon_analyzer.ice_mask import (
  OFF_ICE,
  ON_ICE,
  UNKNOWN,
  IceSettings,
  classify_on_ice,
  find_ice,
)
from seohyeon_analyzer.person_detector import Detection

from conftest import make_rink

W, H = 960, 540
ICE_TOP = 200  # make_rink의 빙판 위쪽 끝


def person(x, foot_y, height=100):
  return Detection(x - 20, foot_y - height, x + 20, foot_y, 0.9)


def test_finds_ice_area():
  ice = find_ice(make_rink(W, H))
  # 빙판은 화면 아래 (H - ICE_TOP) / H 이다.
  assert ice.ratio == pytest.approx((H - ICE_TOP) / H, abs=0.03)
  assert ice.coverage(100, 300, 200, 400) == pytest.approx(1.0)
  assert ice.coverage(100, 20, 200, 120) == pytest.approx(0.0)
  assert ice.coverage(W + 10, 0, W + 50, 50) is None


def test_fills_holes_left_by_people():
  image = make_rink(W, H)
  image[300:400, 400:440] = (30, 30, 160)  # 빙판 위의 빨간 옷
  ice = find_ice(image)
  assert ice.coverage(400, 300, 440, 400) == pytest.approx(1.0)


def test_ignores_small_bright_areas():
  image = make_rink(W, H)
  image[20:60, 100:300] = 240  # 벽의 흰 현수막
  ice = find_ice(image)
  assert ice.coverage(100, 20, 300, 60) == pytest.approx(0.0)


def test_no_ice_in_dark_or_small_bright_image():
  dark = np.full((H, W, 3), 40, np.uint8)
  assert find_ice(dark).ratio == 0.0
  dark[10:40, 10:60] = 250  # 화면의 5%보다 작은 밝은 조각
  assert find_ice(dark).ratio == 0.0


def test_excludes_scoreboard():
  image = make_rink(W, H)
  # 화면 가장자리에 붙은 점수판은 빙판에서 빠진다.
  ice = find_ice(image, exclude=Rect(0, 440, 200, 100))
  assert ice.coverage(20, 460, 180, 530) < 0.2
  # 빙판 한가운데의 제외 영역은 구멍 채우기로 다시 채워진다.
  ice = find_ice(image, exclude=Rect(400, 300, 100, 60))
  assert ice.coverage(400, 300, 500, 360) == pytest.approx(1.0)


def test_mask_image_size():
  mask = find_ice(make_rink(W, H)).to_image(W, H)
  assert mask.shape == (H, W)
  assert mask[H - 10, W // 2] == 255 and mask[10, W // 2] == 0


def test_classifies_people():
  ice = find_ice(make_rink(W, H))
  # 빙판 한가운데
  assert classify_on_ice(person(480, 400), ice, H) == ON_ICE
  # 보드 바로 앞: 발 아래는 빙판이다.
  assert classify_on_ice(person(480, ICE_TOP + 4), ice, H) == ON_ICE
  # 관중석: 발 아래가 벽이다.
  assert classify_on_ice(person(480, 100, height=60), ice, H) == OFF_ICE
  # 발이 화면 아래로 잘렸다.
  assert classify_on_ice(person(480, H), ice, H) == UNKNOWN


def test_boundary_is_unknown():
  ice = find_ice(make_rink(W, H))
  # 발 아래 살펴보는 범위(25픽셀)의 일부만 빙판에 걸친다.
  d = person(480, ICE_TOP - 18)
  assert classify_on_ice(d, ice, H) == UNKNOWN


def test_thresholds_are_configurable():
  ice = find_ice(make_rink(W, H))
  d = person(480, ICE_TOP - 18)
  strict = IceSettings(on_ice_ratio=0.2, off_ice_ratio=0.1)
  assert classify_on_ice(d, ice, H, strict) == ON_ICE
