from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
FPS = 30
WIDTH, HEIGHT = 320, 240
BAR = 40  # 위아래 검은 띠 높이


def level_of(index):
  """프레임 번호를 밝기로 바꾼다. 테스트가 프레임을 식별하는 데 쓴다."""
  return 40 + index * 3


def make_rink(width, height, ice_top=None):
  """링크 모양의 화면. 위는 어두운 벽, 그 아래 노란 띠, 아래는 빙판."""
  ice_top = height * 10 // 27 if ice_top is None else ice_top
  image = np.full((height, width, 3), 60, np.uint8)
  image[ice_top - 8:ice_top] = (0, 200, 230)
  image[ice_top:] = (235, 230, 225)
  return image


@pytest.fixture(scope="session")
def video_path(tmp_path_factory):
  """60프레임(2초)짜리 영상. 위아래에 검은 띠가 있고,
  영상 영역의 밝기가 프레임 번호에 따라 달라진다."""
  path = tmp_path_factory.mktemp("video") / "sample.avi"
  writer = cv2.VideoWriter(
    str(path), cv2.VideoWriter_fourcc(*"MJPG"), FPS, (WIDTH, HEIGHT)
  )
  assert writer.isOpened()
  for i in range(60):
    image = np.zeros((HEIGHT, WIDTH, 3), np.uint8)
    image[BAR:HEIGHT - BAR] = level_of(i)
    writer.write(image)
  writer.release()
  return path


@pytest.fixture(autouse=True)
def no_real_download(monkeypatch):
  """테스트가 실수로 YouTube에 접속하지 않게 막는다."""
  from seohyeon_analyzer import youtube_download

  def blocked(video_id, target, max_height):
    raise AssertionError("테스트에서 실제 내려받기를 시도했다")

  monkeypatch.setattr(youtube_download, "_download_with_ytdlp", blocked)
