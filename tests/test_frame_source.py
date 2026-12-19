import pytest

from seohyeon_analyzer.frame_source import VideoFileSource
from seohyeon_analyzer.geometry import Rect
from seohyeon_analyzer.video_area import detect_video_area

from conftest import BAR, FPS, HEIGHT, WIDTH, level_of

AREA = Rect(0, BAR, WIDTH, HEIGHT - 2 * BAR)


def content_level(frame):
  return float(frame.image[BAR + 10:HEIGHT - BAR - 10].mean())


def test_reads_every_frame_in_order(video_path):
  source = VideoFileSource(video_path)
  frames = list(source.frames())
  assert source.fps == pytest.approx(FPS)
  assert source.frame_size == (WIDTH, HEIGHT)
  assert [f.index for f in frames] == list(range(60))
  assert frames[30].time_sec == pytest.approx(1.0)
  # 번호와 실제 내용이 맞는지 밝기로 확인한다.
  for f in frames:
    assert content_level(f) == pytest.approx(level_of(f.index), abs=2)


def test_sampling_picks_evenly_spaced_frames(video_path):
  source = VideoFileSource(video_path, sample_fps=5)
  frames = list(source.frames())
  assert [f.index for f in frames] == list(range(0, 60, 6))
  for f in frames:
    assert content_level(f) == pytest.approx(level_of(f.index), abs=2)


def test_sampling_rate_that_does_not_divide_fps(video_path):
  frames = list(VideoFileSource(video_path, sample_fps=4).frames())
  # 2초 구간에서 4fps면 8장이고, 간격은 7~8프레임이다.
  assert len(frames) == 8
  gaps = [b.index - a.index for a, b in zip(frames, frames[1:])]
  assert set(gaps) <= {7, 8}


def test_time_range(video_path):
  source = VideoFileSource(video_path, start_sec=0.5, end_sec=1.0)
  frames = list(source.frames())
  assert [f.index for f in frames] == list(range(15, 30))
  assert content_level(frames[0]) == pytest.approx(level_of(15), abs=2)


def test_video_area_crops_black_bars(video_path):
  source = VideoFileSource(video_path, sample_fps=1, video_area=AREA)
  assert source.frame_size == (WIDTH, HEIGHT - 2 * BAR)
  frame = next(source.frames())
  assert frame.image.shape == (HEIGHT - 2 * BAR, WIDTH, 3)
  assert frame.image.min() > 20  # 검은 띠가 남지 않았다


def test_frames_can_be_iterated_twice(video_path):
  source = VideoFileSource(video_path, sample_fps=2)
  first = [f.index for f in source.frames()]
  second = [f.index for f in source.frames()]
  assert first == second and len(first) == 4


def test_rejects_bad_arguments(video_path, tmp_path):
  with pytest.raises(FileNotFoundError):
    VideoFileSource(tmp_path / "none.mp4")
  with pytest.raises(ValueError):
    VideoFileSource(video_path, sample_fps=0)
  with pytest.raises(ValueError):
    VideoFileSource(video_path, start_sec=1.0, end_sec=1.0)
  with pytest.raises(ValueError):
    VideoFileSource(video_path, video_area=Rect(0, 0, WIDTH + 1, 10))
  not_video = tmp_path / "text.mp4"
  not_video.write_text("영상이 아님")
  with pytest.raises(ValueError):
    VideoFileSource(not_video)


def test_detect_video_area_finds_letterbox(video_path):
  images = [f.image for f in VideoFileSource(video_path, sample_fps=2)
            .frames()]
  area = detect_video_area(images)
  assert area.x == 0 and area.w == WIDTH
  assert area.y == pytest.approx(BAR, abs=2)
  assert area.h == pytest.approx(HEIGHT - 2 * BAR, abs=4)


def test_detect_video_area_all_black():
  import numpy as np
  assert detect_video_area([np.zeros((10, 10, 3), np.uint8)]) is None
  assert detect_video_area([]) is None
