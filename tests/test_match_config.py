import copy
from pathlib import Path

import pytest

from seohyeon_analyzer.geometry import Rect
from seohyeon_analyzer.match_config import (
  ConfigError,
  load_match_config,
  parse_match_config,
)

ROOT = Path(__file__).resolve().parent.parent

VALID = {
  "match_id": "game-1",
  "video": {
    "path": "game1.mp4",
    "youtube_id": "c24OipW5j-M",
    "youtube_offset_sec": -30,
  },
  "video_area": {"x": 0, "y": 140, "w": 1920, "h": 800},
  "teams": {
    "our": {
      "name": "레드라이언",
      "colors": [[200, 30, 40]],
      "roster": [{"number": 72, "name": "가"}, {"number": 9}],
    },
    "opponent": {"name": "화이트샤크스"},
  },
}


def changed(path, value):
  """VALID에서 path 위치의 값만 바꾼 사본. value가 KeyError면 지운다."""
  data = copy.deepcopy(VALID)
  node = data
  for key in path[:-1]:
    node = node[key]
  if value is KeyError:
    del node[path[-1]]
  else:
    node[path[-1]] = value
  return data


def test_parses_valid_config():
  config = parse_match_config(VALID, base_dir="/videos")
  assert config.match_id == "game-1"
  assert config.video_path == Path("/videos/game1.mp4")
  assert config.video_area == Rect(0, 140, 1920, 800)
  assert config.scoreboard_area is None
  our = config.team("our")
  assert our.name == "레드라이언"
  assert our.colors == ((200, 30, 40),)
  assert our.numbers() == {72, 9}
  assert our.player(72).name == "가"
  assert our.player(10) is None
  # 로스터와 색은 나중에 채워도 된다.
  assert config.team("opponent").numbers() == frozenset()


def test_youtube_time_conversion():
  config = parse_match_config(VALID)
  # 원본 파일이 YouTube보다 30초 먼저 시작한 경우
  assert config.to_youtube_time(100.0) == pytest.approx(70.0)


def test_absolute_video_path_is_kept():
  data = changed(("video", "path"), "/abs/game.mp4")
  assert parse_match_config(data, "/x").video_path == Path("/abs/game.mp4")


@pytest.mark.parametrize(
  "path, value",
  [
    (("match_id",), KeyError),
    (("match_id",), " "),
    (("video",), KeyError),
    (("video", "path"), KeyError),
    (("video", "youtube_id"), "https://youtu.be/c24OipW5j-M"),
    (("video", "youtube_offset_sec"), "30초"),
    (("video_area",), {"x": 0, "y": 0, "w": 0, "h": 10}),
    (("video_area",), {"x": 0, "y": 0, "w": 10}),
    (("video_area",), {"x": -1, "y": 0, "w": 10, "h": 10}),
    (("teams",), KeyError),
    (("teams", "opponent"), KeyError),
    (("teams", "our", "name"), ""),
    (("teams", "our", "colors"), [[300, 0, 0]]),
    (("teams", "our", "colors"), [[1, 2]]),
    (("teams", "our", "roster"), [{"number": 100}]),
    (("teams", "our", "roster"), [{"number": "17"}]),
    (("teams", "our", "roster"), [{"name": "번호 없음"}]),
    (("teams", "our", "roster"), [{"number": 7}, {"number": 7}]),
  ],
)
def test_rejects_invalid_config(path, value):
  with pytest.raises(ConfigError):
    parse_match_config(changed(path, value))


def test_same_number_on_both_teams_is_allowed():
  data = changed(("teams", "opponent", "roster"), [{"number": 72}])
  config = parse_match_config(data)
  assert 72 in config.team("our").numbers()
  assert 72 in config.team("opponent").numbers()


def test_loads_example_file():
  config = load_match_config(ROOT / "configs" / "example_match.yaml")
  assert config.youtube_id == "c24OipW5j-M"
  assert config.video_path.parent == ROOT / "configs" / ".." / "data"
  assert config.team("our").colors == ((200, 30, 40),)
  assert config.team("our").roster == ()
  assert config.video_area is None
  assert config.scoreboard_area == Rect(35, 12, 575, 155)


def test_load_reports_broken_yaml(tmp_path):
  bad = tmp_path / "bad.yaml"
  bad.write_text("match_id: [", encoding="utf-8")
  with pytest.raises(ConfigError):
    load_match_config(bad)
