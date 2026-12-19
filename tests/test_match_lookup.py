import json

import pytest
import yaml

from seohyeon_analyzer.__main__ import main
from seohyeon_analyzer.geometry import Rect
from seohyeon_analyzer.match_config import load_match_config
from seohyeon_analyzer.match_lookup import (
  MatchLookupError,
  SourceVideoMissing,
  create_match_config,
  describe_match,
  find_match_config,
  open_match_source,
  write_preview,
)
from seohyeon_analyzer.youtube_link import YoutubeLinkError

from conftest import BAR, FPS, HEIGHT, WIDTH

ID_A = "c24OipW5j-M"
ID_B = "gpQ2iJriMJM"


def write_config(folder, name, youtube_id, video="missing.mp4", **extra):
  data = {
    "match_id": name,
    "video": {"path": str(video), "youtube_offset_sec": -30},
    "teams": {"our": {"name": "가"}, "opponent": {"name": "나"}},
  }
  if youtube_id is not None:
    data["video"]["youtube_id"] = youtube_id
  data.update(extra)
  path = folder / f"{name}.yaml"
  path.write_text(yaml.safe_dump(data, allow_unicode=True), "utf-8")
  return path


@pytest.fixture
def configs(tmp_path, video_path):
  write_config(tmp_path, "game-a", ID_A, video_path)
  write_config(tmp_path, "game-b", ID_B)
  write_config(tmp_path, "no-youtube", None)
  return tmp_path


@pytest.mark.parametrize(
  "link", [ID_A, f"https://youtu.be/{ID_A}?t=10", f"youtube.com/live/{ID_A}"]
)
def test_finds_match_by_link(configs, link):
  assert find_match_config(link, configs).match_id == "game-a"


def test_finds_yml_extension(configs):
  (configs / "game-b.yaml").rename(configs / "game-b.yml")
  assert find_match_config(ID_B, configs).match_id == "game-b"


def test_unknown_video_is_an_error(configs):
  with pytest.raises(MatchLookupError, match="aaaaaaaaaaa"):
    find_match_config("https://youtu.be/aaaaaaaaaaa", configs)


def test_bad_link_is_an_error(configs):
  with pytest.raises(YoutubeLinkError):
    find_match_config("https://example.com/video", configs)


def test_duplicate_video_id_is_an_error(configs):
  write_config(configs, "game-a-copy", ID_A)
  with pytest.raises(MatchLookupError, match="game-a-copy.yaml"):
    find_match_config(ID_A, configs)


def test_missing_configs_dir_is_an_error(tmp_path):
  with pytest.raises(MatchLookupError):
    find_match_config(ID_A, tmp_path / "none")


def test_broken_config_does_not_block_other_matches(configs):
  (configs / "broken.yaml").write_text("match_id: [", "utf-8")
  assert find_match_config(ID_A, configs).match_id == "game-a"
  # 찾지 못했을 때는 읽지 못한 설정을 알려 준다.
  with pytest.raises(MatchLookupError, match="broken.yaml"):
    find_match_config("aaaaaaaaaaa", configs)


def test_opens_source_video(configs):
  config = find_match_config(ID_A, configs)
  source = open_match_source(config, sample_fps=10, end_sec=1.0)
  assert source.frame_size == (WIDTH, HEIGHT)
  assert len(list(source.frames())) == 10


def test_source_uses_video_area_from_config(tmp_path, video_path):
  area = {"x": 0, "y": BAR, "w": WIDTH, "h": HEIGHT - 2 * BAR}
  write_config(tmp_path, "game-a", ID_A, video_path, video_area=area)
  config = find_match_config(ID_A, tmp_path)
  assert open_match_source(config).frame_size == (WIDTH, HEIGHT - 2 * BAR)
  # 직접 준 값이 설정보다 먼저다.
  whole = open_match_source(config, video_area=None)
  assert whole.frame_size == (WIDTH, HEIGHT)
  assert config.video_area == Rect(**area)


def test_missing_source_video_is_an_error(configs):
  config = find_match_config(ID_B, configs)
  with pytest.raises(SourceVideoMissing, match="game-b"):
    open_match_source(config)


def test_youtube_url_at(configs):
  config = find_match_config(ID_A, configs)
  base = f"https://www.youtube.com/watch?v={ID_A}"
  assert config.youtube_url_at() == base
  # 원본 파일이 30초 먼저 시작한다: 파일 100초 = YouTube 70초
  assert config.youtube_url_at(100.0) == base + "&t=70s"
  # YouTube 영상이 시작하기 전 장면은 주소가 없다.
  assert config.youtube_url_at(10.0) is None


def test_youtube_url_without_id(tmp_path):
  path = write_config(tmp_path, "no-youtube", None)
  assert load_match_config(path).youtube_url_at(5.0) is None


def test_describe_match(configs):
  summary = describe_match(find_match_config(ID_A, configs))
  assert summary["video_found"] is True
  assert summary["video"]["fps"] == pytest.approx(FPS)
  assert summary["video"]["duration_sec"] == pytest.approx(2.0)
  assert summary["teams"]["our"] == {"name": "가", "roster_size": 0}
  json.dumps(summary)

  summary = describe_match(find_match_config(ID_B, configs))
  assert summary["video_found"] is False
  assert "video" not in summary


def test_cli_writes_summary(configs, tmp_path, capsys):
  out = tmp_path / "out" / "summary.json"
  code = main([ID_A, "--configs", str(configs), "--out", str(out)])
  # 영상 파일이 이미 있으므로 내려받지 않는다.
  assert code == 0
  assert json.loads(out.read_text("utf-8"))["match_id"] == "game-a"

  assert main([f"https://youtu.be/{ID_A}", "--configs", str(configs)]) == 0
  assert json.loads(capsys.readouterr().out)["match_id"] == "game-a"


def test_cli_exit_codes(configs, capsys):
  base = ["--configs", str(configs), "--no-download"]
  assert main([ID_B] + base) == 1
  assert main(["aaaaaaaaaaa"] + base) == 2
  assert not (configs / "aaaaaaaaaaa.yaml").exists()
  assert main(["not a link"] + base) == 2
  assert main([ID_A, "--configs", str(configs / "none")]) == 2
  assert "오류" in capsys.readouterr().err


def test_creates_match_config(tmp_path):
  path = create_match_config(f"https://youtu.be/{ID_A}", tmp_path / "c")
  assert path.name == f"{ID_A}.yaml"
  config = find_match_config(ID_A, tmp_path / "c")
  assert config.match_id == ID_A
  assert config.youtube_offset_sec == 0
  assert config.video_path == tmp_path / "c" / "../data" / f"{ID_A}.mp4"
  # 채워 둔 설정을 덮어쓰지 않는다.
  with pytest.raises(FileExistsError):
    create_match_config(ID_A, tmp_path / "c")


def test_created_config_keeps_id_that_looks_like_a_number(tmp_path):
  # 따옴표가 없으면 YAML이 숫자로 읽는 영상 ID
  create_match_config("12345678901", tmp_path)
  assert find_match_config("12345678901", tmp_path).match_id == "12345678901"


def test_write_preview(configs, tmp_path):
  config = find_match_config(ID_A, configs)
  preview = write_preview(config, tmp_path / "한글 폴더", count=4)
  assert [f["time_sec"] for f in preview["frames"]] == pytest.approx(
    [0.25, 0.75, 1.25, 1.75], abs=1 / FPS
  )
  for item in preview["frames"]:
    assert (tmp_path / "한글 폴더" / item["file"]).stat().st_size > 0
  # 파일이 30초 먼저 시작하므로 이 장면들은 YouTube 영상에 없다.
  assert preview["frames"][0]["youtube_url"] is None
  assert preview["detected_video_area"] == {
    "x": 0, "y": BAR, "w": WIDTH, "h": HEIGHT - 2 * BAR,
  }
