import json
import shutil

import pytest

from seohyeon_analyzer import youtube_download
from seohyeon_analyzer.__main__ import main
from seohyeon_analyzer.match_lookup import (
  create_match_config,
  find_match_config,
)
from seohyeon_analyzer.youtube_download import (
  DownloadError,
  download_source_video,
  find_js_runtimes,
  format_selector,
)

from conftest import FPS

ID = "c24OipW5j-M"


@pytest.fixture
def fake_download(video_path):
  """실제 내려받기 대신 테스트 영상을 복사한다. 호출 기록을 남긴다."""
  calls = []

  def download(video_id, target, max_height):
    calls.append((video_id, target, max_height))
    shutil.copyfile(video_path, target)
    return {"title": "테스트 경기", "height": 240}

  download.calls = calls
  return download


@pytest.fixture
def config(tmp_path):
  create_match_config(ID, tmp_path / "configs", data_dir="../data")
  return find_match_config(ID, tmp_path / "configs")


def test_format_selector_prefers_h264_within_height():
  selector = format_selector(720)
  first, *_, last = selector.split("/")
  assert first == "bv[vcodec^=avc1][protocol=https][height<=720]"
  assert last == "b[height<=720]"
  with pytest.raises(ValueError):
    format_selector(0)


def test_finds_installed_js_runtimes():
  installed = {"node": "/usr/bin/node"}
  assert find_js_runtimes(installed.get) == {
    "node": {"path": "/usr/bin/node"}
  }
  assert find_js_runtimes(lambda name: None) == {}


def test_downloads_to_config_path(config, fake_download):
  info = download_source_video(config, 720, downloader=fake_download)
  assert info["title"] == "테스트 경기"
  assert config.video_path.is_file()
  assert fake_download.calls == [(ID, config.video_path, 720)]


def test_skips_existing_file(config, fake_download):
  download_source_video(config, downloader=fake_download)
  assert download_source_video(config, downloader=fake_download) is None
  assert len(fake_download.calls) == 1
  # overwrite를 주면 다시 받는다.
  download_source_video(config, overwrite=True, downloader=fake_download)
  assert len(fake_download.calls) == 2


def test_requires_youtube_id(config, fake_download):
  from dataclasses import replace

  with pytest.raises(DownloadError, match="youtube_id"):
    download_source_video(
      replace(config, youtube_id=None), downloader=fake_download
    )


def test_rejects_nonzero_offset(config, fake_download):
  from dataclasses import replace

  with pytest.raises(DownloadError, match="youtube_offset_sec"):
    download_source_video(
      replace(config, youtube_offset_sec=-30.0), downloader=fake_download
    )
  assert fake_download.calls == []


def test_reports_missing_file_after_download(config):
  with pytest.raises(DownloadError):
    download_source_video(config, downloader=lambda *a: {})


def test_cli_creates_config_and_downloads(
  tmp_path, fake_download, monkeypatch, capsys
):
  monkeypatch.setattr(
    youtube_download, "_download_with_ytdlp", fake_download
  )
  configs = tmp_path / "configs"
  configs.mkdir()
  preview = tmp_path / "preview"
  args = [f"https://youtu.be/{ID}", "--configs", str(configs)]

  assert main(args + ["--preview", str(preview), "--preview-count", "2"]) == 0
  summary = json.loads(capsys.readouterr().out)
  assert (configs / f"{ID}.yaml").is_file()
  assert summary["downloaded"]["title"] == "테스트 경기"
  assert summary["video"]["fps"] == pytest.approx(FPS)
  assert len(list(preview.glob("*.jpg"))) == 2
  # 받은 파일은 YouTube 영상 그대로라 장면마다 재생 주소가 있다.
  assert summary["preview"]["frames"][0]["youtube_url"].endswith("&t=0s")

  # 두 번째 실행은 설정도 영상도 다시 만들지 않는다.
  assert main(args) == 0
  assert "downloaded" not in json.loads(capsys.readouterr().out)
  assert len(fake_download.calls) == 1


def test_cli_reports_download_failure(tmp_path, monkeypatch, capsys):
  def failing(video_id, target, max_height):
    raise DownloadError("접속할 수 없다")

  monkeypatch.setattr(youtube_download, "_download_with_ytdlp", failing)
  configs = tmp_path / "configs"
  configs.mkdir()
  assert main([ID, "--configs", str(configs)]) == 3
  assert "접속할 수 없다" in capsys.readouterr().err
