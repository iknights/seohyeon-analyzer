import json
import threading
import urllib.error
import urllib.request

import pytest

from seohyeon_analyzer.match_lookup import (
  create_match_config,
  find_match_config,
)
from seohyeon_analyzer.viewer import (
  BOX_DIR,
  ViewerError,
  box_chunks,
  build_viewer,
  default_result,
  main,
  make_server,
  parse_range,
  viewer_data,
)

ID = "c24OipW5j-M"

RESULT = {
  "match_id": ID,
  "youtube_id": ID,
  "youtube_offset_sec": 0.0,
  "range": {"start_sec": 600.0, "end_sec": 900.0, "sample_fps": 10.0},
  "frame_size": {"width": 1920, "height": 1080},
  "frame_offset": {"x": 0, "y": 0},
  "tracks": [
    {
      "track_id": 3, "start_sec": 600.0, "end_sec": 600.2,
      "on_ice": "on_ice", "on_ice_ratio": 1.0,
      "boxes": [
        {"time_sec": 600.0, "box": [10, 20, 50, 120], "score": 0.9,
         "on_ice": "on_ice"},
        {"time_sec": 600.2, "box": [14, 20, 54, 120], "score": 0.8,
         "on_ice": "on_ice"},
      ],
    },
  ],
}


@pytest.fixture
def workspace(tmp_path):
  """경기 설정, 가짜 영상 파일, M2 결과가 있는 작업 폴더."""
  video = tmp_path / "data" / f"{ID}.mp4"
  video.parent.mkdir(parents=True)
  video.write_bytes(bytes(range(256)) * 4)
  create_match_config(video, tmp_path / "configs")
  config = find_match_config(ID, tmp_path / "configs")
  result = tmp_path / "data" / "m2" / ID / "m2_result.json"
  result.parent.mkdir(parents=True)
  result.write_text(json.dumps(RESULT), "utf-8")
  return tmp_path, config, result


def test_viewer_data(workspace):
  tmp_path, config, result = workspace
  data = viewer_data(RESULT, config, result.parent)
  assert data["youtubeId"] == ID
  assert data["range"] == {"start": 600.0, "end": 900.0}
  assert data["video"] == {"width": 1920, "height": 1080}
  assert data["maxGap"] == 0.25
  assert data["videoFile"] == f"../../{ID}.mp4"
  assert data["tracks"] == [
    {
      "id": 3, "p": 1, "s": 600.0, "e": 600.2, "on": "on_ice",
      "ratio": 1.0,
    },
  ]
  assert (data["boxDir"], data["chunkSec"]) == (BOX_DIR, 60.0)
  # 사람으로 묶지 않은 결과는 Track 하나가 한 사람이다.
  assert data["grouped"] is False
  assert data["people"] == [
    {
      "id": 1, "label": "T3", "short": "T3", "team": None,
      "number": None, "status": None, "manual": False, "on": "on_ice",
      "tracks": [3],
      "segs": [[600.0, 600.2, None]],
    },
  ]


def test_box_chunks():
  assert box_chunks(RESULT) == {
    0: [[3, [[600.0, 10, 20, 50, 120], [600.2, 14, 20, 54, 120]]]],
  }


def test_box_chunks_overlap_at_boundary():
  """조각을 넘는 Track은 다음 조각의 첫 박스를 한 장 더 담는다."""
  def box(t):
    return {"time_sec": t, "box": [t, 0, t + 1, 2]}

  result = {
    "range": {"start_sec": 100.0},
    "tracks": [
      {"track_id": 1, "boxes": [box(109.9), box(110.0), box(110.1)]},
      {"track_id": 2, "boxes": [box(131.0)]},
    ],
  }
  chunks = box_chunks(result, chunk_sec=10.0)
  assert sorted(chunks) == [0, 1, 3]
  assert [b[0] for b in chunks[0][0][1]] == [109.9, 110.0]
  assert [b[0] for b in chunks[1][0][1]] == [110.0, 110.1]
  assert chunks[3] == [[2, [[131.0, 131.0, 0, 132.0, 2]]]]


def grouped_result():
  """M5 결과: Track 3과 5가 한 사람, Track 8은 묶이지 않았다."""
  def track(track_id, start, end, on_ice="on_ice"):
    return {
      "track_id": track_id, "start_sec": start, "end_sec": end,
      "on_ice": on_ice, "on_ice_ratio": 1.0,
      "boxes": [
        {"time_sec": start, "box": [10, 20, 50, 120], "score": 0.9,
         "on_ice": on_ice},
      ],
    }

  return {
    **RESULT,
    "tracks": [
      track(3, 600.0, 604.0), track(5, 610.0, 615.0),
      track(8, 620.0, 622.0, "off_ice"),
    ],
    "people": [
      {
        "person_id": 1, "label": "레드 72번", "team": "our",
        "number": 72, "status": "CONFIRMED_CANDIDATE",
        "tracks": [
          {"track_id": 3, "source": "read",
           "status": "CONFIRMED_CANDIDATE"},
          {"track_id": 5, "source": "propagated", "status": "CANDIDATE"},
        ],
        "segments": [
          {"start_sec": 600.0, "end_sec": 604.0,
           "status": "CONFIRMED_CANDIDATE", "track_ids": [3]},
          {"start_sec": 610.0, "end_sec": 615.0, "status": "CANDIDATE",
           "track_ids": [5]},
        ],
      },
    ],
  }


def test_viewer_data_with_people(workspace):
  _, config, result = workspace
  data = viewer_data(grouped_result(), config, result.parent)
  assert data["grouped"] is True
  assert [t["p"] for t in data["tracks"]] == [1, 1, 2]
  first, second = data["people"]
  assert first == {
    "id": 1, "label": "레드 72번", "short": "72번", "team": "our",
    "number": 72, "status": "CONFIRMED_CANDIDATE", "manual": False,
    "on": "on_ice", "tracks": [3, 5],
    "segs": [
      [600.0, 604.0, "CONFIRMED_CANDIDATE"], [610.0, 615.0, "CANDIDATE"],
    ],
  }
  assert (second["id"], second["label"], second["on"]) == (
    2, "T8", "off_ice",
  )


def test_default_result_prefers_grouped(tmp_path):
  m2 = tmp_path / "m2" / "game" / "m2_result.json"
  m5 = tmp_path / "m5" / "game" / "m5_result.json"
  assert default_result("game", tmp_path) == m2
  m5.parent.mkdir(parents=True)
  m5.write_text("{}", "utf-8")
  assert default_result("game", tmp_path) == m5


def test_range_end_defaults_to_last_track(workspace):
  _, config, result = workspace
  open_ended = {**RESULT, "range": {**RESULT["range"], "end_sec": None}}
  data = viewer_data(open_ended, config, result.parent)
  assert data["range"]["end"] == 600.2


def test_build_viewer(workspace):
  _, config, result = workspace
  html = build_viewer(result, config)
  assert html == result.with_name("viewer.html")
  text = html.read_text("utf-8")
  assert "/*DATA*/" not in text
  start = text.index("const DATA = ") + len("const DATA = ")
  data = json.loads(text[start:text.index(";\n", start)])
  assert data["tracks"][0]["id"] == 3
  assert "b" not in data["tracks"][0]
  chunk = result.parent / BOX_DIR / "0.js"
  assert chunk.read_text("utf-8") == (
    "viewerBoxes(0,[[3,[[600.0,10,20,50,120],[600.2,14,20,54,120]]]]);\n"
  )


def test_build_viewer_replaces_old_chunks(workspace):
  _, config, result = workspace
  box_dir = result.parent / BOX_DIR
  box_dir.mkdir()
  (box_dir / "7.js").write_text("old", "utf-8")
  (box_dir / "keep.txt").write_text("x", "utf-8")
  build_viewer(result, config)
  assert sorted(p.name for p in box_dir.iterdir()) == ["0.js", "keep.txt"]
  # write_boxes가 거짓이면 있는 조각 파일을 건드리지 않는다.
  (box_dir / "0.js").write_text("mine", "utf-8")
  build_viewer(result, config, write_boxes=False)
  assert (box_dir / "0.js").read_text("utf-8") == "mine"


def test_build_viewer_escapes_script_end(workspace):
  _, config, result = workspace
  from dataclasses import replace

  html = build_viewer(result, replace(config, match_id="a</script>b"))
  assert "a</script>b" not in html.read_text("utf-8")


def test_build_viewer_needs_result(workspace):
  tmp_path, config, _ = workspace
  with pytest.raises(ViewerError, match="분석 결과가 없다"):
    build_viewer(tmp_path / "none.json", config)


@pytest.mark.parametrize(
  "header, expected",
  [
    (None, None),
    ("bytes=0-99", (0, 99)),
    ("bytes=100-", (100, 999)),
    ("bytes=900-5000", (900, 999)),
    ("bytes=-200", (800, 999)),
    ("bytes=-5000", (0, 999)),
  ],
)
def test_parse_range(header, expected):
  assert parse_range(header, 1000) == expected


@pytest.mark.parametrize(
  "header",
  ["bytes=1000-", "bytes=50-10", "items=0-1", "bytes=0-1,5-9",
   "bytes=a-b", "bytes=-0"],
)
def test_parse_range_rejects(header):
  with pytest.raises(ValueError):
    parse_range(header, 1000)


@pytest.fixture
def server(workspace):
  _, config, result = workspace
  html = build_viewer(result, config)
  httpd = make_server(html, config.video_path)
  thread = threading.Thread(target=httpd.serve_forever, daemon=True)
  thread.start()
  yield f"http://127.0.0.1:{httpd.server_address[1]}"
  httpd.shutdown()
  httpd.server_close()


def fetch(url, headers=None):
  request = urllib.request.Request(url, headers=headers or {})
  with urllib.request.urlopen(request) as response:
    return response.status, dict(response.headers), response.read()


def test_server_serves_page_and_video(server):
  status, headers, body = fetch(server + "/")
  assert status == 200 and "text/html" in headers["Content-Type"]
  assert "사람별 재생".encode() in body

  status, headers, body = fetch(server + "/video")
  assert status == 200 and len(body) == 1024
  assert headers["Accept-Ranges"] == "bytes"

  status, headers, body = fetch(server + f"/{BOX_DIR}/0.js")
  assert status == 200 and "javascript" in headers["Content-Type"]
  assert body.startswith(b"viewerBoxes(0,")


def test_server_range_requests(server):
  status, headers, body = fetch(
    server + "/video", {"Range": "bytes=256-259"}
  )
  assert status == 206 and body == bytes([0, 1, 2, 3])
  assert headers["Content-Range"] == "bytes 256-259/1024"

  with pytest.raises(urllib.error.HTTPError) as error:
    fetch(server + "/video", {"Range": "bytes=5000-"})
  assert error.value.code == 416


def test_server_serves_nothing_else(server):
  for path in (
    "/m2_result.json", "/../configs", "/video/x",
    f"/{BOX_DIR}/9.js", f"/{BOX_DIR}/../viewer.html", f"/{BOX_DIR}/a.js",
  ):
    with pytest.raises(urllib.error.HTTPError) as error:
      fetch(server + path)
    assert error.value.code == 404


def test_cli_builds_without_serving(workspace, capsys):
  tmp_path, _, result = workspace
  code = main([
    ID, "--configs", str(tmp_path / "configs"), "--result", str(result),
    "--no-serve",
  ])
  assert code == 0 and result.with_name("viewer.html").is_file()
  assert main([
    ID, "--configs", str(tmp_path / "configs"),
    "--result", str(tmp_path / "none.json"), "--no-serve",
  ]) == 2
  assert "분석 결과가 없다" in capsys.readouterr().err
