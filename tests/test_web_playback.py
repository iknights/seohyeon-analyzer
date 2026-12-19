"""재생용 사본: 만들기, 골라 보내기, 함께 지우기."""

import struct
import sys

import pytest

from seohyeon_analyzer.web import playback
from seohyeon_analyzer.web.playback import Converter
from test_edits import ID
from test_web import PASSWORD, call, login, site, store  # noqa: F401
from test_web_manage import get, post, upload_match
from test_web_uploads import video_bytes  # noqa: F401

COPY = b"copy of the video"


def fake(source, target):
  """ffmpeg 대신 정해진 내용을 사본으로 쓰는 명령."""
  code = "import sys; open(sys.argv[1], 'wb').write(b'%s')" % COPY.decode()
  return [sys.executable, "-c", code, str(target)]


def box(kind, body=b""):
  return struct.pack(">I4s", 8 + len(body), kind) + body


def test_is_fragmented(tmp_path):
  plain = tmp_path / "plain.mp4"
  plain.write_bytes(box(b"ftyp", b"isom") + box(b"moov", b"x" * 20)
                    + box(b"mdat", b"y" * 50))
  pieces = tmp_path / "pieces.mp4"
  pieces.write_bytes(box(b"ftyp", b"dash") + box(b"moov", b"x" * 20)
                     + box(b"sidx", b"z" * 12) + box(b"moof", b"m" * 8)
                     + box(b"mdat", b"y" * 50))
  assert not playback.is_fragmented(plain)
  assert playback.is_fragmented(pieces)
  # MP4가 아니거나 없는 파일은 조각 MP4로 보지 않는다.
  other = tmp_path / "other.bin"
  other.write_bytes(b"\0" * 5)
  assert not playback.is_fragmented(other)
  assert not playback.is_fragmented(tmp_path / "none.mp4")
  # 조각 MP4나 MP4가 아닌 파일은 브라우저가 그대로 열 원본이 아니다.
  assert not playback.plain_original(pieces)
  assert not playback.plain_original(tmp_path / "clip.avi")


def test_converter_makes_copy_and_server_chooses(site):
  base, store, _ = site
  root = store.path.parent
  cookie = login(base, "coach@test.local")
  original = call(base, f"/api/matches/{ID}/video", cookie=cookie)[2]
  assert get(base, f"/api/matches/{ID}", cookie)[1]["video"][
    "playback"
  ] in ("waiting", "off")
  converter = Converter(store, command=fake)
  assert converter.run_once() is True
  assert converter.run_once() is False  # 더 만들 것이 없다.
  assert playback.copy_path(root, ID).read_bytes() == COPY
  video = get(base, f"/api/matches/{ID}", cookie)[1]["video"]
  assert video["playback"] == "done"
  assert video["playback_bytes"] == len(COPY)
  assert get(base, f"/api/matches/{ID}/view", cookie)[1][
    "playback"
  ] == "done"

  def body(query):
    return call(base, f"/api/matches/{ID}/video{query}", cookie=cookie)[2]

  # 시험 영상은 브라우저가 열 수 없는 내용이라 자동이면 사본을 준다.
  assert body("") == COPY
  assert body("?q=play") == COPY
  assert body("?q=orig") == original
  # 원본을 브라우저가 열 만하면 큰 화면에는 원본, 작은 화면에는 사본.
  store.set_playback(ID, status="done", size=len(COPY), plain=True)
  assert body("?q=auto") == original
  assert body("?q=auto&small=1") == COPY
  assert body("?q=orig&small=1") == original
  # 사본 파일이 없어졌으면 원본을 준다.
  playback.remove_copy(root, ID)
  assert body("?q=play") == original


def test_converter_marks_failure_and_missing_video(site, tmp_path):
  base, store, _ = site
  bad = Converter(
    store, command=lambda s, t: [sys.executable, "-c", "raise SystemExit(3)"]
  )
  assert bad.run_once() is True
  assert store.playback(ID)["playback"] == "failed"
  assert bad.run_once() is False  # 실패한 것을 되풀이하지 않는다.
  assert not list(playback.copy_dir(store.path.parent).glob("*"))
  # ffmpeg가 없으면 아무것도 하지 않고 기다린다.
  store.set_playback(ID, status=None)
  none = Converter(store, command=lambda s, t: None)
  assert none.run_once() is False
  assert store.playback(ID)["playback"] is None
  # 서버가 꺼지면서 멈춘 것은 다음에 다시 만든다.
  store.set_playback(ID, status="running")
  store.reset_playback_running()
  assert store.playback_todo()["id"] == ID


def test_copy_is_deleted_with_video_and_match(site, video_bytes):
  base, store, _ = site
  root = store.path.parent
  cookie = login(base, "edit@test.local")
  first, first_video = upload_match(base, store, cookie, video_bytes)
  second, _ = upload_match(
    base, store, cookie, video_bytes + b"\0", "b.mp4"
  )
  store.set_playback(ID, status="failed")  # 등록된 경기는 건너뛴다.
  converter = Converter(store, command=fake)
  assert converter.run_once() and converter.run_once()
  assert not converter.run_once()
  copies = [playback.copy_path(root, m) for m in (first, second)]
  assert all(c.is_file() for c in copies)
  # 만드는 중에는 영상도 경기도 지울 수 없다.
  store.set_playback(first, status="running")
  status, answer = post(
    base, f"/api/matches/{first}/video/delete", {}, cookie
  )
  assert status == 400 and "사본" in answer["error"]
  status, answer = post(base, f"/api/matches/{first}/delete", {}, cookie)
  assert status == 400 and "사본" in answer["error"]
  assert first_video.exists()
  store.set_playback(first, status="done", size=len(COPY))
  # 영상만 지우면 사본도 지워지고 다시 만들지 않는다.
  assert post(
    base, f"/api/matches/{first}/video/delete", {}, cookie
  )[0] == 200
  assert not copies[0].exists() and not first_video.exists()
  assert converter.run_once() is False
  # 경기를 지우면 사본도 지워진다.
  assert post(base, f"/api/matches/{second}/delete", {}, cookie)[0] == 200
  assert not copies[1].exists()


@pytest.mark.skipif(
  playback.ffmpeg_path() is None, reason="ffmpeg가 없다"
)
def test_real_ffmpeg_makes_browser_friendly_copy(site, video_bytes):
  import cv2

  base, store, _ = site
  cookie = login(base, "edit@test.local")
  match_id, _ = upload_match(base, store, cookie, video_bytes)
  store.set_playback(ID, status="failed")
  assert Converter(store).run_once() is True
  row = store.playback(match_id)
  assert row["playback"] == "done" and row["playback_bytes"] > 0
  assert row["video_plain"] == 0  # 올린 것은 AVI(MJPG)다.
  copy = playback.copy_path(store.path.parent, match_id)
  assert playback.plain_original(copy)
  cap = cv2.VideoCapture(str(copy))
  assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == 30
  assert (cap.get(cv2.CAP_PROP_FRAME_WIDTH),
          cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) == (64, 48)
  cap.release()
