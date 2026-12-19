import csv
import io
import json

import yaml

from seohyeon_analyzer.match_config import load_match_config
from seohyeon_analyzer.web.players import (
  clock,
  player_table,
  segments_csv,
  summary_csv,
)
from test_edits import ID
from test_web import call, login, site, store  # noqa: F401 (fixture)

VIEW = {
  "grouped": True,
  "teams": [
    ["our", "레드"], ["opponent", "화이트"], ["other", "그 외"],
    ["unknown", "팀 미상"],
  ],
  "people": [
    {"id": 1, "team": "our", "number": 72, "status": "CONFIRMED",
     "manual": True, "on": "on_ice",
     "segs": [[10.0, 25.5, "CONFIRMED"], [100.0, 130.0, "CONFIRMED"]]},
    {"id": 2, "team": "opponent", "number": 9,
     "status": "CONFIRMED_CANDIDATE", "manual": False, "on": "on_ice",
     "segs": [[5.0, 9.0, "CONFIRMED_CANDIDATE"]]},
    {"id": 3, "team": "unknown", "number": 17, "status": "CANDIDATE",
     "manual": False, "on": "on_ice", "segs": [[40.0, 42.0, "CANDIDATE"]]},
    {"id": 4, "team": "our", "number": None, "status": "UNKNOWN",
     "manual": False, "on": "on_ice", "segs": [[0.0, 30.0, "UNKNOWN"]]},
    {"id": 5, "team": "opponent", "number": None, "status": "UNKNOWN",
     "manual": False, "on": "on_ice", "segs": [[50.0, 60.5, "UNKNOWN"]]},
    # 사람으로 묶이지 않은 Track(빙판 밖)은 세지 않는다.
    {"id": 6, "team": None, "number": None, "status": None,
     "manual": False, "on": "off_ice", "segs": [[0.0, 99.0, None]]},
  ],
}


def config_with_roster(tmp_path):
  path = tmp_path / "match.yaml"
  path.write_text(yaml.safe_dump({
    "match_id": "match", "video": {"path": "none.mp4"},
    "teams": {
      "our": {"name": "레드", "roster": [
        {"number": 72, "name": "김선수"}, {"number": 30, "name": "=이골리"},
      ]},
      "opponent": {"name": "화이트"},
    },
  }, allow_unicode=True), "utf-8")
  return load_match_config(path)


def rows(data: bytes):
  text = data.decode("utf-8")
  assert text.startswith("﻿")  # 엑셀용 표시
  return list(csv.reader(io.StringIO(text[1:])))


def test_player_table(tmp_path):
  table = player_table(VIEW, config_with_roster(tmp_path))
  players = table["players"]
  assert [(p["team"], p["number"]) for p in players] == [
    ("our", 72), ("opponent", 9), ("unknown", 17), ("our", 30),
  ]
  first = players[0]
  assert first["name"] == "김선수" and first["team_name"] == "레드"
  assert (first["seconds"], first["segments"]) == (45.5, 2)
  assert (first["first"], first["last"]) == (10.0, 130.0)
  assert first["status"] == "CONFIRMED" and first["manual"] is True
  # 로스터에 있는데 못 찾은 선수
  missing = players[-1]
  assert missing["status"] == "MISSING" and missing["seconds"] == 0.0
  assert missing["first"] is None and missing["segs"] == []
  # 번호를 못 읽은 사람은 따로 합계만 낸다.
  assert table["unknown"] == {"people": 2, "seconds": 40.5}
  assert table["teams"] == [
    ["our", "레드"], ["opponent", "화이트"], ["unknown", "팀 미상"],
  ]


def test_csv_exports(tmp_path):
  table = player_table(VIEW, config_with_roster(tmp_path))
  summary = rows(summary_csv(table))
  assert summary[0][:4] == ["팀", "번호", "이름", "나온 시간(초)"]
  assert summary[1] == [
    "레드", "72", "김선수", "45.5", "0:46", "2", "0:10", "2:10", "확정",
  ]
  # 수식으로 읽힐 수 있는 이름은 글자로 바꾼다.
  assert summary[4][2] == "'=이골리" and summary[4][8] == "없음"
  assert summary[6][:2] == ["번호를 못 읽은 사람", "2"]
  assert "출전 시간이 아니다" in summary[7][0]
  segments = rows(segments_csv(table))
  assert len(segments) == 1 + 4
  assert segments[2] == [
    "레드", "72", "김선수", "10.0", "25.5", "0:10", "0:25", "15.5", "확정",
  ]
  assert clock(3725) == "1:02:05" and clock(None) == ""


def test_players_api_and_exports(site):
  base, store, _ = site
  # 보기 권한으로도 보고 내보낼 수 있다.
  cookie = login(base, "view@test.local")
  status, _, body = call(base, f"/api/matches/{ID}/players", cookie=cookie)
  table = json.loads(body)
  assert status == 200 and table["title"] == "레드 vs 화이트"
  assert [(p["team"], p["number"]) for p in table["players"]] == [
    ("our", 72),
  ]
  assert "segs" not in table["players"][0]
  assert table["unknown"]["people"] == 2
  assert table["range"] == {"start": 0.0, "end": 60.0}
  status, headers, body = call(
    base, f"/api/matches/{ID}/export/players.csv", cookie=cookie
  )
  assert status == 200 and "attachment" in headers["Content-Disposition"]
  # 팀 이름은 지금 경기 설정의 것이다(시험 설정의 기본 이름).
  assert rows(body)[1][:2] == ["우리 팀", "72"]
  status, _, body = call(
    base, f"/api/matches/{ID}/export/segments.csv", cookie=cookie
  )
  assert status == 200 and len(rows(body)) == 2
  # 직접 지정한 것이 표와 결과 파일에 반영된다.
  editor = login(base, "edit@test.local")
  call(
    base, f"/api/matches/{ID}/edit",
    {"tracks": [4], "team": "opponent", "number": 9}, cookie=editor,
  )
  table = json.loads(
    call(base, f"/api/matches/{ID}/players", cookie=cookie)[2]
  )
  added = next(p for p in table["players"] if p["number"] == 9)
  assert added["status"] == "CONFIRMED" and added["seconds"] == 6.0
  assert table["unknown"]["people"] == 1
  status, headers, body = call(
    base, f"/api/matches/{ID}/export/result.json", cookie=cookie
  )
  result = json.loads(body)
  assert status == 200 and "video" not in json.dumps(list(result))
  assert any(
    p["number"] == 9 and p["status"] == "CONFIRMED"
    for p in result["people"]
  )
  # 없는 내보내기, 남의 경기, 화면
  assert call(
    base, f"/api/matches/{ID}/export/video.mp4", cookie=cookie
  )[0] == 404
  other = login(base, "other@test.local")
  assert call(base, f"/api/matches/{ID}/players", cookie=other)[0] == 404
  assert call(
    base, f"/api/matches/{ID}/export/players.csv", cookie=other
  )[0] == 404
  assert call(base, f"/matches/{ID}/players", cookie=cookie)[0] == 200
