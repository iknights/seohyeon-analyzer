"""선수 요약 (P8): 경기 한 개에서 선수마다 화면에 나온 시간.

"나온 시간"은 중계 화면에 잡힌 시간이다. 출전 시간(빙판 위에 있던
시간)이 아니다. 카메라가 비추지 않은 동안은 세지 못한다. 번호를 못
읽은 사람의 시간은 어느 선수에게도 더하지 않고 따로 합계만 낸다.

재생·확인 화면용 자료(Views.prepare가 만드는 것. 직접 지정한 팀·번호가
반영되어 있다)에서 만든다.
"""

import csv
import io

# 경기하는 팀이 아닌 묶음
NOT_TEAM = ("other", "unknown")
STATUS_NAMES = {
  "CONFIRMED": "확정", "CONFIRMED_CANDIDATE": "확정 후보",
  "CANDIDATE": "후보", "REVIEW_NEEDED": "확인 필요", "MISSING": "없음",
}
# 엑셀이 한글을 깨뜨리지 않게 파일 앞에 붙이는 표시
_BOM = "﻿"


def _seconds(segs) -> float:
  return round(sum(end - start for start, end, *_ in segs), 1)


def player_table(view: dict, config) -> dict:
  """선수 요약 표를 만든다.

  {"players": [...], "unknown": {"people", "seconds"}, "teams": [...]}.
  선수 한 줄: team, team_name, number, name, seconds, segments, first,
  last, status, manual, segs. 로스터에 있는데 한 번도 찾지 못한 선수는
  status가 "MISSING"이고 시간이 없다.
  """
  names = dict(view.get("teams", []))
  roster = {
    team.key: {p.number: p.name for p in team.roster}
    for team in config.teams
  }
  players, found = [], set()
  unknown = {"people": 0, "seconds": 0.0}
  for person in view["people"]:
    # 사람으로 묶이지 않은 Track(빙판 밖, 너무 짧은 것)은 세지 않는다.
    if view.get("grouped") and person["status"] is None:
      continue
    if person.get("on") != "on_ice":
      continue
    segs = person["segs"]
    if person["number"] is None:
      unknown["people"] += 1
      unknown["seconds"] += _seconds(segs)
      continue
    team = person["team"]
    found.add((team, person["number"]))
    players.append({
      "team": team,
      "team_name": names.get(team, team or "팀 미상"),
      "number": person["number"],
      "name": roster.get(team, {}).get(person["number"], ""),
      "seconds": _seconds(segs),
      "segments": len(segs),
      "first": min(s[0] for s in segs) if segs else None,
      "last": max(s[1] for s in segs) if segs else None,
      "status": person["status"] or "CANDIDATE",
      "manual": bool(person.get("manual")),
      "segs": [[s[0], s[1]] for s in segs],
    })
  for team in config.teams:
    for player in team.roster:
      if (team.key, player.number) not in found:
        players.append({
          "team": team.key, "team_name": names.get(team.key, team.name),
          "number": player.number, "name": player.name, "seconds": 0.0,
          "segments": 0, "first": None, "last": None, "status": "MISSING",
          "manual": False, "segs": [],
        })
  players.sort(key=lambda p: (-p["seconds"], str(p["team"]), p["number"]))
  unknown["seconds"] = round(unknown["seconds"], 1)
  used = {p["team"] for p in players}
  return {
    "players": players,
    "unknown": unknown,
    # 표에 나온 팀: 경기하는 두 팀을 앞에, 나머지를 뒤에
    "teams": [
      [key, name] for key, name in view.get("teams", [])
      if key in used and key not in NOT_TEAM
    ] + [
      [key, name] for key, name in view.get("teams", [])
      if key in used and key in NOT_TEAM
    ],
  }


def clock(sec) -> str:
  """초 → "12:34" (한 시간이 넘으면 "1:02:03")."""
  if sec is None:
    return ""
  total = max(0, int(sec))
  hours, minutes, seconds = total // 3600, total % 3600 // 60, total % 60
  if hours:
    return f"{hours}:{minutes:02d}:{seconds:02d}"
  return f"{minutes}:{seconds:02d}"


def _safe(text) -> str:
  """표 프로그램이 수식으로 읽을 글자로 시작하면 앞에 '를 붙인다."""
  text = str(text)
  return "'" + text if text[:1] in ("=", "+", "-", "@") else text


def _csv(rows) -> bytes:
  out = io.StringIO()
  csv.writer(out, lineterminator="\r\n").writerows(rows)
  return (_BOM + out.getvalue()).encode("utf-8")


def summary_csv(table: dict) -> bytes:
  """선수 요약 표."""
  rows = [[
    "팀", "번호", "이름", "나온 시간(초)", "나온 시간", "구간 수",
    "처음", "마지막", "상태",
  ]]
  for p in table["players"]:
    rows.append([
      _safe(p["team_name"]), p["number"], _safe(p["name"]),
      p["seconds"], clock(p["seconds"] + 0.5), p["segments"],
      clock(p["first"]),
      clock(p["last"]), STATUS_NAMES.get(p["status"], p["status"]),
    ])
  rows.append([])
  rows.append([
    "번호를 못 읽은 사람", table["unknown"]["people"], "",
    table["unknown"]["seconds"],
    clock(table["unknown"]["seconds"] + 0.5),
  ])
  rows.append([
    "나온 시간은 중계 화면에 잡힌 시간이다. 출전 시간이 아니다.",
  ])
  return _csv(rows)


def segments_csv(table: dict) -> bytes:
  """선수별 구간 목록: 구간마다 한 줄."""
  rows = [[
    "팀", "번호", "이름", "시작(초)", "끝(초)", "시작", "끝", "길이(초)",
    "상태",
  ]]
  for p in sorted(
    table["players"], key=lambda p: (str(p["team"]), p["number"])
  ):
    for start, end in p["segs"]:
      rows.append([
        _safe(p["team_name"]), p["number"], _safe(p["name"]), start, end,
        clock(start), clock(end), round(end - start, 1),
        STATUS_NAMES.get(p["status"], p["status"]),
      ])
  return _csv(rows)
