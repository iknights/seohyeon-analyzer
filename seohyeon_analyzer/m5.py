"""M3~M5 실행: 팀 분류, 등번호 인식, 같은 사람 묶기.

  python -m seohyeon_analyzer.m5 <YouTube 주소> --start 600 --end 900

M2(Tracking)까지 한 번에 돌리면서 Track의 프레임마다 상의 색과
등번호를 뽑고, 끝난 뒤 Track 단위로 판정해 사람으로 묶는다.

- S5 팀 분류(M3): 상의 색 투표 (team.py)
- S6 등번호 인식(M4): 프레임별 읽기와 가중 투표 (jersey.py)
- S7·S8 신원 확정과 사람별 태그(M5): 번호와 시간·위치 연속성으로
  묶기 (identity.py)

결과는 m5_result.json이다. M2 결과에 Track별 팀·번호와 사람 목록
(people)이 더해진다. 재생 화면(viewer.py)이 이 파일을 먼저 쓴다.
"""

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Optional

from . import jersey, team
from .ice_mask import ON_ICE
from .identity import (
  CONFIRMED_CANDIDATE,
  IdentitySettings,
  TrackInfo,
  build_identities,
)
from .jersey import JerseySettings, NumberReader, vote_number
from .m2 import run_m2, summarize_track
from .match_config import MatchConfig
from .match_lookup import (
  MatchLookupError,
  SourceVideoMissing,
  find_match_config,
)
from .models import (
  DEFAULT_NUMBER_MODEL,
  DEFAULT_PERSON_MODEL,
  PERSON_MODELS,
  ModelError,
  ensure_model,
)
from .person_detector import PersonDetector
from .team import TeamSettings, fit_teams, torso_feature, vote_team
from .tracker import TrackerSettings
from .youtube_link import YoutubeLinkError

RESULT_NAME = "m5_result.json"
# 같은 Track에서 번호를 다시 읽기까지 두는 최소 간격(초)
_READ_INTERVAL_SEC = 0.2


class _Collector:
  """프레임마다 Track의 상의 색과 등번호 읽기 결과를 모은다.

  colors: Track 번호 → [(시각, 색 특징)],
  reads: Track 번호 → [(시각, 번호, 점수)].
  """

  def __init__(self, reader):
    self.reader = reader
    self.colors = defaultdict(list)
    self.reads = defaultdict(list)
    self._last_read = {}

  def __call__(self, frame, tracked):
    for track_id, item in tracked:
      if item["on_ice"] != ON_ICE:
        continue
      feature = torso_feature(frame.image, item["box"])
      if feature is not None:
        self.colors[track_id].append((frame.time_sec, feature))
      if self.reader is None:
        continue
      last = self._last_read.get(track_id)
      if last is not None and frame.time_sec - last < _READ_INTERVAL_SEC:
        continue
      if not jersey.readable(item["box"], self.reader.settings):
        continue
      self._last_read[track_id] = frame.time_sec
      result = self.reader.read(frame.image, item["box"])
      if result is not None:
        self.reads[track_id].append((frame.time_sec, *result))


def split_switched_tracks(
  tracks, colors, reads, model, settings: TeamSettings = TeamSettings(),
  gap_sec: float = 0.25, min_frames: int = 3,
):
  """팀이 중간에 바뀐 Track을 그 자리에서 둘로 나눈다.

  추적이 한 선수에서 다른 팀 선수로 옮겨 붙으면(겹쳐 지나갈 때 등)
  한 Track에 두 사람이 든다. 프레임별 팀이 한 팀에서 다른 팀으로
  넘어가는 자리를 찾아 나눈다. 같은 팀 선수끼리 바뀐 것은 색으로는
  알 수 없어 그대로 남는다.

  바뀐 자리 근처(1초 안)에 놓친 구간이 있으면 그 구간에서 나눈다.
  colors와 reads도 같은 시각에서 나눈다. (새 Track 목록, 나눈 횟수)를
  돌려준다. 뒤쪽 조각은 새 번호를 받고 split_from에 원래 번호를
  적는다.
  """
  if model is None:
    return tracks, 0
  next_id = max((t["track_id"] for t in tracks), default=0) + 1
  queue, done, splits = list(tracks), [], 0
  while queue:
    track = queue.pop(0)
    track_id = track["track_id"]
    samples = colors.get(track_id, [])
    cut = None
    if track["on_ice"] == ON_ICE and samples:
      labels = team.frame_teams([f for _, f in samples], model, settings)
      index = team.find_team_switch(labels, settings)
      if index is not None:
        cut = samples[index][0]
    if cut is None:
      done.append(track)
      continue
    boxes = track["boxes"]
    # 놓친 구간: (떨어진 정도, 다시 잡힌 시각)
    gaps = [
      (
        min(abs(a["time_sec"] - cut), abs(b["time_sec"] - cut)),
        b["time_sec"],
      )
      for a, b in zip(boxes, boxes[1:])
      if b["time_sec"] - a["time_sec"] > gap_sec
    ]
    near = [g for g in gaps if g[0] <= 1.0]
    if near:
      cut = min(near)[1]
    parts = (
      [b for b in boxes if b["time_sec"] < cut],
      [b for b in boxes if b["time_sec"] >= cut],
    )
    if min(len(p) for p in parts) < min_frames:
      done.append(track)
      continue
    pieces = []
    for new_id, part in zip((track_id, next_id), parts):
      piece = summarize_track(
        new_id, [{**b, "scene_type": track["scene_type"]} for b in part]
      )
      piece["split_from"] = track.get("split_from", track_id)
      pieces.append(piece)
    for store in (colors, reads):
      items = store.get(track_id, [])
      store[track_id] = [x for x in items if x[0] < cut]
      store[next_id] = [x for x in items if x[0] >= cut]
    next_id += 1
    splits += 1
    queue = pieces + queue  # 조각 안에서 또 바뀌었는지 다시 본다
  done.sort(key=lambda t: t["track_id"])
  return done, splits


def _team_names(config: MatchConfig, model) -> dict:
  """팀 키 → 화면에 보일 이름."""
  names = {"A": "A팀", "B": "B팀", "other": "그 외", "unknown": "팀 미상"}
  for t in config.teams:
    names[t.key] = t.name
  return names


def person_label(person, team_names) -> str:
  """사람 이름표. 예: "레드라이언 72번", "미확인 3 (A팀)"."""
  name = team_names.get(person["team"], person["team"])
  if person["number"] is not None:
    return f"{name} {person['number']}번"
  return f"미확인 {person['person_id']} ({name})"


def summarize(tracks, people) -> dict:
  """M3~M5 요약 수치. 정답 라벨 없이 낼 수 있는 것만 낸다."""
  on_ice = [t for t in tracks if t["on_ice"] == ON_ICE]
  numbered = [p for p in people if p["number"] is not None]
  seconds = Counter()
  for person in people:
    for s in person["segments"]:
      seconds[s["status"]] += s["end_sec"] - s["start_sec"]
  return {
    "m3_team": {
      "tracks_by_team": dict(Counter(t["team"] for t in on_ice)),
    },
    "m4_number": {
      "tracks_by_status": dict(
        Counter(t["number_status"] for t in on_ice)
      ),
      "tracks_with_reads": sum(1 for t in on_ice if t["number_reads"]),
    },
    "m5_identity": {
      "on_ice_tracks": len(on_ice),
      "people": len(people),
      "people_with_number": len(numbered),
      "people_confirmed": sum(
        1 for p in numbered if p["status"] == CONFIRMED_CANDIDATE
      ),
      "people_unknown": len(people) - len(numbered),
      "tracks_in_numbered_people": sum(
        len(p["tracks"]) for p in numbered
      ),
      "seconds_by_status": {k: round(v, 1) for k, v in seconds.items()},
    },
  }


def run_m5(
  config: MatchConfig,
  detector,
  out_dir,
  reader=None,
  team_settings: TeamSettings = TeamSettings(),
  jersey_settings: JerseySettings = JerseySettings(),
  identity_settings: IdentitySettings = IdentitySettings(),
  **m2_options,
) -> dict:
  """영상 구간에 M2~M5를 돌려 out_dir에 결과를 쓰고 돌려준다.

  reader: read(image, box)로 (번호, 점수)를 주는 것. None이면 번호를
  읽지 않는다(모든 Track이 번호 미상).
  m2_options: run_m2에 넘길 값(start_sec, end_sec, sample_fps 등).
  """
  collector = _Collector(reader)
  output = run_m2(
    config, detector, out_dir, on_frame=collector, result_name=None,
    **m2_options,
  )
  tracks = output["tracks"]
  on_ice = [t for t in tracks if t["on_ice"] == ON_ICE]

  def features(track_id):
    return [f for _, f in collector.colors[track_id]]

  # S5 팀 분류
  model = fit_teams(
    {t["track_id"]: features(t["track_id"]) for t in on_ice},
    {t["track_id"]: t["end_sec"] - t["start_sec"] for t in on_ice},
    {t.key: t.colors for t in config.teams},
    team_settings,
  )
  # 팀이 중간에 바뀐 Track(다른 선수로 옮겨 붙은 추적)을 나눈다.
  tracks, split_count = split_switched_tracks(
    tracks, collector.colors, collector.reads, model, team_settings
  )
  output["tracks"] = tracks
  rosters = {t.key: t.numbers() for t in config.teams}
  infos = []
  for track in tracks:
    track_id = track["track_id"]
    if track["on_ice"] != ON_ICE:
      track.update(
        team=team.UNKNOWN, team_confidence=0.0, number=None,
        number_status=jersey.UNKNOWN, number_confidence=0.0,
        number_reads=0, number_votes={}, person_id=None,
      )
      continue
    team_vote = vote_team(features(track_id), model, team_settings)
    # S6 등번호 인식
    number = vote_number(
      [(n, score) for _, n, score in collector.reads[track_id]],
      rosters.get(team_vote["team"]),
      jersey_settings,
    )
    track.update(
      team=team_vote["team"],
      team_confidence=team_vote["confidence"],
      number=number["number"],
      number_status=number["status"],
      number_confidence=number["confidence"],
      number_reads=number["reads"],
      number_votes=number["votes"],
      person_id=None,
    )
    infos.append(
      TrackInfo(
        track_id=track_id,
        start_sec=track["start_sec"],
        end_sec=track["end_sec"],
        first_box=tuple(track["boxes"][0]["box"]),
        last_box=tuple(track["boxes"][-1]["box"]),
        scene_type=track["scene_type"],
        team=team_vote["team"],
        number=number["number"],
        number_status=number["status"],
        number_reads=number["reads"],
      )
    )

  # S7·S8 같은 사람 묶기와 등장 구간
  people = build_identities(infos, identity_settings)
  names = _team_names(config, model)
  by_id = {t["track_id"]: t for t in tracks}
  for person in people:
    person["label"] = person_label(person, names)
    for entry in person["tracks"]:
      by_id[entry["track_id"]]["person_id"] = person["person_id"]

  output["teams"] = {
    "names": names,
    "clusters": model.describe() if model is not None else [],
  }
  output["people"] = people
  output["summary"].update(summarize(tracks, people))
  output["summary"]["m3_team"]["tracks_split_by_team_switch"] = split_count
  (Path(out_dir) / RESULT_NAME).write_text(
    json.dumps(output, ensure_ascii=False) + "\n", encoding="utf-8"
  )
  return output


def main(argv=None) -> int:
  parser = argparse.ArgumentParser(
    prog="python -m seohyeon_analyzer.m5",
    description="M3~M5: 팀 분류, 등번호 인식, 같은 사람 묶기.",
  )
  parser.add_argument("link", help="YouTube 주소 또는 11자 영상 ID")
  parser.add_argument("--configs", default="configs", help="경기 설정 폴더")
  parser.add_argument("--out", help="결과 폴더 (기본: data/m5/<경기 ID>)")
  parser.add_argument("--start", type=float, default=0.0, help="시작(초)")
  parser.add_argument("--end", type=float, help="끝(초). 없으면 끝까지")
  parser.add_argument(
    "--fps", type=float, default=10.0, help="초당 처리할 프레임 수 (기본 10)"
  )
  parser.add_argument(
    "--overlay-every", type=int, default=0,
    help="표본 프레임 몇 장마다 확인용 이미지를 쓸지 (기본 0: 안 씀)",
  )
  parser.add_argument(
    "--model", default=DEFAULT_PERSON_MODEL,
    choices=sorted(PERSON_MODELS),
    help=f"사람 검출 모델 (기본 {DEFAULT_PERSON_MODEL})",
  )
  parser.add_argument(
    "--no-numbers", action="store_true",
    help="등번호를 읽지 않는다. 팀 분류와 시간·위치 묶기만 한다",
  )
  args = parser.parse_args(argv)

  try:
    config = find_match_config(args.link, args.configs)
    detector = PersonDetector(
      ensure_model(args.model),
      score_threshold=TrackerSettings().low_score,
    )
    reader = None if args.no_numbers else NumberReader(
      ensure_model(DEFAULT_NUMBER_MODEL)
    )
    out_dir = args.out or Path("data") / "m5" / config.match_id

    def progress(count, time_sec):
      if count % 200 == 0:
        print(f"{count}장 처리, 영상 {time_sec:.0f}초", file=sys.stderr)

    output = run_m5(
      config, detector, out_dir,
      reader=reader,
      start_sec=args.start, end_sec=args.end, sample_fps=args.fps,
      overlay_every=args.overlay_every, progress=progress,
    )
  except (
    YoutubeLinkError, MatchLookupError, SourceVideoMissing, ModelError,
    ValueError,
  ) as e:
    print(f"오류: {e}", file=sys.stderr)
    return 2

  print(json.dumps(output["summary"], ensure_ascii=False, indent=2))
  print(f"결과: {Path(out_dir) / RESULT_NAME}", file=sys.stderr)
  return 0


if __name__ == "__main__":
  sys.exit(main())
