"""M3~M5 실행: 팀 분류, 등번호 인식, 같은 사람 묶기.

  python -m seohyeon_analyzer.m5 <영상 파일> --start 600 --end 900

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
import multiprocessing
import os
import pickle
import sys
import threading
import time
from collections import Counter, defaultdict
from functools import partial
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
from .m2 import build_output, summarize_track, track_frames
from .match_config import MatchConfig
from .match_lookup import (
  MatchLookupError,
  SourceVideoMissing,
  find_match_config,
  open_match_source,
)
from .models import (
  DEFAULT_NUMBER_MODEL,
  DEFAULT_PERSON_MODEL,
  PERSON_MODELS,
  ModelError,
  ensure_model,
)
from .parts import merge_parts, split_range
from .person_detector import PersonDetector
from .team import TeamSettings, fit_teams, torso_feature, vote_team
from .tracker import TrackerSettings

RESULT_NAME = "m5_result.json"
# 같은 Track에서 번호를 다시 읽기까지 두는 최소 간격(초)
_READ_INTERVAL_SEC = 0.2
# 등번호를 이만큼 모아서 한 번에 읽는다(한 장씩 읽는 것보다 빠르다)
_READ_BATCH = 32
# 구간을 나눠 분석할 때 구간끼리 겹치는 길이(초)
DEFAULT_OVERLAP_SEC = 2.0
# 동시에 분석할 때의 구간 길이(초)
DEFAULT_PART_SEC = 300.0
# 구간 기록 파일의 형식 번호. 형식을 바꾸면 올린다.
_PART_FORMAT = 1


class _Collector:
  """프레임마다 Track의 상의 색과 등번호 읽기 결과를 모은다.

  colors: Track 번호 → [(시각, 색 특징)],
  reads: Track 번호 → [(시각, 번호, 점수)].

  reader가 묶어 읽기(prepare, read_prepared)를 할 줄 알면 번호 조각을
  모았다가 한 번에 읽는다. 그래서 reads는 finish()를 부른 뒤에야 다
  찬다.
  """

  def __init__(self, reader, batch_size: int = _READ_BATCH):
    self.reader = reader
    self.colors = defaultdict(list)
    self.reads = defaultdict(list)
    self.batch_size = batch_size
    self._batched = hasattr(reader, "read_prepared")
    self._waiting = []  # (Track 번호, 시각, 모델 입력)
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
      if not self._batched:
        result = self.reader.read(frame.image, item["box"])
        if result is not None:
          self.reads[track_id].append((frame.time_sec, *result))
        continue
      blob = self.reader.prepare(frame.image, item["box"])
      if blob is not None:
        self._waiting.append((track_id, frame.time_sec, blob))
    if len(self._waiting) >= self.batch_size:
      self.finish()

  def finish(self):
    """모아 둔 번호 조각을 읽는다. 마지막 프레임 뒤에 꼭 부른다."""
    if not self._waiting:
      return
    waiting, self._waiting = self._waiting, []
    results = self.reader.read_prepared([w[2] for w in waiting])
    for (track_id, time_sec, _), result in zip(waiting, results):
      if result is not None:
        self.reads[track_id].append((time_sec, *result))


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


def collect_part(config, detector, out_dir, reader=None, **options):
  """영상 구간에서 프레임마다 하는 일만 해서 구간 기록을 만든다.

  사람 검출, Tracking, 상의 색 뽑기, 등번호 읽기다. 팀 분류와 사람
  묶기는 하지 않는다. options는 m2.track_frames에 넘긴다.
  {"raw", "colors", "reads"}를 돌려준다(parts.merge_parts 참고).
  """
  collector = _Collector(reader)
  raw = track_frames(
    config, detector, out_dir, on_frame=collector, **options
  )
  collector.finish()
  return {
    "raw": raw,
    "colors": dict(collector.colors),
    "reads": dict(collector.reads),
  }


def run_m5(
  config: MatchConfig,
  detector,
  out_dir,
  reader=None,
  team_settings: TeamSettings = TeamSettings(),
  jersey_settings: JerseySettings = JerseySettings(),
  identity_settings: IdentitySettings = IdentitySettings(),
  part_sec: Optional[float] = None,
  overlap_sec: float = DEFAULT_OVERLAP_SEC,
  **m2_options,
) -> dict:
  """영상 구간에 M2~M5를 돌려 out_dir에 결과를 쓰고 돌려준다.

  reader: read(image, box)로 (번호, 점수)를 주는 것. None이면 번호를
  읽지 않는다(모든 Track이 번호 미상).
  part_sec: 주면 구간을 이 길이로 나눠 차례로 분석하고 이어 붙인다.
  동시에 돌리려면 run_m5_parts를 쓴다.
  m2_options: run_m2에 넘길 값(start_sec, end_sec, sample_fps 등).
  """
  min_track_frames = m2_options.pop("min_track_frames", 3)
  start_sec = m2_options.pop("start_sec", 0.0)
  end_sec = m2_options.pop("end_sec", None)
  if part_sec is None:
    part = collect_part(
      config, detector, out_dir, reader=reader,
      start_sec=start_sec, end_sec=end_sec, **m2_options,
    )
  else:
    plan = _plan(config, start_sec, end_sec, part_sec, overlap_sec)
    part = merge_parts(
      [
        collect_part(
          config, detector, out_dir, reader=reader,
          start_sec=run_start, end_sec=run_end, **m2_options,
        )
        for run_start, run_end, _ in plan
      ],
      plan, 1.0 / m2_options.get("sample_fps", 10.0),
    )
    part["part_count"] = len(plan)
  return finish_m5(
    config, part, out_dir,
    start_sec=start_sec, end_sec=end_sec,
    sample_fps=m2_options.get("sample_fps", 10.0),
    min_track_frames=min_track_frames,
    team_settings=team_settings, jersey_settings=jersey_settings,
    identity_settings=identity_settings,
    scene_settings=m2_options.get("scene_settings"),
  )


def _plan(config, start_sec, end_sec, part_sec, overlap_sec):
  """구간 계획. 끝을 주지 않았으면 영상 길이를 쓴다."""
  if end_sec is None:
    end_sec = open_match_source(config).duration_sec
  return split_range(start_sec, end_sec, part_sec, overlap_sec)


def finish_m5(
  config: MatchConfig,
  part: dict,
  out_dir,
  start_sec: float = 0.0,
  end_sec: Optional[float] = None,
  sample_fps: float = 10.0,
  min_track_frames: int = 3,
  team_settings: TeamSettings = TeamSettings(),
  jersey_settings: JerseySettings = JerseySettings(),
  identity_settings: IdentitySettings = IdentitySettings(),
  scene_settings=None,
) -> dict:
  """구간 기록으로 팀 분류, 번호 투표, 사람 묶기를 해 결과를 쓴다.

  part: collect_part나 parts.merge_parts의 결과. 영상을 다시 읽지
  않는다.
  """
  options = {} if scene_settings is None else {
    "scene_settings": scene_settings
  }
  output = build_output(
    config, part["raw"], start_sec=start_sec, end_sec=end_sec,
    sample_fps=sample_fps, min_track_frames=min_track_frames, **options,
  )
  colors, reads = part["colors"], part["reads"]
  tracks = output["tracks"]
  on_ice = [t for t in tracks if t["on_ice"] == ON_ICE]

  def features(track_id):
    return [f for _, f in colors.get(track_id, [])]

  # S5 팀 분류
  model = fit_teams(
    {t["track_id"]: features(t["track_id"]) for t in on_ice},
    {t["track_id"]: t["end_sec"] - t["start_sec"] for t in on_ice},
    {t.key: t.colors for t in config.teams},
    team_settings,
  )
  # 팀이 중간에 바뀐 Track(다른 선수로 옮겨 붙은 추적)을 나눈다.
  tracks, split_count = split_switched_tracks(
    tracks, colors, reads, model, team_settings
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
      [(n, score) for _, n, score in reads.get(track_id, [])],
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
  if "stitched" in part:
    output["summary"]["parts"] = {
      "count": part.get("part_count"),
      "tracks_joined_at_boundaries": part["stitched"],
    }
  Path(out_dir).mkdir(parents=True, exist_ok=True)
  (Path(out_dir) / RESULT_NAME).write_text(
    json.dumps(output, ensure_ascii=False) + "\n", encoding="utf-8"
  )
  return output


def default_tools(model_name, numbers):
  """실제 모델로 (사람 검출기, 등번호 읽는 것)을 만든다."""
  detector = PersonDetector(
    ensure_model(model_name),
    score_threshold=TrackerSettings().low_score,
  )
  reader = NumberReader(ensure_model(DEFAULT_NUMBER_MODEL)) if numbers \
    else None
  return detector, reader


# 동시에 돌릴 때 일꾼 프로세스마다 한 번 만들어 두는 (검출기, 읽는 것)
_WORKER_TOOLS = None


def _exit_with_parent(parent, poll_sec: float = 1.0):
  """부모 프로세스가 사라지면 이 일꾼도 끝낸다.

  분석을 취소하면 부모만 끝나는데, 일꾼은 하던 구간(몇 분)을 마칠
  때까지 CPU를 쓴다. 운영체제마다 다른 방법 대신 부모가 살아 있는지
  주기적으로 본다.
  """
  while parent.is_alive():
    time.sleep(poll_sec)
  os._exit(1)


def _init_worker(make_tools):
  global _WORKER_TOOLS
  parent = multiprocessing.parent_process()
  if parent is not None:
    threading.Thread(
      target=_exit_with_parent, args=(parent,), daemon=True
    ).start()
  _WORKER_TOOLS = make_tools()


def _part_path(parts_dir, run_start, run_end) -> Path:
  return Path(parts_dir) / f"part_{run_start:09.1f}_{run_end:09.1f}.pkl"


def _load_part(path, meta):
  """전에 만든 구간 기록. 없거나 조건이 다르면 None."""
  try:
    with open(path, "rb") as f:
      saved = pickle.load(f)
  except (OSError, pickle.UnpicklingError, EOFError):
    return None
  return saved["part"] if saved.get("meta") == meta else None


def _run_part(task):
  """구간 하나를 분석해 구간 기록 파일로 쓴다. 일꾼이 부른다."""
  config, out_dir, run_start, run_end, meta, options = task
  path = _part_path(Path(out_dir) / "parts", run_start, run_end)
  if _load_part(path, meta) is None:
    detector, reader = _WORKER_TOOLS
    part = collect_part(
      config, detector, out_dir, reader=reader,
      start_sec=run_start, end_sec=run_end, **options,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    # 쓰다가 멈춘 파일이 남지 않게 다른 이름으로 쓰고 바꾼다.
    temp = path.with_suffix(".tmp")
    with open(temp, "wb") as f:
      pickle.dump({"meta": meta, "part": part}, f)
    temp.replace(path)
  return run_start, run_end


def run_m5_parts(
  config: MatchConfig,
  out_dir,
  make_tools,
  start_sec: float = 0.0,
  end_sec: Optional[float] = None,
  sample_fps: float = 10.0,
  part_sec: float = DEFAULT_PART_SEC,
  overlap_sec: float = DEFAULT_OVERLAP_SEC,
  workers: int = 1,
  meta: Optional[dict] = None,
  progress=None,
  track_options: Optional[dict] = None,
  **finish_options,
) -> dict:
  """영상 구간을 나눠 (동시에) 분석하고 이어 붙여 결과를 쓴다.

  make_tools: 인자 없이 불러 (검출기, 읽는 것)을 주는 것. 일꾼
  프로세스마다 한 번 부른다. workers가 2 이상이면 다른 프로세스로
  넘어가야 하므로 모듈에 정의된 함수(나 그 partial)여야 한다.
  구간 기록은 out_dir/parts/에 남는다. 같은 조건(meta, 구간, 초당
  장수)으로 다시 돌리면 끝난 구간은 다시 분석하지 않는다.
  progress: 구간이 끝날 때마다 (끝난 수, 전체 수, 구간 시작, 구간 끝).
  track_options: 추적에 넘길 값(max_lost_sec 등). 바꾸면 구간을 다시
  분석한다.
  finish_options: finish_m5에 넘긴다(team_settings 등).
  """
  global _WORKER_TOOLS
  started = time.monotonic()
  plan = _plan(config, start_sec, end_sec, part_sec, overlap_sec)
  track_options = dict(track_options or {})
  options = {
    **track_options, "sample_fps": sample_fps, "overlay_every": 0,
  }
  tasks = [
    (
      config, str(out_dir), run_start, run_end,
      {
        **(meta or {}), "format": _PART_FORMAT, "match": config.match_id,
        "start": run_start, "end": run_end, "fps": sample_fps,
        "track": sorted(track_options.items()),
      },
      options,
    )
    for run_start, run_end, _ in plan
  ]

  def report(done, span):
    if progress is not None:
      progress(done, len(tasks), *span)

  if workers <= 1:
    _WORKER_TOOLS = make_tools()
    try:
      for done, task in enumerate(tasks, 1):
        report(done, _run_part(task))
    finally:
      _WORKER_TOOLS = None
  else:
    # spawn은 세 운영체제에서 똑같이 동작한다.
    context = multiprocessing.get_context("spawn")
    with context.Pool(
      min(workers, len(tasks)), _init_worker, (make_tools,)
    ) as pool:
      for done, span in enumerate(
        pool.imap_unordered(_run_part, tasks), 1
      ):
        report(done, span)

  parts = []
  for task in tasks:
    part = _load_part(
      _part_path(Path(out_dir) / "parts", task[2], task[3]), task[4]
    )
    if part is None:
      raise ValueError(f"구간 기록을 읽을 수 없다: {task[2]}~{task[3]}초")
    parts.append(part)
  merged = merge_parts(parts, plan, 1.0 / sample_fps)
  merged["part_count"] = len(plan)
  output = finish_m5(
    config, merged, out_dir, start_sec=start_sec, end_sec=end_sec,
    sample_fps=sample_fps, **finish_options,
  )
  output["summary"]["parts"].update(
    workers=workers,
    wall_sec=round(time.monotonic() - started, 1),
  )
  (Path(out_dir) / RESULT_NAME).write_text(
    json.dumps(output, ensure_ascii=False) + "\n", encoding="utf-8"
  )
  return output


def main(argv=None) -> int:
  parser = argparse.ArgumentParser(
    prog="python -m seohyeon_analyzer.m5",
    description="M3~M5: 팀 분류, 등번호 인식, 같은 사람 묶기.",
  )
  parser.add_argument("video", help="영상 파일 경로 또는 경기 ID")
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
  parser.add_argument(
    "--workers", type=int, default=1,
    help="구간을 나눠 동시에 분석할 프로세스 수 (기본 1: 나누지 않음)",
  )
  parser.add_argument(
    "--part-sec", type=float,
    help="나눠 분석할 때의 구간 길이(초). --workers가 2 이상이면 "
    f"기본 {DEFAULT_PART_SEC:.0f}. 구간 기록이 결과 폴더의 parts/에 "
    "남아, 멈춘 뒤 다시 돌리면 끝난 구간은 건너뛴다",
  )
  args = parser.parse_args(argv)

  try:
    config = find_match_config(args.video, args.configs)
    out_dir = args.out or Path("data") / "m5" / config.match_id
    numbers = not args.no_numbers
    if args.workers > 1 or args.part_sec:
      # 일꾼들이 모델을 동시에 받지 않게 먼저 받아 둔다.
      ensure_model(args.model)
      if numbers:
        ensure_model(DEFAULT_NUMBER_MODEL)

      def part_done(done, total, run_start, run_end):
        print(
          f"구간 {done}/{total} 끝 ({run_start:.0f}~{run_end:.0f}초)",
          file=sys.stderr,
        )

      output = run_m5_parts(
        config, out_dir, partial(default_tools, args.model, numbers),
        start_sec=args.start, end_sec=args.end, sample_fps=args.fps,
        part_sec=args.part_sec or DEFAULT_PART_SEC,
        workers=max(1, args.workers),
        meta={"model": args.model, "numbers": numbers},
        progress=part_done,
      )
    else:
      detector, reader = default_tools(args.model, numbers)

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
    MatchLookupError, SourceVideoMissing, ModelError,
    ValueError,
  ) as e:
    print(f"오류: {e}", file=sys.stderr)
    return 2

  print(json.dumps(output["summary"], ensure_ascii=False, indent=2))
  print(f"결과: {Path(out_dir) / RESULT_NAME}", file=sys.stderr)
  return 0


if __name__ == "__main__":
  sys.exit(main())
