"""영상을 구간으로 나눠 분석한 기록을 하나로 이어 붙인다.

긴 영상을 구간으로 나눠 따로(동시에) 분석하면 구간마다 Track 번호가
따로 매겨지고, 경계에 걸친 사람의 Track이 둘로 끊긴다. 이를 막으려고
각 구간을 다음 구간과 조금 겹치게 분석한다.

  구간 0: |=========================|~~|
  구간 1:                           |~~|=======================|~~|
  구간 2:                                                      |~~|====

~~는 겹친 부분이다. 겹친 부분은 앞 구간의 것을 쓰고 뒤 구간의 것은
버린다(뒤 구간의 추적기는 막 시작해 불안정하다). 겹친 부분은 두 구간이
같은 프레임을 본 것이므로 같은 사람이면 박스가 거의 같다. 그래서
박스가 겹치는 정도로 앞 구간 Track과 뒤 구간 Track을 짝짓는다.

팀 분류, 번호 투표, 사람 묶기는 이어 붙인 뒤 전체에 한 번 한다(m5).
"""

from typing import List, Tuple


def split_range(
  start_sec: float, end_sec: float, part_sec: float, overlap_sec: float
) -> List[Tuple[float, float, float]]:
  """구간 [start_sec, end_sec)을 part_sec 길이로 나눈다.

  (분석 시작, 분석 끝, 내 몫의 시작) 목록을 돌려준다. 분석 끝은 다음
  구간과 overlap_sec만큼 겹친다. 첫 구간 말고는 내 몫이 분석 시작보다
  overlap_sec 뒤에서 시작한다. 내 몫이 남지 않는 마지막 구간은 만들지
  않는다.
  """
  if part_sec <= 0:
    raise ValueError(f"part_sec는 0보다 커야 한다: {part_sec}")
  if not 0 <= overlap_sec < part_sec:
    raise ValueError("overlap_sec는 0 이상이고 part_sec보다 작아야 한다")
  if end_sec <= start_sec:
    raise ValueError("end_sec는 start_sec보다 커야 한다")
  plan = []
  index = 0
  while True:
    run_start = start_sec + index * part_sec
    own_start = run_start + (overlap_sec if index else 0.0)
    if own_start >= end_sec:
      break
    run_end = min(end_sec, run_start + part_sec + overlap_sec)
    plan.append((run_start, run_end, own_start))
    index += 1
  return plan


def _iou(a, b) -> float:
  w = min(a[2], b[2]) - max(a[0], b[0])
  h = min(a[3], b[3]) - max(a[1], b[1])
  if w <= 0 or h <= 0:
    return 0.0
  inter = w * h
  union = (
    (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
  )
  return inter / union if union > 0 else 0.0


def match_tracks(
  previous: dict,
  following: dict,
  window_start: float,
  window_end: float,
  step_sec: float,
  min_iou: float = 0.7,
  min_common: int = 2,
) -> dict:
  """겹친 시간대의 박스로 뒤 구간 Track과 앞 구간 Track을 짝짓는다.

  previous, following: Track 번호 → 프레임별 기록 목록.
  [window_start, window_end) 안에서 같은 프레임에 둘 다 있는 박스의
  평균 겹침이 min_iou 이상이고 그런 프레임이 min_common장 이상이면
  같은 사람으로 본다. 한 Track은 한 번만 짝지어진다.
  {뒤 구간 Track 번호: 앞 구간 Track 번호}를 돌려준다.
  """
  def in_window(tracks):
    found = {}
    for track_id, boxes in tracks.items():
      if not boxes or boxes[-1]["time_sec"] < window_start:
        continue
      frames = {
        int(round((b["time_sec"] - window_start) / step_sec)): b["box"]
        for b in boxes
        if window_start <= b["time_sec"] < window_end
      }
      if frames:
        found[track_id] = frames
    return found

  before, after = in_window(previous), in_window(following)
  pairs = []
  for after_id, after_frames in after.items():
    for before_id, before_frames in before.items():
      common = after_frames.keys() & before_frames.keys()
      if len(common) < min_common:
        continue
      score = sum(
        _iou(after_frames[k], before_frames[k]) for k in common
      ) / len(common)
      if score >= min_iou:
        pairs.append((score, after_id, before_id))
  mapping, used = {}, set()
  for _, after_id, before_id in sorted(pairs, reverse=True):
    if after_id in mapping or before_id in used:
      continue
    mapping[after_id] = before_id
    used.add(before_id)
  return mapping


def merge_parts(parts, plan, step_sec: float) -> dict:
  """구간 기록들을 시간순으로 이어 붙여 하나의 구간 기록으로 만든다.

  parts: 구간 기록 목록. 각각 {"raw": m2.track_frames의 결과,
  "colors": Track 번호 → [(시각, 색 특징)], "reads": Track 번호 →
  [(시각, 번호, 점수)]}.
  plan: split_range의 결과. parts와 같은 순서다.
  step_sec: 표본 프레임 간격(초).

  같은 형태의 구간 기록에 "stitched"(경계에서 이어 붙인 Track 수)를
  더해 돌려준다. Track 번호는 1부터 새로 매긴다.
  """
  if len(parts) != len(plan) or not parts:
    raise ValueError("구간 기록과 구간 계획의 개수가 다르다")
  first = parts[0]["raw"]
  merged = {
    "records": {},
    "times": [],
    "frame_types": [],
    "distances": [],
    "frame_size": first["frame_size"],
    "elapsed_sec": sum(p["raw"]["elapsed_sec"] for p in parts),
    "max_lost_frames": first["max_lost_frames"],
    "camera_motion": first["camera_motion"],
  }
  colors, reads = {}, {}
  next_id, stitched = 1, 0
  for index, (part, (run_start, _, own_start)) in enumerate(
    zip(parts, plan)
  ):
    raw = part["raw"]
    mapping = {}
    if index > 0:
      # 겹친 부분의 뒤쪽 절반만 본다. 앞쪽은 뒤 구간의 추적기가 아직
      # 자리 잡지 못했을 수 있다.
      overlap = own_start - run_start
      mapping = match_tracks(
        merged["records"], raw["records"],
        own_start - overlap / 2, own_start, step_sec,
      )
      stitched += len(mapping)
    for local_id, boxes in sorted(raw["records"].items()):
      target = mapping.get(local_id)
      # 경계의 프레임이 두 구간에 다 들어 있어도 한 번만 쓴다.
      after = own_start if index else float("-inf")
      if target is not None:
        after = max(after, merged["records"][target][-1]["time_sec"] + 1e-6)
      owned = [b for b in boxes if b["time_sec"] >= after]
      if not owned:
        continue
      if target is None:
        target = next_id
        next_id += 1
      merged["records"].setdefault(target, []).extend(owned)
      for store, source in ((colors, part["colors"]), (reads, part["reads"])):
        items = [x for x in source.get(local_id, []) if x[0] >= after]
        if items:
          store.setdefault(target, []).extend(items)
    after = own_start if index else float("-inf")
    if merged["times"]:
      after = max(after, merged["times"][-1] + 1e-6)
    for time_sec, frame_type, distance in zip(
      raw["times"], raw["frame_types"], raw["distances"]
    ):
      if time_sec >= after:
        merged["times"].append(time_sec)
        merged["frame_types"].append(frame_type)
        merged["distances"].append(distance)
  return {
    "raw": merged, "colors": colors, "reads": reads, "stitched": stitched,
  }
