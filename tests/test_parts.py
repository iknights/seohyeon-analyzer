import pytest

from seohyeon_analyzer.parts import match_tracks, merge_parts, split_range

STEP = 0.1


def boxes(start, end, x, speed=0.0):
  """start부터 end 직전까지 0.1초마다 한 장. x에서 옆으로 움직인다."""
  count = int(round((end - start) / STEP))
  out = []
  for i in range(count):
    t = round(start + i * STEP, 3)
    left = x + speed * (t - start)
    out.append({"time_sec": t, "box": [left, 100, left + 40, 200]})
  return out


def part(records, start, end, colors=None, reads=None):
  count = int(round((end - start) / STEP))
  times = [round(start + i * STEP, 3) for i in range(count)]
  return {
    "raw": {
      "records": records, "times": times,
      "frame_types": ["wide"] * count, "distances": [0.0] * count,
      "frame_size": {"width": 1920, "height": 1080},
      "elapsed_sec": 1.5, "max_lost_frames": 10, "camera_motion": True,
    },
    "colors": colors or {}, "reads": reads or {},
  }


def test_split_range_overlaps_next_part():
  assert split_range(0, 25, 10, 2) == [
    (0, 12, 0), (10, 22, 12), (20, 25, 22),
  ]


def test_split_range_single_part_and_no_empty_tail():
  assert split_range(100, 105, 10, 2) == [(100, 105, 100)]
  # 마지막 구간의 몫이 겹친 부분뿐이면 만들지 않는다.
  assert split_range(0, 11, 10, 2) == [(0, 11, 0)]


def test_split_range_rejects_bad_values():
  with pytest.raises(ValueError):
    split_range(0, 10, 0, 0)
  with pytest.raises(ValueError):
    split_range(0, 10, 5, 5)
  with pytest.raises(ValueError):
    split_range(10, 10, 5, 1)


def test_match_tracks_pairs_same_boxes():
  previous = {1: boxes(8, 12, 100), 2: boxes(8, 12, 600)}
  following = {1: boxes(10, 14, 600), 2: boxes(10, 14, 100)}
  assert match_tracks(previous, following, 11, 12, STEP) == {1: 2, 2: 1}


def test_match_tracks_ignores_far_and_brief_overlap():
  previous = {1: boxes(8, 12, 100), 2: boxes(8, 11.1, 600)}
  following = {
    1: boxes(10, 14, 130),  # 옆 사람: 겹침이 기준보다 작다
    2: boxes(10, 14, 600),  # 같은 프레임이 한 장뿐이다
  }
  assert match_tracks(previous, following, 11, 12, STEP) == {}


def test_match_tracks_uses_each_track_once():
  previous = {1: boxes(8, 12, 100)}
  following = {1: boxes(10, 14, 100), 2: boxes(10, 14, 102)}
  assert match_tracks(previous, following, 11, 12, STEP) == {1: 1}


def test_merge_parts_joins_track_across_boundary():
  plan = split_range(0, 20, 10, 2)
  first = part(
    {1: boxes(0, 12, 100, speed=5), 2: boxes(3, 6, 900)}, 0, 12,
    colors={1: [(1.0, "c1"), (11.5, "c2")]},
    reads={1: [(2.0, 17, 0.9)]},
  )
  second = part(
    # 구간 1의 Track 5는 구간 0의 Track 1과 같은 사람이다.
    {5: boxes(10, 20, 150, speed=5), 6: boxes(15, 18, 700)}, 10, 20,
    colors={5: [(11.5, "old"), (13.0, "c3")]},
    reads={5: [(10.5, 71, 0.5), (14.0, 17, 0.8)]},
  )
  merged = merge_parts([first, second], plan, STEP)
  records = merged["raw"]["records"]
  assert merged["stitched"] == 1
  assert sorted(records) == [1, 2, 3]
  joined = [b["time_sec"] for b in records[1]]
  # 끊기거나 겹친 프레임 없이 0초부터 20초 직전까지 이어진다.
  assert joined == [round(i * STEP, 3) for i in range(200)]
  assert [b["time_sec"] for b in records[3]][0] == 15.0
  # 겹친 부분은 앞 구간의 기록만 쓴다.
  assert merged["colors"][1] == [(1.0, "c1"), (11.5, "c2"), (13.0, "c3")]
  assert merged["reads"][1] == [(2.0, 17, 0.9), (14.0, 17, 0.8)]
  times = merged["raw"]["times"]
  assert times == [round(i * STEP, 3) for i in range(200)]
  assert len(merged["raw"]["frame_types"]) == len(times)
  assert merged["raw"]["elapsed_sec"] == 3.0


def test_merge_parts_keeps_unmatched_tracks_apart():
  plan = split_range(0, 20, 10, 2)
  first = part({1: boxes(0, 12, 100)}, 0, 12)
  second = part({1: boxes(10, 20, 800)}, 10, 20)
  merged = merge_parts([first, second], plan, STEP)
  records = merged["raw"]["records"]
  assert merged["stitched"] == 0
  assert sorted(records) == [1, 2]
  assert records[1][-1]["time_sec"] == 11.9
  # 뒤 구간의 Track은 자기 몫(12초)부터만 남는다.
  assert records[2][0]["time_sec"] == 12.0


def test_merge_parts_needs_matching_plan():
  with pytest.raises(ValueError):
    merge_parts([], [], STEP)
  with pytest.raises(ValueError):
    merge_parts([part({}, 0, 10)], split_range(0, 20, 10, 2), STEP)
