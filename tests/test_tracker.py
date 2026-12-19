from seohyeon_analyzer.person_detector import Detection
from seohyeon_analyzer.tracker import ByteTracker, TrackerSettings


def person(x, y=100, score=0.9, w=40, h=100):
  return Detection(x, y, x + w, y + h, score)


def ids(result):
  return [track_id for track_id, _ in result]


def test_keeps_id_of_moving_person():
  tracker = ByteTracker()
  seen = [ids(tracker.update([person(100 + 10 * i)])) for i in range(10)]
  assert seen == [[1]] * 10


def test_two_people_keep_their_ids():
  tracker = ByteTracker()
  for i in range(10):
    result = tracker.update(
      [person(100 + 8 * i), person(600 - 8 * i, y=120)]
    )
    by_id = {track_id: d.x1 for track_id, d in result}
    assert by_id == {1: 100 + 8 * i, 2: 600 - 8 * i}


def test_returns_the_detections_it_was_given():
  tracker = ByteTracker()
  d = person(100)
  assert tracker.update([d]) == [(1, d)]


def test_low_score_box_continues_track_but_does_not_start_one():
  tracker = ByteTracker()
  # 점수가 낮은 박스만으로는 Track이 생기지 않는다.
  assert tracker.update([person(100, score=0.3)]) == []
  assert ids(tracker.update([person(100)])) == [1]
  # 가려져 점수가 낮아져도 이어진다.
  assert ids(tracker.update([person(104, score=0.2)])) == [1]
  # 기준 미만의 박스는 쓰지 않는다.
  assert tracker.update([person(108, score=0.05)]) == []


def test_new_track_needs_high_enough_score():
  tracker = ByteTracker()
  assert tracker.update([person(100, score=0.55)]) == []
  assert ids(tracker.update([person(100, score=0.65)])) == [1]


def test_lost_track_is_recovered_within_buffer():
  tracker = ByteTracker(TrackerSettings(max_lost_frames=3))
  for i in range(5):
    tracker.update([person(100 + 5 * i)])
  for _ in range(3):
    assert tracker.update([]) == []
  # 예측 위치 근처에 다시 나타나면 같은 번호다.
  assert ids(tracker.update([person(140)])) == [1]


def test_lost_track_ends_after_buffer():
  tracker = ByteTracker(TrackerSettings(max_lost_frames=3))
  for i in range(5):
    tracker.update([person(100)])
  for _ in range(4):
    tracker.update([])
  assert ids(tracker.update([person(100)])) == [2]


def test_single_sighting_is_dropped():
  tracker = ByteTracker()
  assert ids(tracker.update([person(100)])) == [1]
  tracker.update([])
  # 한 번만 보인 Track은 되살리지 않는다.
  assert ids(tracker.update([person(100)])) == [2]


def test_far_box_starts_new_track():
  tracker = ByteTracker()
  tracker.update([person(100)])
  tracker.update([person(100)])
  assert ids(tracker.update([person(700)])) == [2]


def test_reset_ends_all_tracks():
  tracker = ByteTracker()
  tracker.update([person(100)])
  tracker.update([person(100)])
  tracker.reset()
  # 같은 자리에 있어도 컷 뒤에는 새 번호다.
  assert ids(tracker.update([person(100)])) == [2]


def test_crossing_people_do_not_merge():
  tracker = ByteTracker()
  for i in range(30):
    a = person(100 + 15 * i, y=100)
    b = person(535 - 15 * i, y=110)
    result = tracker.update([a, b])
    assert len(result) == 2 and len(set(ids(result))) == 2
  # 지나친 뒤에도 Track은 둘뿐이다.
  assert set(ids(result)) == {1, 2}
