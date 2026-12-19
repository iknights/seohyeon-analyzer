from seohyeon_analyzer import jersey
from seohyeon_analyzer.identity import (
  CANDIDATE,
  CONFIRMED_CANDIDATE,
  PROPAGATED,
  READ,
  REVIEW_NEEDED,
  UNKNOWN,
  IdentitySettings,
  TrackInfo,
  build_identities,
  find_links,
)


def track(
  track_id, start, end, x=100.0, team="our", number=None,
  status=jersey.CONFIRMED, reads=5, x_end=None,
):
  x_end = x if x_end is None else x_end
  return TrackInfo(
    track_id=track_id, start_sec=start, end_sec=end,
    first_box=(x, 100, x + 40, 200),
    last_box=(x_end, 100, x_end + 40, 200),
    team=team, number=number,
    number_status=status if number is not None else jersey.UNKNOWN,
    number_reads=reads if number is not None else 0,
  )


def person_of(people, track_id):
  for person in people:
    if any(e["track_id"] == track_id for e in person["tracks"]):
      return person
  return None


def entry(person, track_id):
  return next(e for e in person["tracks"] if e["track_id"] == track_id)


def test_same_number_same_team_is_one_person():
  people = build_identities([
    track(1, 0, 5, number=72),
    track(2, 30, 36, x=900, number=72),
    track(3, 60, 65, team="opponent", number=72),
  ])
  assert len(people) == 2
  person = person_of(people, 1)
  assert person is person_of(people, 2)
  assert (person["team"], person["number"]) == ("our", 72)
  assert person["status"] == CONFIRMED_CANDIDATE
  assert [s["track_ids"] for s in person["segments"]] == [[1], [2]]
  assert person_of(people, 3)["team"] == "opponent"


def test_number_propagates_along_link():
  people = build_identities([
    track(1, 0, 5, number=9, x_end=300),
    track(2, 5.4, 9, x=310),  # 끝난 자리에서 곧바로 시작
  ])
  assert len(people) == 1
  person = people[0]
  assert person["number"] == 9
  assert entry(person, 1) == {
    "track_id": 1, "source": READ, "status": CONFIRMED_CANDIDATE,
  }
  assert entry(person, 2) == {
    "track_id": 2, "source": PROPAGATED, "status": CANDIDATE,
  }
  # 이어 붙인 구간은 약한 쪽 상태를 따른다.
  assert len(person["segments"]) == 1
  assert person["segments"][0]["status"] == CANDIDATE
  assert person["segments"][0]["source"] == READ
  assert (
    person["segments"][0]["start_sec"], person["segments"][0]["end_sec"]
  ) == (0, 9)


def test_no_link_when_far_late_or_other_team():
  a = track(1, 0, 5, x_end=300)
  assert find_links([a, track(2, 5.4, 9, x=310)]) == [(1, 2)]
  assert find_links([a, track(2, 5.4, 9, x=600)]) == []  # 멀다
  assert find_links([a, track(2, 8.0, 12, x=310)]) == []  # 늦다
  assert find_links([a, track(2, 4.0, 9, x=310)]) == []  # 겹친다
  assert find_links([a, track(2, 5.4, 9, x=310, team="opponent")]) == []
  assert find_links([a, track(2, 5.4, 9, x=310, team="other")]) == []
  assert find_links([a, track(2, 5.4, 9, x=310, team="unknown")]) == [
    (1, 2)
  ]


def test_no_link_when_ambiguous():
  # 끝난 자리 근처에서 두 Track이 시작하면 어느 쪽인지 모른다.
  tracks = [
    track(1, 0, 5, x_end=300),
    track(2, 5.3, 9, x=310),
    track(3, 5.5, 9, x=290),
  ]
  assert find_links(tracks) == []
  assert len(build_identities(tracks)) == 3
  # 두 Track이 끝난 자리 근처에서 한 Track이 시작해도 마찬가지다.
  tracks = [
    track(1, 0, 5, x_end=300),
    track(2, 0, 5.1, x_end=320),
    track(3, 5.5, 9, x=310),
  ]
  assert find_links(tracks) == []


def test_link_does_not_join_different_numbers():
  people = build_identities([
    track(1, 0, 5, number=9, x_end=300),
    track(2, 5.4, 9, x=310, x_end=500),
    track(3, 9.3, 14, x=505, number=17),
  ])
  # 가운데 Track은 앞사람에게 먼저 붙고, 번호가 다른 뒷사람과는
  # 합쳐지지 않는다.
  assert person_of(people, 1) is person_of(people, 2)
  assert person_of(people, 3) is not person_of(people, 1)
  assert person_of(people, 3)["number"] == 17


def test_weak_number_needs_enough_reads():
  people = build_identities([
    track(1, 0, 5, number=3, status=jersey.WEAK, reads=1),
    track(2, 30, 35, number=3, status=jersey.WEAK, reads=2),
  ])
  # 한두 장 읽힌 번호로는 묶지 않는다.
  assert len(people) == 2
  assert all(p["number"] is None for p in people)
  assert all(p["status"] == UNKNOWN for p in people)

  people = build_identities([
    track(1, 0, 5, number=72, status=jersey.WEAK, reads=8),
    track(2, 30, 35, number=72),
  ])
  assert len(people) == 1
  assert entry(people[0], 1)["status"] == CANDIDATE
  assert people[0]["status"] == CONFIRMED_CANDIDATE


def test_not_in_roster_is_not_used():
  people = build_identities([
    track(1, 0, 5, number=99, status=jersey.NOT_IN_ROSTER),
    track(2, 30, 35, number=99, status=jersey.NOT_IN_ROSTER),
  ])
  assert len(people) == 2
  assert all(p["number"] is None for p in people)


def test_same_number_at_same_time_needs_review():
  people = build_identities([
    track(1, 0, 10, number=72),
    track(2, 4, 12, x=900, number=72),
    track(3, 40, 45, number=72),
  ])
  assert len(people) == 1
  person = people[0]
  assert entry(person, 1)["status"] == REVIEW_NEEDED
  assert entry(person, 2)["status"] == REVIEW_NEEDED
  assert entry(person, 3)["status"] == CONFIRMED_CANDIDATE
  assert person["segments"][0]["status"] == REVIEW_NEEDED
  assert person["segments"][1]["status"] == CONFIRMED_CANDIDATE


def test_segments_merge_and_drop():
  people = build_identities([
    track(1, 0, 3, number=5),
    track(2, 4.5, 8, x=900, number=5),  # 1.5초 뒤: 합친다
    track(3, 20, 20.5, x=900, number=5),  # 0.5초: 버린다
    track(4, 30, 33, x=900, number=5),
  ])
  segments = people[0]["segments"]
  assert [(s["start_sec"], s["end_sec"]) for s in segments] == [
    (0, 8), (30, 33),
  ]
  assert segments[0]["track_ids"] == [1, 2]
  settings = IdentitySettings(merge_gap_sec=0.5, min_segment_sec=0.2)
  people = build_identities([
    track(1, 0, 3, number=5),
    track(2, 4.5, 8, x=900, number=5),
    track(3, 20, 20.5, x=900, number=5),
  ], settings)
  assert len(people[0]["segments"]) == 3


def test_order_and_ids():
  people = build_identities([
    track(1, 0, 3),  # 미확인 3초
    track(2, 10, 19, x=900),  # 미확인 9초
    track(3, 30, 35, team="opponent", number=61),
    track(4, 40, 45, number=72),
    track(5, 50, 50.4, x=500),  # 너무 짧아 사람으로 치지 않는다
  ])
  assert [p["person_id"] for p in people] == [1, 2, 3, 4]
  assert [(p["team"], p["number"]) for p in people] == [
    ("opponent", 61), ("our", 72), ("our", None), ("our", None),
  ]
  assert [p["tracks"][0]["track_id"] for p in people] == [3, 4, 2, 1]


def test_number_with_unknown_team_stays_separate():
  people = build_identities([
    track(1, 0, 5, team="unknown", number=7),
    track(2, 30, 35, team="our", number=7),
    track(3, 60, 65, team="unknown", number=7),
  ])
  # 팀을 모르는 7번을 어느 팀 7번에 붙일지 알 수 없다.
  assert len(people) == 2
  assert person_of(people, 1) is person_of(people, 3)
  assert person_of(people, 1)["team"] == "unknown"


def test_other_team_label():
  people = build_identities([track(1, 0, 5, team="other")])
  assert people[0]["team"] == "other"
