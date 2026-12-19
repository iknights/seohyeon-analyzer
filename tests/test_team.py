import numpy as np

from seohyeon_analyzer.team import (
  OTHER,
  UNKNOWN,
  TeamSettings,
  fit_teams,
  torso_feature,
  vote_team,
)

RED = (40, 30, 200)  # BGR
WHITE = (240, 240, 240)
BOX = (20, 10, 60, 110)


def person(color, stripes=False):
  """빙판 위에 상의 색이 color인 사람 한 명을 그린 화면."""
  image = np.full((120, 80, 3), 225, np.uint8)
  image[10:110, 20:60] = color
  if stripes:
    for x in range(20, 60, 8):
      image[10:110, x : x + 4] = (20, 20, 20)
  return image


def features(color, count=8, stripes=False):
  return [torso_feature(person(color, stripes), BOX) for _ in range(count)]


def tracks():
  feats, weights = {}, {}
  for i in range(4):
    feats[i], weights[i] = features(RED), 10.0
  for i in range(4, 7):
    feats[i], weights[i] = features(WHITE), 10.0
  feats[7], weights[7] = features(WHITE, stripes=True), 5.0
  return feats, weights


def test_torso_feature_separates_colors():
  red = torso_feature(person(RED), BOX)
  white = torso_feature(person(WHITE), BOX)
  assert red[2] > white[2] + 20  # 붉은 쪽 색 성분
  assert white[1] > 90 and red[1] < 10  # 밝은 화소 비율


def test_torso_feature_needs_region():
  assert torso_feature(person(RED), (20, 10, 24, 14)) is None


def test_fit_with_configured_colors():
  feats, weights = tracks()
  colors = {"our": [[200, 30, 40]], "opponent": [[240, 240, 240]]}
  model = fit_teams(feats, weights, colors)
  assert vote_team(feats[0], model)["team"] == "our"
  assert vote_team(feats[4], model)["team"] == "opponent"
  assert vote_team(feats[7], model)["team"] == OTHER
  assert sorted(d["team"] for d in model.describe()) == [
    "opponent", OTHER, "our",
  ]


def test_fit_without_colors_names_by_screen_time():
  feats, weights = tracks()
  model = fit_teams(feats, weights, {"our": [], "opponent": []})
  assert vote_team(feats[0], model)["team"] == "A"  # 40초
  assert vote_team(feats[4], model)["team"] == "B"  # 30초
  assert vote_team(feats[7], model)["team"] == OTHER


def test_fit_needs_enough_tracks():
  assert fit_teams({1: features(RED)}, {1: 5.0}) is None
  short = {i: features(RED, count=2) for i in range(5)}
  assert fit_teams(short, {i: 1.0 for i in range(5)}) is None


def test_vote_requires_agreement():
  feats, weights = tracks()
  model = fit_teams(feats, weights)
  mixed = features(RED, 6) + features(WHITE, 4)
  # 고르게 하지 않으면 60%라 확정하지 않는다.
  settings = TeamSettings(smooth_frames=1)
  vote = vote_team(mixed, model, settings)
  assert vote["team"] == UNKNOWN
  assert vote["confidence"] == 0.6
  assert vote["samples"] == 10


def test_vote_ignores_brief_occlusion():
  feats, weights = tracks()
  model = fit_teams(feats, weights)
  # 열 프레임마다 석 장씩 다른 색이 끼어도 팀이 바뀌지 않는다.
  noisy = []
  for _ in range(3):
    noisy += features(RED, 7) + features(WHITE, 3)
  assert vote_team(noisy, model, TeamSettings(smooth_frames=1))[
    "team"
  ] == UNKNOWN
  assert vote_team(noisy, model)["team"] == "A"


def test_vote_other_does_not_split_team():
  feats, weights = tracks()
  model = fit_teams(feats, weights)
  settings = TeamSettings(smooth_frames=1)
  striped = features(WHITE, stripes=True, count=10)
  # "그 외" 표가 40% 섞여도 두 팀 사이의 표가 한쪽이면 그 팀이다.
  vote = vote_team(features(RED, 6) + striped[:4], model, settings)
  assert (vote["team"], vote["confidence"]) == ("A", 1.0)
  # "그 외"가 절반 이상이면 팀으로 확정하지 않는다.
  vote = vote_team(features(RED, 4) + striped[:6], model, settings)
  assert vote["team"] == UNKNOWN
  # "그 외"는 전체의 80% 이상일 때만 확정한다.
  vote = vote_team(features(RED, 2) + striped[:8], model, settings)
  assert vote["team"] == OTHER
  assert vote_team(striped, model, settings)["team"] == OTHER


def test_vote_without_model_or_samples():
  assert vote_team(features(RED), None)["team"] == UNKNOWN
  feats, weights = tracks()
  assert vote_team([], fit_teams(feats, weights))["team"] == UNKNOWN
