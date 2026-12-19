import cv2
import numpy as np
import pytest

from seohyeon_analyzer.jersey import (
  CONFIRMED,
  NOT_IN_ROSTER,
  UNKNOWN,
  WEAK,
  JerseySettings,
  NumberReader,
  crop_region,
  decode,
  readable,
  vote_number,
)

from conftest import ROOT

BOX = (100, 100, 200, 300)  # 높이 200, 너비 100
MODEL = ROOT / "models" / "parseq.onnx"


class FakeReader(NumberReader):
  """조각을 읽는 부분만 정해진 답으로 바꾼다."""

  def __init__(self, answers):
    super().__init__()
    self.answers = list(answers)
    self.crops = []

  def _recognize(self, crop):
    self.crops.append(crop.shape)
    return self.answers.pop(0)


def image():
  return np.zeros((400, 400, 3), np.uint8)


def test_readable_box():
  assert readable(BOX)
  assert not readable((100, 100, 150, 200))  # 너무 작다
  assert not readable((100, 100, 300, 300))  # 넓적하다


def test_read_uses_back_centre_crop():
  reader = FakeReader([("72", 0.9)])
  assert reader.read(image(), BOX) == (72, 0.9)
  # 박스 높이의 24~50%, 너비의 20~80%
  assert reader.crops == [(52, 60, 3)]


@pytest.mark.parametrize("answer", [
  ("TAE", 0.9), ("7A", 0.9), None,  # 글자는 번호가 아니다
  ("123", 0.9), ("", 0.9), ("７", 0.9),  # 세 자리, 빈 값, 전각 숫자
  ("7", 0.59),  # 점수가 낮다
])
def test_read_rejects(answer):
  assert FakeReader([answer]).read(image(), BOX) is None


def test_read_skips_unreadable_box():
  reader = FakeReader([])
  assert reader.read(image(), (100, 100, 150, 200)) is None
  assert reader.crops == []


def test_read_handles_box_at_edge():
  reader = FakeReader([("9", 0.9)])
  assert reader.read(image(), (-30, 150, 70, 380)) == (9, 0.9)


def test_crop_region_stays_inside_image():
  frame = image()
  # 화면 왼쪽·위로 거의 다 나간 박스: 끝 좌표가 음수가 되어도 화면
  # 전체가 잘려 나오면 안 된다.
  assert crop_region(frame, (-150, 100, 10, 300), 0, 1, 0, 0.7).size == 0
  assert crop_region(frame, (100, -300, 200, -100), 0, 1, 0, 1).size == 0
  assert crop_region(frame, (350, 350, 500, 600), 0, 1, 0, 1).shape[:2] == (
    50, 50,
  )
  assert crop_region(frame, (100, 100, 200, 300), 0.2, 0.55, 0.15, 0.85)\
    .shape[:2] == (70, 70)


def test_read_skips_crops_outside_or_too_wide():
  reader = FakeReader([("9", 0.9)])
  # 왼쪽으로 거의 다 나간 박스: 남은 조각이 없어 읽지 않는다.
  assert reader.read(image(), (-150, 100, 10, 380)) is None
  assert reader.crops == []


def test_decode():
  charset = "0123456789ab"
  logits = np.full((4, 13), -10.0)
  logits[0, 8] = 10.0  # "7"
  logits[1, 3] = 10.0  # "2"
  logits[2, 0] = 10.0  # 끝 표시
  logits[3, 5] = 10.0  # 끝 표시 뒤는 읽지 않는다
  text, score = decode(logits, charset)
  assert text == "72"
  assert score == pytest.approx(1.0, abs=1e-6)
  # 확신이 낮은 자리가 있으면 점수가 내려간다.
  logits[1, 2] = 10.0  # "1"과 "2"가 반반
  text, score = decode(logits, charset)
  assert text in ("71", "72")
  assert score == pytest.approx(0.5, abs=1e-3)
  # 끝 표시가 없으면 끝까지 읽는다.
  assert decode(logits[[0, 0, 0]], charset)[0] == "777"


def test_reader_needs_model_with_charset(tmp_path):
  with pytest.raises(ValueError, match="지정하지 않았다"):
    NumberReader().read(image(), BOX)


@pytest.mark.skipif(not MODEL.is_file(), reason="models/parseq.onnx 없음")
@pytest.mark.parametrize("number", [7, 23, 88])
def test_reads_drawn_number(number):
  """실제 모델로 흰 상의에 그린 숫자를 읽는다."""
  frame = np.full((400, 400, 3), 225, np.uint8)
  frame[100:300, 100:200] = (245, 245, 245)
  text = str(number)
  x = 132 if number < 10 else 112
  cv2.putText(
    frame, text, (x, 190), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (40, 30, 200), 5
  )
  result = NumberReader(MODEL).read(frame, BOX)
  assert result is not None
  assert result[0] == number


class FakeBatchReader(NumberReader):
  """묶어 읽는 부분만 정해진 답으로 바꾼다."""

  def __init__(self, answers):
    super().__init__()
    self.answers = list(answers)
    self.batches = []

  def _recognize_many(self, blobs):
    self.batches.append([b.shape for b in blobs])
    return [self.answers.pop(0) for _ in blobs]


def test_prepare_makes_model_input():
  reader = FakeBatchReader([])
  blob = reader.prepare(image(), BOX)
  assert blob.shape == (3, 32, 128) and blob.dtype == np.float32
  assert blob.min() == -1.0  # 검은 화면
  assert reader.prepare(image(), (100, 100, 150, 200)) is None


def test_read_prepared_reads_in_one_batch():
  reader = FakeBatchReader([("72", 0.9), ("AB", 0.9), ("7", 0.5)])
  blobs = [reader.prepare(image(), BOX)] * 3
  assert reader.read_prepared(blobs) == [(72, 0.9), None, None]
  assert reader.batches == [[(3, 32, 128)] * 3]
  assert reader.read_prepared([]) == []
  assert len(reader.batches) == 1  # 빈 목록은 모델을 부르지 않는다


@pytest.mark.skipif(not MODEL.is_file(), reason="models/parseq.onnx 없음")
def test_batched_reading_matches_single():
  """실제 모델로 묶어 읽은 결과가 한 장씩 읽은 결과와 같다."""
  frames = []
  for text in ("7", "23", "88", ""):
    frame = np.full((400, 400, 3), 225, np.uint8)
    cv2.putText(
      frame, text, (112, 190), cv2.FONT_HERSHEY_SIMPLEX, 1.6,
      (40, 30, 200), 5,
    )
    frames.append(frame)
  reader = NumberReader(MODEL)
  single = [reader.read(f, BOX) for f in frames]
  batched = reader.read_prepared([reader.prepare(f, BOX) for f in frames])
  assert [r and r[0] for r in batched] == [r and r[0] for r in single]
  for a, b in zip(single, batched):
    if a is not None:
      assert b[1] == pytest.approx(a[1], abs=1e-4)


def test_vote_confirmed():
  vote = vote_number([(72, 0.9), (72, 0.8), (72, 0.9), (12, 0.6)])
  assert vote["number"] == 72
  assert vote["status"] == CONFIRMED
  assert vote["reads"] == 4
  assert vote["confidence"] == pytest.approx(2.6 / 3.2, abs=1e-3)
  assert list(vote["votes"]) == ["72", "12"]


def test_vote_weak_when_few_reads():
  vote = vote_number([(72, 0.95), (72, 0.95)])
  assert (vote["number"], vote["status"]) == (72, WEAK)


def test_vote_weak_when_split():
  vote = vote_number([(72, 0.8), (72, 0.8), (12, 0.8), (12, 0.7)])
  assert (vote["number"], vote["status"]) == (72, WEAK)


def test_vote_unknown_without_reads():
  vote = vote_number([])
  assert vote["number"] is None
  assert vote["status"] == UNKNOWN


def test_vote_roster():
  reads = [(72, 0.9)] * 4
  assert vote_number(reads, {72, 9})["status"] == CONFIRMED
  assert vote_number(reads, {9})["status"] == NOT_IN_ROSTER
  # 로스터가 비어 있으면 검증하지 않는다.
  assert vote_number(reads, set())["status"] == CONFIRMED
  assert vote_number(reads, None)["status"] == CONFIRMED


def test_vote_one_digit_is_part_of_two_digit():
  # 72가 또렷이 읽힌 적이 있으면 "7"과 "2"는 가려진 72로 본다.
  reads = [(72, 0.9)] * 3 + [(7, 0.8), (7, 0.8), (2, 0.7), (2, 0.7)]
  vote = vote_number(reads)
  assert (vote["number"], vote["status"]) == (72, CONFIRMED)
  # 두 자리 점수가 낮으면 낮추지 않는다.
  weak = [(72, 0.7), (7, 0.8), (7, 0.8), (7, 0.8)]
  assert vote_number(weak)["number"] == 7
  # 들어 있지 않은 숫자는 낮추지 않는다.
  other = [(72, 0.9), (5, 0.8), (5, 0.8), (5, 0.8)]
  assert vote_number(other)["number"] == 5


def test_vote_one_digit_needs_more_evidence():
  # 한 자리 번호는 다섯 장 이상 읽혀야 확정한다.
  assert vote_number([(7, 0.9)] * 4)["status"] == WEAK
  assert vote_number([(7, 0.9)] * 5)["status"] == CONFIRMED
  # 그 숫자가 든 두 자리 번호가 읽힌 적이 있으면 확정하지 않는다.
  reads = [(8, 0.9)] * 9 + [(18, 0.7)]
  vote = vote_number(reads)
  assert (vote["number"], vote["status"]) == (8, WEAK)
  # 상관없는 두 자리 번호는 막지 않는다.
  reads = [(8, 0.9)] * 9 + [(31, 0.7)]
  assert vote_number(reads)["status"] == CONFIRMED


def test_vote_settings():
  reads = [(28, 0.9), (28, 0.9)]
  settings = JerseySettings(min_reads=2)
  assert vote_number(reads, settings=settings)["status"] == CONFIRMED
