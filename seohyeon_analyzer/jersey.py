"""S6 등번호 인식 (Track 단위).

Track의 프레임마다 등 부분을 잘라 번호를 읽고, Track 안에서 신뢰도
가중 투표로 번호를 정한다. 틀린 번호를 확정으로 내지 않는 것이
원칙이다. 모르면 unknown으로 둔다.

읽기: PARSeq 글자 인식 모델(ONNX, Apache-2.0)로 등 가운데를 바짝
자른 조각 하나를 읽는다. 글자 위치 찾기 단계는 쓰지 않는다. 조각을
넓게 자르면 7을 1로 읽는 일이 늘어 바짝 자른다(참고 영상에서 확인).

하키 등번호로 학습한 PARSeq 가중치(mkoshkina/jersey-number-pipeline)
가 공개되어 있으나 비상업 조건(CC BY-NC 3.0)이고 가중치 파일이 값만
읽는 방식으로 열리지 않아 쓰지 않았다.

알려진 한계: 일반 글자용 모델이라 등번호 글꼴에서 7과 1, 두 자리와
한 자리를 여전히 혼동한다. 등이 보이지 않는 프레임에서는 로고나
무늬를 숫자로 읽기도 한다.
"""

from collections import defaultdict
from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import cv2
import numpy as np

CONFIRMED = "confirmed"
WEAK = "weak"
UNKNOWN = "unknown"
NOT_IN_ROSTER = "not_in_roster"

# 박스 안에서 읽을 조각 (위, 아래, 왼쪽, 오른쪽: 박스 대비 비율).
# 등번호가 있는 등 가운데다.
_CROP = (0.24, 0.5, 0.2, 0.8)
# 모델 입력 크기 (너비, 높이)
_INPUT_SIZE = (128, 32)
# 조각이 이보다 넓적하면(너비 ÷ 높이) 읽지 않는다
_MAX_CROP_ASPECT = 4.0


def crop_region(image, box, top, bottom, left, right):
  """박스 안의 일부(박스 대비 비율)를 화면 안쪽만 잘라 낸다.

  박스가 화면 밖으로 걸쳐도 화면 안쪽만 남긴다. 남는 것이 없으면
  빈 배열이다.
  """
  x1, y1, x2, y2 = box
  w, h = x2 - x1, y2 - y1
  height, width = image.shape[:2]
  rows = np.clip([y1 + top * h, y1 + bottom * h], 0, height).astype(int)
  cols = np.clip([x1 + left * w, x1 + right * w], 0, width).astype(int)
  return image[rows[0] : rows[1], cols[0] : cols[1]]


@dataclass(frozen=True)
class JerseySettings:
  # 이보다 작은 박스에서는 읽지 않는다(번호가 너무 작다)
  min_box_height: float = 150.0
  # 박스가 이보다 넓적하면 읽지 않는다(넘어짐, 여러 사람이 겹침)
  max_box_aspect: float = 0.7
  # 이 점수 미만의 읽기 결과는 버린다
  min_read_score: float = 0.6
  # 확정에 필요한 읽힌 프레임 수
  min_reads: int = 3
  # 확정에 필요한 가중 득표 비율
  min_vote_ratio: float = 0.7
  # 한 자리 번호의 확정에 필요한 읽힌 프레임 수. 두 자리 번호의 한
  # 자리만 읽힌 것일 수 있어 더 많이 요구한다
  min_one_digit_reads: int = 5
  # 두 자리 번호가 이 점수 이상으로 읽힌 적이 있으면
  strong_two_digit_score: float = 0.85
  # 그 번호에 든 한 자리 결과의 가중치에 이 값을 곱한다
  one_digit_discount: float = 0.3


def readable(box, settings: JerseySettings = JerseySettings()) -> bool:
  """번호를 읽어 볼 만한 박스인지."""
  x1, y1, x2, y2 = box
  height = y2 - y1
  return (
    height >= settings.min_box_height
    and (x2 - x1) / height <= settings.max_box_aspect
  )


def _is_number(text) -> bool:
  # isdigit은 전각 숫자 등도 참이라 0~9만 직접 확인한다.
  return 1 <= len(text) <= 2 and all(c in "0123456789" for c in text)


class NumberReader:
  """등번호를 읽는다. 모델은 처음 쓸 때 연다."""

  def __init__(
    self, model_path=None, settings: JerseySettings = JerseySettings()
  ):
    self.model_path = model_path
    self.settings = settings
    self._session = None
    self._charset = ""

  def _open(self):
    import onnxruntime as ort

    if self.model_path is None:
      raise ValueError("등번호 모델 파일을 지정하지 않았다")
    self._session = ort.InferenceSession(
      str(self.model_path), providers=["CPUExecutionProvider"]
    )
    meta = self._session.get_modelmeta().custom_metadata_map
    self._charset = meta.get("charset", "")
    if not self._charset:
      raise ValueError(
        f"모델 파일에 글자표가 없다: {self.model_path}. "
        "tools/export_parseq_onnx.py로 만든 파일이어야 한다"
      )

  def _recognize_many(self, blobs) -> list:
    """모델 입력 여러 장을 한 번에 읽는다. (글자, 점수) 목록."""
    if self._session is None:
      self._open()
    logits = self._session.run(None, {"images": np.stack(blobs)})[0]
    return [decode(row, self._charset) for row in logits]

  def _recognize(self, crop) -> Optional[Tuple[str, float]]:
    """조각 하나를 글자 한 줄로 보고 읽는다. (글자, 점수)."""
    return self._recognize_many([to_blob(crop)])[0]

  def _crop(self, image, box):
    """박스에서 번호를 읽을 조각. 읽을 만하지 않으면 None."""
    if not readable(box, self.settings):
      return None
    crop = crop_region(image, box, *_CROP)
    if crop.shape[0] < 16 or crop.shape[1] < 16:
      return None
    if crop.shape[1] > _MAX_CROP_ASPECT * crop.shape[0]:
      return None
    return crop

  def _accept(self, result) -> Optional[Tuple[int, float]]:
    """읽은 (글자, 점수)가 쓸 만한 번호면 (번호, 점수)."""
    if result is None:
      return None
    text, score = result
    if not _is_number(text) or score < self.settings.min_read_score:
      return None
    return int(text), score

  def read(self, image, box) -> Optional[Tuple[int, float]]:
    """프레임의 사람 박스에서 등번호를 읽는다.

    (번호, 점수) 또는 None. 숫자 1~2자리만 받아들인다. 이름 글자는
    번호로 읽지 않는다.
    """
    crop = self._crop(image, box)
    if crop is None:
      return None
    return self._accept(self._recognize(crop))

  def prepare(self, image, box):
    """나중에 묶어 읽을 수 있게 모델 입력만 만들어 둔다.

    읽을 만하지 않은 박스면 None. 돌려준 값을 모아 read_prepared에
    넘긴다. 프레임 이미지를 붙잡지 않도록 작은 배열로 복사해 준다.
    """
    crop = self._crop(image, box)
    return None if crop is None else to_blob(crop)

  def read_prepared(self, blobs) -> list:
    """prepare로 만든 입력 여러 장을 한 번에 읽는다.

    입력 순서대로 (번호, 점수) 또는 None의 목록. 한 장씩 읽는 것보다
    빠르고 결과는 같다.
    """
    if not blobs:
      return []
    return [self._accept(r) for r in self._recognize_many(list(blobs))]


def to_blob(crop):
  """잘라 낸 조각(BGR)을 모델 입력(3 x 높이 x 너비, -1~1)으로 바꾼다."""
  rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
  resized = cv2.resize(rgb, _INPUT_SIZE, interpolation=cv2.INTER_CUBIC)
  blob = (resized.astype(np.float32) / 255.0 - 0.5) / 0.5
  return np.ascontiguousarray(blob.transpose(2, 0, 1))


def decode(logits, charset) -> Tuple[str, float]:
  """글자 자리별 로짓(자리 x 글자 종류)을 (글자, 점수)로 바꾼다.

  글자 종류 0번은 끝 표시이고 1번부터가 글자표의 글자다. 점수는 읽은
  글자와 끝 표시의 확률을 모두 곱한 값이다. 끝 표시가 나오지 않으면
  (글자가 더 길면) 그때까지의 글자와 확률을 돌려준다.
  """
  logits = np.asarray(logits, np.float64)
  shifted = np.exp(logits - logits.max(axis=-1, keepdims=True))
  probs = shifted / shifted.sum(axis=-1, keepdims=True)
  text, score = "", 1.0
  for row in probs:
    index = int(row.argmax())
    score *= float(row[index])
    if index == 0:
      break
    text += charset[index - 1]
  return text, score


def _maybe_truncated(number, weights, read_count, settings) -> bool:
  """한 자리 번호가 두 자리 번호의 일부만 읽힌 것일 수 있는지.

  읽힌 장수가 적거나, 그 숫자가 든 두 자리 번호가 한 번이라도
  읽혔으면 그렇다고 본다(8과 18, 2와 72).
  """
  if number >= 10:
    return False
  if read_count < settings.min_one_digit_reads:
    return True
  return any(n >= 10 and str(number) in str(n) for n in weights)


def vote_number(
  reads: Sequence[Tuple[int, float]],
  roster_numbers=None,
  settings: JerseySettings = JerseySettings(),
) -> dict:
  """Track 한 개의 읽기 결과들로 번호를 정한다.

  reads: 프레임별 (번호, 점수) 목록.
  roster_numbers: 그 팀 로스터의 번호들. 비어 있거나 None이면 로스터
  검증을 하지 않는다.
  {"number", "status", "confidence", "reads", "votes"}를 돌려준다.
  status는 confirmed / weak / unknown / not_in_roster.
  """
  if not reads:
    return {
      "number": None, "status": UNKNOWN, "confidence": 0.0,
      "reads": 0, "votes": {},
    }
  weights = defaultdict(float)
  for number, score in reads:
    weights[number] += score

  # 한 자리/두 자리 혼동: 두 자리가 높은 점수로 읽힌 적이 있으면 그
  # 번호에 든 숫자의 한 자리 결과는 일부가 가려진 것으로 보고 낮춘다.
  strong = {
    number for number, score in reads
    if number >= 10 and score >= settings.strong_two_digit_score
  }
  for number in list(weights):
    if number < 10 and any(str(number) in str(s) for s in strong):
      weights[number] *= settings.one_digit_discount

  total = sum(weights.values())
  number, weight = max(weights.items(), key=lambda item: item[1])
  ratio = weight / total
  if roster_numbers and number not in roster_numbers:
    status = NOT_IN_ROSTER
  elif (
    len(reads) >= settings.min_reads
    and ratio >= settings.min_vote_ratio
    and not _maybe_truncated(number, weights, len(reads), settings)
  ):
    status = CONFIRMED
  else:
    status = WEAK
  return {
    "number": number,
    "status": status,
    "confidence": round(ratio, 3),
    "reads": len(reads),
    "votes": {
      str(n): round(w / total, 3)
      for n, w in sorted(weights.items(), key=lambda item: -item[1])
    },
  }
