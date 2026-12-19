"""모델 가중치 파일 받기.

가중치는 저장소에 넣지 않고 `models/`에 받아 쓴다. 받은 파일은
SHA-256으로 확인한다. 모델을 추가할 때는 가중치와 학습 데이터의
이용조건을 확인해 아래 표에 적는다.

  python -m seohyeon_analyzer.models            # 기본 모델 받기
  python -m seohyeon_analyzer.models yolox_s    # 이름을 지정해 받기
"""

import hashlib
import sys
import urllib.request
from pathlib import Path

_YOLOX_RELEASE = (
  "https://github.com/Megvii-BaseDetection/YOLOX/releases/download/"
  "0.1.1rc0/"
)
_YOLOX_LICENSE = (
  "가중치·코드 Apache-2.0 (Megvii-BaseDetection/YOLOX). 학습 데이터 "
  "COCO 2017: 주석 CC BY 4.0, 사진은 Flickr 이용조건"
)

MODELS = {
  "yolox_m": {
    "url": _YOLOX_RELEASE + "yolox_m.onnx",
    "sha256": (
      "21ff6cfdeb53b013bac2249599e55f00bff3cfdfdab37ed7a4620818c1d15b3f"
    ),
    "license": _YOLOX_LICENSE,
  },
  "yolox_s": {
    "url": _YOLOX_RELEASE + "yolox_s.onnx",
    "sha256": (
      "c5c2d13e59ae883e6af3b45daea64af4833a4951c92d116ec270d9ddbe998063"
    ),
    "license": _YOLOX_LICENSE,
  },
  # 글자 인식 모델(등번호 읽기). 공개된 ONNX 파일이 없어 받는 주소가
  # 없다. tools/export_parseq_onnx.py로 가중치를 바꿔 만든다. 바꾼
  # 파일은 PyTorch 버전에 따라 달라질 수 있어 내용 확인 값을 두지
  # 않는다.
  "parseq": {
    "url": None,
    "sha256": None,
    "license": (
      "가중치·코드 Apache-2.0 (baudm/parseq). 학습 데이터는 공개 글자 "
      "인식 데이터(MJSynth, SynthText, COCO-Text, ArT 등)이며 "
      "데이터마다 이용조건이 다르다"
    ),
    "build": (
      "tools/export_parseq_onnx.py로 만든다. docs/pipeline.md "
      "\"등번호 모델 준비\" 참고"
    ),
  },
}
DEFAULT_NUMBER_MODEL = "parseq"
PERSON_MODELS = ("yolox_m", "yolox_s")
# 정확도 확인이 목적인 PoC라 느리지만 더 정확한 쪽을 기본으로 둔다.
DEFAULT_PERSON_MODEL = "yolox_m"
DEFAULT_MODELS_DIR = Path("models")


class ModelError(RuntimeError):
  """모델 파일을 준비하지 못했을 때."""


def file_sha256(path) -> str:
  digest = hashlib.sha256()
  with open(path, "rb") as f:
    for chunk in iter(lambda: f.read(1 << 20), b""):
      digest.update(chunk)
  return digest.hexdigest()


def model_path(name, models_dir=DEFAULT_MODELS_DIR) -> Path:
  if name not in MODELS:
    known = ", ".join(sorted(MODELS))
    raise ModelError(f"모르는 모델이다: {name!r}. 쓸 수 있는 것: {known}")
  return Path(models_dir) / f"{name}.onnx"


def _fetch(url, target: Path):
  with urllib.request.urlopen(url) as response, open(target, "wb") as f:
    while True:
      chunk = response.read(1 << 20)
      if not chunk:
        break
      f.write(chunk)


def ensure_model(name, models_dir=DEFAULT_MODELS_DIR, fetch=_fetch) -> Path:
  """모델 파일이 없으면 받고, 내용이 맞는지 확인해 경로를 돌려준다.

  fetch는 테스트에서 실제 내려받기를 바꿔 끼우는 데 쓴다.
  """
  path = model_path(name, models_dir)
  expected = MODELS[name]["sha256"]
  if MODELS[name]["url"] is None:
    # 받을 수 없고 직접 만들어 두는 모델
    if not path.is_file():
      raise ModelError(
        f"모델 파일이 없다: {path}. {MODELS[name]['build']}"
      )
    return path
  if not path.is_file():
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".part")
    try:
      fetch(MODELS[name]["url"], partial)
    except OSError as e:
      partial.unlink(missing_ok=True)
      raise ModelError(f"모델을 받지 못했다: {name}: {e}") from e
    if file_sha256(partial) != expected:
      partial.unlink()
      raise ModelError(f"받은 모델 파일의 내용이 다르다: {name}")
    partial.replace(path)
  elif file_sha256(path) != expected:
    raise ModelError(
      f"모델 파일의 내용이 다르다: {path}. 지우고 다시 받는다"
    )
  return path


def main(argv=None) -> int:
  names = (sys.argv[1:] if argv is None else argv) or [DEFAULT_PERSON_MODEL]
  for name in names:
    try:
      path = ensure_model(name)
    except ModelError as e:
      print(f"오류: {e}", file=sys.stderr)
      return 1
    print(f"{path}  ({MODELS[name]['license']})")
  return 0


if __name__ == "__main__":
  sys.exit(main())
