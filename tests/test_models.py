import hashlib

import pytest

from seohyeon_analyzer import models
from seohyeon_analyzer.models import (
  MODELS,
  ModelError,
  ensure_model,
  file_sha256,
  model_path,
)

CONTENT = b"fake model"


@pytest.fixture
def fake_model(monkeypatch):
  """내용이 CONTENT인 가짜 모델을 등록한다."""
  entry = {
    "url": "https://example.invalid/fake.onnx",
    "sha256": hashlib.sha256(CONTENT).hexdigest(),
    "license": "테스트",
  }
  monkeypatch.setitem(MODELS, "fake", entry)
  return entry


def fetch_content(url, target):
  target.write_bytes(CONTENT)


def test_registered_models_have_license_and_checksum():
  assert models.DEFAULT_PERSON_MODEL in MODELS
  for entry in MODELS.values():
    assert entry["license"]
    if entry["url"] is None:
      assert entry["build"]  # 받을 수 없는 모델은 만드는 방법이 있다
    else:
      assert entry["url"].startswith("https://")
      assert len(entry["sha256"]) == 64


def test_built_model_must_exist(tmp_path):
  assert models.DEFAULT_NUMBER_MODEL in MODELS
  with pytest.raises(ModelError, match="export_parseq_onnx"):
    ensure_model("parseq", tmp_path)
  (tmp_path / "parseq.onnx").write_bytes(b"x")
  assert ensure_model("parseq", tmp_path) == tmp_path / "parseq.onnx"


def test_downloads_missing_model(tmp_path, fake_model):
  calls = []

  def fetch(url, target):
    calls.append(url)
    fetch_content(url, target)

  path = ensure_model("fake", tmp_path / "m", fetch=fetch)
  assert path == tmp_path / "m" / "fake.onnx"
  assert file_sha256(path) == fake_model["sha256"]
  # 이미 있으면 다시 받지 않는다.
  ensure_model("fake", tmp_path / "m", fetch=fetch)
  assert calls == [fake_model["url"]]


def test_rejects_wrong_content(tmp_path, fake_model):
  def fetch(url, target):
    target.write_bytes(b"other")

  with pytest.raises(ModelError, match="내용이 다르다"):
    ensure_model("fake", tmp_path, fetch=fetch)
  assert list(tmp_path.iterdir()) == []

  # 받아 둔 파일이 바뀌었을 때도 알린다.
  (tmp_path / "fake.onnx").write_bytes(b"changed")
  with pytest.raises(ModelError, match="내용이 다르다"):
    ensure_model("fake", tmp_path, fetch=fetch_content)


def test_download_failure(tmp_path, fake_model):
  def fetch(url, target):
    target.write_bytes(b"part")
    raise OSError("끊김")

  with pytest.raises(ModelError, match="끊김"):
    ensure_model("fake", tmp_path, fetch=fetch)
  assert list(tmp_path.iterdir()) == []


def test_unknown_model(tmp_path):
  with pytest.raises(ModelError, match="모르는 모델"):
    model_path("nope", tmp_path)
