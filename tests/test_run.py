import pytest

from seohyeon_analyzer import run

ID = "c24OipW5j-M"


@pytest.fixture
def calls(monkeypatch):
  """네 단계의 실행부를 기록만 하는 것으로 바꾼다."""
  seen = []
  codes = {}

  def fake(name):
    def main(argv=None):
      seen.append((name, list(argv)))
      return codes.get(name, 0)
    return main

  monkeypatch.setattr(run.prepare, "main", fake("prepare"))
  monkeypatch.setattr(run.models, "main", fake("models"))
  monkeypatch.setattr(run.m5, "main", fake("m5"))
  monkeypatch.setattr(run.viewer, "main", fake("viewer"))
  return seen, codes


def test_runs_all_steps_in_order(calls):
  seen, _ = calls
  code = run.main([ID, "--start", "600", "--end", "900", "--port", "9000"])
  assert code == 0
  assert seen == [
    ("prepare", [ID, "--configs", "configs"]),
    ("models", ["yolox_m"]),
    ("m5", [ID, "--configs", "configs", "--start", "600.0",
            "--end", "900.0"]),
    ("viewer", [ID, "--configs", "configs", "--port", "9000"]),
  ]


def test_options(calls):
  seen, _ = calls
  assert run.main([ID, "--no-numbers", "--no-viewer"]) == 0
  assert seen[2] == (
    "m5", [ID, "--configs", "configs", "--start", "0.0", "--no-numbers"]
  )
  assert seen[3] == ("viewer", [ID, "--configs", "configs", "--no-serve"])


@pytest.mark.parametrize("failing, ran", [
  ("prepare", ["prepare"]),
  ("models", ["prepare", "models"]),
  ("m5", ["prepare", "models", "m5"]),
])
def test_stops_at_failed_step(calls, failing, ran):
  seen, codes = calls
  codes[failing] = 3
  assert run.main([ID]) == 3
  assert [name for name, _ in seen] == ran
