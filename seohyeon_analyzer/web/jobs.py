"""화면에서 시킨 분석을 차례로 돌린다 (P6).

서버는 한 번에 한 분석만 돌린다. 줄 선 순서대로 꺼내 분석 명령
(python -m seohyeon_analyzer.m5)을 다른 프로세스로 띄우고, 그 출력에서
진행 상황을 읽어 저장소에 적는다. 화면은 저장소만 본다.

다른 프로세스로 띄우는 이유: 분석이 CPU를 다 쓰므로 서버와 따로 돌아야
하고, 취소할 때 프로세스를 끝내면 되기 때문이다. 분석은 구간을 나눠
하므로(m5.run_m5_parts) 실패하거나 서버가 꺼져도 끝난 구간은 다시
돌리지 않는다.
"""

import json
import math
import os
import re
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Optional

from ..m5 import DEFAULT_OVERLAP_SEC, RESULT_NAME
from ..parts import split_range
from .store import (  # noqa: F401 (서버가 여기서 가져다 쓴다)
  DONE,
  FAILED,
  MAX_ACTIVE_JOBS,
  MIN_RANGE_SEC,
  QUEUED,
  RUNNING,
  Store,
)

# 영상 1초를 분석하는 데 걸리는 시간(초)의 처음 어림값. 분석이 끝날
# 때마다 실제 값으로 바뀐다(Store.speed_factor).
# 잰 값(M3 16GB, 5분 구간): 일꾼 1개 1.05, 2개 0.79, 4개 0.74.
DEFAULT_SPEED = 0.8
# 한 조각의 길이(초) 범위. 조각이 끝날 때마다 진행률이 오른다.
MIN_PART_SEC, MAX_PART_SEC = 60.0, 300.0
# 전체 중 "팀·번호·사람 묶기" 단계가 차지한다고 보는 몫
_GROUPING_SHARE = 0.05
TRACKING, GROUPING = "tracking", "grouping"
_PART_DONE = re.compile(r"구간 (\d+)/(\d+) 끝")
_ERROR_CHARS = 300


def default_workers() -> int:
  """동시에 돌릴 일꾼 수. 코어의 절반(적어도 1, 많아야 2).

  일꾼을 2개에서 4개로 늘려도 7%밖에 빨라지지 않았고(검출 모델이
  같은 가속 장치를 나눠 쓴다) 메모리는 일꾼마다 0.4GB쯤 더 든다.
  """
  return max(1, min(2, (os.cpu_count() or 2) // 2))


def part_sec_for(duration_sec: float, workers: int) -> float:
  """구간 길이에 맞는 조각 길이. 일꾼마다 한 조각은 돌아가게 한다."""
  wanted = math.ceil(duration_sec / max(1, workers))
  return float(min(MAX_PART_SEC, max(MIN_PART_SEC, wanted)))


def estimate(job: dict, speed: float, now: Optional[float] = None) -> dict:
  """분석 하나의 진행률(0~100)과 남은 시간(초)을 어림한다.

  끝난 조각 수를 믿되, 조각이 끝나기 전에도 조금씩 오르도록 지난
  시간으로 채운다. 지난 시간으로는 "돌고 있는 조각들이 끝난 것"보다
  앞서 나가지 않는다.
  """
  duration = max(1.0, (job["end_sec"] or 0) - job["start_sec"])
  expected = duration * speed
  if job["status"] != RUNNING:
    return {"percent": 0, "remaining_sec": round(expected)}
  now = time.time() if now is None else now
  progress = job["progress"] or {}
  total = max(1, progress.get("total") or 1)
  done = min(total, progress.get("done") or 0)
  elapsed = max(0.0, now - (job["started"] or now))
  track_share = 1.0 - _GROUPING_SHARE
  by_parts = track_share * done / total
  if progress.get("stage") == GROUPING:
    fraction = track_share + _GROUPING_SHARE / 2
  else:
    in_flight = min(total, done + (progress.get("workers") or 1))
    ceiling = track_share * (in_flight - 0.1) / total
    fraction = max(by_parts, min(elapsed / expected, ceiling))
  if done and fraction > 0:
    # 끝난 조각이 있으면 지금까지의 실제 속도로 어림한다.
    remaining = elapsed * (1.0 - fraction) / fraction
  else:
    remaining = expected * (1.0 - fraction)
  return {
    "percent": int(round(100 * fraction)),
    "remaining_sec": round(max(0.0, remaining)),
  }


class Runner:
  """줄 선 분석을 하나씩 돌리는 실행기."""

  def __init__(
    self, store: Store, out_root=None, workers: Optional[int] = None,
    command=None, poll_sec: float = 0.5,
  ):
    """out_root: 분석 결과를 둘 폴더(기본: 저장소 파일 옆 analyses/).
    command: (작업, 결과 폴더)를 받아 실행할 명령을 주는 것. 테스트에서
    가짜 분석으로 바꾼다.
    """
    self.store = store
    self.out_root = Path(
      out_root if out_root is not None else store.path.parent / "analyses"
    )
    self.workers = workers or default_workers()
    self._command = command or self._analysis_command
    self._poll_sec = poll_sec
    self._stop = threading.Event()
    self._thread = None

  # ---- 켜고 끄기 -----------------------------------------------------

  def start(self):
    # 지난번에 서버가 꺼지면서 멈춘 분석을 다시 줄 세운다.
    self.store.requeue_running()
    self._thread = threading.Thread(target=self._loop, daemon=True)
    self._thread.start()

  def stop(self):
    """실행기를 멈춘다. 돌던 분석은 끝내고 다음에 켤 때 이어서 한다."""
    self._stop.set()
    if self._thread is not None:
      self._thread.join()

  def _loop(self):
    while not self._stop.is_set():
      job = self.store.next_job()
      if job is None:
        self._stop.wait(self._poll_sec)
        continue
      try:
        self.run(job)
      except Exception as e:  # 한 분석의 문제로 실행기가 죽지 않게 한다.
        self.store.update_job(
          job["id"], only_if=(RUNNING,), status=FAILED,
          error=f"실행기 오류: {e}"[:_ERROR_CHARS], finished=time.time(),
        )

  # ---- 분석 하나 -----------------------------------------------------

  def out_dir(self, job) -> Path:
    return self.out_root / str(job["id"])

  def _plan(self, job):
    duration = job["end_sec"] - job["start_sec"]
    part_sec = part_sec_for(duration, self.workers)
    plan = split_range(
      job["start_sec"], job["end_sec"], part_sec, DEFAULT_OVERLAP_SEC
    )
    return part_sec, len(plan)

  def _analysis_command(self, job, out_dir):
    part_sec, _ = self._plan(job)
    return [
      sys.executable, "-m", "seohyeon_analyzer.m5", job["match_id"],
      "--configs", str(Path(job["config_path"]).parent),
      "--out", str(out_dir),
      "--start", str(job["start_sec"]), "--end", str(job["end_sec"]),
      "--workers", str(self.workers), "--part-sec", str(part_sec),
    ]

  def run(self, job):
    """분석 하나를 끝까지(또는 취소·실패할 때까지) 돌린다."""
    out_dir = self.out_dir(job)
    out_dir.mkdir(parents=True, exist_ok=True)
    _, total = self._plan(job)
    progress = {
      "done": 0, "total": total, "stage": TRACKING, "workers": self.workers,
    }
    if not self.store.update_job(
      job["id"], only_if=(QUEUED,), status=RUNNING, started=time.time(),
      finished=None, error=None, progress=progress,
    ):
      return  # 그사이 취소되었다.
    process = subprocess.Popen(
      self._command(job, out_dir), stdout=subprocess.DEVNULL,
      stderr=subprocess.PIPE, text=True, encoding="utf-8",
      errors="replace",
    )
    lines = []

    def read():
      for line in process.stderr:
        line = line.strip()
        if not line:
          continue
        lines.append(line)
        found = _PART_DONE.search(line)
        if found:
          progress["done"] = int(found.group(1))
          progress["total"] = int(found.group(2))
          if progress["done"] >= progress["total"]:
            progress["stage"] = GROUPING
          self.store.update_job(
            job["id"], only_if=(RUNNING,), progress=progress
          )

    reader = threading.Thread(target=read, daemon=True)
    reader.start()
    stopped = False
    while process.poll() is None:
      if self._stop.wait(self._poll_sec):
        stopped = True
      elif (self.store.job(job["id"]) or {}).get("status") == RUNNING:
        continue
      process.terminate()
      try:
        process.wait(timeout=10)
      except subprocess.TimeoutExpired:
        process.kill()
        process.wait()
      break
    reader.join(timeout=5)
    if stopped:
      return  # 상태를 "분석 중"으로 두어 다음에 켤 때 이어서 한다.
    result_path = out_dir / RESULT_NAME
    if process.returncode == 0 and result_path.is_file():
      from .server import analysis_summary

      summary = analysis_summary(
        json.loads(result_path.read_text(encoding="utf-8"))
      )
      progress.update(done=progress["total"], stage=GROUPING)
      self.store.update_job(
        job["id"], only_if=(RUNNING,), status=DONE,
        result_path=str(result_path.resolve()), summary=summary,
        end_sec=summary["end_sec"], progress=progress,
        finished=time.time(),
      )
      return
    errors = [x for x in lines if x.startswith("오류:")]
    reason = (errors or lines or ["분석이 끝나지 못했습니다."])[-1]
    self.store.update_job(
      job["id"], only_if=(RUNNING,), status=FAILED,
      error=reason[:_ERROR_CHARS], finished=time.time(),
    )
