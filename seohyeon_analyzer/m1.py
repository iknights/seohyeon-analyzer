"""M1 실행: S0 장면 유형 + S1 사람 검출 + S2 경기 인원 필터.

  python -m seohyeon_analyzer.m1 <YouTube 주소> --start 600 --end 900

영상의 지정 구간을 표본 프레임 단위로 처리해 결과 폴더에 쓴다.

- m1_result.json: 프레임별 사람 박스와 빙판 위 여부, 컷 단위 구간,
  단계별 요약 수치
- overlay/*.jpg: 박스·빙판 경계·장면 유형을 덧그린 확인용 이미지

박스 좌표는 설정의 video_area를 잘라낸 뒤의 화면 기준이다.
"""

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from .geometry import Rect
from .ice_mask import (
  OFF_ICE,
  ON_ICE,
  UNKNOWN,
  IceSettings,
  classify_on_ice,
  find_ice,
)
from .match_config import MatchConfig
from .match_lookup import (
  MatchLookupError,
  SourceVideoMissing,
  find_match_config,
  open_match_source,
)
from .models import (
  DEFAULT_PERSON_MODEL,
  PERSON_MODELS,
  ModelError,
  ensure_model,
)
from .person_detector import PersonDetector
from .scene import (
  SceneSettings,
  build_segments,
  classify_frame,
  frame_signature,
  signature_distance,
)
from .youtube_link import YoutubeLinkError

# 덧그림 색 (B, G, R)
_COLORS = {
  ON_ICE: (0, 200, 0),
  UNKNOWN: (0, 200, 255),
  OFF_ICE: (0, 0, 220),
}


def scoreboard_in_view(config: MatchConfig) -> Optional[Rect]:
  """점수판 영역을 video_area를 잘라낸 화면 기준으로 바꾼다.

  점수판이 없거나 잘라낸 화면 밖이면 None.
  """
  board = config.scoreboard_area
  if board is None:
    return None
  area = config.video_area
  if area is None:
    return board
  x1 = max(board.x, area.x)
  y1 = max(board.y, area.y)
  x2 = min(board.right, area.right)
  y2 = min(board.bottom, area.bottom)
  if x2 <= x1 or y2 <= y1:
    return None
  return Rect(x1 - area.x, y1 - area.y, x2 - x1, y2 - y1)


def _inside(rect: Optional[Rect], x, y) -> bool:
  return (
    rect is not None
    and rect.x <= x < rect.right
    and rect.y <= y < rect.bottom
  )


def analyze_frame(
  image,
  detector,
  scoreboard: Optional[Rect] = None,
  ice_settings: IceSettings = IceSettings(),
  scene_settings: SceneSettings = SceneSettings(),
  scene_min_score: float = 0.0,
):
  """프레임 한 장에 S1, S2와 S0의 프레임 단위 판정을 한다.

  (결과 dict, 빙판 마스크)를 돌려준다. detector는 detect(image)로
  박스 목록을 주는 것이면 된다. scene_min_score 미만의 박스는 장면
  유형 판정에 쓰지 않는다(Tracking용으로 낮은 점수까지 받을 때).
  """
  height = image.shape[0]
  ice = find_ice(image, ice_settings, exclude=scoreboard)
  people = []
  for d in detector.detect(image):
    # 점수판 그래픽 안에서 나온 박스는 사람이 아니다.
    if _inside(scoreboard, (d.x1 + d.x2) / 2, (d.y1 + d.y2) / 2):
      continue
    item = d.to_dict()
    item["on_ice"] = classify_on_ice(d, ice, height, ice_settings)
    people.append(item)

  heights = [
    (p["box"][3] - p["box"][1]) / height
    for p in people
    if p["on_ice"] == ON_ICE and p["score"] >= scene_min_score
  ]
  result = {
    "ice_ratio": round(ice.ratio, 4),
    "scene_type": classify_frame(ice.ratio, heights, scene_settings),
    "people": people,
  }
  return result, ice


def draw_overlay(image, frame_result, ice, scoreboard=None, title=""):
  """확인용 이미지: 빙판 경계, 사람 박스, 장면 유형을 덧그린다."""
  canvas = image.copy()
  h, w = canvas.shape[:2]
  contours, _ = cv2.findContours(
    ice.to_image(w, h), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
  )
  cv2.drawContours(canvas, contours, -1, (255, 160, 0), 2)
  if scoreboard is not None:
    cv2.rectangle(
      canvas,
      (scoreboard.x, scoreboard.y),
      (scoreboard.right, scoreboard.bottom),
      (160, 160, 160),
      2,
    )
  for person in frame_result["people"]:
    x1, y1, x2, y2 = (int(round(v)) for v in person["box"])
    color = _COLORS[person["on_ice"]]
    cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
    label = f"{person['on_ice']} {person['score']:.2f}"
    cv2.putText(
      canvas, label, (x1, max(14, y1 - 6)),
      cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2,
    )
  # 글자는 영문·숫자만 쓴다. OpenCV 기본 글꼴에 한글이 없다.
  text = f"{title} {frame_result['scene_type']}".strip()
  text += f" ice={frame_result['ice_ratio']:.2f}"
  cv2.rectangle(canvas, (0, h - 34), (w, h), (0, 0, 0), cv2.FILLED)
  cv2.putText(
    canvas, text, (10, h - 10),
    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2,
  )
  return canvas


def _write_image(path: Path, image):
  # 한글 경로에서도 쓰이도록 imwrite 대신 직접 부호화해 쓴다.
  ok, data = cv2.imencode(".jpg", image)
  if not ok:
    raise ValueError(f"이미지를 만들 수 없다: {path}")
  path.write_bytes(data.tobytes())


def summarize(frames, segments, elapsed_sec=None) -> dict:
  """단계별 요약 수치. 정답 라벨 없이 낼 수 있는 것만 낸다."""
  per_frame = [len(f["people"]) for f in frames]
  states = Counter(p["on_ice"] for f in frames for p in f["people"])
  on_ice_per_frame = [
    sum(1 for p in f["people"] if p["on_ice"] == ON_ICE) for f in frames
  ]
  total = sum(states.values())
  summary = {
    "frames": len(frames),
    "s0_scene": {
      "segments": len(segments),
      "cuts": max(0, len(segments) - 1),
      "frames_by_type": dict(Counter(f["scene_type"] for f in frames)),
      "seconds_by_type": {},
    },
    "s1_detection": {
      "people": total,
      "people_per_frame_mean": round(float(np.mean(per_frame)), 2)
      if frames else 0.0,
      "people_per_frame_max": max(per_frame, default=0),
      "frames_without_people": sum(1 for n in per_frame if n == 0),
    },
    "s2_on_ice": {
      "on_ice": states.get(ON_ICE, 0),
      "off_ice": states.get(OFF_ICE, 0),
      "unknown": states.get(UNKNOWN, 0),
      "unknown_ratio": round(states.get(UNKNOWN, 0) / total, 4)
      if total else 0.0,
      "on_ice_per_frame_mean": round(float(np.mean(on_ice_per_frame)), 2)
      if frames else 0.0,
      "on_ice_per_frame_max": max(on_ice_per_frame, default=0),
    },
  }
  seconds = Counter()
  for s in segments:
    seconds[s.scene_type] += s.end_sec - s.start_sec
  summary["s0_scene"]["seconds_by_type"] = {
    k: round(v, 1) for k, v in seconds.items()
  }
  if elapsed_sec is not None and frames:
    summary["speed"] = {
      "elapsed_sec": round(elapsed_sec, 1),
      "frames_per_sec": round(len(frames) / elapsed_sec, 2),
    }
  return summary


def run_m1(
  config: MatchConfig,
  detector,
  out_dir,
  start_sec: float = 0.0,
  end_sec: Optional[float] = None,
  sample_fps: float = 2.0,
  overlay_every: int = 10,
  ice_settings: IceSettings = IceSettings(),
  scene_settings: SceneSettings = SceneSettings(),
  progress=None,
) -> dict:
  """영상 구간에 M1을 돌려 out_dir에 결과를 쓰고, 결과를 돌려준다.

  overlay_every: 표본 프레임 몇 장마다 확인용 이미지를 쓸지. 0이면
  쓰지 않는다. 컷 바로 뒤 프레임은 항상 쓴다.
  progress: 프레임을 처리할 때마다 (처리한 수, 시각)으로 불린다.
  """
  out_dir = Path(out_dir)
  overlay_dir = out_dir / "overlay"
  if overlay_every > 0:
    overlay_dir.mkdir(parents=True, exist_ok=True)
  else:
    out_dir.mkdir(parents=True, exist_ok=True)

  source = open_match_source(
    config, sample_fps=sample_fps, start_sec=start_sec, end_sec=end_sec
  )
  scoreboard = scoreboard_in_view(config)
  frames = []
  distances = []
  previous = None
  started = time.monotonic()
  for count, frame in enumerate(source.frames()):
    result, ice = analyze_frame(
      frame.image, detector, scoreboard, ice_settings, scene_settings
    )
    signature = frame_signature(frame.image)
    distance = (
      None if previous is None
      else signature_distance(previous, signature)
    )
    previous = signature
    is_cut = (
      distance is not None and distance >= scene_settings.cut_distance
    )
    result = {
      "index": frame.index,
      "time_sec": round(frame.time_sec, 3),
      "youtube_url": config.youtube_url_at(frame.time_sec),
      "cut_distance": None if distance is None else round(distance, 4),
      **result,
    }
    if overlay_every > 0 and (count % overlay_every == 0 or is_cut):
      name = f"{int(frame.time_sec * 10):07d}.jpg"
      title = f"t={frame.time_sec:.1f}s" + (" CUT" if is_cut else "")
      _write_image(
        overlay_dir / name,
        draw_overlay(frame.image, result, ice, scoreboard, title),
      )
      result["overlay"] = f"overlay/{name}"
    frames.append(result)
    distances.append(distance)
    if progress is not None:
      progress(count + 1, frame.time_sec)
  elapsed = time.monotonic() - started

  segments = build_segments(
    [f["time_sec"] for f in frames],
    [f["scene_type"] for f in frames],
    distances,
    scene_settings,
  )
  width, height = source.frame_size
  output = {
    "match_id": config.match_id,
    "youtube_id": config.youtube_id,
    "range": {
      "start_sec": start_sec,
      "end_sec": end_sec,
      "sample_fps": sample_fps,
    },
    "frame_size": {"width": width, "height": height},
    # 박스 좌표에 이 값을 더하면 영상 전체 화면 기준 좌표가 된다.
    "frame_offset": {
      "x": config.video_area.x if config.video_area else 0,
      "y": config.video_area.y if config.video_area else 0,
    },
    "summary": summarize(frames, segments, elapsed),
    "segments": [s.to_dict() for s in segments],
    "frames": frames,
  }
  (out_dir / "m1_result.json").write_text(
    json.dumps(output, ensure_ascii=False, indent=1) + "\n",
    encoding="utf-8",
  )
  return output


def main(argv=None) -> int:
  parser = argparse.ArgumentParser(
    prog="python -m seohyeon_analyzer.m1",
    description="M1: 장면 유형, 사람 검출, 경기 인원 필터를 돌린다.",
  )
  parser.add_argument("link", help="YouTube 주소 또는 11자 영상 ID")
  parser.add_argument("--configs", default="configs", help="경기 설정 폴더")
  parser.add_argument(
    "--out", help="결과 폴더 (기본: data/m1/<경기 ID>)"
  )
  parser.add_argument("--start", type=float, default=0.0, help="시작(초)")
  parser.add_argument("--end", type=float, help="끝(초). 없으면 끝까지")
  parser.add_argument(
    "--fps", type=float, default=2.0, help="초당 처리할 프레임 수 (기본 2)"
  )
  parser.add_argument(
    "--overlay-every",
    type=int,
    default=10,
    help="표본 프레임 몇 장마다 확인용 이미지를 쓸지 (0이면 안 씀)",
  )
  parser.add_argument(
    "--model",
    default=DEFAULT_PERSON_MODEL,
    choices=sorted(PERSON_MODELS),
    help=f"사람 검출 모델 (기본 {DEFAULT_PERSON_MODEL})",
  )
  parser.add_argument(
    "--no-tiles",
    action="store_true",
    help="화면을 나누지 않고 통째로 검출한다. 빠르지만 먼 사람을 놓친다",
  )
  args = parser.parse_args(argv)

  try:
    config = find_match_config(args.link, args.configs)
    detector = PersonDetector(
      ensure_model(args.model), use_tiles=not args.no_tiles
    )
    out_dir = args.out or Path("data") / "m1" / config.match_id

    def progress(count, time_sec):
      if count % 50 == 0:
        print(f"{count}장 처리, 영상 {time_sec:.0f}초", file=sys.stderr)

    output = run_m1(
      config,
      detector,
      out_dir,
      start_sec=args.start,
      end_sec=args.end,
      sample_fps=args.fps,
      overlay_every=args.overlay_every,
      progress=progress,
    )
  except (
    YoutubeLinkError,
    MatchLookupError,
    SourceVideoMissing,
    ModelError,
    ValueError,
  ) as e:
    print(f"오류: {e}", file=sys.stderr)
    return 2

  print(json.dumps(output["summary"], ensure_ascii=False, indent=2))
  print(f"결과: {Path(out_dir) / 'm1_result.json'}", file=sys.stderr)
  return 0


if __name__ == "__main__":
  sys.exit(main())
