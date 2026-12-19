"""M2 실행: M1(S0·S1·S2) 위에 S3 Tracking을 돌린다.

  python -m seohyeon_analyzer.m2 <영상 파일> --start 600 --end 900

영상 구간의 사람마다 Track 조각을 만들어 결과 폴더에 쓴다.

- m2_result.json: Track 목록(시작·끝 시각, 빙판 위 비율, 프레임별
  박스), 컷 단위 구간, 요약 수치
- overlay/*.jpg: 박스와 Track 번호를 덧그린 확인용 이미지

Track은 "한 사람의 연속 구간"이다. 같은 사람이 화면에서 나갔다
들어오거나 가려지면 다른 Track이 된다. 같은 사람의 Track을 묶는
것은 뒤 단계(S7)의 일이다.

M1과 달리 빙판 밖으로 판정된 박스도 Tracking에 넣는다. 한 프레임의
빙판 위 판정은 가림 때문에 틀릴 수 있으므로, Track 전체에서 빙판
위였던 비율로 다시 판정한다.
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

from .camera_motion import CameraMotion
from .ice_mask import OFF_ICE, ON_ICE, UNKNOWN, IceSettings
from .m1 import _write_image, analyze_frame, scoreboard_in_view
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
from .person_detector import Detection, PersonDetector
from .scene import (
  OTHER,
  SceneSettings,
  build_segments,
  frame_signature,
  signature_distance,
)
from .tracker import ByteTracker, TrackerSettings

# 장면 유형 판정에 쓰는 박스의 최소 점수 (M1의 검출 기준과 같다)
_SCENE_MIN_SCORE = 0.3
# 놓친 Track을 기다리는 시간(초). 길면 다른 사람에게 잘못 이어진다.
DEFAULT_MAX_LOST_SEC = 1.0


def track_color(track_id):
  """Track 번호마다 다른 색 (B, G, R). 번호가 같으면 색도 같다."""
  hue = (track_id * 47) % 180
  pixel = np.uint8([[[hue, 220, 255]]])
  return tuple(int(v) for v in cv2.cvtColor(pixel, cv2.COLOR_HSV2BGR)[0, 0])


def summarize_track(track_id, boxes, min_on_ice_ratio=0.5) -> dict:
  """한 Track의 프레임별 기록을 요약한다.

  boxes: {"time_sec", "box", "score", "on_ice", "scene_type"} 목록.
  on_ice_ratio는 판정된 프레임(미판정 제외) 중 빙판 위였던 비율이다.
  """
  states = Counter(b["on_ice"] for b in boxes)
  decided = states[ON_ICE] + states[OFF_ICE]
  ratio = states[ON_ICE] / decided if decided else None
  if ratio is None:
    status = UNKNOWN
  else:
    status = ON_ICE if ratio >= min_on_ice_ratio else OFF_ICE
  heights = [b["box"][3] - b["box"][1] for b in boxes]
  return {
    "track_id": track_id,
    "start_sec": boxes[0]["time_sec"],
    "end_sec": boxes[-1]["time_sec"],
    "frame_count": len(boxes),
    "on_ice": status,
    "on_ice_ratio": None if ratio is None else round(ratio, 3),
    "scene_type": Counter(
      b["scene_type"] for b in boxes
    ).most_common(1)[0][0],
    "mean_score": round(float(np.mean([b["score"] for b in boxes])), 3),
    "median_height": round(float(np.median(heights)), 1),
    "boxes": [
      {k: b[k] for k in ("time_sec", "box", "score", "on_ice")}
      for b in boxes
    ],
  }


def summarize(tracks, segments, frame_count, elapsed_sec=None) -> dict:
  """Tracking 요약 수치. 정답 라벨 없이 낼 수 있는 것만 낸다."""
  on_ice = [t for t in tracks if t["on_ice"] == ON_ICE]
  durations = [t["end_sec"] - t["start_sec"] for t in on_ice]
  total_sec = sum(s.end_sec - s.start_sec for s in segments)
  summary = {
    "frames": frame_count,
    "cuts": max(0, len(segments) - 1),
    "tracks": len(tracks),
    "tracks_by_on_ice": dict(Counter(t["on_ice"] for t in tracks)),
    "on_ice_tracks": {
      "count": len(on_ice),
      "duration_mean_sec": round(float(np.mean(durations)), 2)
      if durations else 0.0,
      "duration_median_sec": round(float(np.median(durations)), 2)
      if durations else 0.0,
      "duration_max_sec": round(max(durations, default=0.0), 2),
      "starts_per_minute": round(len(on_ice) / total_sec * 60, 1)
      if total_sec > 0 else 0.0,
    },
  }
  if elapsed_sec is not None and frame_count:
    summary["speed"] = {
      "elapsed_sec": round(elapsed_sec, 1),
      "frames_per_sec": round(frame_count / elapsed_sec, 2),
    }
  return summary


def draw_tracks(image, tracked, title=""):
  """확인용 이미지: 박스와 Track 번호를 덧그린다.

  tracked: (Track 번호, 프레임별 기록 dict) 목록.
  """
  canvas = image.copy()
  h, w = canvas.shape[:2]
  for track_id, item in tracked:
    x1, y1, x2, y2 = (int(round(v)) for v in item["box"])
    color = track_color(track_id)
    # 빙판 밖·미판정은 가는 선으로 그린다.
    thick = 3 if item["on_ice"] == ON_ICE else 1
    cv2.rectangle(canvas, (x1, y1), (x2, y2), color, thick)
    cv2.putText(
      canvas, f"T{track_id}", (x1, max(16, y1 - 6)),
      cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2,
    )
  cv2.rectangle(canvas, (0, h - 34), (w, h), (0, 0, 0), cv2.FILLED)
  cv2.putText(
    canvas, title, (10, h - 10),
    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2,
  )
  return canvas


def track_frames(
  config: MatchConfig,
  detector,
  out_dir,
  start_sec: float = 0.0,
  end_sec: Optional[float] = None,
  sample_fps: float = 10.0,
  overlay_every: int = 50,
  max_lost_sec: float = DEFAULT_MAX_LOST_SEC,
  use_camera_motion: bool = True,
  ice_settings: IceSettings = IceSettings(),
  scene_settings: SceneSettings = SceneSettings(),
  tracker_settings: Optional[TrackerSettings] = None,
  progress=None,
  on_frame=None,
) -> dict:
  """영상 구간의 프레임마다 사람을 찾아 Track 기록을 모은다.

  프레임마다 하는 일만 한다. 돌려주는 값(구간 기록)은 build_output에
  넘겨 결과로 만든다. 구간을 나눠 돌렸으면 그 사이에 구간 기록들을
  이어 붙인다(m5.merge_parts).

  {"records": Track 번호 → 프레임별 기록 목록, "times", "frame_types",
  "distances": 프레임별 값, "frame_size", "elapsed_sec",
  "max_lost_frames", "camera_motion"}을 돌려준다.
  인자 설명은 run_m2에 있다.
  """
  if tracker_settings is None:
    tracker_settings = TrackerSettings(
      max_lost_frames=max(1, int(round(max_lost_sec * sample_fps)))
    )
  out_dir = Path(out_dir)
  overlay_dir = out_dir / "overlay"
  (overlay_dir if overlay_every > 0 else out_dir).mkdir(
    parents=True, exist_ok=True
  )
  source = open_match_source(
    config, sample_fps=sample_fps, start_sec=start_sec, end_sec=end_sec
  )
  scoreboard = scoreboard_in_view(config)
  tracker = ByteTracker(tracker_settings)
  camera = CameraMotion()
  records = {}  # Track 번호 → 프레임별 기록 목록
  times, frame_types, distances = [], [], []
  previous = None
  started = time.monotonic()

  for count, frame in enumerate(source.frames()):
    result, _ = analyze_frame(
      frame.image, detector, scoreboard, ice_settings, scene_settings,
      scene_min_score=_SCENE_MIN_SCORE,
    )
    signature = frame_signature(frame.image)
    distance = (
      None if previous is None
      else signature_distance(previous, signature)
    )
    previous = signature
    if distance is not None and distance >= scene_settings.cut_distance:
      tracker.reset()
      camera.reset()
    time_sec = round(frame.time_sec, 3)
    times.append(time_sec)
    frame_types.append(result["scene_type"])
    distances.append(distance)

    tracked = []
    if result["scene_type"] == OTHER:
      # 경기 화면이 아니면 처리하지 않고 Track을 끊는다.
      tracker.reset()
      camera.reset()
    else:
      people = result["people"]
      detections = [Detection(*p["box"], p["score"]) for p in people]
      by_detection = {id(d): p for d, p in zip(detections, people)}
      motion = None
      if use_camera_motion:
        motion = camera.update(
          frame.image,
          [p["box"] for p in people if p["score"] >= _SCENE_MIN_SCORE],
        )
      for track_id, detection in tracker.update(detections, motion):
        person = by_detection[id(detection)]
        item = {
          "time_sec": time_sec,
          "box": person["box"],
          "score": person["score"],
          "on_ice": person["on_ice"],
          "scene_type": result["scene_type"],
        }
        records.setdefault(track_id, []).append(item)
        tracked.append((track_id, item))

    if overlay_every > 0 and count % overlay_every == 0:
      title = f"t={frame.time_sec:.1f}s {result['scene_type']}"
      _write_image(
        overlay_dir / f"{int(frame.time_sec * 10):07d}.jpg",
        draw_tracks(frame.image, tracked, title),
      )
    if on_frame is not None:
      on_frame(frame, tracked)
    if progress is not None:
      progress(count + 1, frame.time_sec)
  return {
    "records": records,
    "times": times,
    "frame_types": frame_types,
    "distances": distances,
    "frame_size": tuple(source.frame_size),
    "elapsed_sec": time.monotonic() - started,
    "max_lost_frames": tracker_settings.max_lost_frames,
    "camera_motion": use_camera_motion,
  }


def build_output(
  config: MatchConfig,
  raw: dict,
  start_sec: float = 0.0,
  end_sec: Optional[float] = None,
  sample_fps: float = 10.0,
  min_track_frames: int = 3,
  scene_settings: SceneSettings = SceneSettings(),
) -> dict:
  """구간 기록(track_frames)을 M2 결과로 만든다.

  min_track_frames보다 짧은 Track은 결과에서 뺀다.
  """
  times = raw["times"]
  segments = build_segments(
    times, raw["frame_types"], raw["distances"], scene_settings
  )
  tracks = [
    summarize_track(track_id, boxes)
    for track_id, boxes in sorted(raw["records"].items())
    if len(boxes) >= min_track_frames
  ]
  width, height = raw["frame_size"]
  return {
    "match_id": config.match_id,
    "youtube_id": config.youtube_id,
    "youtube_offset_sec": config.youtube_offset_sec,
    "range": {
      "start_sec": start_sec,
      "end_sec": end_sec,
      "sample_fps": sample_fps,
    },
    "tracking": {
      "camera_motion": raw["camera_motion"],
      "max_lost_frames": raw["max_lost_frames"],
      "min_track_frames": min_track_frames,
    },
    "frame_size": {"width": width, "height": height},
    "frame_offset": {
      "x": config.video_area.x if config.video_area else 0,
      "y": config.video_area.y if config.video_area else 0,
    },
    "summary": summarize(
      tracks, segments, len(times), raw["elapsed_sec"]
    ),
    "segments": [s.to_dict() for s in segments],
    "tracks": tracks,
  }


def run_m2(
  config: MatchConfig,
  detector,
  out_dir,
  start_sec: float = 0.0,
  end_sec: Optional[float] = None,
  sample_fps: float = 10.0,
  overlay_every: int = 50,
  min_track_frames: int = 3,
  max_lost_sec: float = DEFAULT_MAX_LOST_SEC,
  use_camera_motion: bool = True,
  ice_settings: IceSettings = IceSettings(),
  scene_settings: SceneSettings = SceneSettings(),
  tracker_settings: Optional[TrackerSettings] = None,
  progress=None,
  on_frame=None,
  result_name: Optional[str] = "m2_result.json",
) -> dict:
  """영상 구간에 M2를 돌려 out_dir에 결과를 쓰고, 결과를 돌려준다.

  detector는 낮은 점수의 박스까지 돌려줘야 한다(Tracking이 쓴다).
  min_track_frames보다 짧은 Track은 결과에서 뺀다.
  max_lost_sec: 놓친 Track을 기다리는 시간. tracker_settings를 직접
  주면 쓰지 않는다.
  use_camera_motion: 카메라 움직임만큼 Track의 예측 위치를 옮긴다.
  overlay_every: 표본 프레임 몇 장마다 확인용 이미지를 쓸지. 0이면
  쓰지 않는다.
  on_frame: 프레임마다 (프레임, [(Track 번호, 기록)])으로 불린다.
  뒤 단계가 프레임 이미지에서 색·번호를 뽑는 데 쓴다.
  result_name: 결과 파일 이름. None이면 파일을 쓰지 않는다.
  """
  raw = track_frames(
    config, detector, out_dir,
    start_sec=start_sec, end_sec=end_sec, sample_fps=sample_fps,
    overlay_every=overlay_every, max_lost_sec=max_lost_sec,
    use_camera_motion=use_camera_motion, ice_settings=ice_settings,
    scene_settings=scene_settings, tracker_settings=tracker_settings,
    progress=progress, on_frame=on_frame,
  )
  output = build_output(
    config, raw, start_sec=start_sec, end_sec=end_sec,
    sample_fps=sample_fps, min_track_frames=min_track_frames,
    scene_settings=scene_settings,
  )
  out_dir = Path(out_dir)
  if result_name is not None:
    (out_dir / result_name).write_text(
      json.dumps(output, ensure_ascii=False) + "\n", encoding="utf-8"
    )
  return output


def main(argv=None) -> int:
  parser = argparse.ArgumentParser(
    prog="python -m seohyeon_analyzer.m2",
    description="M2: 사람마다 Track 조각을 만든다.",
  )
  parser.add_argument("video", help="영상 파일 경로 또는 경기 ID")
  parser.add_argument("--configs", default="configs", help="경기 설정 폴더")
  parser.add_argument("--out", help="결과 폴더 (기본: data/m2/<경기 ID>)")
  parser.add_argument("--start", type=float, default=0.0, help="시작(초)")
  parser.add_argument("--end", type=float, help="끝(초). 없으면 끝까지")
  parser.add_argument(
    "--fps", type=float, default=10.0,
    help="초당 처리할 프레임 수 (기본 10). 낮으면 Track이 자주 끊긴다",
  )
  parser.add_argument(
    "--overlay-every", type=int, default=50,
    help="표본 프레임 몇 장마다 확인용 이미지를 쓸지 (0이면 안 씀)",
  )
  parser.add_argument(
    "--model", default=DEFAULT_PERSON_MODEL, choices=sorted(PERSON_MODELS),
    help=f"사람 검출 모델 (기본 {DEFAULT_PERSON_MODEL})",
  )
  parser.add_argument(
    "--no-tiles", action="store_true",
    help="화면을 나누지 않고 통째로 검출한다",
  )
  args = parser.parse_args(argv)

  try:
    config = find_match_config(args.video, args.configs)
    detector = PersonDetector(
      ensure_model(args.model),
      score_threshold=TrackerSettings().low_score,
      use_tiles=not args.no_tiles,
    )
    out_dir = args.out or Path("data") / "m2" / config.match_id

    def progress(count, time_sec):
      if count % 200 == 0:
        print(f"{count}장 처리, 영상 {time_sec:.0f}초", file=sys.stderr)

    output = run_m2(
      config, detector, out_dir,
      start_sec=args.start, end_sec=args.end, sample_fps=args.fps,
      overlay_every=args.overlay_every, progress=progress,
    )
  except (
    MatchLookupError, SourceVideoMissing, ModelError,
    ValueError,
  ) as e:
    print(f"오류: {e}", file=sys.stderr)
    return 2

  print(json.dumps(output["summary"], ensure_ascii=False, indent=2))
  print(f"결과: {Path(out_dir) / 'm2_result.json'}", file=sys.stderr)
  return 0


if __name__ == "__main__":
  sys.exit(main())
