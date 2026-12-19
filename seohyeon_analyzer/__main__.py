"""명령줄 실행: 영상 파일의 경기 설정을 준비하고 상태를 확인한다.

  python -m seohyeon_analyzer <영상 파일 또는 경기 ID>

영상 파일에 맞는 경기 설정이 없으면 만들고 요약을 JSON으로 낸다.
영상을 내려받지 않는다. 종료 값: 0 정상, 1 설정의 영상 파일이 없음,
2 경기를 정할 수 없음.
"""

import argparse
import json
import sys
from pathlib import Path

from .match_lookup import (
  MatchLookupError,
  describe_match,
  prepare_match_config,
  write_preview,
)


def _parser():
  parser = argparse.ArgumentParser(
    prog="python -m seohyeon_analyzer",
    description="영상 파일의 경기 설정을 준비하고 상태를 확인한다.",
  )
  parser.add_argument("video", help="영상 파일 경로 또는 경기 ID")
  parser.add_argument(
    "--configs",
    default="configs",
    help="경기별 설정 폴더 (기본: configs)",
  )
  parser.add_argument(
    "--preview",
    metavar="폴더",
    help="영상에서 고르게 뽑은 프레임을 이 폴더에 이미지로 쓴다",
  )
  parser.add_argument(
    "--preview-count",
    type=int,
    default=6,
    help="--preview로 뽑을 프레임 수 (기본: 6)",
  )
  parser.add_argument("--out", help="요약을 쓸 JSON 파일. 없으면 화면에 낸다")
  return parser


def _error(message, code) -> int:
  print(f"오류: {message}", file=sys.stderr)
  return code


def main(argv=None) -> int:
  args = _parser().parse_args(argv)

  try:
    config = prepare_match_config(args.video, args.configs)
  except MatchLookupError as e:
    return _error(e, 2)

  summary = describe_match(config)
  if args.preview and summary["video_found"]:
    summary["preview"] = write_preview(
      config, args.preview, args.preview_count
    )

  text = json.dumps(summary, ensure_ascii=False, indent=2)
  if args.out:
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text + "\n", encoding="utf-8")
  else:
    print(text)

  if not summary["video_found"]:
    return _error(f"영상 파일이 없다: {summary['video_path']}", 1)
  return 0


if __name__ == "__main__":
  sys.exit(main())
