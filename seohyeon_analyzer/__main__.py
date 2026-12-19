"""명령줄 실행: YouTube 주소의 경기 영상을 받아 확인한다.

  python -m seohyeon_analyzer <YouTube 주소 또는 영상 ID>

주소에 맞는 경기 설정이 없으면 만들고, 영상 파일이 없으면 YouTube에서
내려받은 뒤 요약을 JSON으로 낸다. 종료 값: 0 정상, 1 영상 파일 없음
(--no-download일 때), 2 주소가 틀렸거나 경기 설정 없음, 3 내려받기
실패.
"""

import argparse
import json
import sys
from pathlib import Path

from .match_lookup import (
  MatchLookupError,
  create_match_config,
  describe_match,
  find_match_config,
  write_preview,
)
from .youtube_download import (
  DEFAULT_MAX_HEIGHT,
  DownloadError,
  download_source_video,
)
from .youtube_link import YoutubeLinkError


def _parser():
  parser = argparse.ArgumentParser(
    prog="python -m seohyeon_analyzer",
    description="YouTube 주소의 경기 영상을 받아 상태를 확인한다.",
  )
  parser.add_argument("link", help="YouTube 주소 또는 11자 영상 ID")
  parser.add_argument(
    "--configs",
    default="configs",
    help="경기별 설정 폴더 (기본: configs)",
  )
  parser.add_argument(
    "--no-download",
    action="store_true",
    help="설정을 만들거나 영상을 내려받지 않고 확인만 한다",
  )
  parser.add_argument(
    "--max-height",
    type=int,
    default=DEFAULT_MAX_HEIGHT,
    help=f"받을 영상의 최대 세로 크기 (기본: {DEFAULT_MAX_HEIGHT})",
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
    try:
      config = find_match_config(args.link, args.configs)
    except MatchLookupError:
      if args.no_download or not Path(args.configs).is_dir():
        raise
      try:
        created = create_match_config(args.link, args.configs)
      except FileExistsError as e:
        # 같은 이름의 설정이 있는데 찾지 못했다면 그 파일이 틀린 것이다.
        raise MatchLookupError(f"설정 파일을 읽지 못했다: {e.filename}")
      print(f"경기 설정을 만들었다: {created}", file=sys.stderr)
      config = find_match_config(args.link, args.configs)
  except (YoutubeLinkError, MatchLookupError) as e:
    return _error(e, 2)

  downloaded = None
  if not args.no_download:
    try:
      downloaded = download_source_video(config, args.max_height)
    except DownloadError as e:
      return _error(e, 3)

  summary = describe_match(config)
  if downloaded is not None:
    summary["downloaded"] = downloaded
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
