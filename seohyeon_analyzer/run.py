"""주소 하나로 내려받기부터 재생 화면까지 한 번에 실행한다.

  python -m seohyeon_analyzer.run <YouTube 주소> --start 600 --end 900

차례로 하는 일:

1. 경기 설정이 없으면 만들고 영상이 없으면 내려받는다 (__main__.py)
2. 사람 검출 모델이 없으면 받는다 (models.py)
3. Tracking, 팀 분류, 등번호 인식, 사람 묶기를 돌린다 (m5.py)
4. 사람별 재생 화면을 띄운다 (viewer.py)

어느 단계가 실패하면 거기서 멈추고 그 단계의 종료 값을 돌려준다.
각 단계를 따로 돌리는 명령은 README에 있다.
"""

import argparse
import sys

from . import __main__ as prepare
from . import m5, models, viewer


def main(argv=None) -> int:
  parser = argparse.ArgumentParser(
    prog="python -m seohyeon_analyzer.run",
    description="주소의 영상을 받아 분석하고 사람별 재생 화면을 띄운다.",
  )
  parser.add_argument("link", help="YouTube 주소 또는 11자 영상 ID")
  parser.add_argument("--configs", default="configs", help="경기 설정 폴더")
  parser.add_argument("--start", type=float, default=0.0, help="시작(초)")
  parser.add_argument("--end", type=float, help="끝(초). 없으면 끝까지")
  parser.add_argument(
    "--no-numbers", action="store_true", help="등번호를 읽지 않는다"
  )
  parser.add_argument(
    "--no-viewer", action="store_true",
    help="분석만 하고 재생 화면을 띄우지 않는다",
  )
  parser.add_argument("--port", type=int, default=8765, help="서버 번호")
  args = parser.parse_args(argv)
  common = [args.link, "--configs", args.configs]

  def step(title, run):
    print(f"== {title}", file=sys.stderr)
    return run()

  code = step("영상 준비", lambda: prepare.main(common))
  if code != 0:
    return code
  code = step(
    "사람 검출 모델 준비",
    lambda: models.main([models.DEFAULT_PERSON_MODEL]),
  )
  if code != 0:
    return code
  analysis = common + ["--start", str(args.start)]
  if args.end is not None:
    analysis += ["--end", str(args.end)]
  if args.no_numbers:
    analysis.append("--no-numbers")
  code = step("분석", lambda: m5.main(analysis))
  if code != 0:
    return code
  show = common + (
    ["--no-serve"] if args.no_viewer else ["--port", str(args.port)]
  )
  return step("재생 화면", lambda: viewer.main(show))


if __name__ == "__main__":
  sys.exit(main())
