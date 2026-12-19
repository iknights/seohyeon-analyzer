"""웹 화면 명령.

  python -m seohyeon_analyzer.web add-user <메일> <이름> --role coach
  python -m seohyeon_analyzer.web add-match <경기 ID> --owner <메일>
      --title "레드라이언 vs 화이트샤크스" --date 2026-12-19
      --result data/m5/<경기 ID>/m5_result.json
  python -m seohyeon_analyzer.web share <경기 ID> <메일> --perm edit
  python -m seohyeon_analyzer.web serve

사용자 등록 화면(P10)과 영상 올리기(P3)가 생기기 전까지 사용자와
경기는 이 명령으로 넣는다.
"""

import argparse
import getpass
import json
import sys
from pathlib import Path

from ..match_lookup import MatchLookupError, find_match_config
from .jobs import Runner, default_workers
from .playback import Converter
from .retention import Sweeper
from .server import analysis_summary, make_server
from .store import Store, StoreError

DEFAULT_DB = Path("data") / "web" / "app.db"


def _password(args) -> str:
  if args.password:
    return args.password
  first = getpass.getpass("비밀번호: ")
  if first != getpass.getpass("비밀번호 확인: "):
    raise StoreError("두 비밀번호가 다르다")
  return first


def _config_file(match_id, configs_dir) -> Path:
  """경기 ID에 해당하는 설정 파일."""
  import yaml

  for path in sorted(Path(configs_dir).glob("*.yaml")):
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if str(data.get("match_id")) == match_id:
      return path.resolve()
  raise MatchLookupError(f"경기 '{match_id}'의 설정 파일이 없다")


def main(argv=None) -> int:
  parser = argparse.ArgumentParser(
    prog="python -m seohyeon_analyzer.web", description="웹 화면 명령.",
  )
  parser.add_argument("--db", default=str(DEFAULT_DB), help="저장소 파일")
  sub = parser.add_subparsers(dest="command", required=True)

  user = sub.add_parser("add-user", help="사용자를 등록한다")
  user.add_argument("email")
  user.add_argument("name")
  user.add_argument(
    "--role", default="parent", choices=["admin", "coach", "parent"]
  )
  user.add_argument("--password", help="없으면 물어본다")
  user.add_argument("--retention-days", type=int, help="영상 보관 기간(일)")
  user.add_argument("--quota-gb", type=float, help="저장 한도(GB)")

  password = sub.add_parser("set-password", help="비밀번호를 다시 정한다")
  password.add_argument("email")
  password.add_argument("--password", help="없으면 물어본다")

  match = sub.add_parser(
    "add-match", help="경기를 등록하고 분석 결과를 붙인다"
  )
  match.add_argument("match_id")
  match.add_argument("--owner", required=True, help="올린 사람의 메일")
  match.add_argument("--title", help="경기 이름 (기본: 두 팀 이름)")
  match.add_argument("--date", help="경기 날짜 (예: 2026-12-19)")
  match.add_argument("--competition", help="대회 이름")
  match.add_argument("--configs", default="configs", help="경기 설정 폴더")
  match.add_argument(
    "--result", action="append", default=[],
    help="분석 결과 파일(m5_result.json). 여러 번 적을 수 있다",
  )

  share = sub.add_parser("share", help="경기를 다른 사용자와 공유한다")
  share.add_argument("match_id")
  share.add_argument("email")
  share.add_argument("--perm", default="view", choices=["view", "edit"])
  share.add_argument("--remove", action="store_true", help="공유를 거둔다")

  sub.add_parser("users", help="사용자 목록")

  serve = sub.add_parser("serve", help="웹 화면을 띄운다")
  serve.add_argument(
    "--host", default="127.0.0.1",
    help="받을 주소. 같은 공유기의 휴대폰에서 보려면 0.0.0.0 "
    "(HTTPS가 없으니 믿을 수 있는 망에서만)",
  )
  serve.add_argument("--port", type=int, default=8780)
  serve.add_argument(
    "--workers", type=int, default=default_workers(),
    help="분석 하나를 동시에 돌릴 프로세스 수 "
    f"(기본 {default_workers()})",
  )
  serve.add_argument(
    "--no-runner", action="store_true",
    help="화면에서 시킨 분석을 돌리지 않는다(화면만 띄운다)",
  )

  args = parser.parse_args(argv)
  store = Store(args.db)
  try:
    if args.command == "add-user":
      store.add_user(
        args.email, args.name, _password(args), args.role,
        args.retention_days, args.quota_gb,
      )
      print(f"등록: {args.email} ({args.role})")
    elif args.command == "set-password":
      store.set_password(args.email, _password(args))
      print(f"비밀번호를 바꿨다: {args.email}")
    elif args.command == "add-match":
      owner = store.user_by_email(args.owner)
      if owner is None:
        raise StoreError(f"등록되지 않은 메일 주소다: {args.owner}")
      config = find_match_config(args.match_id, args.configs)
      title = args.title or " vs ".join(t.name for t in config.teams)
      store.add_match(
        config.match_id, title, owner["id"],
        _config_file(config.match_id, args.configs),
        args.date, args.competition,
      )
      print(f"경기: {config.match_id} ({title})")
      for name in args.result:
        path = Path(name).resolve()
        result = json.loads(path.read_text(encoding="utf-8"))
        if result.get("match_id") != config.match_id:
          raise StoreError(f"다른 경기의 결과다: {path}")
        summary = analysis_summary(result)
        store.add_analysis(
          config.match_id, summary["start_sec"], summary["end_sec"],
          path, summary,
        )
        print(
          f"  분석: {summary['start_sec']:.0f}~{summary['end_sec']:.0f}초,"
          f" 사람 {summary['people']}명"
        )
    elif args.command == "share":
      store.share(
        args.match_id, args.email, None if args.remove else args.perm
      )
      print("공유를 거뒀다" if args.remove else f"공유: {args.perm}")
    elif args.command == "users":
      for u in store.users():
        print(f"{u['id']:>3} {u['role']:<7} {u['status']:<8} "
              f"{u['email']}  {u['name']}")
    elif args.command == "serve":
      server = make_server(store, args.host, args.port)
      runner = Runner(store, workers=args.workers)
      if not args.no_runner:
        runner.start()
      # 보관 기간이 지난 올린 영상을 한 시간마다 지운다.
      sweeper = Sweeper(store, store.path.parent / "videos")
      sweeper.start()
      # 재생용 사본이 없는 경기의 사본을 만든다(ffmpeg가 있을 때).
      converter = Converter(store)
      if not args.no_runner:
        converter.start()
      print(
        f"웹 화면: http://{args.host}:{server.server_address[1]}/"
        "  (끝내려면 Ctrl+C)", flush=True,
      )
      try:
        server.serve_forever()
      except KeyboardInterrupt:
        pass
      finally:
        server.server_close()
        sweeper.stop()
        if not args.no_runner:
          converter.stop()
          runner.stop()
  except (StoreError, MatchLookupError, OSError, ValueError) as e:
    print(f"오류: {e}", file=sys.stderr)
    return 2
  return 0


if __name__ == "__main__":
  sys.exit(main())
