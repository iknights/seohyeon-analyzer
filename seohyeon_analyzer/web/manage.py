"""내 설정(P9), 관리자: 사용자(P10), 관리자: 운영(P11)의 요청 처리.

서버(server.py)가 주소를 보고 여기의 get, post를 부른다. 답은
(상태, 내용)이고, 이 모듈이 다루지 않는 주소면 None이다.
관리자 주소(/api/admin/...)는 관리자만 쓴다.
"""

import re
import secrets
import shutil
import time
from http import HTTPStatus

from . import retention
from .store import (
  ACTIVE,
  CANCELED,
  FAILED,
  INVITED,
  KEEP,
  ROLE_DEFAULTS,
  StoreError,
)

OK = HTTPStatus.OK
_DENIED = (HTTPStatus.FORBIDDEN, {"error": "관리자만 쓸 수 있습니다."})
_MISSING = (HTTPStatus.NOT_FOUND, {"error": "없는 주소입니다."})
# 저장 공간이 이만큼 차면 운영 화면에서 눈에 띄게 보여 준다.
DISK_WARN = 0.9
_RECENT_FAILS = 10
_TOP_USERS = 5


def _bad(message):
  return HTTPStatus.BAD_REQUEST, {"error": str(message)}


# ---- 내 설정 ---------------------------------------------------------


def me_payload(app, user) -> dict:
  """내 정보, 내 선수, 저장 공간, 곧 지워질 내 영상."""
  store = app.store
  videos = [
    retention.describe(v) for v in store.uploaded_videos(user["id"])
  ]
  return {
    "user": user,
    "players": store.my_players(user["id"]),
    "space": app.uploads.space(user),
    "soon": [v for v in videos if v["soon"]],
    # 내 선수를 고를 때 쓰는 팀과 로스터
    "teams": app.uploads.saved_teams(user),
  }


# ---- 관리자: 사용자 --------------------------------------------------


def _users_payload(app) -> dict:
  store = app.store
  used = store.storage_by_user()
  pending = store.invites()
  return {
    "users": [
      {
        **u, "used_bytes": used.get(u["id"], 0),
        "invite_expires": pending.get(u["id"]),
      }
      for u in store.users()
    ],
    "defaults": {
      role: {"retention_days": days, "quota_gb": quota}
      for role, (days, quota) in ROLE_DEFAULTS.items()
    },
  }


def _limits(data) -> dict:
  """요청에 든 보관 기간·저장 한도. 들어 있는 것만 돌려준다."""
  found = {}
  for key in ("retention_days", "quota_gb"):
    if key in data:
      found[key] = data[key]
  return found


def _create_user(app, data):
  store = app.store
  role = data.get("role") or "parent"
  days, quota = ROLE_DEFAULTS.get(role, (None, None))
  limits = {"retention_days": days, "quota_gb": quota, **_limits(data)}
  # 비밀번호는 초대 주소에서 본인이 정한다. 그때까지는 아무도 모르는
  # 값을 넣어 둔다.
  user_id = store.add_user(
    str(data.get("email") or ""), str(data.get("name") or ""),
    secrets.token_urlsafe(24), role, status=INVITED,
  )
  try:
    store.update_user(
      user_id, name=data.get("name"), **limits
    )
  except StoreError:
    # 값이 맞지 않으면 반쯤 만든 사용자를 남기지 않는다.
    store.delete_invited_user(user_id)
    raise
  return OK, {
    "user": store.user(user_id), "invite": store.create_invite(user_id),
  }


def _expiring_if(app, user_id, days) -> dict:
  """보관 기간을 days로 바꾸면 곧바로 지워질 영상 수와 크기."""
  now = time.time()
  hit = [
    v for v in app.store.uploaded_videos(user_id)
    if (retention.delete_at(v, days) or now + 1) <= now
    and (retention.delete_at(v) or now + 1) > now
  ]
  return {"count": len(hit), "bytes": sum(v["video_bytes"] for v in hit)}


def _update_user(app, user_id, data):
  store = app.store
  old = store.user(user_id)
  if old is None:
    return _MISSING
  limits = _limits(data)
  changed = "retention_days" in limits \
    and limits["retention_days"] != old["retention_days"]
  # 앞으로 올리는 영상부터 적용하려면 이미 올린 영상의 날짜를 묶어
  # 둔다. 바꾸기 전의 날짜를 먼저 알아 둔다.
  plan = retention.freeze_plan(store, user_id) \
    if changed and not data.get("apply_existing") else []
  store.update_user(
    user_id, name=data.get("name"), email=data.get("email"),
    role=data.get("role"), status=data.get("status"),
    retention_days=limits.get("retention_days", KEEP),
    quota_gb=limits.get("quota_gb", KEEP),
  )
  retention.freeze(store, plan)
  if changed and data.get("apply_existing"):
    retention.sweep(store, app.uploads.root / "videos")
  return OK, {"user": store.user(user_id)}


# ---- 관리자: 운영 ----------------------------------------------------


def _ops_payload(app, user) -> dict:
  store = app.store
  jobs = app.jobs_payload(user)["jobs"]
  disk = shutil.disk_usage(app.uploads.root)
  videos = [retention.describe(v) for v in store.uploaded_videos()]
  used = store.storage_by_user()
  users = sorted(
    (u for u in store.users() if used.get(u["id"])),
    key=lambda u: -used[u["id"]],
  )
  return {
    "queue": [j for j in jobs if j["status"] in ACTIVE],
    "failed": [
      j for j in reversed(jobs) if j["status"] in (FAILED, CANCELED)
    ][:_RECENT_FAILS],
    "disk": {
      "used_bytes": disk.used, "total_bytes": disk.total,
      "free_bytes": disk.free,
      "warn": disk.used / disk.total >= DISK_WARN,
    },
    "soon": sorted(
      (v for v in videos if v["soon"]), key=lambda v: v["delete_at"]
    ),
    "videos": len(videos),
    "top_users": [
      {
        "name": u["name"], "used_bytes": used[u["id"]],
        "quota_gb": u["quota_gb"],
      }
      for u in users[:_TOP_USERS]
    ],
    "extend_days": retention.EXTEND_SEC // retention.DAY,
  }


def _video(app, match_id):
  for video in app.store.uploaded_videos():
    if video["id"] == match_id:
      return video
  return None


# ---- 주소별 처리 -----------------------------------------------------


def get(app, user, path):
  """GET 요청. user는 로그인한 사용자(없으면 None)."""
  found = re.fullmatch(r"/api/invite/([\w-]{10,80})", path)
  if found:
    invited = app.store.invite_user(found.group(1))
    if invited is None:
      return HTTPStatus.NOT_FOUND, {
        "error": "쓸 수 없는 초대 주소입니다. 관리자에게 새 주소를"
        " 받으세요.",
      }
    return OK, {"name": invited["name"], "email": invited["email"]}
  if user is None:
    return None
  if path == "/api/me":
    return OK, me_payload(app, user)
  if not path.startswith("/api/admin/"):
    return None
  if user["role"] != "admin":
    return _DENIED
  if path == "/api/admin/users":
    return OK, _users_payload(app)
  if path == "/api/admin/ops":
    return OK, _ops_payload(app, user)
  return _MISSING


def post(app, user, path, data, token=None):
  """POST 요청. user는 로그인한 사용자(없으면 None)."""
  store = app.store
  try:
    found = re.fullmatch(r"/api/invite/([\w-]{10,80})", path)
    if found:
      store.accept_invite(found.group(1), data.get("password") or "")
      return OK, {}
    if user is None:
      return None
    if path == "/api/me":
      store.update_user(user["id"], name=data.get("name") or "")
      return OK, {"user": store.user(user["id"])}
    if path == "/api/me/password":
      store.change_password(
        user["id"], data.get("current") or "", data.get("new") or "",
        keep_token=token,
      )
      return OK, {}
    if path == "/api/me/players":
      store.add_my_player(
        user["id"], data.get("team"), data.get("number"), data.get("name")
      )
      return OK, {"players": store.my_players(user["id"])}
    found = re.fullmatch(r"/api/me/players/(\d+)/remove", path)
    if found:
      store.remove_my_player(user["id"], int(found.group(1)))
      return OK, {"players": store.my_players(user["id"])}
    if not path.startswith("/api/admin/"):
      return None
    if user["role"] != "admin":
      return _DENIED
    if path == "/api/admin/users":
      return _create_user(app, data)
    found = re.fullmatch(r"/api/admin/users/(\d+)(/invite|/preview)?", path)
    if found:
      user_id = int(found.group(1))
      if store.user(user_id) is None:
        return _MISSING
      if found.group(2) == "/invite":
        return OK, {"invite": store.create_invite(user_id)}
      if found.group(2) == "/preview":
        return OK, _expiring_if(app, user_id, data.get("retention_days"))
      return _update_user(app, user_id, data)
    found = re.fullmatch(r"/api/admin/jobs/(\d+)/front", path)
    if found:
      if not store.move_job_to_front(int(found.group(1))):
        return _bad("대기 중인 분석이 아닙니다.")
      return OK, {}
    found = re.fullmatch(
      r"/api/admin/videos/([\w-]{1,80})/(extend|delete)", path
    )
    if found:
      video = _video(app, found.group(1))
      if video is None:
        return _MISSING
      if found.group(2) == "extend":
        return OK, {"delete_at": retention.extend(store, video)}
      if not retention.remove_video(
        store, video, app.uploads.root / "videos"
      ):
        return _bad(
          "분석 중이거나 재생용 사본을 만드는 중인 영상은 지울 수"
          " 없습니다."
        )
      return OK, {}
    return _MISSING
  except StoreError as e:
    return _bad(e)
