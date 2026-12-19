"""웹 화면의 저장소: 사용자, 로그인, 경기, 분석, 공유, 수정 이력.

SQLite 파일 하나(기본 data/web/app.db)에 둔다. 분석 결과 자체
(m5_result.json)와 직접 지정 내용(edits.json)은 여기 넣지 않고 결과
폴더에 그대로 둔다. 여기에는 그 폴더의 위치와 요약만 적는다.

비밀번호는 그대로 저장하지 않는다. 소금을 넣은 scrypt 값만 둔다.
로그인 표(세션 값)도 그대로 두지 않고 SHA-256 값만 둔다.
"""

import hashlib
import hmac
import json
import secrets
import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Optional

ROLES = ("admin", "coach", "parent")
PERMS = ("view", "edit")
# 로그인 유지 시간(초)
SESSION_SEC = 14 * 24 * 3600
# 비밀번호를 이만큼 틀리면
MAX_FAILS = 5
# 이 시간(초) 동안 로그인을 막는다
LOCK_SEC = 600
MIN_PASSWORD = 8
# 한 사람이 동시에 줄 세울 수 있는 분석 수(대기 + 분석 중)
MAX_ACTIVE_JOBS = 3
# 분석할 구간의 최소 길이(초)
MIN_RANGE_SEC = 10.0
# 분석의 상태. 앞의 둘이 "끝나지 않은" 상태다.
QUEUED, RUNNING, DONE, FAILED, CANCELED = (
  "queued", "running", "done", "failed", "canceled"
)
ACTIVE = (QUEUED, RUNNING)
# 역할별 기본값: (영상 보관 기간(일), 저장 한도(GB)). 예시 값이다.
# 보관 기간 None은 "지우지 않음", 0은 "확인이 끝나면 지움"이다.
ROLE_DEFAULTS = {
  "coach": (90, 200.0), "parent": (30, 20.0), "admin": (None, None),
}
# 초대 주소를 쓸 수 있는 기간(초)
INVITE_SEC = 7 * 24 * 3600
# 사용자의 상태: 사용 중, 초대 중(비밀번호를 아직 안 정함), 중지
ACTIVE_USER, INVITED, SUSPENDED = "active", "invited", "suspended"
# "값을 주지 않았다"는 표시(None은 "지우지 않음" 같은 뜻이 있어서)
KEEP = object()
# 나중에 더한 칸: 표 → {이름: 형식}
_MORE_COLUMNS = {
  # 마지막으로 로그인한 시각
  "users": {"last_login": "real"},
  # video_bytes: 화면에서 올린 영상의 크기. 명령으로 등록한 경기는
  # 비어 있고 저장 공간 계산과 자동 삭제에서 빠진다.
  # video_keep_until: 이 영상만 따로 정한 지워지는 시각.
  # video_deleted: 영상을 지운 시각.
  # playback: 재생용 사본의 상태(비어 있으면 아직 안 만들었다).
  # playback_bytes: 사본의 크기.
  # video_plain: 원본을 브라우저가 그대로 재생할 만한가(1/0).
  "matches": {
    "video_bytes": "integer", "video_keep_until": "real",
    "video_deleted": "real", "playback": "text",
    "playback_bytes": "integer", "video_plain": "integer",
  },
  # 대기 순서를 앞당길 때 쓰는 값(작을수록 먼저)
  "analyses": {"priority": "real"},
}
# 나중에 더한 analyses 표의 칸: 이름 → 형식
_ANALYSIS_COLUMNS = {
  "user_id": "integer",   # 분석을 시킨 사람
  "progress": "text",     # {"done", "total", "stage"} (JSON)
  "error": "text",        # 실패 사유
  "started": "real",      # 분석을 시작한 시각
  "finished": "real",     # 끝난 시각
}

_SCHEMA = """
create table if not exists users (
  id integer primary key,
  email text not null unique,
  name text not null,
  role text not null,
  pw_salt blob not null,
  pw_hash blob not null,
  status text not null default 'active',
  retention_days integer,
  quota_gb real,
  fail_count integer not null default 0,
  locked_until real not null default 0,
  created real not null
);
create table if not exists sessions (
  token_hash text primary key,
  user_id integer not null references users(id),
  expires real not null
);
create table if not exists matches (
  id text primary key,
  title text not null,
  match_date text,
  competition text,
  owner_id integer not null references users(id),
  config_path text not null,
  created real not null
);
create table if not exists analyses (
  id integer primary key,
  match_id text not null references matches(id),
  start_sec real not null,
  end_sec real,
  status text not null,
  result_path text,
  summary text,
  created real not null
);
create table if not exists uploads (
  id integer primary key,
  user_id integer not null references users(id),
  name text not null,
  size integer not null,
  received integer not null default 0,
  path text not null,
  info text,
  created real not null,
  updated real not null
);
create table if not exists invites (
  token_hash text primary key,
  user_id integer not null references users(id),
  expires real not null,
  used real
);
create table if not exists my_players (
  id integer primary key,
  user_id integer not null references users(id),
  team text not null,
  number integer not null,
  name text not null default '',
  unique (user_id, team, number)
);
create table if not exists shares (
  match_id text not null references matches(id),
  user_id integer not null references users(id),
  perm text not null,
  primary key (match_id, user_id)
);
create table if not exists edit_log (
  id integer primary key,
  match_id text not null references matches(id),
  user_id integer not null references users(id),
  at real not null,
  action text not null
);
"""


class StoreError(ValueError):
  """요청을 받아들일 수 없을 때. 메시지는 사용자에게 보여 준다."""


def _hash_password(password: str, salt: bytes) -> bytes:
  return hashlib.scrypt(
    password.encode("utf-8"), salt=salt, n=2 ** 14, r=8, p=1, dklen=32
  )


def _token_hash(token: str) -> str:
  return hashlib.sha256(token.encode("utf-8")).hexdigest()


class Store:
  """저장소. 요청마다 연결을 새로 열어 스레드 사이에 나누지 않는다."""

  def __init__(self, path):
    self.path = Path(path)
    self.path.parent.mkdir(parents=True, exist_ok=True)
    with self._db() as db:
      db.executescript(_SCHEMA)
      # 예전에 만든 저장소에는 없는 칸을 더한다.
      have = {
        row["name"] for row in db.execute("pragma table_info(analyses)")
      }
      for name, kind in _ANALYSIS_COLUMNS.items():
        if name not in have:
          db.execute(f"alter table analyses add column {name} {kind}")
      for table, columns in _MORE_COLUMNS.items():
        have = {
          row["name"]
          for row in db.execute(f"pragma table_info({table})")
        }
        for name, kind in columns.items():
          if name not in have:
            db.execute(f"alter table {table} add column {name} {kind}")

  @contextmanager
  def _db(self):
    db = sqlite3.connect(self.path, timeout=10)
    db.row_factory = sqlite3.Row
    db.execute("pragma foreign_keys = on")
    try:
      yield db
      db.commit()
    finally:
      db.close()

  # ---- 사용자 --------------------------------------------------------

  def add_user(
    self, email, name, password, role="parent",
    retention_days: Optional[int] = None, quota_gb: Optional[float] = None,
    status: str = ACTIVE_USER,
  ) -> int:
    """사용자를 등록하고 번호를 돌려준다."""
    email = email.strip().lower()
    if "@" not in email:
      raise StoreError("메일 주소가 맞지 않다")
    if role not in ROLES:
      raise StoreError(f"역할은 {', '.join(ROLES)} 중 하나여야 한다")
    if len(password) < MIN_PASSWORD:
      raise StoreError(f"비밀번호는 {MIN_PASSWORD}자 이상이어야 한다")
    salt = secrets.token_bytes(16)
    try:
      with self._db() as db:
        cursor = db.execute(
          "insert into users (email, name, role, pw_salt, pw_hash,"
          " retention_days, quota_gb, created, status)"
          " values (?,?,?,?,?,?,?,?,?)",
          (
            email, name.strip(), role, salt,
            _hash_password(password, salt), retention_days, quota_gb,
            time.time(), status,
          ),
        )
        return cursor.lastrowid
    except sqlite3.IntegrityError:
      raise StoreError(f"이미 등록된 메일 주소다: {email}") from None

  def set_password(self, email, password):
    if len(password) < MIN_PASSWORD:
      raise StoreError(f"비밀번호는 {MIN_PASSWORD}자 이상이어야 한다")
    salt = secrets.token_bytes(16)
    with self._db() as db:
      done = db.execute(
        "update users set pw_salt=?, pw_hash=?, fail_count=0,"
        " locked_until=0 where email=?",
        (salt, _hash_password(password, salt), email.strip().lower()),
      ).rowcount
    if not done:
      raise StoreError(f"등록되지 않은 메일 주소다: {email}")

  def user_by_email(self, email) -> Optional[dict]:
    with self._db() as db:
      row = db.execute(
        "select * from users where email=?", (email.strip().lower(),)
      ).fetchone()
    return self._public_user(row)

  def users(self) -> list:
    with self._db() as db:
      rows = db.execute("select * from users order by id").fetchall()
    return [self._public_user(r) for r in rows]

  @staticmethod
  def _public_user(row) -> Optional[dict]:
    """밖으로 내줘도 되는 사용자 정보. 비밀번호 값은 뺀다."""
    if row is None:
      return None
    return {
      k: row[k]
      for k in (
        "id", "email", "name", "role", "status", "retention_days",
        "quota_gb", "last_login", "created",
      )
    }

  # ---- 사용자 관리 --------------------------------------------------

  def user(self, user_id) -> Optional[dict]:
    with self._db() as db:
      row = db.execute(
        "select * from users where id=?", (user_id,)
      ).fetchone()
    return self._public_user(row)

  def update_user(
    self, user_id, name=None, email=None, role=None, status=None,
    retention_days=KEEP, quota_gb=KEEP,
  ):
    """사용자 정보를 고친다. 주지 않은 값은 그대로 둔다.

    마지막 남은 관리자는 중지하거나 다른 역할로 바꿀 수 없다.
    중지하면 그 사람의 로그인을 모두 끊는다.
    """
    fields = {}
    if name is not None:
      name = " ".join(str(name).split())
      if not 0 < len(name) <= 40:
        raise StoreError("이름은 1~40자로 적어 주세요.")
      fields["name"] = name
    if email is not None:
      email = str(email).strip().lower()
      if "@" not in email or len(email) > 120:
        raise StoreError("메일 주소가 맞지 않습니다.")
      fields["email"] = email
    if role is not None:
      if role not in ROLES:
        raise StoreError("역할이 맞지 않습니다.")
      fields["role"] = role
    if status is not None:
      if status not in (ACTIVE_USER, SUSPENDED):
        raise StoreError("상태가 맞지 않습니다.")
      fields["status"] = status
    if retention_days is not KEEP:
      if retention_days is not None and (
        isinstance(retention_days, bool)
        or not isinstance(retention_days, int)
        or not 0 <= retention_days <= 3650
      ):
        raise StoreError("영상 보관 기간이 맞지 않습니다.")
      fields["retention_days"] = retention_days
    if quota_gb is not KEEP:
      if quota_gb is not None and (
        isinstance(quota_gb, bool)
        or not isinstance(quota_gb, (int, float))
        or not 0 <= quota_gb <= 100000
      ):
        raise StoreError("저장 한도가 맞지 않습니다.")
      fields["quota_gb"] = quota_gb
    if not fields:
      return
    with self._db() as db:
      old = db.execute(
        "select * from users where id=?", (user_id,)
      ).fetchone()
      if old is None:
        raise StoreError("없는 사용자입니다.")
      if old["status"] == INVITED and fields.get("status") == ACTIVE_USER:
        # 초대 중인 사람은 비밀번호를 정해야 사용 중이 된다.
        del fields["status"]
      was_admin = old["role"] == "admin" and old["status"] == ACTIVE_USER
      stays_admin = (
        fields.get("role", old["role"]) == "admin"
        and fields.get("status", old["status"]) == ACTIVE_USER
      )
      if was_admin and not stays_admin:
        others = db.execute(
          "select count(*) from users where role='admin' and status=?"
          " and id<>?", (ACTIVE_USER, user_id),
        ).fetchone()[0]
        if not others:
          raise StoreError(
            "마지막 남은 관리자는 중지하거나 역할을 바꿀 수 없습니다."
          )
      if not fields:
        return
      try:
        db.execute(
          "update users set "
          + ", ".join(f"{key}=?" for key in fields) + " where id=?",
          (*fields.values(), user_id),
        )
      except sqlite3.IntegrityError:
        raise StoreError("이미 등록된 메일 주소입니다.") from None
      if fields.get("status") == SUSPENDED:
        db.execute("delete from sessions where user_id=?", (user_id,))

  def change_password(self, user_id, current, new, keep_token=None):
    """로그인한 사람이 자기 비밀번호를 바꾼다. 다른 기기의 로그인은
    끊는다."""
    if len(str(new)) < MIN_PASSWORD:
      raise StoreError(f"비밀번호는 {MIN_PASSWORD}자 이상이어야 합니다.")
    with self._db() as db:
      row = db.execute(
        "select * from users where id=?", (user_id,)
      ).fetchone()
      if row is None or not hmac.compare_digest(
        _hash_password(str(current), row["pw_salt"]), row["pw_hash"]
      ):
        raise StoreError("지금 비밀번호가 맞지 않습니다.")
      salt = secrets.token_bytes(16)
      db.execute(
        "update users set pw_salt=?, pw_hash=? where id=?",
        (salt, _hash_password(str(new), salt), user_id),
      )
      db.execute(
        "delete from sessions where user_id=? and token_hash<>?",
        (user_id, _token_hash(keep_token) if keep_token else ""),
      )

  def delete_invited_user(self, user_id):
    """등록하다 만 사용자를 지운다. 초대 중인 사람만 지울 수 있다."""
    with self._db() as db:
      db.execute("delete from invites where user_id=?", (user_id,))
      db.execute(
        "delete from users where id=? and status=?", (user_id, INVITED)
      )

  def storage_by_user(self) -> dict:
    """사용자 번호 → 올린 영상의 크기 합(바이트)."""
    with self._db() as db:
      return {
        row[0]: row[1]
        for row in db.execute(
          "select owner_id, coalesce(sum(video_bytes), 0) from matches"
          " where video_deleted is null group by owner_id"
        )
      }

  # ---- 초대 주소 ----------------------------------------------------

  def create_invite(self, user_id, now: Optional[float] = None) -> str:
    """초대 주소에 넣을 값을 새로 만든다. 전에 만든 것은 못 쓰게 된다.

    저장소에는 그 값의 해시만 둔다. 한 번만 쓸 수 있고 INVITE_SEC 뒤에
    못 쓰게 된다.
    """
    now = time.time() if now is None else now
    token = secrets.token_urlsafe(24)
    with self._db() as db:
      db.execute("delete from invites where user_id=?", (user_id,))
      db.execute(
        "insert into invites (token_hash, user_id, expires)"
        " values (?,?,?)", (_token_hash(token), user_id, now + INVITE_SEC),
      )
    return token

  def invites(self, now: Optional[float] = None) -> dict:
    """사용자 번호 → 아직 쓸 수 있는 초대의 끝나는 시각."""
    now = time.time() if now is None else now
    with self._db() as db:
      return {
        row["user_id"]: row["expires"]
        for row in db.execute(
          "select user_id, expires from invites where used is null"
          " and expires>?", (now,),
        )
      }

  def invite_user(self, token, now: Optional[float] = None):
    """초대 주소의 주인. 없거나 썼거나 기한이 지났으면 None."""
    now = time.time() if now is None else now
    with self._db() as db:
      row = db.execute(
        "select u.* from invites i join users u on u.id = i.user_id"
        " where i.token_hash=? and i.used is null and i.expires>?"
        " and u.status<>?",
        (_token_hash(str(token)), now, SUSPENDED),
      ).fetchone()
    return self._public_user(row)

  def accept_invite(self, token, password, now: Optional[float] = None):
    """초대 주소로 비밀번호를 정한다. 초대 중이던 사람은 사용 중이
    된다. 그 사람의 다른 로그인은 끊는다."""
    now = time.time() if now is None else now
    user = self.invite_user(token, now)
    if user is None:
      raise StoreError(
        "쓸 수 없는 초대 주소입니다. 관리자에게 새 주소를 받으세요."
      )
    if len(str(password)) < MIN_PASSWORD:
      raise StoreError(f"비밀번호는 {MIN_PASSWORD}자 이상이어야 합니다.")
    salt = secrets.token_bytes(16)
    with self._db() as db:
      db.execute(
        "update users set pw_salt=?, pw_hash=?, status=?, fail_count=0,"
        " locked_until=0 where id=?",
        (salt, _hash_password(str(password), salt), ACTIVE_USER,
         user["id"]),
      )
      db.execute(
        "update invites set used=? where token_hash=?",
        (now, _token_hash(str(token))),
      )
      db.execute("delete from sessions where user_id=?", (user["id"],))
    return user

  # ---- 내 선수 ------------------------------------------------------

  def my_players(self, user_id) -> list:
    with self._db() as db:
      return [
        dict(row) for row in db.execute(
          "select id, team, number, name from my_players where user_id=?"
          " order by id", (user_id,),
        )
      ]

  def add_my_player(self, user_id, team, number, name=""):
    team = " ".join(str(team or "").split())
    name = " ".join(str(name or "").split())
    if not 0 < len(team) <= 40 or len(name) > 40:
      raise StoreError("팀 이름과 선수 이름을 확인해 주세요.")
    if isinstance(number, bool) or not isinstance(number, int) \
        or not 0 <= number <= 99:
      raise StoreError("등번호는 0~99의 숫자입니다.")
    try:
      with self._db() as db:
        db.execute(
          "insert into my_players (user_id, team, number, name)"
          " values (?,?,?,?)", (user_id, team, number, name),
        )
    except sqlite3.IntegrityError:
      raise StoreError("이미 등록한 선수입니다.") from None

  def remove_my_player(self, user_id, player_id):
    with self._db() as db:
      db.execute(
        "delete from my_players where id=? and user_id=?",
        (player_id, user_id),
      )

  # ---- 올린 영상의 보관 ---------------------------------------------

  def uploaded_videos(self, owner_id=None) -> list:
    """화면에서 올렸고 아직 지우지 않은 영상들.

    명령으로 등록한 경기의 영상(video_bytes가 비어 있다)은 사용자가
    따로 가진 파일이므로 여기에 넣지 않는다.
    """
    query = (
      "select m.id, m.title, m.created, m.config_path, m.video_bytes,"
      " m.video_keep_until, m.owner_id, m.playback,"
      " u.name as owner_name,"
      " u.retention_days from matches m join users u on u.id = m.owner_id"
      " where m.video_bytes is not null and m.video_deleted is null"
    )
    with self._db() as db:
      if owner_id is None:
        rows = db.execute(query + " order by m.created").fetchall()
      else:
        rows = db.execute(
          query + " and m.owner_id=? order by m.created", (owner_id,)
        ).fetchall()
      videos = []
      for row in rows:
        video = dict(row)
        states = [
          r[0] for r in db.execute(
            "select status from analyses where match_id=?", (row["id"],)
          )
        ]
        video["analyzed"] = DONE in states
        # 분석 중이거나 재생용 사본을 만드는 중이면 지우지 않는다.
        video["busy"] = any(s in ACTIVE for s in states) \
          or row["playback"] == "running"
        videos.append(video)
    return videos

  def set_video(self, match_id, keep_until=KEEP, deleted=KEEP):
    fields = {}
    if keep_until is not KEEP:
      fields["video_keep_until"] = keep_until
    if deleted is not KEEP:
      fields["video_deleted"] = deleted
    if fields:
      with self._db() as db:
        db.execute(
          "update matches set "
          + ", ".join(f"{key}=?" for key in fields) + " where id=?",
          (*fields.values(), match_id),
        )

  # ---- 재생용 사본 -------------------------------------------------

  def playback(self, match_id) -> dict:
    """사본 상태: {"playback", "playback_bytes", "video_plain"}."""
    with self._db() as db:
      row = db.execute(
        "select playback, playback_bytes, video_plain from matches"
        " where id=?", (match_id,),
      ).fetchone()
    if row is None:
      return {"playback": None, "playback_bytes": None, "video_plain": 1}
    return dict(row)

  def playback_todo(self) -> Optional[dict]:
    """사본을 아직 만들지 않은 경기 하나(먼저 등록한 것부터)."""
    with self._db() as db:
      row = db.execute(
        "select id, config_path from matches where playback is null"
        " and video_deleted is null order by created limit 1"
      ).fetchone()
    return dict(row) if row else None

  def set_playback(self, match_id, status, size=None, plain=None):
    with self._db() as db:
      db.execute(
        "update matches set playback=?, playback_bytes=?,"
        " video_plain=? where id=?",
        (status, size, None if plain is None else int(plain), match_id),
      )

  def reset_playback_running(self):
    with self._db() as db:
      db.execute(
        "update matches set playback=null where playback='running'"
      )

  # ---- 로그인 --------------------------------------------------------

  def login(self, email, password, now: Optional[float] = None) -> dict:
    """로그인한다. {"token", "user"}를 돌려준다.

    틀리면 StoreError. 메일과 비밀번호 중 어느 쪽이 틀렸는지는
    알려 주지 않는다. MAX_FAILS번 틀리면 LOCK_SEC 동안 막는다.
    """
    now = time.time() if now is None else now
    wrong = "메일 주소나 비밀번호가 맞지 않습니다."
    with self._db() as db:
      row = db.execute(
        "select * from users where email=?",
        (str(email).strip().lower(),),
      ).fetchone()
      if row is None:
        # 없는 계정도 같은 시간이 걸리게 한 번 계산한다.
        _hash_password(str(password), b"0" * 16)
        raise StoreError(wrong)
      if row["locked_until"] > now:
        minutes = int((row["locked_until"] - now) // 60) + 1
        raise StoreError(
          f"여러 번 틀려 로그인이 막혔습니다. {minutes}분 뒤에 다시"
          " 해 주세요."
        )
      good = hmac.compare_digest(
        _hash_password(str(password), row["pw_salt"]), row["pw_hash"]
      )
      if not good:
        fails = row["fail_count"] + 1
        locked = now + LOCK_SEC if fails >= MAX_FAILS else 0
        db.execute(
          "update users set fail_count=?, locked_until=? where id=?",
          (0 if locked else fails, locked, row["id"]),
        )
        db.commit()
        if locked:
          raise StoreError(
            f"{MAX_FAILS}번 틀려 {LOCK_SEC // 60}분 동안 로그인할 수"
            " 없습니다."
          )
        raise StoreError(f"{wrong} ({fails}/{MAX_FAILS})")
      if row["status"] == INVITED:
        raise StoreError(
          "받은 초대 주소에서 비밀번호를 먼저 정해 주세요."
        )
      if row["status"] != ACTIVE_USER:
        raise StoreError(
          "사용이 중지된 계정입니다. 관리자에게 문의하세요."
        )
      token = secrets.token_urlsafe(32)
      db.execute(
        "update users set fail_count=0, last_login=? where id=?",
        (now, row["id"]),
      )
      db.execute("delete from sessions where expires < ?", (now,))
      db.execute(
        "insert into sessions values (?,?,?)",
        (_token_hash(token), row["id"], now + SESSION_SEC),
      )
      return {"token": token, "user": self._public_user(row)}

  def session_user(self, token, now: Optional[float] = None):
    """로그인 표의 주인. 없거나 기한이 지났으면 None."""
    if not token:
      return None
    now = time.time() if now is None else now
    with self._db() as db:
      row = db.execute(
        "select u.* from sessions s join users u on u.id = s.user_id"
        " where s.token_hash=? and s.expires>? and u.status='active'",
        (_token_hash(token), now),
      ).fetchone()
    return self._public_user(row)

  def logout(self, token):
    if token:
      with self._db() as db:
        db.execute(
          "delete from sessions where token_hash=?", (_token_hash(token),)
        )

  # ---- 경기와 분석 ---------------------------------------------------

  def add_match(
    self, match_id, title, owner_id, config_path, match_date=None,
    competition=None, video_bytes=None,
  ):
    """경기를 등록한다. 이미 있으면 정보만 고친다(주인은 그대로)."""
    with self._db() as db:
      db.execute(
        "insert into matches (id, title, match_date, competition,"
        " owner_id, config_path, created, video_bytes)"
        " values (?,?,?,?,?,?,?,?)"
        " on conflict(id) do update set title=excluded.title,"
        " match_date=excluded.match_date,"
        " competition=excluded.competition,"
        " config_path=excluded.config_path",
        (
          match_id, title, match_date, competition, owner_id,
          str(config_path), time.time(), video_bytes,
        ),
      )

  def add_analysis(
    self, match_id, start_sec, end_sec, result_path, summary: dict,
    status="done",
  ) -> int:
    """분석 결과를 등록한다. 같은 결과 파일이면 고쳐 쓴다."""
    with self._db() as db:
      old = db.execute(
        "select id from analyses where match_id=? and result_path=?",
        (match_id, str(result_path)),
      ).fetchone()
      values = (
        start_sec, end_sec, status, json.dumps(summary, ensure_ascii=False),
        time.time(),
      )
      if old:
        db.execute(
          "update analyses set start_sec=?, end_sec=?, status=?,"
          " summary=?, created=? where id=?",
          values + (old["id"],),
        )
        return old["id"]
      return db.execute(
        "insert into analyses (start_sec, end_sec, status, summary,"
        " created, match_id, result_path) values (?,?,?,?,?,?,?)",
        values + (match_id, str(result_path)),
      ).lastrowid

  def _perm(self, db, match, user) -> Optional[str]:
    """이 사용자가 경기에 가진 권한: owner / edit / view / None."""
    if match["owner_id"] == user["id"] or user["role"] == "admin":
      return "owner"
    row = db.execute(
      "select perm from shares where match_id=? and user_id=?",
      (match["id"], user["id"]),
    ).fetchone()
    return row["perm"] if row else None

  def _match_dict(self, db, match, user, perm) -> dict:
    owner = db.execute(
      "select name from users where id=?", (match["owner_id"],)
    ).fetchone()
    analyses = [
      {
        "id": a["id"],
        "start_sec": a["start_sec"],
        "end_sec": a["end_sec"],
        "status": a["status"],
        "created": a["created"],
        "summary": json.loads(a["summary"] or "{}"),
        "result_path": a["result_path"],
        "progress": json.loads(a["progress"] or "{}"),
        "error": a["error"],
        "started": a["started"],
        "finished": a["finished"],
      }
      for a in db.execute(
        "select * from analyses where match_id=? order by created desc,"
        " id desc",
        (match["id"],),
      )
    ]
    return {
      "id": match["id"],
      "title": match["title"],
      "match_date": match["match_date"],
      "competition": match["competition"],
      "config_path": match["config_path"],
      "owner_name": owner["name"],
      "mine": match["owner_id"] == user["id"],
      "perm": perm,
      "analyses": analyses,
    }

  def matches_for(self, user) -> list:
    """이 사용자에게 보이는 경기: 올린 것, 공유받은 것(관리자는 전부)."""
    with self._db() as db:
      rows = db.execute(
        "select * from matches order by match_date desc, created desc"
      ).fetchall()
      found = []
      for match in rows:
        perm = self._perm(db, match, user)
        if perm:
          found.append(self._match_dict(db, match, user, perm))
    return found

  def match_for(self, match_id, user) -> Optional[dict]:
    """경기 하나. 없거나 볼 권한이 없으면 None(둘을 구별하지 않는다)."""
    with self._db() as db:
      match = db.execute(
        "select * from matches where id=?", (match_id,)
      ).fetchone()
      if match is None:
        return None
      perm = self._perm(db, match, user)
      if perm is None:
        return None
      return self._match_dict(db, match, user, perm)

  def delete_match(self, match_id) -> list:
    """경기와 그 분석·공유·수정 기록을 지운다.

    지운 분석의 번호 목록을 돌려준다(결과 파일은 부르는 쪽이
    지운다). 돌고 있거나 기다리는 분석이 있으면 StoreError.
    """
    with self._db() as db:
      rows = db.execute(
        "select id, status from analyses where match_id=?",
        (match_id,),
      ).fetchall()
      if any(r["status"] in ACTIVE for r in rows):
        raise StoreError(
          "분석 중인 경기는 지울 수 없습니다. 먼저 분석을 취소해 주세요."
        )
      for table in ("analyses", "shares", "edit_log"):
        db.execute(f"delete from {table} where match_id=?", (match_id,))
      db.execute("delete from matches where id=?", (match_id,))
    return [r["id"] for r in rows]

  def set_config_path(self, match_id, config_path):
    with self._db() as db:
      db.execute(
        "update matches set config_path=? where id=?",
        (str(config_path), match_id),
      )

  def match_busy(self, match_id) -> bool:
    """이 경기에 돌고 있거나 기다리는 분석이 있는가."""
    with self._db() as db:
      rows = db.execute(
        "select status from analyses where match_id=?", (match_id,)
      ).fetchall()
    return any(r["status"] in ACTIVE for r in rows)

  # ---- 영상 올리기 --------------------------------------------------

  @staticmethod
  def _upload(row) -> Optional[dict]:
    if row is None:
      return None
    upload = dict(row)
    upload["info"] = json.loads(upload["info"] or "{}")
    return upload

  def storage_used(self, user_id) -> int:
    """이 사용자가 올린 영상의 크기 합(올리는 중인 것은 전체 크기)."""
    with self._db() as db:
      videos = db.execute(
        "select coalesce(sum(video_bytes), 0) from matches"
        " where owner_id=? and video_deleted is null", (user_id,),
      ).fetchone()[0]
      coming = db.execute(
        "select coalesce(sum(size), 0) from uploads where user_id=?",
        (user_id,),
      ).fetchone()[0]
    return videos + coming

  def find_upload(self, user_id, name, size) -> Optional[dict]:
    """같은 사람이 올리다 만 같은 파일(이름과 크기가 같은 것)."""
    with self._db() as db:
      return self._upload(db.execute(
        "select * from uploads where user_id=? and name=? and size=?",
        (user_id, name, size),
      ).fetchone())

  def add_upload(self, user_id, name, size, path_of) -> dict:
    """올리기를 등록한다. path_of(번호)가 받을 파일의 경로를 준다."""
    now = time.time()
    with self._db() as db:
      upload_id = db.execute(
        "insert into uploads (user_id, name, size, path, created,"
        " updated) values (?,?,?,?,?,?)",
        (user_id, name, size, "", now, now),
      ).lastrowid
      db.execute(
        "update uploads set path=? where id=?",
        (str(path_of(upload_id)), upload_id),
      )
    return self.upload(upload_id)

  def upload(self, upload_id) -> Optional[dict]:
    with self._db() as db:
      return self._upload(db.execute(
        "select * from uploads where id=?", (upload_id,)
      ).fetchone())

  def uploads_for(self, user_id) -> list:
    with self._db() as db:
      rows = db.execute(
        "select * from uploads where user_id=? order by id", (user_id,)
      ).fetchall()
    return [self._upload(row) for row in rows]

  def update_upload(self, upload_id, received=None, info=None):
    with self._db() as db:
      if received is not None:
        db.execute(
          "update uploads set received=?, updated=? where id=?",
          (received, time.time(), upload_id),
        )
      if info is not None:
        db.execute(
          "update uploads set info=? where id=?",
          (json.dumps(info, ensure_ascii=False), upload_id),
        )

  def delete_upload(self, upload_id):
    with self._db() as db:
      db.execute("delete from uploads where id=?", (upload_id,))

  # ---- 분석 작업 ----------------------------------------------------

  def queue_analyses(self, match_id, user, ranges, duration_sec) -> list:
    """구간들을 분석 대기 줄에 세우고 분석 번호 목록을 돌려준다.

    ranges: [(시작 초, 끝 초), ...]. 하나라도 맞지 않으면 아무것도
    세우지 않는다.
    """
    spans = []
    for item in ranges:
      try:
        start, end = float(item[0]), float(item[1])
      except (TypeError, ValueError, IndexError):
        raise StoreError("구간이 맞지 않습니다.") from None
      # 영상 끝을 조금 넘긴 값은 영상 끝으로 본다.
      end = min(end, duration_sec)
      if not 0 <= start < end:
        raise StoreError("구간이 영상 길이를 벗어났습니다.")
      if end - start < MIN_RANGE_SEC:
        raise StoreError(
          f"구간은 {MIN_RANGE_SEC:.0f}초 이상이어야 합니다."
        )
      spans.append((start, end))
    if not spans:
      raise StoreError("분석할 구간을 골라 주세요.")
    spans.sort()
    for (_, before_end), (after_start, _) in zip(spans, spans[1:]):
      if after_start < before_end:
        raise StoreError("고른 구간끼리 겹칩니다.")
    with self._db() as db:
      waiting = db.execute(
        "select count(*) from analyses where user_id=? and status in"
        " (?,?)", (user["id"], *ACTIVE),
      ).fetchone()[0]
      if user["role"] != "admin" \
          and waiting + len(spans) > MAX_ACTIVE_JOBS:
        raise StoreError(
          f"한 번에 {MAX_ACTIVE_JOBS}건까지 줄 세울 수 있습니다."
          f" (지금 {waiting}건)"
        )
      busy = db.execute(
        "select start_sec, end_sec from analyses where match_id=? and"
        " status in (?,?)", (match_id, *ACTIVE),
      ).fetchall()
      for start, end in spans:
        if any(start < b["end_sec"] and b["start_sec"] < end for b in busy):
          raise StoreError("이미 분석 중이거나 대기 중인 구간과 겹칩니다.")
      now = time.time()
      return [
        db.execute(
          "insert into analyses (match_id, start_sec, end_sec, status,"
          " created, user_id) values (?,?,?,?,?,?)",
          (match_id, start, end, QUEUED, now, user["id"]),
        ).lastrowid
        for start, end in spans
      ]

  @staticmethod
  def _job(row) -> dict:
    job = {
      k: row[k]
      for k in (
        "id", "match_id", "start_sec", "end_sec", "status", "created",
        "user_id", "error", "started", "finished", "result_path",
      )
    }
    job["progress"] = json.loads(row["progress"] or "{}")
    for key in ("title", "owner_id", "config_path", "user_name"):
      if key in row.keys():
        job[key] = row[key]
    return job

  _JOB_QUERY = (
    "select a.*, m.title, m.owner_id, m.config_path, u.name as user_name"
    " from analyses a join matches m on m.id = a.match_id"
    " left join users u on u.id = a.user_id "
  )

  def job(self, analysis_id) -> Optional[dict]:
    with self._db() as db:
      row = db.execute(
        self._JOB_QUERY + "where a.id=?", (analysis_id,)
      ).fetchone()
    return self._job(row) if row else None

  def jobs(self, recent_sec: float = 7 * 24 * 3600) -> list:
    """화면에서 시킨 분석들. 끝나지 않은 것(시작 순)과 최근에 끝난 것."""
    with self._db() as db:
      rows = db.execute(
        self._JOB_QUERY + "where a.user_id is not null and"
        " (a.status in (?,?) or a.created>?)"
        " order by coalesce(a.priority, a.id), a.id",
        (*ACTIVE, time.time() - recent_sec),
      ).fetchall()
    return [self._job(row) for row in rows]

  def next_job(self) -> Optional[dict]:
    """다음에 분석할 것(가장 먼저 줄 선 것). 없으면 None."""
    with self._db() as db:
      row = db.execute(
        self._JOB_QUERY + "where a.status=?"
        " order by coalesce(a.priority, a.id), a.id limit 1",
        (QUEUED,),
      ).fetchone()
    return self._job(row) if row else None

  def move_job_to_front(self, analysis_id) -> bool:
    """대기 중인 분석을 대기 줄의 맨 앞으로 옮긴다."""
    with self._db() as db:
      first = db.execute(
        "select min(coalesce(priority, id)) from analyses where status=?",
        (QUEUED,),
      ).fetchone()[0]
      if first is None:
        return False
      return db.execute(
        "update analyses set priority=? where id=? and status=?",
        (first - 1, analysis_id, QUEUED),
      ).rowcount > 0

  def update_job(self, analysis_id, only_if=None, **fields) -> bool:
    """분석의 상태·진행을 고친다.

    only_if: 지금 상태가 이 중 하나일 때만 고친다. 고쳤으면 True.
    (취소한 분석을 실행기가 뒤늦게 "완료"로 덮어쓰지 않게 한다.)
    """
    for key in ("progress", "summary"):
      if key in fields and fields[key] is not None:
        fields[key] = json.dumps(fields[key], ensure_ascii=False)
    names = ", ".join(f"{key}=?" for key in fields)
    where, values = "id=?", [*fields.values(), analysis_id]
    if only_if:
      where += f" and status in ({','.join('?' * len(only_if))})"
      values += list(only_if)
    with self._db() as db:
      return db.execute(
        f"update analyses set {names} where {where}", values
      ).rowcount > 0

  def requeue_running(self) -> int:
    """서버가 꺼질 때 분석 중이던 것을 다시 줄 세운다."""
    with self._db() as db:
      return db.execute(
        "update analyses set status=? where status=?", (QUEUED, RUNNING)
      ).rowcount

  def speed_factor(self, default: float) -> float:
    """영상 1초를 분석하는 데 걸린 시간(초). 최근 3건의 평균."""
    with self._db() as db:
      rows = db.execute(
        "select start_sec, end_sec, started, finished from analyses"
        " where status=? and started is not null and finished is not null"
        " and end_sec > start_sec order by finished desc limit 3",
        (DONE,),
      ).fetchall()
    rates = [
      (r["finished"] - r["started"]) / (r["end_sec"] - r["start_sec"])
      for r in rows
    ]
    return sum(rates) / len(rates) if rates else default

  # ---- 공유 ----------------------------------------------------------

  def shares(self, match_id) -> list:
    with self._db() as db:
      rows = db.execute(
        "select u.id, u.name, u.email, s.perm from shares s"
        " join users u on u.id = s.user_id where s.match_id=?"
        " order by u.name",
        (match_id,),
      ).fetchall()
    return [dict(r) for r in rows]

  def share(self, match_id, email, perm):
    """등록된 사용자에게 경기를 공유한다. perm이 None이면 거둔다."""
    with self._db() as db:
      user = db.execute(
        "select id from users where email=? and status='active'",
        (str(email).strip().lower(),),
      ).fetchone()
      match = db.execute(
        "select owner_id from matches where id=?", (match_id,)
      ).fetchone()
      if user is None or match is None:
        raise StoreError("등록된 사용자의 메일 주소가 아닙니다.")
      if user["id"] == match["owner_id"]:
        raise StoreError("경기를 올린 사람입니다.")
      if perm is None:
        db.execute(
          "delete from shares where match_id=? and user_id=?",
          (match_id, user["id"]),
        )
        return
      if perm not in PERMS:
        raise StoreError("권한은 보기만(view)이나 고치기(edit)여야 한다")
      db.execute(
        "insert into shares values (?,?,?) on conflict(match_id, user_id)"
        " do update set perm=excluded.perm",
        (match_id, user["id"], perm),
      )

  # ---- 수정 이력 -----------------------------------------------------

  def log_edit(self, match_id, user_id, action: dict):
    with self._db() as db:
      db.execute(
        "insert into edit_log (match_id, user_id, at, action)"
        " values (?,?,?,?)",
        (match_id, user_id, time.time(),
         json.dumps(action, ensure_ascii=False)),
      )

  def edit_log(self, match_id, limit=30) -> list:
    with self._db() as db:
      rows = db.execute(
        "select e.at, e.action, u.name from edit_log e"
        " join users u on u.id = e.user_id where e.match_id=?"
        " order by e.id desc limit ?",
        (match_id, limit),
      ).fetchall()
    return [
      {"at": r["at"], "name": r["name"], "action": json.loads(r["action"])}
      for r in rows
    ]
