// 모든 화면이 함께 쓰는 것: 서버 요청, 시각 표시, 위쪽 띠.

const $ = (id) => document.getElementById(id);

// 서버에 요청한다. body를 주면 POST다. 로그인이 풀렸으면 로그인으로.
async function api(path, body) {
  const options = body === undefined ? {} : {
    method: "POST",
    headers: {
      "Content-Type": "application/json", "X-Requested-With": "fetch",
    },
    body: JSON.stringify(body),
  };
  const response = await fetch(path, options);
  const data = await response.json().catch(() => ({}));
  if (response.status === 401 && !path.endsWith("/login")) {
    location.href = "/login";
    throw new Error("로그인이 필요합니다.");
  }
  if (!response.ok) throw new Error(data.error || "요청하지 못했습니다.");
  return data;
}

// 초 → "12:34" (한 시간이 넘으면 "1:02:03")
function clock(sec) {
  const total = Math.max(0, Math.floor(sec));
  const h = Math.floor(total / 3600);
  const m = Math.floor((total % 3600) / 60);
  const s = total % 60;
  const two = (n) => (n < 10 ? "0" : "") + n;
  return (h ? h + ":" + two(m) : m) + ":" + two(s);
}

// 초 → "6분 12초"
function span(sec) {
  const total = Math.round(sec);
  const m = Math.floor(total / 60);
  return (m ? m + "분 " : "") + (total % 60) + "초";
}

function el(tag, attrs, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(attrs || {})) {
    if (key === "class") node.className = value;
    else if (key.startsWith("on")) node.addEventListener(key.slice(2), value);
    else if (value !== null && value !== undefined) node.setAttribute(key, value);
  }
  for (const child of children.flat()) {
    if (child !== null && child !== undefined && child !== false) {
      node.append(child);
    }
  }
  return node;
}

// 칸의 내용을 바꾼다. 목록은 펼치고, 없는 것(false, null)은 뺀다.
// (replaceChildren은 목록이나 false를 글자로 바꿔 넣는다.)
function fill(node, ...children) {
  node.replaceChildren(...children.flat(Infinity).filter((child) =>
    child !== null && child !== undefined && child !== false));
}

// 경기 영상의 주소. 화질은 이 브라우저에 기억해 둔 값(auto, orig,
// play)을 쓴다. auto면 서버가 고른다: 작은 화면이거나 원본을
// 브라우저가 못 열 만하면 재생용 사본, 아니면 원본.
function videoQuality() {
  try {
    return localStorage.getItem("quality") || "auto";
  } catch (error) {
    return "auto";
  }
}

function videoSrc(matchId, quality) {
  const small = matchMedia("(max-width: 700px), (pointer: coarse)").matches;
  return "/api/matches/" + matchId + "/video?q="
    + (quality || videoQuality()) + (small ? "&small=1" : "");
}

const ROLE = { admin: "관리자", coach: "코치", parent: "학부모" };

// 날짜 시각(초) → "12.22"
function dayOf(sec) {
  const d = new Date(sec * 1000);
  const two = (n) => (n < 10 ? "0" : "") + n;
  return two(d.getMonth() + 1) + "." + two(d.getDate());
}

function gb(bytes) {
  return (bytes / (1 << 30)).toFixed(bytes < (1 << 30) ? 2 : 1) + "GB";
}

let ME = null;  // /api/me의 답: 내 정보, 내 선수, 저장 공간

// 위쪽 띠의 계정 그림과 메뉴. 로그인한 사용자를 돌려준다.
async function setupTop() {
  ME = await api("/api/me");
  const user = ME.user;
  const avatar = $("avatar");
  if (avatar) {
    avatar.before(el("a", { class: "jobchip", id: "jobchip", href: "/jobs",
      hidden: "" }));
    pollJobs();
    avatar.textContent = user.name.slice(0, 1);
    avatar.addEventListener("click", () => {
      const old = document.querySelector(".menu");
      if (old) { old.remove(); return; }
      document.body.append(el("div", { class: "menu" },
        el("div", { class: "who" }, user.name + " · " + ROLE[user.role],
          el("br"), user.email),
        el("a", { class: "act", href: "/settings" }, "내 설정"),
        user.role === "admin" && el("a", { class: "act",
          href: "/admin/users" }, "관리자 화면"),
        el("div", { class: "act", onclick: async () => {
          await api("/api/logout", {});
          location.href = "/login";
        } }, "로그아웃")));
    });
  }
  return user;
}

// ---- 분석 진행 상황 (P6) ----------------------------------------------

const JOB_STATUS = {
  queued: "대기", running: "분석 중", done: "완료", failed: "실패",
  canceled: "취소됨",
};
const JOB_STAGE = {
  tracking: "사람 찾기·추적", grouping: "팀·번호·사람 묶기",
};
const JOB_POLL_MS = 3000;
const jobWatchers = [];
let jobsNow = null;

function activeJobs(data) {
  return data.jobs.filter((j) => j.status === "queued"
    || j.status === "running");
}

// 분석 한 줄에 보일 말: "분석 중 63% · 약 4분 남음"
function jobLine(job) {
  if (job.status === "running") {
    return "분석 중 " + job.percent + "% · "
      + (JOB_STAGE[job.stage] || "") + " · 약 "
      + span(Math.max(job.remaining_sec, 1)) + " 남음";
  }
  if (job.status === "queued") {
    return "대기 " + (job.position - 1 > 0 ? "(앞에 " + (job.position - 1)
      + "건)" : "") + " · 약 " + span(job.wait_sec + job.remaining_sec)
      + " 뒤 끝남";
  }
  if (job.status === "failed") return "실패: " + (job.error || "");
  return JOB_STATUS[job.status];
}

function jobBar(job) {
  return el("div", { class: "bar" },
    el("i", { style: "width:" + (job.status === "running" ? job.percent
      : 0) + "%" }));
}

// 진행 상황을 주기적으로 받아 위쪽 띠에 보이고, 화면에도 알려 준다.
// 화면은 watchJobs(함수)로 받는다.
function watchJobs(callback) {
  jobWatchers.push(callback);
  if (jobsNow) callback(jobsNow);
}

async function pollJobs() {
  if (!document.hidden) {
    try {
      jobsNow = await api("/api/jobs");
      const chip = $("jobchip");
      const active = activeJobs(jobsNow);
      const running = active.find((j) => j.status === "running");
      if (chip) {
        chip.hidden = !active.length;
        chip.textContent = running
          ? "분석 중 " + active.length + "건 · " + running.percent + "%"
          : "대기 " + active.length + "건";
      }
      for (const callback of jobWatchers) callback(jobsNow);
    } catch (error) {
      // 잠깐 끊긴 것은 다음 차례에 다시 받는다.
    }
  }
  setTimeout(pollJobs, JOB_POLL_MS);
}
