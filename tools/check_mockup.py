"""목업 화면을 실제로 눌러 가며 확인한다."""
import sys
from pathlib import Path
from playwright.sync_api import sync_playwright

url = Path(sys.argv[1]).resolve().as_uri()
out = Path(sys.argv[2])
problems = []
with sync_playwright() as pw:
  # 설치된 Chrome을 쓴다(브라우저를 따로 받지 않는다).
  browser = pw.chromium.launch(channel="chrome", headless=True)
  page = browser.new_page(viewport={"width": 1440, "height": 900})
  errors = []
  page.on("console", lambda m: m.type == "error" and errors.append(m.text))
  page.on("pageerror", lambda e: errors.append(str(e)))
  page.goto(url)
  tabs = page.locator("#tabs button[data-page]")
  count = tabs.count()
  for i in range(count):
    tab = tabs.nth(i)
    name = tab.inner_text()
    tab.click()
    shown = page.locator("section.page:visible")
    if shown.count() != 1:
      problems.append(f"{name}: 보이는 화면이 {shown.count()}개")
      continue
    pid = shown.first.get_attribute("id")
    if pid != tab.get_attribute("data-page"):
      problems.append(f"{name}: 다른 화면 {pid}가 보임")
    row = {}
    for view in ("both", "phone", "desk"):
      page.locator(f'#view button[data-view="{view}"]').click()
      row[view] = (
        page.locator(f"#{pid} .shot.phone:visible").count(),
        page.locator(f"#{pid} .shot.wide:visible").count(),
      )
    phones, wides = row["both"]
    if not phones or not wides:
      problems.append(f"{name}: 휴대폰 {phones}장, PC {wides}장")
    if row["phone"] != (phones, 0) or row["desk"] != (0, wides):
      problems.append(f"{name}: 보기 전환이 맞지 않음 {row}")
    # 그림이 틀 밖으로 넘치는지(가로로 잘리는 내용)
    over = page.evaluate(
      """(id) => [...document.querySelectorAll('#' + id + ' .screen')]
        .filter(e => e.scrollWidth > e.clientWidth + 2).length""", pid)
    if over:
      problems.append(f"{name}: 틀 밖으로 넘치는 그림 {over}개")
    page.locator('#view button[data-view="both"]').click()
    print(f"{name}: 휴대폰 {phones}장, PC {wides}장")
  # 좁은 화면(휴대폰 폭)에서 목업 파일 자체가 열리는지
  small = browser.new_page(viewport={"width": 390, "height": 844})
  small.goto(url + "#p7")
  small.locator('#view button[data-view="phone"]').click()
  small.screenshot(path=str(out / "narrow_p7.png"))
  page.locator('#tabs button[data-page="p8"]').click()
  page.screenshot(path=str(out / "pw_p8.png"), full_page=True)
  browser.close()
print("콘솔 오류:", errors or "없음")
print("문제:", problems or "없음")
