"""Browser test of the demo website with headless Edge (Selenium).

Usage: start the server, then  python project/tests/ui_check.py [base_url] [screenshot_dir]
Checks: page loads, server status turns green, thumbnails load, Classify and Compare work, upload works,
error states show, no JavaScript console errors, no horizontal scroll on phone width. Saves screenshots.
"""
import os
import sys
import time

from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.support import expected_conditions as EC
from selenium.webdriver.support.ui import Select, WebDriverWait

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000"
SHOTS = sys.argv[2] if len(sys.argv) > 2 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "ui_screenshots")
os.makedirs(SHOTS, exist_ok=True)
results = []


def check(name, cond, detail=""):
    results.append((name, bool(cond), detail))
    print(("PASS " if cond else "FAIL ") + name + (f" — {detail}" if detail else ""))


def make(width, height):
    o = webdriver.EdgeOptions()
    o.add_argument("--headless=new")
    o.add_argument(f"--window-size={width},{height}")
    o.set_capability("ms:loggingPrefs", {"browser": "ALL"})
    return webdriver.Edge(options=o)


def click(drv, e):
    """Real mouse click after centring the element (the sticky top bar may otherwise cover it)."""
    drv.execute_script("arguments[0].scrollIntoView({block:'center', behavior:'instant'})", e)
    time.sleep(0.15)
    e.click()


def js_errors(d):
    try:
        # the 400 answer to the deliberately invalid upload is expected; everything else counts
        return [e["message"] for e in d.get_log("browser") if e["level"] == "SEVERE"
                and not ("/api/predict" in e["message"] and "status of 400" in e["message"])]
    except Exception:
        return []


d = make(1366, 900)
w = WebDriverWait(d, 60)
try:
    d.get(BASE)
    w.until(lambda x: "ok" in x.find_element(By.ID, "serverStatus").get_attribute("class"))
    check("server status shows connected", True, d.find_element(By.ID, "serverStatus").text)
    kpis = d.find_elements(By.CSS_SELECTOR, "#kpis .kpi .v")
    check("4 KPI tiles with real numbers", len(kpis) == 4 and all(k.text for k in kpis), " | ".join(k.text for k in kpis))
    w.until(lambda x: len(x.find_elements(By.CSS_SELECTOR, "#thumbs .thumb")) >= 24)
    check("24 test thumbnails load", True)
    d.execute_script("document.getElementById('demo').scrollIntoView()")
    try:
        w.until(lambda x: x.execute_script(
            "return [...document.querySelectorAll('#thumbs img')].slice(0,6).every(i=>i.complete&&i.naturalWidth>0)"))
        imgs_ok = True
    except Exception:
        imgs_ok = False
    check("thumbnail images decode", imgs_ok)
    d.save_screenshot(os.path.join(SHOTS, "1_desktop_top.png"))

    # class filter + show more
    d.execute_script("document.querySelectorAll('#classFilter .chip')[2].click()")   # glass
    w.until(lambda x: all(s.text == "glass" for s in x.find_elements(By.CSS_SELECTOR, "#thumbs .thumb span")))
    check("class filter shows only that class", True, d.find_element(By.ID, "thumbCount").text)
    d.execute_script("document.querySelectorAll('#classFilter .chip')[0].click()")
    w.until(lambda x: "of 380" in x.find_element(By.ID, "thumbCount").text)
    d.execute_script("document.getElementById('moreBtn').click()")
    w.until(lambda x: x.find_element(By.ID, "thumbCount").text.startswith("48"))
    check("show more loads the next page", True)

    # classify
    run = d.find_element(By.ID, "runBtn")
    check("Classify disabled before a photo is chosen", not run.is_enabled())
    d.execute_script("document.querySelectorAll('#thumbs .thumb')[3].click()")
    check("Classify enabled after choosing", run.is_enabled())
    d.execute_script("arguments[0].scrollIntoView({block:'start'})", d.find_element(By.ID, "demo"))
    click(d, run)
    w.until(EC.presence_of_element_located((By.CSS_SELECTOR, "#resultBody .verdict")))
    w.until(lambda x: len(x.find_elements(By.CSS_SELECTOR, "#resultBody .prob")) == 6)
    verdict = d.find_element(By.CSS_SELECTOR, "#resultBody .verdict").text
    check("prediction shown with 6 probability bars", True, verdict.replace("\n", " | "))
    check("correct/wrong badge shown for a test photo", "Correct" in verdict or "Wrong" in verdict)
    check("input and Grad-CAM images shown", len(d.find_elements(By.CSS_SELECTOR, "#resultBody .imgs img")) == 2)
    time.sleep(0.8)
    d.save_screenshot(os.path.join(SHOTS, "2_desktop_prediction.png"))

    # condition
    Select(d.find_element(By.ID, "condSel")).select_by_value("blur21")
    click(d, run)
    w.until(lambda x: "21×21" in x.find_element(By.ID, "resultBody").text)
    check("test condition is applied and explained", True)

    # compare all
    click(d, d.find_element(By.ID, "allBtn"))
    w.until(lambda x: len(x.find_elements(By.CSS_SELECTOR, "#resultBody tbody tr")) >= 1)
    n = len(d.find_elements(By.CSS_SELECTOR, "#resultBody tbody tr"))
    check("compare-all table shows every loaded model", n == len(d.find_elements(By.CSS_SELECTOR, "#modelSel option")), f"{n} rows")
    d.save_screenshot(os.path.join(SHOTS, "3_desktop_compare.png"))

    # upload: valid image, then invalid file
    Select(d.find_element(By.ID, "condSel")).select_by_value("none")
    click(d, d.find_element(By.CSS_SELECTOR, ".tab[data-tab=upload]"))
    sample = os.path.join(os.path.dirname(SHOTS), "_upload_sample.jpg")
    bad = os.path.join(os.path.dirname(SHOTS), "_not_image.jpg")
    import cv2
    import pandas as pd
    work = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "work")
    sp = pd.read_csv(os.path.join(work, "split.csv"))
    cv2.imwrite(sample, cv2.imread(os.path.join(work, sp[sp.split == "test"].path.iloc[10])))
    open(bad, "w").write("this is not an image")
    d.find_element(By.ID, "fileInput").send_keys(sample)
    click(d, run)
    w.until(lambda x: "true class unknown" in x.find_element(By.ID, "resultBody").text)
    check("upload is classified (true class unknown)", True)
    d.find_element(By.ID, "fileInput").send_keys(bad)
    click(d, run)
    w.until(EC.presence_of_element_located((By.CSS_SELECTOR, "#resultBody .error")))
    check("invalid upload shows a clear error", "not an image" in d.find_element(By.CSS_SELECTOR, "#resultBody .error").text)

    # results section & gallery & lightbox
    check("results table rendered", len(d.find_elements(By.CSS_SELECTOR, "#summaryTable tbody tr")) >= 4)
    check("deployment table rendered", len(d.find_elements(By.CSS_SELECTOR, "#deployTable tbody tr")) >= 3)
    figs = d.find_elements(By.CSS_SELECTOR, "#gallery figure")
    check("figure gallery rendered", len(figs) >= 12, f"{len(figs)} figures")
    click(d, figs[0])
    check("figure opens in lightbox", d.find_element(By.ID, "lightbox").is_displayed())
    d.find_element(By.CSS_SELECTOR, "#lightbox button").click()
    check("lightbox closes with the x button", not d.find_element(By.ID, "lightbox").is_displayed())
    links = d.execute_script("return [...document.querySelectorAll('nav a')].map(a=>a.getAttribute('href'))")
    missing = [h for h in links if not d.find_elements(By.CSS_SELECTOR, h)]
    check("every navigation link has a target", not missing, str(missing))
    d.execute_script("document.getElementById('results').scrollIntoView()")
    time.sleep(0.5)
    d.save_screenshot(os.path.join(SHOTS, "4_desktop_results.png"))
    errs = js_errors(d)
    check("no JavaScript console errors (desktop)", not errs, "; ".join(errs[:3]))
finally:
    d.quit()

# phone width
m = make(390, 844)
try:
    m.get(BASE)
    WebDriverWait(m, 60).until(lambda x: len(x.find_elements(By.CSS_SELECTOR, "#thumbs .thumb")) >= 1)
    over = m.execute_script("return document.documentElement.scrollWidth - document.documentElement.clientWidth")
    check("no horizontal scroll at 390 px", over <= 0, f"overflow {over}px")
    m.find_element(By.ID, "menuBtn").click()
    check("mobile menu opens", m.find_element(By.ID, "nav").is_displayed())
    m.save_screenshot(os.path.join(SHOTS, "5_phone_menu.png"))
    m.find_element(By.CSS_SELECTOR, "#nav a[href='#demo']").click()
    m.execute_script("document.querySelectorAll('#thumbs .thumb')[0].click()")
    click(m, m.find_element(By.ID, "runBtn"))
    WebDriverWait(m, 60).until(EC.presence_of_element_located((By.CSS_SELECTOR, "#resultBody .verdict")))
    m.execute_script("document.getElementById('result').scrollIntoView()")
    time.sleep(0.6)
    m.save_screenshot(os.path.join(SHOTS, "6_phone_prediction.png"))
    over = m.execute_script("return document.documentElement.scrollWidth - document.documentElement.clientWidth")
    check("no horizontal scroll after a prediction on phone", over <= 0, f"overflow {over}px")
    errs = js_errors(m)
    check("no JavaScript console errors (phone)", not errs, "; ".join(errs[:3]))
finally:
    m.quit()
for f in ("_upload_sample.jpg", "_not_image.jpg"):
    p = os.path.join(os.path.dirname(SHOTS), f)
    if os.path.exists(p):
        os.remove(p)

failed = [r for r in results if not r[1]]
print(f"\nUI checks: {len(results) - len(failed)} passed, {len(failed)} failed")
sys.exit(1 if failed else 0)
