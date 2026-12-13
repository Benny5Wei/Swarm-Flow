"""Opt-in real browser/UE test. Only port 8766 with isolated staging is allowed.
Usage: python browser_smoke.py --scene citysample (or soulcity)
Never run from unittest discovery; this launches an actual flight.
"""
import argparse
import json
import time
from pathlib import Path
from urllib.request import urlopen
from selenium import webdriver
from selenium.webdriver.firefox.service import Service
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait, Select

parser = argparse.ArgumentParser()
parser.add_argument('--scene', choices=['citysample', 'soulcity'], default='soulcity')
args = parser.parse_args()
base = 'http://127.0.0.1:8766'
def api(path):
    with urlopen(base+path, timeout=10) as response:
        return json.load(response)
entries = api('/api/collections')
assert entries and all('/system/validation/' in m['path'] for m in entries), 'Requires existing isolated validation dataset'
assert not api('/api/health')['busy'], 'Another job is active'
city = args.scene == 'citysample'
count = 3 if city else 1
instruction = '三架无人机一字起飞1米，向前飞行1米，然后落地。' if city else '一架无人机起飞1米，悬停0.3秒，然后落地。'
out = Path(__file__).resolve().parents[2]/'system/validation/console-browser'/time.strftime('%Y%m%d-%H%M%S')
out.mkdir(parents=True, exist_ok=True)
options = webdriver.FirefoxOptions()
options.add_argument('-headless')
options.binary_location = '/snap/firefox/current/usr/lib/firefox/firefox'
service = Service('/snap/firefox/current/usr/lib/firefox/geckodriver', service_args=['--profile-root', str(out)], log_output=str(out/'geckodriver.log'))
driver = webdriver.Firefox(options=options, service=service)
report = {'scene':args.scene, 'instruction':instruction, 'validation_only':True}
try:
    driver.set_window_size(1600, 1100)
    driver.get(base)
    wait = WebDriverWait(driver, 30)
    wait.until(lambda d:'已连接' in d.find_element(By.ID, 'connectionText').text)
    Select(driver.find_element(By.ID, 'scene')).select_by_value(args.scene)
    driver.find_element(By.CSS_SELECTOR, f'.segment:has(input[value={"F" if city else "A"}])').click()
    field = driver.find_element(By.ID, 'droneCount'); field.clear(); field.send_keys(str(count))
    driver.find_element(By.ID, 'linePreset').click()
    field = driver.find_element(By.ID, 'instruction'); field.clear(); field.send_keys(instruction)
    driver.find_element(By.ID, 'safety').click()
    driver.find_element(By.ID, 'planButton').click()
    wait.until(lambda d:len(d.find_elements(By.CSS_SELECTOR, '#planPreview li')) >= 3)
    driver.find_element(By.ID, 'startMission').click()
    wait.until(lambda d:d.find_element(By.ID, 'missionFields').get_attribute('disabled'))
    report['id'] = api('/api/health')['active_id']
    print('BROWSER_STARTED_REAL_JOB', report['id'], flush=True)
    WebDriverWait(driver, 660).until(lambda d:d.execute_script('return document.querySelector("#overviewCard img")?.naturalWidth === 3840'))
    WebDriverWait(driver, 60).until(lambda d:d.execute_script('const a=[...document.querySelectorAll("#fpvGrid img")];return a.length===arguments[0] && a.every(e=>e.naturalWidth===1920)', count))
    driver.save_screenshot(str(out/'live.png'))
    report['native_live_dimensions_verified'] = True
    print('NATIVE_IMAGES_OK', flush=True)
    WebDriverWait(driver, 3600, poll_frequency=3).until(lambda d:not d.find_element(By.ID, 'missionFields').get_attribute('disabled'))
    mission = next(m for m in api('/api/collections') if m['id'] == report['id'])
    report['quality'] = mission['quality']
    assert mission['status'] == 'pending_review'
    assert mission['quality']['pass'], mission['quality']
    driver.find_element(By.ID, 'reviewTab').click()
    driver.find_element(By.CSS_SELECTOR,'#reviewList .sample-card:first-child .load-videos').click()
    selector = '#reviewList .sample-card:first-child video'
    wait.until(lambda d:len(d.find_elements(By.CSS_SELECTOR, selector)) == count+1)
    wait.until(lambda d:d.execute_script('return [...document.querySelectorAll(arguments[0])].every(v=>v.readyState>=1 && !v.error)', selector))
    report['videos'] = driver.execute_script('return [...document.querySelectorAll(arguments[0])].map(v=>({src:v.src,width:v.videoWidth,height:v.videoHeight,ready:v.readyState,error:v.error?.message}))', selector)
    # Seek and decode an actual frame, not just successful metadata loading.
    driver.execute_script('for(const v of document.querySelectorAll(arguments[0])) {v.currentTime=v.duration/2;}', selector)
    wait.until(lambda d:d.execute_script('return [...document.querySelectorAll(arguments[0])].every(v=>v.readyState>=2 && !v.seeking && !v.error)', selector))
    report['all_videos_seek_decoded'] = True
    driver.save_screenshot(str(out/'review.png'))
    report['pass'] = True
    print('BROWSER_REVIEW_OK', report['id'], flush=True)
except Exception as exc:
    report.update({'pass':False, 'error':repr(exc)})
    driver.save_screenshot(str(out/'error.png'))
    raise
finally:
    (out/'result.json').write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print('REPORT', out/'result.json', flush=True)
    driver.quit()
