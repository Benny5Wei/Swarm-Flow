"""Validation-only automated reviewer simulation. NEVER use on the formal dataset.
Exercise browser Pass on a completed validation flight and Fail on a known failed
validation sample. This is not a human acceptance of training data.
"""
import argparse,json,time
from pathlib import Path
from urllib.request import urlopen,Request
from selenium import webdriver
from selenium.webdriver.firefox.service import Service
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC

parser=argparse.ArgumentParser()
parser.add_argument('--pass-id',required=True)
parser.add_argument('--fail-id',required=True)
args=parser.parse_args()
base='http://127.0.0.1:8766'
def entries():
    with urlopen(base+'/api/collections',timeout=10) as r:return {m['id']:m for m in json.load(r)}
before=entries()
for ident in [args.pass_id,args.fail_id]:
    assert '/system/validation/' in before[ident]['path']
    assert before[ident]['status'] in ('pending_review','saved')
assert before[args.pass_id]['quality']['pass']
assert not before[args.fail_id]['quality']['pass']
out=Path(__file__).resolve().parents[2]/'system/validation/console-browser'
options=webdriver.FirefoxOptions();options.add_argument('-headless')
options.binary_location='/snap/firefox/current/usr/lib/firefox/firefox'
service=Service('/snap/firefox/current/usr/lib/firefox/geckodriver',service_args=['--profile-root',str(out)],log_output=str(out/'review-driver.log'))
driver=webdriver.Firefox(options=options,service=service)
report={'reviewer_kind':'automated_validation_only','not_human_training_acceptance':True}
try:
    driver.get(base);wait=WebDriverWait(driver,30)
    wait.until(lambda d:'已连接' in d.find_element(By.ID,'connectionText').text)
    driver.find_element(By.ID,'reviewTab').click()
    def card(ident):
        return driver.find_element(By.XPATH,f'//article[contains(@class,"sample-card")][.//strong[contains(text(),"{ident}")]]')
    if before[args.pass_id]['status']=='pending_review':
        c=card(args.pass_id)
        assert not c.find_element(By.CSS_SELECTOR,'.approve-button').is_enabled()
        c.find_element(By.CSS_SELECTOR,'input[type=checkbox]').click()
        c.find_element(By.CSS_SELECTOR,'.approve-button').click()
        wait.until(EC.alert_is_present()).accept()
        wait.until(lambda d:entries()[args.pass_id]['status']=='saved')
    wait.until(lambda d:'已保存' in card(args.pass_id).text)
    saved=entries()[args.pass_id]
    assert Path(saved['path']).is_dir()
    assert not (Path(saved['path']).parents[2]/'staging'/args.pass_id).exists()
    with urlopen(Request(base+f'/api/artifacts/{args.pass_id}/video/overview/video.mp4',headers={'Range':'bytes=0-63'}),timeout=10) as response:
        assert response.status==206 and len(response.read())==64
    report['pass_move_and_video_range']={'id':args.pass_id,'saved_path':saved['path'],'pass':True}
    c=card(args.fail_id)
    assert not c.find_element(By.CSS_SELECTOR,'.approve-button').is_enabled()
    c.find_element(By.CSS_SELECTOR,'.discard-button').click()
    wait.until(EC.alert_is_present()).accept()
    wait.until(lambda d:args.fail_id not in entries())
    assert not Path(before[args.fail_id]['path']).exists()
    root=Path(before[args.fail_id]['path']).parents[1]
    audit=root/'system/console/reviews'/f'{args.fail_id}.json'
    assert json.loads(audit.read_text())['decision']=='fail'
    report['fail_delete_and_audit']={'id':args.fail_id,'audit':str(audit),'pass':True}
    report['pass']=True
    driver.save_screenshot(str(out/'review-lifecycle.png'))
finally:
    (out/'review-lifecycle.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
    driver.quit()
print(json.dumps(report,ensure_ascii=False,indent=2))
