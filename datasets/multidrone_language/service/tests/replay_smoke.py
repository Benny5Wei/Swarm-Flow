"""Replay already-collected validation samples in Firefox; does not start a flight."""
import argparse,json,time
from pathlib import Path
from urllib.request import urlopen
from selenium import webdriver
from selenium.webdriver.firefox.service import Service
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
parser=argparse.ArgumentParser();parser.add_argument('ids',nargs='+');args=parser.parse_args()
base='http://127.0.0.1:8766'
with urlopen(base+'/api/collections') as response:entries={m['id']:m for m in json.load(response)}
assert all('/system/validation/' in entries[i]['path'] for i in args.ids)
out=Path(__file__).resolve().parents[2]/'system/validation/console-browser'
options=webdriver.FirefoxOptions();options.add_argument('-headless');options.binary_location='/snap/firefox/current/usr/lib/firefox/firefox'
service=Service('/snap/firefox/current/usr/lib/firefox/geckodriver',service_args=['--profile-root',str(out)],log_output=str(out/'replay-driver.log'))
d=webdriver.Firefox(options=options,service=service);report={'validation_only':True,'samples':{}}
try:
 d.set_window_size(1600,1100);d.get(base);wait=WebDriverWait(d,60)
 wait.until(lambda d:'已连接' in d.find_element(By.ID,'connectionText').text)
 d.find_element(By.ID,'reviewTab').click()
 for ident in args.ids:
  card=d.find_element(By.XPATH,f'//article[contains(@class,"sample-card")][.//strong[contains(text(),"{ident}")]]')
  d.execute_script('arguments[0].scrollIntoView()',card)
  card.find_element(By.CSS_SELECTOR,'.load-videos').click()
  wait.until(lambda d:d.execute_script('return [...arguments[0].querySelectorAll("video")].every(v=>v.readyState>=1 && !v.error)',card))
  videos=d.execute_script('return [...arguments[0].querySelectorAll("video")].map(v=>({src:v.src,width:v.videoWidth,height:v.videoHeight,duration:v.duration}))',card)
  assert len(videos)==entries[ident]['request']['drone_count']+1
  assert (videos[0]['width'],videos[0]['height'])==(3840,2160)
  assert all((v['width'],v['height'])==(1920,1080) for v in videos[1:])
  d.execute_script('for(const v of arguments[0].querySelectorAll("video")){v.currentTime=v.duration/2;v.muted=true;}',card)
  wait.until(lambda d:d.execute_script('return [...arguments[0].querySelectorAll("video")].every(v=>v.readyState>=2 && !v.seeking && !v.error)',card))
  d.execute_script('for(const v of arguments[0].querySelectorAll("video"))v.play()',card)
  wait.until(lambda d:d.execute_script('return [...arguments[0].querySelectorAll("video")].every(v=>v.currentTime>v.duration/2+0.2 && !v.error)',card))
  results=d.execute_async_script('const done=arguments[arguments.length-1];Promise.all(Array.from({length:10},()=>fetch("/api/health",{signal:AbortSignal.timeout(10000)}).then(r=>r.json()).then(h=>h.ok))).then(done).catch(e=>done({error:String(e)}));')
  assert results==[True]*10,results
  d.execute_script('for(const v of arguments[0].querySelectorAll("video"))v.pause()',card)
  report['samples'][ident]={'videos':videos,'seek_and_play':True,'health_during_playback':True,'pass':True}
  d.save_screenshot(str(out/f'{ident}-replay.png'))
 report['pass']=True
except Exception as exc:
 report['error']=repr(exc)
 report['video_debug']=d.execute_script('return [...document.querySelectorAll("video")].map(v=>({src:v.src,time:v.currentTime,duration:v.duration,ready:v.readyState,paused:v.paused,error:v.error?.message}))')
 d.save_screenshot(str(out/'replay-error.png'))
 raise
finally:
 (out/'replay-result.json').write_text(json.dumps(report,ensure_ascii=False,indent=2));d.quit()
print(json.dumps(report,ensure_ascii=False,indent=2))
