"""Real Firefox + real HTTP/DOM, isolated synthetic semantics, NO simulator/flight."""
import copy
import hashlib
import json
import os
from pathlib import Path
import sys
import threading
import time
from unittest.mock import patch
from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.firefox.service import Service
from selenium.webdriver.support.ui import WebDriverWait, Select
sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from server import Handler, Server
from test_console_workspace import ConsoleFixture, PASSWORD
from test_visual_instruction import observation, FixtureBackend, proposal
from visual_instruction import decompose
from visual_instruction_evidence import persist_preview
ROOT=Path(__file__).resolve().parents[2]
OUT=Path(os.environ['VISUAL_BROWSER_OUTPUT']);OUT.mkdir(parents=True,exist_ok=False)
report={'kind':'isolated_real_browser_synthetic_model','real_flight':False,'production_data_modified':False,'checks':[],'script_errors':[],'calls':[]}
class TestHandler(Handler):
    def file(self,path,headers=None):
        if Path(path).name=='index.html':
            hook="<script>window.__uiErrors=[];addEventListener('error',e=>window.__uiErrors.push(e.message));addEventListener('unhandledrejection',e=>window.__uiErrors.push(String(e.reason)));</script>"
            return self.send_bytes(Path(path).read_text().replace('<head>','<head>'+hook,1).encode(),'text/html; charset=utf-8',headers=headers)
        return super().file(path,headers)
fixture=ConsoleFixture();fixture.setUp();app=fixture.app
mode={'unsafe':False,'wait':False};release=threading.Event()
def fake_preview(raw):
    report['calls'].append(copy.deepcopy(raw));request=raw['request']
    if mode['wait']:release.wait(10)
    p=proposal(request['instruction_class']);obs=observation()
    for name,image in obs['images'].items():obs['evidence']['frames'][name]['rgb_sha256']=hashlib.sha256(image.tobytes()).hexdigest()
    result=decompose(request,obs,FixtureBackend(p))
    result['issues'].append('<img src=x onerror=alert(1)> synthetic text')
    result=persist_preview(app.root,request,obs,result)
    if mode['unsafe']:result['execution_authorized']=True
    return result
def fake_sequence(raw):
    seed=fake_preview(raw)
    result={'schema':'rgb-instruction-sequence-preview-v1','sequence_request':copy.deepcopy(raw),
        'status':'association_candidate','seed_preview':seed,'processed_frame_indices':raw['frame_indices'],
        'hypothesis_id':'synthetic-browser-fixture','execution_authorized':False,'grounding_verified':False,
        'feasibility_verified':False,'research_accepted':False,'target_identity_verified':mode['unsafe'],
        'online_tracking_verified':False,'geometry_available':False,'task_success':None,'initial_relation_only':True,
        'stop_reason':None,'diagnostic_record_id':seed['diagnostic_record_id'],
        'steps':[{'frame_index':i,'status':'association_candidate','reason':None,'hypothesis_id':'synthetic-browser-fixture',
            'target_identity_verified':False,'bbox_xyxy':[.1,.1,.5,.8]} for i in raw['frame_indices'][1:]]}
    return result
patches=[patch.object(app,'visual_sequence',side_effect=fake_sequence),patch.object(app,'visual_decompose_live',side_effect=fake_preview),patch.object(app,'visual_decompose',side_effect=fake_preview),patch.object(app,'submit',side_effect=AssertionError('Browser must never submit flight'))]
for p in patches:p.start()
server=Server(('127.0.0.1',0),TestHandler);server.app=app;server.allowed_hosts={f'127.0.0.1:{server.server_port}'}
thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
options=webdriver.FirefoxOptions();options.add_argument('-headless');options.binary_location='/snap/firefox/current/usr/lib/firefox/firefox'
service=Service('/snap/firefox/current/usr/lib/firefox/geckodriver',service_args=['--profile-root',str(OUT)],log_output=str(OUT/'driver.log'))
driver=None
try:
    driver=webdriver.Firefox(options=options,service=service);driver.set_window_size(1540,1100);wait=WebDriverWait(driver,25)
    base=f'http://127.0.0.1:{server.server_port}'
    def node(i):return driver.find_element(By.ID,i)
    def value(i,v,event='input'):
        driver.execute_script('arguments[0].value=arguments[1];arguments[0].dispatchEvent(new Event(arguments[2],{bubbles:true}))',node(i),v,event)
    def click(i):
        driver.execute_script('arguments[0].scrollIntoView({block:"center",behavior:"instant"})',node(i));node(i).click()
    def checked(i,yes):driver.execute_script('arguments[0].checked=arguments[1];arguments[0].dispatchEvent(new Event("input",{bubbles:true}))',node(i),yes)
    def ready():wait.until(lambda _:node('connectionText').text=='采集服务已连接' and driver.find_elements(By.ID,'configSelect'))
    def check(text):
        errors=driver.execute_script('return window.__uiErrors||[]');report['script_errors']+=errors
        assert not errors,errors
        report['checks'].append(text)
    driver.get(base);ready()
    assert len(driver.find_elements(By.ID,'instruction'))==1
    checked('safety',True);click('planButton');wait.until(lambda _:node('planPreview').find_elements(By.TAG_NAME,'ol'))
    assert app.submit.call_count==0
    check('existing script preview works without flight')
    assert not driver.find_elements(By.ID,'instructionMode')
    value('instruction','编队绕过左侧房屋');before=len(report['calls']);click('planButton')
    wait.until(lambda _:node('semanticControls').is_displayed())
    assert node('semanticControls').is_displayed() and not node('scriptCaptureFields').is_displayed()
    assert not node('startMission').is_enabled() and not node('prepareScene').is_enabled()
    assert node('semanticReference').get_attribute('value')=='' and not node('semanticDeclareF').is_selected()
    assert len(report['calls'])==before, 'missing context must not invoke RGB/model'
    assert not node('semanticDetails').is_displayed()
    assert '参照' in node('semanticMessage').text and 'F 类' in node('semanticMessage').text
    assert not node('semanticIssues').find_elements(By.TAG_NAME,'img')
    check('no mode switch; same input and /api/plan clarify context without RGB/model or invented contract')
    value('semanticReference','Drone1');value('semanticContinuation','hold_after_clearance');checked('semanticDeclareF',True)
    value('semanticYaw','0');value('semanticTolerance','0.2')
    driver.execute_script('''for(const [i,row] of [...document.querySelectorAll('#semanticSlots .spawn-row')].entries()){for(const [k,input] of [...row.querySelectorAll('input')].entries()){input.value=[0,(i-1)*3,0][k];input.dispatchEvent(new Event('input',{bubbles:true}));}}''')
    click('planButton');wait.until(lambda _:node('semanticNodes').find_elements(By.TAG_NAME,'li') and node('semanticDetails').is_displayed())
    assert len(node('semanticNodes').find_elements(By.TAG_NAME,'li'))==6
    assert 'unverified' in node('semanticContractStatus').text
    assert report['calls'][-1]['request']['formation_contract']['offsets_m']['Drone1']==[0,-3,0]
    wait.until(lambda _:len(node('semanticEvidence').find_elements(By.TAG_NAME,'img'))==3 and driver.execute_script('return [...document.querySelectorAll("#semanticEvidence img")].every(i=>i.complete&&i.naturalWidth===64)'))
    assert len(node('semanticEvidence').find_elements(By.CLASS_NAME,'semantic-candidate-box'))==1
    check('three indexed RGB images load via real HTTP; reference candidate overlay is nonexecuting')
    driver.save_screenshot(str(OUT/'unified-desktop.png'))
    check('declared F contract and six blocked nodes are inline, not approved current state')
    # Stale and duplicate-submit race, with real fetch held at the synthetic endpoint.
    mode['wait']=True;release.clear();before=len(report['calls']);click('planButton');wait.until(lambda _:len(report['calls'])==before+1)
    driver.execute_script('document.getElementById("planButton").click()')
    value('instruction','编队观察左侧房屋');assert not node('semanticDownload').is_enabled()
    assert not node('semanticEvidence').find_elements(By.TAG_NAME,'img')
    release.set();mode['wait']=False;wait.until(lambda _:node('planButton').is_enabled())
    assert len(report['calls'])==before+1 and not node('semanticDetails').is_displayed()
    check('duplicate click guarded and changed-input late result discarded')
    value('instruction','编队绕过左侧房屋');mode['unsafe']=True;click('planButton')
    wait.until(lambda _:'拒绝' in node('semanticMessage').text);assert not node('semanticDownload').is_enabled();mode['unsafe']=False
    check('unsafe execution-authorized server response rejected')
    # Draft restores context, not result/authorization, even through full page reload.
    time.sleep(.5);driver.refresh();ready();assert not driver.find_elements(By.ID,'instructionMode')
    assert node('semanticControls').is_displayed()
    assert node('semanticReference').get_attribute('value')=='Drone1' and not node('semanticDetails').is_displayed()
    assert not node('startMission').is_enabled()
    check('visual browser draft reload retains context but never result or execution permission')
    value('semanticSource','replay');value('semanticEpisode','UI_0123456789abcdef');value('semanticFrame','0')
    click('planButton');wait.until(lambda _:node('semanticDetails').is_displayed())
    assert report['calls'][-1]['episode_id']=='UI_0123456789abcdef'
    assert report['calls'][-1]['request']['source']=={'type':'fpv_video','frame_index':0}
    driver.set_window_size(430,1000);assert driver.execute_script('return document.documentElement.scrollWidth<=innerWidth+1')
    driver.save_screenshot(str(OUT/'unified-mobile.png'));driver.set_window_size(1540,1100)
    check('replay routing, explicit frame zero, responsive narrow layout')
    value('semanticNextFrames','5,10,15');click('semanticSequenceButton');wait.until(lambda _:node('semanticSequenceDetails').is_displayed())
    assert '身份未验证' in node('semanticMessage').text
    assert len(node('semanticSequenceSteps').find_elements(By.TAG_NAME,'li'))==3
    assert report['calls'][-1]['frame_indices']==[0,5,10,15]
    assert not node('startMission').is_enabled() and not node('prepareScene').is_enabled()
    driver.save_screenshot(str(OUT/'sequence-desktop.png'))
    driver.set_window_size(430,1000);assert driver.execute_script('return document.documentElement.scrollWidth<=innerWidth+1')
    driver.save_screenshot(str(OUT/'sequence-mobile.png'));driver.set_window_size(1540,1100)
    check('same instruction and replay source produce inline unverified sequence candidates; no flight')
    before=len(report['calls']);value('semanticNextFrames','5,5');click('semanticSequenceButton')
    wait.until(lambda _:'严格递增' in node('semanticMessage').text);assert len(report['calls'])==before
    check('invalid sequence rejected locally before request')
    value('semanticNextFrames','5,10,15');mode['wait']=True;release.clear();click('semanticSequenceButton')
    wait.until(lambda _:len(report['calls'])==before+1)
    driver.execute_script('document.getElementById("semanticSequenceButton").click()')
    value('semanticNextFrames','5,10');release.set();mode['wait']=False
    wait.until(lambda _:node('semanticSequenceButton').is_enabled())
    assert len(report['calls'])==before+1 and not node('semanticDetails').is_displayed() and not node('semanticDownload').is_enabled()
    check('sequence duplicate guarded; changed frame list discards late response')
    mode['unsafe']=True;click('semanticSequenceButton');wait.until(lambda _:'拒绝' in node('semanticMessage').text)
    assert not node('semanticDownload').is_enabled();mode['unsafe']=False
    check('sequence response claiming verified identity or execution rejected')
    # Script templates cannot swallow semantic drafts even if request is sent manually.
    response=driver.execute_async_script('''const done=arguments[arguments.length-1];fetch('/api/plan',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({visual_instruction_ui:{mode:'visual'}})}).then(r=>done(r.status));''')
    assert response==400
    value('instruction','三架无人机横向一字起飞，然后原地一字落地。');checked('safety',True);click('planButton')
    wait.until(lambda _:node('planPreview').find_elements(By.TAG_NAME,'ol'))
    assert not node('semanticControls').is_displayed()
    check('ordinary instruction automatically restores original script workflow without mode switch')
    # Read roles may use replay, never live camera or flight.
    app.accounts.put({'username':'admin-test','password':PASSWORD},bootstrap=True)
    app.accounts.put({'username':'viewer-test','password':PASSWORD,'role':'viewer'})
    driver.get(base+'/login/?next=%2F');value('username','viewer-test');value('password',PASSWORD);click('loginButton');ready()
    driver.execute_script('const r=document.querySelector("input[name=category][value=A]");r.checked=true;r.dispatchEvent(new Event("input",{bubbles:true}));')
    value('instruction','观察左侧房屋');click('planButton');wait.until(lambda _:node('semanticControls').is_displayed())
    value('semanticSource','live');value('semanticReference','Drone1');value('semanticContinuation','await_next_instruction')
    before=len(report['calls']);click('planButton');wait.until(lambda _:'operator/admin' in node('planPreview').text)
    assert len(report['calls'])==before, 'viewer must not read a live camera through /api/plan'
    value('semanticSource','replay');value('semanticEpisode','UI_0123456789abcdef');value('semanticFrame','0')
    assert node('planButton').is_enabled() and not node('startMission').is_enabled() and not node('prepareScene').is_enabled()
    click('planButton');wait.until(lambda _:node('semanticDetails').is_displayed())
    value('semanticNextFrames','5,10');click('semanticSequenceButton');wait.until(lambda _:node('semanticSequenceDetails').is_displayed())
    check('viewer can use read-only sequence preview without simulator or flight access')
    check('viewer can use inline replay, cannot use live camera or flight controls')
    assert app.submit.call_count==0
    report['pass']=True
except Exception as exc:
    report['pass']=False;report['error']=repr(exc)
    if driver:
        driver.save_screenshot(str(OUT/'failure.png'));(OUT/'failure.html').write_text(driver.page_source)
    raise
finally:
    (OUT/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
    if driver:driver.quit()
    server.shutdown();server.server_close()
    for p in reversed(patches):p.stop()
    fixture.doCleanups()
print(json.dumps({k:v for k,v in report.items() if k!='calls'},ensure_ascii=False,indent=2))
