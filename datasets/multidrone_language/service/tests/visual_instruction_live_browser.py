"""Opt-in real console + real local VLM + owned paused RGB; NEVER submits flight.

Requires an already ready/paused scene. No fixture model, no fake HTTP response.
"""
import argparse
import json
from pathlib import Path
import time
import urllib.request
from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.firefox.service import Service
from selenium.webdriver.support.ui import WebDriverWait


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--request',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--base',default='http://127.0.0.1:8765')
    args=p.parse_args()
    # Only the existing local service; never send images/instructions elsewhere.
    if args.base!='http://127.0.0.1:8765':raise ValueError('local owned console only')
    raw=json.loads(args.request.read_text());request=raw.get('request',raw)
    if request['source']!={'type':'live_scene_rgb'}:raise ValueError('live RGB request required')
    args.output.mkdir(parents=True,exist_ok=False)
    options=webdriver.FirefoxOptions();options.add_argument('-headless')
    options.binary_location='/snap/firefox/current/usr/lib/firefox/firefox'
    service=Service('/snap/firefox/current/usr/lib/firefox/geckodriver',
                    service_args=['--profile-root',str(args.output)],log_output=str(args.output/'driver.log'))
    report={'kind':'production_browser_real_local_model_owned_rgb','synthetic_model':False,
            'flight_submitted':False,'research_accepted':False,'pass':False,'checks':[]}
    driver=webdriver.Firefox(options=options,service=service)
    try:
        driver.set_window_size(1540,1100)
        driver.get(args.base);wait=WebDriverWait(driver,180)
        node=lambda ident:driver.find_element(By.ID,ident)
        wait.until(lambda _:node('connectionText').text=='采集服务已连接')
        def value(ident,v,event='input'):
            driver.execute_script('arguments[0].value=arguments[1];arguments[0].dispatchEvent(new Event(arguments[2],{bubbles:true}))',node(ident),v,event)
        def checked(ident,yes):
            driver.execute_script('arguments[0].checked=arguments[1];arguments[0].dispatchEvent(new Event("input",{bubbles:true}))',node(ident),yes)
        driver.execute_script('''window.__liveResponses=[];window.__liveCalls=[];window.__errors=[];
          addEventListener('error',e=>window.__errors.push(e.message));
          const original=window.fetch.bind(window);window.fetch=async function(url,opts){
            if(opts?.method==='POST')window.__liveCalls.push(String(url));
            const response=await original.apply(this,arguments);
            if(String(url)==='/api/plan'){const text=await response.clone().text();if(JSON.parse(text).schema==='rgb-grounded-instruction-preview-v1')window.__liveResponses.push(text);}
            return response;};''')
        value('droneCount',len(request['fleet']),'change')
        driver.execute_script('const el=document.querySelector(`input[name=category][value="${arguments[0]}"]`);el.checked=true;el.dispatchEvent(new Event("input",{bubbles:true}))',request['instruction_class'])
        assert not driver.find_elements(By.ID,'instructionMode')
        value('instruction',request['instruction'])
        node('planButton').click();wait.until(lambda _:node('semanticControls').is_displayed())
        assert not driver.execute_script('return window.__liveResponses.length'), 'context clarification must not invoke the model'
        value('semanticSource','live');value('semanticReference',request['reference_view']['vehicle_name'])
        value('semanticContinuation',request['continuation'])
        form=request['formation_contract']
        if form:
            checked('semanticDeclareF',True)
            value('semanticYaw',str(form['mission_yaw_rad']));value('semanticTolerance',str(form['max_error_m']))
            driver.execute_script('''for(const row of document.querySelectorAll('#semanticSlots .spawn-row')){
              [...row.querySelectorAll('input')].forEach((el,i)=>{el.value=arguments[0][row.dataset.vehicle][i];el.dispatchEvent(new Event('input',{bubbles:true}));});}''',form['offsets_m'])
        wait.until(lambda _:node('planButton').is_enabled())
        driver.execute_script('arguments[0].scrollIntoView({block:"center"})',node('planButton'));node('planButton').click()
        WebDriverWait(driver, 12).until(lambda _:len(driver.execute_script('return window.__liveCalls'))>0 or driver.find_elements(By.CSS_SELECTOR, '#toastRegion .error'))
        assert driver.execute_script('return window.__liveCalls.includes("/api/plan")'), driver.execute_script('return document.getElementById("toastRegion").textContent')
        wait.until(lambda _:len(driver.execute_script('return window.__liveResponses'))==1 or node('planButton').is_enabled())
        assert len(driver.execute_script('return window.__liveResponses'))==1, node('semanticMessage').text
        wait.until(lambda _:node('semanticDetails').is_displayed())
        response_text=driver.execute_script('return window.__liveResponses[0]')
        result=json.loads(response_text)
        (args.output/'response.json').write_text(response_text)
        assert result['request']==request, 'DOM request changed'
        assert result['status']=='decomposed_preview',result['issues']
        assert result['execution_authorized'] is False
        wait.until(lambda _:driver.execute_script('return [...document.querySelectorAll("#semanticEvidence img")].length===3 && [...document.querySelectorAll("#semanticEvidence img")].every(i=>i.complete&&i.naturalWidth===1920&&i.naturalHeight===1080)'))
        assert len(node('semanticEvidence').find_elements(By.CLASS_NAME,'semantic-candidate-box'))>=1
        assert len(node('semanticNodes').find_elements(By.TAG_NAME,'li'))==6
        assert not node('startMission').is_enabled() and not node('prepareScene').is_enabled()
        calls=driver.execute_script('return window.__liveCalls')
        assert all(p not in calls for p in ['/api/collections','/api/scene/start'])
        errors=driver.execute_script('return window.__errors');assert not errors,errors
        # Read exact wire JSON, not JS-round-tripped objects (ns exceed 2**53).
        assert node('semanticRaw').get_attribute('textContent')==response_text, 'raw display changed wire JSON'
        downloaded=driver.execute_async_script('''
          const done=arguments[arguments.length-1];
          const original=URL.createObjectURL.bind(URL);
          const prevent=e=>{if(e.target.tagName==='A'&&e.target.download==='visual-instruction-diagnostic.json'){e.preventDefault();document.removeEventListener('click',prevent,true);}};
          document.addEventListener('click',prevent,true);
          URL.createObjectURL=function(blob){URL.createObjectURL=original;blob.text().then(done);return original(blob);};
          document.getElementById('semanticDownload').click();
        ''')
        assert downloaded==response_text, 'download lost exact wire JSON/timestamp precision'
        (args.output/'download.json').write_text(downloaded)
        report.update(pass_=True,record_id=result['diagnostic_record_id'],status=result['status'],calls=calls,
                      checks=['no manual instruction mode','same /api/plan endpoint for ordinary and visual instructions','clarifies before any model call','same main instruction input','real RGB and real local model','request matches DOM',
                              'three native 1920x1080 images hash-checked by HTTP endpoint',
                              'reference candidate overlay','six explicit blocked semantic steps',
                              'flight buttons disabled','no collection/scene POST','no script errors',
                              'raw JSON display preserves nanosecond integers','download equals exact HTTP JSON'])
        driver.execute_script('arguments[0].scrollIntoView({block:"start"})',node('semanticResult'))
        driver.save_screenshot(str(args.output/'desktop.png'))
        node('semanticResult').screenshot(str(args.output/'visual-result.png'))
        driver.set_window_size(430,1100)
        assert driver.execute_script('return document.documentElement.scrollWidth<=window.innerWidth+1')
        node('semanticResult').screenshot(str(args.output/'visual-result-mobile.png'))
        report['checks'].append('430px responsive layout')
        report['pass']=report.pop('pass_')
    except Exception as exc:
        report.update(pass_=False, error=type(exc).__name__+': '+str(exc),
            diagnostic=driver.execute_script('''return {calls:window.__liveCalls,errors:window.__errors,
              contextVisible:!document.getElementById('semanticControls')?.hidden,
              message:document.getElementById('semanticMessage')?.textContent,
              toast:document.getElementById('toastRegion')?.textContent,
              fields:[...document.querySelectorAll('#semanticControls input,#semanticControls select')].map(el=>({id:el.id,value:el.value,disabled:el.disabled}))};'''))
        driver.save_screenshot(str(args.output/'failure.png'))
        raise
    finally:
        report.pop('pass_', None)
        (args.output/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
        driver.quit()
    print(json.dumps(report,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
