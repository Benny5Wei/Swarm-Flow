"""Isolated synthetic browser regression, never a real flight / strategy result."""
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
from unittest.mock import MagicMock

from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.firefox.service import Service
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from server import App,Handler,Server
from test_evaluation import definition,FakeAdapter

ROOT=Path(__file__).resolve().parents[2]
OUT=Path(os.environ.get('EVALUATION_BROWSER_OUTPUT', str(ROOT/'system/validation/evaluation-20261022'))).resolve()
OUT.mkdir(parents=True,exist_ok=True)
files=[ROOT/'frontend'/name for name in ('index.html','app.js','styles.css')]
before={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
report={'kind':'synthetic_offline_browser_regression','real_flight':False,'checks':[],'pass':False}
with tempfile.TemporaryDirectory(prefix='evaluation-fixture-',dir=OUT) as temp:
    swarm=MagicMock();swarm.busy.return_value=False;swarm.status.return_value={'busy':False}
    app=App(temp,swarm=swarm,evaluation_adapter=FakeAdapter('learned'))
    server=Server(('127.0.0.1',0),Handler);server.app=app
    server.allowed_hosts={f'127.0.0.1:{server.server_port}'}
    worker=threading.Thread(target=server.serve_forever,daemon=True);worker.start()
    options=webdriver.FirefoxOptions();options.add_argument('-headless')
    options.binary_location='/snap/firefox/current/usr/lib/firefox/firefox'
    service=Service('/snap/firefox/current/usr/lib/firefox/geckodriver',service_args=['--profile-root',str(OUT)],log_output=str(OUT/'browser.log'))
    driver=None
    try:
        driver=webdriver.Firefox(options=options,service=service)
        driver.set_window_size(1540,1100)
        wait=WebDriverWait(driver,25)
        base=f'http://127.0.0.1:{server.server_port}'
        driver.get(base+'/evaluation')
        wait.until(lambda d:'适配器已配置' in d.find_element(By.ID,'capabilities').text)
        assert not driver.find_element(By.ID,'start').is_enabled()
        report['checks'].append('empty state never starts without a frozen batch')
        # Use the actual JSON input and freeze endpoint.
        driver.find_element(By.CSS_SELECTOR,'.setup summary').click()
        field=driver.find_element(By.ID,'definition')
        driver.execute_script('arguments[0].value=arguments[1]',field,json.dumps(definition(),ensure_ascii=False))
        driver.find_element(By.ID,'freeze').click();wait.until(EC.alert_is_present()).accept()
        wait.until(lambda d:d.find_element(By.ID,'start').is_enabled())
        driver.find_element(By.CSS_SELECTOR,'.setup summary').click()
        driver.find_element(By.ID,'start').click();wait.until(EC.alert_is_present()).accept()
        # All six reservations become visible before the asynchronous worker
        # has finished. Wait for terminal UI rows, not just the first failure.
        wait.until(lambda d:d.execute_script("const rows=[...document.querySelectorAll('#results tr')];return rows.length===6&&rows.filter(r=>r.cells[2].textContent==='失败').length===2&&rows.filter(r=>r.cells[2].textContent==='已结束').length===4"))
        wait.until(lambda d:'0.0% 全量成功率' in d.find_element(By.ID,'summary').text)
        assert '失败或证据不足 2' in driver.find_element(By.ID,'summary').text
        report['checks'].append('freeze/start UI records all 6 synthetic attempts including 2 failures')
        frow=next(row for row in driver.find_elements(By.CSS_SELECTOR,'#results tr') if 'F-test' in row.text and '教师' in row.text)
        frow.find_element(By.TAG_NAME,'button').click()
        wait.until(lambda d:not d.find_element(By.ID,'audit').get_attribute('hidden'))
        wait.until(lambda d:len(d.find_elements(By.CSS_SELECTOR,'#projection path'))==2)
        assert len(driver.find_elements(By.CSS_SELECTOR,'#videos>div'))==3
        assert len(driver.find_elements(By.CSS_SELECTOR,'#scoreCards .score-row'))==5
        assert len(driver.find_elements(By.CSS_SELECTOR,'#differences .delta-row'))==4
        assert '机／时刻对' in driver.find_element(By.ID,'differences').text
        driver.execute_script("let e=document.getElementById('time');e.value=.2;e.dispatchEvent(new Event('input'))")
        assert driver.find_elements(By.CSS_SELECTOR,'#projection polyline:not([stroke-dasharray])')
        assert driver.find_elements(By.CSS_SELECTOR,'#projection polyline[stroke-dasharray]')
        driver.execute_script("document.getElementById('showTruth').click()")
        assert '审核目标' in driver.find_element(By.ID,'projection').text
        driver.execute_script("document.getElementById('audit').scrollIntoView({behavior:'instant'})")
        driver.save_screenshot(str(OUT/'f-audit-desktop.png'))
        report['checks'].append('F slots, root/shape, actual/planned paths, five scorer metrics and four differences render')
        instruction_before=driver.find_element(By.ID,'instruction').text
        time_before=driver.find_element(By.ID,'time').get_attribute('value')
        grid_before=driver.find_element(By.CSS_SELECTOR,'#projection line').get_attribute('stroke')
        driver.execute_script("ConsolePreferences.update({theme:'dark',language:'en'})")
        wait.until(lambda d:d.find_element(By.TAG_NAME,'h1').text=='Frozen F/A evaluation')
        assert driver.find_element(By.ID,'instruction').text==instruction_before
        assert driver.find_element(By.ID,'time').get_attribute('value')==time_before
        assert driver.find_element(By.CSS_SELECTOR,'#projection line').get_attribute('stroke')!=grid_before
        assert len(driver.find_elements(By.CSS_SELECTOR,'#projection path'))==2
        assert len(driver.find_elements(By.CSS_SELECTOR,'#results tr'))==6
        driver.save_screenshot(str(OUT/'f-audit-dark-en.png'))
        driver.execute_script("ConsolePreferences.update({theme:'light',language:'zh-CN'})")
        wait.until(lambda d:'审核目标' in d.find_element(By.ID,'projection').text)
        report['checks'].append('Dark English audit redraws SVG without changing raw instructions, replay time or results')
        arow=next(row for row in driver.find_elements(By.CSS_SELECTOR,'#results tr') if 'A-test' in row.text and '教师' in row.text)
        driver.execute_script('arguments[0].click()',arow.find_element(By.TAG_NAME,'button'))
        wait.until(lambda d:'A-test' in d.find_element(By.ID,'auditTitle').text)
        assert not driver.find_elements(By.CSS_SELECTOR,'#projection path')
        assert driver.find_element(By.ID,'slotsLegend').get_attribute('hidden')
        assert '不画预设队形' in driver.find_element(By.ID,'auditTitle').get_attribute('data-help')
        report['checks'].append('A never draws preset slots or applies template compliance')
        driver.set_window_size(430,960)
        driver.execute_script("document.getElementById('audit').scrollIntoView({behavior:'instant'})")
        driver.save_screenshot(str(OUT/'a-audit-mobile.png'))
        assert driver.execute_script('return document.documentElement.scrollWidth <= window.innerWidth+1')
        report['checks'].append('mobile view does not overflow viewport')
        # Reload from the same persistent store; outcomes remain.
        driver.refresh()
        wait.until(lambda d:len(d.find_elements(By.CSS_SELECTOR,'#results tr'))==6)
        report['checks'].append('reload retains failures and all scheduled results')
        # Restore the unavailable adapter state and verify no pseudo-run path exists.
        app.evaluation.adapter=None
        driver.find_element(By.ID,'refresh').click()
        wait.until(lambda d:'未配置评测适配器' in d.find_element(By.ID,'capabilities').text)
        assert not driver.find_element(By.ID,'start').is_enabled()
        driver.get(base+'/')
        wait.until(lambda d:d.find_element(By.ID,'missionForm'))
        driver.find_element(By.ID,'reviewTab').click()
        assert driver.find_element(By.ID,'reviewList')
        report['checks'].append('original collection and manual review UI remains available')
        report['pass']=True
    except Exception as exc:
        report['error']=f'{type(exc).__name__}: {exc}'
        if driver:driver.save_screenshot(str(OUT/'browser-failure.png'))
        raise
    finally:
        app.evaluation.cancel.set()
        if app.evaluation.job:app.evaluation.job.join(timeout=10)
        if driver:driver.quit()
        server.shutdown();server.server_close()
        report['frontend_unchanged']={p.name:hashlib.sha256(p.read_bytes()).hexdigest()==before[p.name] for p in files}
        (OUT/'browser-report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
print(json.dumps(report,ensure_ascii=False,indent=2))
