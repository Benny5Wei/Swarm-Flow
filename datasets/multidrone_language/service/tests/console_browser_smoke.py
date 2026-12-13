"""Headless UI regression on an ephemeral loopback service and synthetic data only."""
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
from selenium.webdriver.support import expected_conditions as EC

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from server import Handler, Server
from test_console_workspace import ConsoleFixture, ACTOR, PASSWORD
from test_evaluation import definition, FakeAdapter
from test_manual_selection_contract import selection_fixture
from selection_contract import build_snapshot

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(os.environ.get('CONSOLE_BROWSER_OUTPUT', str(ROOT/'system/validation/console-workspace-20261024')))
OUT.mkdir(parents=True, exist_ok=True)
report = {'kind': 'isolated_synthetic_browser_regression', 'real_flight': False,
          'production_data_modified': False, 'checks': [], 'script_errors': [], 'unexpected_http_errors': []}

class ObservedHandler(Handler):
    def send_header(self, keyword, value):
        # Only this ephemeral synthetic test server permits same-origin frames
        # to measure an exact responsive viewport. Production remains DENY.
        if keyword.lower() == 'x-frame-options':
            value = 'SAMEORIGIN'
        return super().send_header(keyword, value)

    def file(self, path, headers=None):
        path = Path(path)
        if path.name == 'index.html':
            hook = '''<script>window.__uiErrors=[];addEventListener('error',e=>{if(e.message)window.__uiErrors.push(e.message)});addEventListener('unhandledrejection',e=>window.__uiErrors.push(String(e.reason)));</script>'''
            return self.send_bytes(path.read_text().replace('<head>', '<head>'+hook, 1).encode(), 'text/html; charset=utf-8', headers=headers)
        return super().file(path, headers=headers)

    def send_response(self, status, message=None):
        if status >= 400 and self.path != '/favicon.ico':
            report['unexpected_http_errors'].append({'path': self.path, 'status': status})
        return super().send_response(status, message)

fixture = ConsoleFixture()
fixture.setUp()
app = fixture.app
result, _ = selection_fixture()
session = app.selections.create({'scene_id':'citysample'})
result['session_id'] = session['id']
app.selections.save_snapshot(build_snapshot(result, session))
saved, _ = fixture.sample(saved=True)
pending, _ = fixture.sample()
other, _ = fixture.sample(category='A', text='1架无人机起飞1米，向前飞行2米，然后落地。')
# Defensive trap: no browser route in this test may create a real collection.
submit_guard = patch.object(app, 'submit', side_effect=AssertionError('Browser test must never start a flight'))
submit_guard.start()
server = Server(('127.0.0.1', 0), ObservedHandler)
server.app = app
server.allowed_hosts = {f'127.0.0.1:{server.server_port}'}
app.portal.batches.port = server.server_port
thread = threading.Thread(target=server.serve_forever, daemon=True)
thread.start()
options = webdriver.FirefoxOptions()
options.add_argument('-headless')
options.binary_location = '/snap/firefox/current/usr/lib/firefox/firefox'
service = Service('/snap/firefox/current/usr/lib/firefox/geckodriver',
                  service_args=['--profile-root', str(OUT)], log_output=str(OUT/'console-browser-driver.log'))
driver = None
try:
    driver = webdriver.Firefox(options=options, service=service)
    driver.set_window_size(1540, 1100)
    wait = WebDriverWait(driver, 20)
    base = f'http://127.0.0.1:{server.server_port}'
    def element(ident):
        return driver.find_element(By.ID, ident)
    def collect_errors():
        report['script_errors'].extend(driver.execute_script('return window.__uiErrors||[]'))
        driver.execute_script('window.__uiErrors=[]')
    def go(path):
        if driver.current_url.startswith(base):
            collect_errors()
        driver.get(base+path)
    def click(ident):
        node = element(ident)
        driver.execute_script('arguments[0].scrollIntoView({block:"center",behavior:"instant"})', node)
        node.click()
    def click_text(text):
        node = driver.find_element(By.XPATH, f'//button[normalize-space()="{text}"]')
        driver.execute_script('arguments[0].scrollIntoView({block:"center",behavior:"instant"})', node)
        node.click()
    def set_value(ident, value, event='input'):
        driver.execute_script('arguments[0].value=arguments[1];arguments[0].dispatchEvent(new Event(arguments[2],{bubbles:true}))', element(ident), value, event)
    def check(name):
        collect_errors()
        assert not report['script_errors'], report['script_errors']
        report['checks'].append(name)
    def no_overflow():
        assert driver.execute_script('return document.documentElement.scrollWidth<=innerWidth+1'), driver.execute_script('''return {width:innerWidth,scroll:document.documentElement.scrollWidth,overflow:[...document.querySelectorAll('body *')].filter(n=>n.getBoundingClientRect().right>innerWidth+1).slice(0,15).map(n=>({tag:n.tagName,id:n.id,cls:n.className,type:n.type,name:n.name,right:n.getBoundingClientRect().right,text:n.textContent.slice(0,90),html:n.outerHTML.slice(0,250),parent:n.parentElement.outerHTML.slice(0,350)}))}''')

    def narrow(path):
        driver.set_window_size(600, 1000)
        frame = driver.execute_script("""const f=document.createElement('iframe');f.id='responsive-test-viewport';f.src=arguments[0];f.style.cssText='position:fixed;left:0;top:0;width:430px;height:900px;border:0;z-index:10000;background:white';document.body.append(f);return f;""", base+path)
        driver.switch_to.frame(frame)
        wait.until(lambda _: driver.execute_script('return document.readyState') == 'complete')
        assert driver.execute_script('return innerWidth') == 430
        return frame

    def leave_narrow(frame, screenshot):
        collect_errors()
        driver.switch_to.default_content()
        frame.screenshot(str(OUT/screenshot))
        driver.execute_script('arguments[0].remove()', frame)
        driver.set_window_size(1540, 1100)

    go('/workspace/')
    wait.until(lambda _: len(driver.find_elements(By.CSS_SELECTOR, '#datasetRows .sample-id')) == 3)
    assert len(driver.find_elements(By.CSS_SELECTOR, '.global-nav a')) >= 3
    set_value('search', saved)
    driver.find_element(By.CSS_SELECTOR, '#filterForm button.primary').click()
    wait.until(lambda _: '共' not in element('pageLabel').text and '· 1 项' in element('pageLabel').text)
    click('selectPage')
    wait.until(lambda _: '已选择 1 项' in element('selectionCount').text)
    click('resetFilters')
    wait.until(lambda _: len(driver.find_elements(By.CSS_SELECTOR, '#datasetRows .sample-id')) == 3)
    assert '已选择 1 项' in element('selectionCount').text
    click('exportZip')
    wait.until(lambda _: driver.find_elements(By.CSS_SELECTOR, '#archiveStatus a'))
    assert '/download' in driver.find_element(By.CSS_SELECTOR, '#archiveStatus a').get_attribute('href')
    check('dataset filters, persistent selection and background ZIP download link')
    driver.save_screenshot(str(OUT/'workspace-desktop.png'))

    go('/workspace/?sample='+saved)
    wait.until(lambda _: driver.find_elements(By.CSS_SELECTOR, '#sampleReplay .qa-facts'))
    assert not element('reviewDecisions').is_displayed()
    click_text('载入全部视频')
    wait.until(lambda _: driver.execute_script('return [...document.querySelectorAll("#sampleReplay video")].every(v=>v.readyState>=1)'))
    slider = driver.find_element(By.CSS_SELECTOR, '#sampleReplay input[type=range]')
    driver.execute_script('arguments[0].value=.01;arguments[0].dispatchEvent(new Event("input"))', slider)
    assert '0.01' in driver.find_element(By.CSS_SELECTOR, '#sampleReplay output').text
    assert '离散' in driver.find_element(By.CSS_SELECTOR, '.qa-summary').text
    check('saved samples keep decision controls hidden; synchronized video, trajectory and QA render')
    driver.save_screenshot(str(OUT/'sample-replay-desktop.png'))
    click('closeReview')

    go('/workspace/?sample='+pending)
    wait.until(lambda _: element('annotationForm').is_displayed())
    assert not element('approveSample').is_enabled()
    set_value('reviewTags', 'ui-regression, isolated-fixture')
    set_value('reviewNotes', 'browser annotation fixture only')
    set_value('markerTime', '.01')
    set_value('markerNote', 'test marker')
    click('addMarker')
    entered, release = threading.Event(), threading.Event()
    original = app.portal.annotate
    def slow_save(*args):
        entered.set()
        if not release.wait(10):
            raise RuntimeError('test save barrier timed out')
        return original(*args)
    try:
        with patch.object(app.portal, 'annotate', side_effect=slow_save):
            click_text('保存批注')
            assert entered.wait(5)
            assert not element('reviewNotes').is_enabled()
            assert not element('closeReview').is_enabled()
            assert not element('discardSample').is_enabled()
            release.set()
            wait.until(lambda _: '批注已保存' in element('reviewFeedback').text)
            wait.until(lambda _: element('reviewNotes').is_enabled())
    finally:
        release.set()
    assert len(app.portal.annotation(pending)['markers']) == 1
    set_value('reviewReason', '')
    click('reviewConfirmed')
    assert not element('approveSample').is_enabled()
    click('discardSample')
    wait.until(EC.alert_is_present()).accept()
    wait.until(lambda _: not element('reviewDialog').is_displayed())
    fail_history = app.portal.reviews({'decision': ['fail']})
    assert fail_history['total'] == 1
    assert fail_history['items'][0]['reason'] == ''
    assert fail_history['items'][0]['reviewer']
    assert not fail_history['items'][0]['media_retained']
    driver.find_element(By.CSS_SELECTOR, '#reviewHistory>summary').click()
    wait.until(lambda _: pending in element('reviewHistoryRows').text)
    check('review save locks editing, QA failure prevents Pass, Fail with an empty reason retains immutable audit')

    driver.execute_script('location.hash="templates"')
    wait.until(lambda _: '个可执行模板' in element('catalogStatus').text)
    assert 'SFAT-F01-expand' in element('catalogRows').text
    driver.execute_script('location.hash="batches"')
    wait.until(lambda _: element('batchesPanel').is_displayed())
    wait.until(lambda _: element('addPilot').is_enabled())
    assert Select(element('pilotSpawn')).first_selected_option.get_attribute('value') == session['id']
    assert element('pilotCount').get_attribute('max') == '6'
    assert 'Hold the current positions' in element('pilotInstruction').text
    Select(element('pilotRegime')).select_by_value('scale_test')
    assert element('pilotCount').get_attribute('value') == '7'
    assert 'triangle' not in [o.get_attribute('value') for o in Select(element('pilotFormation')).options]
    Select(element('pilotRegime')).select_by_value('standard')
    assert '-77, 28.5, 3' in element('pilotOrigin').text and '85°' in element('pilotOrigin').text
    Select(element('batchScene')).select_by_value('soulcity')
    assert not element('addPilot').is_enabled()
    Select(element('batchScene')).select_by_value('citysample')
    Select(element('pilotFormation')).select_by_value('triangle')
    assert element('pilotCount').get_attribute('max') == '3'
    assert 'Drone3' in element('pilotSlots').get_attribute('textContent')
    assert '三角 → 三角' in element('pilotInstruction').text
    click('addPilot')
    Select(element('pilotType')).select_by_value('type3')
    Select(element('pilotTemplate')).select_by_value('SFAT-F01-expand')
    click('addPilot')
    assert len(driver.find_elements(By.CSS_SELECTOR,'#pilotDraft li')) == 2
    click('prepareBatch')
    wait.until(lambda _: driver.find_elements(By.ID, 'batchSafety'))
    assert not element('batchSafety').is_selected()
    assert Select(element('batchQaPolicy')).first_selected_option.get_attribute('value') == 'halt'
    Select(element('batchQaPolicy')).select_by_value('continue')
    assert '不自动审批或重试' in driver.find_element(By.ID, 'batchDetail').text
    assert not element('batchQaPolicy').get_attribute('disabled')
    check('explicit QA failure policy selection is visible and does not submit a collection')
    assert not app.portal.batches.busy()
    click_text('预览计划') if driver.find_element(By.XPATH, '//button[normalize-space()="预览计划"]').is_displayed() else driver.execute_script('document.querySelector("#batchCaseSelect").closest("details").open=true')
    if not driver.find_elements(By.CSS_SELECTOR, '#batchPlanView canvas'):
        click_text('预览计划')
    wait.until(lambda _: driver.find_elements(By.CSS_SELECTOR, '#batchPlanView canvas'))
    assert len(app.store.list()) == 2
    check('type1/type3 editor prepares an ordered unstarted mixed batch and spatial plan')
    driver.save_screenshot(str(OUT/'batch-workspace-desktop.png'))

    driver.execute_script('location.hash="expert"')
    wait.until(lambda _: element('expertPanel').is_displayed() and 'busy' in element('expertState').text)
    assert not element('expertStart').is_enabled()
    app.swarm.start.assert_not_called()
    driver.execute_script('location.hash="diagnostics"')
    wait.until(lambda _: 'workspace-v1' in element('diagnosticState').text)
    assert '"configured": false' in element('adapterStatus').text
    assert not element('selectAdapter').is_enabled()
    check('expert preset remains confirmation-gated and missing real evaluation adapter is explicit')

    # Firefox desktop may clamp set_window_size(430, ...) to 500px. Use a
    # same-origin iframe for an actual, asserted 430 CSS-pixel layout viewport.
    frame = narrow('/workspace/')
    wait.until(lambda _: driver.find_elements(By.CSS_SELECTOR, '#datasetRows .sample-id'))
    report['responsive_viewport'] = {'kind': 'same_origin_iframe', 'css_width': 430, 'css_height': 900}
    for section in ('data', 'batches', 'templates', 'expert', 'diagnostics', 'accounts'):
        driver.execute_script('location.hash=arguments[0]', section)
        wait.until(lambda _: element(section+'Panel').is_displayed())
        if section == 'batches':
            wait.until(lambda _: driver.find_elements(By.CSS_SELECTOR, '#batchList button'))
            driver.find_element(By.CSS_SELECTOR, '#batchList button').click()
            wait.until(lambda _: driver.find_elements(By.ID, 'batchSafety'))
            driver.execute_script('arguments[0].closest("details").open=true', element('batchCaseSelect'))
            click_text('预览计划')
            wait.until(lambda _: driver.find_elements(By.CSS_SELECTOR, '#batchPlanView canvas'))
        elif section == 'templates':
            wait.until(lambda _: driver.find_elements(By.CSS_SELECTOR, '#catalogRows tr'))
        elif section == 'expert':
            wait.until(lambda _: 'busy' in element('expertState').text)
        elif section == 'diagnostics':
            wait.until(lambda _: 'workspace-v1' in element('diagnosticState').text)
        time.sleep(.2)
        no_overflow()
    driver.execute_script('location.hash="data"')
    wait.until(lambda _: element('dataPanel').is_displayed())
    check('all six workspace sections and selected batch plans fit an actual 430 CSS-pixel viewport')
    leave_narrow(frame, 'workspace-mobile.png')

    driver.set_window_size(1540, 1100)
    go('/#manualConfig')
    wait.until(lambda _: driver.find_elements(By.ID, 'configSelect') and driver.find_elements(By.CSS_SELECTOR, '#spawnRows .spawn-coordinate'))
    assert not driver.find_elements(By.CSS_SELECTOR,'input[name=category][value=A]')
    click('safety')
    set_value('spawnHeading', '15')
    assert not element('safety').is_selected()
    set_value('instruction', '保持三角，悬停2秒')
    click('safety')
    click('planButton')
    wait.until(lambda _: driver.find_elements(By.CSS_SELECTOR, '#planSpatial canvas'))
    driver.find_element(By.CSS_SELECTOR, '.collection-tools>summary').click()
    set_value('configName', 'browser hover configuration')
    click_text('保存到服务配置库')
    wait.until(lambda _: 'browser hover configuration' in (element('configSelect').get_attribute('textContent') or ''))
    assert not app.portal.templates()[-1]['request']['safety_confirmed']
    time.sleep(.6)
    driver.refresh()
    wait.until(lambda _: 'browser hover configuration' in (element('configSelect').get_attribute('textContent') or ''))
    assert not element('safety').is_selected()
    assert driver.find_element(By.CSS_SELECTOR, 'input[name=category]:checked').get_attribute('value') == 'F'
    check('retired A control absent, risk-parameter safety reset, spatial plan, saved templates and draft reload')

    frame = narrow('/#manualConfig')
    wait.until(lambda _: driver.find_elements(By.ID, 'configSelect') and element('connectionText').get_attribute('textContent') == '采集服务已连接')
    driver.execute_script('document.querySelector(".collection-tools").open=true')
    click('safety')
    click('planButton')
    wait.until(lambda _: driver.find_elements(By.CSS_SELECTOR, '#planSpatial canvas'))
    no_overflow()
    check('collection templates, camera grid and spatial plan fit an actual 430 CSS-pixel viewport')
    leave_narrow(frame, 'collection-mobile.png')

    # Only a test adapter in the ephemeral store; never registered in production.
    app.evaluation.adapter = FakeAdapter('learned')
    batch = app.evaluation.store.freeze(definition())
    app.evaluation.start(batch['id'])
    app.evaluation.job.join(5)
    go('/evaluation/')
    wait.until(lambda _: len(driver.find_elements(By.CSS_SELECTOR, '#results tr')) == 6)
    wait.until(lambda _: driver.find_elements(By.CSS_SELECTOR, '#reportSelection input'))
    driver.find_element(By.CSS_SELECTOR, '#reportSelection input').click()
    click_text('并列比较全部结果')
    wait.until(lambda _: '误差与安全距离分布' in element('comparisonResults').text)
    driver.find_element(By.CSS_SELECTOR, '#comparisonResults section>details>summary').click()
    wait.until(lambda _: driver.find_elements(By.CSS_SELECTOR, '.distribution-bars'))
    assert '缺失' in element('comparisonResults').text
    editor = driver.find_element(By.ID, 'editorName')
    driver.execute_script('arguments[0].closest("details").open=true;document.querySelector(".setup").open=true', editor)
    set_value('definition', json.dumps(definition(), ensure_ascii=False))
    click_text('从上方 JSON 载入编辑器')
    click_text('编辑所选')
    wait.until(lambda _: driver.find_elements(By.ID, 'caseVehicles'))
    check('all evaluation attempts retained; distributions render; visual editor loads frozen-schema draft')
    driver.save_screenshot(str(OUT/'evaluation-extensions-desktop.png'))

    frame = narrow('/evaluation/')
    wait.until(lambda _: len(driver.find_elements(By.CSS_SELECTOR, '#results tr')) == 6)
    wait.until(lambda _: driver.find_elements(By.CSS_SELECTOR, '#reportSelection input'))
    driver.find_element(By.CSS_SELECTOR, '#reportSelection input').click()
    click_text('并列比较全部结果')
    wait.until(lambda _: '误差与安全距离分布' in element('comparisonResults').text)
    editor = element('editorName')
    driver.execute_script('arguments[0].closest("details").open=true;document.querySelector(".setup").open=true', editor)
    set_value('definition', json.dumps(definition(), ensure_ascii=False))
    click_text('从上方 JSON 载入编辑器')
    click_text('编辑所选')
    wait.until(lambda _: driver.find_elements(By.ID, 'caseVehicles'))
    no_overflow()
    check('evaluation editor, attempt tables and comparisons fit an actual 430 CSS-pixel viewport')
    leave_narrow(frame, 'evaluation-extensions-mobile.png')

    # Enable accounts only after exercising backwards-compatible local mode.
    app.accounts.put({'username': 'admin-test', 'password': PASSWORD}, bootstrap=True)
    for role in ('viewer', 'reviewer', 'operator'):
        app.accounts.put({'username': role, 'role': role, 'password': PASSWORD})
    for role in ('viewer', 'reviewer', 'operator'):
        driver.delete_all_cookies()
        go('/workspace/?sample='+saved+'#data')
        wait.until(lambda _: '/login/' in driver.current_url)
        set_value('username', role)
        set_value('password', PASSWORD)
        click('loginButton')
        wait.until(lambda _: driver.find_elements(By.ID, 'reviewDialog') and element('annotationForm').is_displayed())
        assert '?sample='+saved+'#data' in driver.current_url
        assert not element('reviewDecisions').is_displayed()
        assert element('reviewNotes').is_enabled() == (role == 'reviewer')
        assert element('reviewerName').get_attribute('value') == role
        assert element('reviewerName').get_attribute('readonly')
        click('closeReview')
        go('/#manualConfig')
        wait.until(lambda _: driver.find_elements(By.ID, 'configSelect') and element('connectionText').get_attribute('textContent') == '采集服务已连接')
        # The original collection page keeps a visible but disabled fieldset;
        # the workspace uses hidden privileged actions. Both enforce RBAC.
        assert element('startMission').is_enabled() == (role == 'operator')
        assert element('prepareScene').is_enabled() == (role == 'operator')
        assert element('stopMission').is_displayed() == (role == 'operator')
    check('login redirect plus viewer/reviewer/operator controls and trustworthy reviewer identity')
    assert not report['unexpected_http_errors'], report['unexpected_http_errors']
    report['passed'] = True
except BaseException as exc:
    report['passed'] = False
    report['error'] = f'{type(exc).__name__}: {exc}'
    if driver:
        try:
            driver.save_screenshot(str(OUT/'console-browser-failure.png'))
            report['url_at_failure'] = driver.current_url
            report['body_at_failure'] = driver.find_element(By.TAG_NAME, 'body').text[-6000:]
        except Exception:
            pass
    raise
finally:
    if driver:
        driver.quit()
    app.portal.exports.cancel.set()
    if app.portal.exports.job:
        app.portal.exports.job.join(10)
    server.shutdown()
    server.server_close()
    thread.join(5)
    submit_guard.stop()
    fixture.doCleanups()
    (OUT/'console-browser-report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print(json.dumps({k: v for k, v in report.items() if k != 'body_at_failure'}, ensure_ascii=False, indent=2))
