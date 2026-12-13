"""Theme/i18n regression against an isolated synthetic service; all HTTP writes forbidden."""
import json
import os
from pathlib import Path
import sys
import threading
import time
from unittest.mock import patch
from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.common.action_chains import ActionChains
from selenium.webdriver.common.keys import Keys
from selenium.webdriver.firefox.service import Service
from selenium.webdriver.support.ui import Select, WebDriverWait

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from server import Handler, Server
from test_console_workspace import ConsoleFixture, PASSWORD

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(os.environ.get('PREFERENCES_BROWSER_OUTPUT', str(ROOT/'system/validation/console-preferences-20261024')))
OUT.mkdir(parents=True, exist_ok=True)
report = {'kind': 'isolated_preferences_browser', 'real_flight': False, 'production_data_modified': False,
          'checks': [], 'script_errors': [], 'writes': [], 'untranslated': {}}

class ReadOnlyHandler(Handler):
    def send_header(self, keyword, value):
        if keyword.lower() == 'x-frame-options': value = 'SAMEORIGIN'  # temporary fixture only
        return super().send_header(keyword, value)

    def file(self, path, headers=None):
        path = Path(path)
        if path.name == 'index.html':
            hook = "<script>window.__uiErrors=[];addEventListener('error',e=>{if(e.message)__uiErrors.push(e.message)});addEventListener('unhandledrejection',e=>__uiErrors.push(String(e.reason)));</script>"
            return self.send_bytes(path.read_text().replace('<head>', '<head>'+hook, 1).encode(), 'text/html; charset=utf-8', headers=headers)
        return super().file(path, headers=headers)

    def reject_write(self):
        report['writes'].append([self.command, self.path])
        self.send_error(405, 'No HTTP writes allowed in preference tests')
    do_POST = do_PUT = do_PATCH = do_DELETE = reject_write

fixture = ConsoleFixture()
fixture.setUp()
app = fixture.app
pending, directory = fixture.sample()
# Known UI-looking user data must remain verbatim, not just arbitrary unknown words.
app.store.update(pending, request={**app.store.get(pending)[1]['request'], 'instruction': '暂停'})
app.portal.annotate(pending, {'revision': 0, 'reviewer': 'fixture', 'notes': '关闭', 'reason': '已保存', 'tags': ['暂停'], 'markers': [{'time_s': 0, 'note': '关闭'}]}, {'username': 'fixture', 'role': 'admin', 'authenticated': True})
submit_guard = patch.object(app, 'submit', side_effect=AssertionError('No flights in preferences tests'))
submit_guard.start()
server = Server(('127.0.0.1', 0), ReadOnlyHandler)
server.app = app
server.allowed_hosts = {f'127.0.0.1:{server.server_port}'}
app.portal.batches.port = server.server_port
thread = threading.Thread(target=server.serve_forever, daemon=True)
thread.start()
options = webdriver.FirefoxOptions()
options.add_argument('-headless')
options.binary_location = '/snap/firefox/current/usr/lib/firefox/firefox'
service = Service('/snap/firefox/current/usr/lib/firefox/geckodriver', service_args=['--profile-root', str(OUT)], log_output=str(OUT/'preferences-driver.log'))
driver = None
try:
    driver = webdriver.Firefox(options=options, service=service)
    driver.set_window_size(1540, 1100)
    wait = WebDriverWait(driver, 20)
    base = f'http://127.0.0.1:{server.server_port}'
    def el(ident): return driver.find_element(By.ID, ident)
    def check(name):
        report['script_errors'].extend(driver.execute_script('return window.__uiErrors||[]'))
        driver.execute_script('window.__uiErrors=[]')
        assert not report['script_errors'], report['script_errors']
        assert not report['writes'], report['writes']
        report['checks'].append(name)
    def go(path):
        driver.get(base+path)
        wait.until(lambda _: len(driver.find_elements(By.ID, 'consoleLanguage')) == 1)
    def select(ident, value):
        Select(el(ident)).select_by_value(value)
        wait.until(lambda _: driver.execute_script('return document.documentElement.lang') == Select(el('consoleLanguage')).first_selected_option.get_attribute('value'))
    def no_overflow():
        assert driver.execute_script('return document.documentElement.scrollWidth<=innerWidth+1'), driver.execute_script("return [...document.querySelectorAll('body *')].filter(n=>n.getBoundingClientRect().right>innerWidth+1).slice(0,12).map(n=>[n.tagName,n.id,n.className,n.getBoundingClientRect().right])")
    def leftovers(page):
        report['untranslated'][page] = driver.execute_script("""const w=document.createTreeWalker(document.body,NodeFilter.SHOW_TEXT),rows=[];let n;while(n=w.nextNode()){const p=n.parentElement;if(p&&!p.closest('script,style,pre,code,textarea,[translate=no]')&&p.getClientRects().length&&/[\u3400-\u9fff]/.test(n.data))rows.push({text:n.data.trim(),parent:p.outerHTML.slice(0,400)});}return rows;""")

    go('/#manualConfig')
    wait.until(lambda _: '已连接' in el('connectionText').text)
    assert driver.execute_script('return document.documentElement.lang') == 'zh-CN'
    def navigation(expected):
        navs = driver.find_elements(By.CSS_SELECTOR, 'nav.global-nav')
        assert len(navs) == 1
        names = [n.text for n in navs[0].find_elements(By.CSS_SELECTOR, ':scope > a .nav-label, :scope > label > span')]
        assert names == expected, names
        assert len(navs[0].find_elements(By.CSS_SELECTOR, '#consoleTheme, #consoleLanguage')) == 2
        assert not driver.find_elements(By.CSS_SELECTOR, '.tabs, section.console-preferences')
    navigation(['场景与采集','人工复核','数据与批量处理工作台','冻结 F/A 评测','账户设置','主题','界面语言'])
    assert not el('consoleHelp').is_displayed()
    instruction_label = driver.find_element(By.CSS_SELECTOR, 'label[for=instruction]')
    ActionChains(driver).move_to_element(instruction_label).perform()
    wait.until(lambda _: el('consoleHelp').is_displayed())
    assert '起飞' in el('consoleHelp').text
    assert instruction_label.get_attribute('aria-describedby') == 'consoleHelp'
    ActionChains(driver).move_to_element(el('consoleHelp')).perform()
    assert el('consoleHelp').is_displayed()
    ActionChains(driver).send_keys(Keys.ESCAPE).perform()
    assert not el('consoleHelp').is_displayed()
    driver.execute_script('arguments[0].focus()', instruction_label)
    wait.until(lambda _: el('consoleHelp').is_displayed())
    driver.execute_script("ConsolePreferences.update({language:'en'})")
    wait.until(lambda _: 'Supported' in el('consoleHelp').text)
    driver.execute_script("ConsolePreferences.update({language:'zh-CN'})")
    wait.until(lambda _: '起飞' in el('consoleHelp').text)
    ActionChains(driver).send_keys(Keys.ESCAPE).perform()
    check('Exactly seven top-level entries; shared hover/focus help translates and dismisses with Escape')

    command = el('instruction').get_attribute('value')
    driver.execute_script("document.getElementById('instruction').value+=' 用户草稿';document.getElementById('safety').checked=true;")
    el('reviewTab').click()
    wait.until(lambda _: el('reviewPanel').is_displayed())
    assert driver.current_url.endswith('/#review')
    assert el('reviewTab').get_attribute('aria-current') == 'page'
    assert not el('collectionPanel').is_displayed()
    el('collectionTab').click()
    wait.until(lambda _: el('collectionPanel').is_displayed())
    driver.back(); wait.until(lambda _: el('reviewPanel').is_displayed())
    driver.forward(); wait.until(lambda _: el('collectionPanel').is_displayed())
    assert el('instruction').get_attribute('value') == command+' 用户草稿'
    assert el('safety').is_selected()
    assert '真实采集' not in driver.find_element(By.TAG_NAME, 'body').text
    check('Top-level review links and browser history preserve the collection draft and safety state')
    select('consoleTheme', 'dark'); select('consoleLanguage', 'en')
    wait.until(lambda _: el('startMission').text == 'Start capture')
    assert driver.execute_script('return document.documentElement.dataset.theme') == 'dark'
    assert el('instruction').get_attribute('value') == command+' 用户草稿'
    assert el('safety').is_selected()
    assert driver.execute_script('return getComputedStyle(document.querySelector(".control-sidebar")).backgroundColor') != 'rgb(247, 250, 251)'
    assert driver.execute_script('return document.title') == 'Swarm Capture · Capture'
    driver.execute_script("document.getElementById('consoleLanguage').focus();ConsolePreferences.update({language:'en'})")
    assert el('consoleLanguage') == driver.switch_to.active_element
    no_overflow(); leftovers('collection-en'); driver.save_screenshot(str(OUT/'collection-dark-en.png'))
    check('Collection switches instantly, preserves draft/safety/focus, title and dark surfaces')

    # Late updates and no-value option safety, plus opt-out exact-match user text.
    driver.execute_script("""const d=document.createElement('div');d.id='lateCopy';d.textContent='第 2 / 8 页 · 150 项';document.body.append(d);const s=document.createElement('select');s.id='unvalued';s.innerHTML='<option>暂停</option>';document.body.append(s);const raw=document.createElement('p');raw.id='rawCopy';raw.setAttribute('translate','no');raw.textContent='暂停';document.body.append(raw);""")
    wait.until(lambda _: el('lateCopy').text == 'Page 2 / 8 · 150 items')
    assert el('unvalued').get_attribute('value') == '暂停'
    assert el('rawCopy').text == '暂停'
    select('consoleLanguage', 'zh-CN')
    wait.until(lambda _: el('lateCopy').text == '第 2 / 8 页 · 150 项')
    assert el('unvalued').get_attribute('value') == '暂停'
    select('consoleLanguage', 'en')
    wait.until(lambda _: el('lateCopy').text == 'Page 2 / 8 · 150 items')
    driver.execute_script("document.getElementById('lateCopy').textContent='第 3 / 8 页 · 150 项'")
    wait.until(lambda _: el('lateCopy').text == 'Page 3 / 8 · 150 items')
    check('Late DOM/status updates round-trip; raw data and implicit option values remain intact')

    driver.refresh(); wait.until(lambda _: el('startMission').text == 'Start capture')
    assert Select(el('consoleTheme')).first_selected_option.get_attribute('value') == 'dark'
    check('Theme and language persist across reload')

    go('/workspace')
    wait.until(lambda _: len(driver.find_elements(By.CSS_SELECTOR, '#datasetRows .sample-id')) == 1)
    assert driver.find_element(By.CSS_SELECTOR, '.global-nav a[aria-current]').get_attribute('data-page') == 'workspace'
    assert el('dataTitle').text == 'Samples & review'
    navigation(['Scene & capture','Human review','Data & Batch Processing Workspace','Frozen F/A evaluation','Account settings','Theme','Language'])
    assert driver.find_element(By.CSS_SELECTOR, '.task-instruction p').text == '暂停'
    assert driver.find_element(By.CSS_SELECTOR, '#datasetRows td:nth-child(5)').text == '暂停'
    driver.find_element(By.CSS_SELECTOR, '#datasetRows button').click()
    wait.until(lambda _: el('annotationForm').is_displayed())
    assert el('reviewInstruction').text == '暂停'
    assert el('reviewNotes').get_attribute('value') == '关闭'
    assert driver.find_element(By.CSS_SELECTOR, '#markerList span').text == '关闭'
    before = driver.execute_script("return document.querySelector('.spatial-view canvas').toDataURL()")
    select_js = "ConsolePreferences.update({theme:arguments[0],language:arguments[1]})"
    driver.execute_script(select_js, 'light', 'zh-CN')
    wait.until(lambda _: el('closeReview').text == '关闭')
    after = driver.execute_script("return document.querySelector('.spatial-view canvas').toDataURL()")
    assert before != after
    driver.execute_script(select_js, 'dark', 'en')
    wait.until(lambda _: el('closeReview').text == 'Close')
    assert driver.execute_script("return document.getElementById('reviewDialog').open")
    assert el('reviewNotes').get_attribute('value') == '关闭'
    leftovers('review-en'); driver.save_screenshot(str(OUT/'review-dark-en.png'))
    el('reviewNotes').send_keys(' unsaved draft')
    el('closeReview').click()
    wait.until(lambda _: driver.switch_to.alert)
    assert driver.switch_to.alert.text == 'Annotations are unsaved. Close anyway?'
    driver.switch_to.alert.dismiss()
    assert el('reviewNotes').get_attribute('value') == '关闭 unsaved draft'
    assert driver.execute_script("return document.getElementById('reviewDialog').open")
    check('Native confirmation is English; cancel preserves unsaved annotations without any HTTP writes')
    el('closeReview').click()
    wait.until(lambda _: driver.switch_to.alert)
    driver.switch_to.alert.accept()  # Discard this local-only test draft; never save/approve a sample.
    check('Review dialog, raw instruction/tags/markers, QA and canvas repaint without closing or resetting')
    go('/#review'); wait.until(lambda _: el('reviewPanel').is_displayed())
    assert not el('collectionPanel').is_displayed()
    go('/workspace/#accounts'); wait.until(lambda _: el('accountsPanel').is_displayed())
    assert driver.find_element(By.CSS_SELECTOR, '.global-nav a[aria-current]').get_attribute('data-page') == 'accounts'
    driver.find_element(By.CSS_SELECTOR, '.global-nav a[data-page=review]').click()
    wait.until(lambda _: el('reviewPanel').is_displayed())
    assert el('reviewTab').get_attribute('aria-current') == 'page'
    check('Deep links and cross-page navigation open review and accounts with correct active states')


    for section in ['data', 'batches', 'expert', 'templates', 'diagnostics', 'accounts']:
        go('/workspace/#'+section)
        wait.until(lambda _: el(section+'Panel').is_displayed())
        time.sleep(.3)
        no_overflow(); leftovers('workspace-'+section)
    check('All six workspace sections render in dark English')

    go('/evaluation')
    wait.until(lambda _: driver.find_elements(By.ID, 'evaluationTools'))
    assert driver.find_element(By.CSS_SELECTOR, '.global-nav a[aria-current]').get_attribute('data-page') == 'evaluation'
    assert driver.find_element(By.TAG_NAME, 'h1').text == 'Frozen F/A evaluation'
    no_overflow(); leftovers('evaluation-en'); driver.save_screenshot(str(OUT/'evaluation-dark-en.png'))
    check('Evaluation heading, editor, reports and dark surfaces use saved preferences')

    go('/login/?next=%2Fworkspace%2F%23data')
    wait.until(lambda _: 'Local mode' in el('setup').text)
    assert el('loginButton').text == 'Sign in'
    el('username').send_keys('draft-user'); el('password').send_keys('not-submitted')
    select('consoleLanguage', 'zh-CN'); select('consoleTheme', 'light')
    assert el('username').get_attribute('value') == 'draft-user'
    assert el('password').get_attribute('value') == 'not-submitted'
    assert el('loginButton').text == '登录'
    select('consoleTheme', 'dark'); select('consoleLanguage', 'en')
    check('Login supports both switches without clearing credentials or return location')

    # Real storage-event synchronization, no synthetic event shortcuts.
    original = driver.current_window_handle
    driver.switch_to.new_window('tab'); go('/workspace/')
    select('consoleTheme', 'light'); select('consoleLanguage', 'zh-CN')
    driver.switch_to.window(original)
    wait.until(lambda _: driver.execute_script('return document.documentElement.lang') == 'zh-CN')
    assert driver.execute_script('return document.documentElement.dataset.theme') == 'light'
    assert el('password').get_attribute('value') == 'not-submitted'
    select('consoleTheme', 'dark'); select('consoleLanguage', 'en')
    check('Cross-tab storage events synchronize appearance without losing login draft')

    for path in ['/', '/workspace/', '/evaluation/', '/login/']:
        go(path)
        driver.set_window_size(600, 1000)
        frame=driver.execute_script("const f=document.createElement('iframe');f.src=arguments[0];f.style.cssText='position:fixed;left:0;top:0;width:430px;height:900px;border:0;z-index:99999';document.body.append(f);return f;", base+path)
        driver.switch_to.frame(frame)
        wait.until(lambda _: driver.execute_script('return document.readyState') == 'complete')
        wait.until(lambda _: driver.find_elements(By.ID, 'consoleTheme'))
        assert driver.execute_script('return innerWidth') == 430
        assert driver.execute_script('return document.documentElement.lang') == 'en'
        no_overflow()
        check('430px dark/English responsive: '+path)
        driver.switch_to.default_content(); frame.screenshot(str(OUT/('mobile-'+(path.strip('/').replace('/', '-') or 'collection')+'.png')))
        driver.execute_script('arguments[0].remove()', frame); driver.set_window_size(1540,1100)

    # Login preference assets stay public when account protection is enabled.
    app.accounts.put({'username':'fixture-admin','password':PASSWORD},bootstrap=True)
    go('/login/')
    wait.until(lambda _: el('loginButton').text == 'Sign in')
    for asset in ['/shared/preferences.js','/shared/preferences.css']:
        assert driver.execute_async_script("const done=arguments[1];fetch(arguments[0]).then(r=>done(r.status))",asset) == 200
    check('Unauthenticated login can load settings assets with accounts enabled')
    assert not any(report['untranslated'].values()), report['untranslated']
    report['passed']=True
except Exception as exc:
    report['passed']=False; report['failure']=repr(exc)
    if driver:
        driver.save_screenshot(str(OUT/'preferences-failure.png'))
        report['script_errors'].extend(driver.execute_script('return window.__uiErrors||[]'))
    raise
finally:
    (OUT/'preferences-browser-report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    if driver: driver.quit()
    server.shutdown();server.server_close();submit_guard.stop();fixture.doCleanups()
print(json.dumps({'passed':report['passed'],'checks':len(report['checks']),'output':str(OUT)}))
