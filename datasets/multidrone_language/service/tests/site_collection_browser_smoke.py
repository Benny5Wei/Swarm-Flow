"""Headless CitySample site-panel smoke, temporary HTTP dataset and mocked simulator only."""
from pathlib import Path
import json
import os
import tempfile
from unittest.mock import patch

from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.firefox.service import Service
from selenium.webdriver.support.ui import WebDriverWait

from manual_selection import write_json
from site_collection import site_ref
from test_manual_selection_http import ManualSelectionHTTP
from test_site_collection import picker


def main():
    fixture = ManualSelectionHTTP()
    try:
        fixture.setUp()  # New loopback port, temp store, mocked SceneManager + forbidden Collector.
        session = fixture.app.selections.create({'scene_id':'citysample','mode':'site_auto','limit':8})
        saved=picker(session);saved['landmark']['name_en']='plaza clock'
        ident = site_ref(fixture.app.site_campaigns.sites.save(saved,session))['id']
        base = f'http://127.0.0.1:{fixture.server.server_port}'
        with tempfile.TemporaryDirectory(prefix='site-browser-') as tmp:
            options=webdriver.FirefoxOptions();options.add_argument('-headless')
            options.binary_location=os.environ.get('SITE_FIREFOX','/snap/firefox/current/usr/lib/firefox/firefox')
            svc=Service(os.environ.get('SITE_GECKODRIVER','/snap/firefox/current/usr/lib/firefox/geckodriver'),
                        service_args=['--profile-root',tmp],log_output=str(Path(tmp)/'driver.log'))
            with webdriver.Firefox(options=options,service=svc) as browser, patch.object(fixture.app.site_campaigns,'start',side_effect=AssertionError('No launch in browser smoke')) as start:
                wait=WebDriverWait(browser,20);browser.get(base+'/login/')
                key,value=fixture.operator_cookie.split('=',1);browser.add_cookie({'name':key,'value':value,'path':'/'})
                browser.get(base+'/#siteAuto');get=lambda ident:browser.find_element(By.ID,ident)
                wait.until(lambda _:'计划 8 条' in get('siteSummary').text)
                assert get('startSavedSite').is_displayed() and not get('siteReport').is_displayed()
                assert not get('siteLandmarkName').is_displayed() and not get('instruction').is_displayed()
                for width in (390,1280):
                    browser.set_window_size(width,900)
                    assert browser.execute_script('return document.documentElement.scrollWidth<=innerWidth')
                browser.find_element(By.CSS_SELECTOR,'.site-records > summary').click()
                wait.until(lambda _:ident in get('siteList').get_attribute('value') and '本批 8' in get('siteReport').text)
                assert 'plaza clock' in get('siteList').text and '地标 plaza clock' in get('siteReport').text
                assert not get('siteLandmarkName').is_enabled()
                assert '本批 Type 02：2 条' in get('siteReport').text and 'SFAT-E01-' in get('siteReport').text and get('startSavedSite').is_enabled()
                browser.execute_script('window.confirm=()=>{window.__siteCancelled=true;return false}')
                get('startSavedSite').click();wait.until(lambda _:browser.execute_script('return window.__siteCancelled===true'))
                get('refreshSites').click();wait.until(lambda _:get('startSavedSite').is_enabled())
                # Attach a mock *editing* picker; the browser must submit only an edit,
                # and must wait for a distinct UE result rather than displaying a false save.
                browser.get(base+'/#pickerEnvironment')
                assert get('selectionScene').is_displayed() and get('siteLandmarkName').is_displayed()
                browser.get(base+'/#sceneSelection')
                assert get('selectionLibrary').is_displayed() or get('enterSelection').is_displayed()
                browser.get(base+'/#review')
                assert get('reviewPanel').is_displayed()
                browser.get(base+'/#newSite')
                live=fixture.app.selections.create({'scene_id':'citysample','mode':'site_auto'})
                with fixture.app.lock:
                    fixture.app.selections.update(live['id'],status='selecting');fixture.app.selection_active=live['id']
                evidence=picker(live);evidence['state']='editing';revision=evidence['revision']
                directory=fixture.app.selections.directory(live['id']);output=directory/'ue-result.json'
                write_json(output,evidence);wait.until(lambda _:get('siteLandmarkName').is_enabled())
                field=get('siteLandmarkName');field.clear();field.send_keys('Blue Mailbox');get('applySiteName').click()
                mail=directory/f'landmark-name-{revision}.json';wait.until(lambda _:mail.is_file() and '等待 UE 回显' in get('siteNameStatus').text)
                assert json.loads(mail.read_text())['name_en']=='Blue Mailbox' and 'name_en' not in json.loads(output.read_text())['landmark']
                evidence['landmark']['name_en']='Blue Mailbox';evidence.update(revision=revision+1,name_applied_from_revision=revision)
                write_json(output,evidence);wait.until(lambda _:'UE 已应用名称：Blue Mailbox' in get('siteNameStatus').text)
                assert get('siteLandmarkName').get_attribute('value')=='Blue Mailbox' and len(fixture.app.site_campaigns.list())==1
                start.assert_not_called();fixture.scenes.ensure.assert_not_called();fixture.assert_isolated()
                assert not list(fixture.app.portal.batches.root.glob('BATCH_*.json'))
                print('PASS: saved label, real site name input, authenticated edit and simulated UE acknowledgement; zero new sites, batches or episodes')
    finally:
        fixture.doCleanups()


if __name__=='__main__':main()
