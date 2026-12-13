"""Opt-in real UE preview benchmark. Isolated data only; intentionally stopped, never auto-Pass.
Run: .venv-airsim/bin/python datasets/multidrone_language/service/tests/preview_benchmark.py
"""
import json
from pathlib import Path
import sys
import threading
import time
from urllib.request import urlopen

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from server import App, Server, Handler
from runtime import DATA, dump


def main():
    root=DATA/'system/validation'/('preview-performance-'+time.strftime('%Y%m%d-%H%M%S'))
    root.mkdir(parents=True)
    app=App(root)
    server=Server(('127.0.0.1',8766),Handler);server.app=app;server.allowed_hosts={'127.0.0.1:8766'}
    threading.Thread(target=server.serve_forever,daemon=True).start()
    driver=None
    report={'validation_only':True,'intentionally_interrupted':True,'root':str(root)}
    try:
        request={'scene_id':'citysample','instruction_class':'F',
                 'instruction':'三架无人机一字起飞1米，向前飞行1米，然后落地。',
                 'drone_count':3,'spawn_positions_ned_m':[{'vehicle_name':f'Drone{i+1}','x':-102,'y':-9+3*i,'z':4.5} for i in range(3)],
                 'safety_confirmed':True}
        result=app.submit(request);report['id']=result['id']
        print('VALIDATION',root, result['id'],flush=True)
        from selenium import webdriver
        from selenium.webdriver.firefox.service import Service
        options=webdriver.FirefoxOptions();options.add_argument('-headless')
        options.binary_location='/snap/firefox/current/usr/lib/firefox/firefox'
        service=Service('/snap/firefox/current/usr/lib/firefox/geckodriver',service_args=['--profile-root',str(root)],log_output=str(root/'geckodriver.log'))
        driver=webdriver.Firefox(options=options,service=service)
        driver.set_window_size(1920,1080);driver.get('http://127.0.0.1:8766')
        deadline=time.monotonic()+700
        last_print=0
        while app.busy() and time.monotonic()<deadline:
            with app.lock:
                latest={name:dict(v[1]) for name,v in app.latest.items()}
            if time.monotonic()-last_print>10:
                print(app.scenes.status()['status'],{k:(v['frames'],round(v['wall_capture_fps'],2)) for k,v in latest.items()},flush=True)
                last_print=time.monotonic()
            if len(latest)==4 and min(v['frames'] for v in latest.values())>=35:
                report['live_metrics']=latest
                report['browser']=driver.execute_script("return [...document.querySelectorAll('.feed-meta')].map(e=>e.textContent)")
                report['images']=driver.execute_script("return [...document.querySelectorAll('.video-frame img')].map(e=>({width:e.naturalWidth,height:e.naturalHeight}))")
                driver.save_screenshot(str(root/'preview.png'))
                with urlopen('http://127.0.0.1:8766/api/live/'+result['id']+'/overview') as response:
                    report['http_headers']=dict(response.headers)
                    report['preview_bytes']=len(response.read())
                break
            time.sleep(.2)
        app.cancel.set();app.job.join(90)
        if app.busy():raise RuntimeError('collector did not stop in 90s')
        manifest=json.loads((root/'staging'/result['id']/'manifest.json').read_text())
        report['quality']=manifest.get('quality')
        report['reached_target_frames']='live_metrics' in report
        print(json.dumps(report,ensure_ascii=False,indent=2),flush=True)
    finally:
        app.cancel.set()
        if app.job:app.job.join(90)
        app.scenes.stop()
        if driver:driver.quit()
        server.shutdown();server.server_close()
        dump(root/'benchmark.json',report)
    if not report.get('reached_target_frames'):raise RuntimeError('未达到目标采样数，查看隔离验证日志')

if __name__=='__main__':main()
