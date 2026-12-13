"""Native-picker panel regression against an isolated fixture API; never runs UE."""
import copy
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import threading
import traceback
from urllib.parse import parse_qs, urlsplit

from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.firefox.service import Service
from selenium.webdriver.support.ui import WebDriverWait


ROOT = Path(__file__).resolve().parents[2]
OUT = Path(os.environ.get("MANUAL_SELECTION_BROWSER_OUTPUT", str(
    ROOT / "design/selection_library_preview_20261113/validation/frontend")))
OUT.mkdir(parents=True, exist_ok=True)
REF = {"id": "SEL_0123456789abcdef", "revision": 4, "sha256": "a" * 64}
REQUEST = {
    "scene_id": "citysample", "instruction_class": "F",
    "instruction": "三角编队，飞到红色墙面区域前方，停止。", "drone_count": 3,
    "spawn_preset_id": "manual_" + REF["id"], "selection_ref": REF,
    "initial_state": {"mode": "airborne_formation", "formation": "triangle",
                      "heading_degrees": 0, "center_world_ned_m": [-42, 17, 1],
                      "policy_version": "airborne-start-v1"},
    "spawn_positions_ned_m": [dict(vehicle_name=f"Drone{i+1}", x=x, y=y, z=1)
                              for i, (x, y) in enumerate([(-43, 15), (-40, 17), (-43, 19)])],
    "safety_confirmed": False,
    "capture": {"third_person_native_resolution": "1920×1080", "obstacle_avoidance_enabled": True},
}
PREVIEW = {"landmark_name": "红色墙面区域", "drone_count": 3, "formation": "triangle",
           "center_world_ned_m": [-42, 17, 1], "heading_degrees": 0,
           "approach_world_ned_m": [-35, 17, 1]}
SESSION_ID = "SEL_fedcba9876543210"
VARIANT_REF = {"id": "SEL_1111111111111111", "revision": 5, "sha256": "b" * 64}
VARIANT_REQUEST = copy.deepcopy(REQUEST)
VARIANT_REQUEST.update(selection_ref=VARIANT_REF, spawn_preset_id="manual_"+VARIANT_REF["id"],
    instruction="V字编队，飞到红色墙面区域前方，停止。")
VARIANT_REQUEST["initial_state"]["formation"] = "v"
VARIANT_REQUEST["spawn_positions_ned_m"] = [
    dict(vehicle_name=f"Drone{i+1}", x=x, y=y, z=1)
    for i, (x, y) in enumerate([(-40, 17), (-43, 14), (-43, 20)])]
REQUESTS = {REF["id"]: (REF, REQUEST), VARIANT_REF["id"]: (VARIANT_REF, VARIANT_REQUEST)}
fixture = {"role": "operator", "session": None, "posts": [], "selection_reads": 0, "saved": []}
def library_item(ref, request):
    return {"id":ref["id"], "selection_ref":ref, "created_at":"2026-11-13T00:00:00Z",
        "scene_id":"citysample", "spawn_group_id":"spawn_fixture", "target_group_id":"target_fixture",
        "spawn_center_world_ned_m":request["initial_state"]["center_world_ned_m"],
        "heading_degrees":request["initial_state"]["heading_degrees"], "landmark_name":"红色墙面区域",
        "approach_world_ned_m":[-35,17,1], "formation":request["initial_state"]["formation"], "drone_count":3,
        "instruction": request["instruction"]}
report = {"kind": "isolated_fixture_browser_regression", "real_ue": False, "real_flight": False,
          "checks": [], "script_errors": [], "unexpected_requests": [], "passed": False}


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(ROOT / "frontend"), **kwargs)

    def log_message(self, *_):
        pass

    def send_json(self, data, status=200):
        raw = json.dumps(data, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        url = urlsplit(self.path)
        path = url.path
        if path == "/api/auth/status":
            return self.send_json({"enabled": False, "identity": {
                "username": "fixture", "role": fixture["role"], "authenticated": False}})
        if path == "/api/scenes":
            return self.send_json([{"id": "citysample", "available": True, "spawn_revision": "fixture"}])
        if path in ("/api/console/templates", "/api/collections"):
            return self.send_json([])
        if path == "/api/health":
            active = fixture["session"] and fixture["session"]["status"] in ("loading", "selecting", "ready")
            return self.send_json({"collection_busy": False, "busy": False, "any_busy": bool(active),
                                   "busy_owner": "selection" if active else None, "active_id": None,
                                   "scene": {"scene_id": "citysample", "status": "ready",
                                             "message": "隔离的浏览器界面验证"}, "free_disk_gb": 100})
        if path == "/api/selections":
            return self.send_json({"items":fixture["saved"]})
        if path == "/api/selection-sessions/" + SESSION_ID:
            return self.send_json(fixture["session"])
        if path.startswith("/api/selections/"):
            ref, request = REQUESTS[path.rsplit("/",1)[-1]]
            query = parse_qs(url.query)
            if query != {"revision": [str(ref["revision"])], "sha256": [ref["sha256"]]}:
                report["unexpected_requests"].append(self.path)
                return self.send_json({"error": "wrong immutable reference"}, 400)
            fixture["selection_reads"] += 1
            return self.send_json({"request": request, "selection_ref": ref})
        if path == "/":
            hook = "<script>window.__uiErrors=[];addEventListener('error',e=>{if(e.message)window.__uiErrors.push(e.message)});addEventListener('unhandledrejection',e=>window.__uiErrors.push(String(e.reason)));</script>"
            raw = (ROOT / "frontend/index.html").read_text().replace("<head>", "<head>" + hook, 1).encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            return self.wfile.write(raw)
        if path == "/favicon.ico":
            self.send_response(204)
            return self.end_headers()
        if path.startswith("/api/"):
            report["unexpected_requests"].append(self.path)
            return self.send_json({"error": "unexpected fixture route"}, 404)
        return super().do_GET()

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
        fixture["posts"].append({"path": self.path, "body": body})
        if self.path == "/api/selection-sessions":
            assert body.get("scene_id") == "citysample", body
            if "reuse" in body:
                assert body["reuse"] in ("spawn", "all")
                assert body["source_selection_ref"] in (REF, VARIANT_REF)
            else:
                assert body == {"scene_id": "citysample"}, body
            fixture["session"] = {"id": SESSION_ID, "status": "loading", "revision": 0}
            return self.send_json(fixture["session"])
        if self.path == "/api/selection-sessions/" + SESSION_ID + "/save":
            assert body == {"revision": fixture["session"]["revision"]}, body
            ref, request = (REF, REQUEST) if body["revision"] == 4 else (VARIANT_REF, VARIANT_REQUEST)
            if not any(item["id"] == ref["id"] for item in fixture["saved"]):
                fixture["saved"].append(library_item(ref, request))
            fixture["session"].setdefault("saved_configurations", {})[str(body["revision"])] = ref
            fixture["session"]["last_saved_selection_ref"] = ref
            return self.send_json({"session":fixture["session"], "saved":{
                "id":ref["id"], "status":"selected", "revision":ref["revision"], "request":request,
                "selection_ref":ref, "preview":PREVIEW}})
        if self.path == "/api/selection-sessions/" + SESSION_ID + "/preview":
            assert fixture["session"]["status"] == "ready"
            assert body == {"revision": fixture["session"]["revision"]}, body
            fixture["session"]["route_preview"] = {"status":"planning", "message":"正在规划并检查轨迹"}
            return self.send_json(fixture["session"])
        if self.path == "/api/selection-sessions/" + SESSION_ID + "/cancel":
            fixture["session"] = {"id": SESSION_ID, "status": "cancelled", "revision": 0}
            return self.send_json(fixture["session"])
        # No /api/plan, /api/scene/start or /api/collections mutation is allowed.
        report["unexpected_requests"].append(self.path)
        return self.send_json({"error": "unexpected mutation; flight is forbidden in this fixture"}, 409)


server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
threading.Thread(target=server.serve_forever, daemon=True).start()
options = webdriver.FirefoxOptions()
options.add_argument("-headless")
options.binary_location = "/snap/firefox/current/usr/lib/firefox/firefox"
service = Service("/snap/firefox/current/usr/lib/firefox/geckodriver",
                  service_args=["--profile-root", str(OUT)], log_output=str(OUT / "browser-driver.log"))
driver = None
try:
    driver = webdriver.Firefox(options=options, service=service)
    driver.set_window_size(1540, 1100)
    wait = WebDriverWait(driver, 15)
    base = f"http://127.0.0.1:{server.server_port}"

    def element(ident):
        return driver.find_element(By.ID, ident)

    def click(ident):
        node = element(ident)
        driver.execute_script('arguments[0].scrollIntoView({block:"center",behavior:"instant"})', node)
        node.click()

    def errors():
        report["script_errors"].extend(driver.execute_script("return window.__uiErrors||[]"))
        driver.execute_script("window.__uiErrors=[]")

    def check(name):
        errors()
        assert not report["script_errors"], report["script_errors"]
        assert not report["unexpected_requests"], report["unexpected_requests"]
        report["checks"].append(name)

    def read_draft():
        return driver.execute_script("return JSON.parse(localStorage.getItem('swarm.capture.draft.v1')||'null')")

    driver.get(base + "/#sceneSelection")
    wait.until(lambda _: element("instruction").get_attribute("value") ==
               "Fly in a triangular formation to the position in front of the selected surface region, then stop.")
    wait.until(lambda _: element("enterSelection").is_enabled())
    driver.execute_script("arguments[0].value='';arguments[0].dispatchEvent(new Event('input',{bubbles:true}))", element("instruction"))
    assert not element("safety").is_selected()
    click("enterSelection")
    wait.until(lambda _: element("selectionStatus").get_attribute("data-status") == "loading")
    assert fixture["posts"] == [{"path": "/api/selection-sessions", "body": {"scene_id": "citysample"}}]
    assert not element("missionFields").is_enabled()
    assert element("cancelSelection").is_enabled()
    check("empty instruction and unchecked safety can enter UE; session controls remain usable while form is locked")

    fixture["session"] = {"id": SESSION_ID, "status": "ready", "revision": REF["revision"], "preview": PREVIEW}
    wait.until(lambda _: element("commitSelection").is_enabled())
    assert "红色墙面区域" in element("selectionPreview").text
    assert element("previewSelection").is_enabled()
    click("previewSelection")
    wait.until(lambda _: element("selectionRoutePreview").get_attribute("data-status") == "planning")
    assert not element("previewSelection").is_enabled()
    assert fixture["posts"][-1] == {"path":"/api/selection-sessions/"+SESSION_ID+"/preview", "body":{"revision":4}}
    fixture["session"]["route_preview"] = {"status":"ready", "route_length_m":12.34, "turn_count":2,
        "static_geometry_verified":True, "flight_verified":False, "estimated_motion_budget_s":30}
    wait.until(lambda _: element("selectionRoutePreview").get_attribute("data-status") == "ready")
    assert "路径 12.3 m" in element("selectionRoutePreview").text
    assert "2 处转弯" in element("selectionRoutePreview").text
    assert "静态规划预览" in element("selectionRoutePreview").text
    assert element("previewSelection").is_enabled()
    element("sceneSelection").screenshot(str(OUT / "selection-route-ready.png"))
    check("route preview sends only current revision, blocks duplicates and polls static route summary without capture")
    click("commitSelection")
    wait.until(lambda _: len(fixture["saved"]) == 1)
    wait.until(lambda _: "已保存 1 个编队配置" in element("selectionLibraryStatus").text)
    assert not element("missionFields").is_enabled()
    assert element("spawnPreset").get_attribute("value") != REQUEST["spawn_preset_id"]
    assert element("instruction").get_attribute("value") == ""
    assert element("cancelSelection").is_enabled()
    assert not element("commitSelection").is_enabled()
    assert not driver.find_element(By.CSS_SELECTOR, '[data-selection-action="load"]').is_enabled()
    check("saving keeps UE session active and stores configuration without loading a capture draft")

    fixture["session"] = {"id":SESSION_ID, "status":"selecting", "revision":5,
        "preview":{**PREVIEW, "formation":"v"}, "route_preview":{"status":"stale", "route_length_m":12.34, "turn_count":2}}
    wait.until(lambda _: element("selectionRoutePreview").get_attribute("data-status") == "stale")
    assert not element("previewSelection").is_enabled()
    assert "旧轨迹已失效" in element("selectionRoutePreview").text
    assert "12.3" not in element("selectionRoutePreview").text
    check("changing formation invalidates the old route and hides its metrics")
    fixture["session"]["status"] = "ready"
    wait.until(lambda _: element("commitSelection").is_enabled())
    click("commitSelection")
    wait.until(lambda _: len(fixture["saved"]) == 2)
    wait.until(lambda _: "已保存 2 个编队配置" in element("selectionLibraryStatus").text)
    assert len(driver.find_elements(By.CSS_SELECTOR, '.selection-spawn-group')) == 1
    assert len(driver.find_elements(By.CSS_SELECTOR, '.selection-target-group')) == 1
    assert len(driver.find_elements(By.CSS_SELECTOR, '.selection-target-group option')) == 2
    check("same spawn and target retain two independently saved formation options")

    click("cancelSelection")
    wait.until(lambda _: element("missionFields").is_enabled())
    wait.until(lambda _: driver.find_element(By.CSS_SELECTOR, '[data-selection-action="load"]').is_enabled())
    assert len(fixture["saved"]) == 2
    select = driver.find_element(By.CSS_SELECTOR, '.selection-target-group select')
    driver.execute_script("arguments[0].value=arguments[1];arguments[0].dispatchEvent(new Event('change',{bubbles:true}))",select,
        f'{VARIANT_REF["id"]}:{VARIANT_REF["revision"]}:{VARIANT_REF["sha256"]}')
    node = driver.find_element(By.CSS_SELECTOR, '[data-selection-action="load"]')
    driver.execute_script('arguments[0].scrollIntoView({block:"center",behavior:"instant"})',node)
    node.click()
    wait.until(lambda _: element("spawnPreset").get_attribute("value") == VARIANT_REQUEST["spawn_preset_id"])
    assert not element("safety").is_selected()
    english = "Fly in a V-shaped formation to the position in front of the selected surface region, then stop."
    assert element("instruction").get_attribute("value") == english
    assert driver.find_element(By.CSS_SELECTOR, '.selection-instruction').text == english
    assert element("instruction").get_dom_attribute("translate") == "no"
    assert element("initialFormation").get_attribute("value") == "v"
    for ident in ("scene", "droneCount", "spawnPreset", "initialMode", "initialFormation", "spawnZ", "spawnHeading"):
        assert not element(ident).is_enabled(), ident
    wait.until(lambda _: read_draft() and read_draft()["request"].get("selection_ref") == VARIANT_REF)
    check("explicit variant load verifies reference and leaves safety consent cleared")
    element("sceneSelection").screenshot(str(OUT / "selection-library-desktop.png"))

    reads_before = fixture["selection_reads"]
    errors()
    driver.refresh()
    wait.until(lambda _: element("spawnPreset").get_attribute("value") == VARIANT_REQUEST["spawn_preset_id"])
    wait.until(lambda _: element("clearSelection").is_enabled())
    assert fixture["selection_reads"] > reads_before
    assert not element("safety").is_selected()
    assert element("instruction").get_attribute("value") == english
    check("browser refresh restores an explicitly loaded draft through server reference lookup")

    click("clearSelection")
    wait.until(lambda _: element("droneCount").is_enabled())
    assert element("spawnPreset").get_attribute("value") == "spawn2"
    wait.until(lambda _: "selection_ref" not in read_draft()["request"])
    assert len(fixture["saved"]) == 2
    check("clear draft preserves saved point and formation options")

    node=driver.find_element(By.CSS_SELECTOR, '[data-selection-action="reuse-spawn"]')
    driver.execute_script('arguments[0].scrollIntoView({block:"center",behavior:"instant"})',node)
    node.click()
    wait.until(lambda _: element("cancelSelection").is_enabled())
    assert fixture["posts"][-1]["body"]["reuse"] == "spawn"
    assert fixture["posts"][-1]["body"]["source_selection_ref"] in (REF,VARIANT_REF)
    click("cancelSelection")
    wait.until(lambda _: element("enterSelection").is_enabled())
    assert fixture["session"]["status"] == "cancelled"
    check("reuse spawn opens a fresh selection session with an explicit immutable source")

    # A real 430 CSS-pixel viewport avoids Firefox's minimum outer-window width.
    frame = driver.execute_script("const f=document.createElement('iframe');f.src=arguments[0];f.style.cssText='position:fixed;left:0;top:0;width:430px;height:900px;border:0;z-index:10000;background:white';document.body.append(f);return f", base + "/")
    driver.switch_to.frame(frame)
    wait.until(lambda _: element("enterSelection").is_enabled())
    assert driver.execute_script("return innerWidth") == 430
    assert driver.execute_script("return document.documentElement.scrollWidth<=innerWidth+1"), "mobile horizontal overflow"
    check("430px selection layout has no horizontal overflow")
    driver.switch_to.default_content()
    frame.screenshot(str(OUT / "selection-mobile.png"))
    driver.execute_script("arguments[0].remove()", frame)

    fixture["role"] = "viewer"
    errors()
    driver.refresh()
    wait.until(lambda _: driver.execute_script("return window.consoleIdentity?.role") == "viewer")
    wait.until(lambda _: element("connectionText").text == "采集服务已连接")
    assert not element("enterSelection").is_enabled()
    assert not element("commitSelection").is_enabled()
    assert not element("cancelSelection").is_enabled()
    assert not element("previewSelection").is_enabled()
    check("viewer cannot enter, commit or cancel a selection")
    assert all("selection-sessions" in item["path"] for item in fixture["posts"])
    report["posts"] = copy.deepcopy(fixture["posts"])
    report["passed"] = True
except Exception:
    report["failure"] = traceback.format_exc()
    if driver:
        driver.save_screenshot(str(OUT / "failure.png"))
        report["script_errors"].extend(driver.execute_script("return window.__uiErrors||[]"))
    raise
finally:
    (OUT / "browser-report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    if driver:
        driver.quit()
    server.shutdown()
    server.server_close()
    print(json.dumps(report, ensure_ascii=False, indent=2))
