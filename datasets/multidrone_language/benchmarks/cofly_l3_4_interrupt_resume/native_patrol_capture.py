"""Isolated UnrealZoo capture for the native-landmark patrol."""
from contextlib import contextmanager
from fractions import Fraction
import io
import json
import math
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

import av
import cv2
import numpy as np

UZ_ROOT = Path(__file__).resolve().parents[4] / "downloads" / "unrealzoo"
PAWN = "/Game/Drone_Pack/Drone_Bp/BP_Drone_customized.BP_Drone_customized"
STEP = 0.1
HFOV = 92.0


def ned(p):
    return [p[0]/100, p[1]/100, -p[2]/100]


def ue(p):
    return [p[0]*100, p[1]*100, -p[2]*100]


def floats(reply):
    return [float(v) for v in str(reply).split()]


def wrap(deg):
    return (deg + 180.0) % 360.0 - 180.0


def pitch_yaw(eye, target):
    x, y, z = np.asarray(target) - eye
    return -math.degrees(math.atan2(z, math.hypot(x,y))), math.degrees(math.atan2(y,x))


def quat(pitch, yaw, roll=0.0):
    r, p, y = (math.radians(a)/2 for a in (roll, pitch, yaw))
    cr, cp, cy = map(math.cos, (r,p,y))
    sr, sp, sy = map(math.sin, (r,p,y))
    return [sr*cp*cy-cr*sp*sy, cr*sp*cy+sr*cp*sy, cr*cp*sy-sr*sp*cy, cr*cp*cy+sr*sp*sy]


def write_json(path, item):
    Path(path).write_text(json.dumps(item, ensure_ascii=False, indent=2)+"\n")


@contextmanager
def owned_scene(map_name, work, port, gpu, timeout, uz_root=UZ_ROOT):
    work.mkdir(parents=True, exist_ok=False)
    runtime = uz_root / "UnrealZoo_UE5_7_Linux_v3.1.5"
    app = "UnrealZoo_UE5_7"
    binaries = Path(app, "Binaries/Linux")
    (work / binaries).mkdir(parents=True)
    for part in (Path("Engine"), Path(app,"Content"), Path(app,"Plugins"), binaries/"libmujoco.so.3.9.0", binaries/"mujoco_plugin"):
        (work/part).symlink_to(runtime/part)
    executable = work/binaries/app
    shutil.copyfile(runtime/binaries/app, executable)
    executable.chmod(0o700)
    (executable.parent/"unrealcv.ini").write_text(
        f"[UnrealCV.Core]\nPort={port}\nWidth=1280\nHeight=720\nFOV=92\nDisableSKMAnnotation=true\nEnableInput=true\nEnableRightEye=false\n")
    log = work/"ue.log"
    cmd = [str(executable), app, map_name, "-RenderOffScreen", f"-graphicsadapter={gpu}", "-ResX=1280", "-ResY=720",
           "-nosplash", "-nosound", "-ExecCmds=r.DynamicGlobalIlluminationMethod 0,r.ReflectionMethod 0,r.Shadow.Virtual.Enable 0",
           "-ini:Engine:[/Script/Engine.Engine]:bUseFixedFrameRate=True,[/Script/Engine.Engine]:FixedFrameRate=60.0",
           f"-abslog={log}"]
    game = subprocess.Popen(cmd, cwd=work, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
    api = None
    try:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if game.poll() is not None:
                raise RuntimeError(f"UnrealZoo exited {game.returncode}; see {log}")
            if log.is_file():
                message = log.read_text(errors="replace")
                if f"Start listening on {port}" in message and "Sampling complete" in message:
                    break
            time.sleep(0.4)
        else:
            raise TimeoutError(f"UnrealZoo startup timed out; see {log}")
        for package in (uz_root/"runtime-packages", uz_root/"unrealzoo-gym"):
            sys.path.insert(0, str(package))
        from gym_unrealcv.envs.agent.character import Character_API
        api = Character_API(port=port, ip="127.0.0.1", resolution=(1280,720), comm_mode="tcp")
        api.check_connection()
        api.client.request("vset /action/game/pause")
        yield api
    finally:
        if api is not None:
            api.client.disconnect()
        if game.poll() is None:
            game.terminate()
            try:
                game.wait(timeout=15.0)
            except subprocess.TimeoutExpired:
                game.kill()
                game.wait()


class NativeFleet:
    def __init__(self, api):
        self.api = api
        self.client = api.client
        self.cameras = {"overview": 0}
        self.camera_pitch = {}
        self.prev = {}

    def step(self, ticks=6):
        reply = self.client.request(f"vset /action/game/step_ticks {ticks}")
        if "error" in str(reply).lower():
            raise RuntimeError(f"UnrealZoo fixed-step failure: {reply}")
        start = time.monotonic()
        while time.monotonic() - start < 15:
            if str(self.client.request("vget /action/game/is_paused")).strip().lower() == "true":
                return
            time.sleep(0.003)
        raise TimeoutError("Fixed-step physics did not pause")

    def place_camera(self, eye, pitch, yaw, hfov=HFOV):
        x,y,z = ue(eye)
        self.client.request(f"vset /camera/0/location {x} {y} {z}")
        self.client.request(f"vset /camera/0/rotation {pitch} {yaw} 0")
        self.client.request(f"vset /camera/0/fov {hfov}")
        self.step(2)

    def register(self, names):
        existing = set(str(self.client.request("vget /objects")).split())
        missing = set(names) - existing
        if missing:
            raise RuntimeError(f"Native patrol assets are missing: {sorted(missing)}")
        self.actor_colors = self.colors(names)
        positions = self.client.request([f"vget /object/{name}/location" for name in names])
        return dict(zip(names, (ned(floats(value)) for value in positions), strict=True))

    def find_native_patch(self, prefixes, center, radius_m):
        names = sorted(name for name in str(self.client.request("vget /objects")).split() if name.startswith(tuple(prefixes)))
        by_color = {}
        for start in range(0, len(names), 48):
            by_color.update((tuple(color), name) for name, color in self.colors(names[start:start + 48]).items())
        offsets = [(x, y) for x in (-radius_m, -radius_m / 2, 0.0, radius_m / 2, radius_m)
                   for y in (-radius_m, -radius_m / 2, 0.0, radius_m / 2, radius_m)]
        for dx, dy in sorted(offsets, key=lambda point: math.hypot(*point)):
            eye = [center[0] + dx, center[1] + dy, center[2] - 12.0]
            self.place_camera(eye, -89.9, 0.0, 45.0)
            mask = self.client.request("vget /camera/0/object_mask png", timeout=30)
            image = cv2.imdecode(np.frombuffer(mask, dtype=np.uint8), cv2.IMREAD_COLOR)
            if image is None:
                raise RuntimeError("Missing native boardwalk survey mask")
            y, x = image.shape[0] // 2, image.shape[1] // 2
            region = image[y - 25:y + 26, x - 25:x + 26]
            values, counts = np.unique(region.reshape(-1, 3), axis=0, return_counts=True)
            hits = [(int(count), by_color[tuple(value)], value) for value, count in zip(values, counts, strict=True)
                    if tuple(value) in by_color and count >= 300]
            if hits:
                _, actor, color = max(hits, key=lambda hit: hit[0])
                raw = self.client.request("vget /camera/0/depth npy", timeout=30)
                depth = np.load(io.BytesIO(raw))[y - 25:y + 26, x - 25:x + 26]
                surface_depth = float(np.median(depth[np.all(region == color, axis=2)])) / 100.0
                if 6.0 <= surface_depth <= 16.0:
                    return [actor], [eye[0], eye[1], eye[2] + surface_depth]
        raise RuntimeError(f"No native boardwalk surface was visible near {center}")

    def survey_ground(self, points):
        tops = {}
        for x, y, z in points:
            key = (round(float(x), 1), round(float(y), 1))
            if key in tops:
                continue
            start = [*key, z - 30]
            self.place_camera(start, -90.0, 0.0)
            raw = self.client.request("vget /camera/0/depth npy", timeout=30)
            image = np.load(io.BytesIO(raw))
            height, width = image.shape[:2]
            depth = float(np.min(image[height // 2 - 2:height // 2 + 3, width // 2 - 2:width // 2 + 3]))
            if not math.isfinite(depth) or not 0.0 < depth < 20_000.0:
                raise RuntimeError(f"No measured ground return at {key}")
            tops[key] = float(start[2] + depth / 100.0)
        return tops

    def ground_under(self, pos, samples):
        nearest = sorted(samples, key=lambda key: math.dist(key, pos[:2]))[:3]
        if not nearest or math.dist(nearest[0], pos[:2]) > 7.0:
            raise RuntimeError(f"Aircraft left the surveyed corridor at {pos}")
        return min(samples[key] for key in nearest)

    def colors(self, names):
        values = self.client.request([f"vget /object/{n}/color" for n in names])
        colors = {}
        for n,v in zip(names, values, strict=True):
            rgba = dict(re.findall(r"([RGBA])\s*=\s*(\d+)", v))
            colors[n] = [int(rgba[c]) for c in "BGR"] if rgba else [int(c) for c in v.split()[:3]][::-1]
        if len({tuple(c) for c in colors.values()}) != len(colors):
            raise RuntimeError("Native object masks do not uniquely identify the requested actors")
        return colors

    def visible(self, name):
        raw = self.client.request(f"vget /camera/{self.cameras[name]}/object_mask png", timeout=30)
        image = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise RuntimeError(f"Missing object mask from {name}")
        visible = []
        for actor, color in self.actor_colors.items():
            ys, xs = np.where(np.all(image == color, axis=2))
            if (len(xs) >= 70 and 2 <= xs.min() <= xs.max() < image.shape[1] - 2
                    and 2 <= ys.min() <= ys.max() < image.shape[0] - 2):
                visible.append(actor)
        return sorted(visible)

    def spawn(self, starts, look, overview):
        pp, yy = pitch_yaw(overview[0], overview[1])
        self.place_camera(overview[0], pp, yy)
        for name,pos in starts.items():
            x,y,z = ue(pos)
            pitch,yaw = pitch_yaw(pos, look[name])
            self.api.new_obj_fromPath(PAWN,name,[x,y,z+1600],[0,yaw,0])
            for cmd in (f"vset /object/{name}/scale 0.1 0.1 0.1", f"vbp {name} set_random 0",
                        f"vbp {name} set_interval 1000", f"vset /object/{name}/location {x} {y} {z}",
                        f"vbp {name} set_phy 1", f"vbp {name} set_rotation {yaw-180}",
                        f"vbp {name} nav_update_collision", f"vbp {name} set_move 0 0 0 0",
                        f"vbp {name} set_cam 0 40 0 0 {pitch:.3f} 90"):
                self.client.request(cmd)
            self.camera_pitch[name] = pitch
        self.step(4)
        tokens = str(self.client.request("vget /cameras")).split()
        for name in starts:
            self.cameras[name] = next(i for i,v in enumerate(tokens) if f"CID-{name}-" in v)
            self.client.request(f"vset /camera/{self.cameras[name]}/fov {HFOV}")
            pitch, yaw = pitch_yaw(starts[name], look[name])
            actual_yaw = floats(self.client.request(f"vget /camera/{self.cameras[name]}/rotation"))[1]
            if abs(wrap(yaw - actual_yaw)) > 4.0:
                self.client.request(f"vbp {name} set_cam 0 40 0 0 {pitch:.3f} {90.0+wrap(yaw-actual_yaw):.3f}")
        self.step(2)

    def read(self, names, index, ground_samples):
        stamp = 1_000_000_000 + index*100_000_000
        agents = {}
        for name in names:
            pos = ned(floats(self.client.request(f"vget /object/{name}/location")))
            rot = floats(self.client.request(f"vget /object/{name}/rotation"))
            collision = bool(int(json.loads(str(self.client.request(f"vbp {name} get_hit"))).get("Hit",0)))
            speed = (np.asarray(pos)-self.prev[name])/STEP if name in self.prev else np.zeros(3)
            self.prev[name] = np.asarray(pos)
            row = {"position_world_ned_m":pos,"velocity_world_ned_mps":speed.tolist(),
                   "quaternion_xyzw":quat(*rot),"yaw_deg":rot[1],"collision":collision}
            agents[name] = row
            camera = self.cameras[name]
            cp = ned(floats(self.client.request(f"vget /camera/{camera}/location")))
            cr = floats(self.client.request(f"vget /camera/{camera}/rotation"))
            row["camera"] = {"position_world_ned_m":cp,"quaternion_xyzw":quat(*cr),"size_px":[1280,720],
                             "hfov_deg":HFOV,"simulation_timestamp_ns":stamp,"visible_actors":self.visible(name)}
            row["ground_z_ned_m"] = self.ground_under(pos, ground_samples)
        return {"frame":index,"t_s":index*STEP,"simulation_timestamp_ns":stamp,"agents":agents}

    def images(self):
        out = {}
        for name, camera in self.cameras.items():
            raw = self.client.request(f"vget /camera/{camera}/lit bmp", timeout=30)
            out[name] = self.api.decoder.decode_img(raw,"bmp",False)[:,:,:3].copy()
        return out

    def command(self, frame, goals, next_goals, look):
        for name, target in goals.items():
            agent = frame["agents"][name]
            pos = np.asarray(agent["position_world_ned_m"])
            v = (np.asarray(next_goals[name])-target)/STEP + 2.4*(target-pos) - 0.18*np.asarray(agent["velocity_world_ned_mps"])
            pitch,yaw = pitch_yaw(pos, look[name])
            yawr = math.radians(agent["yaw_deg"])
            axes = np.asarray([[math.cos(yawr),math.sin(yawr),0],[-math.sin(yawr),math.cos(yawr),0],[0,0,-1]])
            vector = np.clip((axes@v)/[8.5,8.5,3.5],-1,1)
            yaw_command = np.clip(wrap(yaw-agent["yaw_deg"])/25,-1,1)
            self.client.request(f"vbp {name} set_move {vector[0]:.4f} {vector[1]:.4f} {vector[2]:.4f} {yaw_command:.4f}")
            if abs(pitch - self.camera_pitch[name]) >= 1.0:
                self.client.request(f"vbp {name} set_cam 0 40 0 0 {pitch:.3f} 90")
                self.camera_pitch[name] = pitch
        self.step()


class DemoVideo:
    def __init__(self, path):
        self.output = av.open(str(path), mode="w", options={"movflags":"faststart"})
        self.stream = self.output.add_stream("libx264", rate=10)
        self.stream.width, self.stream.height, self.stream.pix_fmt = 1920,1080,"yuv420p"
        self.stream.options = {"crf":"24","preset":"fast","threads":"2","bf":"0"}
        self.stream.time_base = Fraction(1,10)

    def add(self, frame, images, title, status):
        canvas = np.zeros((1080,1920,3),dtype=np.uint8)
        canvas[:720,:1280] = cv2.resize(images["overview"],(1280,720))
        for index, (name, image) in enumerate((row for row in images.items() if row[0] != "overview")):
            y = 270*index
            canvas[y:y+270,1280:] = cv2.resize(image,(640,270))
            cv2.putText(canvas,name,(1295,y+29),cv2.FONT_HERSHEY_SIMPLEX,0.7,(255,255,255),1)
        cv2.putText(canvas, title, (28,770),cv2.FONT_HERSHEY_SIMPLEX,1,(250,250,250),2)
        cv2.putText(canvas, f"{frame['t_s']:.1f}s | {status}", (28,818),cv2.FONT_HERSHEY_SIMPLEX,0.7,(250,250,250),1)
        picture = av.VideoFrame.from_ndarray(canvas, format="bgr24")
        picture.pts = frame["frame"]
        picture.time_base = Fraction(1,10)
        for packet in self.stream.encode(picture):
            self.output.mux(packet)

    def close(self):
        for packet in self.stream.encode():
            self.output.mux(packet)
        self.output.close()
