"""Fixed-step UnrealZoo capture of native objects and multi-drone state."""
from contextlib import contextmanager
from fractions import Fraction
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

BENCHMARKS = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BENCHMARKS))
from cofly_l2_7_dropout_takeover.motor_loss import MotorLoss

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
        self.fault = None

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

    def actors(self, pattern):
        compiled = re.compile(pattern, re.I)
        names = [n for n in str(self.client.request("vget /objects")).split() if compiled.search(n)]
        return dict(zip(names, (ned(floats(v)) for v in self.client.request([f"vget /object/{n}/location" for n in names])), strict=True))

    def colors(self, names):
        values = self.client.request([f"vget /object/{n}/color" for n in names])
        colors = {}
        for n,v in zip(names, values, strict=True):
            rgba = dict(re.findall(r"([RGBA])\s*=\s*(\d+)", v))
            colors[n] = [int(rgba[c]) for c in "BGR"] if rgba else [int(c) for c in v.split()[:3]][::-1]
        if len({tuple(c) for c in colors.values()}) != len(colors):
            raise RuntimeError("Native object masks do not uniquely identify the requested actors")
        return colors

    def object_mask(self, name):
        raw = self.client.request(f"vget /camera/{self.cameras[name]}/object_mask png", timeout=30)
        return cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)

    def visible(self, name, colors, image=None, red_only=False, minimum_area=40, *, mask_img=None):
        if mask_img is None:
            mask_img = self.object_mask(name)
        visible = []
        for actor,c in colors.items():
            mask = np.all(mask_img == c, axis=2)
            if np.count_nonzero(mask) < minimum_area:
                continue
            if red_only:
                b,g,r = map(float,np.median(image[mask],axis=0))
                if r < max(1.24*g,1.30*b) or r - max(g,b) < 12:
                    continue
            visible.append(actor)
        return sorted(visible)

    def spawn(self, starts, look, overview):
        pp, yy = pitch_yaw(overview[0], overview[1])
        self.place_camera(overview[0], pp, yy)
        for index,(name,pos) in enumerate(starts.items()):
            x,y,z = ue(pos)
            pitch,yaw = pitch_yaw(pos, look[name])
            self.api.new_obj_fromPath(PAWN,name,[x,y,z+1600+400*index],[0,yaw,0])
            for cmd in (f"vset /object/{name}/scale 0.1 0.1 0.1", f"vbp {name} set_random 0",
                        f"vbp {name} set_interval 1000", f"vset /object/{name}/location {x} {y} {z}",
                        f"vbp {name} set_phy 1", f"vbp {name} set_rotation {yaw-180}",
                        f"vbp {name} set_move 0 0 0 0",
                        f"vbp {name} set_cam 0 40 0 0 {pitch:.3f} 90"):
                self.client.request(cmd)
            response = json.loads(self.client.request(f"vbp {name} nav_update_collision"))
            if float(response.get("ReturnValue",-1)) <= 0.0:
                raise RuntimeError(f"Invalid simulated collision radius for {name}")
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

    def read(self, names, index):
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
            if self.fault is not None and name == self.fault.agent:
                row["camera_lost"] = True
                continue
            camera = self.cameras[name]
            cp = ned(floats(self.client.request(f"vget /camera/{camera}/location")))
            cr = floats(self.client.request(f"vget /camera/{camera}/rotation"))
            row["camera"] = {"position_world_ned_m":cp,"quaternion_xyzw":quat(*cr),"size_px":[1280,720],
                             "hfov_deg":HFOV,"simulation_timestamp_ns":stamp}
        return {"frame":index,"t_s":index*STEP,"simulation_timestamp_ns":stamp,"agents":agents}

    def images(self):
        out = {}
        for name, camera in self.cameras.items():
            if self.fault is not None and self.fault.agent == name:
                out[name] = np.zeros_like(out["overview"])
                continue
            raw = self.client.request(f"vget /camera/{camera}/lit bmp", timeout=30)
            out[name] = self.api.decoder.decode_img(raw,"bmp",False)[:,:,:3].copy()
        return out

    def inject(self, frame, name, ground_z):
        agent = frame["agents"][name]
        self.fault = MotorLoss(self.client, name, agent["position_world_ned_m"], frame["t_s"], ground_z=ground_z)
        agent.pop("camera")
        agent["camera_lost"] = True
        return {"event_type":"logical_node_dropout","mechanism":"simulator_power_loss","agent":name,"frame":frame["frame"],"t_s":frame["t_s"]}

    def command(self, frame, goals, next_goals, look, *, aim_from_camera=False):
        for name, target in goals.items():
            if self.fault is not None and name == self.fault.agent:
                continue
            agent = frame["agents"][name]
            pos = np.asarray(agent["position_world_ned_m"])
            v = (np.asarray(next_goals[name])-target)/STEP + 2.4*(target-pos) - 0.18*np.asarray(agent["velocity_world_ned_mps"])
            eye = agent["camera"]["position_world_ned_m"] if aim_from_camera else pos
            pitch,yaw = pitch_yaw(eye, look[name])
            yawr = math.radians(agent["yaw_deg"])
            axes = np.asarray([[math.cos(yawr),math.sin(yawr),0],[-math.sin(yawr),math.cos(yawr),0],[0,0,-1]])
            vector = np.clip((axes@v)/[8.5,8.5,3.0],-1,1)
            if abs(wrap(yaw-agent["yaw_deg"])) > 0.4:
                self.client.request(f"vbp {name} set_rotation {yaw-180:.3f}")
            self.client.request(f"vbp {name} set_move {vector[0]:.4f} {vector[1]:.4f} {vector[2]:.4f} 0")
            if abs(pitch - self.camera_pitch[name]) >= 1.0:
                self.client.request(f"vbp {name} set_cam 0 40 0 0 {pitch:.3f} 90")
                self.camera_pitch[name] = pitch
        if self.fault is not None:
            self.fault.advance(frame["t_s"]+STEP)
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
