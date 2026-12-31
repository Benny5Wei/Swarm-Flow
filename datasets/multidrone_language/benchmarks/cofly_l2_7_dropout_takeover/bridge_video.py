"""Display four synchronized FPVs and the measured approach to the bridge."""

import math

import cv2
import numpy as np


INK = (234, 241, 250)
DIM = (156, 176, 198)
GRID = (45, 61, 79)
ACCENTS = ((55, 207, 241), (253, 189, 76), (119, 222, 169), (204, 160, 248))


def label(image, text, x, y, color=INK, scale=0.65):
    cv2.putText(image, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2, cv2.LINE_AA)


class BridgeVideo:
    def __init__(self, binding):
        self.binding = binding
        self.names = tuple(binding.task["names"])
        self.trails = {name: [] for name in self.names}
        site = binding.task["site"]
        start = site["start_center_ned_m"]
        goal = site["goal_center_ned_m"]
        self.center = (np.asarray(start) + goal) / 2
        self.scale = 795 / (goal[1] - start[1] + 12)
        self.base = np.full((1080, 1920, 3), (13, 21, 33), dtype=np.uint8)
        label(self.base, "L2-7   /   CITY SAMPLE", 26, 46, ACCENTS[0], 0.84)
        label(self.base, "Bridge inspection    /    Formation recovery", 380, 45, INK, 0.77)
        label(self.base, "TOP VIEW    /    FLIGHT TRACK", 1490, 110, DIM)
        self.base[135:965, 1480:1900] = (23, 35, 50)
        for i in range(-5, 6):
            y = round(550 + 5 * self.scale * i)
            cv2.line(self.base, (1480, y), (1899, y), GRID)
        for i in range(-2, 3):
            x = round(1690 + 5 * self.scale * i)
            cv2.line(self.base, (x, 135), (x, 964), GRID)
        for point, title in ((start, "START"), (goal, "FINISH")):
            y = self.project(point)[1]
            label(self.base, title, 1490, y - 8, DIM, 0.51)
        for key in ("Beacon_Left", "Beacon_Right"):
            xy = self.project(binding.task["landmarks"][key]["world_ned_m"])
            cv2.circle(self.base, xy, 19, DIM, 3, cv2.LINE_AA)
            label(self.base, "PIER", xy[0] - 19, xy[1] + 43, DIM, 0.49)
        cv2.line(self.base, (1500, 1005), (1500 + round(5 * self.scale), 1005), DIM, 3)
        label(self.base, "5 m", 1596, 1012, DIM, 0.55)
        label(self.base, "AIRCRAFT CAMERAS   /   SYNCHRONIZED", 26, 1040, DIM, 0.61)

    def project(self, position):
        dx, dy = (np.asarray(position) - self.center)[:2]
        return round(1690 - dx * self.scale), round(550 - dy * self.scale)

    def render(self, frame, images):
        canvas = self.base.copy()
        label(canvas, f"T + {frame['t_s']:05.2f} s", 1690, 45, INK, 0.82)
        for slot, name in enumerate(self.names):
            row = frame["agents"][name]
            position = self.binding.local(row["position_world_ned_m"])
            trail = self.trails[name]
            trail.append(self.project(position))
            lost = row.get("camera_lost", False)
            color = (255, 112, 103) if lost else ACCENTS[slot]
            x, y = 24 + 728 * (slot % 2), 80 + 464 * (slot // 2)
            canvas[y:y+40, x:x+704] = (26, 40, 56)
            canvas[y:y+40, x:x+6] = color
            label(canvas, f"DRONE  {slot + 1}", x + 19, y + 28, color)
            if lost:
                label(canvas, "MOTOR LOSS    /    FEED OFFLINE", x + 193, y + 246, color)
            else:
                speed = math.hypot(*row["velocity_world_ned_mps"])
                label(canvas, f"{speed:4.1f} m/s", x + 572, y + 28, DIM)
                canvas[y+40:y+436, x:x+704] = cv2.resize(images[name], (704, 396))
            cv2.polylines(canvas, [np.asarray(trail, np.int32)], False, color, 2, cv2.LINE_AA)
            px, py = trail[-1]
            cv2.circle(canvas, (px, py), 14, color, -1, cv2.LINE_AA)
            label(canvas, str(slot + 1), px - 6, py + 7, (13, 21, 33), 0.57)
        return canvas
