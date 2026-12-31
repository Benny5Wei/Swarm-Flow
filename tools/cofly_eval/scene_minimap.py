"""Overlay a north-up aerial photograph and eight drone headings on a replay."""

from __future__ import annotations

import cv2
import numpy as np


class MiniMap:
    """Reuse one instance per 1920 × 1080 replay, with drones in stable ID order."""

    SIZE = 370
    ORIGIN = (1510, 80)
    TRACK_MARGIN = 61
    SEEK_SECONDS = 0.25
    INK = (19, 13, 7)
    WHITE = (244, 243, 233)
    COLORS = [(255, 222, 91)] * 4 + [(89, 166, 255)] * 4
    FONT = cv2.FONT_HERSHEY_SIMPLEX
    AA = cv2.LINE_AA

    def __init__(
        self,
        top_bgr: np.ndarray,
        center_xy: tuple[float, float] | list[float],
        meters_per_px: float,
        all_positions: np.ndarray,
    ) -> None:
        """Fit NED tracks of shape (frames, 8, 3) to a fixed map.

        The photograph has +X north up and +Y east right. Its center_xy and
        meters_per_px refer to the ground plane in the same NED coordinate system.
        """
        xy = np.asarray(all_positions)[..., :2].reshape(-1, 2)
        self.center = (xy.max(0) + xy.min(0)) / 2
        span = np.ptp(xy, axis=0).max()
        usable = self.SIZE - 2 * self.TRACK_MARGIN
        self.scale = usable / span if span else 1 / meters_per_px
        self.base = self._background(top_bgr, center_xy, meters_per_px)
        self.last_time = -1
        self.offsets = None

    def _project(self, xy: np.ndarray) -> np.ndarray:
        return (xy - self.center)[..., ::-1] * (self.scale, -self.scale) + self.SIZE / 2

    def _background(
        self,
        photo: np.ndarray,
        center: tuple[float, float] | list[float],
        meters_per_px: float,
    ) -> np.ndarray:
        h, w = photo.shape[:2]
        factor = self.scale * meters_per_px
        u, v = self._project(np.array(center)) - factor * np.array([w, h]) / 2
        transform = np.array([[factor, 0, u], [0, factor, v]])
        size = self.SIZE
        aerial = cv2.warpAffine(photo, transform, (size, size), flags=cv2.INTER_LINEAR)
        gray = cv2.cvtColor(aerial, cv2.COLOR_BGR2GRAY)
        gray = cv2.addWeighted(gray, 1.4, cv2.GaussianBlur(gray, (9, 9), 0), -0.4, 0)
        panel = cv2.addWeighted(
            cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR), 0.38, aerial, 0.05, 0
        )
        panel = cv2.add(panel, (27, 16, 7, 0))
        panel[:30] = panel[-28:] = self.INK
        cv2.putText(
            panel, "FLIGHT MAP", (13, 21), self.FONT, 0.48, self.WHITE, 1, self.AA
        )
        cv2.putText(panel, "N", (324, 21), self.FONT, 0.48, self.WHITE, 1, self.AA)
        cv2.fillConvexPoly(
            panel,
            np.array([[350, 6], [356, 23], [350, 19], [344, 23]]),
            self.WHITE,
            self.AA,
        )

        meters = 75 / self.scale
        unit = 10 ** np.floor(np.log10(meters))
        span = min((unit, 2 * unit, 5 * unit, 10 * unit), key=lambda x: abs(x - meters))
        end = 13 + int(round(self.scale * span))
        cv2.line(panel, (13, 356), (end, 356), self.WHITE, 1, self.AA)
        for x in (13, end):
            cv2.line(panel, (x, 352), (x, 360), self.WHITE, 1, self.AA)
        cv2.putText(
            panel,
            f"{span:g} m",
            (end + 8, 361),
            self.FONT,
            0.42,
            self.WHITE,
            1,
            self.AA,
        )
        cv2.putText(
            panel, "01 - 04", (214, 361), self.FONT, 0.42, self.COLORS[0], 1, self.AA
        )
        cv2.putText(
            panel, "05 - 08", (296, 361), self.FONT, 0.42, self.COLORS[-1], 1, self.AA
        )
        cv2.rectangle(panel, (0, 0), (size - 1, size - 1), (143, 132, 116))
        return panel

    def _labels(self, points: np.ndarray, elapsed: float) -> np.ndarray:
        # Keep the actual dots fixed. Only the callouts repel one another.
        initial = (
            self.offsets is None
            or not 0 <= elapsed - self.last_time < self.SEEK_SECONDS
        )
        if initial:
            angles = np.arange(len(points)) * (2 * np.pi / len(points))
            neighbors = points[:, None] - points
            weights = 1 / (1 + (neighbors * neighbors).sum(-1) / 600)
            outward = (neighbors * weights[..., None]).sum(1) / weights.sum(
                1, keepdims=True
            )
            outward += np.stack((np.cos(angles), np.sin(angles)), axis=1) * 3
            lengths = np.linalg.norm(outward, axis=1, keepdims=True)
            self.offsets = 35 * outward / np.maximum(lengths, 0.01)
        labels = points + self.offsets
        anchors = labels.copy()
        count = len(points)
        distance = np.repeat([46.0, 27.0], count)
        indices = np.arange(count)
        for iteration in range(60 if initial else 10):
            delta = labels[:, None] - np.concatenate((labels, points))
            dist = np.sqrt((delta * delta).sum(-1)).clip(0.001)
            forces = delta * np.maximum(distance / dist - 1, 0)[..., None]
            shift = forces[:, :count].sum(axis=1)
            closest = dist[:, count:].argmin(axis=1) + count
            shift += forces[indices, closest]
            if iteration < 3:
                direction = labels - points
                pull = (
                    32 / np.linalg.norm(direction, axis=1, keepdims=True).clip(0.001)
                    - 1
                )
                labels += direction * pull * 0.08 + (anchors - labels) * 0.3
            labels = np.clip(labels + 0.45 * shift, (24, 54), (345, 317))
        self.last_time = elapsed
        self.offsets = labels - points
        return np.rint(labels).astype(np.int32)

    def draw(
        self,
        frame_bgr: np.ndarray,
        positions: np.ndarray,
        quats: np.ndarray,
        elapsed: float,
    ) -> None:
        """Draw in place from NED positions, unit XYZW quaternions and elapsed seconds."""
        x, y = self.ORIGIN
        tile = frame_bgr[y : y + self.SIZE, x : x + self.SIZE]
        tile[:] = self.base
        points = self._project(np.asarray(positions)[:, :2])
        labels = self._labels(points, elapsed)
        points = np.rint(points).astype(np.int32)
        qx, qy, qz, qw = np.asarray(quats).T
        yaw = np.arctan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))
        forward = np.stack((np.sin(yaw), -np.cos(yaw)), axis=1)
        side = forward[:, ::-1] * [-1, 1]
        tips = (
            np.stack(
                (
                    labels + 22 * forward,
                    labels + 12 * forward - 7 * side,
                    labels + 12 * forward + 7 * side,
                ),
                axis=1,
            )
            .round()
            .astype(np.int32)
        )

        for dot, label, color in zip(points, labels, self.COLORS):
            cv2.line(tile, dot, label, self.INK, 3, self.AA)
            cv2.line(tile, dot, label, color, 1, self.AA)
        for number, (pos, tip, color) in enumerate(zip(labels, tips, self.COLORS), 1):
            cv2.circle(tile, pos, 14, self.INK, -1, self.AA)
            cv2.polylines(tile, [tip], True, self.INK, 3, self.AA)
            cv2.fillConvexPoly(tile, tip, color, self.AA)
            cv2.circle(tile, pos, 12, color, -1, self.AA)
            cv2.putText(
                tile, str(number), pos + (-6, 6), self.FONT, 0.55, self.INK, 2, self.AA
            )
        # Keep the true positions visible even when an arrow points back at its dot.
        for dot, color in zip(points, self.COLORS):
            cv2.circle(tile, dot, 5, self.INK, -1, self.AA)
            cv2.circle(tile, dot, 3, color, -1, self.AA)
