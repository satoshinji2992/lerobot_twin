"""Surfaces a cube can rest on, in the robot base frame: the table top (z = 0) and a raised belt.

A cube on a conveyor belt 85 mm above the table is not on the table plane: fitted there it is placed too low and
too far away (its viewing ray meets the table behind the belt). The belt top is a second plane, valid only over the
belt's footprint. Each surface says which resting positions it can explain:

* the belt: centres over its footprint;
* the table: centres off the footprint whose top is not hidden from the camera by the belt's body.

``table_plane.apply`` fits a cube onto every surface that can explain it and keeps the best silhouette fit.

The belt footprint is measured once from a camera frame (:func:`detect_belt`): seen from above at the known belt
height, the belt is a dark band of the known width with light table on both sides. It is stored in the workcell
config under ``belt`` and stays valid while the belt stays put relative to the arm (the phone may move).
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .cuboid_pnp import HALF

DARK_V = 70            # HSV value below which a pixel counts as belt
SLICE_MM = 10.0        # along-belt slices tested for "dark band with light sides"
GAP_MM = 60.0          # gaps a belt run may have (cubes, a cross bar)
OVERHANG_MM = 10.0     # a cube centre this far past the belt edge still rests on the belt


@dataclass
class Surface:
    name: str
    plane: tuple[np.ndarray, float]  # resting cube centres in camera coordinates: n . X = d
    base_from_camera: np.ndarray | None = None
    belt: dict | None = None
    occluder: dict | None = None     # the belt body, for the table's visibility test

    def accepts(self, centre_camera) -> bool:
        """Can a cube rest here with its centre at ``centre_camera`` (camera mm)?"""
        if self.base_from_camera is None:
            return True
        b = self.base_from_camera[:3, :3] @ np.asarray(centre_camera, float) + self.base_from_camera[:3, 3]
        if self.belt is not None:
            return _inside(self.belt, b[:2], OVERHANG_MM)
        if self.occluder is None:
            return True
        if _inside(self.occluder, b[:2], HALF):
            return False  # a table cube cannot stand inside the belt's footprint
        camera = self.base_from_camera[:3, 3]
        top = np.array([b[0], b[1], 2 * HALF])
        return not _segment_hits_box(camera, top, self.occluder)


def _frame(belt: dict):
    c = np.asarray(belt["corners_mm"], float)
    centre = c.mean(axis=0)
    along = c[1] - c[0] if np.linalg.norm(c[1] - c[0]) > np.linalg.norm(c[3] - c[0]) else c[3] - c[0]
    along /= np.linalg.norm(along)
    across = np.array([-along[1], along[0]])
    half = np.array([np.abs((c - centre) @ along).max(), np.abs((c - centre) @ across).max()])
    return centre, along, across, half


def _inside(belt: dict, xy, margin: float) -> bool:
    centre, along, across, half = _frame(belt)
    d = np.asarray(xy, float) - centre
    return abs(d @ along) <= half[0] + margin and abs(d @ across) <= half[1] + margin


def _segment_hits_box(a, b, belt: dict) -> bool:
    """Does the segment a-b (base mm) pass through the belt body (its footprint, from z = 0 to its top)?"""
    centre, along, across, half = _frame(belt)
    axes = [np.r_[along, 0.0], np.r_[across, 0.0], np.array([0.0, 0.0, 1.0])]
    origin = np.r_[centre, belt["height_mm"] / 2]
    halves = [half[0], half[1], belt["height_mm"] / 2]
    lo, hi = 0.0, 1.0
    for axis, h in zip(axes, halves, strict=True):
        p, q = (np.asarray(a, float) - origin) @ axis, (np.asarray(b, float) - np.asarray(a, float)) @ axis
        if abs(q) < 1e-9:
            if abs(p) > h:
                return False
            continue
        t0, t1 = sorted(((-h - p) / q, (h - p) / q))
        lo, hi = max(lo, t0), min(hi, t1)
        if lo > hi:
            return False
    return True


def surfaces(camera_from_base, belt: dict | None = None) -> list[Surface]:
    """The resting surfaces for one base pose: the table, plus the belt top when one is configured."""
    t = np.asarray(camera_from_base, float)
    n = t[:3, 2] / np.linalg.norm(t[:3, 2])
    base_from_camera = np.linalg.inv(t)
    table = Surface("table", (n, float(n @ t[:3, 3] + HALF)), base_from_camera, occluder=belt)
    if not belt:
        return [table]
    top = Surface("belt", (n, float(n @ t[:3, 3] + belt["height_mm"] + HALF)), base_from_camera, belt=belt)
    return [top, table]


def detect_belt(image, k, dist, camera_from_base, height_mm: float, width_mm: float,
                mm: float = 2.0, reach: float = 800.0) -> dict | None:
    """Find the belt top in a full-resolution frame: a straight dark band ``width_mm`` wide at ``height_mm`` above
    the table, with light surroundings. Returns its footprint (base frame, mm) or None."""
    k = np.asarray(k, float)
    dist = np.zeros(5) if dist is None else np.asarray(dist, float)
    t = np.asarray(camera_from_base, float)
    undistorted = cv2.undistort(image, k, dist)
    # bird's-eye view of the plane z = height_mm: bird pixel (u, v) <-> base (reach - v mm, reach - u mm)
    to_base = np.array([[0, -mm, reach], [-mm, 0, reach], [0, 0, 1.0]])
    plane_to_image = k @ np.column_stack([t[:3, 0], t[:3, 1], t[:3, 2] * height_mm + t[:3, 3]])
    size = int(2 * reach / mm)
    bird = cv2.warpPerspective(undistorted, plane_to_image @ to_base, (size, size),
                               flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR, borderValue=(255, 255, 255))
    v, u = np.nonzero(cv2.cvtColor(bird, cv2.COLOR_BGR2HSV)[..., 2] < DARK_V)
    if len(u) < 100:
        return None
    pts = np.column_stack([reach - v * mm, reach - u * mm])
    width_px = int(round(width_mm / mm))
    best = None
    for th in np.radians(np.arange(0.0, 180.0, 1.0)):  # the band direction holding the most dark pixels
        across = np.array([-np.sin(th), np.cos(th)])
        hist, edges = np.histogram(pts @ across, bins=np.arange(-1.5 * reach, 1.5 * reach, mm))
        band = np.convolve(hist, np.ones(width_px), "valid")
        i = int(np.argmax(band))
        if best is None or band[i] > best[0]:
            best = (band[i], th, edges[i] + width_mm / 2)
    _, th, offset = best
    along, across = np.array([np.cos(th), np.sin(th)]), np.array([-np.sin(th), np.cos(th)])
    off = pts @ across - offset
    bins = np.arange(-1.5 * reach, 1.5 * reach, SLICE_MM)
    inner, _ = np.histogram(pts[np.abs(off) < width_mm / 2] @ along, bins=bins)
    side = (np.abs(off) > width_mm / 2 + 10) & (np.abs(off) < width_mm / 2 + 40)
    outer, _ = np.histogram(pts[side] @ along, bins=bins)
    cells = SLICE_MM / mm
    belt_slice = (inner > 0.5 * (width_mm / mm) * cells) & (outer < 0.3 * (60 / mm) * cells)
    runs, start, gap, last = [], None, 0, 0
    for j, on in enumerate(belt_slice):  # the longest run of belt slices, bridging short gaps
        if on:
            start, gap, last = (j if start is None else start), 0, j
        elif start is not None:
            gap += 1
            if gap * SLICE_MM > GAP_MM:
                runs.append((start, last))
                start, gap = None, 0
    if start is not None:
        runs.append((start, last))
    if not runs:
        return None
    j0, j1 = max(runs, key=lambda r: r[1] - r[0])
    s0, s1 = bins[j0], bins[j1 + 1]
    if s1 - s0 < 2 * width_mm:
        return None
    corners = [offset * across + s * along + e * across
               for s, e in ((s0, -width_mm / 2), (s1, -width_mm / 2), (s1, width_mm / 2), (s0, width_mm / 2))]
    return {
        "height_mm": float(height_mm),
        "width_mm": float(width_mm),
        "length_mm": round(float(s1 - s0), 1),
        "corners_mm": np.round(corners, 1).tolist(),
        "coverage": round(float(belt_slice[j0:j1 + 1].mean()), 2),
    }


def outline(belt: dict) -> np.ndarray:
    """The belt top's corners as base-frame points (4 x 3 mm), for drawing."""
    return np.array([[x, y, belt["height_mm"]] for x, y in belt["corners_mm"]], float)
