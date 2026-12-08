"""Cubes resting on a known table plane: pose from the colour silhouette, not from guessed corners.

A cube lying on the table has only three free parameters: its position on the plane and its yaw. The per-frame
six-DoF PnP over eight predicted corners must also guess the corners that are hidden underneath the cube, and
those guesses flip between interpretations, so the depth jumps by several centimetres from frame to frame.
With the plane known (from the base ArUco marker), the depth no longer has to be inferred:

1. segment the cube's colour around the detector's box;
2. keep the yaw of the PnP corners (steady to under a degree), unless a search over the yaw (0-90 deg, a cube's
   symmetry) finds a silhouette that overlaps the segment clearly better - then the corners were wrong;
3. place the centre where the camera ray through the segment's centroid meets the plane of resting centres,
   then shift it until the *model* silhouette's centroid matches the measured one (removes the bias of seeing
   the side faces from an oblique camera).

Cubes whose PnP centre is clearly above the resting height (lifted by the gripper) keep the PnP pose.
A raised conveyor belt is a second such plane (``support_surfaces``): each cube is fitted onto every surface that
can hold it there, and the best silhouette fit wins.
"""

from __future__ import annotations

import cv2
import numpy as np

from .cuboid_pnp import CENTRED, HALF

LIFTED_MM = 60.0       # PnP centre this far *above* the resting height: clearly lifted, keep PnP
MIN_IOU = 0.6          # silhouette agreement required to trust the plane fit
AREA_RATIO = (0.6, 1.35)  # segment area / resting-model area; a lifted cube looks bigger than the model
MIN_AREA_PX = 40
YAW_IOU_GAIN = 0.04  # silhouette overlap the searched yaw must add over the corners' yaw to replace it
HUES = {"green": (36, 88), "blue": (94, 136), "yellow": (16, 35)}


def plane_from_base(camera_from_base) -> tuple[np.ndarray, float]:
    """Plane of resting cube centres in camera coordinates, ``n . X = d``, from the base pose.

    The base frame's z = 0 is the table top (the base plate's lower face) and +z points up."""
    t = np.asarray(camera_from_base, float)
    n = t[:3, 2] / np.linalg.norm(t[:3, 2])
    return n, float(n @ t[:3, 3] + HALF)


def colour_mask(hsv: np.ndarray, color: str) -> np.ndarray:
    hue, sat, val = cv2.split(hsv)
    if color == "red":
        chroma = ((hue <= 7) | (hue >= 169)) & (sat >= 110)
    else:
        lo, hi = HUES[color]
        chroma = (hue >= lo) & (hue <= hi) & (sat >= 50)
    mask = (chroma & (val >= 30)).astype(np.uint8)
    return cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))


def _ray(pixel, k, dist) -> np.ndarray:
    p = cv2.undistortPoints(np.float64([[pixel]]), k, dist).ravel()
    return np.array([p[0], p[1], 1.0])


def _on_plane(pixel, k, dist, n, d):
    ray = _ray(pixel, k, dist)
    denom = n @ ray
    if abs(denom) < 1e-6:
        return None
    point = ray * (d / denom)
    return point if point[2] > 0 else None


def _rotation(n, e1, yaw):
    """Cube axes (columns) for a cube standing on the plane with normal ``n`` and the given yaw."""
    e2 = np.cross(n, e1)
    c, s = np.cos(yaw), np.sin(yaw)
    return np.column_stack([c * e1 + s * e2, -s * e1 + c * e2, n])


def _project(rot, centre, k, dist):
    return cv2.projectPoints(CENTRED @ rot.T + centre, np.zeros(3), np.zeros(3), k, dist)[0].reshape(8, 2)


def _hull_mask(pixels, origin, shape):
    m = np.zeros(shape, np.uint8)
    cv2.fillConvexPoly(m, np.rint(cv2.convexHull(np.float32(pixels - origin))).astype(np.int32).reshape(-1, 2), 1)
    return m


def _centroid(mask):
    mom = cv2.moments(mask, binaryImage=True)
    return None if mom["m00"] < 1 else np.array([mom["m10"] / mom["m00"], mom["m01"] / mom["m00"]])


LIFTED = {"lifted": True}


def _lifted(pose, n, d) -> bool:
    """PnP centre clearly above the resting height (``n`` may point either way along the table normal)."""
    return (n @ pose[:3, 3] - d) * (1 if n[2] < 0 else -1) > LIFTED_MM


def on_plane_along_bearing(estimate: dict, k, dist, plane) -> dict:
    """Fallback for a resting cube whose silhouette fit failed (occluded, low contrast): keep the PnP *direction*,
    which is reliable, and take the range from the plane, so no measurement leaves the table plane."""
    n, d = plane
    dist = np.zeros(5) if dist is None else np.asarray(dist, float)
    pose = np.asarray(estimate["camera_pose"], float)
    ray = pose[:3, 3] / np.linalg.norm(pose[:3, 3])
    centre = ray * (d / (n @ ray))
    axes = pose[:3, :3]
    flat = axes[:, int(np.argmin(np.abs(n @ axes)))]
    e1 = flat - (n @ flat) * n
    rot = _rotation(n, e1 / np.linalg.norm(e1), 0.0)
    matrix = np.eye(4)
    matrix[:3, :3], matrix[:3, 3] = rot, centre
    return {"camera_pose": matrix.tolist(), "camera_xyz": centre.tolist(),
            "pixels": _project(rot, centre, k, dist).tolist(), "table_fit": "bearing"}


def fit_resting(estimate: dict, hsv: np.ndarray, k, dist, plane) -> dict | None:
    """Pose of a cube resting on ``plane`` (from :func:`plane_from_base`); ``LIFTED`` for a cube off the table;
    None when the silhouette is too unclear to fit."""
    n, d = plane
    dist = np.zeros(5) if dist is None else np.asarray(dist, float)
    pose = np.asarray(estimate["camera_pose"], float)
    # The PnP range is the unreliable part, so it only vetoes clear lifts; the silhouette size decides the rest.
    if _lifted(pose, n, d):
        return LIFTED
    h, w = hsv.shape[:2]
    x, y, bw, bh = estimate["box"]
    pad = 0.35 * max(bw, bh)
    x0, y0 = int(max(0, x - pad)), int(max(0, y - pad))
    x1, y1 = int(min(w, x + bw + pad)), int(min(h, y + bh + pad))
    if x1 - x0 < 5 or y1 - y0 < 5:
        return None
    mask = colour_mask(hsv[y0:y1, x0:x1], estimate["color"])
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if count < 2:
        return None
    blob = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    if stats[blob, cv2.CC_STAT_AREA] < MIN_AREA_PX:
        return None
    mask = (labels == blob).astype(np.uint8)
    origin = np.array([x0, y0], float)
    measured = _centroid(mask) + origin

    # Yaw reference: the PnP cube axis that lies flattest on the plane.
    axes = pose[:3, :3]
    flat = axes[:, int(np.argmin(np.abs(n @ axes)))]
    e1 = flat - (n @ flat) * n
    e1 /= np.linalg.norm(e1)

    centre = _on_plane(measured, k, dist, n, d)
    if centre is None:
        return None

    def score(yaw, centre):
        rot = _rotation(n, e1, yaw)
        model = _hull_mask(_project(rot, centre, k, dist), origin, mask.shape)
        inter = np.count_nonzero(model & mask)
        return inter / max(1, np.count_nonzero(model | mask)), rot, model

    def best_yaw(centre, candidates):
        return max(((score(a, centre)[0], a) for a in candidates), key=lambda s: s[0])[1]

    yaw = best_yaw(centre, np.radians(np.arange(-45, 45, 5)))
    ray_pixel = measured.copy()
    for span, step in ((6.0, 2.0), (1.5, 0.5)):
        for _ in range(3):  # move the ray until the model silhouette's centroid matches the measured one
            _, rot, model = score(yaw, centre)
            c = _centroid(model)
            if c is None:
                return None
            ray_pixel += measured - (c + origin)
            moved = _on_plane(ray_pixel, k, dist, n, d)
            if moved is None:
                return None
            centre = moved
        yaw = best_yaw(centre, yaw + np.radians(np.arange(-span, span + 1e-6, step)))
    iou, rot, model = score(yaw, centre)
    # The corners' yaw (0 here) is far steadier than the silhouette's at 20-30 px: keep it unless the
    # silhouette fits clearly better, which means the corners were wrong.
    corner_fit = score(0.0, centre)
    if iou - corner_fit[0] < YAW_IOU_GAIN:
        iou, rot, model = corner_fit
    ratio = np.count_nonzero(mask) / max(1, np.count_nonzero(model))
    if ratio > AREA_RATIO[1] and iou < 0.8:
        return LIFTED                                  # much bigger than a resting cube there: off the table
    if iou < MIN_IOU or ratio < AREA_RATIO[0]:
        return None
    matrix = np.eye(4)
    matrix[:3, :3], matrix[:3, 3] = rot, centre
    return {
        "camera_pose": matrix.tolist(),
        "camera_xyz": centre.tolist(),
        "pixels": _project(rot, centre, k, dist).tolist(),
        "table_fit": True,
        "table_iou": round(float(iou), 3),
    }


def _resting(estimate: dict, hsv, k, dist, supports) -> dict | None:
    """The best pose of ``estimate`` resting on one of ``supports`` (``support_surfaces.Surface``), LIFTED for a
    cube above all of them, or None when no silhouette fit holds."""
    fits, lifted = [], 0
    for surface in supports:
        fit = fit_resting(estimate, hsv, k, dist, surface.plane)
        if fit is LIFTED:
            lifted += 1
        elif fit is not None and surface.accepts(fit["camera_xyz"]):
            fits.append((fit["table_iou"], surface.name, fit))
    if fits:
        _, name, fit = max(fits, key=lambda f: f[0])
        return dict(fit, support=name)
    return LIFTED if lifted == len(supports) else None


def _along_bearing(estimate: dict, k, dist, supports) -> dict:
    """Bearing fallback: the highest surface that can hold the cube where its viewing ray meets it."""
    for surface in supports:
        fit = on_plane_along_bearing(estimate, k, dist, surface.plane)
        if surface.accepts(fit["camera_xyz"]):
            return dict(fit, support=surface.name)
    return dict(on_plane_along_bearing(estimate, k, dist, supports[-1].plane), support=supports[-1].name)


def apply(estimates: list[dict], image: np.ndarray, k, dist, plane) -> None:
    """Replace the PnP pose of every cube that rests on a known surface, in place; lifted cubes keep theirs.

    ``plane``: the table plane ``(n, d)`` alone, or a list of ``support_surfaces.Surface`` (table and belt top)."""
    if plane is None or not estimates:
        return
    if isinstance(plane, tuple):
        from .support_surfaces import Surface

        plane = [Surface("table", plane)]
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    for estimate in estimates:
        fit = _resting(estimate, hsv, k, dist, plane)
        if fit is LIFTED:
            continue                                   # in the gripper: the full PnP pose is the right model
        estimate.update(fit if fit is not None else _along_bearing(estimate, k, dist, plane))
