"""Cubes on a raised conveyor belt rest on its top, not on the table (see docs/base_marker.md, "传送带：第二个承托面")."""

import cv2
import numpy as np
import pytest
from test_table_plane import K, camera_from_base, estimate, render

from twin_depot import support_surfaces, table_plane
from twin_depot.cuboid_pnp import HALF

BELT = {"height_mm": 85.0, "width_mm": 75.0, "corners_mm": [[-20, -150], [-20, 150], [55, 150], [55, -150]]}


def base_xyz(t_cb, fit):
    c = np.asarray(fit["camera_xyz"], float)
    return np.linalg.inv(t_cb[:3, :3]) @ (c - t_cb[:3, 3])


@pytest.mark.parametrize("tilt", [30, 45])
def test_cube_on_the_belt_rests_on_the_belt_top(tilt):
    t_cb = camera_from_base(tilt)
    centre = [10.0, -40.0, BELT["height_mm"] + HALF]
    img, pose, px = render(t_cb, centre, 23)
    est = estimate(pose, px, seed=tilt)
    table_plane.apply([est], img, K, None, support_surfaces.surfaces(t_cb, BELT))
    assert est["support"] == "belt" and est["table_fit"] is True
    assert base_xyz(t_cb, est) == pytest.approx(centre, abs=3.0)


def test_table_alone_puts_a_belt_cube_far_too_low_or_keeps_noisy_pnp():
    """What the belt fixes: with the table plane alone the same cube is not where it is."""
    t_cb = camera_from_base(45)
    centre = [10.0, -40.0, BELT["height_mm"] + HALF]
    img, pose, px = render(t_cb, centre, 23)
    est = estimate(pose, px, seed=3)
    table_plane.apply([est], img, K, None, table_plane.plane_from_base(t_cb))
    assert np.linalg.norm(base_xyz(t_cb, est) - centre) > 20


def test_cube_on_the_table_beyond_the_belt_stays_on_the_table():
    t_cb = camera_from_base(40)
    centre = [200.0, 20.0, HALF]
    img, pose, px = render(t_cb, centre, 40)
    est = estimate(pose, px, seed=5)
    table_plane.apply([est], img, K, None, support_surfaces.surfaces(t_cb, BELT))
    assert est["support"] == "table"
    assert base_xyz(t_cb, est) == pytest.approx(centre, abs=3.0)


def test_the_table_cannot_hold_a_cube_inside_the_belt_or_hidden_behind_it():
    t_cb = camera_from_base(40)
    belt, table = support_surfaces.surfaces(t_cb, BELT)

    def cam(p):
        return t_cb[:3, :3] @ np.asarray(p, float) + t_cb[:3, 3]

    assert belt.accepts(cam([10, 0, 99.5])) and not belt.accepts(cam([120, 0, 99.5]))
    assert not table.accepts(cam([10, 0, HALF]))    # under the belt
    assert not table.accepts(cam([75, 0, HALF]))    # right behind it, seen from the camera: hidden
    assert table.accepts(cam([250, 0, HALF])) and table.accepts(cam([-150, 0, HALF]))


def test_detect_belt_finds_the_dark_band_and_ignores_a_dark_patch():
    t_cb = camera_from_base(35)
    img = np.full((360, 640, 3), (150, 190, 215), np.uint8)  # light wood
    top = support_surfaces.outline(BELT)
    cam = top @ t_cb[:3, :3].T + t_cb[:3, 3]
    px = (cam @ K.T)[:, :2] / cam[:, 2:]
    cv2.fillConvexPoly(img, np.int32(np.rint(px)), (25, 25, 25))
    cv2.rectangle(img, (560, 40), (639, 359), (20, 20, 20), -1)  # a dark chair at the image edge
    found = support_surfaces.detect_belt(img, K, None, t_cb, 85.0, 75.0)
    assert found is not None
    got = np.array(found["corners_mm"])
    want = np.array(BELT["corners_mm"], float)
    for c in want:  # every true corner has a found one nearby (the order may differ)
        assert np.min(np.linalg.norm(got - c, axis=1)) < 12
