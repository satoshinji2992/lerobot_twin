"""Measure where the conveyor belt stands, from the running workcell's camera (base markers locked).

Cubes over the belt then rest on the belt top instead of the table. Only the belt's height above the table and its
width are needed (a ruler); its footprint is found in the camera frame. Measure again after moving the belt
relative to the arm (moving the phone needs nothing).

    python measure_belt.py --height 85 --width 75          # measure and keep
    python measure_belt.py --height 85 --width 75 --dry-run
    python measure_belt.py --clear                          # back to the table alone

The belt's outline is then drawn in magenta on the camera view: check that it covers the belt top.
"""
import argparse
import json
import sys
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parent


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--height", type=float, help="belt top above the table, mm")
    ap.add_argument("--width", type=float, help="belt width, mm")
    ap.add_argument("--dry-run", action="store_true", help="only show what was found")
    ap.add_argument("--clear", action="store_true", help="forget the belt")
    a = ap.parse_args()
    if not a.clear and (a.height is None or a.width is None):
        ap.error("--height and --width are needed (or --clear)")
    body = {"clear": True} if a.clear else {"height_mm": a.height, "width_mm": a.width, "apply": not a.dry_run}
    port, token = json.loads((ROOT / "data/vision/active-workcell.json").read_text())
    req = Request(f"http://127.0.0.1:{port}/belt", data=json.dumps(body).encode(),
                  headers={"X-Pair": token, "Content-Type": "application/json"})
    try:
        with urlopen(req, timeout=20) as r:
            result = json.load(r)
    except HTTPError as exc:
        print("失败：" + json.load(exc).get("error", str(exc)))
        return 1
    belt = result.get("belt")
    if belt is None:
        print("已清除皮带，方块只按桌面拟合。")
        return 0
    corners = "  ".join(f"({x:.0f}, {y:.0f})" for x, y in belt["corners_mm"])
    print(f"皮带：高 {belt['height_mm']:.0f} mm，宽 {belt['width_mm']:.0f} mm，长 {belt['length_mm']:.0f} mm，"
          f"覆盖 {100 * belt['coverage']:.0f}%")
    print(f"四角（机械臂底座坐标，mm）：{corners}")
    print("仅预览，未保存。" if a.dry_run else "已保存：相机画面里的洋红色框应当正好框住皮带上表面。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
