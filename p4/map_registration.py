# Run this once to check the world -> map.png pixel transform (same idea as p1,
# but here the map comes with a ROS yaml, so the fit is a check, not the source).
#
#   python map_registration.py [path/to/map.png]     # default: the exercise's map
#
# What we know:
#   - images/map.png (the GUI map) is maps/map.pgm turned 90 deg counter-clockwise,
#     pixel for pixel. map.yaml says 0.05 m/px with the bottom left corner of the
#     pgm at world (-6.93, -10.4). Turned into map.png that gives
#         col = (10.35 - y) / 0.05 - 0.5      row = (7.02 - x) / 0.05 - 0.5
#     (pixel centres at integers, odom = world frame, spawn at (0, 0))
#   - The GUI's own map.py draws the robot at col = (10.31 - y) * 20.17,
#     row = (6.8 - x) * 20.22: a different scale and up to ~4 px (0.2 m) off.
#
# Based on p1 registration

import sys
import numpy as np
import cv2

MAP = sys.argv[1] if len(sys.argv) > 1 else "/resources/exercises/amazon_warehouse/images/map.png"

# Warehouse 1 racks (pallet0..5 in /opt/jderobot/Scenes/warehouse1.world)
RACK_X = 3.84
RACK_Y = [0.57943, -1.242668, -3.038551, -4.827049, -6.750542, -8.6651]
LEG = (0.99, 0.4)   # leg offset from the rack centre, m

# Yaml transform (see top)
RES = 0.05
X_TOP, Y_LEFT = 7.02, 10.35


def yaml_world_to_pixel(x, y):
    return (Y_LEFT - y) / RES - 0.5, (X_TOP - x) / RES - 0.5   # col, row


def gui_world_to_pixel(x, y):
    return (10.31 - y) * 20.17, (6.8 - x) * 20.22


legs = np.array([[RACK_X + sx * LEG[0], y + sy * LEG[1]] for y in RACK_Y for sx in (-1, 1) for sy in (-1, 1)])

# Dark blobs near where the yaml puts each leg (centroid of the dark pixels)
gray = cv2.imread(MAP, cv2.IMREAD_GRAYSCALE)
dark = (gray < 100).astype(np.uint8)
n, labels, stats, centroids = cv2.connectedComponentsWithStats(dark, connectivity=8)
found = []
for x, y in legs:
    c, r = yaml_world_to_pixel(x, y)
    d = np.hypot(centroids[:, 0] - c, centroids[:, 1] - r)
    d[0] = np.inf   # background
    d[stats[:, cv2.CC_STAT_AREA] > 12] = np.inf     # walls and boxes, not legs
    i = int(np.argmin(d))
    found.append(centroids[i] if d[i] < 6 else (np.nan, np.nan))
found = np.array(found)
ok = np.isfinite(found).all(axis=1)
print(f"legs found on the map: {ok.sum()} / {len(legs)}")
world, pixel = legs[ok], found[ok]

# Fit per axis: col = c0 + a*y, row = r0 + e*x
ones = np.ones(len(world))
(c0, a), *_ = np.linalg.lstsq(np.c_[ones, world[:, 1]], pixel[:, 0], rcond=None)
(r0, e), *_ = np.linalg.lstsq(np.c_[ones, world[:, 0]], pixel[:, 1], rcond=None)
print(f"fit:  col = {c0:.2f} {a:+.3f}*y   row = {r0:.2f} {e:+.3f}*x   -> {1 / abs(a):.4f}, {1 / abs(e):.4f} m/px")
print(f"yaml: col = {Y_LEFT / RES - 0.5:.2f} {-1 / RES:+.3f}*y   row = {X_TOP / RES - 0.5:.2f} {-1 / RES:+.3f}*x")
print("note: x only spans 2 m between the two leg columns, so its scale is weak; the yaml one is used")


def rms_px(f):
    pred = np.array([f(x, y) for x, y in world])
    err = np.hypot(*(pred - pixel).T)
    return np.sqrt((err ** 2).mean()), err.max()


for name, f in (("yaml", yaml_world_to_pixel), ("gui map.py", gui_world_to_pixel)):
    rms, worst = rms_px(f)
    print(f"{name:10s} error on the legs: rms {rms:.2f} px, max {worst:.2f} px ({rms * RES:.3f} m rms)")
