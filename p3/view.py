# What the car thinks, drawn over the lidar cloud in the exercise's 3D view
#
# WebGUI.showLidar(points, color) takes points in the lidar's own frame and one
# colour per call (each call replaces the last), so several colours are put
# together here in the same form and handed over the way showLidar does.
# Nothing is drawn with the three lasers: the GUI only shows them then.
#
#   red     hits kept in the map (the parked cars' outlines)
#   green   the spot's goal, our outline where we will end
#   yellow  the path of the rear axle, every 0.3 m
#
# lighten(): the GUI thread runs in our process and its lidar update packs the
# whole cloud point by point in Python, ~450 ms and 2 MB each time, again as
# soon as the browser answers. That leaves our loop little CPU: steering comes
# late, planning slows down. The same update done with numpy, every second
# point, takes ~45 ms and 1 MB, and at most 5 times a second.

import json
import math
import time
import numpy as np
import WebGUI
from car import CAR
from sensors import to_world

RED = (255, 40, 40)
GREEN = (40, 220, 40)
YELLOW = (255, 210, 0)
CLOUD = (20, 20, 255)   # the GUI's own colour for the cloud
MAP_HEIGHT = 0.6    # m above the road the map is drawn at (inside the slice it comes from)
EVERY = 0.3     # m between path points drawn
CLOUD_STRIDE = 2    # every this many cloud points are sent to the browser
CLOUD_RATE = 5.0    # Hz, at most, of GUI updates


# Replaces the GUI's update with a faster one in lidar mode (same message: our
# points, then the cloud in the GUI's display frame)
def lighten():
    gui = getattr(WebGUI, "gui", None)
    if gui is None or gui.mode != "Lidar" or not hasattr(gui, "ros_node"):
        return

    last = [0.0]

    def update_gui():
        time.sleep(max(0.0, last[0] + 1 / CLOUD_RATE - time.monotonic()))     # the browser waits for each message: sleeping slows it all
        last[0] = time.monotonic()
        gui.executor.spin_once(timeout_sec=0)
        with gui.lidar_show_lock:
            shown = gui.lidar_to_be_shown
        gui.payload["user_lidar"] = json.dumps(shown)
        msg = gui.ros_node.lidar
        if msg:
            p = np.frombuffer(msg.data, dtype=np.float32).reshape(-1, msg.point_step // 4)[:, :3]
            p = p[np.isfinite(p).all(axis=1)][::CLOUD_STRIDE]
            shown = np.c_[p[:, 0] * 10, (p[:, 2] + 1.75) * 10, -p[:, 1] * 10].round(1)
            gui.payload["lidar"] = json.dumps(np.c_[shown, np.tile(CLOUD, (len(shown), 1))].tolist())
        gui.send_to_client(json.dumps(gui.payload))

    gui.update_gui = update_gui


# World points (N, 2) at a height above the road -> lidar frame (N, 3), with the car at pose
def to_lidar(points, height, pose):
    x, y, yaw = pose
    c, s = math.cos(yaw), math.sin(yaw)
    d = np.atleast_2d(points) - (x, y)
    car = np.c_[d[:, 0] * c + d[:, 1] * s, -d[:, 0] * s + d[:, 1] * c] - (CAR.lidar.x, CAR.lidar.y)
    c, s = math.cos(CAR.lidar.yaw), math.sin(CAR.lidar.yaw)
    return np.c_[car[:, 0] * c + car[:, 1] * s, -car[:, 0] * s + car[:, 1] * c, np.full(len(car), CAR.lidar.ground + height)]


# Outline of the car at an odom pose, every 0.1 m, world frame
def outline(pose):
    corners = CAR.body.corners()
    pts = []
    for (x0, y0), (x1, y1) in zip(corners, corners[1:] + corners[:1]):
        n = int(math.hypot(x1 - x0, y1 - y0) / 0.1) + 1
        pts += [(x0 + (x1 - x0) * i / n, y0 + (y1 - y0) * i / n) for i in range(n)]
    return to_world(np.array(pts), pose)


# Draws the map, the goal and the path (row frame, from the scanner) with the car at pose
def show(scanner, pose, goal=None, path=None):
    gui = getattr(WebGUI, "gui", None)
    if gui is None or gui.mode != "Lidar":
        return
    layers = [(scanner.to_world(scanner.points), MAP_HEIGHT, RED)]
    if goal is not None:
        layers.append((outline(scanner.pose_to_world(goal)), 0.05, GREEN))
    if path is not None:
        poses = path.poses[::max(1, int(EVERY / 0.1))]
        layers.append((scanner.to_world(np.array(poses)[:, :2]), 0.05, YELLOW))
    shown = []
    for points, height, colour in layers:
        if len(points):
            for x, y, z in to_lidar(points, height, pose):
                shown.append((float(x * 10), float((z + 1.75) * 10), float(-y * 10)) + colour)    # as WebGUI.show_user_lidar
    with gui.lidar_show_lock:
        gui.lidar_to_be_shown = shown
        gui.lidar_to_be_shown_updated = True
