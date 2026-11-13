# What the robot thinks, drawn on the exercise's map
#
#   dark        what is blocked for the plan being followed
#   mid gray    stage 1: the obstacles inflated by the circle's radius (+ margin): where
#               the point robot cannot be
#   blue        racks where they are now
#   green       drop zone slots
#   yellow      the path, with the footprint at each corner (orange: rack, loaded);
#               stage 1: the circle the point robot is inflated by
#   red         the robot (and the rack it carries) where it is now
#
# Drawn at most RATE times a second: the GUI runs in our own process.

import time
import numpy as np
import cv2
import WebGUI
from warehouse import rectangle

RED, ORANGE, YELLOW, GREEN, BLUE = 128, 129, 130, 131, 132
RATE = 2.0  # Hz


class View:
    def __init__(self, warehouse):
        self.wh, self.frame = warehouse, warehouse.frame
        self.base = None
        self.path, self.path_foot, self.radius = [], None, None
        self.last = 0.0

    # The grid the robot plans on now (empty or loaded); inflate: stage 1's radius + margin
    def set_grid(self, grid, inflate=None):
        self.base = np.where(grid.blocked, 20, 120).astype(np.uint8)
        if inflate:
            self.base[(grid.clearance <= inflate) & ~grid.blocked] = 75

    def set_path(self, poses, footprint, radius=None):
        self.path, self.path_foot, self.radius = list(poses), footprint, radius
        WebGUI.showPath([[float(c), float(r)] for r, c in (self.frame.to_px(p[0], p[1]) for p in poses)])

    def outline(self, img, x, y, yaw, length, width, color):
        px = np.array([self.frame.to_px(*q)[::-1] for q in rectangle(x, y, yaw, length, width)])
        cv2.polylines(img, [np.round(px).astype(np.int32)], True, int(color), 1)

    def draw(self, pose, racks, robot_foot, carried=None, force=False):
        """racks: where they are now; carried: the rack's footprint in the robot frame, if loaded."""
        now = time.time()
        if self.base is None or (not force and now - self.last < 1.0 / RATE):
            return
        self.last = now
        img = self.base.copy()
        r = self.wh.rack
        for x, y, yaw in self.wh.drop:
            self.outline(img, x, y, yaw, r.length + 0.1, r.width + 0.1, GREEN)
        for rack in racks:
            self.outline(img, *rack, r.length, r.width, BLUE)
        for a, b in zip(self.path, self.path[1:]):
            pa, pb = self.frame.to_px(a[0], a[1]), self.frame.to_px(b[0], b[1])
            cv2.line(img, (round(pa[1]), round(pa[0])), (round(pb[1]), round(pb[0])), YELLOW, 1)
        if self.radius:
            for p in self.path[1:]:
                row, col = self.frame.to_px(p[0], p[1])
                cv2.circle(img, (round(col), round(row)), round(self.frame.m2px(self.radius)),
                           ORANGE if carried is not None else YELLOW, 1)
        if self.path_foot is not None:
            for p in self.path[1:]:
                cx, cy, a = self.path_foot.place(*p)
                self.outline(img, cx, cy, a, self.path_foot.length, self.path_foot.width,
                             ORANGE if carried is not None else YELLOW)
        for foot in (robot_foot, carried):
            if foot is not None:
                cx, cy, a = foot.place(*pose)
                self.outline(img, cx, cy, a, foot.length, foot.width, RED)
        WebGUI.showNumpy(img)
