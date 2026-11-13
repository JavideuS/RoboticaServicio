# The warehouse as the planner sees it, independent of the robot:
#   - Frame: world (odom, m) <-> map.png pixels
#   - Racks: where the shelves are and their size
#   - Grid: what is free on the map, plus a footprint check (is a rectangle at
#     x, y, yaw clear?) that the OMPL validity checker will call
#
# map.png (the GUI map) is maps/map.pgm turned 90 deg, so world x goes down the
# rows and world y right to left along the columns. The transform comes from
# map.yaml and was checked against the 24 rack legs (map_registration.py:
# ~1 px rms = 5 cm). Odom is the world frame and the robot spawns at (0, 0).
#
# Two kinds of obstacles, because of heights:
#   - floor: what is on the map. Rack tops are 0.435 m up, so the empty robot
#     drives under them and only the legs (4x4 cm) are in its way.
#   - loaded: a lifted rack is at the same height as the other rack tops, so
#     every other rack is a full 2 x 0.82 m block. The carried one is left out.

import math
from dataclasses import dataclass, field
import numpy as np
import cv2

MAP_GUI = "/resources/exercises/amazon_warehouse/images/map.png"


# Settings
@dataclass(frozen=True)
class Frame:    # map.png pixel = ((top - x) / res - 0.5, (left - y) / res - 0.5)
    res: float = 0.05   # m/px
    x_top: float = 7.02     # world x of the top edge of the image
    y_left: float = 10.35   # world y of the left edge

    def to_px(self, x, y):  # -> (row, col), floats, pixel centres at integers
        return (self.x_top - x) / self.res - 0.5, (self.y_left - y) / self.res - 0.5

    def to_world(self, row, col):
        return self.x_top - (row + 0.5) * self.res, self.y_left - (col + 0.5) * self.res

    def m2px(self, m):
        return m / self.res

    def dir_px(self, yaw):  # heading -> (drow, dcol) unit vector on the image
        return -math.cos(yaw), -math.sin(yaw)


@dataclass(frozen=True)
class Rack:     # model://rack, from its model.sdf
    length: float = 2.02    # m along its own x, leg to leg outside
    width: float = 0.84     # m along its own y
    leg: tuple = (0.99, 0.4)    # leg centres at (+-0.99, +-0.4) from the rack centre
    height: float = 0.435   # m, underside of the top


@dataclass(frozen=True)
class Footprint:    # rectangle in the robot frame: what has to stay clear
    length: float   # m along its own x
    width: float    # m along its own y
    dx: float = 0.0     # its centre in the robot frame, m
    dy: float = 0.0
    dyaw: float = 0.0   # its x axis against the robot's, rad

    @property
    def reach(self):    # farthest point from the robot's turning centre
        if self.dyaw == 0:
            return math.hypot(abs(self.dx) + self.length / 2, abs(self.dy) + self.width / 2)
        return math.hypot(self.dx, self.dy) + math.hypot(self.length, self.width) / 2

    # Centre and heading of the rectangle with the robot at (x, y, yaw)
    def place(self, x, y, yaw):
        c, s = math.cos(yaw), math.sin(yaw)
        return x + self.dx * c - self.dy * s, y + self.dx * s + self.dy * c, yaw + self.dyaw


@dataclass(frozen=True)
class Warehouse:
    map: str
    frame: Frame
    racks: tuple    # (x, y, yaw) of each rack, world frame
    drop: tuple     # (x, y, yaw) of each slot of the drop zone: where a rack can be left
    rack: Rack = field(default_factory=Rack)


# Racks pallet0..5 from /opt/jderobot/Scenes/warehouse1.world, sorted from the
# top shelf on the map down (the exercise page lists 3.728 for x; the world says 3.84)
# Drop zone: the squares marked on the floor next to the spawn (seen in Gazebo; the user
# measured the corners of the two empty ones by moving the robot onto them: (0, 0), the
# spawn, and (-2.11, -5.02)). Squares are ~2.1 (x) x 2.5 (y) m: B (y 0 .. 2.51) and
# E (y -5.02 .. -7.53) hold boxes, C and D (y 0 .. -5.02) are empty. Six slots, racks
# lengthwise along x (2.02 in the 2.1 depth), in the order racks are taken: one in B
# (only y 0.3 .. 0.7 fits beside its boxes), two in C, two in D, one in E (only a
# 0.9 m strip beside D). 0.26-0.61 m between neighbours, found free on the map with
# the others in place.
DROP_ZONE = ((0.0, 0.0), (-2.11, -5.02))    # corners (x, y) of the two empty squares
WAREHOUSE1 = Warehouse(MAP_GUI, Frame(), (
    (3.84, 0.57943, 0.0),
    (3.84, -1.242668, 0.0),
    (3.84, -3.038551, 0.0),
    (3.84, -4.827049, 0.0),
    (3.84, -6.750542, 0.0),
    (3.84, -8.6651, 0.0),
), (
    (-1.055, 0.70, 0.0),    # B, beside the boxes, next to the spawn
    (-1.055, -0.40, 0.0),   # C
    (-1.055, -1.85, 0.0),
    (-1.055, -2.95, 0.0),   # D
    (-1.055, -4.20, 0.0),
    (-1.055, -5.38, 0.0),   # E, beside the boxes
))


# Points (N, 2) of a rectangle's corners, centred at x, y and turned by yaw
def rectangle(x, y, yaw, length, width):
    c, s = math.cos(yaw), math.sin(yaw)
    half = np.array([[1, 1], [-1, 1], [-1, -1], [1, -1]]) * (length / 2, width / 2)
    return np.c_[x + half[:, 0] * c - half[:, 1] * s, y + half[:, 0] * s + half[:, 1] * c]


class Grid:
    FREE = 250  # map.png: 254 free, 205 unknown, 0 occupied; unknown counts as blocked

    def __init__(self, warehouse=WAREHOUSE1, image=None, loaded_skip=None, racks=None):
        """image: the map as read by WebGUI.getMap (floats 0-1) or cv2 (uint8);
        loaded_skip: None for the empty robot, or the index of the rack we carry
        (every other rack becomes a block, that one's legs are cleared);
        racks: where the racks are now, if some were moved since the map was made
        (their old legs are cleared and new ones drawn)."""
        self.warehouse, self.frame = warehouse, warehouse.frame
        if image is None:
            image = cv2.imread(warehouse.map, cv2.IMREAD_GRAYSCALE)
        gray = image if image.ndim == 2 else image[..., :3].mean(-1)
        if gray.dtype != np.uint8:
            gray = np.round(gray * 255).astype(np.uint8)
        self.blocked = gray < self.FREE
        racks = list(racks or warehouse.racks)
        for old, now in zip(warehouse.racks, racks):
            if tuple(now) != tuple(old):
                self.paint_rack(old, False, grow=2)     # legs are fuzzy blobs of 1-3 px
                self.paint_legs(now)
        if loaded_skip is not None:
            for i, rack in enumerate(racks):
                if i == loaded_skip:
                    self.paint_rack(rack, False, grow=2)    # legs are fuzzy blobs of 1-3 px
                else:
                    self.paint_rack(rack, True)
        self.update()

    # Mark a rack's whole outline as blocked or free (grow px around it)
    def paint_rack(self, rack, blocked, grow=0):
        r = self.warehouse.rack
        corners = rectangle(*rack, r.length, r.width)
        px = np.array([self.frame.to_px(x, y)[::-1] for x, y in corners])    # (col, row) for cv2
        mask = np.zeros(self.blocked.shape, np.uint8)
        cv2.fillConvexPoly(mask, np.round(px).astype(np.int32), 1)
        if grow:
            mask = cv2.dilate(mask, np.ones((2 * grow + 1, 2 * grow + 1), np.uint8))
        self.blocked[mask > 0] = blocked

    # The four legs of a rack (4 cm squares: at least the pixel each one is on)
    def paint_legs(self, rack):
        x, y, yaw = rack
        lx, ly = self.warehouse.rack.leg
        c, s = math.cos(yaw), math.sin(yaw)
        for sx in (-1, 1):
            for sy in (-1, 1):
                px, py = x + sx * lx * c - sy * ly * s, y + sx * lx * s + sy * ly * c
                row, col = self.frame.to_px(px, py)
                self.blocked[int(round(row)), int(round(col))] = True

    # Precomputed lookups after the obstacles change
    def update(self):
        free = (~self.blocked).astype(np.uint8)
        free[[0, -1], :] = 0    # the image border counts as wall
        free[:, [0, -1]] = 0
        # Distance from each pixel centre to the nearest blocked pixel centre, m
        self.clearance = cv2.distanceTransform(free, cv2.DIST_L2, cv2.DIST_MASK_PRECISE) * self.frame.res
        rows, cols = np.nonzero(~free.astype(bool))
        xs, ys = self.frame.to_world(rows, cols)
        self.obstacles = np.c_[xs, ys]  # centres of every blocked pixel, world frame

    def clearance_at(self, x, y):
        row, col = self.frame.to_px(x, y)
        row, col = int(round(row)), int(round(col))
        h, w = self.clearance.shape
        if not (0 <= row < h and 0 <= col < w):
            return 0.0
        return float(self.clearance[row, col])

    def free(self, x, y, radius=0.0):
        return self.clearance_at(x, y) > radius

    def footprint_free(self, x, y, yaw, length, width, margin=0.0, offset=0.0):
        """Is a length x width rectangle (plus margin all round) clear of every
        blocked pixel? Its centre sits offset m ahead of (x, y) along yaw.
        Blocked pixels count as 0.05 m squares (half a pixel added to the margin).
        Exact against the pixels, with the distance map as a quick yes / no first."""
        if offset:
            x, y = x + offset * math.cos(yaw), y + offset * math.sin(yaw)
        half_l, half_w = length / 2 + margin, width / 2 + margin
        pad = self.frame.res / 2
        c = self.clearance_at(x, y)
        if c > math.hypot(half_l, half_w) + pad + self.frame.res:   # nothing even near the corners
            return True
        if c < min(half_l, half_w) + pad - self.frame.res:  # something inside for sure (centre rounded to a pixel)
            return False
        reach = math.hypot(half_l, half_w) + pad
        o = self.obstacles
        near = o[(np.abs(o[:, 0] - x) < reach) & (np.abs(o[:, 1] - y) < reach)]
        if not len(near):
            return True
        dx, dy = near[:, 0] - x, near[:, 1] - y
        cos, sin = math.cos(yaw), math.sin(yaw)
        along = np.abs(dx * cos + dy * sin)
        across = np.abs(-dx * sin + dy * cos)
        return not np.any((along < half_l + pad) & (across < half_w + pad))

    # Map for WebGUI.showNumpy: grays 0-127 (blocked dark, free light)
    def gui_image(self):
        return np.where(self.blocked, 0, 127).astype(np.uint8)
