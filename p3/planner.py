# Hybrid A* with Reeds-Shepp shortcuts, from the scanner's map to a parking goal.
#
# Design taken from Nav2's Smac Planner (nav2_smac_planner, Hybrid-A*):
#   Copyright (c) 2020, Samsung Research America
#   Copyright (c) 2020, Applied Electric Vehicles Pty Ltd
#   Copyright (c) 2023, Open Navigation LLC
#   Licensed under the Apache License, Version 2.0
#   (http://www.apache.org/licenses/LICENSE-2.0)
# Reeds-Shepp path words ported from PythonRobotics
# (PathPlanning/ReedsSheppPath/reeds_shepp_path_planning.py):
#   Copyright (c) 2016 - now Atsushi Sakai and other contributors, MIT License
# Rewritten here in a smaller form, with this car's steering limits and footprint.
#
# Search over (x, y, heading) of the rear axle, the point the car turns about:
# - each node is reached by driving 0.9 m (about one heading bin at full lock)
#   forward or backward, at full lock left or right, half lock or straight.
#   Full lock is not the same on each side and gear (car.py), so every motion
#   uses 85% of what the car holds there: the rest is margin for the controller.
# - Reeds-Shepp paths have a single radius, so they are made for a few radii
#   and kept only if every arc is within the limit of its gear and side
# - cost is the distance driven, with Smac's penalties for reversing, for
#   steering and for changing the steering side, plus one of our own for every
#   change of gear, which is what keeps manoeuvres short
# - heuristic: the larger of the Reeds-Shepp length ignoring obstacles and the
#   distance around obstacles ignoring the turning radius, as Smac does
# - analytic expansion: from time to time, and at every node once close, the
#   Reeds-Shepp paths to the goal are tried, and the first free one ends the search
# - into a bay the search aims 1.5 m outside it and the path ends with a
#   straight 1.5 m along the bay, so the car has room to finish aligned
# - collisions: a distance map of the laser hits plus the walls we assume.
#   Clear at the box centre by more than its half diagonal: free. Something
#   within half the width of its middle line: hit. Only the rest get the
#   whole rectangle (outline every 0.1 m, inside every 0.5 m).
# - parallel spots skip the search: every parallel parking is the same moves
#   seen from the spot, so a fixed pattern (PATTERN) is placed on the goal,
#   checked against the map and driven. Only if it does not fit do we search.

import heapq
import math
import time
from dataclasses import dataclass
import numpy as np
from scipy.ndimage import distance_transform_edt
from car import CAR
from sensors import wrap


@dataclass(frozen=True)
class PlanSettings:
    resolution: float = 0.1     # m, distance map
    xy_bin: float = 0.3     # m, nodes closer than this (same heading bin) are the same
    heading_bins: int = 72  # 5 deg
    step: float = 0.9   # m driven per expansion
    steering: tuple = (1.0, 0.5, 0.0, -0.5, -1.0)   # fractions of full lock, + left
    lock_use: float = 0.85  # part of the measured full lock curvature planned with
    sample: float = 0.3     # m, collision samples along a motion
    margin: float = 0.25    # m, kept from every hit: the controller is a few cm off, and stops at 0.1
    reverse_penalty: float = 1.1    # x distance driven backwards: normal when parking
    steer_penalty: float = 1.05     # x distance driven with the wheels turned
    turn_change_penalty: float = 0.3    # m, added when the steering changes between motions
    gear_penalty: float = 4.0   # m, added at every change of gear
    heuristic_weight: float = 1.2
    close: float = 12.0     # m, below this heuristic every node tries Reeds-Shepp
    shortcut_every: int = 8     # further away, every this many expansions
    shortcut_tries: int = 6     # cheapest Reeds-Shepp paths checked each time
    max_expansions: int = 30000
    holonomic_cell: float = 0.3     # m, grid of the obstacle-aware heuristic
    entry: float = 1.5  # m, last straight into a bay


PLAN = PlanSettings()


# Parallel parking, rear axle, row to the right of the goal: start beside the
# row (along, across) from the goal facing its way, then drive these motions
# (curvature 1/m + left, signed length m). Nose out at full left lock, reverse
# in, straighten at full left lock, then nudges. Found offline on the line
# world's 8.6 m gap, four scans of it overlaid (human moves at full lock kept
# 0.3 m from hits, finished by the search); a longer gap only leaves room
# unused behind. It fits with only a few cm to spare, so the car is first
# taken exactly to its start (Reeds-Shepp) rather than starting it from where it is.
@dataclass(frozen=True)
class Pattern:
    along: float = 1.74
    across: float = 2.785   # = 0.6 m from the cars' sides + inset + our width
    motions: tuple = ((0.122, 5.007), (0.0, -4.5), (0.104, -4.759), (-0.098, 1.182), (0.0, 0.468),
                      (0.0714, 0.748), (-0.0714, -0.75), (0.0714, -0.75), (-0.0714, 0.748))
    fit: float = 2.5    # m, sideways from the start the car may be (the lead-in moves it): beyond, it is not beside the row
    slides: tuple = (0.0, 0.1, -0.1, 0.2, -0.2, 0.3, -0.3, 0.4, -0.4, 0.5, -0.5, 0.6, -0.6)  # m, goal moved along the gap until it fits
    heading: float = math.radians(10)   # rad off the street the car may be: the lead-in straightens it


PATTERN = Pattern()

# Footprint from the rear axle
FRONT = CAR.body.front - CAR.body.rear_axle
REAR = CAR.body.rear + CAR.body.rear_axle
HALF = CAR.body.half_width


# Curvature planned with at full lock, by gear and side (+1 left)
def lock(gear, side):
    return PLAN.lock_use * CAR.kinematics.max_curvature(gear, side)


LOCKS = {(g, s): lock(g, s) for g in (1, -1) for s in (1, -1)}
RADII = sorted({1 / k for k in LOCKS.values()})     # the Reeds-Shepp radii tried


# Odom point pose <-> rear axle pose
def to_axle(pose):
    x, y, h = pose
    return x + CAR.body.rear_axle * math.cos(h), y + CAR.body.rear_axle * math.sin(h), h


def to_odom(pose):
    x, y, h = pose
    return x - CAR.body.rear_axle * math.cos(h), y - CAR.body.rear_axle * math.sin(h), h


# Pose after driving distance d (negative: backwards) with curvature k
def drive(pose, k, d):
    x, y, h = pose
    if abs(k) < 1e-9:
        return x + d * math.cos(h), y + d * math.sin(h), h
    h1 = h + k * d
    return x + (math.sin(h1) - math.sin(h)) / k, y + (math.cos(h) - math.cos(h1)) / k, h1


def outline():
    pts = []
    for x in np.linspace(-REAR, FRONT, int((FRONT + REAR) / 0.1) + 1):
        pts += [(x, HALF), (x, -HALF)]
    for y in np.linspace(-HALF, HALF, int(2 * HALF / 0.1) + 1):
        pts += [(FRONT, y), (-REAR, y)]
    inside = [(x, y) for x in np.arange(-REAR + 0.5, FRONT - 0.2, 0.5) for y in np.arange(-HALF + 0.5, HALF - 0.2, 0.5)]
    return np.array(pts), np.array(inside)


OUTLINE, INSIDE = outline()
MIDDLE = (FRONT - REAR) / 2     # box centre, from the rear axle
DIAGONAL = math.hypot((FRONT + REAR) / 2, HALF)
SPINE = np.array([(x, 0.0) for x in np.linspace(-REAR + HALF, FRONT - HALF, 4)])   # middle line points a HALF circle fits around


# Reeds-Shepp, in units of the turning radius: start at the origin facing +x,
# goal (x, y, phi). Each word returns segment lengths (negative: backwards) and
# their kinds, "L" / "R" full lock or "S" straight, or None if it does not exist.

def mod2pi(x):
    v = math.fmod(x, math.copysign(2 * math.pi, x))
    if v < -math.pi:
        v += 2 * math.pi
    elif v > math.pi:
        v -= 2 * math.pi
    return v


def polar(x, y):
    return math.hypot(x, y), math.atan2(y, x)


def lsl(x, y, phi):
    u, t = polar(x - math.sin(phi), y - 1 + math.cos(phi))
    if 0 <= t <= math.pi:
        v = mod2pi(phi - t)
        if 0 <= v <= math.pi:
            return [t, u, v], "LSL"


def lsr(x, y, phi):
    u1, t1 = polar(x + math.sin(phi), y - 1 - math.cos(phi))
    u1 = u1 ** 2
    if u1 >= 4:
        u = math.sqrt(u1 - 4)
        t = mod2pi(t1 + math.atan2(2, u))
        v = mod2pi(t - phi)
        if t >= 0 and v >= 0:
            return [t, u, v], "LSR"


def lxrxl(x, y, phi):
    u1, theta = polar(x - math.sin(phi), y - 1 + math.cos(phi))
    if u1 <= 4:
        a = math.acos(0.25 * u1)
        t = mod2pi(a + theta + math.pi / 2)
        u = mod2pi(math.pi - 2 * a)
        return [t, -u, mod2pi(phi - t - u)], "LRL"


def lxrl(x, y, phi):
    u1, theta = polar(x - math.sin(phi), y - 1 + math.cos(phi))
    if u1 <= 4:
        a = math.acos(0.25 * u1)
        t = mod2pi(a + theta + math.pi / 2)
        u = mod2pi(math.pi - 2 * a)
        return [t, -u, -mod2pi(-phi + t + u)], "LRL"


def lrxl(x, y, phi):
    u1, theta = polar(x - math.sin(phi), y - 1 + math.cos(phi))
    if 0 < u1 <= 4:
        u = math.acos(1 - u1 ** 2 * 0.125)
        a = math.asin(max(-1.0, min(1.0, 2 * math.sin(u) / u1)))
        t = mod2pi(-a + theta + math.pi / 2)
        return [t, u, -mod2pi(t - u - phi)], "LRL"


def lrxlr(x, y, phi):
    u1, theta = polar(x + math.sin(phi), y - 1 - math.cos(phi))
    if u1 <= 2:
        a = math.acos((u1 + 2) * 0.25)
        t = mod2pi(theta + a + math.pi / 2)
        u = mod2pi(a)
        v = mod2pi(phi - t + 2 * u)
        if t >= 0 and u >= 0 and v >= 0:
            return [t, u, -u, -v], "LRLR"


def lxrlxr(x, y, phi):
    u1, theta = polar(x + math.sin(phi), y - 1 - math.cos(phi))
    u2 = (20 - u1 ** 2) / 16
    if 0 <= u2 <= 1 and u1 > 0:
        u = math.acos(u2)
        a = math.asin(max(-1.0, min(1.0, 2 * math.sin(u) / u1)))
        t = mod2pi(theta + a + math.pi / 2)
        v = mod2pi(t - phi)
        if t >= 0 and v >= 0:
            return [t, -u, -u, v], "LRLR"


def lxr90sl(x, y, phi):
    u1, theta = polar(x - math.sin(phi), y - 1 + math.cos(phi))
    if u1 >= 2:
        u = math.sqrt(u1 ** 2 - 4) - 2
        a = math.atan2(2, math.sqrt(u1 ** 2 - 4))
        t = mod2pi(theta + a + math.pi / 2)
        v = mod2pi(t - phi + math.pi / 2)
        if t >= 0 and v >= 0:
            return [t, -math.pi / 2, -u, -v], "LRSL"


def lsr90xl(x, y, phi):
    u1, theta = polar(x - math.sin(phi), y - 1 + math.cos(phi))
    if u1 >= 2:
        u = math.sqrt(u1 ** 2 - 4) - 2
        a = math.atan2(math.sqrt(u1 ** 2 - 4), 2)
        t = mod2pi(theta - a + math.pi / 2)
        v = mod2pi(t - phi - math.pi / 2)
        if t >= 0 and v >= 0:
            return [t, u, math.pi / 2, -v], "LSRL"


def lxr90sr(x, y, phi):
    u1, theta = polar(x + math.sin(phi), y - 1 - math.cos(phi))
    if u1 >= 2:
        t = mod2pi(theta + math.pi / 2)
        v = mod2pi(phi - t - math.pi / 2)
        if t >= 0 and v >= 0:
            return [t, -math.pi / 2, -(u1 - 2), -v], "LRSR"


def lsl90xr(x, y, phi):
    u1, theta = polar(x + math.sin(phi), y - 1 - math.cos(phi))
    if u1 >= 2:
        t = mod2pi(theta)
        v = mod2pi(phi - t - math.pi / 2)
        if t >= 0 and v >= 0:
            return [t, u1 - 2, math.pi / 2, -v], "LSLR"


def lxr90sl90xr(x, y, phi):
    u1, theta = polar(x + math.sin(phi), y - 1 - math.cos(phi))
    if u1 >= 4:
        u = math.sqrt(u1 ** 2 - 4) - 4
        a = math.atan2(2, math.sqrt(u1 ** 2 - 4))
        t = mod2pi(theta + a + math.pi / 2)
        v = mod2pi(t - phi)
        if t >= 0 and v >= 0:
            return [t, -math.pi / 2, -u, -math.pi / 2, v], "LRSLR"


WORDS = (lsl, lsr, lxrxl, lxrl, lrxl, lrxlr, lxrlxr, lxr90sl, lsr90xl, lxr90sr, lsl90xr, lxr90sl90xr)
MIRROR = str.maketrans("LR", "RL")


# Every Reeds-Shepp path of radius r between two poses as [(curvature, signed
# length m)], using the four symmetries of each word (driven backwards,
# mirrored, both). With check, only those the car can drive at that radius.
def reeds_shepp(start, goal, r, check=True):
    dx, dy = goal[0] - start[0], goal[1] - start[1]
    c, s = math.cos(start[2]), math.sin(start[2])
    x, y, phi = (c * dx + s * dy) / r, (-s * dx + c * dy) / r, wrap(goal[2] - start[2])
    paths = []
    for word in WORDS:
        for sx, sy, back, mirror in ((1, 1, False, False), (-1, 1, True, False), (1, -1, False, True), (-1, -1, True, True)):
            found = word(sx * x, sy * y, phi if sx == sy else -phi)
            if not found:
                continue
            lengths, kinds = found
            if back:
                lengths = [-l for l in lengths]
            if mirror:
                kinds = kinds.translate(MIRROR)
            segments = [({"L": 1 / r, "R": -1 / r, "S": 0.0}[k], l * r) for k, l in zip(kinds, lengths) if abs(l) > 1e-6]
            if segments and (not check or all(not k or 1 / r <= LOCKS[(1 if d > 0 else -1, 1 if k > 0 else -1)] + 1e-9
                                              for k, d in segments)):
                paths.append(segments)
    return paths


# Cost of driving distance d (negative: backwards) with steering side k
# (+1, 0, -1) after a motion in gear `gear` with side `last` (None at the start)
def motion_cost(k, d, gear, last):
    cost = abs(d) * (PLAN.reverse_penalty if d < 0 else 1.0) * (PLAN.steer_penalty if k else 1.0)
    if gear and gear != (1 if d > 0 else -1):
        cost += PLAN.gear_penalty
    elif last is not None and last != k:
        cost += PLAN.turn_change_penalty
    return cost


def path_cost(segments, gear=0, last=None):
    cost = 0.0
    for curvature, length in segments:
        k = int(np.sign(curvature))
        cost += motion_cost(k, length, gear, last)
        gear, last = (1 if length > 0 else -1), k
    return cost


@dataclass
class Path:
    poses: list     # [(x, y, heading)] of the rear axle, row frame, every ~0.1 m
    gears: list     # +1 forward, -1 backward, for the motion that reaches each pose
    curvatures: list    # 1/m, of the motion that reaches each pose
    cost: float
    expansions: int
    goal: tuple = None  # odom point pose it ends at, when found by best()

    # Pieces driven in one gear: [(gear, first pose, last pose)], indices inclusive
    def pieces(self):
        out, start = [], 0
        for i in range(2, len(self.gears) + 1):
            if i == len(self.gears) or self.gears[i] != self.gears[i - 1]:
                out.append((self.gears[i - 1], start, i - 1))
                start = i - 1
        return out


class Planner:
    # points: (N, 2) obstacles in the row frame. walls: list of segments
    # ((u0, v0), (u1, v1)) we assume solid although no laser sees them.
    # margin: kept from every hit, PLAN.margin unless asked otherwise.
    def __init__(self, points, walls=(), margin=None):
        self.margin = PLAN.margin if margin is None else margin
        pts = [np.asarray(points, dtype=float).reshape(-1, 2)]
        for (a, b) in walls:
            n = int(math.hypot(b[0] - a[0], b[1] - a[1]) / (PLAN.resolution / 2)) + 2
            pts.append(np.linspace(a, b, n))
        self.points = np.vstack(pts)
        res = PLAN.resolution
        self.lo = self.points.min(axis=0) - 6.0
        size = np.ceil((self.points.max(axis=0) + 6.0 - self.lo) / res).astype(int) + 1
        occupied = np.zeros(size, dtype=bool)
        idx = np.round((self.points - self.lo) / res).astype(int)
        occupied[idx[:, 0], idx[:, 1]] = True
        self.dist = distance_transform_edt(~occupied) * res

    # Distance to the nearest hit at each point, x and y arrays of any shape.
    # The map reaches 6 m past every hit and wall, so clipping is enough.
    def clearance(self, x, y):
        i = np.clip(((x - self.lo[0]) / PLAN.resolution + 0.5).astype(int), 0, self.dist.shape[0] - 1)
        j = np.clip(((y - self.lo[1]) / PLAN.resolution + 0.5).astype(int), 0, self.dist.shape[1] - 1)
        return self.dist[i, j]

    def placed(self, poses, shape):
        c, s = np.cos(poses[:, 2])[:, None], np.sin(poses[:, 2])[:, None]
        return poses[:, 0:1] + shape[:, 0] * c - shape[:, 1] * s, poses[:, 1:2] + shape[:, 0] * s + shape[:, 1] * c

    # Whether every pose (N, 3) is free, the car's rectangle against the hits
    def free(self, poses):
        poses = np.atleast_2d(np.asarray(poses, dtype=float))
        h = poses[:, 2]
        centre = self.clearance(poses[:, 0] + MIDDLE * np.cos(h), poses[:, 1] + MIDDLE * np.sin(h))
        unsure = poses[centre < DIAGONAL + self.margin]
        if not len(unsure):
            return True
        if (self.clearance(*self.placed(unsure, SPINE)) < HALF).any():
            return False
        for shape, need in ((OUTLINE, self.margin), (INSIDE, 0.36)):
            if (self.clearance(*self.placed(unsure, shape)) < need).any():
                return False
        return True

    # Poses every ~sample along a list of (curvature, signed length)
    def sample(self, pose, segments, every):
        poses, gears, curvs = [], [], []
        for k, length in segments:
            n = max(1, int(math.ceil(abs(length) / every)))
            for i in range(1, n + 1):
                poses.append(drive(pose, k, length * i / n))
                gears.append(1 if length > 0 else -1)
                curvs.append(k)
            pose = poses[-1]
        return poses, gears, curvs

    # Obstacle-aware distance to the goal from every cell, ignoring the turning
    # radius (Dijkstra on a coarse grid, cells closer than half the car's width blocked)
    def holonomic(self, goal):
        cell = PLAN.holonomic_cell
        step = int(round(cell / PLAN.resolution))
        free = self.dist[::step, ::step] > HALF * 0.9
        h = np.full(free.shape, np.inf)
        gi = tuple(np.clip(np.round((np.array(goal[:2]) - self.lo) / cell).astype(int), 0, np.array(free.shape) - 1))
        h[gi] = 0.0
        queue = [(0.0, gi)]
        moves = [(dx, dy, math.hypot(dx, dy) * cell) for dx in (-1, 0, 1) for dy in (-1, 0, 1) if dx or dy]
        while queue:
            d, (i, j) = heapq.heappop(queue)
            if d > h[i, j]:
                continue
            for dx, dy, c in moves:
                a, b = i + dx, j + dy
                if 0 <= a < h.shape[0] and 0 <= b < h.shape[1] and (free[a, b] or d < 3.0) and d + c < h[a, b]:
                    h[a, b] = d + c
                    heapq.heappush(queue, (d + c, (a, b)))
        return h

    def heuristic(self, pose, goal, table):
        i, j = np.round((np.array(pose[:2]) - self.lo) / PLAN.holonomic_cell).astype(int)
        holo = table[i, j] if 0 <= i < table.shape[0] and 0 <= j < table.shape[1] else math.inf
        paths = reeds_shepp(pose, goal, RADII[0], check=False)     # tightest radius: never too long
        rs = min(sum(abs(l) for _, l in p) for p in paths) if paths else 0.0
        return max(holo if math.isfinite(holo) else 1e3, rs)

    # Free Reeds-Shepp path from pose to goal, cheapest first, or None
    def shortcut(self, pose, goal, gear):
        paths = [p for r in RADII for p in reeds_shepp(pose, goal, r)]
        for segments in sorted(paths, key=lambda p: path_cost(p, gear))[:PLAN.shortcut_tries]:
            poses, gears, curvs = self.sample(pose, segments, PLAN.sample)
            if self.free(poses):
                return segments, path_cost(segments, gear)
        return None

    def key(self, pose):
        return (int(round(pose[0] / PLAN.xy_bin)), int(round(pose[1] / PLAN.xy_bin)),
                int(round(wrap(pose[2]) / (2 * math.pi / PLAN.heading_bins))) % PLAN.heading_bins)

    # Cheapest Path to any of the goals (odom point poses, row frame), tried in
    # order: each search gives up once it cannot beat the best so far. entries
    # gives for each goal the gear of a last straight into it (0: none).
    def best(self, start, goals, entries=None, deadline=None):
        found = None
        for goal, entry in zip(goals, entries or [0] * len(goals)):
            target, tail = to_axle(goal), ()
            if entry:
                tail = ((0.0, entry * PLAN.entry),)
                outside = drive(target, 0.0, -entry * PLAN.entry)
                if self.free(self.sample(outside, tail, PLAN.sample)[0]):
                    target = outside
                else:
                    tail = ()
            path = self.plan(to_axle(start), target, math.inf if found is None else found.cost, tail, deadline)
            if path is not None and (found is None or path.cost < found.cost):
                path.goal = goal
                found = path
        return found

    # Rear axle poses in the row frame -> Path, or None if nothing was found
    # (or nothing cheaper than bound). tail: motions driven after the goal.
    # deadline: time.monotonic() to give up at.
    def plan(self, start, goal, bound=math.inf, tail=(), deadline=None):
        if not self.free([goal]):
            return None
        table = self.holonomic(goal)
        motions = [(f * LOCKS[(gear, 1 if f > 0 else -1)], gear * PLAN.step) for gear in (1, -1) for f in PLAN.steering]
        nodes = [(tuple(start), None, None, 0.0, 0)]  # pose, parent index, motion (k, d), g, gear
        best = {self.key(start): 0.0}
        queue = [(PLAN.heuristic_weight * self.heuristic(start, goal, table), 0)]
        expansions = 0
        while queue and expansions < PLAN.max_expansions:
            f, n = heapq.heappop(queue)
            if f > bound or (deadline is not None and time.monotonic() > deadline):
                return None
            pose, _, motion, g, gear = nodes[n]
            last = None if motion is None else np.sign(motion[0])
            if g > best.get(self.key(pose), math.inf) + 1e-9:
                continue
            expansions += 1
            h = self.heuristic(pose, goal, table)
            if h < PLAN.close or expansions % PLAN.shortcut_every == 0:
                found = self.shortcut(pose, goal, gear)
                if found:
                    return self.build(nodes, n, found, expansions, tail)
            for k, d in motions:
                poses, _, _ = self.sample(pose, [(k, d)], PLAN.sample)
                end = poses[-1]
                if not self.free(poses):
                    continue
                new_gear = 1 if d > 0 else -1
                cost = motion_cost(np.sign(k), d, gear, last)
                key = self.key(end)
                if g + cost < best.get(key, math.inf):
                    best[key] = g + cost
                    nodes.append((end, n, (k, d), g + cost, new_gear))
                    heapq.heappush(queue, (g + cost + PLAN.heuristic_weight * self.heuristic(end, goal, table), len(nodes) - 1))
        return None

    # Path along PATTERN from start to goal (odom point poses, row frame), with a
    # Reeds-Shepp lead-in to where it begins, or None if the car is not beside
    # the row, or the lead-in or the pattern hits something wherever the goal
    # slides to. The Path's goal is where it ends.
    def pattern(self, start, goal):
        s = to_axle(start)
        c, sn = math.cos(goal[2]), math.sin(goal[2])
        for slide in PATTERN.slides:
            moved = (goal[0] + slide * c, goal[1] + slide * sn, goal[2])
            g = to_axle(moved)
            across = -(s[0] - g[0]) * sn + (s[1] - g[1]) * c
            if abs(across - PATTERN.across) > PATTERN.fit or abs(wrap(s[2] - g[2])) > PATTERN.heading:
                return None
            begin = (g[0] + PATTERN.along * c - PATTERN.across * sn, g[1] + PATTERN.along * sn + PATTERN.across * c, g[2])
            lead = self.shortcut(s, begin, 0)
            if lead is None:
                continue
            motions = list(lead[0]) + list(PATTERN.motions)
            poses, gears, curvs = self.sample(s, motions, 0.1)
            if self.free(poses):
                return Path([s] + poses, gears[:1] + gears, curvs[:1] + curvs, path_cost(motions), 0, moved)
        return None

    def build(self, nodes, n, found, expansions, tail):
        segments, rs_cost = found
        g = nodes[n][3]
        last = segments[-1] if segments else (nodes[n][2] or (0.0, 1.0))
        rs_cost += path_cost(list(tail), 1 if last[1] > 0 else -1, int(np.sign(last[0])))
        motions = []
        while nodes[n][1] is not None:
            motions.append(nodes[n][2])
            n = nodes[n][1]
        motions.reverse()
        motions += segments + list(tail)
        poses, gears, curvs = self.sample(nodes[0][0], motions, 0.1)
        return Path([nodes[0][0]] + poses, gears[:1] + gears, curvs[:1] + curvs, g + rs_cost, expansions)
