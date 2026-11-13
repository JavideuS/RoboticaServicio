# Phase 1: the robot as a point, obstacles inflated by its radius (plain OMPL)
#
# The robot (or robot + rack) is replaced by the circle it sweeps turning in
# place about its turning centre: a point is free if the nearest obstacle is
# farther than that radius (plus margin). The circle covers every heading, so
# heading is not planned at all and the robot may turn in place anywhere on
# the path. The price: it is much bigger than the robot really is (empty
# 0.44 m, loaded ~1.1 m: the rack's half diagonal), so it keeps far from
# everything and narrow passages are closed.
#
# Everything is OMPL's stock pieces:
#   - RealVectorStateSpace(2), bounded by the map
#   - state validity: Grid.clearance (distance map of the map) > radius
#   - motion validity: OMPL's own, checking states every RESOLUTION m on the line
#   - objective: path length
#   - planner: RRT*, then OMPL's PathSimplifier
# The path is a polyline; the robot turns to face each corner and drives to it.
#
# Dropping a rack: the slot itself is usually not free for the loaded circle (the
# boxes beside B and E are 0.55 m from the slot centre, the circle is 1.17 m, and
# racks already left close in on the next slots). So the goal is the reachable
# point closest to the slot where the circle fits (nearest_free): the rack lands
# off its slot, further each time the zone fills up. That is the price of inflating.

import math
from dataclasses import dataclass
import numpy as np
import cv2
from ompl import base as ob
from ompl import geometric as og
from ompl import util as ou


# Settings
@dataclass(frozen=True)
class PointPlan:
    time: float = 2.0   # s of RRT*
    margin: float = 0.05    # m kept clear around the circle
    resolution: float = 0.02    # m between states checked along a motion
    range: float = 3.0  # m, longest edge RRT* tries in one go


POINT = PointPlan()


class PointPlanner:
    def __init__(self, grid, radius, settings=POINT):
        self.grid, self.radius, self.cfg = grid, radius, settings
        space = ob.RealVectorStateSpace(2)
        bounds = ob.RealVectorBounds(2)
        h, w = grid.blocked.shape
        corners = [grid.frame.to_world(r, c) for r, c in ((0, 0), (h - 1, w - 1))]
        bounds.setLow(0, min(p[0] for p in corners))
        bounds.setHigh(0, max(p[0] for p in corners))
        bounds.setLow(1, min(p[1] for p in corners))
        bounds.setHigh(1, max(p[1] for p in corners))
        space.setBounds(bounds)
        self.space = space
        self.ss = og.SimpleSetup(space)
        self.ss.setStateValidityChecker(ob.StateValidityCheckerFn(lambda s: self.free(s[0], s[1])))
        si = self.ss.getSpaceInformation()
        si.setStateValidityCheckingResolution(settings.resolution / space.getMaximumExtent())
        self.ss.setOptimizationObjective(ob.PathLengthOptimizationObjective(si))
        ou.setLogLevel(ou.LOG_ERROR)

    # The circle at (x, y) clear of every blocked pixel (half a pixel for its size)
    def free(self, x, y):
        return self.grid.clearance_at(x, y) > self.radius + self.cfg.margin + self.grid.frame.res / 2

    # The point closest to target where the circle fits, in the free area start is in
    def nearest_free(self, start, target):
        need = self.radius + self.cfg.margin + self.grid.frame.res / 2
        free = (self.grid.clearance > need).astype(np.uint8)
        _, labels = cv2.connectedComponents(free)
        r, c = (int(round(v)) for v in self.grid.frame.to_px(*start[:2]))
        h, w = free.shape
        if not (0 <= r < h and 0 <= c < w and free[r, c]):
            return None
        rows, cols = np.nonzero(labels == labels[r, c])
        xs, ys = self.grid.frame.to_world(rows, cols)
        k = int(np.argmin(np.hypot(xs - target[0], ys - target[1])))
        return float(xs[k]), float(ys[k])

    def plan(self, start, goals, time=None):
        """start (x, y); goals: list of (x, y), any of them will do. Returns the
        list of points (start ... goal) or None."""
        if not self.free(*start[:2]):
            return None
        goals = [g[:2] for g in goals if self.free(*g[:2])]
        if not goals:
            return None
        self.ss.clear()
        s = ob.State(self.space)
        s[0], s[1] = start[0], start[1]
        self.ss.setStartState(s)
        goal_states = ob.GoalStates(self.ss.getSpaceInformation())
        for gx, gy in goals:
            g = ob.State(self.space)
            g[0], g[1] = gx, gy
            goal_states.addState(g)
        self.ss.setGoal(goal_states)
        rrt = og.RRTstar(self.ss.getSpaceInformation())
        rrt.setRange(self.cfg.range)
        self.ss.setPlanner(rrt)
        if not self.ss.solve(time or self.cfg.time) or not self.ss.haveExactSolutionPath():
            return None
        path = self.ss.getSolutionPath()
        og.PathSimplifier(self.ss.getSpaceInformation()).simplifyMax(path)
        return [(st[0], st[1]) for st in path.getStates()]


def length(points):
    return sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(points, points[1:]))


# A polyline as commands for the controller: face each corner, drive to it
# forwards; at the end turn to final_yaw if given
def point_commands(points, final_yaw=None):
    out = []
    for (x0, y0), (x1, y1) in zip(points, points[1:]):
        if math.hypot(x1 - x0, y1 - y0) < 1e-3:
            continue
        out.append(("turn", math.atan2(y1 - y0, x1 - x0)))
        out.append(("drive", x1, y1, 1))
    if final_yaw is not None:
        out.append(("turn", final_yaw))
    return out
