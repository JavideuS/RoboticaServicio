# Phase 3: the Ackermann robot, Reeds-Shepp paths with OMPL
#
# A car-like robot cannot turn in place: it moves on arcs of radius >= its
# minimum turning radius, forwards or backwards.
#
# Reeds-Shepp curves are the shortest such paths between two poses in free space
# (arcs at the minimum radius and straight lines, with gear changes), and OMPL
# has them as a state space: the distance between two states is the Reeds-Shepp
# length and interpolating follows the curve. So the planner only needs:
#   - ReedsSheppStateSpace(radius): (x, y, yaw) of the rear axle centre, the
#     point the turning radius is measured at
#   - state validity: the footprint (robot, or the rack while loaded) placed
#     from the rear axle is clear on the Grid (warehouse.py), as in stage 2
#   - motion validity: OMPL's own, checking states every RESOLUTION m along the curve
#   - objective: path length (Reeds-Shepp length)
#   - planner: RRT* (or another optimizing one) for PLAN.time, then OMPL's PathSimplifier
# The path is then sampled every STEP m, with the gear (+1 forwards, -1 backwards)
# of each piece, for the controller.
#
# Getting under a rack is a narrow passage: the 0.53 m robot goes in by the rack's
# short side, between legs 0.76 m apart (drawn 1-3 px on the map). Random samples
# almost never land in it: with a 0.05 m margin RRT* found no path in 3 s for 3 of
# the 6 racks. So the mission plans to a pre-entry pose in line with the rack,
# ENTRY m out, and drives the rest as a straight line checked with a smaller margin
# (line() + segment_free()); leaving a rack after the putdown is the same, reversed.

import math
from dataclasses import dataclass
from ompl import base as ob
from ompl import geometric as og
from ompl import util as ou


# Settings
@dataclass(frozen=True)
class RSPlan:
    time: float = 3.0   # s of planning
    margin: float = 0.05    # m kept clear around the footprint
    resolution: float = 0.02    # m along the curve between states checked
    step: float = 0.05  # m between the poses handed to the controller
    algorithm: str = "RRTstar"
    entry: float = 2.5  # m from the pre-entry pose to under the rack: the robot out of the legs (1.6) and room to settle
    entry_margin: float = 0.02  # m kept clear on the straight way in


RS = RSPlan()


def wrap(angle):
    return (angle + math.pi) % (2 * math.pi) - math.pi


class RSPlanner:
    def __init__(self, grid, footprint, radius, settings=RS):
        self.grid, self.foot, self.radius, self.cfg = grid, footprint, radius, settings
        space = ob.ReedsSheppStateSpace(radius)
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
        self.ss.setStateValidityChecker(ob.StateValidityCheckerFn(lambda s: self.pose_free(s.getX(), s.getY(), s.getYaw())))
        si = self.ss.getSpaceInformation()
        si.setStateValidityCheckingResolution(settings.resolution / space.getMaximumExtent())
        self.ss.setOptimizationObjective(ob.PathLengthOptimizationObjective(si))
        ou.setLogLevel(ou.LOG_ERROR)

    def pose_free(self, x, y, yaw, margin=None):
        cx, cy, a = self.foot.place(x, y, yaw)
        return self.grid.footprint_free(cx, cy, a, self.foot.length, self.foot.width,
                                        self.cfg.margin if margin is None else margin)

    # Straight from a to b keeping a's heading, every resolution m
    def segment_free(self, a, b, margin=None):
        return all(self.pose_free(*p, margin=margin) for p in line(a, b, self.cfg.resolution))

    def plan(self, start, goals, time=None):
        """start (x, y, yaw) of the rear axle; goals: list of them, any will do.
        Returns (poses every STEP m, gears +-1 per pose, length) or None."""
        start = (start[0], start[1], wrap(start[2]))
        if not self.pose_free(*start):
            return None
        goals = [(g[0], g[1], wrap(g[2])) for g in goals if self.pose_free(*g)]
        if not goals:
            return None
        self.ss.clear()
        s = ob.State(self.space)
        s().setX(start[0]), s().setY(start[1]), s().setYaw(start[2])
        self.ss.setStartState(s)
        goal_states = ob.GoalStates(self.ss.getSpaceInformation())
        for g in goals:
            gs = ob.State(self.space)
            gs().setX(g[0]), gs().setY(g[1]), gs().setYaw(g[2])
            goal_states.addState(gs)
        self.ss.setGoal(goal_states)
        self.ss.setPlanner(getattr(og, self.cfg.algorithm)(self.ss.getSpaceInformation()))
        if not self.ss.solve(time or self.cfg.time) or not self.ss.haveExactSolutionPath():
            return None
        path = self.ss.getSolutionPath()
        og.PathSimplifier(self.ss.getSpaceInformation()).simplifyMax(path)
        length = path.length()
        path.interpolate(max(2, int(math.ceil(length / self.cfg.step)) + 1))
        poses = [(st.getX(), st.getY(), st.getYaw()) for st in path.getStates()]
        return poses, gears(poses), length


# Poses every step m on the straight line from a to b, with a's heading
def line(a, b, step):
    n = max(1, int(math.ceil(math.hypot(b[0] - a[0], b[1] - a[1]) / step)))
    return [(a[0] + (b[0] - a[0]) * i / n, a[1] + (b[1] - a[1]) * i / n, a[2]) for i in range(n + 1)]


# Gear of each pose: whether the next one is ahead of it or behind (the last
# pose keeps the one before it)
def gears(poses):
    out = []
    for (x0, y0, a0), (x1, y1, _) in zip(poses, poses[1:]):
        ahead = (x1 - x0) * math.cos(a0) + (y1 - y0) * math.sin(a0)
        out.append(1 if ahead >= 0 else -1)
    out.append(out[-1] if out else 1)
    return out


# Cut the path where the gear changes: list of (poses, gear) pieces
def pieces(poses, gear):
    out, start = [], 0
    for i in range(1, len(poses)):
        if gear[i] != gear[start] or i == len(poses) - 1:
            end = i if gear[i] != gear[start] else i + 1
            out.append((poses[start:end + (1 if end < len(poses) else 0)], gear[start]))
            start = i
    return [p for p in out if len(p[0]) > 1]
