# Path planning with OMPL: straight lines at any angle, turning in place between them
#
# The robot is a differential drive (no sideways motion), so it changes direction
# by turning its whole body, and a carried rack turns with it. A path is a list of
# poses; between two poses the robot
#   1. turns in place to face along the segment (or away from it, to reverse,
#      whichever is the smaller turn)
#   2. drives straight to the next position
#   3. turns in place to the next pose's heading
# Without curves the shortest path is a polyline, so the planner looks for the
# shortest polyline, plus a small cost per radian turned (each turn is a stop).
#
# OMPL pieces:
#   - SE2StateSpace: (x, y, yaw), bounded by the map
#   - state validity: the footprint is clear on the Grid (warehouse.py)
#   - motion validator: the three steps above, sweeping the footprint (a loaded
#     turn in place sweeps a circle of ~1.09 m radius: the rack's half diagonal)
#   - objective: length + TURN.cost * radians turned
#   - planner: RRT* for PLAN.time seconds, then our own shortcut pass that keeps
#     the turn-drive-turn semantics (OMPL's simplifier would interpolate yaws)

import math
from dataclasses import dataclass
import numpy as np
from ompl import base as ob
from ompl import geometric as og
from ompl import util as ou
from warehouse import Footprint


# Settings
@dataclass(frozen=True)
class Plan:
    time: float = 2.0   # s of RRT* per plan
    margin: float = 0.05    # m kept clear around the footprint
    turn_cost: float = 0.3  # m of path one radian of turning is worth
    arc_step: float = 0.04  # m the footprint's far corner moves between two checks of a turn
    range: float = 3.0  # m, longest edge RRT* tries in one go
    algorithm: str = "InformedRRTstar"  # most consistent of RRT*, InformedRRT*, BIT*, ABIT* in 2 s (measured)


PLAN = Plan()


def wrap(angle):
    return (angle + math.pi) % (2 * math.pi) - math.pi


# One straight move: heading to drive with, signed length, and the two turns
def straight(x0, y0, a0, x1, y1, a1):
    dx, dy = x1 - x0, y1 - y0
    length = math.hypot(dx, dy)
    if length < 1e-6:
        return a0, 0.0, wrap(a1 - a0), 0.0
    forward = math.atan2(dy, dx)
    backward = wrap(forward + math.pi)
    turns_fwd = abs(wrap(forward - a0)) + abs(wrap(a1 - forward))
    turns_back = abs(wrap(backward - a0)) + abs(wrap(a1 - backward))
    if turns_back < turns_fwd:
        return backward, -length, wrap(backward - a0), wrap(a1 - backward)
    return forward, length, wrap(forward - a0), wrap(a1 - forward)


class Planner:
    def __init__(self, grid, footprint, settings=PLAN):
        self.grid, self.foot, self.cfg = grid, footprint, settings
        self.checks = 0
        space = ob.SE2StateSpace()
        bounds = ob.RealVectorBounds(2)
        h, w = grid.blocked.shape
        corners = [grid.frame.to_world(r, c) for r, c in ((0, 0), (h - 1, w - 1))]
        bounds.setLow(0, min(p[0] for p in corners))
        bounds.setHigh(0, max(p[0] for p in corners))
        bounds.setLow(1, min(p[1] for p in corners))
        bounds.setHigh(1, max(p[1] for p in corners))
        space.setBounds(bounds)
        self.ss = og.SimpleSetup(space)
        si = self.ss.getSpaceInformation()
        self.ss.setStateValidityChecker(ob.StateValidityCheckerFn(lambda s: self.pose_free(s.getX(), s.getY(), s.getYaw())))
        self.validator = _Validator(si, self)  # keep a reference: OMPL only holds a raw pointer
        si.setMotionValidator(self.validator)
        self.objective = _Objective(si, self)
        self.ss.setOptimizationObjective(self.objective)
        self.space = space
        ou.setLogLevel(ou.LOG_ERROR)

    # Footprint check at one pose
    def pose_free(self, x, y, yaw):
        self.checks += 1
        cx, cy, a = self.foot.place(x, y, yaw)
        return self.grid.footprint_free(cx, cy, a, self.foot.length, self.foot.width, self.cfg.margin)

    # Turning in place from a0 by `turn` rad: every arc_step of the far corner
    def turn_free(self, x, y, a0, turn):
        reach = self.foot.reach + self.cfg.margin
        if self.grid.clearance_at(x, y) > reach + self.grid.frame.res * 1.5:    # the whole circle is clear
            return True
        n = max(1, int(math.ceil(abs(turn) * reach / self.cfg.arc_step)))
        return all(self.pose_free(x, y, a0 + turn * i / n) for i in range(1, n + 1))

    # Driving straight with a fixed heading: the swept area of a rectangle moved
    # along one of its own axes is a longer rectangle, so one check does it
    def drive_free(self, x0, y0, heading, length):
        if length == 0:
            return True
        f = self.foot
        rel = wrap(f.dyaw)
        aligned = min(abs(rel), abs(abs(rel) - math.pi)) < 1e-6, abs(abs(rel) - math.pi / 2) < 1e-6
        if aligned[0] or aligned[1]:
            cx, cy, a = f.place(x0, y0, heading)
            mx, my = math.cos(heading) * length / 2, math.sin(heading) * length / 2
            long_side, short_side = (f.length, f.width) if aligned[0] else (f.width, f.length)
            self.checks += 1
            return self.grid.footprint_free(cx + mx, cy + my, heading, long_side + abs(length), short_side, self.cfg.margin)
        step = min(f.length, f.width) / 2   # else sample it (still exact: steps are shorter than the rectangle)
        n = max(1, int(math.ceil(abs(length) / step)))
        c, s = math.cos(heading), math.sin(heading)
        return all(self.pose_free(x0 + c * length * i / n, y0 + s * length * i / n, heading) for i in range(n + 1))

    # The whole turn-drive-turn move between two poses
    def move_free(self, p0, p1):
        heading, length, turn0, turn1 = straight(*p0, *p1)
        return (self.turn_free(p0[0], p0[1], p0[2], turn0) and self.drive_free(p0[0], p0[1], heading, length)
                and self.turn_free(p1[0], p1[1], heading, turn1))

    def move_cost(self, p0, p1):
        _, length, turn0, turn1 = straight(*p0, *p1)
        return abs(length) + self.cfg.turn_cost * (abs(turn0) + abs(turn1))

    def path_cost(self, poses):
        return sum(self.move_cost(a, b) for a, b in zip(poses, poses[1:]))

    def plan(self, start, goals, time=None):
        """start (x, y, yaw); goals: list of (x, y, yaw), any of them will do.
        Returns the list of poses (start ... goal) or None."""
        start = (start[0], start[1], wrap(start[2]))     # OMPL's SE2 wants yaw in [-pi, pi)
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
        self.goals = goals
        self.objective.setCostToGoHeuristic(ob.CostToGoHeuristic(self.objective.cost_to_go))
        algo = getattr(og, self.cfg.algorithm)(self.ss.getSpaceInformation())
        if hasattr(algo, "setRange"):
            algo.setRange(self.cfg.range)
        self.ss.setPlanner(algo)
        solved = self.ss.solve(time or self.cfg.time)
        if not solved or not self.ss.haveExactSolutionPath():
            return None
        path = self.ss.getSolutionPath()
        poses = [(st.getX(), st.getY(), st.getYaw()) for st in path.getStates()]
        return self.shortcut(self.refine(self.shortcut(poses)))

    # RRT* picks the way round the obstacles, but in a couple of seconds its corners
    # are still a bit off. Nudge each middle corner (and its heading) while the cost
    # drops, in steps from REFINE[0] down to REFINE[-1] m
    REFINE = (0.4, 0.2, 0.1, 0.05, 0.02)

    def refine(self, poses):
        poses = list(poses)
        moves = [(math.cos(k * math.pi / 4), math.sin(k * math.pi / 4)) for k in range(8)]
        for step in self.REFINE:
            better = True
            while better:
                better = False
                for k in range(1, len(poses) - 1):
                    here = self.path_cost(poses[k - 1:k + 2])
                    x, y, _ = poses[k]
                    for mx, my in moves + [(0, 0)]:
                        nx, ny = x + mx * step, y + my * step
                        for yaw in (straight(*poses[k - 1], nx, ny, 0)[0], poses[k][2]):    # arrive without a final turn, or keep it
                            cand = (nx, ny, yaw)
                            cost = self.move_cost(poses[k - 1], cand) + self.move_cost(cand, poses[k + 1])
                            if cost < here - 1e-4 and self.move_free(poses[k - 1], cand) and self.move_free(cand, poses[k + 1]):
                                poses[k], here, better = cand, cost, True
        return poses

    # Drop every pose we can skip, and give the ones in the middle the heading they
    # already have when they arrive (so the turn happens once, at departure)
    def shortcut(self, poses):
        poses = list(poses)
        changed = True
        while changed:
            changed = False
            for i in range(len(poses) - 2):
                for j in range(len(poses) - 1, i + 1, -1):
                    if self.move_free(poses[i], poses[j]) and \
                            self.move_cost(poses[i], poses[j]) <= self.path_cost(poses[i:j + 1]) + 1e-9:
                        poses = poses[:i + 1] + poses[j:]
                        changed = True
                        break
                if changed:
                    break
        out = [poses[0]]
        for k in range(1, len(poses) - 1):
            heading, _, _, _ = straight(*out[-1], *poses[k])
            candidate = (poses[k][0], poses[k][1], heading)
            if self.move_free(out[-1], candidate) and self.move_free(candidate, poses[k + 1]):
                out.append(candidate)
            else:
                out.append(poses[k])
        out.append(poses[-1])
        return out


class _Validator(ob.MotionValidator):
    def __init__(self, si, planner):
        super().__init__(si)
        self.planner = planner

    def checkMotion(self, s1, s2, *last_valid):
        return self.planner.move_free((s1.getX(), s1.getY(), s1.getYaw()), (s2.getX(), s2.getY(), s2.getYaw()))


class _Objective(ob.OptimizationObjective):
    def __init__(self, si, planner):
        super().__init__(si)
        self.planner = planner

    def stateCost(self, s):
        return ob.Cost(0.0)

    def motionCost(self, s1, s2):
        return ob.Cost(self.planner.move_cost((s1.getX(), s1.getY(), s1.getYaw()), (s2.getX(), s2.getY(), s2.getYaw())))

    # Straight line to the nearest goal: never more than the real cost
    def cost_to_go(self, s, goal):
        return ob.Cost(min(math.hypot(g[0] - s.getX(), g[1] - s.getY()) for g in self.planner.goals))

    # Never more than the real cost (no move is shorter than the straight line),
    # so informed planners can use it to drop samples that cannot help
    def motionCostHeuristic(self, s1, s2):
        return ob.Cost(math.hypot(s2.getX() - s1.getX(), s2.getY() - s1.getY()))


# A path as commands for the controller: ("turn", target yaw) / ("drive", x, y, +1 | -1)
def commands(poses):
    out = []
    for p0, p1 in zip(poses, poses[1:]):
        heading, length, turn0, turn1 = straight(*p0, *p1)
        if abs(turn0) > 1e-3:
            out.append(("turn", heading))
        if abs(length) > 1e-3:
            out.append(("drive", p1[0], p1[1], 1 if length > 0 else -1))
        if abs(turn1) > 1e-3:
            out.append(("turn", p1[2]))
    return out
