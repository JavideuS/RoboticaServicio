# Phase 3: follows a Reeds-Shepp path with the Ackermann robot, one gear at a time.
#
# Ported from p3's controller (the autoparking car), which takes the speed
# regulation and the cutting of the path at gear changes from Nav2's Regulated
# Pure Pursuit (nav2_regulated_pure_pursuit_controller):
#   Copyright (c) 2020 Shrijit Singh
#   Copyright (c) 2020 Samsung Research America
#   Licensed under the Apache License, Version 2.0
#   (http://www.apache.org/licenses/LICENSE-2.0)
# Steering is the rear wheel feedback law (Samson; see Paden et al. 2016, "A Survey
# of Motion Planning and Control Techniques for Self-driving Urban Vehicles").
#
# - the path is cut where the gear changes: each piece is followed to its end,
#   the robot waits until it has stopped, then the next piece starts
# - before every piece the wheels are set standing: to full lock on its side if it
#   starts on a tight arc (gz AckermannSteering steers to full lock on the side of
#   w even with v = 0), else straight (w = 0). Without it the first 20-40 cm of a
#   straight piece after an arc were still an arc (the steering takes ~2 s
#   backwards), and leaving a rack backwards a wheel caught a leg and dragged the
#   rack up to 17 cm.
# - steering, on the rear axle and in the direction of travel (so backwards is
#   the same law): the path's own curvature read a little ahead (the steering
#   takes 0.4-0.9 s forwards, ~2 s backwards to get there), plus a correction of
#   the sideways and heading errors, critically damped over ~1.5 m of travel
# - the last metre of a piece is measured along its final direction, so it stops
#   on the spot (overshoot counts as negative)
# - speed: the gear's top speed, lowered to stop at the end of the piece
#   (v^2 = 2 a d) and near a change of steering side, and every change ramped
#   (the rack slides on the platform otherwise)
# - precise approach: the last APPROACH m of a path (the straight way in under a
#   rack, the drop slot) are driven at approach_speed with stiffer corrections.
#   At 0.5 m/s the steering lag is ~25 cm of travel and the soft gains settle
#   over ~1.5 m: the robot reached the rack 7 cm to the side (the legs leave ~11).
#   Slow, the lag is a few cm, so the errors can be corrected over ~0.6 m.
#
# Changed from p3: no speed / curvature calibration (this robot drives 97-99 % of
# the commanded speed and the commanded curvature up to full lock), no bumper
# check (no sensors), faster steering, and the ramp.

import math
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class AckermannFollow:
    speed: float = 0.5  # m/s, forwards
    reverse_speed: float = 0.3  # m/s, backwards
    turn_speed: float = 0.2     # m/s, near a change of steering side
    turn_ahead: float = 0.8     # m, how far ahead such a change slows us
    min_speed: float = 0.06     # m/s, while still away from the end
    preview: tuple = (0.6, 1.5)     # s, steering lag forwards / backwards: path curvature read speed x this ahead
    k_heading: float = 1.3  # 1/m per rad of heading error, at speed
    k_heading_slow: float = 3.2     # and at approach_speed (in between: linear in speed); k_side = (k_heading / 2)^2, critically damped
    approach: float = 2.0   # m before the end of a path driven slowly
    approach_speed: float = 0.2     # m/s
    arrive: float = 0.01    # m, this close to the end of a piece counts as there
    stopped: float = 0.02   # m/s, below this we have stopped
    steer_settle: float = 1.5   # s turning the wheels standing before a piece on a tight arc
    straighten: float = 1.0     # s centring them before a piece that starts straight
    tight: float = 0.5  # pieces starting above this part of full lock are begun with the wheels turned
    window: int = 40    # path poses searched ahead for the closest one (0.05 m each)


FOLLOW = AckermannFollow()


def wrap(angle):
    return (angle + math.pi) % (2 * math.pi) - math.pi


class AckermannFollower:
    def __init__(self, robot, settings=FOLLOW):
        self.robot, self.cfg = robot, settings
        self.v = 0.0    # last speed sent (ramped)
        self.k = 0.0    # last curvature asked
        self.loaded = False
        self.pieces = []
        self.state = "done"

    @property
    def w(self):
        return self.k * self.v

    @property
    def done(self):
        return self.state == "done"

    # poses (x, y, yaw) of the rear axle and the gear (+-1) of each
    def start(self, poses, gears):
        self.pieces = cut(poses, gears)
        self.piece = 0
        self.state = "stop" if self.pieces else "done"
        self.since = None
        if self.pieces:
            self.prepare()

    def prepare(self):
        poses, gear = self.pieces[self.piece]
        self.gear = gear
        self.poses = np.array(poses)
        steps = np.hypot(*np.diff(self.poses[:, :2], axis=0).T)
        self.s = np.r_[0.0, np.cumsum(steps)]
        dyaw = np.array([wrap(b - a) for a, b in zip(self.poses[:-1, 2], self.poses[1:, 2])])
        # curvature as w / v: the yaw change per metre driven in this gear
        k = np.where(steps > 1e-6, dyaw / np.maximum(steps, 1e-6), 0.0) * gear
        self.curvatures = np.r_[k, k[-1:]]
        self.sides = np.sign(np.where(np.abs(self.curvatures) > 0.1, self.curvatures, 0.0))
        h = self.poses[-1, 2]
        self.end_dir = gear * np.array([math.cos(h), math.sin(h)])
        self.index = 0
        k0 = self.curvatures[min(2, len(self.curvatures) - 1)]
        self.first_side = math.copysign(1.0, k0) if abs(k0) > self.cfg.tight * self.robot.k_max else 0.0

    def ramp(self, v, dt):
        accel = self.robot.accel_loaded if self.loaded else self.robot.accel
        self.v += max(-accel * dt, min(accel * dt, v - self.v))
        return self.v

    # Rear axle pose, sim time and dt -> (v, w) to send
    def step(self, pose, now, dt):
        c = self.cfg
        if self.state == "done":
            self.ramp(0.0, dt)
            return self.v, self.k * self.v
        if self.state == "stop":
            if abs(self.ramp(0.0, dt)) > 1e-3:
                return self.v, self.k * self.v
            self.state, self.since = "steer", now
        if self.state == "steer":
            if now - self.since < (c.steer_settle if self.first_side else c.straighten):
                self.k = self.first_side * self.robot.k_max
                return 0.0, 0.01 * self.first_side     # standing: any w steers to full lock that side, 0 straight
            self.state = "drive"

        x, y, h = pose
        p = np.array([x, y])
        end = min(len(self.poses), self.index + c.window)
        self.index += int(np.argmin(np.hypot(*(self.poses[self.index:end, :2] - p).T)))
        to_end = self.s[-1] - self.s[self.index]
        if to_end < 1.0:    # last metre: along the final direction, overshoot is negative
            to_end = float((self.poses[-1, :2] - p) @ self.end_dir)
        if to_end < c.arrive:
            if self.piece == len(self.pieces) - 1:
                self.state = "done"
            else:
                self.piece += 1
                self.prepare()
                self.state = "stop"
            self.ramp(0.0, dt)
            return self.v, self.k * self.v

        # Steering in the direction of travel: curvature k turns the travel direction by gear * k per metre
        top = c.speed if self.gear > 0 else c.reverse_speed
        px, py, ph = self.poses[self.index]
        travel = ph if self.gear > 0 else ph + math.pi
        ex, ey = p - (px, py)
        side_error = -math.sin(travel) * ex + math.cos(travel) * ey     # + left of the path, looking where we go
        heading_error = math.sin(h - ph)
        speed = abs(self.v)
        mix = min(1.0, max(0.0, (speed - c.approach_speed) / (top - c.approach_speed))) if top > c.approach_speed else 0.0
        k_heading = c.k_heading_slow + (c.k_heading - c.k_heading_slow) * mix
        k_side = (k_heading / 2) ** 2
        lag = c.preview[0] if self.gear > 0 else c.preview[1]
        ahead = int(np.searchsorted(self.s, self.s[self.index] + lag * abs(self.v)))
        ahead_k = self.curvatures[min(ahead, len(self.curvatures) - 1)]
        bend = self.gear * ahead_k - k_side * side_error - k_heading * heading_error
        cap = 1.2 * self.robot.k_max    # past full lock only keeps it finite: the plugin clamps
        self.k = max(-cap, min(cap, self.gear * bend))

        # Speed: stop at the end of the piece, slow where the steering changes side
        accel = self.robot.accel_loaded if self.loaded else self.robot.accel
        v = min(top, max(c.min_speed, math.sqrt(2 * 0.8 * accel * max(to_end, 0.0))))
        near = self.sides[self.index:int(np.searchsorted(self.s, self.s[self.index] + c.turn_ahead)) + 1]
        if len(set(near[near != 0])) > 1:
            v = min(v, c.turn_speed)
        if self.piece == len(self.pieces) - 1 and to_end < c.approach:
            v = min(v, c.approach_speed)
        self.ramp(self.gear * v, dt)
        return self.v, self.k * self.v


# Cut a path where the gear changes: list of (poses, gear), each piece including
# the pose where the gear changes as its end and the next one's start
def cut(poses, gears):
    out, start = [], 0
    for i in range(1, len(poses)):
        if gears[i] != gears[start]:
            out.append((poses[start:i + 1], gears[start]))
            start = i
    out.append((poses[start:], gears[start]))
    return [(p, g) for p, g in out if len(p) > 1 and math.hypot(p[-1][0] - p[0][0], p[-1][1] - p[0][1]) > 0.005]
