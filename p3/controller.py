# Follows the planner's path, one gear at a time.
#
# Speed regulation and the cutting of the path at gear changes are taken from
# Nav2's Regulated Pure Pursuit (nav2_regulated_pure_pursuit_controller):
#   Copyright (c) 2020 Shrijit Singh
#   Copyright (c) 2020 Samsung Research America
#   Licensed under the Apache License, Version 2.0
#   (http://www.apache.org/licenses/LICENSE-2.0)
# Rewritten here in a smaller form for this car. Steering is not pure pursuit:
# with this car's slow steering, pure pursuit at a short lookahead swung from
# lock to lock and drove up to 1.1 m off the path (tested 2026-10-23). It uses
# the rear wheel feedback law instead (Samson; see Paden et al. 2016, "A Survey
# of Motion Planning and Control Techniques for Self-driving Urban Vehicles").
#
# - the path is cut where the gear changes (Nav2 does the same at cusps): each
#   piece is followed to its end, the car waits until it has stopped, then the
#   next piece starts
# - the steering is slow (about 3 s lock to lock) but works while stopped, so
#   before every piece the wheels are turned, standing, to the side the piece
#   starts with: otherwise the first metre or two of every arc is lost
# - steering, on the rear axle and in the direction of travel (so backwards is
#   the same law): the path's own curvature, read about 1 s ahead because that
#   is how late the wheels get there, plus a correction of the sideways and
#   heading errors. The correction is linear and critically damped over ~4 m
#   of travel, much longer than the steering lag, so it does not swing.
# - past the end of a piece the path continues straight, so the car still
#   arrives aligned
# - speed: the gear's top speed, lowered to stop at the end of the piece
#   (v^2 = 2 a d), before the steering changes side (it lags about 1 s, so
#   slower means fewer metres off the path) and when something gets close to
#   the bumper we drive towards. The planner already keeps 0.25 m from what
#   it knows, so the bumper check only stops for what it did not know.
# - everything goes out through Kinematics.command (the 0.64 speed and 1.15
#   curvature factors). Curvature is not clamped to full lock: asking for more
#   is how the plugin gets there, it clamps itself.

import math
from dataclasses import dataclass
import numpy as np
from car import CAR
from planner import lock, to_axle


@dataclass(frozen=True)
class FollowSettings:
    speed: float = 0.8  # m/s, real, forwards
    reverse_speed: float = 0.5  # m/s, backwards
    turn_speed: float = 0.3     # m/s, near a change of steering side
    turn_ahead: float = 1.5     # m, how far ahead such a change slows us
    min_speed: float = 0.15     # m/s, while still away from the end
    decel: float = 0.4  # m/s^2, to stop at the end of a piece
    preview_time: float = 1.0   # s, steering lag: path curvature read speed x this ahead
    k_heading: float = 0.5  # 1/m per rad of heading error
    k_side: float = 0.0625  # 1/m per m sideways: (k_heading / 2)^2, critically damped
    arrive: float = 0.05    # m, this close to the end of a piece counts as there
    stopped: float = 0.03   # m/s, below this the car has stopped
    straight: float = 0.5   # pieces starting below this part of full lock are begun with the wheels straight
    window: int = 40    # path poses searched ahead for the closest one (0.1 m each)
    bumper_stop: float = 0.1    # m, nothing closer than this to the bumper we drive towards
    bumper_slow: float = 0.8    # m, slow down from here
    side: float = 0.15  # m, the bumper box is the car's width plus this on each side


FOLLOW = FollowSettings()
CURVATURE_CAP = 0.2     # 1/m, well past full lock: the plugin clamps, this only keeps it finite


class Follower:
    def __init__(self, path):
        self.path = path
        self.pieces = path.pieces()
        self.piece = 0
        self.index = 0  # closest pose, inside the current piece
        self.state = "stop"     # stop (waiting to stand still), steer (turning the wheels, standing), drive, done
        self.since = None   # s, sim time the wheels started turning
        self.blocked = False
        self.distance = 0.0     # m left in the current piece
        self.prepare()

    # Poses of the current piece, their arc length and the direction it is driven in
    def prepare(self):
        gear, first, last = self.pieces[self.piece]
        self.gear = gear
        self.poses = np.array(self.path.poses[first:last + 1])
        self.curvatures = np.array(self.path.curvatures[first:last + 1])
        self.sides = np.sign(self.curvatures)
        steps = np.hypot(*np.diff(self.poses[:, :2], axis=0).T)
        self.s = np.r_[0.0, np.cumsum(steps)]
        h = self.poses[-1, 2]
        self.end_dir = gear * np.array([math.cos(h), math.sin(h)])     # travel direction at the end
        self.index = 0
        k = self.path.curvatures[first + 1]
        self.first_side = math.copysign(1.0, k) if abs(k) > FOLLOW.straight * lock(gear, 1 if k > 0 else -1) else 0.0

    # Odom pose in the row frame, measured speed (m/s), obstacles (N, 2) in the
    # car frame and sim time (s) -> (v m/s, curvature 1/m), real, for
    # Kinematics.command (with v = 0 the curvature only gives the side to steer to)
    def update(self, pose, speed, obstacles, now):
        if self.state == "done":
            return 0.0, 0.0
        if self.state == "stop":
            if abs(speed) > FOLLOW.stopped:
                return 0.0, self.first_side
            self.state, self.since = "steer", now
        if self.state == "steer":
            if now - self.since < CAR.kinematics.steer_settle:
                return 0.0, self.first_side
            self.state = "drive"

        x, y, h = to_axle(pose)
        p = np.array([x, y])

        # Progress: closest pose a little ahead of the last one, never backwards
        end = min(len(self.poses), self.index + FOLLOW.window)
        self.index += int(np.argmin(np.hypot(*(self.poses[self.index:end, :2] - p).T)))
        to_end = self.s[-1] - self.s[self.index]
        if to_end < 1.0:    # last metre: measured along the final direction, overshoot is negative
            to_end = float((self.poses[-1, :2] - p) @ self.end_dir)
        self.distance = to_end
        if to_end < FOLLOW.arrive:
            if self.piece == len(self.pieces) - 1:
                self.state = "done"
                return 0.0, 0.0
            self.piece += 1
            self.prepare()
            self.state = "stop"
            return 0.0, self.first_side

        # Steering, in the travel direction: a curvature k turns the travel
        # direction by gear * k per metre driven
        top = FOLLOW.speed if self.gear > 0 else FOLLOW.reverse_speed
        px, py, ph = self.poses[self.index]
        travel = ph if self.gear > 0 else ph + math.pi
        ex, ey = p - (px, py)
        side_error = -math.sin(travel) * ex + math.cos(travel) * ey     # + left of the path, looking where we go
        heading_error = math.sin(h - ph)
        preview = int(np.searchsorted(self.s, self.s[self.index] + FOLLOW.preview_time * abs(speed)))
        ahead_k = self.curvatures[preview] if preview < len(self.s) else 0.0
        bend = self.gear * ahead_k - FOLLOW.k_side * side_error - FOLLOW.k_heading * heading_error
        curvature = max(-CURVATURE_CAP, min(CURVATURE_CAP, self.gear * bend))

        # Speed: approach the end of the piece, and keep off what is in front of the bumper
        v = min(top, max(FOLLOW.min_speed, math.sqrt(2 * FOLLOW.decel * to_end)))
        ahead = self.sides[self.index:int(np.searchsorted(self.s, self.s[self.index] + FOLLOW.turn_ahead)) + 1]
        if len(set(ahead[ahead != 0])) > 1:
            v = min(v, FOLLOW.turn_speed)
        gap = self.clearance(obstacles)
        self.blocked = gap < FOLLOW.bumper_stop
        if self.blocked:
            return 0.0, curvature
        if gap < FOLLOW.bumper_slow:
            v = min(v, max(FOLLOW.min_speed, top * (gap - FOLLOW.bumper_stop) / (FOLLOW.bumper_slow - FOLLOW.bumper_stop)))
        return self.gear * v, curvature

    # Distance from the bumper we drive towards to the nearest hit in front of
    # it, within the car's width
    def clearance(self, obstacles):
        if not len(obstacles):
            return math.inf
        body = CAR.body
        side = np.abs(obstacles[:, 1]) < body.half_width + FOLLOW.side
        if self.gear > 0:
            ahead = obstacles[side & (obstacles[:, 0] > body.front), 0] - body.front
        else:
            ahead = -body.rear - obstacles[side & (obstacles[:, 0] < -body.rear), 0]
        return float(ahead.min()) if len(ahead) else math.inf
