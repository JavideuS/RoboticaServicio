# Follows the planner's commands one at a time (planner.commands):
#   ("turn", yaw)           turn in place to that heading
#   ("drive", x, y, +-1)    straight to (x, y), forwards (+1) or backwards (-1)
#
# - turn: w proportional to the heading error, capped so it can still stop in
#   time (w^2 = 2 alpha err) and at w_max
# - drive: along the line from where the segment starts to its end. Speed caps:
#   v_max, stopping in time (v^2 = 2 a d) and slower while the heading is off.
#   Steering w = k_heading * heading error - k_side * sideways error (left of the
#   line positive), the same law backwards since w turns the direction of travel
#   the same way. Linear in the errors: the sideways error behaves like
#   e'' + k_heading e' + v k_side e = 0, damped at our speeds.
# - every command goes through a ramp (accel, alpha): the rack slides on the
#   platform if v or w jump, so the robot's loaded limits are passed in
#
# Odom is ground truth and the commands are followed exactly, so no
# feedforward or speed calibration is needed here (unlike the p3 car).

import math
from dataclasses import dataclass

def wrap(angle):
    return (angle + math.pi) % (2 * math.pi) - math.pi


@dataclass(frozen=True)
class FollowSettings:
    k_turn: float = 2.5     # rad/s per rad, turning in place
    k_heading: float = 2.0  # rad/s per rad, while driving
    k_side: float = 2.0     # rad/s per m off the line
    turn_done: float = math.radians(0.5)    # heading error that ends a turn
    arrive: float = 0.01    # m left along the segment that ends a drive
    stopped: float = 0.02   # m/s and rad/s: below this we have stopped
    slow_heading: float = math.radians(20)  # heading error where driving stops (cos ramp to it)


FOLLOW = FollowSettings()


class Follower:
    def __init__(self, robot, settings=FOLLOW):
        self.robot, self.cfg = robot, settings
        self.v = self.w = 0.0   # last command sent
        self.loaded = False
        self.commands = []
        self.origin = None  # (x, y) where the current drive started

    def start(self, commands, pose):
        self.commands = list(commands)
        self.origin = pose[:2]

    @property
    def done(self):
        return not self.commands

    def limits(self):
        r = self.robot
        return (r.accel_loaded, r.alpha_loaded) if self.loaded else (r.accel, r.alpha)

    # Ramp toward (v, w) by at most accel * dt and alpha * dt
    def ramp(self, v, w, dt):
        accel, alpha = self.limits()
        self.v += max(-accel * dt, min(accel * dt, v - self.v))
        self.w += max(-alpha * dt, min(alpha * dt, w - self.w))
        return self.v, self.w

    # One control step: pose (x, y, yaw), dt in s -> (v, w) to send
    def step(self, pose, dt):
        if not self.commands:
            return self.ramp(0.0, 0.0, dt)
        x, y, yaw = pose
        accel, alpha = self.limits()
        r, c = self.robot, self.cfg
        cmd = self.commands[0]
        if cmd[0] == "turn":
            err = wrap(cmd[1] - yaw)
            if abs(err) < c.turn_done and abs(self.w) < c.stopped:
                return self.next(pose, dt)
            w = c.k_turn * err
            cap = min(r.w_max, math.sqrt(2 * alpha * 0.8 * abs(err)))   # 0.8: stop a bit before the ramp has to
            return self.ramp(0.0, max(-cap, min(cap, w)), dt)
        _, gx, gy, direction = cmd
        ox, oy = self.origin
        length = math.hypot(gx - ox, gy - oy)
        ux, uy = ((gx - ox) / length, (gy - oy) / length) if length > 1e-6 else (math.cos(yaw), math.sin(yaw))
        left = (gx - x) * ux + (gy - y) * uy    # along the line, still to go
        side = -(x - ox) * uy + (y - oy) * ux   # off the line, left positive
        heading = math.atan2(uy, ux) + (math.pi if direction < 0 else 0.0)
        err = wrap(heading - yaw)
        if left < c.arrive:
            if abs(self.v) < c.stopped:
                return self.next(pose, dt)
            return self.ramp(0.0, 0.0, dt)
        speed = min(r.v_max, math.sqrt(2 * accel * 0.8 * left)) * max(0.0, math.cos(min(abs(err) / c.slow_heading, 1) * math.pi / 2))
        w = c.k_heading * err - c.k_side * side
        w = max(-r.w_max, min(r.w_max, w))
        return self.ramp(direction * speed, w, dt)

    def next(self, pose, dt):
        cmd = self.commands.pop(0)
        if cmd[0] == "drive":
            self.origin = cmd[1:3]  # the next drive starts from where this one should have ended
        else:
            self.origin = self.origin or pose[:2]
        return self.step(pose, dt) if self.commands else self.ramp(0.0, 0.0, dt)
