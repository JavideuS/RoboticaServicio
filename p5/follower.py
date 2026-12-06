# Path following and safety, from p1 (same robot, same constants). The only
# change: the pose it gets is the particle filter's estimate, not ground truth,
# and resume() picks the path up again after the robot got lost.
#
# Follow the *segment* A->B, not just the point B:
#   along = how far along the segment we are -> reached when near the end
#   cross = how far left/right of the line   -> steer back onto it
# step() is called once per tick with the newest pose and laser reading
# and returns the (v, w) to send. It never touches the robot itself.

import math
from dataclasses import dataclass
from house import ROBOT


# Settings
@dataclass(frozen=True)
class Follow:   # path following
    # After some runs these were the best constants I got
    v_max: float = 0.5  # m/s
    v_min: float = 0.06     # m/s
    w_max: float = 1.5  # rad/s
    w_min: float = 0.15     # rad/s, so the turn doesn't crawl at the end
    k_turn: float = 3.0     # turn-in-place gain
    k_w: float = 2.5    # heading gain while driving
    k_ct: float = 2.0   # how hard to pull back onto the line (rad per m off)
    k_v: float = 2.0    # slow down near the end of the segment (m/s per m left)
    turn_start: float = math.radians(30)    # error above this -> stop and turn in place
    turn_done: float = math.radians(2)  # turning ends below this
    reach_tol: float = 0.02     # m left along the segment
    off_warn: float = 0.05  # m, warn if a waypoint is "reached" this far off the line


@dataclass(frozen=True)
class Safety:   # not crashing, and getting out if we do
    front_min: float = 0.12     # m from the laser, never drive closer than this
    stuck_s: float = 2.0    # s driving without getting closer -> we hit something
    back_s: float = 1.0     # s reversing after that
    back_v: float = 0.15    # m/s


FOLLOW = Follow()
SAFETY = Safety()


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def clamp(v, lim):
    return max(-lim, min(lim, v))


class Follower:
    def __init__(self, waypoints, start, rate):
        self.waypoints = waypoints
        self.rate = rate    # Hz, step() calls per second
        self.i = -1     # waypoint we are driving to
        self.skipped = 0
        self.back_ticks = 0     # > 0 while reversing after a hit
        self.next_segment(start)    # first segment starts at the robot, later ones at planned points

    @property
    def done(self):
        return self.i >= len(self.waypoints)

    def next_segment(self, new_start):
        self.A = new_start
        self.i += 1
        self.turning = True
        self.best = float("inf")    # closest we got to the end of this segment
        self.stuck_ticks = 0    # ticks driving since `best` last improved

    def resume(self, here):
        # after being lost: same waypoint, but the segment starts where we are now
        self.A = here
        self.turning = True
        self.best = float("inf")
        self.stuck_ticks = 0
        self.back_ticks = 0

    def skip(self, why, here):
        # give up on this waypoint; the next segment starts from where we are
        print(f"waypoint {self.i}: {why}, skipping")
        self.skipped += 1
        self.next_segment(here)

    def step(self, x, y, yaw, front):
        if self.back_ticks > 0:     # reversing after a hit
            self.back_ticks -= 1
            if self.back_ticks == 0:
                self.skip("not moving (hit something)", (x, y))
                return 0.0, 0.0
            return -SAFETY.back_v, 0.0  # we came from behind, so that way is free

        while not self.done:
            A, B = self.A, self.waypoints[self.i]
            sx, sy = B[0] - A[0], B[1] - A[1]
            L = math.hypot(sx, sy)
            if L < 1e-3:
                self.next_segment(B)
                continue
            ux, uy = sx / L, sy / L
            dx, dy = x - A[0], y - A[1]
            along = dx * ux + dy * uy
            cross = ux * dy - uy * dx   # > 0: robot is left of the line
            remaining = L - along
            if remaining >= FOLLOW.reach_tol:
                break
            if abs(cross) > FOLLOW.off_warn:
                print(f"waypoint {self.i} reached {abs(cross):.2f} m off the line")
            self.next_segment(B)    # next segment starts at the planned point
        else:
            return 0.0, 0.0     # no waypoints left

        # heading we want: along the segment, bent back toward the line when off it
        target = math.atan2(uy, ux) - math.atan(FOLLOW.k_ct * cross)
        err = wrap(target - yaw)

        if not self.turning and abs(err) > FOLLOW.turn_start:
            self.turning = True
        if self.turning:
            if abs(err) >= FOLLOW.turn_done:
                w = max(FOLLOW.w_min, min(FOLLOW.w_max, FOLLOW.k_turn * abs(err)))
                return 0.0, math.copysign(w, err)
            self.turning = False

        # blocked = the body would touch before the center gets to the waypoint
        # (the laser is ahead of the center, so compare in laser distances)
        if front < min(SAFETY.front_min, remaining + ROBOT.radius - ROBOT.laser_x - 0.02):
            self.skip(f"laser sees something at {front:.2f} m", (x, y))
            return 0.0, 0.0

        # collision check: driving but not getting any closer
        if remaining < self.best - 0.01:
            self.best, self.stuck_ticks = remaining, 0
        self.stuck_ticks += 1
        if self.stuck_ticks > SAFETY.stuck_s * self.rate:
            self.back_ticks = int(SAFETY.back_s * self.rate)
            return -SAFETY.back_v, 0.0

        # slow down for the corner at the end of the segment
        v = max(FOLLOW.v_min, min(FOLLOW.v_max, FOLLOW.k_v * remaining)) * max(0.0, math.cos(err))
        return v, clamp(FOLLOW.k_w * err, FOLLOW.w_max)


