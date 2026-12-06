# 1. localize: wander with the laser only (no pose needed) while the particle
#    filter (mcl.py) runs, until its best cluster is tight for a few updates
# 2. clean: plan p1's BSA coverage from the estimated pose and follow it with
#    p1's follower, driving on the estimate (filter + odometry since the last
#    filter update, so it is fresh every tick)
# 3. if the estimate spreads out again (lost), or the filter resets its
#    population because the scan stopped fitting the map (kidnapped, or
#    locked on the wrong place), go back to wandering; once localized again,
#    continue with the same waypoint
#
# Only noisy odometry and the laser are used. The GUI shows our estimate (green
# arrow) and the particles; the red arrow is the ground truth drawn by the
# exercise. The cleaned percentage is printed: the robot body swept along the
# estimated path, over the free floor. The part driven while not localized is
# added once we are, by placing its odometry with the new estimate.

import math
import random
from dataclasses import dataclass
import numpy as np
import cv2
import WebGUI
import HAL
import Frequency
import rclpy
from house import CFG, ROBOT
import house_map
from sensors import Sensors
from mcl import MCL, LikelihoodField
from follower import Follower
from bsa_planner import MapFrame, plan, simplify

RATE = 20  # Hz


# Settings
@dataclass(frozen=True)
class Wander:  # driving around with the laser only
    v: float = 0.3  # m/s
    w: float = 1.0  # rad/s when turning away
    stop: float = 0.25  # m, something closer than this ahead of the body -> turn
    side: float = 0.10  # m, steer away from things this close to the side of the body
    w_side: float = 0.6  # rad/s
    extra_turn: tuple = (
        0.3,
        1.2,
    )  # s, keep turning this long after the way is clear (random), so it doesn't ping-pong


@dataclass(frozen=True)
class Localized:  # when to trust the estimate (measured in the sim, tools/run_code.sh)
    # 15 sim runs: at 0.25 the median wait was 38 s and 3 runs never got there
    # (right estimate at std ~0.3); at 0.35 29 s, all got there, none wrong.
    # A wrong one would still be caught by the filter's reset (mcl.check_lost).
    std_ok: float = 0.35  # m, best cluster tighter than this = localized
    weight_ok: float = 0.6  # and carrying at least this much of the weight
    hold: int = 3  # filter updates in a row
    std_lost: float = 0.8  # m, best cluster wider than this = lost
    hold_lost: int = 5


@dataclass(frozen=True)
class Gui:
    particle_opacity: float = (
        0.3  # the GUI draws each particle as a blue dot with this opacity
    )
    max_particles: int = 1000  # draw at most this many (a random subset)
    position_every: int = 4  # ticks between estimate updates on the map
    report_s: float = 10.0  # s between cleaned % prints


WANDER = Wander()
LOCALIZED = Localized()
GUI = Gui()


# Wandering
class Wanderer:
    # Forward until something is in front of the body, then turn in place
    # towards the side with more room until clear (plus a random bit).
    def __init__(self):
        self.turn = 0.0  # rad/s while turning, 0 when driving
        self.extra = 0  # ticks of turning left after it is clear

    def step(self, ranges, angles):
        ok = np.isfinite(ranges)
        r, a = ranges[ok], angles[ok]
        px = ROBOT.laser_x + r * np.cos(a)  # obstacle points in the robot frame
        py = r * np.sin(a)
        ahead = (
            (px > 0)
            & (px < ROBOT.radius + WANDER.stop)
            & (np.abs(py) < ROBOT.radius + 0.05)
        )
        blocked = bool(ahead.any())

        if self.turn:
            if blocked:
                return 0.0, self.turn
            if self.extra > 0:
                self.extra -= 1
                return 0.0, self.turn
            self.turn = 0.0
        if blocked:
            room_left = np.minimum(r[a > 0], 3.0).sum()
            room_right = np.minimum(r[a < 0], 3.0).sum()
            self.turn = WANDER.w if room_left > room_right else -WANDER.w
            self.extra = int(random.uniform(*WANDER.extra_turn) * RATE)
            return 0.0, self.turn

        # drive, nudging away from things brushing the sides
        near = (px > -0.05) & (px < 0.4) & (np.abs(py) < ROBOT.radius + WANDER.side)
        w = 0.0
        if near.any():
            w = (
                -WANDER.w_side
                if py[near][np.argmin(np.abs(py[near]))] > 0
                else WANDER.w_side
            )
        return WANDER.v, w


# Localization state
class Tracker:
    # counts filter updates in a row that look localized / lost
    def __init__(self):
        self.good = 0
        self.bad = 0

    def update(self, mcl):
        weight, std = mcl.spread()
        self.good = (
            self.good + 1
            if (std < LOCALIZED.std_ok and weight > LOCALIZED.weight_ok)
            else 0
        )
        self.bad = self.bad + 1 if std > LOCALIZED.std_lost else 0
        return weight, std

    @property
    def localized(self):
        return self.good >= LOCALIZED.hold

    @property
    def lost(self):
        return self.bad >= LOCALIZED.hold_lost


# Cleaned area
class Coverage:
    # Paints the robot body along the estimated path, like p1's gray trail.
    # While not localized, odometry poses are kept; once localized they are
    # placed with the estimate (odometry is good over that short stretch).
    def __init__(self, free, frame):
        self.free = free
        self.frame = frame
        self.swept = np.zeros_like(free, np.uint8)
        self.width = max(1, int(round(frame.m2px(ROBOT.diameter))))
        self.last = None  # last painted pixel
        self.pending = []  # odometry (x, y) driven while not localized

    def percent(self):
        return 100.0 * (self.swept.astype(bool) & self.free).sum() / self.free.sum()

    def paint(self, x, y):
        r, c = self.frame.to_px(x, y)
        px = (int(round(c)), int(round(r)))
        if (
            self.last is None
            or abs(px[0] - self.last[0]) + abs(px[1] - self.last[1]) >= 2
        ):
            cv2.line(self.swept, self.last or px, px, 1, self.width)
            self.last = px

    def keep_odom(self, odom):
        if (
            not self.pending
            or math.hypot(odom[0] - self.pending[-1][0], odom[1] - self.pending[-1][1])
            > 0.02
        ):
            self.pending.append(odom[:2])

    def place_pending(self, odom, pose):
        # odom frame -> map frame: the same shift + turn that takes odom (now) to pose (now)
        turn = pose[2] - odom[2]
        c, s = math.cos(turn), math.sin(turn)
        self.last = None
        for ox, oy in self.pending:
            dx, dy = ox - odom[0], oy - odom[1]
            self.paint(pose[0] + c * dx - s * dy, pose[1] + s * dx + c * dy)
        self.pending = []
        self.last = None


def stop():
    HAL.setV(0)
    HAL.setW(0)


# Main
if not rclpy.ok():
    rclpy.init()
sensors = Sensors()
while sensors.pose() is None or sensors.scan is None:
    Frequency.tick(RATE)

img = house_map.load()  # not WebGUI.getMap: the container's map is an older one
frame = MapFrame(CFG)
mcl = MCL(LikelihoodField(img, frame, CFG["free_thresh"]), ROBOT.laser_x)
coverage = Coverage(img > CFG["free_thresh"], frame)
tracker = Tracker()
wanderer = Wanderer()
follower = None
state = "localize"
last_scan = None
tick = 0
print(f"localizing with {len(mcl.p)} particles")

while True:
    Frequency.tick(RATE)
    tick += 1
    odom = sensors.pose()
    scan = sensors.laser()

    # Filter: once per new scan (it skips itself until we moved enough)
    if sensors.scan is not last_scan:
        last_scan = sensors.scan
        if mcl.update(odom, *scan):
            weight, std = tracker.update(mcl)
            if mcl.reset_why:
                print(f"RESET, particles all over the map again: {mcl.reset_why}")
                tracker.good = tracker.bad = 0
                if state == "clean":
                    state = "localize"
                    print("wandering until localized again")
            WebGUI.showParticles(mcl.particles(GUI.particle_opacity, GUI.max_particles))
            if mcl.updates % 10 == 0:
                print(
                    f"update {mcl.updates}: best cluster {weight:.2f} of the weight, std {std:.2f} m, "
                    f"{len(mcl.clusters)} clusters, {len(mcl.p)} particles, {mcl.injected} random, "
                    f"scan fits {100 * mcl.match:.0f}%"
                )
    x, y, yaw = mcl.pose_now(odom)
    if tick % GUI.position_every == 0:
        WebGUI.showPosition(x, y, yaw)

    # Cleaned area: on the estimate once localized, kept as odometry before
    if state == "localize":
        coverage.keep_odom(odom)
    elif state == "clean":
        coverage.paint(x, y)
    if state == "clean" and tick % int(GUI.report_s * RATE) == 0:
        print(f"cleaned {coverage.percent():.1f}%")

    # Driving
    if state == "localize":
        if tracker.localized:
            stop()
            print(
                f"localized at ({x:.2f}, {y:.2f}, {math.degrees(yaw):.0f} deg) after {mcl.updates} updates"
            )
            coverage.place_pending(odom, (x, y, yaw))
            if follower is None:
                res = plan(img, CFG, (x, y))
                waypoints = simplify(res["waypoints"])
                print(
                    f"plan: {len(waypoints)} waypoints, ~{100 * res['coverage']:.0f}% coverage"
                )
                follower = Follower(waypoints, (x, y), RATE)
            else:
                follower.resume((x, y))
            state = "clean"
            continue
        v, w = wanderer.step(*scan[:2])
    elif state == "clean":
        if tracker.lost:
            print("lost, wandering until localized again")
            tracker.good = 0
            state = "localize"
            continue
        if follower.done:
            stop()
            print(
                f"done, {follower.skipped} waypoints skipped, cleaned {coverage.percent():.1f}%"
            )
            state = "done"
            continue
        v, w = follower.step(x, y, yaw, sensors.front())
    else:
        v, w = 0.0, 0.0
    HAL.setV(v)
    HAL.setW(w)
