# 1. self (car.py): size, laser mounts and how the car really drives, measured in the sim
# 2. sensors (sensors.py): odometry and the three lasers from ROS, not through HAL
# 3. scan (scanner.py): map of the row while driving past it, parked cars, how
#    they are parked (parallel, perpendicular, angled) and a free spot we fit in
# 4. plan (planner.py): a fixed pattern for parallel spots; otherwise (or if it
#    does not fit) Hybrid A* with Reeds-Shepp shortcuts, after Nav2's Smac
# 5. follow (controller.py): one gear at a time, wheels turned while stopped,
#    rear wheel feedback steering, Nav2 RPP speed regulation
#
# Mission, as states:
#   look    standing still, the street's direction from the parked cars (scanner.street):
#           the row frame is laid along it, not along our heading
#   align   crooked, or not near our lane: a path to a straight pose in our lane
#           a few metres ahead (same planner), then scan. Otherwise straight to scan
#   scan    drive along the street mapping the row, in our lane: a parallel row is
#           passed 0.6 m from the cars, where the parking pattern starts; bays 3 m
#   stop    stand still where the spot was confirmed
#   plan    path from here to the spot (the car waits, it can take a while)
#   park    follow it; blocked for 2 s by something unexpected: plan again from here
#   check   parked within tolerance? If not, plan a correction from here (twice at most,
#           2 s of search each)
#   parked  done, report where we are against the goal
#   failed  no spot, or no path

import math
import time
from dataclasses import dataclass
import numpy as np
import HAL
import Frequency
import WebGUI   # starts the exercise's web view: it draws the lasers or the lidar cloud from its own subscriptions
from car import CAR
from sensors import Sensors, to_world, wrap
from scanner import Scanner
from planner import Planner
from controller import Follower
import view

RATE = 30   # Hz asked to Frequency.tick


@dataclass(frozen=True)
class MissionSettings:
    scan_speed: float = 1.2     # m/s, real
    beside_row: float = 0.6     # m, gap to the parked cars when passing a parallel row: where PATTERN starts
    beside_bays: float = 3.0    # m, and bays: room for the planner to swing in
    look_for: float = 0.5   # s standing still before looking, for a full scan
    aligned: float = math.radians(8)    # heading off the street the scan steering can take on by itself
    lane_near: float = 0.3  # m, closer to the row than our lane by more than this: align with a path
    lane_far: float = 4.0   # m, further than this too (less, the scan drifts in faster than a planned path, slow on curves)
    align_ahead: tuple = (8.0, 12.0, 16.0)  # m along the street to the aligned pose, the cheapest path wins
    align_time: float = 6.0     # s of search
    scan_length: float = 40.0   # m, give up if no spot by then
    ahead_stop: float = 3.0     # m, something this close ahead of the bumper ends the scan
    analyse_every: float = 0.5  # s
    blocked_for: float = 2.0    # s, blocked this long: plan again
    replans: int = 3
    corrections: int = 2
    correction_margin: float = 0.1  # m, kept from hits when correcting: slow, and 0.15 left no room to shift against the kerb
    correction_time: float = 2.0    # s of search, then we stay where we are
    along: float = 0.25     # m, tolerances of the final pose: inside the spot is enough, no last cm tuning
    across: float = 0.25    # our side at most 10 cm past the neighbours' faces (the goal is 0.15 behind them)
    heading: float = math.radians(4)
    draw_every: float = 0.5     # s, map, goal and path drawn over the lidar cloud


MISSION = MissionSettings()


def send(v, curvature):
    v_cmd, w_cmd = CAR.kinematics.command(v, curvature)
    HAL.setV(v_cmd)
    HAL.setW(w_cmd)


# Final pose against the goal: (along, across, heading error), in the goal's frame
def error(pose, goal):
    dx, dy = pose[0] - goal[0], pose[1] - goal[1]
    c, s = math.cos(goal[2]), math.sin(goal[2])
    return dx * c + dy * s, -dx * s + dy * c, wrap(pose[2] - goal[2])


def within(err):
    return abs(err[0]) < MISSION.along and abs(err[1]) < MISSION.across and abs(err[2]) < MISSION.heading


# Our lane: v of the odom point, beside_row (parallel) or beside_bays from the
# cars' faces (median: one car further out does not pull us). None until the
# row's type is known.
def lane(scanner):
    if scanner.kind is None or not scanner.cars:
        return None
    gap = MISSION.beside_row if scanner.kind == "parallel" else MISSION.beside_bays
    return float(np.median([c.face for c in scanner.cars])) + gap + CAR.body.half_width


# Steering while scanning: hold the street's heading and drift to our lane. The
# drift aims at a heading, at most 11 deg, so a long way to go does not make us
# cut in steep and overshoot towards the cars.
def scan_curvature(scanner, row_pose):
    _, v, h = row_pose
    target = lane(scanner)
    want = 0.0 if target is None else max(-0.2, min(0.2, -0.3 * (v - target)))
    return max(-0.06, min(0.06, 0.6 * (want - h)))


# Nearest hit ahead of the front bumper in our lane: along the street, within
# our width of where we are (not along our nose: drifting into the lane we
# point at the row, and the parked cars pass 0.6 m from our side)
def ahead(scanner, sensors):
    body = CAR.body
    u, v, _ = scanner.pose_to_row(sensors.pose)
    hits = scanner.to_row(to_world(sensors.obstacles(), sensors.pose))
    hits = hits[(hits[:, 0] > u + body.front) & (abs(hits[:, 1] - v) < body.half_width)]
    return float(hits[:, 0].min() - u - body.front) if len(hits) else math.inf


# Path from here to the best of goals: the pattern if asked and it fits, else the
# search (given up after time_limit s, if any)
def plan_from_here(scanner, sensors, goals, entries, margin=None, time_limit=None, pattern=False):
    started = time.monotonic()
    row_pose = scanner.pose_to_row(sensors.pose)
    planner = Planner(scanner.points, scanner.walls(sensors.pose), margin)
    if pattern:
        path = planner.pattern(row_pose, goals[0])
        if path is not None:
            print("pattern fits (%.2f s)" % (time.monotonic() - started))
            return path
        print("pattern does not fit here: searching")
    deadline = None if time_limit is None else started + time_limit
    path = planner.best(row_pose, goals, entries, deadline)
    print("search: %s in %.1f s" % ("found" if path else "nothing", time.monotonic() - started))
    return path


# Path to a straight pose in our lane a little ahead, or None
def align_path(scanner, sensors, target):
    row_pose = scanner.pose_to_row(sensors.pose)
    planner = Planner(scanner.points)
    goals = [(row_pose[0] + ahead_m, target, 0.0) for ahead_m in MISSION.align_ahead]
    return planner.best(row_pose, goals, [0] * len(goals), time.monotonic() + MISSION.align_time)


view.lighten()
sensors = Sensors()
send(0.0, 0.0)
while not sensors.ready:
    Frequency.tick(RATE)
started = sensors.pose_stamp
while sensors.pose_stamp - started < MISSION.look_for:
    Frequency.tick(RATE)

# Look: the street's direction, then the row frame along it
first = Scanner(sensors.pose)
first.add(sensors)
street = first.street()
x, y, yaw = sensors.pose
scanner = Scanner((x, y, wrap(yaw + (street or 0.0))))
scanner.add(sensors)
spot = scanner.analyse(sensors.pose)
row_pose = scanner.pose_to_row(sensors.pose)
target = lane(scanner)
print("street %s, we are %.0f deg off it%s" % (
    "from %d parked cars" % len(first.find_cars()) if street is not None else "not seen: taken along our heading",
    math.degrees(row_pose[2]), "" if target is None else ", %.1f m from our lane (%s row)" % (row_pose[1] - target, scanner.kind)))

state = "scan"
path = follower = None
then = "check"  # state once the path being followed ends
if abs(row_pose[2]) > MISSION.aligned or (target is not None and not -MISSION.lane_near < row_pose[1] - target < MISSION.lane_far):
    path = align_path(scanner, sensors, target if target is not None else row_pose[1])
    if path is None:
        print("no path to align: scanning from here")
    else:
        follower, then, state = Follower(path), "scan", "park"
        print("aligning: %d pieces" % len(follower.pieces))
last_analysis = last_draw = 0.0
blocked_since = None
replans = corrections = 0
entry = 0   # gear of the straight into the bay for the goal we go to
while True:
    Frequency.tick(RATE)
    now = sensors.pose_stamp
    row_pose = scanner.pose_to_row(sensors.pose)
    if now - last_draw > MISSION.draw_every:
        last_draw = now
        goal = path.goal if path is not None else (spot.goals[0] if spot is not None else None)
        view.show(scanner, sensors.pose, goal, path)

    if state == "scan":
        scanner.add(sensors)
        if now - last_analysis > MISSION.analyse_every:
            last_analysis = now
            spot = scanner.analyse(sensors.pose)
            if spot is not None and spot.ready:
                print("%s row, spot %.1f m wide: stopping" % (spot.kind, spot.width))
                state = "stop"
        if state == "scan":
            if row_pose[0] > MISSION.scan_length or ahead(scanner, sensors) < MISSION.ahead_stop:
                print("no free spot found along %.1f m" % row_pose[0])
                state = "failed"
            send(MISSION.scan_speed, scan_curvature(scanner, row_pose))
    elif state == "stop":
        send(0.0, 0.0)
        scanner.add(sensors)
        if abs(sensors.velocity[0]) < 0.03:
            spot = scanner.analyse(sensors.pose)
            state = "plan"
    elif state == "plan":
        send(0.0, 0.0)
        path = plan_from_here(scanner, sensors, spot.goals, spot.entries, pattern=spot.kind == "parallel")
        if path is None:
            print("no path to the spot")
            state = "failed"
        else:
            entry = dict(zip(spot.goals, spot.entries)).get(path.goal, 0)     # a slid pattern goal is not among them: parallel, no entry
            follower = Follower(path)
            length = sum(math.dist(a[:2], b[:2]) for a, b in zip(path.poses, path.poses[1:]))
            print("path: %d pieces (%s), %.1f m, goal heading %.0f deg" % (
                len(follower.pieces), " ".join("fwd" if g > 0 else "rev" for g, _, _ in follower.pieces),
                length, math.degrees(path.goal[2])))
            state = "park"
    elif state == "park":
        scanner.add(sensors)
        v, curvature = follower.update(row_pose, sensors.velocity[0], sensors.obstacles(), now)
        send(v, curvature)
        if follower.blocked:
            blocked_since = blocked_since if blocked_since is not None else now
            if now - blocked_since > MISSION.blocked_for:
                blocked_since = None
                if replans == MISSION.replans:
                    print("still blocked after %d new plans" % replans)
                    state = "failed"
                    continue
                replans += 1
                send(0.0, 0.0)
                print("blocked at u=%.2f v=%.2f: planning again (%d)" % (row_pose[0], row_pose[1], replans))
                path = plan_from_here(scanner, sensors, [path.goal], [entry]) or path
                follower = Follower(path)
        else:
            blocked_since = None
        if follower.state == "done":
            state, then = then, "check"
            if state == "scan":
                path = None
    elif state == "check":
        send(0.0, 0.0)
        if abs(sensors.velocity[0]) > 0.03:
            continue
        err = error(row_pose, path.goal)
        if within(err) or corrections == MISSION.corrections:
            print("parked: %.2f m along, %.2f m across, %.1f deg off the goal" % (err[0], err[1], math.degrees(err[2])))
            state = "parked"
        else:
            corrections += 1
            print("%.2f m along, %.2f m across, %.1f deg off: correcting (%d)" % (err[0], err[1], math.degrees(err[2]), corrections))
            new = plan_from_here(scanner, sensors, [path.goal], [entry], MISSION.correction_margin, MISSION.correction_time)
            if new is None:
                print("no correction possible, staying here")
                state = "parked"
            else:
                path, follower = new, Follower(new)
                state = "park"
    else:
        send(0.0, 0.0)
