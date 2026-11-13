# Amazon warehouse: move the 6 racks of Warehouse 1 to the drop zone
#
# STAGE picks how the robot is modelled when planning (all with OMPL):
#   1  point robot, obstacles inflated by the circle it sweeps turning in place
#      (planner_point.py): x, y only, stock OMPL pieces; faces each corner and
#      drives to it, turns to the goal's heading at the end. The loaded circle does
#      not fit in the slots, so each rack is left at the reachable point closest to
#      its slot: off target, more so as the zone fills up
#   2  the holonomic robot's real rectangle and heading (planner.py): SE2, straight
#      lines at any angle with turns in place (or reversing), the robot's rectangle
#      going to a rack and the rack's coming back. Into a slot between racks already
#      left is a narrow passage for sampling: it plans to a pose in line SLOT_OUT m
#      out and the last move is that straight line (checked like any other move)
#   3  the Ackermann robot (planner_ackermann.py, controller_ackermann.py): Reeds-Shepp
#      paths on the rear axle, same two rectangles. Under a rack and into a slot
#      are narrow passages: it plans to a pose in line ENTRY m out and drives the
#      rest straight; after a putdown it first drives straight out
# The mission, map and drop zone are the same for every stage; stages 1-2 share the
# turn / drive controller.
#
# 1. robot data (robot.py): size, speeds, how gently to move with a rack on top
# 2. sensors (sensors.py): odometry from ROS, not through HAL (HAL's is ~0.2 s old)
# 3. map (warehouse.py): obstacles from the exercise's map, racks, drop slots; racks
#    moved are redrawn where they were left
# 4. plan (planner_point.py / planner.py / planner_ackermann.py): OMPL, shortest path
# 5. follow (controller.py / controller_ackermann.py): turn in place and drive straight /
#    follow the path one gear at a time; ramped speeds either way
#
# Mission, for each rack in RACKS (from one end of the row to the other, rack i to
# slot i of the drop zone), as states:
#   to_rack     plan to under the rack and follow it (stages 2-3 lengthwise only: a
#               rack held crosswise could only move sideways, into the neighbours)
#   lift        platform within lift_off of the rack centre? lift and wait. Else
#               correct (twice at most): plan again / drive out and in again (stage 3)
#   to_drop     plan with the rack's shape to its slot and follow it
#   putdown     put it down, redraw it there on the map, next rack
#   park        all done: out to PARK
#   done / failed

import math
import HAL
import Frequency
from robot import HOLONOMIC, ACKERMANN
from sensors import Sensors, wrap
from warehouse import WAREHOUSE1, Grid, Footprint
from planner import Planner, commands
from planner_point import PointPlanner, point_commands, length
from planner_ackermann import RSPlanner, RS, line
from controller import Follower
from controller_ackermann import AckermannFollower
from view import View

STAGE = 2   # 1 point robot, 2 holonomic robot, 3 Ackermann robot
RACKS = [0, 1, 2, 3, 4, 5]  # order (0 top of the map ... 5); rack i goes to slot i
PARK = (1.2, 1.8, 0.0)  # odom pose to finish at, in the open beside the drop zone
SLOT_OUT = 2.2  # m, stage 2: pose in line with a slot this far out, the rack clear of its neighbours
RATE = 20   # Hz asked to Frequency.tick
CORRECTIONS = 2

if STAGE not in (1, 2, 3):
    raise SystemExit("STAGE is 1, 2 or 3")

robot = ACKERMANN if STAGE == 3 else HOLONOMIC
wh = WAREHOUSE1
sensors = Sensors()
sensors.wait()
view = View(wh)
racks = [tuple(r) for r in wh.racks]    # where each rack is now
carried = None  # the rack's rectangle in the robot frame, while loaded
follower = AckermannFollower(robot) if STAGE == 3 else Follower(robot)
entry = None    # stage 3: (pose in line, goal under the rack, gear) of the way in


def log(text):
    print("[%7.2f s] %s" % (sensors.stamp, text), flush=True)


def stop():
    HAL.setV(0.0)
    HAL.setW(0.0)


# Where the robot is: its reference point (robot.py: turning centre / rear axle)
def here():
    return robot.to_centre(sensors.pose)


def floor():
    return Grid(wh, racks=racks)


def loaded(i):
    return Grid(wh, loaded_skip=i, racks=racks)


# Stage 2: SE2 planner, turn / drive commands. straight_in: plan to poses SLOT_OUT m
# out in line with each goal (either side) whose straight move in is clear, then that move
def go_se2(grid, footprint, goals, what, straight_in=False):
    pose = here()
    view.set_grid(grid)
    planner = Planner(grid, footprint)
    targets = [(g, None) for g in goals]
    if straight_in:
        targets = []
        for g in goals:
            c, s = math.cos(g[2]), math.sin(g[2])
            for side in (1, -1):
                out = (g[0] - side * SLOT_OUT * c, g[1] - side * SLOT_OUT * s, g[2])
                if planner.pose_free(*out) and planner.move_free(out, g):
                    targets.append((out, g))
        if not targets:
            log("%s: no clear straight way in" % what)
            return False
    path = planner.plan(pose, [t[0] for t in targets])
    if path is None:
        log("%s: no path" % what)
        return False
    if straight_in:
        end = path[-1]
        path.append(min(targets, key=lambda t: math.hypot(t[0][0] - end[0], t[0][1] - end[1]))[1])
    cmds = commands(path)
    log("%s: %d poses, %.2f m, cost %.2f, %d commands" % (
        what, len(path), sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(path, path[1:])),
        planner.path_cost(path), len(cmds)))
    view.set_path(path, footprint)
    follower.start(cmds, pose)
    return True


# Stage 1: the footprint only gives the circle's radius (its farthest point from the
# turning centre). The goals keep their headings: the robot turns to the reached
# one's at the end (safe anywhere: the circle covers every heading). nearest: go to
# the reachable point closest to the first goal instead of the goals themselves
def go_point(grid, footprint, goals, what, nearest=False):
    pose = here()
    planner = PointPlanner(grid, footprint.reach)
    view.set_grid(grid, inflate=footprint.reach + planner.cfg.margin)
    if nearest:
        spot = planner.nearest_free(pose, goals[0])
        if spot is None:
            log("%s: nowhere to go" % what)
            return False
        log("%s: closest point the circle fits is %.2f m from the goal" % (what, math.hypot(spot[0] - goals[0][0], spot[1] - goals[0][1])))
        goals = [(spot[0], spot[1], goals[0][2])]
    points = planner.plan(pose, goals)
    if points is None:
        log("%s: no path (point robot, radius %.2f m)" % (what, footprint.reach))
        return False
    end = min(goals, key=lambda g: math.hypot(g[0] - points[-1][0], g[1] - points[-1][1]))
    cmds = point_commands(points, end[2])
    log("%s: %d points, %.2f m, radius %.2f m, %d commands" % (what, len(points), length(points), footprint.reach, len(cmds)))
    view.set_path([(x, y, 0.0) for x, y in points], None, radius=footprint.reach)
    follower.start(cmds, pose)
    return True


# Stage 3: Reeds-Shepp to the goals. straight_in: plan to the poses ENTRY m out in
# line with each goal (forwards or backwards in) whose straight way in is clear, then
# drive it. leave: first drive ENTRY m straight out (forwards or backwards, whichever
# is clear and gives the shorter path)
def go_rs(grid, footprint, goals, what, straight_in=False, leave=False):
    global entry
    pose = here()
    view.set_grid(grid)
    planner = RSPlanner(grid, footprint, robot.radius)
    options = [(g, None, 1) for g in goals]
    if straight_in:
        options = []
        for g in goals:
            c, s = math.cos(g[2]), math.sin(g[2])
            for gear in (1, -1):
                pre = (g[0] - gear * RS.entry * c, g[1] - gear * RS.entry * s, g[2])
                if planner.pose_free(*pre) and planner.segment_free(pre, g, margin=RS.entry_margin):
                    options.append((pre, g, gear))
        if not options:
            log("%s: no clear straight way in" % what)
            return False
    starts = [(pose, [pose], 1)]
    if leave:
        c, s = math.cos(pose[2]), math.sin(pose[2])
        starts = []
        for gear in (1, -1):
            out = (pose[0] + gear * RS.entry * c, pose[1] + gear * RS.entry * s, pose[2])
            if planner.pose_free(*out) and planner.segment_free(pose, out, margin=RS.entry_margin):
                starts.append((out, line(pose, out, RS.step), gear))
        if not starts:
            log("%s: no straight way out" % what)
            return False
    best = None
    for start, head, head_gear in starts:
        result = planner.plan(start, [o[0] for o in options], time=RS.time / len(starts))
        if result and (best is None or result[2] < best[1][2]):
            best = (head, result, head_gear)
    if best is None:
        log("%s: no path (Reeds-Shepp, radius %.2f m)" % (what, robot.radius))
        return False
    head, (poses, gears, planned), head_gear = best
    poses, gears = head[:-1] + poses, [head_gear] * (len(head) - 1) + gears
    if straight_in:
        end = poses[-1]
        entry = min(options, key=lambda o: math.hypot(o[0][0] - end[0], o[0][1] - end[1]))
        pre, goal, gear = entry
        tail = line(pre, goal, RS.step)
        poses, gears = poses + tail[1:], gears[:-1] + [gear] * len(tail)
    log("%s: %s%.2f m planned%s, %d gear changes" % (
        what, "%.2f m straight out + " % RS.entry if leave else "", planned,
        " + %.2f m straight in" % RS.entry if straight_in else "", sum(1 for a, b in zip(gears, gears[1:]) if a != b)))
    view.set_path(poses[::8] + poses[-1:], footprint)
    follower.start(poses, gears)
    return True


# Stage 3, not centred under the rack: back out along the way in and in again
def retry_entry():
    pre, goal, gear = entry
    out = line(here(), pre, RS.step)
    back = line(pre, goal, RS.step)
    follower.start(out + back[1:], [-gear] * (len(out) - 1) + [gear] * len(back))


# Robot poses (reference point) that leave the carried rack in a slot, either way round
def drop_goals(slot):
    sx, sy, syaw = slot
    goals = []
    for rack_yaw in (syaw, syaw + math.pi):
        yaw = wrap(rack_yaw - carried.dyaw)
        c, s = math.cos(yaw), math.sin(yaw)
        goals.append((sx - carried.dx * c + carried.dy * s, sy - carried.dx * s - carried.dy * c, yaw))
    return goals


# Under rack i: facing any of its sides (stage 1) or lengthwise (stages 2-3)
def under(i):
    rx, ry, ryaw = racks[i]
    return [robot.under(rx, ry, ryaw + k * math.pi / 2) for k in ((0, 1, 2, 3) if STAGE == 1 else (0, 2))]


def go_rack(i, first):
    what = "to rack %d" % i
    if STAGE == 1:
        return go_point(floor(), robot.footprint, under(i), what)
    if STAGE == 2:
        return go_se2(floor(), robot.footprint, under(i), what)
    return go_rs(floor(), robot.footprint, under(i), what, straight_in=True, leave=not first)


def go_drop(i):
    what = "rack %d to slot %d" % (i, i)
    goals = drop_goals(wh.drop[i])
    if STAGE == 1:
        return go_point(loaded(i), carried, goals, what, nearest=True)
    if STAGE == 2:
        return go_se2(loaded(i), carried, goals, what, straight_in=True)
    return go_rs(loaded(i), carried, goals, what, straight_in=True)


def go_park():
    goal = [robot.to_centre(PARK)]
    if STAGE == 1:
        return go_point(floor(), robot.footprint, goal, "park")
    if STAGE == 2:
        return go_se2(floor(), robot.footprint, goal, "park")
    return go_rs(floor(), robot.footprint, goal, "park", leave=True)


# Next rack in the queue, or park when there is none left
def next_rack(first=False):
    global current, state, corrections
    if not queue:
        state = "park"
        return go_park()
    current = queue.pop(0)
    state, corrections = "to_rack", 0
    rx, ry, _ = racks[current]
    log("rack %d at (%.2f, %.2f) -> slot %d" % (current, rx, ry, current))
    return go_rack(current, first)


log("stage %d, moving racks %s to the drop zone" % (STAGE, RACKS))
queue = list(RACKS)
current = None
state = "to_rack"
corrections = 0
if not next_rack(first=True):
    state = "failed"
last = sensors.stamp

while True:
    Frequency.tick(RATE)
    odom, _, stamp = sensors.state()
    pose = robot.to_centre(odom)
    dt = min(max(stamp - last, 0.0), 0.2)
    last = stamp
    view.draw(pose, racks, robot.footprint, carried)
    if state in ("done", "failed"):
        stop()
        continue
    v, w = follower.step(pose, stamp, dt) if STAGE == 3 else follower.step(pose, dt)
    HAL.setV(v)
    HAL.setW(w)
    if not follower.done or abs(follower.v) > 1e-3 or abs(follower.w) > 1e-3:
        continue

    # The current plan is finished and we stand still
    ok = True
    if state == "to_rack":
        rx, ry, ryaw = racks[current]
        px, py, _ = robot.under(pose[0], pose[1], pose[2] + math.pi)    # platform centre (under() backwards)
        off = math.hypot(px - rx, py - ry)
        if off <= robot.lift_off:
            log("under rack %d, platform %.3f m off its centre: lifting" % (current, off))
            HAL.lift()
            sensors.sleep_sim(robot.lift_time)
            c, s = math.cos(pose[2]), math.sin(pose[2])
            carried = Footprint(wh.rack.length, wh.rack.width, (rx - pose[0]) * c + (ry - pose[1]) * s,
                                -(rx - pose[0]) * s + (ry - pose[1]) * c, wrap(ryaw - pose[2]))
            follower.loaded = True
            state = "to_drop"
            ok = go_drop(current)
        elif corrections < CORRECTIONS:
            corrections += 1
            log("platform %.3f m off the rack centre: correcting (%d)" % (off, corrections))
            if STAGE == 3:
                retry_entry()
            else:
                ok = go_rack(current, False)
        else:
            log("still %.3f m off the rack centre: giving up" % off)
            ok = False
    elif state == "to_drop":
        log("at slot %d: putting down" % current)
        HAL.putdown()
        sensors.sleep_sim(robot.lift_time)
        racks[current] = tuple(carried.place(*pose))
        carried = None
        follower.loaded = False
        sx, sy, _ = wh.drop[current]
        log("rack %d left at (%.2f, %.2f, %.0f deg), %.3f m from its slot" % (
            current, racks[current][0], racks[current][1], math.degrees(racks[current][2]),
            math.hypot(racks[current][0] - sx, racks[current][1] - sy)))
        ok = next_rack()
    elif state == "park":
        x, y, yaw = sensors.pose
        log("parked, %.3f m and %.1f deg off: done, %d racks moved" % (
            math.hypot(x - PARK[0], y - PARK[1]), math.degrees(wrap(yaw - PARK[2])), len(RACKS)))
        state = "done"
    if not ok:
        state = "failed"
        log("failed")
