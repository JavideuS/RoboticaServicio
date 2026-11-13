# The robot's own data ("references"): size, how it moves and how gently it
# has to move with a rack on top. All measured in the sim.
#
# Logistic "holonomic" robot: really a differential drive (gz DiffDrive, linear.y
# does nothing). v and w are followed exactly and reached in < 0.1 s, and odom is
# ground truth. It turns in place about its wheel axle, 5 cm ahead of the odom
# point (the odom point circles 5 cm when turning in place): plans and control
# use that turning centre as the robot's position, so turns do not move it.
#
# Rack on the platform: held by friction only. With speed changes ramped to
# 0.5 m/s2 and 0.5 rad/s2 it stays put (<= 1 mm, also reversing, at 1 m/s and
# 1 rad/s); a stop from 1 m/s without a ramp slides it 5 cm. Lift within ~0.2 m
# of its centre (0.35 m off it tips).

import math
from dataclasses import dataclass
from warehouse import Footprint


@dataclass(frozen=True)
class Robot:
    name: str
    footprint: Footprint    # the robot alone, around the turning centre
    centre: float   # m, reference point ahead of the odom point: the turning centre (holonomic) or rear axle (Ackermann)
    platform: float     # m, platform centre ahead of the reference point
    v_max: float    # m/s
    w_max: float    # rad/s
    accel: float    # m/s2, empty
    alpha: float    # rad/s2, empty
    accel_loaded: float     # m/s2, with a rack
    alpha_loaded: float     # rad/s2, with a rack
    lift_off: float     # m, how far from the rack centre we may lift
    lift_time: float    # s, lift / putdown and let the rack settle
    k_max: float = 0.0  # 1/m, tightest curvature at the reference point (Ackermann; 0: turns in place)
    radius: float = 0.0     # m, turning radius the planner uses (Ackermann)

    # Odom pose -> turning centre pose (what is planned and controlled) and back
    def to_centre(self, pose):
        x, y, yaw = pose
        return x + self.centre * math.cos(yaw), y + self.centre * math.sin(yaw), yaw

    def to_odom(self, pose):
        x, y, yaw = pose
        return x - self.centre * math.cos(yaw), y - self.centre * math.sin(yaw), yaw

    # Turning centre pose with the platform centred on (x, y) and heading yaw
    def under(self, x, y, yaw):
        return x - self.platform * math.cos(yaw), y - self.platform * math.sin(yaw), yaw


# Body 0.532 x 0.532 box centred on the odom point, platform 0.55 (centre 0.02 behind
# it), wheels out to y +-0.298 and on an axle 0.05 ahead (URDF; turning centre measured)
HOLONOMIC = Robot("logistic_holonomic_robot", Footprint(0.55, 0.6, dx=-0.05), centre=0.05, platform=-0.07,
                  v_max=0.8, w_max=1.0, accel=1.0, alpha=1.5, accel_loaded=0.5, alpha_loaded=0.5,
                  lift_off=0.1, lift_time=1.5)


# Ackermann logistic robot: chassis 1.15 x 0.53
# (mesh; front wheels out to y +-0.266), odom point midway between the axles (+-0.244)
# and under the platform. Reference point: the rear axle, where the turning radius is
# measured (0.83 m at full lock, same both sides and ways; the 0.64 rad steering limit
# would give 0.65): planned with 1.1, so the controller keeps ~20 % of the steering to
# correct with on the tightest arcs (with 0.9 it had none and ended 21 cm off home). Speed 97-99 % of commanded.
# Platform collision box only 0.28 x 0.2 m: off centre by 0.15 the rack tips, so lift
# within 5 cm. Without the ramp the rack slid 21 cm.
ACKERMANN = Robot("logistic_ackermann_robot", Footprint(1.15, 0.53, dx=0.244), centre=-0.244, platform=0.244,
                  v_max=0.5, w_max=1.0, accel=0.8, alpha=1.0, accel_loaded=0.5, alpha_loaded=0.5,
                  lift_off=0.05, lift_time=1.5, k_max=1.157, radius=1.1)
