# What the car knows about itself. Everything is in the car frame: origin at
# the odom point (the model origin, between the axles), x forward, y left.
# Sizes come from the URDF in RoboticsInfrastructure (CustomRobots/autonomous_car)
import math
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Body:
    front: float = 2.19     # m, odom point -> front bumper (hybrid_body.obj bounds)
    rear: float = 2.43  # m, odom point -> rear bumper
    half_width: float = 1.01    # m, mirrors included
    rear_axle: float = -1.52    # m, x of the rear axle, the point the bicycle model turns about
    wheelbase: float = 2.84     # m, real joints; the steering plugin believes 3.351

    @property
    def length(self):
        return self.front + self.rear

    # Odom point -> centre of the box (negative: the box sits a bit behind)
    @property
    def centre(self):
        return (self.front - self.rear) / 2

    # Corners (x, y) in the car frame, counter-clockwise from front left
    def corners(self, margin=0.0):
        f, r, h = self.front + margin, self.rear + margin, self.half_width + margin
        return ((f, h), (-r, h), (-r, -h), (f, -h))


@dataclass(frozen=True)
class Kinematics:
    # The plugin thinks the wheels are 0.3425 m but they collide as 0.22 m, so
    # the car rolls at 0.22 / 0.3425 of what is asked. Measured 0.64 at v=1.
    speed_factor: float = 0.642
    # It turns w/v into a steering angle with its 3.351 m wheelbase, the real
    # one is 2.84, so curvatures come out 1.15 times what is asked (measured).
    curvature_factor: float = 1.15
    max_steer: float = 0.3  # rad, plugin limit (the joints would allow 0.95)
    # Tightest curvature (1/m) it really holds at full lock, by (gear, side), side
    # +1 left. Not symmetric: measured 2026-10-23, steady after several seconds.
    full_lock: tuple = (((1, 1), 0.122), ((1, -1), 0.098), ((-1, 1), 0.104), ((-1, -1), 0.084))
    # The plugin moves the steering with a P controller of gain 1 (rad/s per
    # rad, gz AckermannSteering default), so it takes ~3 s from lock to lock.
    # Stopped (v = 0) it still steers: any w turns to full lock on that side.
    steer_settle: float = 3.0   # s

    def max_curvature(self, gear, side):
        return dict(self.full_lock)[(gear, side)]

    # Real (speed m/s, curvature 1/m) -> what to send to setV / setW. Stopped,
    # a curvature only says to which side to turn the wheels.
    def command(self, v, curvature):
        if v == 0:
            return 0.0, math.copysign(0.01, curvature) if curvature else 0.0
        v_cmd = v / self.speed_factor
        return v_cmd, curvature / self.curvature_factor * v_cmd


@dataclass(frozen=True)
class Laser:
    x: float    # m, car frame
    y: float
    yaw: float  # rad, where its middle beam (index 90 of 180) points


# Laser joints are given on chassis_link, which is turned -90 deg from the car
# frame: chassis (x, y) is car (y, -x). Beams go from -90 to +90 deg around the
# middle one, counter-clockwise, 180 of them, 0.12 to 30 m.
@dataclass(frozen=True)
class Lasers:
    front: Laser = Laser(2.39, 0.024, 0.0)
    side: Laser = Laser(0.0, -1.1, -math.pi / 2)    # right side, first beam looks backwards
    back: Laser = Laser(-2.6, 0.024, math.pi)
    height: float = 0.5     # m, so curbs and the 0.2 m road edge are not seen


# 3D lidar on the roof (the car has it or the three lasers, never both): 360 x 180
# rays, +-45 deg up and down, 1.4 to 20 m, 20 Hz. Its frame is turned -1.578 rad
# from the car frame (base_link joint).
@dataclass(frozen=True)
class Lidar:
    x: float = -1.25    # m, car frame
    y: float = 0.0
    yaw: float = -1.578     # rad
    ground: float = -1.69   # m, z of the road in the lidar frame (measured)
    # Only a slice of the cloud is kept, like the lasers' 0.5 m plane: below the
    # parked cars' bonnets and roofs, so each car is its outline (seen from above
    # it is a ragged blob, and the rectangle fit tilts 1-4 deg on it)
    low: float = 0.4    # m above the road: lower is road or the 0.3 m pavement behind the parked cars (our body overhangs it)
    high: float = 0.8   # m above the road
    own: float = 0.1    # m, hits this close around our box are our own body


@dataclass(frozen=True)
class Car:
    body: Body = field(default_factory=Body)
    kinematics: Kinematics = field(default_factory=Kinematics)
    lasers: Lasers = field(default_factory=Lasers)
    lidar: Lidar = field(default_factory=Lidar)


CAR = Car()
