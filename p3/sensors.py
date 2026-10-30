# Odometry and the three lasers (or the 3D lidar) read straight from the ROS
# topics, not through HAL
#
# The lasers and lidar run at 20 Hz and odom at 50 Hz, so each scan is placed
# with the pose interpolated at its own stamp, not the newest one: at 1.5 m/s
# that is up to 7 cm of difference.
#
# The lidar cloud is flattened to what we could hit: hits between CAR.lidar.low
# and .high above the road, minus our own body, in the car frame like the lasers.

import bisect
import collections
import math
import threading
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.executors import SingleThreadedExecutor
from rclpy.qos import QoSProfile, QoSReliabilityPolicy
from nav_msgs.msg import Odometry
from sensor_msgs.msg import LaserScan, PointCloud2
from car import CAR

NEWEST = QoSProfile(depth=1, reliability=QoSReliabilityPolicy.BEST_EFFORT)
LASERS = ("front", "side", "back")
HISTORY = 100   # odom messages kept for interpolation, 2 s at 50 Hz


def stamp_s(msg):
    return msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9


def wrap(angle):
    return (angle + math.pi) % (2 * math.pi) - math.pi


# Points (N, 2) from the car frame to the world, with the car at pose (x, y, yaw)
def to_world(points, pose):
    x, y, yaw = pose
    c, s = math.cos(yaw), math.sin(yaw)
    return np.c_[x + points[:, 0] * c - points[:, 1] * s, y + points[:, 0] * s + points[:, 1] * c]


class Sensors(Node):
    def __init__(self):
        if not rclpy.ok():
            rclpy.init()
        super().__init__("car_fresh_sensors")
        self.pose = None    # (x, y, yaw), m and rad, world frame
        self.velocity = (0.0, 0.0)  # (v m/s, w rad/s), real, as odom measures them
        self.pose_stamp = 0.0   # s, sim time
        self.history = collections.deque(maxlen=HISTORY)    # (stamp, x, y, yaw)
        self.scans = {}     # laser name -> newest message
        self.beams = {}     # laser name -> (cos, sin) of every beam in the car frame
        self.lock = threading.Lock()
        self.lidar_cache = (None, None)     # (stamp, car frame points) of the newest cloud
        self.create_subscription(Odometry, "/autonomous_car/odom", self.on_odom, NEWEST)
        self.create_subscription(PointCloud2, "/autonomous_car/lidar/pc2/points",
                                 lambda msg: self.scans.__setitem__("lidar", msg), NEWEST)
        for name in LASERS:
            self.create_subscription(LaserScan, "/autonomous_car/laser_%s/scan" % name,
                                     lambda msg, name=name: self.scans.__setitem__(name, msg), NEWEST)
        ex = SingleThreadedExecutor()
        ex.add_node(self)
        threading.Thread(target=ex.spin, daemon=True).start()

    def on_odom(self, msg):
        p, q = msg.pose.pose.position, msg.pose.pose.orientation
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        stamp = stamp_s(msg)
        with self.lock:
            self.pose = (p.x, p.y, yaw)
            self.velocity = (msg.twist.twist.linear.x, msg.twist.twist.angular.z)
            self.pose_stamp = stamp
            self.history.append((stamp, p.x, p.y, yaw))

    # Which sensors this car has: the lidar, or the three lasers
    @property
    def names(self):
        return ("lidar",) if "lidar" in self.scans else LASERS

    @property
    def ready(self):
        return self.pose is not None and all(name in self.scans for name in self.names)

    # Pose at a past sim time, interpolated in the odom history (clamped to its ends)
    def pose_at(self, stamp):
        with self.lock:
            history = list(self.history)
        if not history:
            return None
        i = bisect.bisect_left([h[0] for h in history], stamp)
        if i == 0:
            return history[0][1:]
        if i == len(history):
            return history[-1][1:]
        (t0, x0, y0, a0), (t1, x1, y1, a1) = history[i - 1], history[i]
        k = (stamp - t0) / (t1 - t0) if t1 > t0 else 0.0
        return x0 + k * (x1 - x0), y0 + k * (y1 - y0), a0 + k * wrap(a1 - a0)

    # Newest scan of a laser or the lidar as (points (N, 2) in the car frame, stamp),
    # or None. Readings out of the laser's range (inf when nothing is hit) are dropped.
    def scan(self, name):
        msg = self.scans.get(name)
        if msg is None:
            return None
        if name == "lidar":
            return self.flatten(msg), stamp_s(msg)
        if name not in self.beams:
            mount = getattr(CAR.lasers, name)
            angles = mount.yaw + msg.angle_min + msg.angle_increment * np.arange(len(msg.ranges))
            self.beams[name] = (np.cos(angles), np.sin(angles))
        mount = getattr(CAR.lasers, name)
        cos, sin = self.beams[name]
        r = np.asarray(msg.ranges)
        ok = np.isfinite(r) & (r > msg.range_min) & (r < msg.range_max)
        return np.c_[mount.x + r[ok] * cos[ok], mount.y + r[ok] * sin[ok]], stamp_s(msg)

    # Lidar cloud -> hits we could run into, (N, 2) in the car frame. Each cloud
    # is worked out once (the scanner and the collision checks both ask for it).
    # x, y, z are the first three float32 of every point (then intensity, ring).
    def flatten(self, msg):
        stamp = stamp_s(msg)
        if self.lidar_cache[0] == stamp:
            return self.lidar_cache[1]
        lidar, body = CAR.lidar, CAR.body
        p = np.frombuffer(msg.data, dtype=np.float32).reshape(-1, msg.point_step // 4)[:, :3]
        p = p[np.isfinite(p).all(axis=1)]
        height = p[:, 2] - lidar.ground
        p = p[(height > lidar.low) & (height < lidar.high)]
        c, s = math.cos(lidar.yaw), math.sin(lidar.yaw)
        x = lidar.x + p[:, 0] * c - p[:, 1] * s
        y = lidar.y + p[:, 0] * s + p[:, 1] * c
        own = (x < body.front + lidar.own) & (x > -body.rear - lidar.own) & (abs(y) < body.half_width + lidar.own)
        points = np.c_[x[~own], y[~own]].astype(float)
        self.lidar_cache = (stamp, points)
        return points

    # Every sensor at once, (N, 2) in the car frame, for collision checks while driving
    def obstacles(self):
        scans = [self.scan(name) for name in self.names]
        points = [s[0] for s in scans if s is not None]
        return np.vstack(points) if points else np.empty((0, 2))
