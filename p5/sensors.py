# Sensors read straight from the ROS topics, not through HAL (same as p1):
# HAL's spin thread can't keep up with the messages, so getOdom() and
# getLaserData() come ~0.5 s old. For the particle filter this matters even
# more: an odometry step paired with an older scan gives wrong weights.
#
# Odometry is the noisy one (/odom_noisy); /odom is ground truth but is not allowed

import math
import threading
import numpy as np
from rclpy.node import Node
from rclpy.executors import SingleThreadedExecutor
from nav_msgs.msg import Odometry
from sensor_msgs.msg import LaserScan


def yaw_of(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


class Sensors(Node):
    # queue depth 1 = always the newest message
    def __init__(self):
        super().__init__("vacuum_fresh_sensors")
        self.odom = None
        self.scan = None
        self.create_subscription(
            Odometry, "/vacuum_cleaner/odom_noisy", self.on_odom, 1
        )
        self.create_subscription(
            LaserScan, "/vacuum_cleaner/laser/scan", self.on_scan, 1
        )
        ex = SingleThreadedExecutor()
        ex.add_node(self)
        threading.Thread(target=ex.spin, daemon=True).start()

    def on_odom(self, msg):
        self.odom = msg

    def on_scan(self, msg):
        self.scan = msg

    def pose(self):  # noisy odometry -> (x, y, yaw) or None before the first message
        if self.odom is None:
            return None
        p = self.odom.pose.pose.position
        return p.x, p.y, yaw_of(self.odom.pose.pose.orientation)

    def laser(
        self,
    ):  # newest scan -> (ranges, angles in the laser frame, range_min, range_max), None before the first
        s = self.scan
        if s is None:
            return None
        r = np.asarray(s.ranges, float)
        return (
            r,
            s.angle_min + s.angle_increment * np.arange(len(r)),
            s.range_min,
            s.range_max,
        )

    def front(self):
        if self.scan is None:
            return float("inf")
        vals = [
            v for v in self.scan.ranges[80:101] if v == v and v > 0.01
        ]  # drop nan / zeros
        return min(vals) if vals else float("inf")
