# Odometry read straight from the ROS topic, not through HAL
#
# Neither logistic robot has a laser (HAL subscribes to /logistic_robot/laser/scan
# but nothing publishes it), so odom is all there is.
# It is ground truth here: the gz odometry plugin, in the world frame (it matches the world pose of the
# model), 50 Hz.
#
# The stock HAL takes one callback every 1/30 s from an executor that also gets
# /clock at 500 msg/s, so its pose falls behind (about 0.22 s, measured). A depth-1
# subscription with its own spin thread always has the newest message.
#
import math
import threading
import time
import rclpy
from rclpy.node import Node
from rclpy.executors import SingleThreadedExecutor
from rclpy.qos import QoSProfile, QoSReliabilityPolicy
from nav_msgs.msg import Odometry

NEWEST = QoSProfile(depth=1, reliability=QoSReliabilityPolicy.BEST_EFFORT)
ODOM = "/logistic_robot/odom"


def stamp_s(msg):
    return msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9


def wrap(angle):
    return (angle + math.pi) % (2 * math.pi) - math.pi


class Sensors(Node):
    def __init__(self):
        if not rclpy.ok():
            rclpy.init()
        super().__init__("logistic_fresh_sensors")
        self.pose = None    # (x, y, yaw), m and rad, world frame
        self.velocity = (0.0, 0.0)  # (v m/s, w rad/s), as odom measures them
        self.stamp = 0.0    # s, sim time of the newest odom
        self.lock = threading.Lock()
        self.create_subscription(Odometry, ODOM, self.on_odom, NEWEST)
        ex = SingleThreadedExecutor()
        ex.add_node(self)
        threading.Thread(target=ex.spin, daemon=True).start()

    def on_odom(self, msg):
        p, q = msg.pose.pose.position, msg.pose.pose.orientation
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        with self.lock:
            self.pose = (p.x, p.y, yaw)
            self.velocity = (msg.twist.twist.linear.x, msg.twist.twist.angular.z)
            self.stamp = stamp_s(msg)

    @property
    def ready(self):
        return self.pose is not None

    # Pose, velocity and sim time of the same message
    def state(self):
        with self.lock:
            return self.pose, self.velocity, self.stamp

    # Block until the first odom arrives (or timeout s of wall time)
    def wait(self, timeout=10.0):
        end = time.time() + timeout
        while not self.ready and time.time() < end:
            time.sleep(0.05)
        return self.ready

    # Block for some sim seconds (odom stamps), e.g. while the lift moves
    def sleep_sim(self, seconds):
        end = self.stamp + seconds
        while self.stamp < end:
            time.sleep(0.01)
