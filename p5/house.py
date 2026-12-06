# The house and the robot, shared by the filter, the planner and the tests.
#
# Same house and robot as p1. The map is our corrected mapgrannyannie.png,
# embedded in house_map.py so nothing has to be uploaded (the container's copy
# is an older map, 44k pixels differ; the browser GUI draws the corrected one).
# CFG is the map registration from p1's map_registration.py (12 wall corners
# of the house mesh, ~1.5 px rms): odom (0, 0) at col 577.75, row 419.05.

from dataclasses import dataclass


@dataclass(frozen=True)
class Robot:
    # These are given
    diameter: float = 0.35  # m
    laser_x: float = 0.139  # m, laser sits this far ahead of the robot center

    @property
    def radius(self):
        return self.diameter / 2


ROBOT = Robot()

# resolution / origin / axes as in p1's map.yaml, the rest is for bsa_planner
CFG = {"resolution": 0.009991, "origin_px": [577.75, 419.05], "axes": [-1, 1],
       "free_thresh": 128, "robot_diameter": ROBOT.diameter, "safety_margin": 0.02, "cell_size": 0.30}
