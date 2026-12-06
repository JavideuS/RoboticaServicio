# Adaptive Monte Carlo localization, following ROS 2's AMCL (navigation2,
# nav2_amcl/src). Pure numpy, no ROS: code.py feeds it odometry poses and
# laser scans.
#
# Every update (only after the robot moved enough, update_min_d / update_min_a):
#   1. motion: move each particle by the odometry change, with noise
#      (odometry motion model, Prob. Robotics p136; differential_motion_model.cpp)
#   2. laser: weight each particle with the likelihood field: how far from a
#      wall do the beam endpoints land if the robot were there?
#      (Prob. Robotics 6.4; likelihood_field_model.cpp)
#   3. resample with the roulette wheel, adding random particles when the
#      weights suddenly get worse than usual (augmented MCL, Prob. Robotics
#      p258; pf.c). The number of particles adapts (KLD sampling, Fox 2003,
#      Prob. Robotics 8.3.7; pf_resample_limit in pf.c): draw until there are
#      enough to cover every 0.5 m x 0.5 m x 10 deg bin they fall in. Spread
#      over the house -> many bins -> max_particles; one tight cluster -> few
#      bins -> min_particles.
#   4. estimate: group the particles into clusters, the pose is the mean of
#      the heaviest one (pf_kdtree.c, pf.c)
#   5. reset: once localized, if the scan stops fitting the map from the
#      estimate (or keeps fitting badly while the cluster is tight), the
#      whole population is thrown away and spread over the map again, as
#      at the start (not in AMCL). Step 3's random particles only react to
#      a sudden drop of the *relative* weights, slowly; a wrong place that
#      looks like the right one never triggers them.
#
# Differences from AMCL:
#   - resampling is the roulette wheel like AMCL's, but low-variance can be
#     picked instead (Filter.resampler) to compare. It can't be combined with
#     KLD (its pointers are in order, stopping early would keep only the
#     first part of the wheel), so with it the count stays at max_particles
#   - recovery is on (AMCL default alpha_slow = alpha_fast = 0, off): we start
#     with no idea where we are, and Nav2's docs suggest 0.001 / 0.1
#   - cluster yaw bins wrap around at +-pi (AMCL splits a cluster there)
#   - lower motion noise except rotation, and min_particles 300 (Motion, Filter)

import math
from dataclasses import dataclass
from collections import deque
import numpy as np
import cv2


# Settings (AMCL defaults unless said)
@dataclass(frozen=True)
class Motion:   # noise of the odometry motion model
    # AMCL's 0.2 everywhere is ~45x the sim's odometry noise: the cluster stays
    # ~0.3 m wide and KLD keeps ~550 particles. Lower is tighter and fewer, but
    # turning in place the sim's wheels slip, so rotation keeps 0.2 (all at 0.05
    # lost the heading while turning in 3 of 5 sim runs). Sim, 5 runs each:
    # 0.2 x4 -> 5-7 cm, ~580 particles; this -> 3-4 cm, 301, no false resets
    alpha1: float = 0.2     # rotation noise from rotation
    alpha2: float = 0.05    # rotation noise from translation
    alpha3: float = 0.05    # translation noise from translation
    alpha4: float = 0.05    # translation noise from rotation


@dataclass(frozen=True)
class Laser:    # likelihood field
    z_hit: float = 0.5  # weight of "the beam hit a wall of the map"
    z_rand: float = 0.5     # weight of "random reading"
    sigma_hit: float = 0.2  # m
    max_occ_dist: float = 2.0   # m, distances to walls are capped here (laser_likelihood_max_dist)
    max_beams: int = 60     # beams used out of the 180


@dataclass(frozen=True)
class Filter:
    min_particles: int = 300    # AMCL: 500. Once localized KLD alone asks ~200-250 (floor 100 in the sim: also fine)
    max_particles: int = 5000   # also the count at the start (uniform over the map). AMCL: 2000; offline
                                # 5000 localized 8/8 seeds vs 7/8 (one wrong lock), ~10 ms/update
    adaptive: bool = True   # KLD sampling; False = always max_particles
    pf_err: float = 0.05    # KLD: max error between the particles and the true distribution
    pf_z: float = 0.99  # KLD: normal quantile. AMCL uses this value as is (as if z = 0.99, ~84%);
                        # Fox's paper means the quantile *for* 99%, which would be 2.33
    update_min_d: float = 0.25  # m moved (x or y) before an update
    update_min_a: float = 0.2   # rad turned before an update
    resample_interval: int = 1  # resample every this many updates
    resampler: str = "roulette"     # "roulette" (AMCL) or "low_variance"
    alpha_slow: float = 0.001   # recovery: slow / fast average of the weights
    alpha_fast: float = 0.1
    match_dist: float = 0.30    # m, a beam endpoint this close to a wall "matches" (match_at)
    # Reset. Measured in the sim (tools/run_code.sh with resets off, 2 normal
    # runs + 2 kidnappings, match_dist 0.30): averaged over 15 updates, correct
    # estimates never went below 0.83, wrong ones never above 0.60. Over 5
    # updates correct ones went down to 0.61. (Offline everything fits better,
    # the sim's estimate is off by more: 10 cm thresholds there gave false resets.)
    # Replayed on 15 sim logs: no reset with the estimate < 1.5 m off.
    reset_tight: float = 0.5    # m, a cluster this tight = localized (arms the reset) and judged by the slow check
    reset_fast_n: int = 5   # kidnapped: almost nothing fits any more (checked even if the cluster spread out)
    reset_fast: float = 0.40
    reset_slow_n: int = 15  # wrong place that partly looks like the right one (tight updates only)
    reset_slow: float = 0.72
    cluster_xy: float = 0.5     # m, bins for clusters and KLD (AMCL's kd-tree)
    cluster_yaw: float = math.radians(10)
    converged_dist: float = 0.5     # m, converged = every particle this close to the mean (x and y)


MOTION = Motion()
LASER = Laser()
FILTER = Filter()


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


# Map
class LikelihoodField:
    # Distance from every pixel to the nearest wall, computed once (AMCL's
    # map_update_cspace). Looking it up at a beam endpoint is the whole sensor model.
    #
    # Walls = only the black pixels touching free space (the surfaces the laser
    # can hit). Our map is solid black outside the house; with every black pixel
    # as a wall, a particle outside sees all its endpoints "on a wall" and wins.
    # ROS maps don't have this problem: the outside is unknown there, not occupied.
    def __init__(self, img, frame, free_thresh=128, max_occ_dist=LASER.max_occ_dist):
        gray = img if img.ndim == 2 else img[..., :3].mean(-1)
        free = gray > free_thresh
        self.frame = frame
        self.max_occ_dist = max_occ_dist
        wall = ~free & cv2.dilate(free.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
        dist_px = cv2.distanceTransform((~wall).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
        self.dist = np.minimum(dist_px * frame.res, max_occ_dist).astype(np.float32)
        self.free_px = np.argwhere(free)    # (row, col) of every free pixel, for random particles

    def distance(self, x, y):   # world arrays -> distance to the nearest wall (m), max_occ_dist off the map
        r, c = self.frame.to_px(x, y)
        r, c = np.rint(r).astype(np.int64), np.rint(c).astype(np.int64)
        h, w = self.dist.shape
        inside = (r >= 0) & (r < h) & (c >= 0) & (c < w)
        out = np.full(r.shape, self.max_occ_dist, np.float32)
        out[inside] = self.dist[r[inside], c[inside]]
        return out

    def random_poses(self, n, rng):     # uniform over free pixels, any heading
        rc = self.free_px[rng.integers(len(self.free_px), size=n)] + rng.uniform(-0.5, 0.5, (n, 2))
        x, y = self.frame.to_world(rc[:, 0], rc[:, 1])
        return np.column_stack([x, y, rng.uniform(-np.pi, np.pi, n)])


# Filter
@dataclass
class Cluster:
    weight: float
    x: float
    y: float
    yaw: float
    cov: np.ndarray     # 2x2, x / y
    count: int


class MCL:
    def __init__(self, field, laser_x, motion=MOTION, laser=LASER, filt=FILTER, seed=None):
        self.field = field
        self.laser_x = laser_x
        self.motion, self.laser, self.filt = motion, laser, filt
        self.rng = np.random.default_rng(seed)
        self.global_init()

    resets = 0  # full resets so far

    def global_init(self):  # no idea where we are: particles all over the free map
        n = self.filt.max_particles
        self.p = self.field.random_poses(n, self.rng)   # (n, 3): x, y, yaw
        self.w = np.full(n, 1 / n)
        self.w_slow = self.w_fast = 0.0
        self.odom = None    # odometry at the last update
        self.updates = 0
        self.injected = 0   # random particles added at the last resample
        self.match = 0.0    # fraction of beams that land on a wall from the estimate (last update)
        self.beams = None   # (ranges, angles) used at the last update
        self.armed = False  # the cluster has been tight since the last reset: we thought we knew where we were
        self.recent = []    # match of the last updates since armed
        self.matches = []   # match of the last updates while the cluster was tight
        self.reset_why = None   # set when the last update reset the population

    def reset(self, why):
        # Very lost: start over with particles all over the map. The odometry
        # reference is kept, the next update moves them by what we drove.
        keep = self.odom, self.updates, self.resets, self.beams, self.match
        self.global_init()
        self.odom, self.updates, self.resets, self.beams, self.match = keep
        self.resets += 1
        self.reset_why = why
        self.clusters = self.cluster()

    # Main entry, call it with every new scan
    def update(self, odom, ranges, angles, range_min, range_max):
        # odom: (x, y, yaw) noisy odometry; ranges / angles: the scan (angles in the laser frame)
        # -> True if the filter ran (the robot moved enough, or first scan)
        if self.odom is not None:
            delta = (odom[0] - self.odom[0], odom[1] - self.odom[1], float(wrap(odom[2] - self.odom[2])))
            if abs(delta[0]) <= self.filt.update_min_d and abs(delta[1]) <= self.filt.update_min_d \
                    and abs(delta[2]) <= self.filt.update_min_a:
                return False
            self.move(delta, self.odom[2])
        self.odom = odom
        self.sense(ranges, angles, range_min, range_max)
        self.updates += 1
        if self.updates % self.filt.resample_interval == 0:
            self.resample()
        self.clusters = self.cluster()
        self.match = self.match_at(self.estimate)
        self.reset_why = None
        self.check_lost()
        return True

    # 5. Reset
    def check_lost(self):
        # Before we were ever localized there is nothing to judge (the
        # population is spread out already). After that:
        #   fast: the scan suddenly stops fitting (kidnapped). Checked even when
        #     the cluster spreads out: after a kidnap it diffuses instead of
        #     staying tight, and only the slow random particles would save us
        #   slow: a tight cluster where the scan keeps fitting badly (wrong
        #     place). Only tight updates: a cluster that widens for a moment
        #     has a poor mean and would look wrong for a while
        f = self.filt
        tight = self.spread()[1] < f.reset_tight
        self.armed = self.armed or tight
        if not self.armed:
            return
        self.recent = (self.recent + [self.match])[-f.reset_fast_n:]
        self.matches = (self.matches + [self.match])[-f.reset_slow_n:] if tight else []
        fast = self.recent
        if len(fast) == f.reset_fast_n and np.mean(fast) < f.reset_fast:
            self.reset(f"scan stopped fitting the map ({np.mean(fast):.2f} of the beams over {f.reset_fast_n} updates)")
        elif len(self.matches) == f.reset_slow_n and np.mean(self.matches) < f.reset_slow:
            self.reset(f"scan fits the map badly ({np.mean(self.matches):.2f} of the beams over {f.reset_slow_n} updates)")

    def match_at(self, pose):
        # Absolute check of a pose: fraction of the beams whose endpoint lands
        # within match_dist of a wall. Weights are only relative (the best of a
        # bad bunch still gets weight 1), this says if the scan fits the map.
        r, a = self.beams
        if len(r) == 0:
            return 0.0
        x, y, yaw = pose
        lx, ly = x + self.laser_x * math.cos(yaw), y + self.laser_x * math.sin(yaw)
        z = self.field.distance(lx + r * np.cos(yaw + a), ly + r * np.sin(yaw + a))
        return float((z < self.filt.match_dist).mean())

    # 1. Motion
    def move(self, delta, old_yaw):
        # The odometry change as turn (rot1), drive straight (trans), turn
        # (rot2); each particle does the same in its own frame, with noise.
        a = self.motion
        dx, dy, dyaw = delta
        trans = math.hypot(dx, dy)
        rot1 = 0.0 if trans < 0.01 else float(wrap(math.atan2(dy, dx) - old_yaw))   # no bearing when turning in place
        rot2 = float(wrap(dyaw - rot1))
        # backwards driving counts like forwards for the noise (rot1 ~ pi otherwise)
        rot1_n = min(abs(rot1), abs(wrap(rot1 - math.pi)))
        rot2_n = min(abs(rot2), abs(wrap(rot2 - math.pi)))

        n = len(self.p)
        noise = self.rng.standard_normal((3, n))
        r1 = rot1 - noise[0] * math.sqrt(a.alpha1 * rot1_n ** 2 + a.alpha2 * trans ** 2)
        t = trans - noise[1] * math.sqrt(a.alpha3 * trans ** 2 + a.alpha4 * (rot1_n ** 2 + rot2_n ** 2))
        r2 = rot2 - noise[2] * math.sqrt(a.alpha1 * rot2_n ** 2 + a.alpha2 * trans ** 2)

        heading = self.p[:, 2] + r1
        self.p[:, 0] += t * np.cos(heading)
        self.p[:, 1] += t * np.sin(heading)
        self.p[:, 2] = wrap(heading + r2)

    # 2. Laser
    def sense(self, ranges, angles, range_min, range_max):
        L = self.laser
        ranges = np.asarray(ranges, float)
        angles = np.asarray(angles, float)
        step = max(1, (len(ranges) - 1) // (L.max_beams - 1))
        r, a = ranges[::step], angles[::step]
        # AMCL has no min range: short readings count as max range, and max
        # range readings (nothing hit) are skipped, as are NaN
        r = np.where(r <= range_min, range_max, r)
        keep = np.isfinite(r) & (r < range_max)
        r, a = r[keep], a[keep]
        self.beams = (r, a)

        x, y, yaw = self.p[:, 0:1], self.p[:, 1:2], self.p[:, 2:3]
        lx = x + self.laser_x * np.cos(yaw)     # laser position for each particle
        ly = y + self.laser_x * np.sin(yaw)
        z = self.field.distance(lx + r * np.cos(yaw + a), ly + r * np.sin(yaw + a))     # (n, beams)

        pz = L.z_hit * np.exp(-z * z / (2 * L.sigma_hit ** 2)) + L.z_rand / range_max
        # AMCL's ad-hoc combination: sum of cubes instead of the product, so a
        # few bad beams don't kill a good particle ("works well, though...")
        self.w = self.w * (1.0 + (pz ** 3).sum(1))

        total = self.w.sum()
        if total <= 0:
            self.w[:] = 1 / len(self.w)
            return
        w_avg = total / len(self.w)
        self.w /= total
        # running averages of how well the particles explain the scans
        self.w_slow = w_avg if self.w_slow == 0 else self.w_slow + self.filt.alpha_slow * (w_avg - self.w_slow)
        self.w_fast = w_avg if self.w_fast == 0 else self.w_fast + self.filt.alpha_fast * (w_avg - self.w_fast)

    # 3. Resampling
    def resample(self):
        f = self.filt
        m = f.max_particles
        # recovery: when the recent weights (fast) drop below the usual (slow),
        # each new particle is a random one with probability w_diff
        w_diff = max(0.0, 1.0 - self.w_fast / self.w_slow) if self.w_slow > 0 else 0.0

        # Both lay the particles on a wheel, each one taking a slice as wide as
        # its weight, and pick where pointers land:
        #   roulette: independent spins (AMCL). A particle with weight w is
        #     copied w * n times on average, but by chance more or fewer.
        #   low variance: one spin of n equally spaced pointers. Each particle
        #     is copied w * n times give or take one, so less diversity is lost.
        # m candidates are drawn; KLD then keeps the first n of them, which is
        # the same as AMCL drawing one at a time until it has enough.
        roulette = f.resampler == "roulette"
        pointers = self.rng.uniform(size=m) if roulette else (self.rng.uniform() + np.arange(m)) / m
        wheel = np.cumsum(self.w)
        idx = np.minimum(np.searchsorted(wheel, pointers * wheel[-1], side="right"), len(self.w) - 1)
        new = self.p[idx]
        rand = self.rng.uniform(size=m) < w_diff
        if rand.any():
            new[rand] = self.field.random_poses(int(rand.sum()), self.rng)
        if w_diff > 0:
            self.w_slow = self.w_fast = 0.0     # AMCL: reset, so it doesn't spiral into all random

        n = self.kld_count(new) if (f.adaptive and roulette) else m
        self.p = new[:n]
        self.w = np.full(n, 1 / n)
        self.injected = int(rand[:n].sum())

    def kld_limit(self, k):
        # pf_resample_limit: particles needed so that, with k bins occupied, the
        # particle set is within pf_err of the true distribution (Wilson-Hilferty
        # approximation of the chi-square quantile). k: array of bin counts.
        f = self.filt
        k = np.asarray(k, float)
        b = 2 / (9 * np.maximum(k - 1, 1))
        x = 1 - b + np.sqrt(b) * f.pf_z
        n = np.ceil((k - 1) / (2 * f.pf_err) * x ** 3)
        n = np.where(k <= 1, f.max_particles, n)    # AMCL: one bin -> max
        return np.clip(n, f.min_particles, f.max_particles)

    def kld_count(self, candidates):
        # AMCL adds particles one by one and stops as soon as the count passes
        # the limit for the bins seen so far. Same here, on the drawn candidates:
        # k[i] = distinct bins among the first i + 1
        keys = self.bin_keys(candidates)
        flat = (keys[:, 0] * 100003 + keys[:, 1]) * 64 + keys[:, 2]
        _, first = np.unique(flat, return_index=True)
        new_bin = np.zeros(len(flat), np.int64)
        new_bin[first] = 1
        k = np.cumsum(new_bin)
        count = np.arange(1, len(flat) + 1)
        over = np.nonzero(count > self.kld_limit(k))[0]
        return int(over[0] + 1) if len(over) else len(flat)

    # 4. Estimate
    @property
    def n_yaw(self):
        return int(round(2 * np.pi / self.filt.cluster_yaw))

    def bin_keys(self, p):  # (n, 3) poses -> (n, 3) int bins of 0.5 m x 0.5 m x 10 deg
        f = self.filt
        return np.column_stack([np.floor(p[:, 0] / f.cluster_xy), np.floor(p[:, 1] / f.cluster_xy),
                                np.floor((p[:, 2] + np.pi) / f.cluster_yaw) % self.n_yaw]).astype(np.int64)

    def cluster(self):
        # Bins of 0.5 m x 0.5 m x 10 deg; touching bins (26 neighbours) are one
        # cluster. -> clusters, heaviest first
        n_yaw = self.n_yaw
        keys = self.bin_keys(self.p)
        bins, inv = np.unique(keys, axis=0, return_inverse=True)
        inv = inv.ravel()
        index = {tuple(b): i for i, b in enumerate(bins)}
        label = np.full(len(bins), -1)
        n_clusters = 0
        for start in range(len(bins)):
            if label[start] >= 0:
                continue
            label[start] = n_clusters
            queue = deque([start])
            while queue:
                bx, by, bt = bins[queue.popleft()]
                for dx in (-1, 0, 1):
                    for dy in (-1, 0, 1):
                        for dt in (-1, 0, 1):
                            j = index.get((bx + dx, by + dy, (bt + dt) % n_yaw))
                            if j is not None and label[j] < 0:
                                label[j] = n_clusters
                                queue.append(j)
            n_clusters += 1

        lab = label[inv]
        out = []
        for c in range(n_clusters):
            m = lab == c
            w, p = self.w[m], self.p[m]
            ws = w.sum()
            mx, my = (w @ p[:, 0]) / ws, (w @ p[:, 1]) / ws
            yaw = math.atan2(w @ np.sin(p[:, 2]), w @ np.cos(p[:, 2]))
            d = p[:, :2] - [mx, my]
            out.append(Cluster(float(ws), float(mx), float(my), yaw, (d.T * w) @ d / ws, int(m.sum())))
        return sorted(out, key=lambda c: -c.weight)

    @property
    def estimate(self):     # (x, y, yaw) of the heaviest cluster
        c = self.clusters[0]
        return c.x, c.y, c.yaw

    def pose_now(self, odom):
        # the estimate is for the odometry at the last update; add what the
        # odometry says we moved since, so the pose is fresh on every tick
        x, y, yaw = self.estimate
        if self.odom is None:
            return x, y, yaw
        ox, oy, oyaw = self.odom
        dx, dy = odom[0] - ox, odom[1] - oy
        c, s = math.cos(yaw - oyaw), math.sin(yaw - oyaw)   # odometry frame -> map frame
        return x + c * dx - s * dy, y + s * dx + c * dy, float(wrap(yaw + odom[2] - oyaw))

    def spread(self):   # (weight, std in m) of the heaviest cluster
        c = self.clusters[0]
        return c.weight, math.sqrt(max(np.linalg.eigvalsh(c.cov).max(), 0.0))

    @property
    def converged(self):    # AMCL's test: every particle within converged_dist of the (plain) mean
        mean = self.p[:, :2].mean(0)
        return bool((np.abs(self.p[:, :2] - mean) <= self.filt.converged_dist).all())

    def particles(self, opacity, max_n=None):
        # for WebGUI.showParticles: [[x, y, yaw, opacity], ...]. The GUI uses the
        # 4th value as the dot's opacity, not as a weight (weights ~1/n were
        # invisible); max_n draws a random subset to keep the browser light
        p = self.p
        if max_n and len(p) > max_n:
            p = p[self.rng.choice(len(p), max_n, replace=False)]
        return np.column_stack([p, np.full(len(p), opacity)]).tolist()
