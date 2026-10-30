# Map of the parked row, built while the car drives past it, and from it the
# parked cars, how they are parked and a free space where we fit.
#
# Everything is kept in the row frame: origin where the scan started, u along
# the street, v to its left. The row is on the right, v < 0.
#
# 0. street: the car may start crooked, so its heading is not the street's.
#    Whatever the parking type, the parked cars' edges facing the street have
#    their midpoints on a line along it (parallel: their sides, bays: their
#    bumpers), so that line, from a first look standing still, gives u.
#
# 1. map: every laser hit placed with the pose at its own stamp, kept once per 5 cm cell
# 2. cars: hits on the right grouped when closer than 0.5 m; small groups
#    (lamp posts) are dropped
# 3. each car gets the rectangle that best hugs what is seen of it, which gives
#    the angle of the face looking at the street. The lasers only see one or two faces,
#    so the rectangle is not the whole car, only its direction is trusted.
# 4. type: faces tilted more than 10 deg from the street -> angled; otherwise
#    faces longer than 3.5 m are car sides (parallel) and shorter ones are
#    bumpers (perpendicular, "en bateria")
# 5. spot: first gap ahead of the start between neighbours, along their faces,
#    that fits our car with margin and has nothing inside. Ready once the side
#    laser has passed its far end, so that end is really seen and not just hidden.
#    The lidar sees it whole from before: a parallel spot is ready just before
#    the car reaches where the parking pattern starts.
#    A parallel spot may have one neighbour only (first or last of the row): a
#    virtual car is put a normal gap (8.6 m, the line world's) beyond the first
#    and the last car, so the same two-neighbour check finds it if that stretch
#    is empty. The planner gets the virtual car as a wall.
# 6. goal: where the odom point must end. Parallel: same heading as the
#    street, inner side just behind the neighbours' faces. Bays: bumper in line
#    with theirs, nose out (reverse in) or nose in, the planner picks. The car
#    is assumed to drive along +u while scanning.
# 7. walls the lasers cannot see (0.5 m high) but a real street has: a kerb
#    just behind the spot, the street's other edge, and the two ends of the
#    stretch we have scanned, beyond which we know nothing.

import math
from dataclasses import dataclass, field
import numpy as np
from scipy.sparse import coo_matrix
from scipy.spatial import cKDTree
from scipy.sparse.csgraph import connected_components
from car import CAR
from sensors import to_world, wrap


@dataclass(frozen=True)
class ScanSettings:
    cell: float = 0.05  # m, map resolution
    link: float = 0.5   # m, hits closer than this belong to the same object
    min_points: int = 10
    min_size: float = 1.0   # m, groups smaller than this are posts, not cars
    min_face: float = 1.2   # m, face a neighbour must show to bound a gap (far cars are only seen in bits)
    near: float = 0.5   # m, only hits at v < -near count as the row
    max_depth: float = 12.0     # m, nor further than this
    step: float = math.radians(1)   # rectangle fit angle step
    closeness: float = 0.05     # m, floor of the fit's distances (d0 in the paper)
    angled: float = math.radians(10)    # tilt from which the row is angled
    side: float = 3.5   # m, faces longer than this are car sides
    parallel_margin: float = 1.2    # m, gap a parallel spot needs over our length
    bay_margin: float = 0.8     # m, gap a bay needs over our width
    inset: float = 0.15     # m, parallel: our inner side behind the neighbours' faces
    clear: float = 0.2  # m, the free check ignores hits this close to the spot's edges
    lane: float = 6.5   # m, street width assumed from the row: the road edge is not seen
    seen_past: float = 1.0  # m, the side laser must pass the far end of a gap by this much
    lone_gap: float = 8.6   # m, parallel: a virtual car this far past the first and the last car
    seen_past_lidar: float = -2.7   # m, the lidar sees it from before: a parallel spot is ready where
                                    # braking (~1.7 m) leaves us at PATTERN's start, nothing to back up
    kerb: float = 0.4   # m, from the deepest goal corner to the kerb we assume behind it
    behind: float = 6.0     # m, street we allow behind where the scan started
    ahead: float = 1.0  # m, and past our front bumper where we stopped, or to the far end of the car past the gap
    past_beyond: float = 0.5    # m, plus this: its rounded end is seen short (the street goes on anyway)


SCAN = ScanSettings()


@dataclass
class Parked:
    points: np.ndarray  # (N, 2), row frame
    tilt: float     # rad, face looking at the street, from u, in (-45, 45] deg
    lo: float = 0.0     # m, extent along the face direction
    hi: float = 0.0
    face: float = 0.0   # m, offset of the street face along its normal
    virtual: bool = False   # put there by us: a lone car's other neighbour


@dataclass
class Spot:
    kind: str   # "parallel", "perpendicular" or "angled"
    tilt: float     # rad, direction of the faces
    face: float     # m, offset of the faces line along its normal (towards the street)
    lo: float   # m, gap along the faces
    hi: float
    goals: list     # [(u, v, heading)] for the odom point, preferred first
    entries: list   # for each goal, gear of a last straight into the bay (0: none, parallel)
    ready: bool     # far end seen from beside it
    edge: float     # m, v of the street edge we assume: the road edge itself is not seen
    beyond: float   # m, u of the far end of the car past the gap: the street goes on at least that far
    fences: list = field(default_factory=list)  # virtual neighbours as walls, [(lo, hi)] along the faces

    @property
    def width(self):
        return self.hi - self.lo


def axes(tilt):
    return np.array([math.cos(tilt), math.sin(tilt)]), np.array([-math.sin(tilt), math.cos(tilt)])


# Direction in (-45, 45] deg of the rectangle that best hugs the points: for
# every angle, how close each point is to its nearest edge, summed as 1 / d
def face_tilt(points):
    best, best_score = 0.0, -1.0
    for a in np.arange(0, math.pi / 2, SCAN.step):
        e1, e2 = axes(a)
        c1, c2 = points @ e1, points @ e2
        d1 = np.minimum(c1.max() - c1, c1 - c1.min())
        d2 = np.minimum(c2.max() - c2, c2 - c2.min())
        score = np.sum(1 / np.maximum(np.minimum(d1, d2), SCAN.closeness))
        if score > best_score:
            best, best_score = a, score
    return best - math.pi / 2 if best > math.pi / 4 else best


class Scanner:
    def __init__(self, pose):
        self.origin = pose  # (x, y, yaw) world, where u = v = 0
        self.cells = set()  # occupied cells, (i, j) = round(row / cell)
        self.last = {}  # laser (or lidar) name -> stamp already added
        self.lidar = False  # the map comes from the lidar
        self.cars = []
        self.kind = None
        self.spot = None

    # World (N, 2) or a single (x, y, yaw) -> row frame, and back
    def to_row(self, points):
        x0, y0, yaw0 = self.origin
        c, s = math.cos(yaw0), math.sin(yaw0)
        d = np.atleast_2d(points)[:, :2] - (x0, y0)
        return np.c_[d[:, 0] * c + d[:, 1] * s, -d[:, 0] * s + d[:, 1] * c]

    def pose_to_row(self, pose):
        (u, v), = self.to_row(pose[:2])
        return u, v, wrap(pose[2] - self.origin[2])

    def to_world(self, points):
        return to_world(np.atleast_2d(points), self.origin)

    def pose_to_world(self, pose):
        (x, y), = self.to_world(pose[:2])
        return x, y, wrap(pose[2] + self.origin[2])

    @property
    def points(self):
        if not self.cells:
            return np.empty((0, 2))
        return np.array(list(self.cells), dtype=float) * SCAN.cell

    # Adds the scans that are new since the last call
    def add(self, sensors):
        self.lidar = "lidar" in sensors.names
        for name in sensors.names:
            scan = sensors.scan(name)
            if scan is None or scan[1] == self.last.get(name):
                continue
            points, stamp = scan
            self.last[name] = stamp
            pose = sensors.pose_at(stamp)
            if pose is None or not len(points):
                continue
            row = self.to_row(to_world(points, pose))
            self.cells.update(map(tuple, np.round(row / SCAN.cell).astype(int)))

    # Direction of the street (rad, row frame, within +-90 deg of u) from the
    # parked cars on the right: the line through the midpoints of the edges they
    # turn to the street (the edge whose outside faces left, +v). None with fewer
    # than two cars: one far car is seen only in part, and its edge was 10 deg off.
    def street(self):
        mids = []
        for car in self.find_cars():
            e1, n = axes(car.tilt)
            a, b = car.points @ e1, car.points @ n
            a_mid, b_mid = (a.min() + a.max()) / 2, (b.min() + b.max()) / 2
            sides = [(a_mid * e1 + b.max() * n, n, e1), (a_mid * e1 + b.min() * n, -n, e1),
                     (a.max() * e1 + b_mid * n, e1, n), (a.min() * e1 + b_mid * n, -e1, n)]
            mids.append(max(sides, key=lambda side: side[1][1])[0])
        if len(mids) < 2:
            return None
        m = np.array(mids)
        d = np.linalg.svd(m - m.mean(axis=0))[2][0]    # total least squares line
        angle = math.atan2(d[1], d[0])
        return wrap(angle + math.pi) if abs(angle) > math.pi / 2 else angle

    # Groups the row hits into parked cars
    def find_cars(self):
        p = self.points
        p = p[(p[:, 1] < -SCAN.near) & (p[:, 1] > -SCAN.max_depth)]
        if len(p) < SCAN.min_points:
            return []
        pairs = cKDTree(p).query_pairs(SCAN.link, output_type="ndarray")
        graph = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(len(p), len(p)))
        _, labels = connected_components(graph, directed=False)
        cars = []
        for label in np.unique(labels):
            group = p[labels == label]
            size = np.ptp(group, axis=0).max()
            if len(group) >= SCAN.min_points and size >= SCAN.min_size:
                cars.append(Parked(group, float(face_tilt(group))))
        return cars

    # Re-reads the map. car_pose is the car now, in the world, to know what the
    # side laser has already passed. Returns the spot (or None).
    def analyse(self, car_pose):
        self.cars = self.find_cars()
        self.spot = None
        if not self.cars:
            return None

        # Type, from the whole row, then every car measured on the same axes
        tilt = float(np.median([c.tilt for c in self.cars]))
        e1, n = axes(tilt)
        for c in self.cars:
            along = c.points @ e1
            c.lo, c.hi, c.face = float(along.min()), float(along.max()), float((c.points @ n).max())
        if abs(tilt) > SCAN.angled:
            self.kind = "angled"
        elif np.median([c.hi - c.lo for c in self.cars]) > SCAN.side:
            self.kind = "parallel"
        else:
            self.kind = "perpendicular"

        # First gap that fits and is empty
        body = CAR.body
        if self.kind == "parallel":
            need, depth = body.length + SCAN.parallel_margin, 2 * body.half_width
        else:
            need, depth = 2 * body.half_width + SCAN.bay_margin, body.length
        cars = sorted(self.cars, key=lambda c: c.lo)
        if self.kind == "parallel":
            length = float(np.median([c.hi - c.lo for c in cars]))
            first, last = cars[0], cars[-1]
            cars = ([self.virtual(first.lo - SCAN.lone_gap - length, first.lo - SCAN.lone_gap, first)] + cars
                    + [self.virtual(last.hi + SCAN.lone_gap, last.hi + SCAN.lone_gap + length, last)])
        p = self.points
        along, normal = p @ e1, p @ n
        car_u = self.pose_to_row(car_pose)[0]
        for a, b in zip(cars, cars[1:]):
            lo, hi = a.hi, b.lo
            if hi - lo < need or min(c.hi - c.lo for c in (a, b) if not c.virtual) < SCAN.min_face:
                continue
            face = (a.face + b.face) / 2
            # Only gaps the side laser sweeps whole: not behind the start
            if (lo * e1 + face * n)[0] < 0:
                continue
            inside = ((along > lo + SCAN.clear) & (along < hi - SCAN.clear)
                      & (normal < face - SCAN.clear) & (normal > face - depth + SCAN.clear))
            if inside.sum() > 2:
                continue
            u_end = (hi * e1 + face * n)[0]     # far end of the gap, on the street
            # a virtual end is not there to be seen: stop where the pattern starts, as with the lidar
            past = SCAN.seen_past_lidar if (self.lidar or b.virtual) and self.kind == "parallel" else SCAN.seen_past
            edge = max(a.points[:, 1].max(), b.points[:, 1].max()) + SCAN.lane
            beyond = (b.hi * e1 + face * n)[0] + SCAN.past_beyond
            self.spot = Spot(self.kind, tilt, float(face), float(lo), float(hi), *self.goals(tilt, face, lo, hi),
                             bool(car_u > u_end + past), float(edge), float(beyond),
                             [(c.lo, c.hi) for c in (a, b) if c.virtual])
            break
        return self.spot

    # A parked car we assume, between along lo and hi, in line with a real one
    @staticmethod
    def virtual(lo, hi, like):
        e1, n = axes(like.tilt)
        along = np.linspace(lo, hi, 20)
        return Parked(np.outer(along, e1) + like.face * n, like.tilt, lo, hi, like.face, True)

    # Walls for the planner, segments ((u0, v0), (u1, v1)), with the car now at car_pose (world)
    def walls(self, car_pose):
        spot = self.spot
        u0, u1 = -SCAN.behind, max(self.pose_to_row(car_pose)[0] + CAR.body.front + SCAN.ahead, spot.beyond)
        corners = [self.corners(goal) for goal in spot.goals]
        kerb = min(c[1] for g in corners for c in g) - SCAN.kerb
        edge = spot.edge
        walls = [((u0, edge), (u1, edge)), ((u0, kerb), (u1, kerb)), ((u0, kerb), (u0, edge)), ((u1, kerb), (u1, edge))]
        e1, n = axes(spot.tilt)
        for lo, hi in spot.fences:     # a virtual car's outline, as deep as ours
            c = [tuple(a * e1 + b * n) for a, b in ((lo, spot.face), (hi, spot.face), (hi, spot.face - 2 * CAR.body.half_width), (lo, spot.face - 2 * CAR.body.half_width))]
            walls += list(zip(c, c[1:] + c[:1]))
        return walls

    @staticmethod
    def corners(pose):
        u, v, h = pose
        c, s = math.cos(h), math.sin(h)
        return [(u + x * c - y * s, v + x * s + y * c) for x, y in CAR.body.corners()]

    # Odom point poses (u, v, heading) to end at, preferred first, and the gear
    # each is entered with along the bay (nose out: reversing in, -1)
    def goals(self, tilt, face, lo, hi):
        body = CAR.body
        e1, n = axes(tilt)
        mid = (lo + hi) / 2
        if self.kind == "parallel":
            centre = mid * e1 + (face - SCAN.inset - body.half_width) * n
            headings = [tilt]
        else:
            centre = mid * e1 + (face - body.length / 2) * n
            out = math.atan2(n[1], n[0])    # nose to the street: reversed in
            headings = [out, wrap(out + math.pi)]
            if self.kind == "angled":
                headings.sort(key=abs)  # the way the bays lean: the one less turned from the street first
        goals, entries = [], []
        for h in headings:
            entries.append(0 if self.kind == "parallel" else (-1 if h == out else 1))
            u, v = centre - body.centre * np.array([math.cos(h), math.sin(h)])
            goals.append((float(u), float(v), float(h)))
        return goals, entries
