"""Layouts of BELT from panels of equal area shaped as squares, rhombi and other parallelograms (Sections 4-6, Appendix A).
Usage: python layout.py angles | best | sides | sizes | density | free | check | ceiling | csv FILE        each takes under a minute on 8 cores, "angles" about three

A panel faces the Sun. Its base lies along the orbit as seen from the Sun, the other side leans by "lean" = 90 degrees minus the
acute angle. Seen from the Sun, an orbit is an ellipse, and neighbours of one orbit come closest at the ends of its long axis.
There a panel turns about the line to the Sun by up to "turn" = A cos^2 u, so that the slanted edges of neighbours move apart, and
panels stand almost edge to edge. A turned panel takes a wider strip, but at the ends of the long axis the strips are wider apart.

The rules are those of model/panel.hpp of the simulator, written independently: without light pressure both give the same number of panels.
They are conservative: the angle between sunlight and the normal to the orbit never exceeds q + 23.72 degrees, any relative position of
the orbits is allowed, and so is a ray from any point of the solar disk. "check" tests them with true panels on true orbits.
data/orbit_shifts.npz: how light pressure shifts the orbits over a year, 64 dates from perihelion, every 8 km of altitude, from the
simulator, for several densities in g/m2 and shares of deflected light in %."""
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

R, D = 6378.137, np.pi / 180
TOP = (1.5 * np.sqrt(398600.4418) * 1.08262668e-3 * R**2 * 365.2422 * 86400 / (2 * np.pi)) ** (2 / 7)
DELTA, ALPHA = 23.72 * D, 0.272 * D  # largest angle of the Sun from the mean direction, radius of its disk
LOWEST, HIGHEST, GAP = 1442.0, 2429.0, 0.001  # km, km, free gap as a share of the side of the square of equal area
FLUX, REFLECTED = 1.361e-6, 0.0618 / 7.851909  # PW per km2 of direct light, PW per million km2 of light reflected by Earth
tilt = lambda h: np.arcsin(((R + h) / TOP) ** 3.5)  # inclination less 90 degrees
minor = lambda h: (R + h) * np.cos(tilt(h) + DELTA)
END = np.cos(tilt(2430.0) + DELTA)
np.seterr(all="ignore")  # macOS Accelerate reports false overflows in matrix products
TX, TY = ALPHA / END, ALPHA / END + ALPHA  # for a ray from the edge of the Sun the tangent and the normal of an orbit in the sky turn by up to
SHIFTS = np.load(Path(__file__).parent / "data" / "orbit_shifts.npz")
TILTS, PLACES = np.linspace(0, 1, 11)[:, None], np.linspace(0, np.pi / 2, 31)[None, :]


def sides(area, angle, ratio):
    """Base, height and lean of a parallelogram. "ratio" is the base divided by the slanted side."""
    slanted = np.sqrt(area / (ratio * np.sin(angle * D)))
    return ratio * slanted, slanted * np.sin(angle * D), max(90 - angle, 1e-7) * D


class Panel:
    """Room that a panel needs. s2 is the squared sine of the angle between sunlight and the normal to the orbit, g = cos^2 u."""

    def __init__(self, area, angle, ratio):
        self.base, self.height, self.lean = sides(area, angle, ratio)
        self.gap, self.slanted = GAP * area**0.5, self.height / np.cos(self.lean)

    def turn(self, chord, half, s2):
        """The smallest amplitude of the turn that keeps neighbours apart all along the orbit, nan if there is none.
        chord: distance between neighbours in space, half: half of the angle between them, seen from Earth."""
        g = np.linspace(0, 1, 41)
        s2 = np.atleast_1d(s2)[:, None]
        k = half * np.sqrt(1 - s2) / (1 - s2 * g)  # the orbit curves, so neighbours lean to each other
        need = self.base * np.cos(self.lean) * (1 + (k + TX) ** 2 / 2) + self.slanted * (k + TY * np.sqrt(g)) + self.gap
        slack = np.arccos(need / (chord * np.sqrt(1 - s2 * g)))
        turn = np.maximum(self.lean - slack, 0)
        turn = np.where(turn[:, 0] > 1e-12, np.nan, (turn[:, 1:] / g[1:]).max(1))
        return np.where((turn[:, None] * g <= self.lean + slack).all(1), turn, np.nan)

    def spacing(self, h):
        """The smallest distance between neighbours that works for all dates."""
        a, s2 = R + h, np.sin(tilt(h) + DELTA) ** 2
        fits = lambda c: not np.isnan(self.turn(c, np.arcsin(c / 2 / a), s2)[0])
        low, high = 1.01 * self.base, 1.01 * self.base + 3 * self.slanted
        if fits(low):
            return low
        for _ in range(24):
            m = (low + high) / 2
            low, high = (low, m) if fits(m) else (m, high)
        return high

    def strip(self, f, radius):
        """How far panels with the turn f reach outwards and inwards from their orbit. radius: of its curvature in the sky."""
        c, s, up, down = np.cos(f), np.sin(f), 0, 0
        for i in (-1, 1):
            x0 = (i * self.base + self.height * np.tan(self.lean)) / 2
            x, y = abs(x0 * c - self.height / 2 * s), abs(self.height / 2 * c + x0 * s)
            z, w = y + x * TX + y * TY**2 / 2, x + y * TY
            down = np.maximum(down, z)
            up = np.maximum(up, z + w * w / (radius + z + np.sqrt((radius + z) ** 2 + w * w)))
        return up, down


class Shifts:
    """Orbits shifted by light pressure, seen from the Sun. Outlines are interpolated between altitudes 2 km apart."""

    saved = {}

    def __init__(self, density, deflected=30):
        name = f"{density}_{deflected}"
        self.sun, self.h, self.x, self.y, self.sway = (SHIFTS[k].astype(float) for k in ("sun", "h", "x" + name, "y" + name, "sway" + name))
        s = self.sun
        ex = np.stack([-s[:, 1], s[:, 0], 0 * s[:, 0]], 1) / np.hypot(s[:, 0], s[:, 1])[:, None]
        ey = np.cross(s, ex)
        t = 2 * np.pi * np.arange(48) / 48
        self.sky = np.cos(t)[None, :, None] * ex[:, None] + np.sin(t)[None, :, None] * ey[:, None]
        self.nodes = self.saved.setdefault(name, {})

    def at(self, h):
        i = int(np.clip(np.searchsorted(self.h, h, "right") - 1, 0, len(self.h) - 2))
        w = (h - self.h[i]) / (self.h[i + 1] - self.h[i])
        x, y = (v[i] + w * (v[i + 1] - v[i]) for v in (self.x, self.y))
        return x, y, np.hypot(x, y).max(), self.sway[min(i + (w > 0), len(self.h) - 1)]

    def node(self, i, j):
        """Distance to the edge of the orbit in every direction with the shift and without it, for the middle and two edges of the Sun."""
        if (i, j) in self.nodes:
            return self.nodes[i, j]
        h = self.h[i] + (self.h[i + 1] - self.h[i]) * j / 4
        x, y, *_ = self.at(h)
        s, sky, a = self.sun, self.sky, R + h
        si = np.sin(tilt(h))
        co = np.sqrt(1 - si * si)
        to_sun, along = co * s[:, 0] - si * s[:, 2], si * s[:, 0] + co * s[:, 2]
        q, p = co * sky[..., 0] - si * sky[..., 2], si * sky[..., 0] + co * sky[..., 2]
        out, plain = [], []
        for c, g in ((1, 0), (np.cos(ALPHA), np.sin(ALPHA)), (np.cos(ALPHA), -np.sin(ALPHA))):
            off = q * c + to_sun[:, None] * g
            move = x[:, None] * (sky[..., 1] * c + s[:, 1:2] * g) + y[:, None] * (p * c + along[:, None] * g)
            out.append(a * (np.sqrt((1 - off**2) * (1 - x**2 - y**2)[:, None] + move**2) - move))
            plain.append(a * np.sqrt(1 - off**2))
        s2 = 1 - to_sun**2
        self.nodes[i, j] = np.array(out), np.array(plain), s2, np.maximum(0, 1 - q**2 / s2[:, None]) / (1 - q**2), q * to_sun[:, None] >= 0
        return self.nodes[i, j]

    def outline(self, h):
        x, y, e, sway = self.at(h)
        i = int(np.clip(np.searchsorted(self.h, h, "right") - 1, 0, len(self.h) - 2))
        w = (h - self.h[i]) / (self.h[i + 1] - self.h[i]) * 4
        j = int(np.clip(np.floor(w), 0, 3))
        A, B = self.node(i, j), self.node(i, j + 1)
        out, plain, s2, g = (p + (w - j) * (q - p) for p, q in zip(A[:4], B[:4]))
        return dict(a=R + h, x=x, y=y, e=e, sway=sway, out=out, plain=plain, s2=s2, g=g, dark=A[4] | B[4])


def ring(panel, h, shifts=None):
    """One orbit filled with panels: the edges of the strip that they sweep in the sky, for all angles of sunlight and all directions."""
    a, c = R + h, panel.spacing(h)
    half = np.arcsin(c / 2 / a)
    f = TILTS * (tilt(h) + DELTA)
    s2 = np.sin(f) ** 2
    line, g = a * np.sqrt(1 - s2 * np.sin(PLACES) ** 2), np.cos(PLACES) ** 2 / (1 - s2 * np.sin(PLACES) ** 2)
    turn = panel.turn(c, half, s2[:, 0])
    up, down = panel.strip(turn[:, None] * g, a * (1 - s2 * g) ** 1.5 / np.cos(f))
    sun = SHIFTS["sun"]
    r = dict(h=h, outer=line + up, inner=line - down, turn=panel.turn(c, half, 1 - (np.cos(tilt(h)) * sun[:, 0] - np.sin(tilt(h)) * sun[:, 2]) ** 2).max())
    e = 0
    if shifts:
        o = shifts.outline(h)
        e, l = o["e"], 1 - o["s2"][:, None] * o["g"]
        up, down = panel.strip(panel.turn(c, half, o["s2"])[:, None] * o["g"], a * l**1.5 / np.sqrt(1 - o["s2"][:, None]))
        r.update(o, up=up, down=down, clear=np.where(o["dark"], o["out"] - down, 1e9).min() + minor(h) - o["plain"].min())
    r["n"] = int(np.pi / half * (1 - e) + 0.001)  # neighbours are closest where the orbit is slowest
    return r


def room(low, high):
    """Free distance between the strips of two orbits in any relative position. The reserve is the one of the simulator:
    light pressure slowly turns the planes of the orbits, and they are not held exactly."""
    free = (high["inner"] - low["outer"]).min()
    if "x" in low:
        less = lambda key: (high[key] - low[key] - low["up"] - high["down"]).min()
        apart = np.hypot(high["x"] * high["a"] - low["x"] * low["a"], high["y"] * high["a"] - low["y"] * low["a"]).max()
        free += less("out") - less("plain") - 1.5 * high["sway"] * apart - 1.5e-4 * high["e"] * high["a"]
    return free


def layout(density=0, deflected=30, **shape):
    """The best of several highest orbits: near 2300 km light pressure shifts neighbours so differently that it may pay to start lower."""
    tops = (HIGHEST,) if not density else (HIGHEST, 2418, 2410, 2402, 2386, 2370, 2350, 2300) if deflected else (HIGHEST, *range(2400, 1699, -50))
    return max((fill(t, density=density, deflected=deflected, **shape) for t in tops), key=lambda rings: sum(r[1] for r in rings))


def fill(top, angle, ratio, side=1.0, density=0, deflected=30):
    """Orbits from the top down: list of (altitude, panels, largest turn in degrees, shift in km)."""
    shifts, panel = Shifts(density, deflected) if density else None, Panel(side**2, angle, ratio)
    step, rings, last = panel.height / 4, [], None

    def spare(h):
        """Free distance to the previous orbit beyond the needed gap and the orbit itself. Negative if the orbit does not fit."""
        less = minor(last["h"]) - minor(h) - 0.99 * panel.height if last else side
        if less < 0:
            return less, None
        r = ring(panel, h, shifts)
        clear = (r["clear"] if shifts else r["inner"].min()) - R - panel.gap
        return (min(clear, less), r) if clear < 0 or not last else (min(less, room(r, last) - panel.gap), r)

    while True:
        h, tried, high, lack = top, 0, None, 0
        if len(rings) > 1:  # start just above the place where the previous step would end
            h = max(LOWEST, top - max(0, 0.97 * (rings[-2][0] - rings[-1][0])))
            if spare(h)[0] >= 0:
                h = top
        while h > LOWEST and (found := spare(h))[0] < 0:
            high, lack = h, found[0]
            h -= step if tried > 8 or len(rings) < 2 else step / 6
            tried += 1
        if h <= LOWEST:
            return rings
        low, free, new = h, *found
        for i in range(30 if last and high else 0):  # raise the orbit until it nearly touches the previous one: false position with bisection
            if free < 1e-5 * side or high - low < 1e-5 * side:
                break
            m = (low + high) / 2 if i % 4 == 3 else low + (high - low) * np.clip(free / (free - lack) * 0.999, 0.001, 0.999)
            x, r = spare(m)
            if x >= 0:
                low, free, new = m, x, r
            else:
                high, lack = m, x
        last, top = new, low
        rings.append((top, last["n"], last["turn"] / D, last["e"] * last["a"] if shifts else 0))


def summary(task):
    rings = layout(**task)
    n = sum(r[1] for r in rings)
    area = task.get("side", 1.0) ** 2
    return dict(panels=n, orbits=len(rings), direct=n * area * FLUX, light=n * area * (FLUX + REFLECTED * 1e-6), turn=max((r[2] for r in rings), default=0),
                shift=max((r[3] for r in rings), default=0), top=rings[0][0] if rings else 0, low=rings[-1][0] if rings else 0,
                step=min((a[0] - b[0] for a, b in zip(rings, rings[1:])), default=0))


# Check with real parallelograms on real shifted orbits: random dates, places on the orbit, relative positions and rays
def path(shifts, h, day, turn):
    x, y, _, _ = shifts.at(h)
    x, y, a = x[day], y[day], R + h
    si = np.sin(tilt(h))
    co = np.sqrt(1 - si * si)
    e, w = np.hypot(x, y), np.arctan2(y, x)
    m = 2 * np.pi * turn - w
    E = m + e * np.sin(m)
    for _ in range(5):
        E -= (E - e * np.sin(E) - m) / (1 - e * np.cos(E))
    X, Y = np.array([0, 1.0, 0]), np.array([si, 0, co])
    place = lambda p, q: (p * np.cos(w) - q * np.sin(w))[:, None] * X + (p * np.sin(w) + q * np.cos(w))[:, None] * Y
    r, v = place(a * (np.cos(E) - e), a * np.sqrt(1 - e * e) * np.sin(E)), place(-np.sin(E), np.sqrt(1 - e * e) * np.cos(E))
    return r, v / np.linalg.norm(v, axis=1)[:, None], np.array([co, 0, -si]), e


def corners(shifts, panel, h, day, place, n):
    r, v, normal, e = path(shifts, h, day, place)
    s, c = shifts.sun[day], normal @ shifts.sun[day]
    towards = v @ s
    turn = panel.turn(2 * (R + h) * np.sin(np.pi / n) * (1 - shifts.at(h)[2]), np.pi / n, 1 - c * c)
    f = -turn * np.minimum(1, towards**2 / (1 - c * c))
    x = v - towards[:, None] * s
    x /= np.linalg.norm(x, axis=1)[:, None]
    y = np.cross(s, x) * np.sign(c)
    x, y = np.cos(f)[:, None] * x + np.sin(f)[:, None] * y, np.cos(f)[:, None] * y - np.sin(f)[:, None] * x
    return np.stack([r + (i * panel.base - j * panel.height * np.tan(panel.lean)) / 2 * x + j * panel.height / 2 * y for i, j in ((-1, -1), (-1, 1), (1, 1), (1, -1))], 1)


def distance(A, B):
    """Free gap between two convex quadrangles in the plane, negative if they overlap."""
    best = np.full(len(A), -1e9)
    for P in (A, B):
        for k in (0, 1):
            d = P[:, k + 1] - P[:, k]
            n = np.stack([-d[:, 1], d[:, 0]], -1) / np.linalg.norm(d, axis=1)[:, None]
            p, q = (np.einsum("nkj,nj->nk", Q, n) for Q in (A, B))
            best = np.maximum(best, np.maximum(p.min(1) - q.max(1), q.min(1) - p.max(1)))
    return best


def check(task, rounds=90, n=12000):
    side, density = task.get("side", 1.0), task.get("density", 0)
    panel, rings, rng = Panel(side**2, task["angle"], task["ratio"]), layout(**task), np.random.default_rng(3)
    shifts = Shifts(density or 300)
    if not density:
        shifts.x, shifts.y = 0 * shifts.x, 0 * shifts.y
    worst = [1e9, 1e9]
    size = 2 * (panel.base + panel.height * (1 + np.tan(panel.lean))) / (R + 2000) / (2 * np.pi)
    for i in range(rounds):
        j = (0, len(rings) - 2)[i % 2] if i < rounds // 3 else rng.integers(0, len(rings) - 1)
        day = int(rng.integers(0, 64) if i % 3 else rng.integers(25, 36))  # often close to the June solstice, half a year from perihelion
        (h1, n1, *_), (h2, n2, *_) = rings[j], rings[j + 1]
        s, u = shifts.sun[day], rng.random(n)
        t = rng.normal(size=(n, 3))
        t -= (t @ s)[:, None] * s
        ray = s * np.cos(0.2711 * D) + t / np.linalg.norm(t, axis=1)[:, None] * np.sin(0.2711 * D)  # edge of the solar disk
        ex = np.cross(ray, [0, 0, 1.0])
        ex /= np.linalg.norm(ex, axis=1)[:, None]
        ey = np.cross(ray, ex)
        flat = lambda P: np.stack([np.einsum("nkj,nj->nk", P, ex), np.einsum("nkj,nj->nk", P, ey)], -1)
        A = flat(corners(shifts, panel, h1, day, u, n1))
        for k in (1, 2):
            worst[0] = min(worst[0], distance(A, flat(corners(shifts, panel, h1, day, u + k / n1, n1))).min())
        worst[1] = min(worst[1], distance(A, flat(corners(shifts, panel, h2, day, u + rng.normal(0, size, n), n2))).min())
    return f"{task}: {len(rings)} orbits, smallest gap {1e3 * worst[0]:.1f} m along an orbit, {1e3 * worst[1]:.1f} m between orbits"


def ceiling(height=0.01, rings=None):
    """The most direct light that panels of any shape with this height across the orbit can take, PW, and the number of orbits.
    At the end of the short axis in June the rows of all orbits slide past each other in one strip between the shadow of Earth and the
    highest orbit. In any relative position they must not meet, so every row needs its own band as wide as the panel is high. At best
    a row fills its band without gaps, like a solid ring. The number of rings is whole. A ring that reaches the shadow does not fit."""
    h = np.linspace(1300, 2434.2, 20001)
    a = R + h
    b = a * np.cos(tilt(h) + (23.4393 + 0.2666) * D)  # June solstice, ray from the edge of the Sun
    n = rings or int((b[-1] - R) / height + 0.5)
    return 2 * np.pi * height * np.interp(b[-1] - height * np.arange(n), b, a).sum() * FLUX, n


def tallest(rings=1):
    """The largest height of a panel, km, with which this many orbits fit into the belt."""
    top = (R + 2434.2) * np.cos(tilt(2434.2) + (23.4393 + 0.2666) * D)
    return (top - R) / (rings - 0.5)


RHOMBUS = dict(angle=50.0, ratio=1.0)
if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "density"
    show = lambda t, r: print(t, f"{r['panels']} panels, {r['orbits']} orbits {r['low']:.0f}-{r['top']:.0f} km, step from {r['step']:.2f} km, direct {r['direct']:.2f} PW, with reflected light {r['light']:.2f} PW, turn {r['turn']:.0f} deg, shift {r['shift']:.0f} km", flush=True)
    tasks = {
        "angles": [dict(angle=float(a), ratio=1.0, density=d) for d in (0, 300) for a in (*range(20, 46, 2), *range(45, 60), *range(60, 91, 2))],
        "best": [dict(angle=float(a), ratio=1.0, side=s, density=d) for d in (0, 300) for a in range(46, 55) for s in (1.95, 2.0, 2.05, 2.1)],  # average over the sides
        "sides": [dict(angle=50.0, ratio=r, density=d) for d in (300, 0) for r in (1.2, 1, 1 / 1.4, 1 / 2, 1 / 3, 1 / 10)],
        "sizes": [dict(angle=50.0, ratio=r, side=s) for r in (1.0, 1 / 3) for s in (1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 15.0, 20.0, 30.0, 40.0, 50.0)],
        "density": [dict(RHOMBUS, density=d) for d in (0, 100, 200, 300, 500)],
        "free": [dict(RHOMBUS, density=d, deflected=0) for d in (100, 300, 1000)],
        "check": [dict(RHOMBUS, density=d) for d in (0, 100, 200, 300, 500)] + [dict(RHOMBUS, side=10.0), dict(RHOMBUS, side=50.0), dict(angle=50.0, ratio=1 / 3, density=300)],
    }
    if mode == "ceiling":
        print(f"small panels of any shape take at most about {ceiling()[0]:.1f} PW of direct light; a panel must reach less than {tallest() / 2:.0f} km below its orbit")
        for name, height in (("square", 1), ("rhombus of 50 degrees", np.sin(50 * D) ** 0.5)):  # height of a panel of 1 km2
            for n in (4, 3, 2, 1):
                area = (tallest(n) / height) ** 2
                print(f"{name}: {n} orbits fit up to {area:.0f} km2, at most {ceiling(tallest(n), n)[0]:.1f} PW, one orbit less {ceiling(tallest(n), n - 1)[0] if n > 1 else 0:.1f} PW")
    elif mode == "csv":  # altitudes and numbers of panels of the rhombi on circular orbits, for atmosphere.py
        Path(sys.argv[2]).write_text("altitude_km,panels\n" + "".join(f"{h:.3f},{n}\n" for h, n, *_ in layout(**RHOMBUS)))
    else:
        with Pool(8) as pool:
            for t, r in zip(tasks[mode], pool.imap(check if mode == "check" else summary, tasks[mode])):
                print(r, flush=True) if mode == "check" else show(t, r)
