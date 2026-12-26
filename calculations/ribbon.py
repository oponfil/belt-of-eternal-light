"""Ribbons in the plane of their orbit: layout of BELT, its light, the largest ribbons, imperfect deflection, check of shading.
Usage: python ribbon.py density | size | limit | longest | loss | free | check | csv FILE        about a minute each on 8 cores

A ribbon is a flat rectangle that lies in the plane of its orbit with the long side towards Earth. It does not turn to the
Sun, so its light is that of a panel facing the Sun times the cosine of the angle between sunlight and the normal to the orbit.
The deflected light leaves almost along the ribbon, in the plane of the orbit. The shifts of the orbits under light pressure
follow the first-order theory of steering_loss.py. The orbits are then filled from the top down, each as high as it can be so
that the outlines of the rows do not overlap on any date for rays from any point of the Sun, and the lowest row clears the
shadow of Earth. Independent of the simulator."""
import os
for key in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"
import sys
from multiprocessing import Pool

import numpy as np

import layout as L
import steering_loss as Q

D, R, RHO = np.pi / 180, 6378.137, 0.2666 * np.pi / 180
# Longest ribbon, km, with 10 orbits whose lower edge stays out of the half-shadow of Earth in the flights of the simulator, by density, kg/m2; 0: no light pressure
LENGTHS = {0: 28.4, 0.1: 26.9, 0.2: 28.6, 0.3: 28.9, 0.5: 28.7}
GAPS = {0: 0, 0.1: 2.25e-3, 0.2: 1.11e-3, 0.3: 0.74e-3, 0.5: 0.44e-3}  # km, ribbon_gap.csv of the simulator
LENGTH, WIDTH, SHARE = LENGTHS[0.3], 0.017, 0.3  # km, km; share of sunlight that the cell does not use
MET, EARTH = 0.05, 0.961  # part of the deflected light that meets other ribbons; mean loss from turning the beam away from Earth
GRID, PHI = np.arange(1400, 2441, 8.0), Q.PHI[::2]
SUN = Q.SUN[:, Q.DATES]
NEAR = (1 + 0.0167 * np.cos(Q.M[Q.DATES])) ** 2 / (1 - 0.0167**2) ** 2  # sunlight over the year against the mean
BETWEEN = 0.001  # km, between rows, in addition to the reserve for errors of steering


def gap_along(density):
    """Smallest gap in km with which neighbours on one orbit that differ by 1% never touch or shade each other, for the width of 17 m and ribbons
    that hold their twist with the beam. Without light pressure nothing swings the ribbons, and they need no gap."""
    return GAPS.get(density, 0.222 / (1000 * density) if density else 0)


def steer(task, near=1.0, earth=EARTH):
    """Eccentricity vector over a year at one altitude, and the push of the beam as a share of all that the deflected light can give.
    angle: mean height of the beam above the ribbon, part: share of the unused light that is deflected, near: sunlight against its mean."""
    h, density, angle, part = task
    a, n, apsis, p, q = Q.orbit(h)
    force = -((Q.SUN * p).sum(0) + 1j * (Q.SUN * q).sum(0))
    cos = np.sqrt(1 - abs(force) ** 2)
    most = near * Q.PLAN * (1 - MET) * SHARE * part * np.cos(angle * D) * earth * cos
    force = near * force * cos * ((1 - SHARE) * 0.9 + SHARE)  # a tenth of the other light is reflected as by a mirror and does not push along the ribbon
    k = np.fft.fftfreq(Q.K, 1 / Q.K) * Q.TURN
    H = 1 / (1j * (k - apsis)) * (-1.5j) * Q.PRESSURE / density / (n * a)
    step = abs(H).max() ** 2
    v = -force * np.minimum(1, most / np.maximum(abs(force), 1e-9))
    y, t = v.copy(), 1.0
    for _ in range(400):  # accelerated projected gradient
        x = y - np.fft.ifft(np.conj(H) * H * np.fft.fft(force + y)) / step
        x = x * np.minimum(1, most / np.maximum(abs(x), 1e-15))
        t2 = (1 + np.sqrt(1 + 4 * t * t)) / 2
        y, v, t = x + (t - 1) / t2 * (x - v), x, t2
    return np.fft.ifft(H * np.fft.fft(force + v)), v / most * Q.PLAN


def shift(task):
    return steer(task)[0][Q.DATES]


class Belt:
    def __init__(self, z, length, width, sway, between=BETWEEN):
        self.z_grid, self.H, self.W, self.sway, self.between, self.kept = z, length, width, sway, between, {}

    def z(self, h):
        i = min(int((h - GRID[0]) // 8), len(GRID) - 2)
        w = (h - GRID[i]) / 8
        return self.z_grid[i] * (1 - w) + self.z_grid[i + 1] * w

    def outline(self, h):
        """Altitude, outer and inner edge of the row as seen from the Sun, gap to the shadow, largest shift, cosine to the Sun, shift."""
        a, _, _, p, q = Q.orbit(h)
        a, p, q, z = a / 1e3, p[:, Q.DATES], q[:, Q.DATES], self.z(h)
        normal = np.cross(p.T, q.T).T
        r = a * (1 - abs(z)[:, None] ** 2) / (1 + z.real[:, None] * np.cos(Q.U) + z.imag[:, None] * np.sin(Q.U))
        v = p[:, :, None] * np.cos(Q.U) + q[:, :, None] * np.sin(Q.U)
        cos, outer, inner, clear = (normal * SUN).sum(0), [], [], 1e9
        e = normal - cos * SUN
        e /= np.linalg.norm(e, axis=0)
        for side in (0, 1, -1):  # rays from the centre and from the two edges of the Sun
            s = np.cos(RHO) * SUN + side * np.sin(RHO) * e
            ex = np.cross([0, 0, 1.0], s.T).T
            ex /= np.linalg.norm(ex, axis=0)
            ey = np.cross(s.T, ex.T).T
            x, y, d = ((v * k[:, :, None]).sum(0) for k in (ex, ey, s))
            rho, phi = np.hypot(x, y), np.arctan2(y, x)
            clear = min(clear, np.where(d < 0.02, (r - self.H / 2) * rho - R, 1e9).min())
            around = lambda V: np.array([np.interp(PHI, phi[t], V[t], period=2 * np.pi) for t in range(len(Q.DATES))], np.float32)
            outer.append(around((r + self.H / 2) * rho)), inner.append(around((r - self.H / 2) * rho))
        return h, np.array(outer), np.array(inner), clear, abs(z).max() * a, abs(cos), z * a

    def line(self, h):
        i = min(int((h - 1436) // 2), 499)
        w = (h - 1436) / 2 - i
        for j in (i, i + 1):
            if j not in self.kept:
                self.kept[j] = self.outline(1436 + 2.0 * j)
        return (h, *(self.kept[i][k] * (1 - w) + self.kept[i + 1][k] * w for k in range(1, 7)))

    def fill(self, top):
        rows, h = [], top

        def fits(h):
            x = self.line(h)
            if x[3] < self.between:
                return None
            if rows:
                reserve = self.between + (1.5e-4 * x[4] + 1.5 * self.sway * abs(x[6] - rows[-1][6]).max() if x[4] else 0)
                if (rows[-1][2] - x[1]).min() < reserve:
                    return None
            return x

        while h > 1441:
            high, x = None, fits(h)
            while x is None and h > 1441:
                high, h = h, h - self.H / 5
                x = fits(h) if h > 1436 else None
            if x is None:
                break
            if high:
                low = h
                for _ in range(7):
                    middle = (low + high) / 2
                    y = fits(middle)
                    low, high, x = (middle, high, y) if y else (low, middle, x)
            rows.append(x)
            h = x[0] - 0.8 * self.H
        return rows


def belt(task):
    """Best layout. Light is direct sunlight in PW on every date."""
    z, length, width, density, along, between, *tops = task
    b = Belt(z, length, width, 2.78 * 1e-3 / density if density else 0, between)
    best = None
    for top in tops or ((2431, 2415, 2400, 2380, 2350, 2300) if density else (2431.0,)):
        rows = b.fill(top)
        n = [int(2 * np.pi * (R + x[0] - length / 2) * (1 - x[4] / (R + x[0])) / (width + along)) for x in rows]
        light = sum(k * x[5] * NEAR for k, x in zip(n, rows)) * length * width * L.FLUX
        if best is None or light.mean() > best["light"].mean():
            best = dict(light=light, n=n, h=[x[0] for x in rows], shift=max(x[4] for x in rows), clear=rows[-1][3])
    return dict(best, length=length, width=width, density=density, along=along)


def longest(task):
    """The longest ribbon whose lower end stays out of the half shadow of Earth all year, for one orbit at the altitude h, and its light.
    All 720 dates, with the changing distance to the Sun. earth: loss from turning the beam away from Earth, almost none on this orbit."""
    h, density, part = task
    away = (1 - 0.0167**2) / (1 + 0.0167 * np.cos(Q.M))  # distance to the Sun, astronomical units
    z = steer((h, density, Q.FAN, part), away**-2, 0.997)[0] if density else np.zeros(Q.K, complex)
    a, _, _, p, q = Q.orbit(h)
    a, u, rho = a / 1e3, np.linspace(0, 2 * np.pi, 1441)[:-1], RHO / away[:, None]
    r = a * (1 - abs(z)[:, None] ** 2) / (1 + z.real[:, None] * np.cos(u) + z.imag[:, None] * np.sin(u))
    d = (p * Q.SUN).sum(0)[:, None] * np.cos(u) + (q * Q.SUN).sum(0)[:, None] * np.sin(u)  # negative behind Earth
    lowest = R / np.where(d < 0, np.sqrt(1 - d * d) * np.cos(rho) + d * np.sin(rho), 1e9)  # radius from which the whole Sun is seen
    length = 2 * (r - lowest)[d < 0].min()
    cos, away_km = abs((np.cross(p.T, q.T).T * Q.SUN).sum(0)), abs(z).max() * a
    n = 2 * np.pi * (a - length / 2) * (1 - away_km / a) / (WIDTH + gap_along(density))
    return length, n * cos * away**-2 * length * WIDTH * L.FLUX, away_km


def shifts(pool, cases):
    """Shifts for every (density, angle, part); circular orbits for the density 0."""
    todo = [(h, *c) for c in cases if c[0] for h in GRID]
    z = iter(np.array(pool.map(shift, todo, chunksize=8)).reshape(-1, len(GRID), len(Q.DATES))) if todo else iter(())
    return {c: next(z) if c[0] else np.zeros((len(GRID), len(Q.DATES)), complex) for c in cases}


def show(b, note=""):
    l, area = b["light"], b["length"] * b["width"]
    print(f"{b['length']:g} km x {1000 * b['width']:g} m, {1000 * b['density']:.0f} g/m2, gap {1000 * b['along']:.2f} m{note}: {len(b['n'])} orbits {b['h'][0]:.0f}-{b['h'][-1]:.0f} km, "
          f"{sum(b['n']) / 1e6:.3f} million, light {l.mean():.2f} ({l.min():.2f}-{l.max():.2f}) PW, mass {sum(b['n']) * area * b['density'] * 1e-6:.2f} billion t, shift {b['shift']:.0f} km", flush=True)


def corners(b, h, day, u):
    a, _, _, p, q = Q.orbit(h)
    p, q, z = p[:, Q.DATES[day]], q[:, Q.DATES[day]], b.z(h)[day]
    r = a / 1e3 * (1 - abs(z) ** 2) / (1 + z.real * np.cos(u) + z.imag * np.sin(u))
    up = np.cos(u)[:, None] * p + np.sin(u)[:, None] * q
    along = np.cross(np.cross(p, q), up)
    return r[:, None, None] * up[:, None] + np.stack([i * b.W / 2 * along + j * b.H / 2 * up for i, j in ((-1, -1), (-1, 1), (1, 1), (1, -1))], 1)


def check(task):
    """Real ribbons of neighbouring rows, random dates and places, rays from the edge of the Sun: smallest gap, m, and height above the shadow, km."""
    z, length, width, h, seed = task
    rng, b, m = np.random.default_rng(seed), Belt(z, length, width, 0), 6000
    between, ground = 1e9, 1e9
    for k in range(160):
        i = (0, len(h) - 2)[k % 2] if k < 40 else rng.integers(0, len(h) - 1)
        day = int(rng.integers(0, len(Q.DATES)) if k % 2 else rng.integers(38, 52))
        s = SUN[:, day]
        e = np.cross(rng.normal(size=(m, 3)), s)
        ray = np.cos(RHO) * s + np.sin(RHO) * e / np.linalg.norm(e, axis=1)[:, None]
        x = np.cross(ray, [0, 0, 1.0])
        x /= np.linalg.norm(x, axis=1)[:, None]
        y = np.cross(ray, x)
        flat = lambda P: np.stack([(P * x[:, None]).sum(-1), (P * y[:, None]).sum(-1)], -1)
        u = rng.uniform(0, 2 * np.pi, m)
        near = u + rng.uniform(-1, 1, m) * (width + 0.05 * length) / R
        between = min(between, L.distance(flat(corners(b, h[i], day, u)), flat(corners(b, h[i + 1], day, near))).min())
        P = corners(b, h[-1], day, u)
        ground = min(ground, np.where((P @ s).min(1) < 0, np.linalg.norm(flat(P), axis=-1).min(1) - R, 1e9).min())
    return between * 1e3, ground


if __name__ == "__main__":
    mode, best = sys.argv[1] if len(sys.argv) > 1 else "density", (Q.FAN, 1)
    with Pool(8) as pool:
        if mode == "density":
            densities = (0, 0.1, 0.2, 0.3, 0.5)
            z = shifts(pool, [(d, *best) for d in densities])
            for b in pool.imap(belt, [(z[(d, *best)], LENGTHS[d], WIDTH, d, gap_along(d), BETWEEN) for d in densities]):
                show(b)
        if mode == "size":
            z = shifts(pool, [(0, *best), (0.3, *best)])
            lengths = [1, 2, 3, 5, 7, 10, 13, 16, 20, 25, 28.9, 35, 40, 45, 50, 60, 70, 80, 90, 100, 110, 120, 140, 160, 180, 200, 250, 300, 400, 500, 550]
            for d in (0, 0.3):
                for b in pool.imap(belt, [(z[(d, *best)], x, WIDTH, d, gap_along(d), BETWEEN) for x in lengths]):
                    show(b)
        if mode == "limit":
            z = shifts(pool, [(0, *best)])[(0, *best)]
            for b in pool.imap(belt, [(z, x, WIDTH, 0, 0, 0) for x in (500, 540, 560, 570, 575)]):
                show(b, f", {b['clear']:.1f} km above the shadow")
        if mode == "longest":  # with light pressure; without steering the length depends strongly on the altitude
            cases = [(2480, d, 1) for d in (0, 0.1, 0.2, 0.3, 0.5)] + [(h, 0.3, 1e-6) for h in (2480, 2600, 2800)]
            for (h, d, part), (length, light, away) in zip(cases, pool.imap(longest, cases)):
                print(f"{1000 * d:.0f} g/m2, {'steered' if part == 1 else 'no steering'}, orbit at {h} km: {length:.0f} km, light {light.mean():.1f} ({light.min():.1f}-{light.max():.1f}) PW, shift {away:.0f} km")
        if mode == "free":  # no steering at all
            densities = (0.1, 0.3, 1.0)
            z = shifts(pool, [(d, Q.FAN, 0) for d in densities])
            for d in densities:  # above the resonance near 2300 km there is no room, so the rows start below it
                show(max(pool.map(belt, [(z[(d, Q.FAN, 0)], LENGTH, WIDTH, d, gap_along(d), BETWEEN, top) for top in range(1500, 2280, 20)], chunksize=1), key=lambda b: b["light"].mean()), ", no steering")
        if mode == "csv":  # orbits without light pressure for atmosphere.py, every ribbon cut into five parts
            b = belt((shifts(pool, [(0, *best)])[(0, *best)], LENGTHS[0], WIDTH, 0, gap_along(0), BETWEEN))
            with open(sys.argv[2], "w") as f:
                f.write("altitude_km,panels\n" + "".join(f"{h + part:.3f},{n}\n" for h, n in zip(b["h"], b["n"]) for part in LENGTHS[0] / 5 * np.arange(-2, 3)))
        if mode == "loss":
            cases = [(d, a, p) for d in (0.1, 0.3) for a, p in ((Q.FAN, 1), (10, 1), (20, 1), (30, 1), (Q.FAN, 0.9), (Q.FAN, 0.8), (Q.FAN, 0.7), (Q.FAN, 0.68), (Q.FAN, 0.5))]
            z, full, near = shifts(pool, cases), {}, (27, 28, 28.9)  # mean over close lengths: the number of rows is whole
            out = pool.map(belt, [(z[c], x, WIDTH, c[0], gap_along(c[0]), BETWEEN) for c in cases for x in near], chunksize=1)
            for i, c in enumerate(cases):
                light = np.mean([b["light"].mean() for b in out[3 * i:3 * i + 3]])
                full.setdefault(c[0], light)
                print(f"{1000 * c[0]:.0f} g/m2, {100 * c[2]:.0f}% of the unused light, {c[1]} degrees above the ribbon: {light:.2f} PW, loss {100 * (1 - light / full[c[0]]):.1f}%", flush=True)
        if mode == "check":
            densities = (0.1, 0.2, 0.3, 0.5)
            z = shifts(pool, [(d, *best) for d in densities])
            found = pool.map(belt, [(z[(d, *best)], LENGTHS[d], WIDTH, d, gap_along(d), BETWEEN) for d in densities])
            out = pool.map(check, [(z[(b["density"], *best)], LENGTHS[b["density"]], WIDTH, b["h"], seed) for b in found for seed in (1, 2)], chunksize=1)
            for i, b in enumerate(found):
                print(f"{1000 * b['density']:.0f} g/m2: smallest gap between rows {min(x for x, _ in out[2 * i:2 * i + 2]):.1f} m, lowest ribbon {min(x for _, x in out[2 * i:2 * i + 2]):.2f} km above the shadow")
