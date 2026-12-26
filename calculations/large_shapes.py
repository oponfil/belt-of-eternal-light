"""Direct sunlight on BELT from squares, rhombi and parallelograms of any size up to the largest one that fits (Section 4, figure of shapes).
Usage: python large_shapes.py sizes ANGLE RATIO AREA AREA ... | jumps ANGLE RATIO ORBITS ORBITS ... | any AREA AREA ... | check        circular orbits, no light pressure; from seconds to minutes
Areas are in km2. "sizes" gives the light for the given areas, "jumps" the largest area at which each given number of orbits fits.
"any" looks for the best parallelogram of a given area, however long and narrow, with no gap: the limit in the figure.
"check" puts true panels on these orbits in space, at random places, and looks for shading along rays from the edge of the solar disk.

Unlike layout.py, nothing here is linear in the size of a panel. Panels are drawn as polygons in the view from the Sun. In one orbit
the number of panels is the largest for which neighbours never meet. Around the orbit we take the outer and the inner edge of the strip that the
panels sweep; the strips of different orbits may not touch, so any relative position is safe. The turn follows A cos^2 u, as in layout.py."""
import sys
from multiprocessing import Pool

import numpy as np

from layout import ALPHA, D, DELTA, END, FLUX, GAP, HIGHEST, LOWEST, R, distance, sides, tilt

ANGLES = np.array([0.0, 0.4, 0.7, 0.85, 1.0])  # angle between sunlight and the normal to the orbit, share of its largest value
WOBBLE = ALPHA / END + ALPHA  # turn of the apparent tangent for a ray from the edge of the solar disk
TURNS = np.arange(0, 75, 1.0) * D


def panels(a, b, u, turn, base, height, lean):
    """Corners of the panels at the places u of the orbit in the view from the Sun."""
    t = np.stack([-a * np.sin(u), b * np.cos(u)], -1)
    t /= np.linalg.norm(t, axis=-1, keepdims=True)
    out = np.stack([t[..., 1], -t[..., 0]], -1)
    c, s = np.cos(turn)[..., None], np.sin(turn)[..., None]
    x, y = c * t + s * out, c * out - s * t
    centre = np.stack([a * np.cos(u), b * np.sin(u)], -1)
    return np.stack([centre + (i * base + j * height * np.tan(lean)) / 2 * x + j * height / 2 * y for i, j in ((-1, -1), (-1, 1), (1, 1), (1, -1))], -2)


def smallest_turn(a, b, n, shape, gap):
    """The smallest amplitude for which neighbours of one orbit never meet, or None."""
    u = np.linspace(0, np.pi, 91)
    turns = TURNS if shape[2] > 1e-6 else TURNS[:1]
    A, U = np.meshgrid(turns, u, indexing="ij")
    good = np.ones(len(turns), bool)
    for w in (-WOBBLE, WOBBLE):
        f = lambda v: A[good] * np.cos(v) ** 2 + w
        v = U[good]
        P, Q = (panels(a, b, k, f(k), *shape).reshape(-1, 4, 2) for k in (v - np.pi / n, v + np.pi / n))
        good[good] = (distance(P, Q).reshape(v.shape) >= gap).all(1)
        if not good.any():
            return None
    return turns[np.argmax(good)]


def strip(a, b, A, shape):
    """Smallest and largest distance from the centre of Earth that the panels reach in every direction."""
    base, height, lean = shape
    phi = np.linspace(0, np.pi, 121)
    ray = np.stack([np.cos(phi), np.sin(phi)], -1)
    middle = np.arctan2(np.sin(phi) / b, np.cos(phi) / a)
    half = 0.62 * np.hypot(base + height * np.tan(lean), height) / b
    u = middle[:, None] + np.linspace(-half, half, 121)
    low, high = np.full(len(phi), 1e9), np.zeros(len(phi))
    for w in (-WOBBLE, WOBBLE):
        P = panels(a, b, u, A * np.cos(u) ** 2 + w, *shape)
        Q = np.roll(P, -1, -2)
        d = Q - P
        cross = lambda p, q: p[..., 0] * q[..., 1] - p[..., 1] * q[..., 0]
        e = ray[:, None, None]
        with np.errstate(all="ignore"):
            along = cross(P, e) / cross(e, d)  # where the side meets the ray, 0-1
            r = cross(P, d) / cross(e, d)
        hit = (along >= 0) & (along <= 1)
        low = np.minimum(low, np.where(hit, r, 1e9).min((1, 2)))
        high = np.maximum(high, np.where(hit, r, 0).max((1, 2)))
    return low, high


def orbit(h, shape, gap):
    """Number of panels, turns and strips for all angles of sunlight, or None."""
    a = R + h
    b = a * np.cos(ANGLES * (tilt(h) + DELTA))
    most = int(np.pi / np.arcsin(min(1, 1.01 * shape[0] / (2 * a))))
    fits = lambda n: all(smallest_turn(a, k, n, shape, gap) is not None for k in b[::-1])
    low, high = 3, most
    if not fits(low):
        return None
    if fits(high):
        low = high
    while high - low > 1:
        m = (low + high) // 2
        low, high = (m, high) if fits(m) else (low, m)
    turns = [smallest_turn(a, k, low, shape, gap) for k in b]
    if None in turns:
        return None
    return low, turns, [strip(a, k, A, shape) for k, A in zip(b, turns)]


def layout(angle, ratio, side, most=1000, free_gap=GAP):
    shape, gap = sides(side**2, angle, ratio), free_gap * side
    rings = []
    above = lambda x: all((x[2][k][0] >= R + gap).all() for k in range(len(ANGLES)))
    space = lambda x, y: min((y[2][k][0] - x[2][k][1]).min() for k in range(len(ANGLES))) - gap  # free space between two orbits
    x = orbit(HIGHEST, shape, gap)
    while x is not None and above(x):
        rings.append((HIGHEST if not rings else h, x))
        if len(rings) == most:
            return rings
        last, high, low = x, rings[-1][0], LOWEST
        if len(rings) > 1:  # start near the previous step, the search is then short
            guess = max(LOWEST, high - 1.2 * (rings[-2][0] - high))
            x = orbit(guess, shape, gap)
            if x is not None and space(x, last) >= 0:
                low = guess
        if low == LOWEST:
            x = orbit(low, shape, gap)
        if x is None or (free := space(x, last)) < 0:
            return rings
        h, up, less = low, high, -free  # raise the orbit until it nearly touches the previous one: false position with bisection
        for i in range(60):
            if free < 2e-3 * side or up - h < 2e-3 * side:
                break
            m = (h + up) / 2 if i % 3 == 2 else h + (up - h) * np.clip(free / (free - less) - 0.01, 0.02, 0.98)
            y = orbit(m, shape, gap)
            new = -side if y is None else space(y, last)
            if new >= 0:
                h, x, free = m, y, new
            else:
                up, less = m, new
    return rings


def light(task):
    rings = layout(*task)
    n = sum(x[0] for _, x in rings)
    return task, n * task[2] ** 2 * FLUX, len(rings), n, max((max(x[1]) for _, x in rings), default=0) / D


def jump(task):
    """The largest size at which a given number of orbits fits, and the light just below and just above it."""
    angle, ratio, k = task
    low, high = (np.array([370, 520]) if k == 1 else np.array([230, 400] if k < 7 else [225, 262]) / k) * np.sqrt(ratio)
    assert len(layout(angle, ratio, low, k)) >= k > len(layout(angle, ratio, high, k))
    for _ in range(9 if k < 7 else 6):
        m = np.sqrt(low * high)
        low, high = (m, high) if len(layout(angle, ratio, m, k)) >= k else (low, m)
    return k, light((angle, ratio, low)), light((angle, ratio, high))


def tallest(task):
    """The best parallelogram of this area and angle on one orbit. More orbits give less: two solid rings take at most 21 PW."""
    area, angle = task
    best, low, high = (0, 0, 0, 0), 60.0, 440.0
    for _ in range(10):
        m = (low + high) / 2
        rings = layout(angle, area * np.sin(angle * D) / m**2, area**0.5, 1, 1e-9)
        if rings:
            low, best = m, max(best, (rings[0][1][0] * area * FLUX, angle, m, area / m))
        else:
            high = m
    return best


def seen(h, share, turn, u, ray, shape):
    """Corners of the panels at the places u, projected along a ray that leaves the centre of the Sun by "ray" radians."""
    a, angle = R + h, max(share * (tilt(h) + DELTA) - ALPHA, 0)
    z = a * np.sin(u) * np.sin(angle)  # distance along the sunlight
    flat = panels(a, a * np.cos(angle), u, turn, *shape)
    return flat - (z[..., None] * ray)[..., None, :]


def check(task, rounds=4000):
    """Smallest free gap between neighbours of one orbit, between orbits, and above Earth, km."""
    angle, ratio, side = task
    rng, shape, rings = np.random.default_rng(1), sides(side**2, angle, ratio), layout(*task)
    own = other = ground = 1e9
    turn = lambda A, u: A * np.cos(u) ** 2
    for k, share in enumerate(ANGLES):
        for i, (h, x) in enumerate(rings):
            u, f = rng.uniform(0, 2 * np.pi, rounds), rng.uniform(0, 2 * np.pi, rounds)
            ray = ALPHA * np.stack([np.cos(f), np.sin(f)], -1)
            P = seen(h, share, turn(x[1][k], u), u, ray, shape)
            v = u + 2 * np.pi / x[0]
            own = min(own, distance(P, seen(h, share, turn(x[1][k], v), v, ray, shape)).min())
            edge = P[:, :, None] + np.linspace(0, 1, 9)[:, None] * (np.roll(P, -1, 1) - P)[:, :, None]
            ground = min(ground, np.linalg.norm(edge, axis=-1).min() - R)
            for g, y in rings[i + 1 : i + 2]:
                v = u + rng.uniform(-1, 1, rounds) * (shape[0] + shape[1] * np.tan(shape[2])) / R
                own_angle = np.arctan2(np.sin(v), np.cos(v))
                other = min(other, distance(P, seen(g, share, turn(y[1][k], own_angle), own_angle, ray, shape)).min())
    return task, len(rings), own, other, ground


if __name__ == "__main__":
    with Pool(8) as pool:
        if sys.argv[1] == "check":
            tasks = [(50, r, s) for r, all_sides in ((1, (30, 60, 85, 130, 400)), (1 / 3, (30, 60, 90, 220))) for s in all_sides]
            for t, k, own, other, ground in pool.imap(check, tasks):
                print(f"ratio {t[1]:.2f}, {t[2] ** 2} km2, {k} orbits: gap in an orbit {own:.2f} km, between orbits {other:.2f} km, above Earth {ground:.1f} km", flush=True)
            sys.exit()
        if sys.argv[1] == "any":
            for area in map(float, sys.argv[2:]):
                power, angle, height, base = max(pool.map(tallest, [(area, a) for a in (15, 25, 35, 40, 44, 46, 47, 48, 50, 52, 60, 90)], chunksize=1))
                print(f"{area:.6g} km2: at most {power:.1f} PW, angle {angle}, {height:.0f} km across the orbit, {base:.4g} km along it", flush=True)
            sys.exit()
        angle, ratio, rest = float(sys.argv[2]), float(sys.argv[3]), sys.argv[4:]
        show = lambda x: f"{x[0][2] ** 2:.6g} km2: {x[1]:.2f} PW, {x[2]} orbits, {x[3]} panels, turn {x[4]:.0f} deg"
        if sys.argv[1] == "sizes":
            for x in pool.imap(light, [(angle, ratio, float(q) ** 0.5) for q in rest]):
                print(show(x), flush=True)
        if sys.argv[1] == "jumps":
            for k, below, above in pool.imap(jump, [(angle, ratio, int(k)) for k in rest]):
                print(f"{k}: {show(below)}  ->  {show(above)}", flush=True)
