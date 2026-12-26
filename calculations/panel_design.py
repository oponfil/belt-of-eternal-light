"""Mass budget of one rhombic panel of 1 km2 and 300 t that faces the Sun, its balance in the gravity of Earth and its flywheels (Appendix A).

Gravity does not turn a body whose second moments of mass are equal along all axes. The film and the frame are flat, so two masses
on booms along the line to the Sun and, for elongated shapes, two masses at the near corners make the moments equal.
All parts are estimates: carbon composite trusses, no joints, no vibrations of the film.
"size" is the square root of the area in km. The density stays 300 g/m2, the radii of trusses and flywheels grow with the size."""
import numpy as np

from layout import Panel

R, MU, J2, D = 6378.137e3, 3.986004418e14, 1.08262668e-3, np.pi / 180
YEAR = 365.2422 * 86400
E, RHO = 100e9, 1600.0  # carbon composite, Pa and kg/m3
TENSION = 1.0  # of the film, N/m
RADIUS = 3.0  # of the trusses of a panel of 1 km2, m
TOTAL, RESERVE = 300e3, 0.10  # kg per km2, share kept for joints, cables and thickness of the film
WHEEL = 10.0 * 500.0  # radius of a flywheel of a panel of 1 km2, m, times the speed of its rim, m/s
N_ORBIT = 9.13e-4  # 1/s, orbit 1450 km high
LIGHT = 1361 / 2.998e8 * 1e6  # N, sunlight absorbed by 1 km2


def truss(stiffness, length, size):
    """Mass of a truss with the bending stiffness in N m2. Half of it is in the diagonals and battens."""
    return 2 * RHO * 2 * stiffness / (E * (RADIUS * size) ** 2) * length


def design(angle, ratio, film, size=1.0):
    """film in kg/m2. Sides, diagonals and masses, SI units."""
    area = 1e6 * size**2
    slanted = np.sqrt(area / (ratio * np.sin(angle * D)))
    e1, e2 = np.array([ratio * slanted, 0]), slanted * np.array([np.cos(angle * D), np.sin(angle * D)])
    p, q = (e1 + e2) / 2, (e1 - e2) / 2  # halves of the diagonals
    P, Q = np.hypot(*p), np.hypot(*q)
    # Spars along the diagonals stretch the film by its corners. Safety factor 4 against buckling, then the mass is doubled.
    frame = [4 * truss(4 * TENSION * 2 * other * half**2 / np.pi**2, half, size) for half, other in ((P, Q), (Q, P))]
    moments = film * area / 12 * (np.outer(e1, e1) + np.outer(e2, e2)) + frame[0] / 3 * np.outer(p, p) + frame[1] / 3 * np.outer(q, q)
    (small, large), axes = np.linalg.eigh(moments)
    reach = 0.5 / abs(np.linalg.solve(np.stack([e1, e2], 1), axes[:, 0])).max()  # to the edge along the short axis
    corners = (large - small) / reach**2
    out = dict(sides=(ratio * slanted, slanted), diagonals=(2 * P, 2 * Q), film=film * area, frame=sum(frame), corners=corners, inertia=2 * large, parts=(e1, e2, p, q, frame, axes[:, 0] * reach))
    left = TOTAL * size**2 * (1 - RESERVE) - film * area - sum(frame) - corners
    if left <= 0:
        return {**out, "fits": False}
    # The shortest booms for which the masses fit. A boom sways 20 times faster than the panel turns.
    length = np.linspace(50, 1500, 2901) * size
    booms = 2 * truss(left / 2 * (20 * N_ORBIT) ** 2 * length**3 / 3, length, size)
    tips = large / length**2 - booms / 3
    good = (tips > 0) & (tips + booms <= left)
    if not good.any():
        return {**out, "fits": False}
    i = np.argmax(good)
    return {**out, "fits": True, "tips": tips[i], "booms": booms[i], "length": length[i]}


def torque(x, balanced=True, longer=1.0):
    """Largest torque of gravity at 1450 km over random attitudes, summed over the parts, N m."""
    e1, e2, p, q, frame, corner = x["parts"]
    g = (np.arange(200) + 0.5) / 200 - 0.5
    A, B = (v.ravel()[:, None] for v in np.meshgrid(g, g))
    flat = lambda v: np.concatenate([v, np.zeros((len(v), 1))], 1)
    points, mass = [flat(A * e1 + B * e2)], [np.full(A.size, x["film"] / A.size)]
    if balanced:
        t = (np.arange(400) + 0.5)[:, None] / 200 - 1
        up = np.array([0, 0, x["length"] * longer])
        points += [flat(t * p), flat(t * q), t * up, np.stack([up, -up]), flat(np.stack([corner, -corner]))]
        mass += [np.full(400, frame[0] / 400), np.full(400, frame[1] / 400), np.full(400, x["booms"] / 400), np.full(2, x["tips"] / 2), np.full(2, x["corners"] / 2)]
    points, mass = np.concatenate(points), np.concatenate(mass)[:, None]
    rng, worst = np.random.default_rng(5), 0
    for _ in range(100):
        r = rng.normal(size=3)
        r *= (R + 1450e3) / np.linalg.norm(r)
        s = r + points
        pull = -MU * mass * (s / (s**2).sum(1, keepdims=True) ** 1.5 - r / np.linalg.norm(r) ** 3)
        worst = max(worst, np.linalg.norm(np.cross(points, pull).sum(0)))
    return worst


def swing(angle, ratio, inertia, size=1.0):
    """Largest torque in N m that swings the panel about the line to the Sun, mass of the flywheels in kg, largest extra turn."""
    worst = (0, 0, 0)
    panel = Panel(size**2, angle, ratio)
    u = np.linspace(0, 2 * np.pi, 3601)
    for h in (1450e3, 1950e3, 2429e3):
        a = R + h
        n = np.sqrt(MU / a**3)
        i = np.arccos(-2 * np.pi / YEAR / (1.5 * J2 * n * (R / a) ** 2))
        chord = panel.spacing(h / 1e3)
        for M in np.linspace(0, 2 * np.pi, 48, endpoint=False):
            mean = M + 282.9 * D
            lon, node = mean + 0.0334 * np.sin(M), mean + np.pi / 2
            sun = np.array([np.cos(lon), np.cos(23.4393 * D) * np.sin(lon), np.sin(23.4393 * D) * np.sin(lon)])
            c = abs(np.array([np.sin(node) * np.sin(i), -np.cos(node) * np.sin(i), np.cos(i)]) @ sun)
            turn = panel.turn(chord, np.arcsin(chord * 5e2 / a), 1 - c * c)[0]
            roll = np.unwrap(np.arctan2(c * np.cos(u), -np.sin(u))) - turn * np.cos(u) ** 2
            t = u / n
            T = inertia * abs(np.gradient(np.gradient(roll, t), t)[3:-3]).max()
            worst = max(worst, (T, T / (2 * n) / (WHEEL * size), turn / D))  # two swings a revolution
    return worst


if __name__ == "__main__":
    for name, angle, ratio in (("square", 90, 1), ("rhombus", 50, 1), ("parallelogram 1:2", 50, 1 / 2), ("parallelogram 1:3", 50, 1 / 3)):
        for film in (0.05, 0.10):
            x = design(angle, ratio, film)
            print(f"{name}, film {film * 1e3:.0f} g/m2: sides {x['sides'][0]:.0f} x {x['sides'][1]:.0f} m, diagonals {x['diagonals'][0]:.0f} and {x['diagonals'][1]:.0f} m, frame {x['frame'] / 1e3:.1f} t, masses at the near corners {x['corners'] / 1e3:.0f} t")
            if not x["fits"]:
                print("  does not fit into 300 t")
                continue
            T, wheels, turn = swing(angle, ratio, x["inertia"])
            spin = x["inertia"] * N_ORBIT
            print(f"  booms {x['length']:.0f} m, {x['booms'] / 1e3:.1f} t, masses on them {x['tips'] / 1e3:.0f} t with flywheels {wheels / 1e3:.1f} t, reserve {(TOTAL - x['film'] - x['frame'] - x['corners'] - x['booms'] - x['tips']) / 1e3:.0f} t")
            print(f"  gravity turns the bare film by {torque(x, False):.0f} N m, the panel by {torque(x):.1f}, with booms 1% too long by {torque(x, longer=1.01):.0f}; swings {T:.0f} N m, extra turn {turn:.0f} deg")
            print(f"  spin-up by deflected light (1.3 N, arm 250 m) {spin / (1.3 * 250) / 3600:.0f} h, turn of the axis after the Sun {spin * 2 * np.pi / YEAR:.1f} N m")
        best = max((f for f in np.arange(0.02, 0.4, 0.002) if design(angle, ratio, f)["fits"]), default=0)
        print(f"  heaviest film that fits: {best * 1e3:.0f} g/m2")
    print(f"largest torque of light on a square: {LIGHT / 2 * 250:.0f} N m")
    print("rhombi of different areas, film 50 g/m2: shares of the mass in %")
    for area in (0.01, 0.1, 1, 10, 30, 100):
        k = np.sqrt(area)
        x = design(50, 1, 0.05, k)
        if not x["fits"]:
            print(f"  {area} km2 does not fit into 300 g/m2, corners {x['corners'] / (TOTAL * area):.1%}")
            continue
        T, wheels, turn = swing(50, 1, x["inertia"], k)
        whole, light = TOTAL * area, LIGHT * area / 2 * 250 * k
        share = lambda m: f"{100 * m / whole:.2g}"
        best = max((f for f in np.arange(0.02, 0.4, 0.002) if design(50, 1, f, k)["fits"]), default=0)
        print(f"  {area} km2, {whole / 1e3:.0f} t: frame {share(x['frame'])}, corners {share(x['corners'])}, booms {share(x['booms'])} ({x['length']:.0f} m), masses on them {share(x['tips'])} with flywheels {share(wheels)}; heaviest film {best * 1e3:.0f} g/m2; "
              f"spin-up {x['inertia'] * N_ORBIT / (1.3 * area * 250 * k) / 3600:.1f} h; gravity on the bare film {torque(x, False) / light:.2g} of the largest torque of light, with booms 1% too long {torque(x, longer=1.01) / light:.2g}")
