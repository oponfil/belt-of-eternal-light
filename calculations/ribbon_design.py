"""Design of a ribbon 28.9 km x 17 m of 300 g/m2 that lies in the plane of its orbit, and its heat on Earth (Sections 7 and 9, Appendix B).

x is the distance from the middle along the ribbon (towards Earth or away from it). Gravity and the orbital motion pull every
part away from the middle with 3 n^2 x and press it to the plane of the orbit with n^2 z. The tension per width is
therefore T(x) = 1.5 n^2 s (l^2 - x^2) plus the weight of the end bars. A ribbon without bars bends out of the plane with
the squares of frequencies n^2 (1 + 1.5 k (k + 1)), and in the plane with 1.5 n^2 k (k + 1), whatever its length."""
import sys

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

MU, R, J2, D = 3.986004418e14, 6378.137e3, 1.08262668e-3, np.pi / 180
LENGTH, WIDTH, DENSITY, FILM = 2.89e4, 17.0, 0.3, 0.05  # m, m, kg/m2, kg/m2
LIGHT, SHARE = 1361 / 2.998e8, 0.3
EDGE = 1.0  # N/m, tension of the film at the end bars
STEP, ACROSS = 250.0, 1.0  # m between the battens; N/m, tension across the ribbon that they carry
E_MODULUS, RHO, TRUSS = 100e9, 1600.0, 0.5  # Pa, kg/m3, m: carbon trusses, half of the height
rate = lambda h: np.sqrt(MU / (R + h * 1e3) ** 3)


def tension(x, h, length=LENGTH, density=DENSITY):
    return 1.5 * rate(h) ** 2 * density * ((length / 2) ** 2 - x**2)


def bars(h=1938):
    """Mass of one end bar that keeps the tension EDGE."""
    return EDGE * WIDTH / (3 * rate(h) ** 2 * LENGTH / 2)


def batten():
    """A carbon truss across the ribbon, four times stronger than needed against buckling, then doubled for joints."""
    push = ACROSS * STEP * 4
    section = 2 * push * WIDTH**2 / (np.pi**2 * E_MODULUS) / TRUSS**2
    return 2 * section * RHO * WIDTH


def bend(uneven, h=1442, bar=0.0, n=4001):
    """Largest deflection from a straight line, m, under light that differs along the ribbon by the function uneven(x/l), for a unit pressure LIGHT."""
    l, w2 = LENGTH / 2, rate(h) ** 2
    x = np.linspace(-l, l, n)
    dx = x[1] - x[0]
    s = np.full(n, DENSITY * dx)
    s[[0, -1]] = DENSITY * dx / 2 + bar / WIDTH
    middle = (x[1:] + x[:-1]) / 2
    T = tension(middle, h) + 3 * w2 * l * bar / WIDTH
    force = LIGHT * uneven(x / l) * dx
    force[[0, -1]] /= 2
    force = force - s * force.sum() / s.sum()  # the whole ribbon moves together
    import scipy.sparse as sp
    import scipy.sparse.linalg as spl
    main = s * w2
    main[1:] += T / dx
    main[:-1] += T / dx
    z = spl.spsolve(sp.diags([main, -T / dx, -T / dx], [0, 1, -1], format="csc"), force)
    a, b = np.polyfit(x, z, 1, w=np.sqrt(s))
    return abs(z - a * x - b).max(), abs(a) / D


def swing(e, h, length=LENGTH, width=WIDTH, damping=0.0, orbits=150):
    """Rigid ribbon on an orbit of eccentricity e whose plane turns with the Sun. Largest swing in the plane, lean out of it and
    twist about the long axis in the last orbits, degrees, and the largest torque of damping of the twist, N m."""
    a = R + h * 1e3
    w, P = np.sqrt(MU / a**3), 2 * np.pi / 365.2422 / 86400
    inc = np.arccos(-P / (1.5 * J2 * (R / a) ** 2 * w))
    mass = DENSITY * length * width
    I = mass * np.array([width**2, length**2, length**2 + width**2]) / 12

    def orbit(s):
        M = w * s
        E = M
        for _ in range(6):
            E = E - (E - e * np.sin(E) - M) / (1 - e * np.cos(E))
        x, y, O = a * (np.cos(E) - e), a * np.sqrt(1 - e * e) * np.sin(E), P * s
        p, q = np.array([np.cos(O), np.sin(O), 0]), np.array([-np.sin(O) * np.cos(inc), np.cos(O) * np.cos(inc), np.sin(inc)])
        r = np.hypot(x, y)
        up, n = (p * x + q * y) / r, np.cross(p, q)
        return up, np.cross(n, up), n, r

    def torque(B, o, s, r, n):
        """Light turns the ribbon about its axes against the angular speed relative to the orbit."""
        ref = B.T @ (n * w * np.sqrt(1 - e * e) * (a / r) ** 2 + P * np.array([0, 0, 1.0]))
        return -damping * w * I * (o - ref)

    def motion(s, y):
        B, o = y[:9].reshape(3, 3), y[9:]
        up, _, n, r = orbit(s)
        c = B.T @ up
        K = np.array([[0, -o[2], o[1]], [o[2], 0, -o[0]], [-o[1], o[0], 0]])
        return np.concatenate([(B @ K).ravel(), (3 * MU / r**3 * np.cross(c, I * c) - np.cross(o, I * o) + torque(B, o, s, r, n)) / I])

    up, v, n, r = orbit(0)
    B = np.stack([up, v, n], 1)
    om = B.T @ (n * w * np.sqrt(1 - e * e) * (a / r) ** 2 + P * np.array([0, 0, 1.0]))
    T = 2 * np.pi / w
    s = np.linspace(0, orbits * T, orbits * 24 + 1)
    y = solve_ivp(motion, (0, orbits * T), np.concatenate([B.ravel(), om]), method="DOP853", t_eval=s, rtol=1e-8, atol=1e-10).y.T
    out, power = [], []
    for k, z in zip(s, y):
        B = z[:9].reshape(3, 3)
        up, v, n, r = orbit(k)
        out.append([v @ B[:, 0], n @ B[:, 0], n @ B[:, 1]])
        power.append(torque(B, z[9:], k, r, n))
    last = slice(-24 * 20, None)
    return np.degrees(np.arcsin(np.abs(out[last]).max(0))), np.abs(power[last]).max(0)


def stress(length, h, density=1420, part=1):
    """Largest stress in a vertical ribbon without end bars, MPa. density: of the material, kg/m3; part: share of the mass that bears the load."""
    x = np.linspace(-length / 2, length / 2, 20001)
    r = R + h * 1e3 + x
    pull = MU / r**2 - (MU / r**2).mean() / r.mean() * r
    return density * np.abs(np.cumsum(pull) * (x[1] - x[0])).max() / part / 1e6


def spiral(h, n=2000):
    """Turn of every part about the long axis. The tension resists a difference between the ends, gravity returns each part to the plane of the orbit.
    Frequencies in units of the orbital one; turn of the ends in degrees when light presses 1% of the width off the axis, to opposite sides at the ends."""
    x, edge = (np.arange(n) + 0.5) / n * 2 - 1, np.arange(1, n) / n * 2 - 1
    link = 1.5 * (1 - edge**2) * (n / 2) ** 2
    A = np.diag(np.r_[link, 0] + np.r_[0, link] + 1) - np.diag(link, 1) - np.diag(link, -1)
    push = LIGHT * 0.93**2 * 1.07 * WIDTH * 0.01 * WIDTH / (DENSITY * WIDTH**3 / 12 * rate(h) ** 2)
    turn = lambda shape: np.degrees(np.abs(np.linalg.solve(A, push * shape)).max())
    return np.sqrt(np.linalg.eigvalsh(A)[:4]), turn(x), turn(np.sign(x))


def to_earth(h):
    """Share of the thermal radiation of a ribbon that meets Earth: the view factor of a sphere from a plate whose plane passes through its centre."""
    H = 1 + h * 1e3 / R
    return (np.arctan(1 / np.sqrt(H * H - 1)) - np.sqrt(H * H - 1) / H**2) / np.pi


if __name__ == "__main__":
    print("Tension in the middle, N/m, at 1442 and 2434 km:", *(f"{tension(0, h):.1f}" for h in (1442, 2434)), "; whole ribbon, N:", *(f"{tension(0, h) * WIDTH:.0f}" for h in (1442, 2434)))
    for length, h in ((LENGTH, 1446), (1e5, 2442), (5.77e5, 2480)):
        print(f"  {length / 1e3:.0f} km: stress in a polyimide film, MPa: {stress(length, h):.2f} if all the mass bears the load, {stress(length, h, part=FILM / DENSITY):.2f} if only the film of 50 g/m2 does")
    for part in (1, FILM / DENSITY):
        print(f"  a film of 231 MPa breaks at {brentq(lambda x: stress(x, 2475, part=part) - 231, 1e4, 2e6) / 1e3:.0f} km if {part:.0%} of the mass bears the load")
    for h in (1446, 2434):
        rates, linear, sudden = spiral(h)
        print(f"Twist into a spiral, {h} km: frequencies {', '.join(f'{x:.2f}' for x in rates)} of the orbital one (the first is the turn of the whole ribbon); offset of light -1% to +1% along the ribbon turns the ends by {linear:.2f} degrees, a sudden change in the middle by {sudden:.2f}")
    for h in (1446, 2434):
        print(f"Earth from {h} km: its edge is {np.degrees(np.arcsin(R / (R + h * 1e3))):.0f} degrees from the vertical and gets {to_earth(h):.1%} of the radiation of a ribbon")
    number, one = int(LENGTH / STEP) - 1, batten()
    total, film, ends = DENSITY * LENGTH * WIDTH / 1e3, FILM * LENGTH * WIDTH / 1e3, 2 * bars() / 1e3
    print(f"Mass, t: film {film:.0f}, end bars 2 x {ends / 2:.1f}, battens {number} x {one:.0f} kg = {number * one / 1e3:.1f}, left for electronics and gratings {total - film - ends - number * one / 1e3:.0f} of {total:.0f}")
    steady = lambda t: 0 * t + 0.7
    print("Bend, m, and lean, degrees:")
    print("  light 1% stronger in the middle than at the ends:", *(f"{x:.3f}" for x in bend(lambda t: 0.01 * (1 - abs(t)))))
    print("  one half 1% brighter:", *(f"{x:.3f}" for x in bend(lambda t: 0.01 * (t > 0))))
    print("  10% stronger in the middle:", *(f"{x:.3f}" for x in bend(lambda t: 0.1 * (1 - abs(t)))))
    print("  common bend of all ribbons, the end bars get no light:", *(f"{x:.2f}" for x in bend(steady, bar=bars())))
    print("  change of this bend if the bars are 1% heavier:", f"{bend(steady, bar=1.01 * bars())[0] - bend(steady, bar=bars())[0]:.3f}")
    for e, h, damping in ((0, 1442, 0), (0.0043, 1442, 0), (0.0043, 2430, 0), (0.0043, 1442, 0.1), (0.0043, 2430, 0.1)):
        a, t = swing(e, h, damping=damping)
        print(f"Eccentricity {e}, {h} km, damping {damping}: swing {a[0]:.2f}, lean {a[1]:.2f}, twist {a[2]:.2f} degrees; torque about the long axis {t[0]:.2f}, across {t[1]:.0f}, about the normal {t[2]:.0f} N m")
    spare = 0.2 * SHARE * LIGHT * LENGTH * WIDTH * 0.76
    print(f"A fifth of the deflected light, used unevenly: {spare * WIDTH / 4:.1f} N m about the long axis, {spare * LENGTH / 4:.0f} N m across")
