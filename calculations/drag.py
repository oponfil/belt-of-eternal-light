"""Lowest altitude at which deflected light holds a panel against air drag (Section 6.4, Appendix C).

The ribbon lies in the plane of its orbit, deflects 30% of the light along its own plane and uses the whole recoil against the drag. Drag is
that of free molecular flow on both sides of a thin flat plate with diffuse reflection (Sentman's formula), in air that
turns with Earth. The density follows from the yearly drag make-up in Table 5 of Park et al. (2026), NRLMSISE-00 for low,
mean and high solar activity. Both forces are proportional to the area, so neither the size nor the mass of the panel matters."""
import numpy as np
from scipy.special import erf

R, MU, J2, YEAR = 6378.137e3, 3.986004418e14, 1.08262668e-3, 365.2422 * 86400
TURN, TILT, PRESSURE, SPIN, D = 2 * np.pi / YEAR, np.radians(23.4393), 1361 / 2.998e8, 7.2921e-5, np.pi / 180
SHARE, FAN = 0.3, 4.6  # share of sunlight that is deflected, mean angle of the narrowest beam less 90 degrees
KM = np.array([400, 500, 600, 700, 800, 900, 1000.0])
MAKE_UP = {"low": [33, 4.0, 0.7, 0.2, 0.1, 0.1, 0.05], "mean": [166, 32, 7.3, 1.9, 0.6, 0.3, 0.15], "high": [475, 121, 35, 11, 3.8, 1.5, 0.63]}  # m/s per year
AIR = {"low": 750, "mean": 1000, "high": 1300}  # K, assumed temperature of the air
ATOM, BOLTZMANN, WALL = 16 * 1.66054e-27, 1.380649e-23, 300.0  # atomic oxygen; the panel at 300 K

M = 2 * np.pi * np.arange(0, 365, 3) / 365
mean_sun = M + 282.9 * D
lon, node = mean_sun + 0.0334 * np.sin(M), mean_sun + np.pi / 2
SUN = np.array([np.cos(lon), np.cos(TILT) * np.sin(lon), np.sin(TILT) * np.sin(lon)])[:, :, None]
u = np.linspace(0, 2 * np.pi, 361)[:-1]


def density(h, sun):
    air = 2 * np.array(MAKE_UP[sun]) / YEAR / (MU / (R + KM * 1e3) * 2.2 * 0.02)  # their Cd = 2.2 and A/m = 0.02 m2/kg
    return np.exp(np.interp(h, KM, np.log(air)))  # kg/m3


def coefficient(g, s, back):
    """Drag of both sides per area of one side. g is the cosine between the flow and the normal,
    s the ratio of the speed to the thermal speed of the air, back that of the thermal speed at the wall to the speed."""
    total = 0
    for c in (g, -g):
        p, z = np.exp(-((c * s) ** 2)) / s, 1 + erf(c * s)
        total = total + p / np.sqrt(np.pi) + c * (1 + 1 / (2 * s * s)) * z + c * back / 2 * (c * np.sqrt(np.pi) * z + p)
    return total


def forces(h, sun):
    """Drag and the largest push of deflected light along the orbit, N/km2, means over every day; angle to the flow."""
    a = R + h * 1e3
    n = np.sqrt(MU / a**3)
    i = np.arccos(-TURN / (1.5 * J2 * n * (R / a) ** 2))
    p = np.array([np.cos(node), np.sin(node), 0 * node])[:, :, None]
    q = np.array([-np.sin(node) * np.cos(i), np.cos(node) * np.cos(i), 0 * node + np.sin(i)])[:, :, None]
    r, t = a * (p * np.cos(u) + q * np.sin(u)), q * np.cos(u) - p * np.sin(u)
    v = n * a * t - SPIN * np.array([-r[1], r[0], 0 * r[0]])
    speed, thermal = np.sqrt((v**2).sum(0)), np.sqrt(2 * BOLTZMANN * AIR[sun] / ATOM)
    normal = np.cross(p[:, :, 0].T, q[:, :, 0].T).T[:, :, None]
    g = (v * normal).sum(0) / speed
    drag = density(h, sun) * speed**2 / 2 * coefficient(g, speed / thermal, np.sqrt(WALL / AIR[sun]) * thermal / speed)
    d = (r * SUN).sum(0)
    lit = (d > 0) | (a * a - d * d > R * R)
    push = SHARE * PRESSURE * np.cos(FAN * D) * abs((normal * SUN).sum(0)) * lit
    return drag.mean(1) * 1e6, push.mean(1) * 1e6, np.degrees(np.arcsin(abs(g))).mean()


if __name__ == "__main__":
    print("altitude   push   drag, N per km2, at low / mean / high solar activity   mean angle to the flow")
    for h in (500, 600, 700, 800, 900, 1000):
        f = [forces(h, sun) for sun in AIR]
        print(f"{h:5} km  {f[0][1].mean():5.2f}   " + " / ".join(f"{x[0].mean():.2f}" for x in f) + f"   {f[0][2]:.0f} degrees")
    hs = np.arange(400, 1001, 10.0)
    for sun in AIR:
        pairs = [forces(h, sun)[:2] for h in hs]
        ratio = -np.log([a.mean() / b.mean() for a, b in pairs])
        lowest = lambda part, error=1: np.interp(-np.log(part / error), ratio, hs)
        print(f"{sun} activity: all the light is enough above {lowest(1):.0f} km ({lowest(1, 1 / 1.5):.0f}-{lowest(1, 1.5):.0f} km if the density is wrong by 1.5 times), a fifth of it above {lowest(0.2):.0f} km")
