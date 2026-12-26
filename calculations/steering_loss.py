"""How much power a belt of square panels that face the Sun loses if the light is deflected imperfectly. Its theory of the shifts is used by ribbon.py.
Usage: python steering_loss.py [density in g/m2]        under a minute on 6 cores, step in altitude 4 km

An independent, coarser layout than that of the simulator. First-order theory of a nearly circular orbit under light
pressure and J2: z = e exp(i w) is counted from the node. At each altitude the beam is chosen within its limit so that
the mean square of z over a year is the smallest. Then the densest set of orbits is found whose projections along
sunlight are at least 1 km apart on every date and do not meet the shadow of Earth.

As in the simulator, the plan of the shift uses 80% of the deflected light. The other 20% keep the altitude and the plane
of the orbit. The light that meets other panels is not counted as useful. Losses are counted from the narrowest beam."""
import sys
from multiprocessing import Pool

import numpy as np

R, MU, J2, YEAR = 6378.137e3, 3.986004418e14, 1.08262668e-3, 365.2422 * 86400
TURN, TILT, PRESSURE, D = 2 * np.pi / YEAR, np.radians(23.4393), 1361 / 2.998e8, np.pi / 180
SHARE = 0.3  # share of sunlight that the cell does not use
PLAN = 0.8  # part of the deflected light that holds the shift
MET = 0.077  # part that meets other panels: 7.7% for the narrowest beam at 300 g/m2, 5-8% at mean angles up to 120 degrees
FAN = 4.6  # mean angle of the narrowest beam, 90-97 degrees, less 90
K, SKY = 720, 240
M = TURN * np.arange(K) * YEAR / K
mean_sun = M + 282.9 * D
NODE = mean_sun + np.pi / 2
lon = mean_sun + 0.0334 * np.sin(M)
SUN = np.array([np.cos(lon), np.cos(TILT) * np.sin(lon), np.sin(TILT) * np.sin(lon)])
DATES = np.arange(0, K, 8)
PHI = np.linspace(-np.pi, np.pi, SKY + 1)[:-1]
U = np.linspace(0, 2 * np.pi, 361)[:-1]


def orbit(h):
    a = R + h * 1e3
    n = np.sqrt(MU / a**3)
    inc = np.arccos(-TURN / (1.5 * n * J2 * (R / a) ** 2))
    apsis = 0.75 * n * J2 * (R / a) ** 2 * (5 * np.cos(inc) ** 2 - 1)
    p = np.array([np.cos(NODE), np.sin(NODE), 0 * NODE])
    q = np.array([-np.sin(NODE) * np.cos(inc), np.cos(NODE) * np.cos(inc), 0 * NODE + np.sin(inc)])
    return a, n, apsis, p, q


def shift(h, density, angle, part):
    """z over a year. The beam leaves at 90 degrees + angle from sunlight and carries "part" of the unused light."""
    a, n, apsis, p, q = orbit(h)
    push = (1 - SHARE) * 1.1 + SHARE * (1 + part * np.sin(angle * D))
    force = -((SUN * p).sum(0) + 1j * (SUN * q).sum(0))
    most = PLAN * (1 - MET) * SHARE * part * np.cos(angle * D) * np.sqrt(1 - abs(force) ** 2)
    force = force * push
    k = np.fft.fftfreq(K, 1 / K) * TURN
    H = 1 / (1j * (k - apsis)) * (-1.5j) * PRESSURE / density / (n * a)
    step = abs(H).max() ** 2
    v = -force * np.minimum(1, most / np.maximum(abs(force), 1e-9))
    y, t = v.copy(), 1.0
    for _ in range(400):  # accelerated projected gradient
        x = y - np.fft.ifft(np.conj(H) * H * np.fft.fft(force + y)) / step
        x = x * np.minimum(1, most / np.maximum(abs(x), 1e-15))
        t2 = (1 + np.sqrt(1 + 4 * t * t)) / 2
        y, v, t = x + (t - 1) / t2 * (x - v), x, t2
    return np.fft.ifft(H * np.fft.fft(force + v))[DATES]


def outline(h, z):
    """Distance of the orbit from the centre of Earth as seen from the Sun, km, on every date, and the gap to the shadow."""
    a, _, _, p, q = orbit(h)
    p, q, s = p[:, DATES, None], q[:, DATES, None], SUN[:, DATES]
    r = a * (1 - abs(z)[:, None] ** 2) / (1 + z.real[:, None] * np.cos(U) + z.imag[:, None] * np.sin(U))
    v = p * (r * np.cos(U)) + q * (r * np.sin(U))
    ex = np.cross([0, 0, 1.0], s.T).T
    ex /= np.linalg.norm(ex, axis=0)
    ey = np.cross(s.T, ex.T).T
    x, y, d = ((v * e[:, :, None]).sum(0) / 1e3 for e in (ex, ey, s))
    rho, phi = np.hypot(x, y), np.arctan2(y, x)
    clear = np.where(d < 0, rho - R / 1e3 - np.maximum(-d, 0) * np.tan(0.2666 * D), 1e9).min()
    return np.array([np.interp(PHI, phi[t], rho[t], period=2 * np.pi) for t in range(len(DATES))]), clear


def capacity(task):
    """Total length of the orbits that fit, km."""
    density, angle, part = task
    heights = np.arange(1410, 2441, 4.0)
    rho, clear, room = [], [], []
    for h in heights:
        z = shift(h, density, angle, part) if density else np.zeros(len(DATES), complex)
        line, gap = outline(h, z)
        rho.append(line), clear.append(gap), room.append((R / 1e3 + h) * (1 - abs(z).max()))
    rho = np.array(rho)
    slope = (np.roll(rho, -1, 2) - np.roll(rho, 1, 2)) / (2 * (PHI[1] - PHI[0])) / rho
    normal = 1 / np.sqrt(1 + slope**2)
    best = np.full(len(heights), -1e9)
    for j in range(len(heights)):
        if clear[j] <= 0:
            continue
        best[j] = room[j]
        for i in range(j):
            if clear[i] <= 0:
                continue
            gap = ((rho[j] - rho[i]) * normal[i]).min()
            # Between neighbouring altitudes of the grid there are "gap" orbits, over a jump only one.
            rows = gap if j == i + 1 else float(gap >= 1)
            if rows > 0:
                best[j] = max(best[j], best[i] + rows * room[j])
    return best.max()


if __name__ == "__main__":
    density = float(sys.argv[1]) / 1000 if len(sys.argv) > 1 else 0.3
    cases = [(FAN, 1), (10, 1), (20, 1), (30, 1), (FAN, 0.9), (FAN, 0.8), (FAN, 0.7), (FAN, 0.68), (FAN, 0.5)]
    with Pool(6) as pool:
        *out, circular = pool.map(capacity, [(density, *c) for c in cases] + [(0, 0, 1)], 1)
    for (angle, part), x in zip(cases, out):
        print(f"{density * 1000:.0f} g/m2, {100 * part:.0f}% of the unused light at {90 + angle} degrees: {100 * x / circular:.1f}% of the panels on circular orbits, loss {100 * (1 - x / out[0]):.1f}%")
