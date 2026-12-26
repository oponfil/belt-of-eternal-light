"""Deflected light of the whole BELT turned on purpose to one place on Earth: brightness, smallest spot, power and temperature (Section 9).
Usage: python beam_on_earth.py        about ten seconds

A beam cannot be brighter than the Sun, so the light at a place is at most the brightness of the deflected 30% times the part of its sky
that the ribbons fill. The smallest spot is the power divided by this light. Clear sky; absorption by water vapour and mixed gases,
Rayleigh and aerosol scattering after Bird and Riordan (SPCTRL2, as in pvlib). Ribbons that hide each other are not subtracted: an upper estimate."""
from multiprocessing import Pool

import numpy as np

import ribbon as B
import steering_loss as Q

RHO, SHARE, SUN, SIGMA = np.radians(0.26656), 0.3, 1361.0, 5.670374e-8
BRIGHT = SHARE * SUN / (np.pi * np.sin(RHO) ** 2)  # W/m2/sr
AREA = B.LENGTH * B.WIDTH  # km2
# Wavelength, nm, sunlight in space, W/m2/nm, absorption by water vapour and by mixed gases
AIR = np.array([float(x) for x in """965 .7683 4 0 980 .767 1.48 0 993.5 .7576 .1 0 1040 .6881 1e-5 0 1070 .6407 .001 0 1100 .6062 3.2 0 1120 .5859 115 0 1130 .5702 70 0
1145 .5641 75 0 1161 .5442 10 0 1170 .5334 5 0 1200 .5016 2 0 1240 .4775 .002 .05 1270 .4427 .002 .3 1290 .44 .1 .02 1320 .4168 4 .0002 1350 .3914 200 .00011
1395 .3589 1000 1e-5 1442.5 .3275 185 .05 1462.5 .3175 80 .011 1477 .3073 80 .005 1497 .3004 12 .0006 1520 .2928 .16 0 1539 .2755 .002 .005 1558 .2721 .0005 .13
1578 .2593 .0001 .04 1592 .2469 1e-5 .06 1610 .244 .0001 .13 1630 .2435 .001 .001 1646 .2348 .01 .0014 1678 .2205 .036 .0001 1740 .1908 1.1 1e-5 1800 .1711 130 1e-5
1860 .1445 1000 .0001 1920 .1357 500 .001 1960 .123 100 4.3 1985 .1238 4 .2 2005 .113 2.9 21 2035 .1085 1 .13 2065 .0975 .4 1 2100 .0924 .22 .08 2148 .0824 .25 .001
2198 .0746 .33 .00038 2270 .0683 .5 .001 2360 .0638 4 .0005 2450 .0495 80 .00015 2500 .0485 310 .00014 2600 .0386 15000 .00066 2700 .0366 22000 100 2800 .032 8000 150
2900 .0281 650 .13 3000 .0248 240 .0095 3100 .0221 230 .001 3200 .0196 100 .8 3300 .0175 120 1.9 3400 .0157 19.5 1.3 3500 .0141 3.6 .075 3600 .0127 3.1 .01
3700 .0115 2.5 .00195 3800 .0104 1.4 .004 3900 .0095 .17 .29 4000 .0086 .0045 .025""".split()]).reshape(-1, 4).T


def passed(up, water=1.42, dust=0.1):
    """Share of the deflected light that reaches the ground at the sine of the height above the horizon; water, cm; dust: optical depth at 0.5 um."""
    nm, sun, w, g = AIR
    um = nm / 1000
    m = (1 / (up + 0.50572 * (np.degrees(np.arcsin(up)) + 6.07995) ** -1.6364))[..., None]
    aw, ag = w * water * m, g * m
    t = np.exp(-0.2385 * aw / (1 + 20.07 * aw) ** 0.45 - 1.41 * ag / (1 + 118.3 * ag) ** 0.45 - m / (um**4 * (115.6406 - 1.3366 / um**2)) - dust * (um / 0.5) ** -1.14 * m)
    return np.trapezoid(t * sun, nm) / np.trapezoid(sun, nm)


SINE = np.linspace(np.sin(np.radians(5)), 1, 200)
CLEAR, DRY = passed(SINE), passed(SINE, 0.5, 0.05)


def light(task):
    """Light on level ground without and with air, W/m2, power that reaches the ground, W, ribbons in use."""
    place, rows, day, limit = task
    out, X, u = np.zeros(5), place * B.R, np.linspace(0, 2 * np.pi, 1801)[:-1]
    for h, n in rows:
        a, _, _, p, q = Q.orbit(h)
        p, q = p[:, day], q[:, day]
        normal = np.cross(p, q)
        cos = normal @ Q.SUN[:, day]
        normal, cos = normal * np.sign(cos), abs(cos)  # the beam leaves above the sunny side
        way = X - a / 1e3 * (np.cos(u)[:, None] * p + np.sin(u)[:, None] * q)
        d = np.linalg.norm(way, axis=1)
        sine, up = way @ normal / d, -(way @ place) / d  # height of the beam above the ribbon, of the ribbon above the horizon
        on = (sine > 0) & (sine < np.sin(limit)) & (up > SINE[0])
        area, t = n * AREA / len(u), np.interp(up, SINE, CLEAR)
        e = BRIGHT * cos * area * sine * up / d**2 * on
        out += e.sum(), (e * t).sum(), (e * np.interp(up, SINE, DRY)).sum(), (cos * area * 1e6 * SUN * SHARE * t * on).sum(), n * on.mean()
    return out


if __name__ == "__main__":
    best = 0.3, Q.FAN, 1
    with Pool(6) as pool:
        z = B.shifts(pool, [best])[best]
        b = B.belt((z, B.LENGTH, B.WIDTH, 0.3, B.gap_along(0.3), B.BETWEEN))
        rows = list(zip(b["h"], b["n"]))
        for s in (90, 45, 20, 10):
            print(f"ribbon {s} degrees above the horizon: {100 * np.interp(np.sin(np.radians(s)), SINE, CLEAR):.0f}% of the deflected light reaches the ground, {100 * np.interp(np.sin(np.radians(s)), SINE, DRY):.0f}% in dry air")
        for limit in (6.94, 20, 30):
            for day in range(0, Q.K, Q.K // 4):
                p, q = (x[:, day] for x in Q.orbit(1900.0)[3:])
                normal = np.cross(p, q)
                normal *= np.sign(normal @ Q.SUN[:, day])
                offs = np.arange(-3, 21, 0.5)
                spots = [np.cos(np.radians(o)) * (np.cos(w) * p + np.sin(w) * q) + np.sin(np.radians(o)) * normal for o in offs for w in np.radians(np.arange(0, 360, 15))]
                out = np.array(pool.map(light, [(x, rows, day, np.radians(limit)) for x in spots], chunksize=8)).reshape(len(offs), -1, 5)
                i, j = np.unravel_index(out[:, :, 1].argmax(), out.shape[:2])
                raw, clear, dry, power, used = out[i, j]
                half = offs[out[:, j, 1] > clear / 2]
                hot = lambda e: (e / SIGMA) ** 0.25 - 273
                print(f"beam up to {limit:.0f} degrees above the ribbon, date {day}: {raw / 1e3:.0f} kW/m2 without air, {clear / 1e3:.0f} in clear and {dry / 1e3:.0f} in dry air; {used / 1e6:.1f} million ribbons, {power / 1e15:.2f} PW on the ground, "
                      f"spot {power / clear / 1e6:.0f} km2 ({2 * np.sqrt(power / clear / 1e6 / np.pi):.0f} km across), black ground {hot(clear):.0f} C, dry {hot(dry):.0f} C; one ribbon {clear / used:.3f} W/m2; "
                      f"place {offs[i]:.0f} degrees from the plane, more than half between {half[0]:.0f} and {half[-1]:.0f}")
