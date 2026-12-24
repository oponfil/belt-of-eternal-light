"""Sunlight that the atmosphere of Earth takes from the belt (Section 9).
Usage: python atmosphere.py path/to/ponfilenok-belt/data/core_A.csv     altitudes and panels of the 212 circular orbits

US Standard Atmosphere of 1976, 300 DU of ozone, Rayleigh scattering and refraction, clear sky, panels 1 x 1 km."""
import csv
import sys

import numpy as np

csv.field_size_limit(10**9)
R, MU, J2 = 6378.137, 398600.4418, 1.08262668e-3
TURN, TILT, D = 2 * np.pi / (365.2422 * 86400), np.radians(23.4393), np.pi / 180
SUN_RADIUS = np.radians(0.2666)
KM = [0, 5, 10, 15, 20, 25, 30, 35, 40, 50, 60, 70, 80, 90, 100, 120]
AIR = [1.225, .7364, .4135, .1948, .08891, .04008, .01841, .008463, .003996, .001027, 3.097e-4, 8.283e-5, 1.846e-5, 3.416e-6, 5.6e-7, 2.2e-8]
density = lambda z: np.exp(np.interp(z, KM, np.log(AIR))) * (z < 120)  # kg/m3
ozone = lambda z: np.interp(z, [0, 10, 15, 20, 25, 30, 35, 40, 50, 60, 80], [.7, .9, 2, 4.5, 4.6, 2.9, 1.5, .6, .07, .008, 1e-5]) * (z < 80)
z = np.linspace(0, 80, 4001)
ozone_scale = 300 * 2.687e16 / (np.trapezoid(ozone(z), z) * 1e5)

# Transmission and bending of a ray by its lowest altitude
low = np.concatenate([np.arange(0, 60, .1), np.arange(60, 120, .5)])
along = np.linspace(0, 1300, 5201)
height = np.sqrt((R + low[:, None]) ** 2 + along**2) - R
air = 2 * np.trapezoid(density(height), along, axis=1) * 1e3  # kg/m2
o3 = 2 * np.trapezoid(ozone(height) * ozone_scale, along, axis=1) * 1e5  # 1/cm2
index = lambda h: 2.77e-4 * density(np.maximum(h, 0)) / 1.225
dh = 1e-3
slope = (index(height + dh) - index(height - dh)) / (2 * dh) * (height > dh) + (index(height + dh) - index(height)) / dh * (height <= dh)
bend = -2 * (R + low) * np.trapezoid(slope / (R + height), along, axis=1)
um = np.linspace(.25, 4, 600)
sun = um**-5 / (np.exp(14387.8 / (um * 5772)) - 1)
sun /= sun.sum()
rayleigh = .00864 * um ** -(3.916 + .074 * um + .05 / um)
absorb = 5.1e-21 * np.exp(-((um - .6) / .075) ** 2) + 1.15e-17 * np.exp(-((um - .255) / .0215) ** 2)
passed = np.array([(sun * np.exp(-rayleigh * a / 10332 - absorb * o)).sum() for a, o in zip(air, o3)])

# Light of the whole solar disk at the distance "far" behind Earth against the lowest altitude of the straight line to its centre
line = np.arange(-80, 200, .25)


def table(far, airless=False):
    top = np.arange(0, 600, .02)
    at = top if airless else top - far * np.interp(top, low, bend, right=0.)
    share = np.ones_like(top) if airless else np.interp(top, low, passed, right=1.)
    light, _ = np.histogram(at, bins=np.append(line - .125, line[-1] + .125), weights=share * .02 / .25)
    disk = far * SUN_RADIUS
    k = np.arange(-int(disk / .25), int(disk / .25) + 1) * .25
    kernel = np.sqrt(np.maximum(0, 1 - (k / disk) ** 2))
    return np.convolve(np.concatenate([np.zeros(400), light, np.ones(400)]), kernel / kernel.sum(), "same")[400:-400]


FAR = np.arange(2000, 12501, 250.)
LIGHT = np.array([table(f) for f in FAR])
AIRLESS = np.array([table(f, True) for f in FAR])
M = 2 * np.pi * np.arange(365) / 365
mean_sun = M + 282.9 * D
lon, node = mean_sun + .0334 * np.sin(M), mean_sun + np.pi / 2
S = np.cos(lon), np.cos(TILT) * np.sin(lon), np.sin(TILT) * np.sin(lon)
u = 2 * np.pi * np.arange(1440) / 1440


def light(h, LIGHT=LIGHT):
    """Share of sunlight on every day of the year along the orbit."""
    a = R + h
    i = np.arccos(-TURN / (1.5 * np.sqrt(MU / a**3) * J2 * (R / a) ** 2))
    x = a * (np.cos(node)[:, None] * np.cos(u) - np.sin(node)[:, None] * np.sin(u) * np.cos(i))
    y = a * (np.sin(node)[:, None] * np.cos(u) + np.cos(node)[:, None] * np.sin(u) * np.cos(i))
    p = x * S[0][:, None] + y * S[1][:, None] + a * np.sin(u) * np.sin(i) * S[2][:, None]
    lowest = np.sqrt(np.maximum(a * a - p * p, 0)) - R
    out = np.ones_like(p)
    k = (p < 0) & (lowest < 190)
    d = (-p[k] - FAR[0]) / 250
    j = np.clip(d.astype(int), 0, len(FAR) - 2)
    fd = np.clip(d - j, 0, 1)
    q = (np.maximum(lowest[k], -79.9) + 80) / .25
    qi = q.astype(int)
    row = lambda jj: LIGHT[jj, qi] * (1 - q + qi) + LIGHT[jj, qi + 1] * (q - qi)
    out[k] = np.where(lowest[k] < -79.9, 0, np.minimum(row(j) * (1 - fd) + row(j + 1) * fd, 1))
    return out


with open(sys.argv[1]) as f:
    data = next(r for r in csv.DictReader(f) if r["shape"] == "square" and r["sqrt_area_km"] == "1")
altitudes = [float(x) for x in data["altitudes_km_low_to_high"].split("|")]
panels = np.array([int(x) for x in data["counts_per_orbit"].split("|")])
field = [light(h) for h in altitudes]
mean, worst = np.array([1 - f.mean() for f in field]), np.array([1 - f.min() for f in field])
print(f"BELT: mean loss {100 * (mean * panels).sum() / panels.sum():.4f}%, lowest orbit at {altitudes[0]:.0f} km loses {100 * worst[0]:.0f}% at the worst moment")
print(f"orbits that always get at least 99% of the light: {(worst <= .01).sum()} of {len(altitudes)}")
hs = np.linspace(401, 1441, 60)
loss = lambda t: 100 * np.average([1 - light(h, t).mean() for h in hs], weights=R + hs)
print(f"band B: the atmosphere takes {loss(LIGHT) - loss(AIRLESS):.2f}% in addition to the {loss(AIRLESS):.1f}% in the shadow of Earth")
