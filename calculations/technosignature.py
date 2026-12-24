"""Flash of deflected light, thermal curve and transit of BELT at 300 g/m2 (Section 11).

data/deflected_light_directions.txt: 64 dates over a year from perihelion. In each row the number of rays, then how many
of them left the belt in each of 72 directions of 5 degrees around the Sun, counted from the north pole of the ecliptic.
The rays come from model/pressure_check.cpp of the simulator (commit b714591): 20 000 rays a date from 100 orbits, with
the beam that steers each orbit on that date and turns away from Earth. Rays that meet other panels are left out."""
from pathlib import Path

import numpy as np

D = np.pi / 180
EARTH, PANELS, HOT, EMISSIVITY = 6.371e6, 7.852e12, 319.5, 0.85  # m, m2, K
rays = np.loadtxt(Path(__file__).parent / "data" / "deflected_light_directions.txt")
density = rays[:, 1:] / rays[:, :1] / (5 * D)  # share of the deflected light per radian around the Sun
rho = 0.26656 * D
FAN = np.arcsin(np.sqrt(np.pi * np.sin(rho) ** 2 / rho))
N = 20000
M = 2 * np.pi * np.arange(N) / N
SUN = M + 282.9 * D + 0.0334 * np.sin(M)  # ecliptic longitude of the Sun
date = M / (2 * np.pi) * 64
d0, part = date.astype(int) % 64, date % 1


def flash(latitude, longitude, fan, albedo):
    """Brightness of the belt relative to the planet at half phase, longer than 0.97 um: mean over the flash, days, number a year."""
    g = np.arcsin(np.cos(latitude) * np.cos(longitude - SUN))  # height of the observer above the panels, towards the star
    around = np.arctan2(np.cos(latitude) * np.sin(longitude - SUN), np.sin(latitude)) % (2 * np.pi)
    x = around / (5 * D) - 0.5
    i = np.floor(x).astype(int)
    w = x - i
    across = lambda d: density[d, i % 72] * (1 - w) + density[d, (i + 1) % 72] * w
    seen = (g > 0) & (g < fan)
    # Both the planet and the panels send out the same share of sunlight, so it cancels. Lambert sphere at half phase: 1/pi.
    ratio = 2 * np.sin(g) / np.sin(fan) ** 2 * (across(d0) * (1 - part) + across((d0 + 1) % 64) * part) * PANELS * np.pi / (EARTH**2 * albedo)
    times = max(1, np.sum(seen & ~np.roll(seen, 1)))
    return ratio[seen].mean(), seen.sum() * 365.25 / N / times, times


def over_longitudes(latitude, fan, albedo=0.3, n=24):
    return np.mean([flash(s * latitude, l, fan, albedo) for l in np.arange(n) * 2 * np.pi / n for s in (1, -1)], axis=0)


print("Flash, brightness for the geometric albedo 0.3-0.2")
for inclination in (90, 60, 45, 30, 15):
    b, days, times = over_longitudes((90 - inclination) * D, FAN)
    print(f"  fan {FAN / D:.1f}, inclination {inclination}: {b:.2f}-{1.5 * b:.2f}, {days:.0f} days, {times:.0f} a year")
# Observers in all directions. A few of them look into the steering beams, so the mean is far above the median.
latitudes, longitudes = np.arange(-87.5, 90, 5) * D, np.arange(24) * 2 * np.pi / 24
weight = np.repeat(np.cos(latitudes), 24) / np.cos(latitudes).sum() / 24


def median(values):
    order = np.argsort(values)
    return values[order][np.searchsorted(np.cumsum(weight[order]), 0.5)]


for fan in (FAN, 10 * D, 20 * D):
    table = np.array([flash(lat, lon, fan, 0.3) for lat in latitudes for lon in longitudes])
    b = median(table[:, 0])
    print(f"  fan {fan / D:.1f}: median observer {b:.2f}-{1.5 * b:.2f}, {median(table[:, 1]):.0f} days, mean over observers {weight @ table[:, 0]:.2f}-{1.5 * weight @ table[:, 0]:.2f}")
    print(f"    more than 10 times brighter than the planet, albedo 0.25: {100 * weight[table[:, 0] * 0.3 / 0.25 > 10].sum():.0f}% of observers")
print(f"  directions near the pole of the orbit without two separate flashes: {100 * (1 - np.cos(FAN)):.1f}%")

print("Thermal radiation")
h, c, k, sigma = 6.62607015e-34, 2.99792458e8, 1.380649e-23, 5.670374e-8
planck = lambda um, T: 1 / np.expm1(h * c / (um * 1e-6) / k / T)
share = PANELS / (np.pi * EARTH**2)
top = share * EMISSIVITY * sigma * HOT**4 / 240
print(f"  panels seen face-on: {100 * top:.0f}% of the flux of Earth, mean over directions {50 * top:.1f}%")
for inclination in (90, 60, 30, 0):
    print(f"  inclination {inclination}: maximum {100 * top * np.sin(inclination * D):.0f}%")
for um, T in ((11, 280), (15, 220)):  # approximate brightness temperatures of Earth
    print(f"  {um} um, Earth at {T} K: {100 * share * EMISSIVITY * planck(um, HOT) / planck(um, T):.0f}% face-on")

print("Transit")
depth = (EARTH / 6.957e8) ** 2 * 1e6
print(f"  {depth:.1f} -> {depth * (1 + share):.1f} ppm, radius {100 * (np.sqrt(1 + share) - 1):.1f}% larger, density {100 * (1 - (1 + share) ** -1.5):.1f}% lower")
noise = 50 / np.sqrt(13) * np.sqrt(1.1)  # 50 ppm an hour, 13 hours, a baseline ten times longer
print(f"  PLATO, magnitude 11: {(5 * noise / (depth * share)) ** 2:.0f} transits for 5 sigma, {(3 * noise / (depth * share)) ** 2:.0f} for 3 sigma")
