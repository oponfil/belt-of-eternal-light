"""Flash of deflected light, thermal curve and transit of BELT from ribbons 28.9 km x 17 m, 300 g/m2 (Section 13).
Usage: python technosignature.py        about ten seconds

The ribbons lie in the planes of their orbits, so the deflected light leaves in these planes, 0-7 degrees above the sunny
side. The beam that steers an orbit comes from ribbon.py, the rest of the deflected light leaves in two equal beams at right
angles to it. A beam that would meet Earth turns to its edge. An observer sees the flash when the plane of an orbit passes them."""
import numpy as np

import ribbon as B
import steering_loss as Q

D = np.pi / 180
EARTH, EMISSIVITY = 6.371e6, 0.85  # m
rho = 0.26656 * D
FAN = np.arcsin(np.sqrt(np.pi * np.sin(rho) ** 2 / rho))
SIGMA, BINS = 5.670374e-8, 72
MEAN = 310.35  # K, mean temperature of the ribbons in the simulator, with the light and heat of Earth


def rows():
    """Altitudes and areas of the rows, m2, as in ribbon.py density."""
    best = 0.3, Q.FAN, 1
    b = B.belt((np.array([B.shift((h, *best)) for h in B.GRID]), B.LENGTH, B.WIDTH, 0.3, B.gap_along(0.3), B.BETWEEN))
    beams = np.array([B.steer((h, *best))[1] for h in b["h"]])
    return np.array(b["h"]), np.array(b["n"]) * B.LENGTH * B.WIDTH * 1e6, beams


def directions(h, beam):
    """Share of the deflected light per radian of direction in the plane of the orbit, on every date (dates x BINS)."""
    share, to = np.minimum(abs(beam), 1)[:, None], np.angle(-beam)[:, None]  # the light leaves against the push
    u = np.linspace(0, 2 * np.pi, 361)[:-1] + 0.5 * D
    limb = np.arcsin(B.R / (B.R + h)) + D
    out = np.zeros((len(beam), BINS))
    for angle, part in ((0, share), (90 * D, (1 - share) / 2), (-90 * D, (1 - share) / 2)):
        off = np.angle(np.exp(1j * (to + angle - u - np.pi)))  # from the direction to the centre of Earth
        go = u + np.pi + np.where(abs(off) < limb, np.where(off >= 0, limb, -limb), off)
        k = np.floor((go % (2 * np.pi)) / (2 * np.pi) * BINS).astype(int) % BINS
        for d in range(BINS):
            out[:, d] += part[:, 0] * (k == d).mean(1)
    return out / (2 * np.pi / BINS)


h, area, beams = rows()
frames = [Q.orbit(x) for x in h]
P, V = np.array([f[3] for f in frames]), np.array([f[4] for f in frames])  # rows x 3 x dates
NORMAL = np.cross(P, V, axis=1)
COS = np.einsum("rkd,kd->rd", NORMAL, Q.SUN)
NORMAL, COS = NORMAL * np.sign(COS.mean()), abs(COS)  # towards the Sun
light = np.array([directions(x, b) for x, b in zip(h, beams)])  # rows x dates x BINS
HOT = COS**0.25
HOT *= MEAN / np.average(HOT.mean(1), weights=area)


def brightness(o, fan, albedo=0.3):
    """Belt against the planet at its phase, longer than 0.97 um, on every date."""
    up = np.einsum("rkd,k->rd", NORMAL, o)  # sine of the height above the ribbon
    az = np.arctan2(np.einsum("rkd,k->rd", V, o), np.einsum("rkd,k->rd", P, o)) % (2 * np.pi)
    x = az / (2 * np.pi) * BINS - 0.5
    i = np.floor(x).astype(int)
    r, d = np.indices(up.shape)
    seen = light[r, d, i % BINS] * (1 - x + i) + light[r, d, (i + 1) % BINS] * (x - i)
    beam = (area[:, None] * COS * seen * 2 * up / np.sin(fan) ** 2 * ((up > 0) & (up < np.sin(fan)))).sum(0)
    phase = np.arccos(np.clip(o @ Q.SUN, -1, 1))
    planet = (np.sin(phase) + (np.pi - phase) * np.cos(phase)) / np.pi
    return beam / (EARTH**2 * albedo * planet), phase


def flash(o, fan):
    """Mean over the flash, days of one flash (time when the belt is brighter than a tenth of its peak), number a year, phase angle."""
    b, phase = brightness(o, fan)
    if b.max() < 1e-3:
        return 0, 0, 0, 90
    on = b > 0.1 * b.max()
    times = max(1, np.sum(on & ~np.roll(on, 1)))
    return b[on].mean(), on.sum() * 365.25 / Q.K / times, times, (phase[on] * b[on]).sum() / b[on].sum() / D


def observer(latitude, longitude):
    """Unit vector in equatorial axes from ecliptic angles."""
    x, y, z = np.cos(latitude) * np.cos(longitude), np.cos(latitude) * np.sin(longitude), np.sin(latitude)
    return np.array([x, np.cos(Q.TILT) * y - np.sin(Q.TILT) * z, np.sin(Q.TILT) * y + np.cos(Q.TILT) * z])


def circle(latitude, n=24):
    return [observer(s * latitude, l) for l in np.arange(n) * 2 * np.pi / n for s in (1, -1)]


if __name__ == "__main__":
    total = area.sum()
    print(f"{len(h)} orbits, {total / 1e12:.2f} million km2, cosine to the Sun {(area @ COS / total).min():.3f}-{(area @ COS / total).max():.3f}, mean {(area @ COS).mean() / total:.3f}, temperature {np.average(HOT.mean(1), weights=area) - 273.15:.0f} C")
    print(f"share of the deflected light that steers: {100 * np.average(abs(beams).mean(1), weights=area):.0f}%")
    print("Flash, brightness for the geometric albedo 0.3-0.2")
    for inclination in (90, 60, 30):
        b, days, times, phase = np.median([flash(o, FAN) for o in circle((90 - inclination) * D)], axis=0)
        print(f"  fan {FAN / D:.1f}, inclination {inclination}: {b:.2f}-{1.5 * b:.2f}, {days:.0f} days, {times:.1f} a year")
    latitudes = np.arange(-87.5, 90, 5) * D
    observers = [observer(a, l) for a in latitudes for l in np.arange(24) * 2 * np.pi / 24]
    weight = np.repeat(np.cos(latitudes), 24) / np.cos(latitudes).sum() / 24
    spread = lambda values, q=0.5: values[np.argsort(values)][np.searchsorted(np.cumsum(weight[np.argsort(values)]), q)]
    for fan in (FAN, 10 * D, 20 * D):
        t = np.array([flash(o, fan) for o in observers])
        b = spread(t[:, 0])
        print(f"  fan {fan / D:.1f}: median observer {b:.2f}-{1.5 * b:.2f}, {spread(t[:, 1]):.0f} days; {100 * weight[t[:, 0] * 0.3 / 0.25 > 10].sum():.0f}% see it more than 10 times brighter than the planet (albedo 0.25), {100 * weight[t[:, 2] == 0].sum():.0f}% see no flash; two flashes a year {100 * weight[t[:, 2] == 2].sum():.0f}%")
        print(f"    phase angle in the flash: 5-95% of observers {spread(t[:, 3], .05):.0f}-{spread(t[:, 3], .95):.0f} degrees")

    print("Thermal radiation")
    planck = lambda um, T: 1 / np.expm1(6.62607015e-34 * 2.99792458e8 / (um * 1e-6) / 1.380649e-23 / T)
    flux = lambda o: np.einsum("r,rd->d", area, abs(np.einsum("rkd,k->rd", NORMAL, o)) * EMISSIVITY * SIGMA * HOT**4) / np.pi / EARTH**2 / 240
    print(f"  mean over directions {100 * 2 * (area @ (EMISSIVITY * SIGMA * HOT**4)).mean() / (4 * np.pi * EARTH**2 * 240):.1f}% of the flux of Earth")
    for inclination in (90, 60, 30, 0):
        f = np.array([(flux(o).max(), flux(o).min()) for o in circle((90 - inclination) * D)])
        print(f"  inclination {inclination}: maximum {100 * f[:, 0].mean():.0f}% ({100 * f[:, 0].min():.0f}-{100 * f[:, 0].max():.0f}), minimum {100 * f[:, 1].mean():.1f}%")
    T = np.average(HOT.mean(1), weights=area)
    for um, cold in ((11, 280), (15, 220)):  # approximate brightness temperatures of Earth
        print(f"  {um} um, Earth at {cold} K, ribbons at {T:.0f} K: {100 * total / (np.pi * EARTH**2) * EMISSIVITY * planck(um, T) / planck(um, cold):.0f}% face-on")

    print("Transit")
    depth, ratio = (EARTH / 6.957e8) ** 2 * 1e6, area @ COS / (np.pi * EARTH**2)
    share = ratio.mean()
    print(f"  the belt adds {100 * share:.1f}% ({100 * ratio.min():.1f}-{100 * ratio.max():.1f}%), {depth:.1f} -> {depth * (1 + share):.1f} ppm, radius {100 * (np.sqrt(1 + share) - 1):.1f}% larger, density {100 * (1 - (1 + share) ** -1.5):.1f}% lower")
    noise = 50 / np.sqrt(13) * np.sqrt(1.1)  # 50 ppm an hour, 13 hours, a baseline ten times longer
    print(f"  PLATO, magnitude 11: {(5 * noise / (depth * share)) ** 2:.0f} transits for 5 sigma, {(3 * noise / (depth * share)) ** 2:.0f} for 3 sigma")
    k = np.argmin(abs(h - 1451)), 0
    print(f"check with the simulator, {h[k[0]]:.0f} km, 3 January: share of the steering beam {abs(beams[k]):.2f}, direction {np.degrees(np.angle(-beams[k])) % 360:.0f} degrees from the node")
