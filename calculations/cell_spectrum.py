"""Unused sunlight, the Shockley-Queisser limit in space and the narrowest beam (Sections 6 and 9).
The Sun is a black body of 5772 K scaled to 1361 W/m2. The cell radiates from both sides."""
import numpy as np

h, c, k, q, sigma = 6.62607015e-34, 2.99792458e8, 1.380649e-23, 1.602176634e-19, 5.670374e-8
S, SUN, CELL = 1361.0, 5772.0, 310.35
E = np.linspace(0.05, 8, 160001) * q
dE = E[1] - E[0]
sun = 2 * np.pi / (h**3 * c**2) * E**3 / np.expm1(E / k / SUN) * S / (sigma * SUN**4)


def share(short, long):
    """Share of sunlight between two wavelengths in micrometres."""
    return sun[(E > h * c / (long * 1e-6)) & (E < h * c / (short * 1e-6))].sum() * dE / S


def limit(gap, top=None):
    """Largest efficiency of one junction that absorbs photons from gap to top, eV."""
    m = (E >= gap * q) & (E < (top * q if top else np.inf))
    light = q * (sun[m] / E[m]).sum() * dE
    g = E >= gap * q
    dark = 2 * q * 2 * np.pi / (h**3 * c**2) * (E[g] ** 2 * np.exp(-E[g] / k / CELL)).sum() * dE
    v = np.linspace(0, gap, 4001)
    return (v * (light - dark * np.expm1(np.minimum(v * q / k / CELL, 700)))).max() / S


for gap in (1.12, 1.28, 1.42):
    print(f"gap {gap} eV = {h * c / gap / q * 1e6:.2f} um: {100 * sun[E < gap * q].sum() * dE / S:.0f}% of sunlight is not used, limit {100 * limit(gap):.1f}%")
gaps = np.arange(1.0, 1.6, 0.01)
best = max(gaps, key=limit)
print(f"best gap {best:.2f} eV, limit {100 * limit(best):.1f}%")
tops = np.arange(1.6, 2.4, 0.02)
top = max(tops, key=lambda t: limit(1.28, t) + limit(t))
print(f"two junctions, 1.28 and {top:.2f} eV: limit {100 * (limit(1.28, top) + limit(top)):.1f}%")
print(f"share of sunlight at 0.97-1.67 um {100 * share(0.97, 1.67):.1f}%, longer than 1.67 um {100 * share(1.67, 24):.1f}%, 0.47-1.67 um {100 * share(0.47, 1.67):.1f}%")

# The beam cannot be brighter than the Sun. If it is not wider than the Sun sideways, it fills the angles 0..fan above
# the panel, with sin(fan)^2 = pi sin(rho)^2 / rho, and the light at the angle g is proportional to sin g cos g.
rho = np.radians(0.26656)
fan = np.arcsin(np.sqrt(np.pi * np.sin(rho) ** 2 / rho))
g = np.linspace(0, fan, 100001)
w = np.sin(g) * np.cos(g)
print(f"narrowest beam: 90 to {90 + np.degrees(fan):.1f} degrees from sunlight, mean {90 + np.degrees((g * w).sum() / w.sum()):.1f}")
print(f"Landauer limit at {CELL:.0f} K for 5.212 PW: {5.212e15 / (k * CELL * np.log(2)):.2g} bits per second")
