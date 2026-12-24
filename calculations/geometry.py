"""Edges of the belt on dawn-dusk Sun-synchronous orbits, and the Kardashev index (Sections 3 and 4)."""
import numpy as np
from scipy.optimize import brentq, minimize_scalar

YEAR = 365.2422 * 86400


def edges(name, R, J2, mu, tilt, rho):
    """R in km, mu in km3/s2, tilt of the equator and angular radius of the Sun in degrees."""
    tilt, rho = np.radians(tilt), np.radians(rho)
    turn = 2 * np.pi / YEAR
    inclination = lambda a: np.arccos(-turn / (1.5 * J2 * np.sqrt(mu / a**3) * (R / a) ** 2))
    psi = lambda a: inclination(a) - np.pi / 2 + tilt
    # q = 0: rays from the centre of the Sun, q = 1: from the edge of its disk
    lower = lambda q: brentq(lambda a: a * np.cos(psi(a)) - q * a * np.sin(psi(a)) * np.tan(rho) - R, R + 1000, R + 1900) - R
    width = lambda a, q: a * np.cos(psi(a)) - q * a * np.sin(psi(a)) * np.tan(rho)
    upper = lambda q: minimize_scalar(lambda a: -width(a, q), bounds=(R + 1500, R + 3200), method="bounded", options={"xatol": 1e-6}).x - R
    print(f"{name}\n  lower edge: {lower(1):.1f} km for the whole disk of the Sun, {lower(0):.1f} km for its centre")
    print(f"  largest projected width: at {upper(0):.1f} km for the centre, {upper(1):.1f} km for the edge of the disk")
    top = R + upper(0)
    print(f"  semi-minor axis at 2430 km is smaller than the largest one by {top * np.cos(psi(top)) - (R + 2430) * np.cos(psi(R + 2430)):.2f} km")


edges("full constants", 6378.137, 1.08262668e-3, 398600.4418, 23.4393, 0.26656)
edges("constants rounded as in the paper", 6378, 1.0826e-3, 398600, 23.44, 0.267)

print("Kardashev index K = (log10 P - 6) / 10, P in PW")
for name, p in (("geometric limit", 11.69), ("100 g/m2", 8.641), ("200 g/m2", 10.233), ("300 g/m2", 10.750), ("500 g/m2", 11.155),
                ("300 g/m2, electricity only", 3.225), ("9 PW", 9.0)):
    print(f"  {name:28s} {p:7.3f}  K = {(np.log10(p * 1e15) - 6) / 10:.4f}")
