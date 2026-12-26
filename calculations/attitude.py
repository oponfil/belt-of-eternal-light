"""Torque of Earth's gravity on a panel that faces the Sun, against the largest torque of sunlight (Appendix A).

The panel is a flat rigid square of uniform density. The mean torque of gravity over one revolution is
1.5 n^2 (m L^2 / 12) sin(psi) cos(psi), where psi is the angle between sunlight and the normal to the plane of the orbit.
Sunlight turns the panel most when one half reflects all light straight back and the other half absorbs it: the extra
force P L^2 / 2 has the arm L / 4. The ratio is proportional to the side L and to the density."""
import numpy as np

R, MU, J2, YEAR = 6378.137e3, 3.986004418e14, 1.08262668e-3, 365.2422 * 86400
TILT, PRESSURE, D = np.radians(23.4393), 1361 / 2.998e8, np.pi / 180
SIDE, DENSITY = 1000.0, 0.3  # m, kg/m2

M = 2 * np.pi * np.arange(3650) / 3650
mean_sun = M + 282.9 * D
lon, node = mean_sun + 0.0334 * np.sin(M), mean_sun + np.pi / 2
SUN = np.array([np.cos(lon), np.cos(TILT) * np.sin(lon), np.sin(TILT) * np.sin(lon)])
light = PRESSURE * SIDE**2 / 2 * SIDE / 4
inertia = DENSITY * SIDE**4 / 12

print(f"largest torque of sunlight: {light:.0f} N m")
for h in (1442, 2434):
    a = R + h * 1e3
    i = np.arccos(-2 * np.pi / YEAR / (1.5 * J2 * np.sqrt(MU / a**3) * (R / a) ** 2))
    normal = np.array([np.sin(node) * np.sin(i), -np.cos(node) * np.sin(i), np.cos(i) + 0 * node])
    cos = abs((normal * SUN).sum(0))
    ratio = 1.5 * MU / a**3 * inertia * cos * np.sqrt(1 - cos**2) / light
    print(f"{h} km: gravity is {ratio.mean():.1f} times stronger on average over a year, up to {ratio.max():.1f} times in June")
