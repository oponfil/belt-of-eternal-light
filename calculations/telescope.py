"""BELT as a radio telescope and a radar (Section 12): resolution, thermal radiation of a planet, a distant transmitter, an asteroid.
Usage: python telescope.py

Rough estimate: antennas cover the whole dark side of the ribbons, half of the area works, noise temperature of 300 K, no interference.
An interferometer combines waves received at the same time, so its base is the width of the belt and not the orbit of Earth."""
from math import pi, sqrt

import numpy as np

K, C, PC, LY, AU = 1.380649e-23, 2.998e8, 3.0857e16, 9.4607e15, 1.496e11
AREA, BASE, NOISE = 28.9e6 * 28.9e3 * 17, 2 * (6378 + 2434) * 1e3, 300.0  # m2, m, K
WORKS, EARTH, ARCSEC = 0.5 * AREA, 6.371e6, pi / 180 / 3600


def warm(distance, wave, hours=1, band=0.2):
    """Signal to noise for a planet like Earth at 255 K, two polarizations."""
    flux = 2 * K * 255 / wave**2 * pi * (EARTH / distance) ** 2
    return flux * WORKS / (2 * K * NOISE) * sqrt(2 * band * C / wave * 3600 * hours)


def across(distance, wave, base=BASE):
    """Width of a planet like Earth in elements of resolution."""
    return 2 * EARTH / distance / (wave / base)


if __name__ == "__main__":
    print(f"area {AREA / 1e12:.1f} million km2, {AREA / (pi * 150**2):.1e} times the illuminated part of FAST, 300 m across; base {BASE / 1e3:.0f} km")
    for wave in (0.21, 0.01, 0.001, 5e-7):
        print(f"wave {wave:g} m: resolution {wave / BASE / ARCSEC * 1e6:.3g} microarcseconds, a twentieth of the wave {wave / 20 * 1e3:.2g} mm; Earth at 10 pc is {across(10 * PC, wave):.2g} elements wide, at 4.25 light years {across(4.25 * LY, wave):.2g}")
    print(f"planet at 1 AU from its star, 10 pc: {0.1 * ARCSEC / (0.01 / BASE):.0f} elements away at 1 cm")
    print(f"thermal radiation in 1 h: 10 pc, 1 cm: {warm(10 * PC, 0.01):.0f} sigma; 4.25 light years, 1 mm: {warm(4.25 * LY, 0.001):.1e} sigma")
    narrow = 10 * K * NOISE / sqrt(3600)  # W, 10 sigma in 1 h, band of 1 Hz
    print(f"transmitter of 1 MW in all directions: 10 sigma in 1 h up to {sqrt(1e6 * WORKS / (4 * pi * narrow)) / LY:.0f} light years")
    for name, base in (("the Moon", 3.84e8), ("4 million km", 4e9), ("1 AU", AU)):
        print(f"with a second antenna at {name}: Earth at 10 pc is {across(10 * PC, 0.01, base):.2g} elements wide at 1 cm")
    power, far = 0.01 * 5.2e15, 5 * AU
    lit = 0.5 * power / (pi / 4 * (0.03 / BASE * far) ** 2)
    print(f"radar, 1% of the electricity, 3 cm: echo of a 100 m asteroid at 5 AU {lit * 0.1 * pi * 50**2 / (4 * pi * far**2) * WORKS / (K * NOISE):.1e} times the noise in 1 Hz")
    # Thermal light received half a year apart has no common phase: correlation of two antennas for simultaneous and for separate records
    g = np.random.default_rng(1)
    record = lambda: g.normal(size=400000) + 1j * g.normal(size=400000)
    source, later = record(), record()
    first, second, half_year = source + record(), source + record(), later + record()
    link = lambda a, b: abs(np.vdot(a, b)) / sqrt(np.vdot(a, a).real * np.vdot(b, b).real)
    print(f"correlation of the same radiation: {link(first, second):.3f} if received together, {link(first, half_year):.3f} if half a year apart")
