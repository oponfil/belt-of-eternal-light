"""Direct sunlight that an opaque continuous surface through all circular orbits of BELT intercepts over a year (Sections 4 and 10).
The outline of every strip between two neighbouring orbits is drawn as seen from the Sun; the covered area is counted once."""
import numpy as np
from PIL import Image, ImageDraw

D, R, TOP, SOLAR = np.pi / 180, 6378.137, 5974 + 6378.137, 1361
LOW, HIGH, HALF, N = 1442, 2434, 9000, 1400  # km; half of the side of the picture, km, and its side in pixels
T = np.linspace(0, 2 * np.pi, 241)


def light(day):
    e, anomaly = 0.0167, 2 * np.pi * (day - 3) / 365.2422
    mean = (280.46 + 0.98565 * (day - 1)) * D
    true = mean + 2 * e * np.sin(anomaly)
    dec = np.arcsin(np.sin(23.44 * D) * np.sin(true))
    lead = np.arctan2(np.cos(23.44 * D) * np.sin(true), np.cos(true)) - mean  # right ascension against the mean Sun
    u = np.array([-np.sin(lead), np.cos(lead), 0])  # the picture plane, perpendicular to the rays
    w = np.array([-np.sin(dec) * np.cos(lead), -np.sin(dec) * np.sin(lead), np.cos(dec)])
    rings = []
    for a in R + np.linspace(LOW, HIGH, 60):
        c = -((a / TOP) ** 3.5)  # cosine of the inclination of a Sun-synchronous orbit
        s = np.sqrt(1 - c * c)
        x, y, z = -a * np.sin(T) * c, a * np.cos(T), a * np.sin(T) * s  # the normal is (s, 0, c)
        rings.append(np.stack([x * u[0] + y * u[1], x * w[0] + y * w[1] + z * w[2]], 1))
    picture = Image.new("1", (N, N))
    draw = ImageDraw.Draw(picture)
    for p, q in zip(rings[:-1], rings[1:]):
        for i in range(len(T) - 1):
            strip = (np.array([p[i], p[i + 1], q[i + 1], q[i]]) + HALF) / (2 * HALF) * (N - 1)
            draw.polygon([tuple(v) for v in strip], fill=1)
    area = np.array(picture).sum() * (2 * HALF * 1000 / (N - 1)) ** 2
    return area * SOLAR * ((1 + e * np.cos(anomaly)) / (1 - e * e)) ** 2 / 1e15


if __name__ == "__main__":
    year = np.array([light(day) for day in np.arange(3, 366, 10)])
    print(f"direct light: mean {year.mean():.1f} PW, {year.min():.1f}-{year.max():.1f} PW over the year")
