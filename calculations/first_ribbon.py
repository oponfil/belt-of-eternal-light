"""The first ribbons, launched from Earth (Section 12): roll, rocket, climb from 500 km to the lower orbits of BELT on electric engines.
Usage: python first_ribbon.py

The ribbon spirals up and turns its plane to stay Sun-synchronous; air drag comes from drag.py. The rocket is a rough scaling of
Starship V3; its dry masses are not published, so they are taken in two variants, cautious and optimistic."""
import numpy as np

import drag as G

R, MU, G0 = G.R, G.MU, 9.81
LENGTH, WIDTH, MASS, THICK, CORE = 28.9e3, 17.0, 147.4e3, 0.5e-3, 1.0  # m, m, kg, thickness with the space between turns, m, core of the roll, m
POWER, IMPULSE, EFFICIENCY, TOP = 1e6, 3000.0, 0.6, 1442  # W, s, share of power in the jet, km
AREA = LENGTH * WIDTH / 1e6  # km2
H = np.arange(400, 1001, 20.0)

speed = lambda h: np.sqrt(MU / (R + h * 1e3))
tilt = lambda h: np.arccos(-G.TURN / (1.5 * G.J2 * np.sqrt(MU / (R + h * 1e3) ** 3) * (R / (R + h * 1e3)) ** 2))


def payload(size, h, ship, booster, back):
    """Payload in t that a two-stage reusable rocket brings to a Sun-synchronous orbit at the altitude h, km, by bisection. size is relative to
    Starship V3 with 3650 + 1600 t of propellant; ship, booster: dry masses, t; back: share of the propellant of the booster for its return."""
    a, b = R + 2e5, R + h * 1e3
    spin = -465.1 * (b / 12352e3) ** 3.5  # rotation of Earth along the track
    up = np.sqrt(MU * (2 / a - 2 / (a + b))) - spin + 1500  # losses of 1500 m/s
    circle = np.sqrt(MU / b) - np.sqrt(MU * (2 / b - 2 / (a + b)))
    low, first, second = ship * size, 340 * 9.80665, 368 * 9.80665
    land = low * (np.exp((circle + 500) / second) - 1)
    lo, hi = 0.0, 3000.0 * size
    for _ in range(60):
        p = (lo + hi) / 2
        upper = low + 1600 * size + p
        full = upper + (booster + 3650) * size
        dv = first * np.log(full / (full - 3650 * size * (1 - back))) + second * np.log(upper / (low + p + land))
        lo, hi = (p, hi) if dv >= up + circle else (lo, p)
    return lo


def size(target, *a):
    lo, hi = 0.1, 20.0
    for _ in range(60):
        k = (lo + hi) / 2
        lo, hi = (lo, k) if payload(k, *a) >= target else (k, hi)
    return hi


if __name__ == "__main__":
    print(f"roll: diameter {np.sqrt(4 / np.pi * LENGTH * THICK + CORE**2):.1f} m, width {WIDTH:.0f} m, {MASS / 1e3:.0f} t; light {AREA * 1361 * 0.93:.0f} MW, electricity {AREA * 1361 * 0.93 * 0.3:.0f} MW")
    thrust = 2 * EFFICIENCY * POWER / (G0 * IMPULSE)
    light = AREA * np.array([G.forces(h, "low")[1].mean() for h in H])
    for start in (500, 600):
        for name, rocket in (("cautious", (170, 290, 0.09)), ("optimistic", (130, 240, 0.07))):
            print(f"{start} km, {name} masses: Starship V3 brings {payload(1, start, *rocket):.0f} t; {MASS / 1e3:.0f} t need a rocket {size(MASS / 1e3, start, *rocket):.2f} times larger")
        print(f"{start} km: deflected light pushes with {np.interp(start, H, light):.2f} N")
        for sun in G.AIR:
            air = AREA * np.array([G.forces(h, sun)[0].mean() for h in H])
            x = np.arange(start, TOP, 1.0)
            net = thrust - np.where(x <= 1000, np.interp(x, H, air), 0)
            dv = -np.diff(speed(np.append(x, TOP)))
            turn = np.pi / 2 * speed(900) * (tilt(TOP) - tilt(start)) * dv / dv.sum()  # thrust across the orbit works well on a part of a turn only
            t = (np.hypot(dv, turn) * MASS / net).sum()
            print(f"  {sun} solar activity: drag {np.interp(start, H, air):.1f} N, {thrust:.0f} N of thrust lift it in {t / 86400:.0f} days with {thrust * t / (G0 * IMPULSE) / 1e3:.1f} t of propellant")
