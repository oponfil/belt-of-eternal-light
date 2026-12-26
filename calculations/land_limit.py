"""Sunlight that real solar plants could collect if they covered all land (Section 2).
Usage: python land_limit.py [download]        the download needs the package global-land-mask

In a real plant the rows of panels stand apart: they take 53% of its area if they are fixed and 42% if they turn after the Sun around
a horizontal north-south axis (Stid et al. 2025, plants of the USA). Tilted panels receive more light than level ground.
For fixed panels NASA POWER gives the light at the best tilt for the year. For turning ones it is found here from the monthly
direct and diffuse light. Rows never shade each other here and no plant collects more than falls on its land, so the results are upper estimates.
Rows of the data: latitude, longitude, width of the cell in degrees, light on level ground and at the best tilt for the year,
then 12 months of direct light on a plane facing the Sun and of diffuse light, kWh/m2 a day."""
import json
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from mountain_area import EXCLUDED

DATA = Path(__file__).parent / "data" / "all_land_nasa_power.json"
MONTHS = "JAN FEB MAR APR MAY JUN JUL AUG SEP OCT NOV DEC".split()
NAMES = ["ALLSKY_SFC_SW_DWN", "SI_TILTED_AVG_OPTIMAL", "ALLSKY_SFC_SW_DNI", "ALLSKY_SFC_SW_DIFF"]
FIXED, TURNING, LAND, NEED = 0.53, 0.42, 149e12, 17.373
HILLS = 2.6  # PW on the level ground of treeless mountains outside the deserts, from mountain_area.py


def ask(point):
    lat, lon, width = point
    url = ("https://power.larc.nasa.gov/api/temporal/climatology/point?parameters=" + ",".join(NAMES)
           + f"&community=RE&longitude={lon}&latitude={lat}&format=JSON")
    for attempt in range(6):
        try:
            v = json.load(urllib.request.urlopen(url, timeout=30))["properties"]["parameter"]
            return [lat, lon, width, v[NAMES[0]]["ANN"], v[NAMES[1]]["ANN"], *(v[n][m] for n in NAMES[2:] for m in MONTHS)]
        except Exception:
            time.sleep(2 + 3 * attempt)
    raise RuntimeError(f"no answer for {point}")


def download():
    from global_land_mask import globe
    points = []
    for lat in np.arange(-87.5, 85, 5):
        width = 5 if abs(lat) < 60 else 10 if abs(lat) < 75 else 20
        points += [(float(lat), float(lon), width) for lon in np.arange(-180 + width / 2, 180, width) if lat < -84 or globe.is_land(lat, lon)]
    with ThreadPoolExecutor(5) as pool:
        DATA.write_text(json.dumps(list(pool.map(ask, points))))


def turning(lat, direct, diffuse):
    """Light on a plane that turns around a horizontal north-south axis, kWh/m2 a day, for one month each."""
    total, hour, lat = 0, np.radians(np.arange(-180, 180, 1.0)), np.radians(lat)
    for month in range(12):
        dec = np.radians(23.44) * np.sin(2 * np.pi * (30.4 * month + 15 - 80) / 365.25)
        up = np.sin(lat) * np.sin(dec) + np.cos(lat) * np.cos(dec) * np.cos(hour)
        east = np.cos(dec) * np.sin(hour)
        w = np.where(up > 0, np.maximum(up, 0) ** 0.3, 0)  # direct light is weaker while the Sun is low
        if w.sum() and direct[month] > 0:
            tilt = np.arctan2(abs(east), np.maximum(up, 1e-9))
            total += direct[month] * (w * np.hypot(up, east)).sum() / w.sum() + max(diffuse[month], 0) * ((1 + np.cos(tilt)) / 2 * w).sum() / w.sum()
        else:
            total += max(diffuse[month], 0)
    return total / 12


if __name__ == "__main__":
    if sys.argv[1:] == ["download"]:
        download()
    rows = np.array(json.loads(DATA.read_text()), float)
    bad = (rows[:, 3] <= 0) | (rows[:, 4] <= 0)
    lat, level, tilted = rows[:, 0], rows[:, 3], np.maximum(rows[:, 3], rows[:, 4])  # near the equator the best plane is level
    area = np.cos(np.radians(lat)) * 5 * rows[:, 2] * 111.2e3**2
    print(f"{len(rows)} points, {bad.sum()} without data, land {area.sum() / 1e12:.0f} million km2 (scaled to 149)")
    area *= LAND / area.sum()
    turn = np.array([turning(r[0], r[5:17], r[17:29]) for r in rows])
    unit = 1000 / 24 / 1e15
    for name, on in (("all land", lat > -91), ("without Antarctica", lat > -60), ("up to 55 degrees", abs(lat) < 55)):
        total = lambda x: (x * area)[on].sum() * unit
        fixed, turned = np.minimum(FIXED * tilted, level), np.minimum(TURNING * turn, level)
        print(f"{name}, {area[on].sum() / 1e12:.0f} million km2: on the ground {total(level):.1f} PW ({total(level) / area[on].sum() * 1e15:.0f} W/m2); "
              f"fixed rows {total(fixed):.1f}, turning rows {total(turned):.1f}, the better of the two everywhere {total(np.maximum(fixed, turned)):.1f} PW; needed {NEED:.1f}")
    old = np.array([r for r in json.loads((DATA.parent / "land_nasa_power.json").read_text()) if min(r[2:5]) > 0 and r[8] < 250], float)
    hills = np.array(json.loads((DATA.parent / "mountains.json").read_text())["sample"])
    hills = hills[(hills[:, 5] >= 250) & ~np.isin(hills[:, 3], EXCLUDED)]
    places = np.r_[np.c_[old[:, :2], old[:, 2] * 1000 / 24 * np.cos(np.radians(old[:, 0])) * (5 * 111.2e3) ** 2 / 1e15], np.c_[hills[:, :2], hills[:, 4] / hills[:, 4].sum() * HILLS]]
    near = [np.argmin((lat - a) ** 2 + (((rows[:, 1] - b + 180) % 360 - 180) * np.cos(np.radians(a))) ** 2) for a, b in places[:, :2]]
    print(f"deserts and treeless mountains: on the ground {places[:, 2].sum():.1f} PW, fixed rows {(places[:, 2] * (np.minimum(FIXED * tilted, level) / level)[near]).sum():.1f}, turning rows {(places[:, 2] * (TURNING * turn / level)[near]).sum():.1f} PW")
    for low, high in ((0, 15), (15, 35), (35, 55), (55, 90)):
        on = (abs(lat) >= low) & (abs(lat) < high)
        print(f"latitudes {low}-{high}: on the ground {(level * area)[on].sum() / area[on].sum() / 24e-3:.0f} W/m2, tilted {(tilted / level * area)[on & ~bad].sum() / area[on & ~bad].sum():.2f} times more, turning {(turn / level * area)[on].sum() / area[on].sum():.2f}")
