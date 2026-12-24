"""Sunlight on dry land and on the ocean (Section 2), from the NASA POWER climatology.
Usage: python ground_area.py            use the saved data
       python ground_area.py download   repeat the download into data/ (needs the package global-land-mask)

Rows of the data: latitude, longitude, ALLSKY_SFC_SW_DWN, ALLSKY_SFC_SW_UP, TOA_SW_DWN (kWh/m2/day), CLOUD_AMT, CLOUD_OD, PW,
and for land also the rain in mm a year and the temperature in C. Land: a 5 degree grid, ocean: a 10 degree grid up to 40 degrees."""
import json
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

DATA = Path(__file__).parent / "data"
LAND, OCEAN = DATA / "land_nasa_power.json", DATA / "ocean_nasa_power.json"
SKY = ["ALLSKY_SFC_SW_DWN", "ALLSKY_SFC_SW_UP", "TOA_SW_DWN", "CLOUD_AMT", "CLOUD_OD", "PW"]


def ask(point, names):
    url = ("https://power.larc.nasa.gov/api/temporal/climatology/point?parameters=" + ",".join(names)
           + f"&community=RE&longitude={point[1]}&latitude={point[0]}&format=JSON")
    for attempt in range(5):
        try:
            values = json.load(urllib.request.urlopen(url, timeout=30))["properties"]["parameter"]
            return [values[n]["ANN"] for n in names]
        except Exception:
            time.sleep(2 + 3 * attempt)
    raise RuntimeError(f"no answer for {point}")


def download():
    from global_land_mask import globe
    grid = lambda lats, lons: [(float(a), float(b)) for a in lats for b in lons]
    land = [p for p in grid(np.arange(-52.5, 55, 5), np.arange(-177.5, 180, 5)) if globe.is_land(*p)]
    ocean = [p for p in grid(np.arange(-35, 36, 10), np.arange(-175, 180, 10)) if not globe.is_land(*p)]
    with ThreadPoolExecutor(5) as pool:
        rows = list(pool.map(lambda p: list(p) + ask(p, SKY + ["PRECTOTCORR", "T2M"]), land))
        for r in rows:
            r[8] *= 365.25
        LAND.write_text(json.dumps(rows))
        OCEAN.write_text(json.dumps(list(pool.map(lambda p: list(p) + ask(p, SKY), ocean))))


def load(path, step):
    """Mean flux in W/m2, area of the cell in m2, and the rows."""
    rows = np.array([r for r in json.loads(path.read_text()) if min(r[2:5]) > 0 and r[7] > 0], float)
    return rows[:, 2] * 1000 / 24, np.cos(np.radians(rows[:, 0])) * (step * 111.2e3) ** 2, rows


if len(sys.argv) > 1 and sys.argv[1] == "download":
    download()
flux, area, rows = load(LAND, 5)
dry = rows[:, 8] < 250
power, total = (flux * area)[dry].sum(), area[dry].sum()
print(f"land with less than 250 mm of rain a year, up to 55 degrees: {total / 1e12:.0f} million km2, {100 * total / 1.49e14:.0f}% of land, {power / total:.0f} W/m2, {power / 1e15:.1f} PW")
print(f"a panel in orbit receives {1361 / (power / total):.1f} times more")
flux, area, rows = load(OCEAN, 10)
need = 10.75e15
order = np.argsort(-flux)
collected = np.cumsum((flux * area)[order])
n = np.searchsorted(collected, need)
small = area[order][:n].sum() + (need - collected[n - 1]) / flux[order][n]
large = need * area.sum() / (flux * area).sum()
print(f"ocean up to 40 degrees, 10.75 PW: {small / 1e12:.0f} million km2 in the sunniest places, {large / 1e12:.0f} if spread evenly, {100 * small / 3.61e14:.0f}-{100 * large / 3.61e14:.0f}% of the ocean")
