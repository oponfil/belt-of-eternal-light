"""Batteries that solar plants in deserts would need to work around the clock (Section 2).
Usage: python battery_storage.py            use the saved data
       python battery_storage.py download   repeat the download into data/

Data: hourly sunlight on a horizontal surface in 2024, W/m2, at ten desert points (NASA POWER, ALLSKY_SFC_SW_DWN).
The plant feeds a constant load. "Excess" is its mean output divided by the load. The storage covers 99% of the load over the year, with a loss of 10%."""
import json
import sys
import urllib.request
from pathlib import Path

import numpy as np

DATA = Path(__file__).parent / "data" / "desert_hourly_nasa_power.json"
POINTS = {"Sahara": (23, 10), "Arabia": (21, 50), "Australia": (-25, 130), "Atacama": (-23, -69), "Kalahari": (-24, 21), "Sonora": (32, -113),
          "Gobi": (42, 103), "Taklamakan": (39, 83), "Kazakhstan": (45, 65), "Iran": (33, 56)}
POWER = 5.212e15         # electricity of BELT, W
NIGHT = 14               # storage in the best deserts, hours
DENSITY = 180            # lithium iron phosphate cells, Wh/kg
LITHIUM = 6.94 / 26.80 / 3.2     # least lithium in such a cell, g/Wh: molar mass, ampere-hours per mole, volts
BELT, RESOURCES = 4.12e12, 1.5e11   # mass of BELT and lithium resources of the world (USGS, 2026), kg


def download():
    rows = {}
    for name, (lat, lon) in POINTS.items():
        url = ("https://power.larc.nasa.gov/api/temporal/hourly/point?parameters=ALLSKY_SFC_SW_DWN&community=RE"
               f"&longitude={lon}&latitude={lat}&start=20240101&end=20241231&format=JSON&time-standard=UTC")
        values = json.load(urllib.request.urlopen(url, timeout=60))["properties"]["parameter"]["ALLSKY_SFC_SW_DWN"].values()
        rows[name] = [round(max(v, 0)) for v in values]
    DATA.write_text(json.dumps(rows, separators=(",", ":")))


def served(output, capacity):
    """Share of the load that is covered in two equal years, starting with full batteries."""
    charge, total = capacity, 0
    for v in np.r_[output, output]:
        if v >= 1:
            charge, total = min(capacity, charge + .9 * (v - 1)), total + 1
        else:
            used = min(charge, 1 - v)
            charge, total = charge - used, total + v + used
    return total / (2 * len(output))


def hours(sun, excess):
    output, low, high = np.array(sun) / np.mean(sun) * excess, 0, 3000
    for _ in range(14):
        middle = (low + high) / 2
        low, high = (low, middle) if served(output, middle) >= .99 else (middle, high)
    return high


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "download":
        download()
    for name, sun in json.loads(DATA.read_text()).items():
        print(f"{name:11s} {np.mean(sun):.0f} W/m2, storage in hours of the load: " + ", ".join(f"{hours(sun, e):.0f} at excess {e}" for e in (1.3, 1.6, 2)))
    energy = POWER * NIGHT
    print(f"{NIGHT} hours of {POWER / 1e15:.2f} PW: {energy / 1e12:.0f} TWh")
    print(f"cells: {energy / DENSITY / 1e12:.0f} billion t, {energy / DENSITY / BELT:.0f} times the mass of BELT")
    print(f"lithium: at least {energy * LITHIUM / 1e15:.1f} billion t, {energy * LITHIUM / 1000 / RESOURCES:.0f} times the resources of the world")
