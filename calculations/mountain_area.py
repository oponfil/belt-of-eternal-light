"""Sunlight on treeless mountains outside the deserts (Section 2).
Usage: python mountain_area.py            use the saved data
       python mountain_area.py download   repeat the download into data/ (a few minutes; needs scipy and pillow)

Mountains follow the UNEP-WCMC classes of Kapos et al. (2000): 2500 m and higher; from 1500 m with a slope of at least 2 degrees; from 1000 m with a slope
of at least 5 degrees or a height range above 300 m within 7 km; from 300 m with such a range. The relief is ETOPO1 along every second parallel up to
54 degrees, the land cover is MODIS MCD12Q1 of 2022 (IGBP classes) on a 0.05 degree map of NASA GIBS.
Data: area of land and of mountains in million km2 for each class, and 500 random points on mountains without forest and open woodland, equal in area:
latitude, longitude, height in m, land cover class, sunlight in W/m2, rain in mm a year (NASA POWER climatology)."""
import io
import json
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

DATA = Path(__file__).parent / "data" / "mountains.json"
FOREST = [1, 2, 3, 4, 5, 8]          # forest and woody savanna (open woodland)
EXCLUDED = [11, 12, 13, 14, 15]      # wetlands, cropland, cities, cropland mosaic, ice
COLORS = {1: (33, 138, 33), 2: (49, 204, 49), 3: (152, 204, 49), 4: (150, 250, 150), 5: (141, 186, 141), 6: (186, 141, 141), 7: (245, 222, 179),
          8: (218, 235, 157), 9: (255, 213, 0), 10: (240, 185, 103), 11: (71, 131, 181), 12: (250, 239, 115), 13: (255, 0, 0), 14: (153, 147, 86),
          15: (255, 255, 255), 16: (191, 191, 189)}


def get(url):
    for attempt in range(5):
        try:
            return urllib.request.urlopen(url, timeout=60).read()
        except Exception:
            time.sleep(2 + 3 * attempt)
    raise RuntimeError(f"no answer from {url}")


def land_cover():
    from PIL import Image
    url = ("https://gibs.earthdata.nasa.gov/wms/epsg4326/best/wms.cgi?SERVICE=WMS&REQUEST=GetMap&VERSION=1.1.1&SRS=EPSG:4326&BBOX=-180,-60,180,60"
           "&LAYERS=MODIS_Combined_L3_IGBP_Land_Cover_Type_Annual&WIDTH=7200&HEIGHT=2400&FORMAT=image/png&TIME=2022-01-01")
    image = np.array(Image.open(io.BytesIO(get(url))))[:, :, :3]
    classes = np.zeros(image.shape[:2], int)
    for k, color in COLORS.items():
        classes[(image == color).all(2)] = k
    return classes


def strip(lat):
    return get(f"https://upwell.pfeg.noaa.gov/erddap/griddap/etopo180.nc?altitude%5B({lat - .1:.2f}):1:({lat + .1:.2f})%5D%5B(-180):1:(180)%5D")


def relief(content, cover):
    """Rows for one parallel: latitude, longitude, height, mountain or not, land cover, area in million km2."""
    from scipy.io import netcdf_file
    from scipy.ndimage import maximum_filter, minimum_filter
    file = netcdf_file(io.BytesIO(content), mmap=False)
    lats, lons, z = (np.array(file.variables[n][:], float) for n in ("latitude", "longitude", "altitude"))
    m, up = len(lats) // 2, 4                                      # 7 km is about 4 arc minutes
    c = np.cos(np.radians(lats[m]))
    size = (2 * up + 1, 2 * int(np.ceil(7 / (1.853 * c))) + 1)
    near = z[m - up:m + up + 1]
    span = (maximum_filter(near, size, mode="wrap") - minimum_filter(near, size, mode="wrap"))[up]
    h = z[m]
    slope = np.degrees(np.arctan(np.hypot((np.roll(h, -1) - np.roll(h, 1)) / (3706 * c), (z[m + 1] - z[m - 1]) / 3706)))
    mountain = (h >= 2500) | (h >= 1500) & (slope >= 2) | (h >= 1000) & ((slope >= 5) | (span > 300)) | (h >= 300) & (span > 300)
    kind = cover[min(2399, int((60 - lats[m]) * 20)), np.clip(((lons + 180) * 20).astype(int), 0, 7199)]
    n = len(lons)
    return np.c_[np.full(n, lats[m]), lons, h, mountain, kind, np.full(n, c * 111.2 * 2 * 111.2 / 60 / 1e6)][:-1]


def power(point):
    url = ("https://power.larc.nasa.gov/api/temporal/climatology/point?parameters=ALLSKY_SFC_SW_DWN,PRECTOTCORR"
           f"&community=RE&longitude={point[1]:.3f}&latitude={point[0]:.3f}&format=JSON")
    values = json.loads(get(url))["properties"]["parameter"]
    return values["ALLSKY_SFC_SW_DWN"]["ANN"] * 1000 / 24, values["PRECTOTCORR"]["ANN"] * 365.25


def download():
    cover = land_cover()
    with ThreadPoolExecutor(5) as pool:
        rows = np.concatenate([relief(s, cover) for s in pool.map(strip, range(-54, 55, 2))])
        rows = rows[rows[:, 4] > 0]
        mountain = rows[:, 3] == 1
        table = {k: [round(float(rows[(rows[:, 4] == k) & w, 5].sum()), 3) for w in (True, mountain)] for k in COLORS}
        treeless = rows[mountain & ~np.isin(rows[:, 4], FOREST)]
        total, n = np.cumsum(treeless[:, 5]), 500
        points = treeless[np.searchsorted(total, (np.arange(n) + np.random.default_rng(1).random(n)) / n * total[-1])]
        light = list(pool.map(power, points))
    save(table, points, light)


def save(table, points, light):
    sample = [[round(float(v), 2) for v in (p[0], p[1], p[2])] + [int(p[4])] + [round(float(v), 1) for v in q] for p, q in zip(points, light)]
    DATA.write_text(json.dumps({"area": table, "sample": sample}))


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "download":
        download()
    data = json.loads(DATA.read_text())
    area = {int(k): v for k, v in data["area"].items()}
    mountains, forest = sum(v[1] for v in area.values()), sum(area[k][1] for k in FOREST)
    sample = np.array(data["sample"])
    kind, flux, dry = sample[:, 3], sample[:, 4], sample[:, 5] < 250
    free = ~dry & ~np.isin(kind, EXCLUDED)
    cell = (mountains - forest) / len(sample)
    print(f"land up to 55 degrees: {sum(v[0] for v in area.values()):.0f} million km2, mountains {mountains:.1f}, of them forest and open woodland {forest:.1f}")
    print(f"already counted as deserts: {cell * dry.sum():.1f}; cropland, cities, wetlands and ice: {cell * (~dry & ~free).sum():.1f} million km2")
    print(f"treeless mountains outside the deserts: {cell * free.sum():.1f} million km2, {flux[free].mean():.0f} W/m2, {cell * flux[free].sum() / 1000:.1f} PW")
