"""The best shape of a panel of 1 km2 for a given mass (Appendix A): angle and ratio of the sides.
Usage: python best_shape.py            table of the best shapes from data/shape_power.json, under a minute
       python best_shape.py maps       the same and the two maps: figures/map_power.png, figures/map_choice.png and figures/fig_choice_ru.tex
       python best_shape.py power      recompute data/shape_power.json with layout.py, about 20 minutes on 8 cores

Light grows as the panel gets longer across the orbit, but a sharp or long panel needs more ballast against gravity. So for a given
density of the panel and mass of the film we drop the shapes that do not fit (panel_design.py) and take the brightest of the rest.
"longer" is the slanted side divided by the base. The number of orbits is whole, so differences below 1% are not reliable."""
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.interpolate import RegularGridInterpolator

import layout
import panel_design

HERE = Path(__file__).parent
ANGLES, LONGER = (35, 40, 45, 50, 53, 55, 60, 65, 75, 90), (1, 1.25, 1.5, 2, 3)
SIDES = {0: (0.97, 1.0, 1.03), 200: (1.0,), 300: (0.97, 1.0, 1.03), 500: (1.0,)}  # panels of close sizes, the power is averaged
A, LN = np.arange(35, 90.01, 0.5), np.linspace(0, np.log(3), 111)


def light(task):
    density, angle, longer = task
    return float(np.mean([layout.summary(dict(angle=float(angle), ratio=1 / longer, side=s, density=density))["direct"] for s in SIDES[density]]))


def on_grid(axes, values):
    return RegularGridInterpolator(axes, values)(np.stack(np.meshgrid(A, LN, indexing="ij"), -1))


def needed(film):
    """Smallest density of the panel in g/m2 that holds the film, kg/m2."""
    angles, logs = np.arange(35, 91, 2.5), np.linspace(0, np.log(3), 15)
    kept, table = panel_design.TOTAL, np.zeros((len(angles), len(logs)))
    for i, a in enumerate(angles):
        for j, l in enumerate(logs):
            low, high = film * 1e3, 20000.0
            for _ in range(16):
                middle = np.sqrt(low * high)
                panel_design.TOTAL = middle * 1e3
                if panel_design.design(a, np.exp(-l), film)["fits"]:
                    high = middle
                else:
                    low = middle
            table[i, j] = high
    panel_design.TOTAL = kept
    return np.exp(on_grid((angles, logs), np.log(table)))


W, H = 5.3, 4.7  # size of a map in the figure, cm


def contour(values, level):
    """Lines of equal value as TikZ segments."""
    x, y, out = (A - 35) / 55 * W, LN / np.log(3) * H, []
    for i in range(0, len(A) - 2, 2):
        for j in range(0, len(LN) - 2, 2):
            q = [(x[a], y[b], values[a, b] - level) for a, b in ((i, j), (i + 2, j), (i + 2, j + 2), (i, j + 2))]
            cut = []
            for (x0, y0, z0), (x1, y1, z1) in zip(q, q[1:] + q[:1]):
                if z0 * z1 < 0:
                    t = z0 / (z0 - z1)
                    cut.append(f"({x0 + t * (x1 - x0):.2f},{y0 + t * (y1 - y0):.2f})")
            out += [" -- ".join(cut[k : k + 2]) for k in range(0, len(cut) - 1, 2)]
    return " ".join(out)


def border(need, density):
    """The longest shape that fits, for every angle, as one TikZ line."""
    first = np.interp(-np.log(density), -np.log(need[:, 0]), A)  # the sharpest rhombus that fits
    points = [(first, 0.0)] if need[0, 0] > density else []
    points += [(a, np.interp(np.log(density), np.log(row), LN)) for a, row in zip(A, need) if row[0] <= density]
    return " -- ".join(f"({(a - 35) / 55 * W:.2f},{l / np.log(3) * H:.2f})" for a, l in points)


def draw(light, holds, best):
    """Maps of light and of shapes that fit into 300 g/m2."""
    from PIL import Image

    figures = HERE.parent / "figures"
    stops = np.array([(15, 25, 60), (35, 80, 150), (70, 150, 205), (150, 205, 200), (235, 240, 170)], float)
    t = np.clip((light - 10.4) / 3, 0, 1) * (len(stops) - 1)
    k = np.minimum(t.astype(int), len(stops) - 2)
    color = stops[k] + (t - k)[..., None] * (stops[k + 1] - stops[k])
    for name, c in (("map_power", color), ("map_choice", np.where((holds[0.05] > 300)[..., None], color * 0.3, color))):
        picture = Image.fromarray(np.uint8(np.round(c)).transpose(1, 0, 2)[::-1])
        picture.resize((660, 585), Image.BILINEAR).save(figures / f"{name}.png", optimize=True)
    at = lambda angle, longer: f"({(angle - 35) / 55 * W:.2f},{np.log(longer) / np.log(3) * H:.2f})"
    tag = "fill=black,fill opacity=0.65,text opacity=1,inner sep=1.5pt,font=\\sffamily\\scriptsize"
    comma = lambda v: f"{v:.1f}".replace(".", "{,}")

    def frame(name, title):
        s = f"\\node[anchor=south west,inner sep=0] at (0,0) {{\\includegraphics[width={W}cm,height={H}cm]{{figures/{name}.png}}}};\n\\draw[mid] (0,0) rectangle ({W},{H});\n"
        for v in range(40, 91, 10):
            s += f"\\draw[mid] {at(v, 1)} -- ++(0,-0.08); \\node[anchor=north] at ($%s+(0,-0.08)$) {{${v}^\\circ$}};\n" % at(v, 1)
        for v in ("1", "1{,}5", "2", "3"):
            y = at(35, float(v.replace("{,}", ".")))
            s += f"\\draw[mid] {y} -- ++(-0.08,0); \\node[anchor=east] at ($%s+(-0.08,0)$) {{1:{v}}};\n" % y
        return s + f"\\node[anchor=north] at ({W / 2},-0.5) {{острый угол}};\n\\node[anchor=south] at ({W / 2},{H}) {{{title}}};\n"

    left = frame("map_power", "перехваченный свет, ПВт")
    for level in (11, 11.5, 12, 12.5, 13):
        left += f"\\draw[white,line width=0.4pt,opacity=0.7] {contour(light, level)};\n"
        if level in (11, 12, 13):
            row = light[A >= 50, abs(LN - np.log(1.25)).argmin()]
            left += f"\\node[{tag}] at {at(np.interp(-level, -row, A[A >= 50]), 1.25)} {{{level}}};\n"
    right = frame("map_choice", "что помещается в 300~г/м$^2$")
    for film, style, place in ((0.05, "", (75, 2.22)), (0.10, "densely dashed,", (75, 1.5))):
        right += f"\\draw[hot,{style}line width=1.2pt] {border(holds[film], 300)};\n\\node[{tag},text=hot] at {at(*place)} {{плёнка {film * 1e3:.0f}~г/м$^2$}};\n"
        a, l, p = best[300, film]
        right += f"\\fill[white] {at(a, np.exp(l))} circle (2pt); \\node[{tag},anchor=west,xshift=3pt] at {at(a, np.exp(l))} {{{comma(p)}}};\n"
    right += f"\\fill[red!80!white] {at(50, 1)} circle (2.4pt); \\node[{tag},anchor=south west] at {at(51.5, 1.02)} {{ромб $50^\\circ$: {comma(light[abs(A - 50).argmin(), 0])}}};\n"
    text = "% Made by calculations/best_shape.py maps\n\\begin{tikzpicture}[font=\\sffamily\\footnotesize]\n" + left + "\\begin{scope}[xshift=7cm]\n" + right + "\\end{scope}\n\\end{tikzpicture}\n"
    (figures / "fig_choice_ru.tex").write_text(text)


if __name__ == "__main__":
    mode, file = sys.argv[1] if len(sys.argv) > 1 else "", HERE / "data" / "shape_power.json"
    if mode == "power":
        tasks = [(d, a, l) for d in SIDES for a in ANGLES for l in LONGER]
        with Pool(8) as pool:
            values = np.reshape(pool.map(light, tasks, chunksize=5), (len(SIDES), len(ANGLES), len(LONGER)))
        file.write_text(json.dumps({str(d): np.round(v, 3).tolist() for d, v in zip(SIDES, values)}, indent=1) + "\n")
    power = {int(d): on_grid((ANGLES, np.log(LONGER)), np.array(v)) for d, v in json.loads(file.read_text()).items()}
    holds = {film: needed(film) for film in (0.05, 0.10)}
    print(f"no limit of mass, no light pressure: up to {power[0].max():.2f} PW, any shape of small panels up to {layout.ceiling()[0]:.1f} PW")
    best = {}
    for density in (200, 300, 500):
        for film, need in holds.items():
            allowed = np.where(need <= density, power[density], -1)
            i, j = np.unravel_index(allowed.argmax(), allowed.shape)
            best[density, film] = A[i], LN[j], allowed[i, j]
            k = abs(A - 50).argmin()
            print(f"{density} g/m2, film {film * 1e3:.0f}: {A[i]:.0f} deg, 1:{np.exp(LN[j]):.2f}, {allowed[i, j]:.2f} PW; rhombus of 50 deg {power[density][k, 0]:.2f} PW, needs {need[k, 0]:.0f} g/m2")
    if mode == "maps":
        draw(power[300], holds, best)
