# Belt of Eternal Light: A Path to a Kardashev Type I Civilization and Its Technosignature

**Author:** Oleg Ponfilenok · Independent researcher

A belt of solar panels on dawn–dusk Sun-synchronous orbits of Earth, 1442–2430 km high, stays sunlit all year. The paper finds how much sunlight such a belt can intercept, how light pressure limits it, how panels can hold their orbits with light that their cells do not use, and what the belt would look like from afar.

**Status:** draft. The Russian version is being revised; the English version will follow.

## Main results

- **Power.** Between the altitudes where Earth shades the panels and those where the panels shade each other, a belt can intercept about 11 PW of sunlight, K ≈ 1 on the Kardashev scale in Sagan's form. The result hardly depends on the panel size up to tens of kilometres.
- **Light pressure.** It stretches the orbits of light panels. A panel can hold its orbit without propellant by deflecting sideways up to 30% of the light, the long-wave part that its cells do not convert. A three-year simulation of the motion of all neighbouring orbits finds no mutual shading at 100–500 g/m², with a margin of only a few metres.
- **Earth.** The same power is hard to reach on the ground: reactors would heat the planet by about 16 °C, and all the deserts together would give about 6 PW. The belt adds to energy produced on Earth, but warms the planet by about 1.5 °C.
- **Technosignature.** Similar belts around other planets could be found by deflected light, extra thermal radiation and a changed transit.

## Text

| Language | Source | PDF |
|----------|--------|-----|
| Russian | [`belt_of_eternal_light_ru.tex`](belt_of_eternal_light_ru.tex) | [`belt_of_eternal_light_ru.pdf`](belt_of_eternal_light_ru.pdf) |

## Structure

1. Introduction
2. Why not on Earth
3. Orbits and four altitude bands
4. Geometric limit of BELT
5. Size and shape of the panels
6. Light pressure and panel density
7. Energy balance and heating of Earth
8. Other bands and a continuous surface
9. Atmosphere
10. Mass and time
11. Technosignature
12. Limitations and discussion
13. Conclusions

Statements and declarations follow the main text.

## Repository layout

```
belt_of_eternal_light_ru.tex   # Russian manuscript (LaTeX source)
belt_of_eternal_light_ru.pdf   # Compiled Russian PDF
refs.bib                       # Bibliography
figures/                       # TikZ figures (*_ru.tex)
calculations/                  # Python scripts for the estimates outside the simulator
```

## Building the PDF

Build with [Tectonic](https://tectonic-typesetting.github.io/), which runs all passes and BibTeX itself:

```bash
tectonic belt_of_eternal_light_ru.tex
```

The Russian version is typeset in Avenir Next, a macOS system font.

## Calculations

The layout, power, shading and heat balance come from the [Ponfilenok Belt simulator](https://github.com/oponfil/ponfilenok-belt). The other estimates are in `calculations/` (Python 3 with NumPy and SciPy):

| Script | What it calculates |
|--------|--------------------|
| `geometry.py` | Edges of the belt, shortest year of a planet with such a belt, Kardashev index |
| `attitude.py` | Torque of Earth's gravity on a panel compared with the largest torque of sunlight |
| `cell_spectrum.py` | Share of sunlight that a cell does not use, Shockley–Queisser limit, narrowest beam, Landauer limit |
| `steering_loss.py` | Power lost if the light is deflected imperfectly, from an independent layout; takes under a minute |
| `ground_area.py` | Sunlight on dry land and on the ocean, from NASA POWER data saved in `data/` |
| `atmosphere.py` | Light lost in the atmosphere; needs `data/core_A.csv` from the simulator repository |
| `technosignature.py` | Flash of deflected light, thermal curve, transit; uses ray directions from the simulator saved in `data/` |

## Keywords

Kardashev scale · Sun-synchronous orbit · space-based energy · solar radiation pressure · diffractive sail · thermal limit · technosignatures

## License

The text of the manuscript is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
