# Belt of Eternal Light: A Path to a Kardashev Type I Civilization and Its Technosignature

**Author:** Oleg Ponfilenok · Independent researcher

A belt of satellites with solar panels on dawn–dusk Sun-synchronous orbits of Earth, 1442–2434 km high, stays sunlit all year. The paper finds how much sunlight such a belt can intercept, how light pressure limits it, how ribbons can hold their orbits with light that their cells do not use, and what the belt would look like from afar.

**Status:** draft. The Russian version is being revised; the English version will follow.

## Main results

- **Power.** Between the altitudes where Earth shades the satellites and those where the satellites shade each other, a belt can intercept about 18 PW of sunlight, K ≈ 1.03 on the Kardashev scale in Sagan's form.
- **Shape.** The belt consists of ribbons 28.9 km long and 17 m wide that lie in the plane of their orbit and point to the centre of Earth. At 300 g/m² they intercept about 35% more light than the best panels that face the Sun.
- **Ribbon.** The gravity of Earth stretches a ribbon and keeps it upright, so the frame takes only about 1% of its mass of 147 t. Light twists a narrow ribbon about its long axis, and the ribbon has to hold this twist with the deflected beam, raised more on one half of its width than on the other.
- **Light pressure.** It stretches the orbits of light ribbons. A ribbon can hold its orbit without propellant by deflecting along its own plane up to 30% of the light, the long-wave part that its cells do not convert. A ten-year simulation of the motion at 300 g/m² finds no mutual shading, but there is almost no margin: neighbours on one orbit are only about 0.7 m apart.
- **Earth.** The same power is hard to reach on the ground: reactors would heat the planet by about 28 °C, and solar plants like those built today would collect only about 5 PW on all the deserts and treeless mountains and about 16 PW on all land, and could not work around the clock. The belt adds to energy produced on Earth, but warms the planet by about 2.4 °C.
- **Technosignature.** Similar belts around other planets could be found by deflected light, extra thermal radiation and a changed transit.

## Text

| Language | Source | PDF |
|----------|--------|-----|
| Russian | [`belt_of_eternal_light_ru.tex`](belt_of_eternal_light_ru.tex) | [`belt_of_eternal_light_ru.pdf`](belt_of_eternal_light_ru.pdf) |

## Structure

1. Introduction
2. Why not on Earth
3. Four belts
4. Shape and size of the satellites
5. Geometric limit of BELT
6. Light pressure and density of the ribbons
7. Design of a ribbon
8. Simulator and checks
9. Energy balance and heating of Earth
10. Other belts and a continuous surface
11. Atmosphere
12. Mass and time
13. Technosignature
14. Limitations and discussion
15. Conclusions

Appendices: A. Shape and size of the satellites · B. Calculation of the ribbon design · C. Air drag · D. Imperfect deflection of light

Statements and declarations follow the appendices.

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

The shifts of the orbits, the layout of the ribbons, their motion, shading and heat balance come from the [Ponfilenok Belt simulator](https://github.com/oponfil/ponfilenok-belt). The other estimates are in `calculations/` (Python 3 with NumPy and SciPy; the maps also need Pillow):

| Script | What it calculates |
|--------|--------------------|
| `ribbon.py` | Layouts of ribbons with and without light pressure, independent of the simulator: light, sizes, the longest ribbon, imperfect deflection, check for shading with real shapes |
| `ribbon_design.py` | Tension, frame, bend, swing and twist of a ribbon |
| `first_ribbon.py` | Launch of the first ribbons from Earth: roll, rocket, climb from 500 km on electric engines |
| `surface.py` | Direct sunlight on an opaque continuous surface through all orbits of the belt |
| `geometry.py` | Edges of the belt, shortest year of a planet with such a belt, Kardashev index |
| `layout.py` | Layouts of rhombi and other parallelograms with and without light pressure, their check with real shapes, the ceiling for panels of any shape much smaller than the belt; uses orbit shifts from the simulator saved in `data/` |
| `large_shapes.py` | Rhombi and parallelograms from 10 km² up to the largest that fit, computed from their outlines, with an independent check for shading; the limit for any shape and size |
| `panel_design.py` | For comparison, a rhombic panel that faces the Sun: mass budget, balance in the gravity of Earth, flywheels |
| `best_shape.py` | For comparison, the best parallelogram that faces the Sun for a given density and mass of the film |
| `attitude.py` | Torque of Earth's gravity on a panel compared with the largest torque of sunlight |
| `cell_spectrum.py` | Share of sunlight that a cell does not use, Shockley–Queisser limit, narrowest beam, Landauer limit |
| `steering_loss.py` | First-order theory of orbits under light pressure, used by `ribbon.py`; by itself, an independent layout of square panels |
| `drag.py` | Lowest altitude at which deflected light holds a ribbon against air drag, for low, mean and high solar activity |
| `land_limit.py` | Sunlight that real solar plants, with gaps between the rows of panels, could collect on deserts, treeless mountains and all land, from NASA POWER data saved in `data/` |
| `ground_area.py` | Sunlight on dry land and on the ocean, from NASA POWER data saved in `data/` |
| `battery_storage.py` | Batteries that solar plants in deserts would need to work around the clock, from hourly NASA POWER data saved in `data/` |
| `mountain_area.py` | Area and sunlight of treeless mountains outside the deserts, from relief, land cover and NASA POWER data saved in `data/` |
| `atmosphere.py` | Light lost in the atmosphere; needs the orbits written by `ribbon.py csv` |
| `telescope.py` | The belt as a radio telescope and a radar: resolution, thermal radiation of a planet, distant transmitter, asteroid |
| `beam_on_earth.py` | Deflected light of the whole belt turned on purpose to one place on Earth: brightness through clear air, smallest spot, power, temperature |
| `technosignature.py` | Flash of deflected light, thermal curve, transit; uses the orbits and beams of `ribbon.py` |

## Keywords

Kardashev scale · Sun-synchronous orbit · space-based energy · solar radiation pressure · diffractive sail · thermal limit · technosignatures

## License

The text of the manuscript is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
