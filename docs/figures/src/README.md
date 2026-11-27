# Sources of the figures

The figures of the README can be made again from the files in this directory. The comment at the top of a file gives the commands.
Intermediate files go to a scratch directory, not here.

| Figures | Made with |
|---|---|
| `banner.svg`, `workflow.svg` | `schematics.py`; vector drawings that move by themselves |
| `features_1.png` to `features_4.png` | `features_data.py` (the example, from `configtools`), `render_features.py` (Blender), `draw_features.py` (labels) |
| `cells.webp` | `scenes.py` (the atoms, from `configtools`), `render_turns.py` (Blender), `animate_turns.py` (labels and animation) |

`scene.py`, `turn_film.py` and `figstyle.tex` hold the look of the renderings and of the labels; they are the files of the same names
in the documentation of [LatticeMonteCarlo](https://github.com/zhucongx/LatticeMonteCarlo/tree/main/docs/figures/src).

Needed: Python with `configtools`, NumPy and Pillow, Blender, LaTeX, Ghostscript and the WebP tools (`cwebp`, `webpmux`).
