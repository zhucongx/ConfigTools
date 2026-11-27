# cells.webp: six renderings that turn, in two rows, with their labels, in one turn of 7.2 s.
# Make them in this folder with, for any scratch folder T:
#   python3 scenes.py T
#   blender -b -P render_turns.py -- T T/pictures
#   python3 animate_turns.py T/pictures T/frames <folder for cells.webp>
# With numbers of frames after these arguments only those frames are made, for a look. Needs what turn_film.py needs.
import os
import sys

from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import turn_film as film

pictures, frames, out = sys.argv[1:4]
FPS, COUNT = 10, 72
W, CM = 1920, 118                                          # width of a frame, and one centimeter, in pixels
TOP, ROW, PICTURE = 96, 668, 560                           # the legend lies above; a row is a picture and its label
H = TOP + 2 * ROW
COLUMNS = (320, 960, 1600)
cm = lambda x, y: f"({x / CM:.4f},{(H - y) / CM:.4f})"     # a place given in pixels from the upper left
FILMS = {
    "cells": (1.3, "\\specieslegend{4.6}{%.4f}\\vacancylegend{8.2}{%.4f}\\draw[jump] (10.2,%.4f) -- ++(0.55,0); \\node[leg] at (10.8,%.4f) {jump};"
              % ((H - 44) / CM, (H - 44) / CM, (H - 44) / CM, (H - 44) / CM), [
        ("random", r"\texttt{random\_cases}\\ a random solid solution"), ("single", r"\texttt{single\_solute\_cases}\\ one solute next to the jump"),
        ("pair", r"\texttt{solute\_cluster\_cases}\\ a pair of solutes"), ("triplet", r"\texttt{solute\_cluster\_cases}\\ a triplet"),
        ("neighborhood", r"\texttt{neighborhood\_cases}\\ solutes around the vacancy"),
        ("ordered", r"\texttt{ordered\_cluster\_cases}\\ an ordered structure in the host")]),
}
wanted = [int(a) for a in sys.argv[4:]] or range(COUNT)
for name, (zoom, legend, tiles) in FILMS.items():
    folder = os.path.join(frames, name)
    os.makedirs(folder, exist_ok=True)
    places = [(tile, COLUMNS[i % 3], TOP + ROW * (i // 3) + PICTURE // 2, text) for i, (tile, text) in enumerate(tiles)]
    labels = "".join(f"\\node[capt] at {cm(x, y + PICTURE // 2 - 6)} {{{text}}};\n" for _, x, y, text in places)
    film.pages(f"\\begin{{tikzpicture}}\n\\path[use as bounding box] (0,0) rectangle {cm(W, 0)};\n{legend}\n{labels}\\end{{tikzpicture}}\n", folder, CM)
    page = Image.open(os.path.join(folder, "labels_001.png"))
    for k in wanted:
        shown = []
        for tile, x, y, _ in places:                       # the middle of a picture, enlarged
            picture = Image.open(os.path.join(pictures, f"{tile}_{k:03d}.png"))
            w, h = picture.size
            part = picture.crop((round(w * (1 - 1 / zoom) / 2), round(h * (1 - 1 / zoom) / 2), round(w * (1 + 1 / zoom) / 2), round(h * (1 + 1 / zoom) / 2)))
            part.resize((w, h), Image.LANCZOS).save(os.path.join(folder, f"{tile}.png"))
            shown.append((os.path.join(folder, f"{tile}.png"), x, y))
        film.put(page, shown).save(os.path.join(folder, f"{k:03d}.png"))
    if not sys.argv[4:]:
        film.webp(folder, range(COUNT), FPS, (760, round(760 * H / W)), 52, os.path.join(out, name + ".webp"))
