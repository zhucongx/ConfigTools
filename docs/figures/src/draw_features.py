# features_1.png to features_4.png: how the encoding of the surroundings of a jump is built, one picture for every step.
# Make them in this folder with, for any scratch folder T:
#   python3 features_data.py T
#   blender -b -P render_features.py -- T T/features
#   python3 draw_features.py T T/features T/frames <folder for the pictures>
# Needs what turn_film.py needs.
import json
import os
import sys

from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import turn_film as film

source, pictures, frames, out = sys.argv[1:5]
os.makedirs(frames, exist_ok=True)
with open(os.path.join(source, "features.json")) as file:
    data = json.load(file)
W, H, CM = 1920, 800, 118                                  # size of a frame, and of one centimeter, in pixels
PICTURE = (450, 400)                                       # the middle of the rendering
LEFT, RIGHT = 8.0, 16.0                                    # the column of the text, in centimeters
ELEMENTS = ("Al", "Mg", "Zn")
counts = data["counts"]
plain = counts["pair_classes"] - counts["like"]
ball = lambda kind, x, y, size=10: f"\\node[atom=c{kind}, minimum size={size}pt] at ({x:.3f},{y:.3f}) {{}};\n"


def cell(x, y, value, width=0.78, on=True):
    look = "fill=cFour!28" if on and value else "fill=white"
    return f"\\node[draw=cDark, {look}, minimum width={width}cm, minimum height=0.5cm, inner sep=0pt, font=\\footnotesize] at ({x:.3f},{y:.3f}) {{{value:.2f}}};\n"


def text(step, title, body):
    return (f"\\node[anchor=west, inner sep=0pt, font=\\large] at ({LEFT},6.28) {{\\textbf{{{step}\\quad {title}}}}};\n"
            f"\\node[anchor=north west, inner sep=0pt, text width={RIGHT - LEFT - 0.1}cm, align=left] at ({LEFT},5.92) {{{body}}};\n")


def strip(parts, total=False):
    """the vector as three blocks; `parts` of them are drawn"""
    blocks = [(1.6, "cOne", "classes of sites", f"{counts['site_classes']} $\\times$ 3"),
              (4.0, "cTwo", "classes of pairs", f"{plain} $\\times$ 9"),
              (2.2, "cThree", "pairs of like sites", f"{counts['like']} $\\times$ 6")]
    x, tex = LEFT, ""
    for number, (width, color, name, size) in enumerate(blocks):
        look = f"draw={color}, fill={color}!22" if number < parts else "draw=cGray!60, fill=white, densely dashed"
        tex += f"\\draw[{look}, line width=0.8pt] ({x:.3f},0.62) rectangle ({x + width - 0.08:.3f},1.12);\n"
        if number < parts:
            tex += (f"\\node[font=\\footnotesize, {color}] at ({x + width / 2 - 0.04:.3f},1.36) {{{name}}};\n"
                    f"\\node[font=\\footnotesize] at ({x + width / 2 - 0.04:.3f},0.87) {{{size}}};\n")
        x += width
    if total:
        tex += f"\\node[anchor=east, inner sep=0pt] at ({RIGHT - 0.1},0.25) {{{counts['length']} entries for three elements}};\n"
    return tex


def page(body):
    return f"\\begin{{tikzpicture}}\n\\path[use as bounding box] (0,0) rectangle ({W / CM:.4f},{H / CM:.4f});\n{body}\\end{{tikzpicture}}\n"


legend = "\\specieslegend{8.2}{3.25}\\vacancylegend{12.0}{3.25}\\draw[jump] (14.3,3.25) -- ++(0.55,0); \\node[leg] at (14.9,3.25) {jump};\n"
one = text(1, "The surroundings of a jump", "The 58 sites in the first three neighbor shells of the vacancy or of the atom that jumps. "
           "They are numbered in a frame that belongs to the jump, so a site of the surroundings has the same number for every jump.") + legend

kinds = [data["kinds"][n] for n in data["window"]]
two = text(2, "Classes of sites", "The two mirror planes through the jump map sites onto each other. Such sites form a class; there are "
           f"{counts['site_classes']} classes. A class gives the fractions of its sites that hold each element.")
two += f"\\node[anchor=west, inner sep=0pt] at ({LEFT},3.3) {{one class:}};\n"
two += "".join(ball(kind, LEFT + 2.2 + 0.5 * i, 3.3, 12) for i, kind in enumerate(kinds))
two += f"\\draw[arr] ({LEFT + 4.35},3.3) -- ++(0.7,0);\n"
for i, (element, value) in enumerate(zip(ELEMENTS, data["site_entries"])):
    two += ball(element, LEFT + 5.7 + 0.78 * i, 3.85, 9) + cell(LEFT + 5.7 + 0.78 * i, 3.3, value)
two += strip(1)

pairs = [(data["kinds"][a], data["kinds"][b]) for a, b in data["pairs"]]
three = text(3, "Classes of pairs", f"Pairs of sites up to third neighbors form classes in the same way; there are {counts['pair_classes']} classes. "
             "A class gives the fractions of its pairs that hold each pair of elements.")
three += f"\\node[anchor=west, inner sep=0pt] at ({LEFT},3.3) {{one class:}};\n"
for i, (first, second) in enumerate(pairs):
    x, y = LEFT + 2.2 + 1.05 * (i % 2), 3.55 - 0.5 * (i // 2)
    three += f"\\draw[line width=1.6pt, cDark] ({x:.3f},{y:.3f}) -- ({x + 0.5:.3f},{y:.3f});\n" + ball(first, x, y, 12) + ball(second, x + 0.5, y, 12)
three += f"\\draw[arr] ({LEFT + 4.3},3.3) -- ++(0.6,0);\n"
for i, element in enumerate(ELEMENTS):
    three += ball(element, LEFT + 6.0 + 0.76 * i, 4.4, 9) + ball(element, LEFT + 5.38, 3.87 - 0.5 * i, 9)
    for j in range(3):
        three += cell(LEFT + 6.0 + 0.76 * j, 3.87 - 0.5 * i, data["pair_entries"][3 * i + j], 0.76)
three += strip(2)

four = text(4, "The vector", "All classes in a row. This encoding tells the two ends of the jump apart and gives the sum of the curvatures of "
            "the energy at the two ends, $K_\\mathrm{s}$. A second one treats the two ends alike "
            f"({counts['length_mmm']} entries) and gives the length of the path, $D$.")
four += (f"\\node[anchor=west, inner sep=0pt] at ({LEFT},3.0) "
         "{$K_\\mathrm{s}$, $D$ and the energy change $\\dE$ \\ $\\longrightarrow$ \\ the barrier $\\Ea$};\n")
four += strip(3, True)

film.pages(page(one) + page(two) + page(three) + page(four), frames, CM)
for number, name in enumerate(("all", "sites", "pairs", "all"), 1):
    path = os.path.join(out, f"features_{number}.png")
    film.put(Image.open(os.path.join(frames, f"labels_{number:03d}.png")), [(os.path.join(pictures, name + ".png"), *PICTURE)]) \
        .resize((1520, round(1520 * H / W)), Image.LANCZOS).save(path, optimize=True)
    print(f"{path}: {os.path.getsize(path) / 1e6:.3f} MB")
