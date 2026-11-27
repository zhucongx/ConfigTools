# Pictures of a full turn of every scene of scenes.json (see scenes.py), for cells.webp. Pictures that exist already
# are kept, so that a run can be continued.
#   blender -b -P render_turns.py -- <folder with scenes.json> <output folder> [first picture] [last picture] [step] [names ...]
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import scene as s

COUNT = 72                                                 # pictures of a turn
SIZE = 600, 560
AZ, EL = 24, 16                                            # the view of picture 0
source, out, *rest = s.output_folder()
numbers = [int(r) for r in rest if r.lstrip("-").isdigit()]
names = [r for r in rest if not r.lstrip("-").isdigit()]
first, last, step = [*numbers, *(0, COUNT - 1, 1)[len(numbers):]]
os.makedirs(out, exist_ok=True)
with open(os.path.join(source, "scenes.json")) as file:
    scenes = json.load(file)

for k in range(first, last + 1, step):
    for name, data in scenes.items():
        path = os.path.join(out, f"{name}_{k:03d}.png")
        if (names and name not in names) or os.path.exists(path):
            continue
        s.reset(); s.new_scene(*SIZE, 48)
        cam = s.camera(data["target"], AZ + 360 * k / COUNT, EL, data["scale"])
        s.box(*data["box"], 0.004 * data["scale"])
        for x, y, z in data["small"]:
            s.sphere((x, y, z), 0.30, "Al")
        for x, y, z, kind in data["atoms"]:
            s.sphere((x, y, z), data["radius"] * s.RADIUS[kind], kind)
        for place in data["vacancies"]:
            s.vacancy(place, data["radius"])
        for p, q in data["arrows"]:                        # from the atom that jumps to the vacancy, between the two surfaces
            d = [b - a for a, b in zip(p, q)]
            n = sum(c * c for c in d) ** 0.5
            cut = lambda t: tuple(a + c * t / n for a, c in zip(p, d))
            s.arrow(cut(data["radius"] * 0.55), cut(n - data["radius"] * 1.05), 0.13, "red", head=0.45, wide=2.5)
        s.lights(cam)
        s.render(path[:-4] + ".part.png")
        os.replace(path[:-4] + ".part.png", path)
