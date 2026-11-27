# The three pictures of the pictures features_1 to features_4, from one point of view: the sites around a jump by element, one class of sites with the two mirror
# planes of the jump, and one class of pairs.
#   blender -b -P render_features.py -- <folder with features.json> <output folder>
import json
import os
import sys

import bpy

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import scene as s

source, out = s.output_folder()
os.makedirs(out, exist_ok=True)
with open(os.path.join(source, "features.json")) as file:
    data = json.load(file)
RADIUS = 0.56


def plane(corners, color, alpha):
    mesh = bpy.data.meshes.new("plane")
    mesh.from_pydata(corners, [], [(0, 1, 2, 3)])
    mesh.materials.append(s.material(color, alpha))
    ob = bpy.data.objects.new("plane", mesh)
    bpy.context.scene.collection.objects.link(ob)
    ob.visible_shadow = False


def picture(name, shown, planes=False, bonds=()):
    """the sites with the numbers `shown` at full size, the others small and pale"""
    s.reset(); s.new_scene(900, 760, 96)
    cam = s.camera((0, 0, -0.2), -28, 17, 16.5)
    for number, (place, kind) in enumerate(zip(data["sites"], data["kinds"])):
        if number in shown:
            s.sphere(place, RADIUS * s.RADIUS[kind], kind)
        else:
            s.sphere(place, 0.24, s.mix("Al", "FFFFFF", 0.35))
    s.vacancy(data["vacancy"], RADIUS)
    s.sphere(data["atom"], RADIUS * s.RADIUS[data["jumping"]], data["jumping"], outline=0.05)
    (x0, _, _), (x1, _, _) = data["atom"], data["vacancy"]
    s.arrow((x0 - RADIUS * 1.15, 0, 0), (x1 + RADIUS * 1.02, 0, 0), 0.09, "red", head=0.5, wide=2.6)
    if planes:                                             # the mirror planes y = 0 and z = 0; the jump lies in both
        plane([(-6.6, 0, -4.6), (6.6, 0, -4.6), (6.6, 0, 4.6), (-6.6, 0, 4.6)], "blue", 0.16)
        plane([(-6.6, -5.0, 0), (6.6, -5.0, 0), (6.6, 5.0, 0), (-6.6, 5.0, 0)], "green", 0.16)
    for a, b in bonds:
        rod = s.rod(data["sites"][a], data["sites"][b], 0.11, "dark")
    s.lights(cam)
    s.render(os.path.join(out, name + ".png"))


picture("all", set(range(len(data["sites"]))))
picture("sites", set(data["window"]), planes=True)
picture("pairs", {n for pair in data["pairs"] for n in pair}, planes=True, bonds=data["pairs"])
