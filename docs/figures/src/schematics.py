# banner.svg and workflow.svg, the two vector drawings of README.md. Both move by themselves (SMIL).
#   python3 schematics.py <output folder>
# banner.svg: an atom jumps into a vacancy and back, and a point follows the energy along the path of the jump. It has no background,
# so that it fits a light and a dark page. workflow.svg: the way from the cells to the coefficient file, with the modules that do each step.
import os
import sys

RED, BLUE, GRAY, DARK = "#C8423B", "#3F78B5", "#7E858F", "#2B2B2B"
BALL = {"Al": ("#F3F4F6", "#AEB3BA", "#6C737D"), "Mg": ("#FBE6CF", "#DE8D3A", "#A25B17"), "Zn": ("#D3E3F5", "#3F78B5", "#234A78")}
FONT = 'font-family="Helvetica, Arial, sans-serif"'
MONO = 'font-family="SFMono-Regular, Menlo, Consolas, monospace"'


def gradients():
    return "".join('<radialGradient id="%s" cx="0.36" cy="0.30" r="0.74"><stop offset="0" stop-color="%s"/><stop offset="0.42" stop-color="%s"/>'
                   '<stop offset="1" stop-color="%s"/></radialGradient>' % (name, *colors) for name, colors in BALL.items())


def banner(folder):
    width, height = 760, 150
    a, radius = 38.0, 15.6                                 # distance of two neighbors and radius of an atom, in pixels
    rows, columns = 4, 9
    solute = {(0, 5): "Zn", (1, 6): "Zn", (2, 6): "Mg", (3, 5): "Zn", (0, 2): "Mg", (3, 1): "Zn", (2, 7): "Zn", (1, 7): "Mg"}
    atom, vacancy = (1, 3), (1, 4)                         # the atom that jumps, and the vacancy
    place = lambda site: (4.0 + a * site[1] + (a / 2 if site[0] % 2 else 0), 26.0 + a * 0.866 * site[0])
    move, rest = 1.5, 1.1                                  # seconds of a jump, and of the rest in a state
    total = 2 * (move + rest)
    times = ";".join(f"{t / total:.4f}" for t in (0, rest, rest + move, 2 * rest + move, total))
    ease = 'calcMode="spline" keySplines="0 0 1 1;0.45 0 0.55 1;0 0 1 1;0.45 0 0.55 1"'
    there = 'dur="%gs" repeatCount="indefinite" keyTimes="%s" %s' % (total, times, ease)
    shift = lambda dx: '<animateTransform attributeName="transform" type="translate" values="0 0;0 0;%g 0;%g 0;0 0" %s/>' % (dx, dx, there)
    out = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 %d %d" width="%d" height="%d" role="img">' % (width, height, width, height),
           "<title>An atom jumps into a vacancy and back while a point follows the energy along the path of the jump</title>",
           "<defs>", gradients(),
           '<linearGradient id="ends" x1="0" x2="1" y1="0" y2="0"><stop offset="0" stop-color="#fff" stop-opacity="0"/>'
           '<stop offset="0.22" stop-color="#fff"/><stop offset="0.80" stop-color="#fff"/><stop offset="1" stop-color="#fff" stop-opacity="0"/>'
           '</linearGradient><mask id="fade"><rect width="360" height="%d" fill="url(#ends)"/></mask>' % height,
           '<marker id="tip" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="7" markerHeight="7" orient="auto-start-reverse">'
           '<path d="M0 0.8 L8 4 L0 7.2 z" fill="%s"/></marker>' % GRAY, "</defs>", '<g mask="url(#fade)">']
    x, y = place(vacancy)
    out.append('<circle cx="%.1f" cy="%.1f" r="%.1f" fill="#fff" stroke="%s" stroke-width="2.8">%s</circle>' % (x, y, radius - 1.9, RED, shift(-a)))
    for row in range(rows):
        for column in range(columns):
            if (row, column) in (atom, vacancy):
                continue
            x, y = place((row, column))
            out.append('<circle cx="%.1f" cy="%.1f" r="%.1f" fill="url(#%s)"/>' % (x, y, radius, solute.get((row, column), "Al")))
    x, y = place(atom)
    out.append('<circle cx="%.1f" cy="%.1f" r="%.1f" fill="url(#Mg)" stroke="%s" stroke-width="1.6">%s</circle>' % (x, y, radius, RED, shift(a)))
    out.append("</g>")
    # the energy along the path: minima at s = 0 and s = 1, the second one lower
    left, right, base, scale = 452.0, 668.0, 90.0, 68.0   # s = 0 and s = 1 in pixels, the energy 0, pixels per unit of energy
    barrier, change = 0.86, -0.30
    energy = lambda s: 16 * (barrier - change / 2) * s * s * (1 - s) ** 2 + change * (3 * s * s - 2 * s ** 3)
    point = lambda s: "%.1f %.1f" % (left + (right - left) * s, base - scale * energy(s))
    curve = lambda s0, s1, n: "M" + " L".join(point(s0 + (s1 - s0) * k / n) for k in range(n + 1))
    top = max((energy(k / 400), k / 400) for k in range(401))
    xt, yt, y1 = left + (right - left) * top[1], base - scale * top[0], base - scale * change
    text = '<text %s font-size="13" fill="%s" ' % (FONT, GRAY)
    out += ['<path d="%s" fill="none" stroke="%s" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round"/>' % (curve(-0.17, 1.14, 160), GRAY),
            '<g stroke="%s" stroke-width="1" stroke-dasharray="3 3">' % GRAY,
            '<line x1="%.1f" y1="%.1f" x2="%.1f" y2="%.1f"/>' % (left, base, xt + 12, base),
            '<line x1="%.1f" y1="%.1f" x2="%.1f" y2="%.1f"/>' % (xt - 26, yt, xt + 12, yt),
            '<line x1="%.1f" y1="%.1f" x2="%.1f" y2="%.1f"/>' % (right, y1, right + 46, y1),
            '<line x1="%.1f" y1="%.1f" x2="%.1f" y2="%.1f"/>' % (left - 20, base, left - 4, base), "</g>",
            '<g stroke="%s" stroke-width="1.3" marker-start="url(#tip)" marker-end="url(#tip)">' % GRAY,
            '<line x1="%.1f" y1="%.1f" x2="%.1f" y2="%.1f"/>' % (xt, base - 2, xt, yt + 2),
            '<line x1="%.1f" y1="%.1f" x2="%.1f" y2="%.1f"/>' % (left + 2, y1 + 20, right - 2, y1 + 20),
            '<line x1="%.1f" y1="%.1f" x2="%.1f" y2="%.1f"/>' % (right + 34, base - 2 if change > 0 else base + 2, right + 34, y1 + 2 if change > 0 else y1 - 2), "</g>",
            text + 'x="%.1f" y="%.1f" font-style="italic">E<tspan font-size="10" dy="3" font-style="normal">a</tspan></text>' % (xt + 7, (base + yt) / 2 + 2),
            text + 'x="%.1f" y="%.1f" text-anchor="middle" font-style="italic">D</text>' % ((left + right) / 2, y1 + 37),
            text + 'x="%.1f" y="%.1f">Δ<tspan font-style="italic">E</tspan></text>' % (right + 42, (base + y1) / 2 + 5),
            text + 'x="%.1f" y="%.1f" text-anchor="middle">start</text>' % (left - 2, base + 22),
            text + 'x="%.1f" y="%.1f" text-anchor="middle">end</text>' % (right + 6, y1 - 30),
            '<circle r="7.5" fill="url(#Mg)" stroke="%s" stroke-width="1.4"><animateMotion path="%s" keyPoints="0;0;1;1;0" %s/></circle>'
            % (RED, curve(0, 1, 100), there), "</svg>"]
    with open(os.path.join(folder, "banner.svg"), "w", encoding="utf-8") as file:
        file.write("\n".join(out) + "\n")


def workflow(folder):
    width, height = 760, 236
    w, h, gap, top = 108, 62, 18.4, 44
    boxes = [("generate · neb", "cells and", "VASP input", BLUE), (None, "VASP + VTST", "relaxations, NEB", GRAY),
             ("neb.collect · check", "consistent", "data", BLUE), ("table", "features and", "DFT results", BLUE),
             ("fit", "coefficient", "file", BLUE), (None, "LatticeMonteCarlo", "KMC, CMC", RED)]
    x = lambda i: 8 + i * (w + gap)
    out = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 %d %d" width="%d" height="%d" role="img">' % (width, height, width, height),
           "<title>From cells for DFT calculations to the coefficient file that LatticeMonteCarlo reads</title>", "<defs>",
           '<marker id="head" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="6.5" markerHeight="6.5" orient="auto">'
           '<path d="M0 0.8 L8 4 L0 7.2 z" fill="%s"/></marker>' % DARK, "</defs>",
           '<rect x="0.5" y="0.5" width="%d" height="%d" rx="10" fill="#fff" stroke="#D5D8DC"/>' % (width - 1, height - 1)]
    label = '<text %s font-size="12" text-anchor="middle" ' % FONT
    code = '<text %s font-size="11" text-anchor="middle" ' % MONO
    for i, (module, first, second, color) in enumerate(boxes):
        dash = ' stroke-dasharray="5 4"' if color == GRAY else ""
        out.append('<rect x="%.1f" y="%d" width="%d" height="%d" rx="8" fill="%s" fill-opacity="0.10" stroke="%s" stroke-width="1.4"%s/>'
                   % (x(i), top, w, h, color, color, dash))
        bold = ' font-weight="bold"' if module is None else ""
        size = label.replace('"12"', '"10.5"') if len(first) > 14 else label
        out.append(size + 'x="%.1f" y="%d" fill="%s"%s>%s</text>' % (x(i) + w / 2, top + 27, DARK, bold, first))
        out.append(label + 'x="%.1f" y="%d" fill="%s">%s</text>' % (x(i) + w / 2, top + 44, DARK if module else GRAY, second))
        if module:
            out.append(code + 'x="%.1f" y="%d" fill="%s">%s</text>' % (x(i) + w / 2, top - 9, color, module))
        if i:
            out.append('<line x1="%.1f" y1="%d" x2="%.1f" y2="%d" stroke="%s" stroke-width="1.4" marker-end="url(#head)"/>'
                       % (x(i - 1) + w + 2, top + h / 2, x(i) - 2.5, top + h / 2, DARK))
    # the predictors read the coefficient file and give the numbers of the Monte Carlo program
    px, py, pw = x(3) + 20, 158, 2 * w + gap - 40
    middle = x(4) + w / 2
    out += ['<rect x="%.1f" y="%d" width="%.1f" height="%d" rx="8" fill="%s" fill-opacity="0.10" stroke="%s" stroke-width="1.4"/>' % (px, py, pw, h, BLUE, BLUE),
            code.replace("middle", "end") + 'x="%.1f" y="%d" fill="%s">pred</text>' % (px - 8, py + h / 2 + 4, BLUE),
            label + 'x="%.1f" y="%d" fill="%s">energies, barriers,</text>' % (px + pw / 2, py + 27, DARK),
            label + 'x="%.1f" y="%d" fill="%s">binding energies</text>' % (px + pw / 2, py + 44, DARK),
            '<line x1="%.1f" y1="%d" x2="%.1f" y2="%.1f" stroke="%s" stroke-width="1.4" marker-end="url(#head)"/>' % (middle, top + h + 2, middle, py - 2.5, DARK),
            '<path d="M%.1f %.1f H%.1f V%d" fill="none" stroke="%s" stroke-width="1.3" stroke-dasharray="2 4"/>' % (px + pw + 3, py + h / 2, x(5) + w / 2, top + h + 3, RED),
            label.replace('"12"', '"11"') + 'x="%.1f" y="%.1f" fill="%s">the same numbers</text>' % (x(5) + w / 2 - 6, py + h / 2 + 18, RED)]
    # a point runs along the way, and stops at every step
    stops = [x(i) + w / 2 for i in range(6)]
    way = "M%.1f %d " % (stops[0], top + h) + " ".join("L%.1f %d" % (s, top + h) for s in stops[1:])
    step, wait = 0.9, 0.7
    total = 5 * step + 6 * wait
    times, points, t = [], [], 0.0
    for i in range(6):
        times += [t, t + wait]; points += [i / 5, i / 5]; t += wait + step
    times[-1] = total
    out += ['<circle r="5" fill="%s" stroke="#fff" stroke-width="1.5"><animateMotion path="%s" dur="%gs" repeatCount="indefinite" '
            'calcMode="linear" keyPoints="%s" keyTimes="%s"/></circle>'
            % (RED, way, total, ";".join("%g" % p for p in points), ";".join("%.4f" % (v / total) for v in times)), "</svg>"]
    with open(os.path.join(folder, "workflow.svg"), "w", encoding="utf-8") as file:
        file.write("\n".join(out) + "\n")


if __name__ == "__main__":
    banner(sys.argv[1])
    workflow(sys.argv[1])
