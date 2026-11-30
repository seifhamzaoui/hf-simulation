"""Picture of the thermal resistance network of thermal_model.py.

draw(fig) fills a matplotlib Figure with three panels:
  A. the winding in its (radial, axial) section -- schematic, two layers per
     winding and three turns per layer -- with every resistance between the
     turns, the insulation tubes, the resin and the air;
  B. the network inside one turn (2D "T" network);
  C. the core.
Run this file to save thermal_network.png next to it.
"""

import numpy as np

INK, MUTED, GRID = "#0b0b0b", "#6f6d66", "#d9d7cf"
FONT_SCALE = 1.0  # multiplies every font size (larger for a printed page)
C_PRIM, C_SEC, C_INS, C_AIR, C_CORE = "#2a78d6", "#eb6834", "#8a7d5c", "#1baf7a", "#6250d6"


def resistor(ax, p, q, label=None, color=INK, lw=1.2, side=1, fs=7, teeth=6, amp=0.09, off=0.12):
    p, q = np.asarray(p, float), np.asarray(q, float)
    d = q - p
    L = np.hypot(*d)
    u = d / L
    n = np.array([-u[1], u[0]])
    a, b = 0.3 * L, 0.7 * L
    pts = [p, p + u * a]
    for k in range(teeth):
        t = a + (b - a) * (k + 0.5) / teeth
        pts.append(p + u * t + n * amp * (1 if k % 2 == 0 else -1))
    pts += [p + u * b, q]
    pts = np.array(pts)
    ax.plot(pts[:, 0], pts[:, 1], color=color, lw=lw, solid_joinstyle="miter", zorder=2)
    if label:
        m = p + u * L / 2 + n * side * (amp + off)
        ax.text(*m, label, fontsize=fs * FONT_SCALE, color=color, ha="center", va="center", zorder=4,
                bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.85))


def ground(ax, p, label="T air", color=C_AIR, fs=7):
    x, y = p
    for k, w in enumerate((0.22, 0.14, 0.06)):
        ax.plot([x - w, x + w], [y - 0.07 * k, y - 0.07 * k], color=color, lw=1.4, zorder=2)
    if label:
        ax.text(x, y - 0.27, label, fontsize=fs * FONT_SCALE, color=color, ha="center", va="top")


def node(ax, p, color=INK, size=22, label=None, fs=7, dx=0.0, dy=0.18):
    ax.scatter(*p, s=size, color=color, zorder=5, edgecolors="white", linewidths=0.8)
    if label:
        ax.text(p[0] + dx, p[1] + dy, label, fontsize=fs * FONT_SCALE, color=color, ha="center", va="bottom", zorder=6)


def source(ax, p, label="P", color="#c0392b", fs=7, d=(-0.45, 0.45)):
    x, y = p
    ax.annotate("", xy=(x, y), xytext=(x + d[0], y + d[1]),
                arrowprops=dict(arrowstyle="-|>", color=color, lw=1.3), zorder=6)
    ax.text(x + 1.1 * d[0], y + 1.1 * d[1], label, fontsize=fs * FONT_SCALE, color=color,
            ha="right" if d[0] < 0 else "left", va="bottom" if d[1] > 0 else "top")


def panel_winding(ax):
    cols = [("duct air", None), ("primary\nlayer 1", "p"), ("layer\ninsulation", "t"),
            ("primary\nlayer 2", "p"), ("primary-\nsecondary\ninsulation", "t"),
            ("secondary\nlayer 1", "s"), ("layer\ninsulation", "t"), ("secondary\nlayer 2", "s"),
            ("outside air", None)]
    xs = np.arange(len(cols)) * 2.0
    rows = [1.0, 2.6, 4.2]
    y_top, y_bot = 5.5, -0.3
    for x, (name, kind) in zip(xs, cols):
        color = {"p": C_PRIM, "s": C_SEC, "t": C_INS, None: C_AIR}[kind]
        ax.text(x, 7.15, name, fontsize=7.5 * FONT_SCALE, color=color, ha="center", va="bottom", fontweight="bold")
        if kind in ("p", "s"):
            for y in rows:
                ax.add_patch(__import__("matplotlib").patches.FancyBboxPatch(
                    (x - 0.42, y - 0.55), 0.84, 1.1, boxstyle="round,pad=0.02",
                    fc=color + "22", ec=color, lw=1.0, zorder=1))
                node(ax, (x, y), color=color, size=30)
                source(ax, (x, y), "P turn", fs=6)
            ax.text(x, y_bot - 0.55, "turn = T network (B)", fontsize=6 * FONT_SCALE, color=MUTED, ha="center")
        if kind == "t":
            ax.add_patch(__import__("matplotlib").patches.Rectangle(
                (x - 0.12, y_bot - 0.2), 0.24, y_top + 1.0 - y_bot, fc=C_INS + "33", ec=C_INS, lw=0.8, zorder=1))
            segs = [y_bot - 0.05] + rows + [y_top + 0.6]
            for y in segs:
                node(ax, (x, y), color=C_INS, size=18)
            for y0, y1 in zip(segs[:-1], segs[1:]):
                resistor(ax, (x, y0), (x, y1), color=C_INS, amp=0.07, teeth=4)
            # tube ends outside the winding: fins
            for y, cat in ((segs[-1], "ext + top"), (segs[0], "ext + bottom")):
                resistor(ax, (x, y), (x + 0.75, y), color=C_AIR, amp=0.06, teeth=4)
                ground(ax, (x + 0.85, y - 0.05), label=None)
            ax.text(x + 0.2, y_top + 1.05, "fin (ext)", fontsize=6 * FONT_SCALE, color=C_AIR, ha="left")
    # radial resistances between neighbours, at every turn height
    for i in range(len(xs) - 1):
        a, b = cols[i][1], cols[i + 1][1]
        for k, y in enumerate(rows):
            x0, x1 = xs[i] + (0.12 if a == "t" else 0.42 if a else 0.0), xs[i + 1] - (0.12 if b == "t" else 0.42 if b else 0.0)
            if a is None:
                lab = "R ins +\n1/(h duct A)" if k == 2 else None
                resistor(ax, (xs[i] + 0.3, y), (x1, y), label=lab, color=C_AIR, fs=6, side=1, off=0.45)
                ground(ax, (xs[i] + 0.3, y - 0.05), label=None)
            elif b is None:
                lab = "R ins +\n1/(h out A)" if k == 2 else None
                resistor(ax, (x0, y), (xs[i + 1] - 0.3, y), label=lab, color=C_AIR, fs=6, side=1, off=0.45)
                ground(ax, (xs[i + 1] - 0.3, y - 0.05), label=None)
            else:
                lab = None
                if k == 0 and i == 1:
                    lab = "R ins + R resin\n+ R tube/2"
                resistor(ax, (x0, y), (x1, y), label=lab, color=INK, fs=6, amp=0.07, teeth=5,
                         side=-1, off=0.4)
    # axial resistances between the turns of a layer, and the layer ends
    for x, (name, kind) in zip(xs, cols):
        if kind not in ("p", "s"):
            continue
        color = C_PRIM if kind == "p" else C_SEC
        for y0, y1 in zip(rows[:-1], rows[1:]):
            resistor(ax, (x + 0.25, y0 + 0.55), (x + 0.25, y1 - 0.55), color=color, amp=0.05, teeth=3)
        resistor(ax, (x + 0.25, rows[-1] + 0.55), (x + 0.25, y_top + 0.35), color=C_AIR, amp=0.05, teeth=3)
        ground(ax, (x + 0.25, y_top + 0.62), label=None)
        resistor(ax, (x + 0.25, rows[0] - 0.55), (x + 0.25, y_bot - 0.05), color=C_AIR, amp=0.05, teeth=3)
    ax.text(xs[1] + 0.55, (rows[0] + rows[1]) / 2, "2 R ins\n(axial)", fontsize=6 * FONT_SCALE, color=C_PRIM, va="center")
    ax.text(xs[1] + 0.55, y_top + 0.15, "R ins + R resin\n+ 1/(h top A)", fontsize=6 * FONT_SCALE, color=C_AIR, va="center")
    ax.text(xs[2] - 0.2, (rows[1] + rows[2]) / 2, "R axial\nof the tube", fontsize=6 * FONT_SCALE, color=C_INS, ha="right", va="center")
    ground(ax, (xs[0] + 0.3, -1.4), label="all air nodes: T air", fs=7)
    ax.set_xlim(-0.8, xs[-1] + 0.8)
    ax.set_ylim(-2.0, 8.0)
    ax.set_title("A.  Winding, radial x axial section (schematic: 2 layers per winding, 3 turns "
                 "per layer -- the model uses the real counts)", loc="left", fontsize=9 * FONT_SCALE, color=INK)
    ax.annotate("", xy=(xs[-1] - 0.2, -1.75), xytext=(xs[0] + 1.2, -1.75),
                arrowprops=dict(arrowstyle="->", color=MUTED))
    ax.text(xs[-1] - 0.2, -1.65, "radius", fontsize=7 * FONT_SCALE, color=MUTED, ha="right", va="bottom")


def panel_turn(ax):
    patches = __import__("matplotlib").patches
    ax.add_patch(patches.Rectangle((-2.2, -1.7), 4.4, 3.4, fc=C_PRIM + "14", ec=C_PRIM, lw=1.0))
    ax.text(-2.1, 1.6, "conductor (litz + resin)", fontsize=7 * FONT_SCALE, color=C_PRIM, va="top")
    fin, fout, ftop, fbot = (-2.2, 0.0), (2.2, 0.0), (0.9, 1.7), (0.9, -1.7)
    cr, cy, m = (-0.9, 0.0), (0.9, -0.85), (-0.15, -0.95)
    # radial chain (horizontal)
    resistor(ax, fin, cr, "Rr/2", side=1, off=0.15)
    resistor(ax, cr, (0.55, 0.0), "Rr/2", side=1, off=0.15)
    ax.plot([0.55, 0.75], [0, 0], color=INK, lw=1.2)
    ax.plot([1.05, 2.2], [0, 0], color=INK, lw=1.2)
    # axial chain (vertical), hopping over the radial wire
    resistor(ax, fbot, cy, "Ry/2", side=-1, off=0.15)
    ax.plot([0.9, 0.9], [-0.85, -0.15], color=INK, lw=1.2)
    hop = np.linspace(-np.pi / 2, np.pi / 2, 20)
    ax.plot(0.9 + 0.15 * np.cos(hop), 0.15 * np.sin(hop), color=INK, lw=1.2)
    resistor(ax, (0.9, 0.15), ftop, "Ry/2", side=-1, off=0.15)
    resistor(ax, cr, m, "-Rr/6", color="#c0392b", side=1, off=0.2)
    resistor(ax, cy, m, "-Ry/6", color="#c0392b", side=-1, off=0.2)
    for p, lab, dx, dy in ((fin, "inner face", -0.15, 0.15), (fout, "outer face", 0.15, 0.15),
                           (ftop, "top face", 0, 0.12), (fbot, "bottom face", 0, -0.42)):
        node(ax, p, label=lab, dx=dx, dy=dy)
    node(ax, cr, color=MUTED)
    node(ax, cy, color=MUTED)
    node(ax, m, color=C_PRIM, size=40, label="T mean", dx=0.55, dy=-0.4)
    source(ax, m, "P turn", d=(-0.5, -0.45))
    ax.text(0, -2.3, "Rr = radial resistance of the conductor, Ry = axial.\nThe negative "
            "resistances make the node the exact\nMEAN temperature with uniform losses (Mellor).\n"
            "Hot spot = mean + peak of the 2D uniform-loss solution.",
            fontsize=6.5 * FONT_SCALE, color=MUTED, ha="center", va="top")
    ax.set_xlim(-3.3, 3.3)
    ax.set_ylim(-3.9, 2.4)
    ax.set_title("B.  Inside one turn", loc="left", fontsize=9 * FONT_SCALE, color=INK)


def panel_core(ax):
    # frame outline
    ax.add_patch(__import__("matplotlib").patches.Rectangle((0, 0), 6, 8, fc=C_CORE + "10", ec=C_CORE, lw=1))
    ax.add_patch(__import__("matplotlib").patches.Rectangle((1, 1), 4, 6, fc="white", ec=C_CORE, lw=1))
    ax.add_patch(__import__("matplotlib").patches.Rectangle((-0.45, 3.0), 1.9, 2.0, fc=C_PRIM + "18",
                                                             ec=C_PRIM, lw=0.8, ls="--"))
    ax.text(-0.4, 5.05, "winding", fontsize=6 * FONT_SCALE, color=C_PRIM, va="bottom")
    col_left = [(0.5, 1.6), (0.5, 3.4), (0.5, 4.0), (0.5, 4.6), (0.5, 6.4)]
    for p in col_left:
        node(ax, p, color=C_CORE)
    resistor(ax, col_left[0], col_left[1], None, color=C_CORE, amp=0.06, teeth=4)
    resistor(ax, col_left[1], col_left[2], None, color="#c0392b", amp=0.06, teeth=3)
    ax.text(0.72, 3.7, "air gap", fontsize=6 * FONT_SCALE, color="#c0392b", va="center")
    resistor(ax, col_left[2], col_left[3], None, color=C_CORE, amp=0.06, teeth=3)
    resistor(ax, col_left[3], col_left[4], None, color=C_CORE, amp=0.06, teeth=4)
    right = [(5.5, 1.6), (5.5, 4.0), (5.5, 6.4)]
    for p in right:
        node(ax, p, color=C_CORE)
    resistor(ax, right[0], right[1], None, color=C_CORE, amp=0.06, teeth=4)
    resistor(ax, right[1], right[2], None, color=C_CORE, amp=0.06, teeth=4)
    for y in (0.5, 7.5):
        xs = [0.5, 1.5, 2.5, 3.5, 4.5, 5.5]
        for x in xs:
            node(ax, (x, y), color=C_CORE)
        for x0, x1 in zip(xs[:-1], xs[1:]):
            resistor(ax, (x0, y), (x1, y), None, color=C_CORE, amp=0.06, teeth=3)
        resistor(ax, (0.5, y), (0.5, 1.6 if y < 1 else 6.4), None, color=C_CORE, amp=0.06, teeth=3)
        resistor(ax, (5.5, y), (5.5, 1.6 if y < 1 else 6.4), None, color=C_CORE, amp=0.06, teeth=3)
        for x in xs[1:-1]:
            resistor(ax, (x, y), (x, y + (0.85 if y > 1 else -0.85)), None, color=C_AIR, amp=0.05, teeth=3)
            ground(ax, (x, y + (0.95 if y > 1 else -1.0)), label=None)
    for p in col_left[2:4]:
        resistor(ax, p, (-0.35, p[1]), None, color=C_AIR, amp=0.05, teeth=3)
        ground(ax, (-0.4, p[1] - 0.05), label=None)
    ax.text(-0.55, 4.3, "h duct", fontsize=6 * FONT_SCALE, color=C_AIR, ha="right")
    ax.text(3.0, 8.95, "top faces: h core top", fontsize=6 * FONT_SCALE, color=C_AIR, ha="center")
    ax.text(3.0, -0.95, "bottom faces: h core bottom", fontsize=6 * FONT_SCALE, color=C_AIR, ha="center")
    ax.text(3.3, 4.0, "every core node:\nloss P core x V / V core\nT network across\nthe laminations\n"
            "to front + back\nfaces (h core v)\nside faces (h core v)", fontsize=6.5 * FONT_SCALE, color=MUTED,
            ha="center", va="center")
    ax.set_xlim(-1.6, 7.0)
    ax.set_ylim(-1.6, 9.4)
    ax.set_title("C.  Core (front view)", loc="left", fontsize=9 * FONT_SCALE, color=INK)


def draw(fig):
    fig.clear()
    gs = fig.add_gridspec(2, 2, height_ratios=[1.15, 1.0], hspace=0.12, wspace=0.05)
    axA = fig.add_subplot(gs[0, :])
    axB = fig.add_subplot(gs[1, 0])
    axC = fig.add_subplot(gs[1, 1])
    panel_winding(axA)
    panel_turn(axB)
    panel_core(axC)
    for ax in (axA, axB, axC):
        ax.set_aspect("equal")
        ax.axis("off")
    fig.suptitle("Thermal resistance network of the analytical model", x=0.01, ha="left",
                 fontsize=11 * FONT_SCALE, color=INK)
    return fig


if __name__ == "__main__":
    import os
    import sys
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib.figure import Figure
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                             "thermal_network.png")
    fig = Figure(figsize=(15, 12))
    draw(fig)
    fig.savefig(out, dpi=110, facecolor="white", bbox_inches="tight")
    print(out)
