"""Section of the geometry built by transformer_geometry.py /
transformer_geometry_rectangular.py (transformer_model_closed.step) through
the column axes, with the interesting distances drawn as dimension arrows. Every distance is MEASURED on the STEP
itself, on exact sections of its solids:

  * the plane through the column axes (z = middle of the core depth), which
    gives the core, window, yokes, air gaps and, for every turn, its radial
    position and its height;
  * the horizontal plane at mid-height of the window, which gives the depths
    (column depth, outer extent of the winding).

The drawing is that section (every solid of the STEP cut by the plane); the
table on the right lists every value, the depths included.

    python geometry_dimensions.py [--step path] [--png out.png] [--no-show]

Run as its own process (the Geometry Builder screen launches it): it loads
Netgen/OCC, which the UI process does not.
"""

import argparse
import os
import re
import sys

os.environ.setdefault("OPENBLAS_NUM_THREADS", "8")  # see transformer_geometry.py

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
STEP_NAME = "transformer_model_closed.step"

COLORS = {"core": "#8f98a3", "gap": "#9fd3f0", "ringp": "#e08a2e", "rings": "#b5522b",
          "pins": "#ded8c8", "sins": "#ded8c8", "ptube": "#f2e3a0", "stube": "#f2e3a0",
          "ps": "#f0d77a", "other": "#cccccc"}
C_DIM = "#1336a8"


def kind_of(name):
    n = str(name or "")
    if n.startswith("Core"):
        return "core"
    if n.startswith("entrefer"):
        return "gap"
    if re.fullmatch(r"ringp\d+", n):
        return "ringp"
    if re.fullmatch(r"rings\d+", n):
        return "rings"
    if n.startswith("pinsulator"):
        return "pins"
    if n.startswith("sinsulator"):
        return "sins"
    if n.startswith("p_layer insulator"):
        return "ptube"
    if n.startswith("s_layer insulator"):
        return "stube"
    if n.startswith("primary_secondary_insulation"):
        return "ps"
    return "other"


# ----------------------------------------------------------------------
# Measuring
# ----------------------------------------------------------------------
def _plane(occ, point, normal, hdir, size):
    wp = occ.WorkPlane(occ.Axes(occ.Pnt(*point), n=normal, h=hdir))
    return wp.RectangleC(size, size).Face()


def _section_points(solid, face, n=40):
    """Points on the edges of the section of solid by face (exact curves,
    sampled), as an (N, 3) array; empty when the plane misses the solid."""
    try:
        sec = solid * face
    except Exception:  # noqa: BLE001
        return np.zeros((0, 3))
    pts = []
    for e in sec.edges:
        t0, t1 = e.parameter_interval
        for t in np.linspace(t0, t1, n):
            p = e.Value(float(t))
            pts.append((p.x, p.y, p.z))
    return np.array(pts) if pts else np.zeros((0, 3))


def _edges_2d(solid, face):
    """Straight edges of the section, as ((x0, y0), (x1, y1))."""
    out = []
    try:
        sec = solid * face
    except Exception:  # noqa: BLE001
        return out
    for e in sec.edges:
        t0, t1 = e.parameter_interval
        a, b, m = e.Value(t0), e.Value(t1), e.Value(0.5 * (t0 + t1))
        straight = abs((m.x - a.x) * (b.y - a.y) - (m.y - a.y) * (b.x - a.x)) < 1e-6 * (1 + abs(b.x - a.x) + abs(b.y - a.y)) ** 2
        if straight:
            out.append(((a.x, a.y), (b.x, b.y)))
    return out


def measure(shape):
    """All the distances, in the STEP's units (mm)."""
    import netgen.occ as occ
    solids = [(kind_of(s.name), str(s.name), s) for s in shape.solids]
    cores = [s for k, _, s in solids if k == "core"]
    if not cores:
        raise ValueError("no solid named Core* in the STEP")
    (bx0, by0, bz0), (bx1, by1, bz1) = shape.bounding_box
    size = 4 * max(bx1 - bx0, by1 - by0, bz1 - bz0)
    cb = [c.bounding_box for c in cores]
    zc = 0.5 * (min(b[0][2] for b in cb) + max(b[1][2] for b in cb))
    xm, ym = 0.5 * (bx0 + bx1), 0.5 * (by0 + by1)
    front = _plane(occ, (xm, ym, zc), occ.Z, occ.X, size)

    # Core, in the plane through the axes.
    pts = np.vstack([_section_points(c, front) for c in cores])
    X0, X1, Y0, Y1 = pts[:, 0].min(), pts[:, 0].max(), pts[:, 1].min(), pts[:, 1].max()
    edges = [e for c in cores for e in _edges_2d(c, front)]
    tol = 1e-3 * (X1 - X0)
    vx = sorted({round(a[0], 6) for a, b in edges if abs(a[0] - b[0]) < tol
                 and X0 + tol < a[0] < X1 - tol})
    if len(vx) < 2:
        raise ValueError("could not find the window of the core in the section")
    wx0, wx1 = vx[0], vx[-1]
    hy = [a[1] for a, b in edges if abs(a[1] - b[1]) < tol and Y0 + tol < a[1] < Y1 - tol
          and wx0 + tol < 0.5 * (a[0] + b[0]) < wx1 - tol]
    wy0, wy1 = min(hy), max(hy)
    M = {"front_plane": front, "z_axis_plane": zc, "core": {"x0": X0, "x1": X1, "y0": Y0, "y1": Y1, "wx0": wx0, "wx1": wx1,
                                      "wy0": wy0, "wy1": wy1}}
    axes = [0.5 * (X0 + wx0), 0.5 * (wx1 + X1)]
    M["axes"] = axes

    # Air gaps: holes of the column in the section (entrefer solids, or the
    # horizontal core edges inside a column).
    gaps = []
    for k, name, s in solids:
        if k == "gap":
            p = _section_points(s, front, 8)
            if len(p):
                gaps.append({"name": name, "x0": p[:, 0].min(), "x1": p[:, 0].max(),
                             "y0": p[:, 1].min(), "y1": p[:, 1].max()})
    M["gaps"] = sorted(gaps, key=lambda g: (g["x0"], g["y0"]))

    # Depths, in the horizontal plane at mid-height of the window.
    top = _plane(occ, (xm, 0.5 * (wy0 + wy1), zc), occ.Y, occ.X, size)
    p = np.vstack([_section_points(c, top, 8) for c in cores])
    M["core"]["z0"], M["core"]["z1"] = p[:, 2].min(), p[:, 2].max()

    # Winding parts: right half (x > axis) of each section.
    parts = []
    for k, name, s in solids:
        if k in ("core", "gap", "other"):
            continue
        p = _section_points(s, front)
        if not len(p):
            continue
        ax_ = min(axes, key=lambda a: abs(a - 0.5 * (p[:, 0].min() + p[:, 0].max())))
        r = p[p[:, 0] > ax_ + 1e-9]
        if not len(r):
            continue
        q = _section_points(s, top, 721)
        parts.append({"kind": k, "name": name, "col": axes.index(ax_), "axis": ax_,
                      "r0": r[:, 0].min() - ax_, "r1": r[:, 0].max() - ax_,
                      "y0": r[:, 1].min(), "y1": r[:, 1].max(),
                      "zext": (q[:, 2].min(), q[:, 2].max()) if len(q) else None,
                      "xext": (q[:, 0].min(), q[:, 0].max()) if len(q) else None})
    M["parts"] = parts
    M["columns"] = []
    for c in range(2):
        mine = [q for q in parts if q["col"] == c]
        if not any(q["kind"] in ("ringp", "rings") for q in mine):
            continue
        M["columns"].append(_winding(c, axes[c], mine))
    return M


def _layers(rings):
    """Rings grouped by radial position (one group per layer)."""
    out = []
    for r in sorted(rings, key=lambda q: (q["r0"], q["y0"])):
        if out and abs(r["r0"] - out[-1][0]["r0"]) < 0.25 * (r["r1"] - r["r0"]):
            out[-1].append(r)
        else:
            out.append([r])
    return [sorted(l, key=lambda q: q["y0"]) for l in out]


def _winding(col, axis, parts):
    W = {"col": col, "axis": axis}
    for w in ("p", "s"):
        rings = [q for q in parts if q["kind"] == "ring" + w]
        if not rings:
            continue
        lay = _layers(rings)
        ins = [q for q in parts if q["kind"] == w + "ins"]
        tubes = sorted([q for q in parts if q["kind"] == w + "tube"], key=lambda q: q["r0"])
        r0 = rings[0]
        ins_r0 = min((q["r0"] for q in ins), default=None)
        W[w] = {
            "layers": lay, "n_layers": len(lay), "turns": [len(l) for l in lay],
            "r0": min(q["r0"] for q in rings), "r1": max(q["r1"] for q in rings),
            "y0": min(q["y0"] for q in rings), "y1": max(q["y1"] for q in rings),
            "w": r0["y1"] - r0["y0"], "t": r0["r1"] - r0["r0"],
            "pitch": (lay[0][1]["y0"] - lay[0][0]["y0"]) if len(lay[0]) > 1 else None,
            "ins": (min(q["r0"] for q in lay[0]) - ins_r0) if ins_r0 is not None else None,
            "ins_r0": ins_r0, "ins_r1": max((q["r1"] for q in ins), default=None),
            "ins_y0": min((q["y0"] for q in ins), default=None),
            "ins_y1": max((q["y1"] for q in ins), default=None),
            "tubes": tubes,
            "layer_gap": [lay[i + 1][0]["r0"] - lay[i][0]["r1"] for i in range(len(lay) - 1)],
        }
    ps = [q for q in parts if q["kind"] == "ps"]
    W["ps"] = ps[0] if ps else None
    outer = [q for q in parts if q["kind"] in ("ringp", "rings", "pins", "sins")]
    W["R_out"] = max(q["r1"] for q in outer)
    W["y0"] = min(q["y0"] for q in outer)
    W["y1"] = max(q["y1"] for q in outer)
    ext = [q for q in outer if q["zext"]]
    if ext:
        W["z_out"] = (min(q["zext"][0] for q in ext), max(q["zext"][1] for q in ext))
        W["x_out"] = (min(q["xext"][0] for q in ext), max(q["xext"][1] for q in ext))
    return W


def dimension_list(M):
    """(label, value) of every distance, and the arrows: (p0, p1, label,
    ext0, ext1) with points (x, y, z); ext = the point the extension line
    starts from (or None)."""
    c = M["core"]
    z = M["z_axis_plane"]
    X0, X1, Y0, Y1 = c["x0"], c["x1"], c["y0"], c["y1"]
    wx0, wx1, wy0, wy1 = c["wx0"], c["wx1"], c["wy0"], c["wy1"]
    S = max(X1 - X0, Y1 - Y0)
    rows, arrows = [], []

    def add(label, v, p0=None, p1=None, e0=None, e1=None, group="Core"):
        rows.append((group, label, v))
        if p0 is not None:
            arrows.append((p0, p1, f"{label} {_f(v)}", e0, e1))

    cols = M["columns"]
    x_lo = min([X0] + [W["axis"] - W["R_out"] for W in cols])
    x_hi = max([X1] + [W["axis"] + W["R_out"] for W in cols])
    # Core.
    yb = Y0 - 0.06 * S
    add("left column width", wx0 - X0, (X0, yb, z), (wx0, yb, z), (X0, Y0, z), (wx0, Y0, z))
    add("window width", wx1 - wx0, (wx0, yb, z), (wx1, yb, z), (wx0, Y0, z), (wx1, Y0, z))
    add("right column width", X1 - wx1, (wx1, yb, z), (X1, yb, z), (wx1, Y0, z), (X1, Y0, z))
    yb2 = Y0 - 0.13 * S
    add("core width", X1 - X0, (X0, yb2, z), (X1, yb2, z), (X0, Y0, z), (X1, Y0, z))
    xr = x_hi + 0.06 * S
    add("bottom yoke width", wy0 - Y0, (xr, Y0, z), (xr, wy0, z), (X1, Y0, z), (X1, wy0, z))
    add("window height", wy1 - wy0, (xr, wy0, z), (xr, wy1, z), (X1, wy0, z), (X1, wy1, z))
    add("top yoke width", Y1 - wy1, (xr, wy1, z), (xr, Y1, z), (X1, wy1, z), (X1, Y1, z))
    xr2 = x_hi + 0.13 * S
    add("core height", Y1 - Y0, (xr2, Y0, z), (xr2, Y1, z), (X1, Y0, z), (X1, Y1, z))
    yt = Y1 + 0.05 * S
    add("core depth", c["z1"] - c["z0"], (X1, yt, c["z0"]), (X1, yt, c["z1"]), (X1, Y1, c["z0"]), None)
    add("distance between column axes", M["axes"][1] - M["axes"][0])
    if M["gaps"]:
        xmid = 0.5 * (X0 + X1)
        per_col = sum(1 for g in M["gaps"] if 0.5 * (g["x0"] + g["x1"]) < xmid)
        th = sorted({round(g["y1"] - g["y0"], 4) for g in M["gaps"]})
        add("air gaps per column", per_col)
        add("air gap thickness", " / ".join(_f(t) for t in th))
        add("air gap thickness x number (per column)", per_col * th[0] if len(th) == 1 else "-")
        for g in M["gaps"]:
            arrows.append(((g["x1"] + 0.02 * S, g["y0"], z), (g["x1"] + 0.02 * S, g["y1"], z),
                           f"air gap {_f(g['y1'] - g['y0'])}", None, None))
    else:
        add("air gap", "none")
    # Windings.
    for W in cols:
        a, grp = W["axis"], f"Winding, column {W['col'] + 1}"
        X = lambda r: a + r
        xl = a - W["R_out"]
        y_top = Y1 + 0.05 * S
        chain = []
        if "p" in W:
            p = W["p"]
            col_face = wx0 if W["col"] == 0 else X1
            add("column face - 1st primary conductor", X(p["r0"]) - col_face, group=grp)
            chain.append((col_face, X(p["r0"]), "column - conductor"))
            chain.append((X(p["r0"]), X(p["r1"]), "primary build"))
        if "p" in W and "s" in W:
            chain.append((X(W["p"]["r1"]), X(W["s"]["r0"]), "P-S copper gap"))
        if "s" in W:
            chain.append((X(W["s"]["r0"]), X(W["s"]["r1"]), "secondary build"))
        for i, (u, v, lab) in enumerate(chain):
            yy = wy1 + (0.04 + 0.035 * i) * S + (Y1 - wy1)
            add(lab, v - u, (u, yy, z), (v, yy, z), (u, W["y1"], z), (v, W["y1"], z), group=grp)
        yy = Y1 + (0.06 + 0.035 * len(chain)) * S
        add("outer radius (from axis)", W["R_out"], (a, yy, z), (a + W["R_out"], yy, z),
            (a, Y1, z), (a + W["R_out"], W["y1"], z), group=grp)
        # Heights, on the left of the winding (drawn for the first column only:
        # the second one would fall on the first winding; both are in the table).
        first = W["col"] == 0

        def add_c(label, v, *pts):
            add(label, v, *(pts if first else ()), group=grp)

        for i, w in enumerate(("s", "p")):
            if w not in W:
                continue
            d = W[w]
            xx = xl - (0.04 + 0.05 * i) * S
            name = "primary" if w == "p" else "secondary"
            add_c(f"{name} height (copper)", d["y1"] - d["y0"], (xx, d["y0"], z), (xx, d["y1"], z),
                  (a - d["r1"], d["y0"], z), (a - d["r1"], d["y1"], z))
        xx = xl - 0.04 * S
        add_c("yoke - lowest conductor", min(W[w]["y0"] for w in ("p", "s") if w in W) - wy0,
              (xx - 0.1 * S, wy0, z), (xx - 0.1 * S, min(W[w]["y0"] for w in ("p", "s") if w in W), z),
              (X0, wy0, z), None)
        add_c("highest conductor - yoke", wy1 - max(W[w]["y1"] for w in ("p", "s") if w in W),
              (xx - 0.1 * S, max(W[w]["y1"] for w in ("p", "s") if w in W), z), (xx - 0.1 * S, wy1, z),
              None, (X0, wy1, z))
        for w in ("p", "s"):
            if w not in W:
                continue
            d, name = W[w], ("primary" if w == "p" else "secondary")
            add(f"{name}: layers x turns", f"{d['n_layers']} x {'/'.join(str(t) for t in sorted(set(d['turns'])))}",
                group=grp)
            add(f"{name}: conductor width (axial)", d["w"], group=grp)
            add(f"{name}: conductor thickness (radial)", d["t"], group=grp)
            if d["pitch"] is not None:
                add(f"{name}: pitch", d["pitch"], group=grp)
            if d["ins"] is not None:
                add(f"{name}: turn insulation", d["ins"], group=grp)
            for i, g in enumerate(d["layer_gap"]):
                add(f"{name}: copper gap layer {i + 1}-{i + 2}", g, group=grp)
            for t in d["tubes"]:
                add(f"{name}: {t['name']} thickness / height", f"{_f(t['r1'] - t['r0'])} / {_f(t['y1'] - t['y0'])}",
                    group=grp)
            add(f"{name}: inner / outer radius (copper)", f"{_f(d['r0'])} / {_f(d['r1'])}", group=grp)
        if W["ps"]:
            q = W["ps"]
            add("P-S insulation thickness", q["r1"] - q["r0"], group=grp)
            add_c("P-S insulation height", q["y1"] - q["y0"],
                  (a + q["r1"] + 0.01 * S, q["y0"], z), (a + q["r1"] + 0.01 * S, q["y1"], z), None, None)
            add("P-S insulation - yoke (bottom / top)", f"{_f(q['y0'] - wy0)} / {_f(wy1 - q['y1'])}", group=grp)
        if "z_out" in W:
            z0, z1 = W["z_out"]
            add("winding outer depth (z)", z1 - z0, (a + W["R_out"], W["y1"] + 0.02 * S, z0),
                (a + W["R_out"], W["y1"] + 0.02 * S, z1), None, None, group=grp)
            add("winding outer width (x)", W["x_out"][1] - W["x_out"][0], group=grp)
    if len(cols) == 2:
        sp = (cols[1]["axis"] - cols[1]["R_out"]) - (cols[0]["axis"] + cols[0]["R_out"])
        yy = wy0 + 0.04 * S
        add("spacing between the two windings", sp, (cols[0]["axis"] + cols[0]["R_out"], yy, z),
            (cols[1]["axis"] - cols[1]["R_out"], yy, z), None, None, group="Winding")
    elif cols:
        W = cols[0]
        u = W["axis"] + W["R_out"]
        if u < wx1:
            yy = wy0 + 0.04 * S
            add("clearance winding - unwound column", wx1 - u, (u, yy, z), (wx1, yy, z), None, None,
                group="Winding")
    return rows, arrows


def _f(v):
    if isinstance(v, str):
        return v
    return f"{v:.3g}" if abs(v) < 10 else f"{v:.1f}"


# ----------------------------------------------------------------------
# Drawing of the section
# ----------------------------------------------------------------------
def _chain(segs):
    """Polylines joined end to end into one closed loop."""
    out, rest = list(segs[0]), list(segs[1:])
    while rest:
        end = out[-1]
        d = [(min(np.hypot(*(q[0] - end)), np.hypot(*(q[-1] - end))), i) for i, q in enumerate(rest)]
        i = min(d)[1]
        q = rest.pop(i)
        if np.hypot(*(q[-1] - end)) < np.hypot(*(q[0] - end)):
            q = q[::-1]
        out.extend(q[1:])
    return np.array(out)


def _area(L):
    x, y = L[:, 0], L[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def section_patches(shape, face):
    """[(kind, Path)] of the section of every solid by face (x, y)."""
    from matplotlib.path import Path
    out = []
    for sld in shape.solids:
        try:
            sec = sld * face
        except Exception:  # noqa: BLE001
            continue
        for f in sec.faces:
            loops = []
            for w in f.wires:
                segs = []
                for e in w.edges:
                    t0, t1 = e.parameter_interval
                    pts = [e.Value(float(t)) for t in np.linspace(t0, t1, 30)]
                    segs.append(np.array([(q.x, q.y) for q in pts]))
                if segs:
                    loops.append(_chain(segs))
            if not loops:
                continue
            i0 = int(np.argmax([abs(_area(L)) for L in loops]))
            verts, codes = [], []
            for j, L in enumerate(loops):
                if (j == i0) != (_area(L) > 0):   # outer loop counter-clockwise, holes clockwise
                    L = L[::-1]
                verts += list(L) + [L[0]]
                codes += [Path.MOVETO] + [Path.LINETO] * (len(L) - 1) + [Path.CLOSEPOLY]
            out.append((kind_of(sld.name), Path(verts, codes)))
    return out


ORDER = {"core": 1, "gap": 2, "ps": 3, "ptube": 3, "stube": 3, "pins": 4, "sins": 4, "ringp": 5, "rings": 5}


def _dim(ax, p0, p1, label, e0, e1, S, fs=7):
    """Dimension p0 -> p1 in the plane of the section, extension lines from
    e0 / e1 (or None)."""
    p0, p1 = np.array(p0[:2], float), np.array(p1[:2], float)
    L = float(np.hypot(*(p1 - p0)))
    if L <= 0:
        return
    for e, p in ((e0, p0), (e1, p1)):
        if e is not None:
            ax.plot([e[0], p[0]], [e[1], p[1]], color=C_DIM, lw=0.45, ls=(0, (2, 2)), zorder=20)
    ax.annotate("", xy=tuple(p0), xytext=tuple(p1), zorder=21,
                arrowprops=dict(arrowstyle="<|-|>", color=C_DIM, lw=0.8, shrinkA=0, shrinkB=0,
                                mutation_scale=7))
    vertical = abs(p1[1] - p0[1]) > abs(p1[0] - p0[0])
    small = L < 0.035 * S
    box = dict(fc="white", ec="none", alpha=0.8, pad=0.3)
    if vertical and small:
        ax.text(p0[0], max(p0[1], p1[1]) + 0.006 * S, label, fontsize=fs, color=C_DIM, ha="center",
                va="bottom", zorder=30, bbox=box)
    elif vertical:
        ax.text(p0[0] - 0.004 * S, 0.5 * (p0[1] + p1[1]), label, fontsize=fs, color=C_DIM, rotation=90,
                ha="right", va="center", zorder=30, bbox=box)
    elif small:
        ax.text(max(p0[0], p1[0]) + 0.006 * S, p0[1], label, fontsize=fs, color=C_DIM, ha="left",
                va="center", zorder=30, bbox=box)
    else:
        ax.text(0.5 * (p0[0] + p1[0]), p0[1] + 0.004 * S, label, fontsize=fs, color=C_DIM, ha="center",
                va="bottom", zorder=30, bbox=box)


def show(step, png=None, show_window=True):
    import matplotlib
    if not show_window:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import PathPatch, Patch
    from netgen.occ import OCCGeometry

    shape = OCCGeometry(step).shape
    M = measure(shape)
    rows, arrows = dimension_list(M)
    c = M["core"]
    S = max(c["x1"] - c["x0"], c["y1"] - c["y0"])

    fig = plt.figure(figsize=(17, 10))
    try:
        fig.canvas.manager.set_window_title(f"Section with dimensions - {step}")
    except Exception:  # noqa: BLE001
        pass
    ax = fig.add_axes([0.04, 0.06, 0.64, 0.88])
    pts = []
    for k, path in sorted(section_patches(shape, M["front_plane"]), key=lambda t: ORDER.get(t[0], 0)):
        ax.add_patch(PathPatch(path, fc=COLORS.get(k, "#cccccc"), ec="#202428", lw=0.4,
                               zorder=ORDER.get(k, 0)))
        pts.append(path.vertices)
    for a in arrows:
        if abs(a[0][2] - a[1][2]) > 1e-9:
            continue   # depths (along z): in the table only
        _dim(ax, *a, S=S)
        pts.append(np.array([a[0][:2], a[1][:2]]))
    for xa in M["axes"]:
        ax.plot([xa, xa], [c["y0"] - 0.02 * S, c["y1"] + 0.02 * S], color="#555", lw=0.5, ls="-.", zorder=6)
    P = np.vstack(pts)
    lo, hi = P.min(0) - 0.05 * S, P.max(0) + 0.05 * S
    ax.set_xlim(lo[0], hi[0])
    ax.set_ylim(lo[1], hi[1])
    ax.set_aspect("equal")
    ax.set_xlabel("x (mm)")
    ax.set_ylabel("y (mm)")
    ax.tick_params(labelsize=8)
    ax.set_title(f"Section of {os.path.basename(step)} through the column axes "
                 f"(z = {M['z_axis_plane']:.4g} mm) - all distances measured on the STEP, in mm",
                 fontsize=9)
    legend = [("core", "core"), ("gap", "air gap"), ("ringp", "primary"), ("rings", "secondary"),
              ("pins", "turn insulation"), ("ptube", "layer / P-S insulation")]
    ax.legend(handles=[Patch(fc=COLORS[k], ec="#202428", lw=0.4, label=t) for k, t in legend],
              loc="upper center", bbox_to_anchor=(0.5, -0.06), ncol=6, fontsize=8, frameon=False)

    tx = fig.add_axes([0.70, 0.02, 0.30, 0.94])
    tx.axis("off")
    lines, grp = [], None
    for g, label, v in rows:
        if g != grp:
            lines.append(("", ""))
            lines.append((g, None))
            grp = g
        lines.append((label, _f(v) if not isinstance(v, str) else v))
    y = 1.0
    dy = min(0.022, 0.98 / max(len(lines), 1))
    fs = max(5.5, min(8.5, 360 * dy))
    for label, v in lines:
        if v is None:
            tx.text(0.0, y, label, fontsize=fs + 0.5, weight="bold", va="top", transform=tx.transAxes)
        elif label:
            tx.text(0.02, y, label, fontsize=fs, va="top", transform=tx.transAxes)
            tx.text(0.98, y, v, fontsize=fs, va="top", ha="right", family="monospace", transform=tx.transAxes)
        y -= dy
    fig.text(0.70, 0.975, "All distances in mm", fontsize=10, weight="bold")

    for g, label, v in rows:
        print(f"{g:<22} {label:<48} {_f(v) if not isinstance(v, str) else v}")
    if png:
        fig.savefig(png, dpi=150)
        print("saved", png)
    if show_window:
        plt.show()


def main():
    import project_paths as pp
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--step", default=None, help=f"default: the project's {STEP_NAME}")
    ap.add_argument("--png", default=None, help="also save the view to this image")
    ap.add_argument("--no-show", action="store_true", help="do not open the window")
    a = ap.parse_args()
    step = a.step or pp.geometry_file(STEP_NAME)
    try:
        if not os.path.isfile(step):
            raise FileNotFoundError(f"{step} not found -- build the geometry first.")
        show(step, a.png, not a.no_show)
    except Exception as exc:  # noqa: BLE001
        import traceback
        traceback.print_exc()
        if not a.no_show:
            try:
                import tkinter as tk
                from tkinter import messagebox
                r = tk.Tk()
                r.withdraw()
                messagebox.showerror("Geometry dimensions", f"{type(exc).__name__}: {exc}")
                r.destroy()
            except Exception:  # noqa: BLE001
                pass
        sys.exit(1)


if __name__ == "__main__":
    sys.path.insert(0, HERE)
    main()
