"""Turn-by-turn inductance matrix from a lumped magnetic circuit: a 3D
reluctance network built from the geometry of the STEP
(transformer_model_closed.step).

The result has the layout of induc.mat / induc_femm.mat: one row and column
per turn (ringp1..ringpN1, rings1..ringsN2), values in nH, so it can be
compared element by element with the FEM matrices and loaded by the HF model.

Network
-------
The cut through the column axes is divided into rectangular cells, each a
lumped reluctance element: core iron (mu_r), air gap, or air (mandrel,
insulations, space between layers and windings, window, outside air). Every
turn of every layer is a current source on its two faces, at its real
position. Each cell has its real length t along the turns (_thickness_3d):

  * iron and air gaps: the core depth (their real section);
  * air of the window, under the yokes: the part of the turn contour that
    runs inside the core depth;
  * air outside the window (outer side, in front of and behind the core,
    open above and below): the rest of the turn contour at that distance from
    the column axis, which grows like 2 pi r -- the field there spreads in 3D.

So each turn has its real length in the window and outside it. The unknown is
the flux function psi (the flux crossing between two points): a cell of
length t, height h and width w has the permeance mu t h / w, each current
counts once (Ampere), and the flux linked by a turn is psi(left face) -
psi(right face); L[i, j] is the flux linked by turn i per ampere in turn j.

    python lumped_inductance.py [--step path | --fem model.fem] [--out result.json] [--mat induc_lumped.mat]
"""

import argparse
import json
import math
import os
import re
import sys

os.environ.setdefault("OPENBLAS_NUM_THREADS", "8")  # see transformer_geometry.py

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

MU0 = 4e-7 * math.pi
RESULT_NAME = "lumped_inductance.json"
MAT_NAME = "induc_lumped.mat"

DEFAULTS = {
    "mu_r": None,               # None: MATERIALS["Core"]["ngsolve"]["mu_r"] of the config
    "stacking": 1.0,            # iron share of the core section (FEMM/NGSolve use the plain mu_r)
    "cells_per_conductor": 3,   # grid cells across the smallest conductor dimension
    "cells_core": 60,           # grid cells across the core, away from the windings
    "margin": 1.5,              # air around the transformer, in transformer sizes
}


def natural_key(s):
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", str(s))]


# ----------------------------------------------------------------------
# Geometry from the STEP (mm)
# ----------------------------------------------------------------------
def geometry_from_step(step):
    """Core, gaps and every turn (radii from its column axis, heights,
    contour length) measured on the STEP."""
    import netgen.occ as occ
    import geometry_dimensions as gd

    shape = occ.OCCGeometry(step).shape
    M = gd.measure(shape)
    c = M["core"]
    face = M["front_plane"]
    axes = M["axes"]
    solids = {str(s.name): s for s in shape.solids}
    rings = []
    for q in M["parts"]:
        if q["kind"] not in ("ringp", "rings"):
            continue
        s = solids[q["name"]]
        # Contour length at the centroid of the section: volume / section area
        # (Pappus), the section being the half on the axis' right.
        area = 0.0
        try:
            for f in (s * face).faces:
                if f.center.x > q["axis"]:
                    area += f.mass
        except Exception:  # noqa: BLE001
            area = 0.0
        P = s.mass / area if area > 0 else None
        rings.append({"name": q["name"], "winding": "p" if q["kind"] == "ringp" else "s", "col": q["col"],
                      "r0": q["r0"], "r1": q["r1"], "y0": q["y0"], "y1": q["y1"],
                      "rc": 0.5 * (q["r0"] + q["r1"]), "P": P})
    rings.sort(key=lambda r: (r["winding"] != "p", natural_key(r["name"])))
    gaps = [{"col": 0 if 0.5 * (g["x0"] + g["x1"]) < 0.5 * (c["x0"] + c["x1"]) else 1,
             "t": g["y1"] - g["y0"], "x0": g["x0"], "x1": g["x1"], "y0": g["y0"], "y1": g["y1"]}
            for g in M["gaps"]]
    return {
        "source": step,
        "depth": c["z1"] - c["z0"],
        "x0": c["x0"], "x1": c["x1"], "y0": c["y0"], "y1": c["y1"],
        "wx0": c["wx0"], "wx1": c["wx1"], "wy0": c["wy0"], "wy1": c["wy1"],
        "axes": axes, "gaps": gaps, "rings": rings,
    }


def geometry_from_fem(fem_path, perimeter_step=None):
    """The same geometry dict, read from a FEMM model file (.fem) written by
    femm/sim_inductance.py: the exact cut its matrix was computed on (core,
    window, air gaps, both faces of every turn with its circuit name, depth).
    Use it to compare with matrices computed on a geometry that has been
    rebuilt since. The length of the turns follows the contour law P(r) of
    the project's STEP when perimeter_step is given (same column, depth and
    mandrel), else round turns (2 pi r)."""
    lines = open(fem_path, encoding="utf-8", errors="replace").read().splitlines()

    def section(name):
        i = next(k for k, l in enumerate(lines) if l.strip().startswith(f"[{name}]"))
        return i, int(lines[i].split("=")[1])

    depth = float(next(l for l in lines if l.strip().startswith("[Depth]")).split("=")[1])
    blocks = [re.search(r'"(.*)"', l).group(1) for l in lines if "<BlockName>" in l]
    circuits = [re.search(r'"(.*)"', l).group(1) for l in lines if "<CircuitName>" in l]
    i, n = section("NumPoints")
    P = np.array([[float(v) for v in lines[i + 1 + j].split()[:2]] for j in range(n)])
    i, n = section("NumSegments")
    seg = [tuple(int(v) for v in lines[i + 1 + j].split()[:2]) for j in range(n)]
    i, n = section("NumBlockLabels")
    labels = [lines[i + 1 + j].split() for j in range(n)]
    V = np.array([(P[a][0], min(P[a][1], P[b][1]), max(P[a][1], P[b][1]))
                  for a, b in seg if abs(P[a][0] - P[b][0]) < 1e-9])
    H = np.array([(P[a][1], min(P[a][0], P[b][0]), max(P[a][0], P[b][0]))
                  for a, b in seg if abs(P[a][1] - P[b][1]) < 1e-9])

    def ray(px, py):
        """Nearest straight segments left, right, below and above a point."""
        v = V[(V[:, 1] <= py) & (V[:, 2] >= py)]
        h = H[(H[:, 1] <= px) & (H[:, 2] >= px)]
        return (v[v[:, 0] < px, 0].max(), v[v[:, 0] > px, 0].min(),
                h[h[:, 0] < py, 0].max(), h[h[:, 0] > py, 0].min())

    def kind(lab):
        bt = int(lab[2])
        return blocks[bt - 1] if 1 <= bt <= len(blocks) else ""

    core_hits = [ray(float(l[0]), float(l[1])) for l in labels if kind(l) == "core"]
    if not core_hits:
        raise ValueError(f"{fem_path}: no block labelled 'core'")
    X0, X1 = min(h[0] for h in core_hits), max(h[1] for h in core_hits)
    Y0, Y1 = min(h[2] for h in core_hits), max(h[3] for h in core_hits)
    long_v = sorted({round(x, 6) for x, a, b in V if X0 + 1e-6 < x < X1 - 1e-6 and b - a > 0.25 * (Y1 - Y0)})
    wx0, wx1 = long_v[0], long_v[-1]
    long_h = sorted({round(y, 6) for y, a, b in H if Y0 + 1e-6 < y < Y1 - 1e-6
                     and wx0 < 0.5 * (a + b) < wx1 and b - a > 0.25 * (wx1 - wx0)})
    wy0, wy1 = long_h[0], long_h[-1]
    gaps = []
    for c, (xa, xb) in enumerate(((X0, wx0), (wx1, X1))):
        ys = sorted({round(y, 6) for y, a, b in H if a >= xa - 1e-6 and b <= xb + 1e-6
                     and wy0 + 1e-6 < y < wy1 - 1e-6})
        for y0, y1 in zip(ys[0::2], ys[1::2]):
            gaps.append({"col": c, "t": y1 - y0, "x0": xa, "x1": xb, "y0": y0, "y1": y1})
    axes = [0.5 * (X0 + wx0), 0.5 * (wx1 + X1)]
    faces = {}
    for l in labels:
        inc = int(l[4]) if len(l) > 4 else 0
        if kind(l) != "copper" or inc <= 0 or inc > len(circuits):
            continue
        xl, xr, yb, yt = ray(float(l[0]), float(l[1]))
        faces.setdefault(circuits[inc - 1], []).append((xl, xr, yb, yt))
    fits = {}
    if perimeter_step:
        g = geometry_from_step(perimeter_step)
        for c in (0, 1):
            f = _perimeter_fit([r for r in g["rings"] if r["col"] == c])
            if f:
                fits[c] = f
    rings = []
    for name, fs in faces.items():
        xm = np.mean([0.5 * (f[0] + f[1]) for f in fs])
        col = 0 if xm < 0.5 * (wx0 + wx1) else 1
        a = axes[col]
        right = [f for f in fs if 0.5 * (f[0] + f[1]) > a]
        if not right:
            continue
        xl, xr, yb, yt = right[0]
        rc = 0.5 * (xl + xr) - a
        fit = fits.get(col) or fits.get(0)
        Pk = (fit[0] + fit[1] * rc) if fit else 2 * math.pi * rc
        rings.append({"name": name, "winding": "p" if name.startswith("ringp") else "s", "col": col,
                      "r0": xl - a, "r1": xr - a, "y0": yb, "y1": yt, "rc": rc, "P": Pk})
    rings.sort(key=lambda r: (r["winding"] != "p", natural_key(r["name"])))
    return {"source": fem_path, "depth": depth, "x0": X0, "x1": X1, "y0": Y0, "y1": Y1,
            "wx0": wx0, "wx1": wx1, "wy0": wy0, "wy1": wy1, "axes": axes, "gaps": gaps, "rings": rings}


# ----------------------------------------------------------------------
# Network
# ----------------------------------------------------------------------
def _perimeter_fit(rings):
    """P(r) = a + b r from the contour lengths of the turns of one column
    (slope 2 pi when they all sit at one radius)."""
    pts = [(r["rc"], r["P"]) for r in rings if r.get("P")]
    if not pts:
        return None
    rs = np.array([p[0] for p in pts])
    Ps = np.array([p[1] for p in pts])
    if np.ptp(rs) < 1e-6:
        b = 2 * math.pi
        return float(Ps.mean() - b * rs.mean()), b
    b, a = np.polyfit(rs, Ps, 1)
    return float(a), float(b)


# ----------------------------------------------------------------------
# 3D reluctance network
# ----------------------------------------------------------------------
def _grid_axis(keys, fine_zones, h_fine, h_mid, roi, lim, growth=1.3):
    """Grid lines: every key coordinate, intervals cut to h_fine inside the
    fine zones, h_mid elsewhere in roi, growing geometrically out to lim."""
    pts = set(float(k) for k in keys if lim[0] <= k <= lim[1])
    pts |= {roi[0], roi[1], lim[0], lim[1]}
    s, x = h_mid, roi[1]
    while x + s < lim[1]:
        x += s
        pts.add(x)
        s *= growth
    s, x = h_mid, roi[0]
    while x - s > lim[0]:
        x -= s
        pts.add(x)
        s *= growth
    pts = sorted(pts)
    out = [pts[0]]
    for a, b in zip(pts[:-1], pts[1:]):
        if b - a < 1e-9:
            continue
        m = 0.5 * (a + b)
        if roi[0] <= m <= roi[1]:
            h = h_fine if any(z0 - 1e-9 <= m <= z1 + 1e-9 for z0, z1 in fine_zones) else h_mid
            n = max(1, int(math.ceil((b - a) / h - 1e-9)))
        else:
            n = 1
        out.extend(a + (b - a) * (i + 1) / n for i in range(n))
    return np.array(out)


def _thickness_3d(geo, CX, CY, core):
    """Length (mm) along the turns of every cell of the cut:
      * iron and air gaps: the core depth (their real section);
      * air of the window (under the yokes): the length of the turn contour
        that runs inside the core depth -- the core depth for rectangular
        turns, the arc 2 r asin(depth / 2r) for round ones;
      * air outside the window (the outer side, in front of and behind the
        core, open above and below): the rest of the contour at that distance
        from the column axis, P(r) - window part, which grows like 2 pi r.
    The column of a cell is the nearest one; an unwound column gets the
    contour of a rectangle offset from its faces."""
    cd = geo["depth"]
    X0, X1, wx0, wx1 = geo["x0"], geo["x1"], geo["wx0"], geo["wx1"]
    wy0, wy1 = geo["wy0"], geo["wy1"]
    widths = [wx0 - X0, X1 - wx1]
    funcs = []
    for c in (0, 1):
        mine = [r for r in geo["rings"] if r["col"] == c]
        fit = _perimeter_fit(mine) if mine else None
        if fit is not None:
            a, b = fit
            rm = float(np.mean([r["rc"] for r in mine]))
            circular = abs(a) < 0.03 * (a + b * rm)
            P = (lambda r, a=a, b=b: a + b * r)
        else:
            circular = False
            P = (lambda r, w=widths[c]: 2 * (w + cd) + 2 * math.pi * np.maximum(r - w / 2, 0.0))
        if circular:
            win = (lambda r: 2 * r * np.arcsin(np.minimum(1.0, cd / np.maximum(2 * r, 1e-9))))
        else:
            win = (lambda r: np.full_like(r, cd))
        funcs.append((P, win))
    axes = geo["axes"]
    mid = 0.5 * (wx0 + wx1)
    t = np.empty_like(CX)
    for c in (0, 1):
        sel = (CX < mid) if c == 0 else (CX >= mid)
        r = np.maximum(np.abs(CX - axes[c]), widths[c] / 2)
        P, win = funcs[c]
        in_window = (CX > wx0) & (CX < wx1) & (CY > wy0) & (CY < wy1)
        w_len = win(r)
        t_out = np.maximum(P(r) - w_len, cd)
        t[sel] = np.where(in_window[sel], w_len[sel], t_out[sel])
    t[core] = cd
    for g in geo["gaps"]:
        t[(CX > g["x0"]) & (CX < g["x1"]) & (CY > g["y0"]) & (CY < g["y1"])] = cd
    return t


def network_3d(geo, opts):
    """The 3D reluctance network (see the module docstring); the outer
    boundary is far away (psi = 0). Returns the (N, N) matrix in H, the flux
    of each column per unit current of each turn, and the grid size."""
    import scipy.sparse as sp
    import scipy.sparse.linalg as spl
    mm = 1e-3
    rings = geo["rings"]
    axes = geo["axes"]
    X0, X1, Y0, Y1 = geo["x0"], geo["x1"], geo["y0"], geo["y1"]
    wx0, wx1, wy0, wy1 = geo["wx0"], geo["wx1"], geo["wy0"], geo["wy1"]
    mu_core = 1.0 + opts["stacking"] * (opts["mu_r"] - 1.0)
    # Conductor faces: (ring index, sign, x0, x1, y0, y1); +1 on the left face.
    faces = []
    for k, r in enumerate(rings):
        a = axes[r["col"]]
        faces.append((k, +1.0, a - r["r1"], a - r["r0"], r["y0"], r["y1"]))
        faces.append((k, -1.0, a + r["r0"], a + r["r1"], r["y0"], r["y1"]))
    fx = [x for f in faces for x in f[2:4]]
    fy = [y for f in faces for y in f[4:6]]
    S = max(X1 - X0, Y1 - Y0)
    roi_x = (min([X0] + fx) - 0.05 * S, max([X1] + fx) + 0.05 * S)
    roi_y = (min([Y0] + fy) - 0.05 * S, max([Y1] + fy) + 0.05 * S)
    m = opts.get("margin", 1.5) * S
    t_min = min(min(r["r1"] - r["r0"] for r in rings), min(r["y1"] - r["y0"] for r in rings))
    h_fine = max(t_min / opts.get("cells_per_conductor", 3), 0.2)
    h_mid = S / opts.get("cells_core", 60)
    gx = [g[k] for g in geo["gaps"] for k in ("x0", "x1")]
    gy = [g[k] for g in geo["gaps"] for k in ("y0", "y1")]
    xz = [(min(f[2] for f in faces if f[2] < axes[c]), max(f[3] for f in faces if f[3] < axes[c]))
          for c in (0, 1) if any(f[2] < axes[c] and rings[f[0]]["col"] == c for f in faces)]
    xz += [(min(f[2] for f in faces if f[2] > axes[c] and rings[f[0]]["col"] == c),
            max(f[3] for f in faces if f[2] > axes[c] and rings[f[0]]["col"] == c))
           for c in (0, 1) if any(f[2] > axes[c] and rings[f[0]]["col"] == c for f in faces)]
    xs = _grid_axis([X0, X1, wx0, wx1] + fx + gx, xz, h_fine, h_mid, roi_x, (roi_x[0] - m, roi_x[1] + m))
    ys = _grid_axis([Y0, Y1, wy0, wy1] + fy + gy, [(min(fy), max(fy))], h_fine, h_mid, roi_y,
                    (roi_y[0] - m, roi_y[1] + m))
    nx, ny = len(xs), len(ys)
    hx, hy = np.diff(xs) * mm, np.diff(ys) * mm
    cx, cy = 0.5 * (xs[1:] + xs[:-1]), 0.5 * (ys[1:] + ys[:-1])
    CX, CY = np.meshgrid(cx, cy, indexing="ij")            # cells (nx-1, ny-1)
    core = (CX > X0) & (CX < X1) & (CY > Y0) & (CY < Y1) & \
        ~((CX > wx0) & (CX < wx1) & (CY > wy0) & (CY < wy1))
    for g in geo["gaps"]:
        core &= ~((CX > g["x0"]) & (CX < g["x1"]) & (CY > g["y0"]) & (CY < g["y1"]))
    nu = np.where(core, 1.0 / (MU0 * mu_core), 1.0 / MU0)
    thick = _thickness_3d(geo, CX, CY, core) * mm
    # Flux-function form: psi (Wb) is the flux crossing between two points, a
    # cell of length t along the turns has the permeance mu t h / w, i.e. the
    # coefficient nu / t, and each turn's current counts once (Ampere). The
    # flux linked by a turn is psi(left face) - psi(right face).
    nu = nu / thick
    # Node-to-node permeances (5-point finite volumes, cell-wise nu).
    HY = np.zeros((nx - 1, ny + 1))
    HY[:, 1:-1] = nu * hy[None, :]
    cxe = (HY[:, :-1] + HY[:, 1:]) / (2 * hx[:, None])       # x-edges (nx-1, ny)
    HX = np.zeros((nx + 1, ny - 1))
    HX[1:-1, :] = nu * hx[:, None]
    cye = (HX[:-1, :] + HX[1:, :]) / (2 * hy[None, :])       # y-edges (nx, ny-1)
    idx = np.arange(nx * ny).reshape(nx, ny)
    rows, cols, vals = [], [], []
    for (a, b, c) in ((idx[:-1, :], idx[1:, :], cxe), (idx[:, :-1], idx[:, 1:], cye)):
        a, b, c = a.ravel(), b.ravel(), c.ravel()
        rows += [a, b, a, b]
        cols += [a, b, b, a]
        vals += [c, c, -c, -c]
    K = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                      shape=(nx * ny, nx * ny))
    inner = np.zeros((nx, ny), bool)
    inner[1:-1, 1:-1] = True
    free = idx[inner]
    Kf = K[free][:, free].tocsc()
    # Sources: unit current of each ring, spread over its two faces' cells.
    area = hx[:, None] * hy[None, :]
    n = len(rings)
    W = np.zeros(((nx - 1) * (ny - 1), n))                 # cell weights: J * area
    Wl = np.zeros(((nx - 1) * (ny - 1), n))                # averaging weights of the faces
    for k, sgn, x0, x1, y0, y1 in faces:
        cell = (CX > x0) & (CX < x1) & (CY > y0) & (CY < y1)
        A_face = area[cell].sum()
        if A_face <= 0:
            raise ValueError(f"{rings[k]['name']}: no grid cell inside a face")
        W[cell.ravel(), k] += sgn * area[cell] / A_face
        Wl[cell.ravel(), k] += sgn * area[cell] / A_face
    # Cell -> node distribution (each cell gives a quarter to its 4 corners).
    ci = np.arange((nx - 1) * (ny - 1)).reshape(nx - 1, ny - 1)
    P = sp.csr_matrix((np.full(4 * ci.size, 0.25),
                       (np.concatenate([idx[:-1, :-1].ravel(), idx[1:, :-1].ravel(),
                                        idx[:-1, 1:].ravel(), idx[1:, 1:].ravel()]),
                        np.tile(ci.ravel(), 4))), shape=(nx * ny, ci.size))
    rhs = (P @ W)[free]
    lu = spl.splu(Kf)
    A = np.zeros((nx * ny, n))
    A[free] = lu.solve(rhs)
    A_cell = P.T @ A                                       # mean of the 4 corners, (cells, n)
    Lp = Wl.T @ A_cell                                     # flux linkage per unit current
    Lp = 0.5 * (Lp + Lp.T)
    # Flux of each column (mid window height) per unit current of each turn.
    j = int(np.argmin(np.abs(ys - 0.5 * (wy0 + wy1))))
    col_flux = []
    for xa, xb in ((X0, wx0), (wx1, X1)):
        ia, ib = int(np.argmin(np.abs(xs - xa))), int(np.argmin(np.abs(xs - xb)))
        col_flux.append(A[idx[ia, j]] - A[idx[ib, j]])
    return Lp, np.array(col_flux), {"grid": [nx, ny], "h_fine_mm": h_fine, "h_mid_mm": h_mid,
                                    "column_flux_per_A_H": np.array(col_flux)[:, 0].tolist()}


def winding_summary(L, rings):
    """Lp, Ls, M (all turns of a winding in series; turns on column 2 are
    taken connected so that their ampere-turns add to column 1's)."""
    sign = np.array([1.0 if r["col"] == 0 else -1.0 for r in rings])
    p = np.array([r["winding"] == "p" for r in rings])
    s = ~p
    Ls_ = sign[:, None] * L * sign[None, :]
    Lp, Ls, M = Ls_[np.ix_(p, p)].sum(), Ls_[np.ix_(s, s)].sum(), Ls_[np.ix_(p, s)].sum()
    Np, Ns = int(p.sum()), int(s.sum())
    k = M / math.sqrt(Lp * Ls) if Lp > 0 and Ls > 0 else float("nan")
    return {"Np": Np, "Ns": Ns, "Lp_H": Lp, "Ls_H": Ls, "M_H": M, "k": k,
            "L_leak_p_H": Lp * (1 - k * k) if Np else float("nan"),
            "L_leak_ref_p_H": Lp - M * Np / Ns if Ns else float("nan")}


def config_mu_r():
    import config
    import importlib
    importlib.reload(config)
    return float(config.MATERIALS["Core"]["ngsolve"]["mu_r"])


def compute(step, opts=None, fem=None):
    """The 3D network on the geometry of the STEP, or of a FEMM model file
    (fem; the STEP then only gives the contour law of the turns)."""
    o = dict(DEFAULTS, **(opts or {}))
    if o["mu_r"] is None:
        o["mu_r"] = config_mu_r()
    if fem:
        geo = geometry_from_fem(fem, step if step and os.path.isfile(step) else None)
    else:
        geo = geometry_from_step(step)
    if not geo["rings"]:
        raise ValueError("no turn found in the geometry")
    out = {"settings": o, "step": geo["source"], "source": "fem" if fem else "step",
           "names": [r["name"] for r in geo["rings"]],
           "rings": geo["rings"], "geometry": {k: v for k, v in geo.items() if k != "rings"}}
    L, col_flux, info = network_3d(geo, o)
    out["net3d"] = {"L_H": L.tolist(), "summary": winding_summary(L, geo["rings"]), "info": info}
    return out


MODELS = {"net3d": "3D reluctance network (lumped circuit)"}


def save_mat(path, L_H, names, key_khz=1):
    from scipy.io import savemat
    savemat(path, {f"f_{key_khz:g}kHz": np.asarray(L_H) * 1e9, "frequencies_hz": np.array([[key_khz * 1e3]]),
                   "ring_names": np.array(names, dtype=object)})


def main():
    import project_paths as pp
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--step", default=None)
    ap.add_argument("--fem", default=None, help="take the geometry from this FEMM model file (.fem) instead "
                                                "of the STEP (the STEP then gives the length of the turns)")
    ap.add_argument("--out", default=None, help=f"result JSON (default <matrices>/lumped/{RESULT_NAME})")
    ap.add_argument("--mat", default=None, help="also write the matrix in the induc.mat layout here")
    ap.add_argument("--mu-r", type=float, default=None)
    ap.add_argument("--stacking", type=float, default=DEFAULTS["stacking"])
    ap.add_argument("--cells-per-conductor", type=float, default=DEFAULTS["cells_per_conductor"])
    ap.add_argument("--cells-core", type=float, default=DEFAULTS["cells_core"])
    a = ap.parse_args()
    step = a.step or pp.geometry_file("transformer_model_closed.step")
    if a.fem:
        if not os.path.isfile(a.fem):
            sys.exit(f"{a.fem} not found.")
    elif not os.path.isfile(step):
        sys.exit(f"{step} not found -- build the geometry first.")
    opts = {"mu_r": a.mu_r, "stacking": a.stacking,
            "cells_per_conductor": a.cells_per_conductor, "cells_core": a.cells_core}
    res = compute(step, opts, fem=a.fem)
    out = a.out or os.path.join(pp.matrix_dir(), "lumped", RESULT_NAME)
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(res, f, default=float)
    for model in MODELS:
        s = res[model]["summary"]
        print(f"[{model}] Lp = {s['Lp_H'] * 1e3:.4g} mH, Ls = {s['Ls_H'] * 1e3:.4g} mH, "
              f"M = {s['M_H'] * 1e3:.4g} mH, k = {s['k']:.6f}, leakage Lp(1-k2) = {s['L_leak_p_H'] * 1e6:.4g} uH")
    if a.mat:
        save_mat(a.mat, res["net3d"]["L_H"], res["names"])
        print("saved", a.mat)
    print("saved", out)


if __name__ == "__main__":
    main()
