"""
FEMM 2D CURRENT FLOW solve on the same cut, voltages and materials as
sim_electrostatic.py, with optional conductive SHIELD layers.

Same model as the electrostatic tab
-----------------------------------
Everything that sim_electrostatic.py decides is reused from it, not
re-derived here: the cut plane (cut_plane_z), the solid -> kind/material
lookup (kind_of / material_key_for, i.e. config.MATERIALS' own patterns),
the eps_r of every dielectric, dropping air-equivalent regions (entrefer),
the per-turn insulation split for circular conductors, the voltage sources
(the HF Model screen's per-ring snapshot with its per-winding shifts, or one
uniform voltage per winding) and the core potential. Windings and core are
fixed-voltage FEMM conductors with unmeshed interiors, exactly as there.

What is different
-----------------
* FEMM problem type 3 (current flow) instead of electrostatics.
* Every region's conductivity is SIGMA_OTHER (0 S/m by default) and the
  solve runs at FREQUENCY (0 Hz by default).
* Optional shield layers, one set per winding, each with its own
  thickness, conductivity and relative permittivity.
* Optional TOP view (--view top): the same 3D model cut by the plane
  y = const through the windings, perpendicular to the column, so the
  turns appear as concentric loops around the column cross-section --
  rectangles (rectangular geometry, sharp or rounded corners) or circles
  (round turns). Same materials, voltages (only the turns in the cut are
  used), floating options and shields (concentric loops there, voltage at
  point contacts); see build_model() and add_shields_top().

The shield layers
-----------------
The geometry is taken as it is: nothing is moved or resized. On each side
of the core column the cut shows a primary stack, the primary-secondary
insulation slab and a secondary stack. For each such side:

  primary shield    -- a layer on the primary-side face INSIDE the
                       primary-secondary insulation, plus a layer of the
                       same thickness on the INNER side of the primary
                       (towards the core column);
  secondary shield  -- a layer on the secondary-side face INSIDE the
                       primary-secondary insulation, plus a layer of the
                       same thickness on the OUTER side of the secondary.

The two layers inside the gap take the place of that much insulation (the
slab keeps its outline; its middle part stays insulation). The inner /
outer layer sits at the same clearance from its winding as the gap's face
does on the other side, and all layers span the slab's full height. A layer
overlapping a conductor, a turn's insulation, the core or another layer is
reported as an error.

Each layer can have a voltage imposed on its TOP edge (a fixed-voltage FEMM
conductor on that edge, so its current is reported too); the same layer on
both sides of the column is one conductor, i.e. one voltage. Without a
voltage the layer floats.

Physics note
------------
At 0 Hz FEMM's current-flow equation is div(sigma grad V) = 0. With sigma = 0
everywhere but the shields, the potential of every insulating region -- and
of a shield touching no electrode -- is not determined, so FEMM reports
"Couldn't solve the problem". Give either a frequency > 0 (displacement
current then couples every region through its permittivity) or a small
SIGMA_OTHER.

Requires: Windows + FEMM (C:\\femm42) + `pip install pyfemm`.
"""

# Cap OpenBLAS threads BEFORE numpy/netgen load (see sim_electrostatic.py).
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "8")

import collections
import math
import re
import shutil
import sys

import numpy as np
import femm
from netgen.occ import OCCGeometry, WorkPlane, Axes, Axis, Pnt, Z, X

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(PROJECT_DIR)
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import config  # noqa: E402
import project_paths as pp  # noqa: E402
import sim_electrostatic as es  # noqa: E402

STEP_FILE = es.STEP_FILE

# Current flow models are ".fec", their solutions ".anc".
WORK_DIR = os.path.join(os.environ.get("LOCALAPPDATA", "C:\\"), "femm_current_flow")
WORK_FEC = os.path.join(WORK_DIR, "current_flow.fec").replace("\\", "/")
OUTPUT_FEC = os.path.join(pp.output_dir(pp.femm_dir()), "current_flow.fec")

ELECTRODES = es.ELECTRODES  # kind -> FEMM group (primary 1, secondary 2, core 3)
SHIELD_GROUPS = {"primary": 10, "secondary": 11}
GAP_NAME = "primary_secondary_insulation"


def is_gap(name):
    """primary_secondary_insulation, or primary_secondary_insulation1, 2...
    (the gap insulator of another column) -- all the same material."""
    return re.fullmatch(GAP_NAME + r"\d*", name or "") is not None


def gap_suffix(name):
    """'' for primary_secondary_insulation, '1' for ..._insulation1: keeps
    each column's shield layers (and circuits) apart."""
    return name[len(GAP_NAME):] if is_gap(name) else ""

# A shield may not overlap these.
PROTECTED_KINDS = {"primary", "secondary", "core", "shield"}
PROTECTED_MATERIALS = {"pinsulator", "sinsulator", "p_layer insulator", "s_layer insulator"}

# co_showdensityplot types for current flow: 0 |V|, 3 |J|, 6 |E|.
PLOT_TYPES = {"V": 0, "J": 3, "E": 6}

AREA_TOL = 1e-6  # mm^2 -- overlaps smaller than this are numerical noise


# ----------------------------------------------------------------------
# 3D model -> planar regions (keeping each region's OCC face)
# ----------------------------------------------------------------------
def _workplane(z):
    """Workplane whose local (x, y) are the global (x, y) at height z."""
    return WorkPlane(Axes(Pnt(0, 0, z), Z, X))


# Full circles already emitted in the current cut. A ring's outline and the
# hole of the insulation around it are the SAME circle coming from two
# different solids; snapping both to one (cx, cy, r) and sampling at fixed
# global angles gives them identical vertices, so FEMM gets one segment
# chain instead of two nearly coincident ones.
_CIRCLES = []


def _snap_circle(cx, cy, r, tol=1e-5):
    for c in _CIRCLES:
        if abs(c[0] - cx) < tol and abs(c[1] - cy) < tol and abs(c[2] - r) < tol:
            return c
    _CIRCLES.append((cx, cy, r))
    return _CIRCLES[-1]


def circle_points(cx, cy, r, n):
    """n points of a circle at the global angles 2*pi*k/n (snapped, see above)."""
    cx, cy, r = _snap_circle(cx, cy, r)
    a = 2.0 * np.pi * np.arange(n) / n
    return np.column_stack([cx + r * np.cos(a), cy + r * np.sin(a)])


def _full_circle(edge):
    """(cx, cy, r) when the edge is a full circle in the cut plane, else None."""
    p0, p1 = edge.start, edge.end
    if math.hypot(p1[0] - p0[0], p1[1] - p0[1]) > 1e-9:
        return None
    t0, t1 = edge.parameter_interval
    pts = np.array([(v[0], v[1]) for v in (edge.Value(t0 + (t1 - t0) * k / 8.0) for k in range(8))])
    c = pts.mean(axis=0)
    d = np.linalg.norm(pts - c, axis=1)
    if d.mean() <= 1e-9 or np.ptp(d) > 1e-6 * max(d.mean(), 1.0):
        return None
    return float(c[0]), float(c[1]), float(d.mean())


def _chain_wire(wire, points_per_edge=24, tol=1e-6, circle_n=None):
    """A wire's edges walked into one closed (x, y) ring, chaining each edge
    onto the nearest free endpoint -- works whatever order the edges come
    in (faces produced by a boolean do not keep walking order).
    circle_n: a wire that is one full circle is sampled with that many
    points at fixed global angles (top view); None keeps the default."""
    edges = list(wire.edges)
    if circle_n and len(edges) == 1:
        circ = _full_circle(edges[0])
        if circ:
            return circle_points(*circ, circle_n)
    pieces = [np.asarray(es._edge_points(e, points_per_edge)) for e in edges]
    pieces = [p for p in pieces if len(p)]
    if not pieces:
        return np.zeros((0, 2))
    poly = [tuple(p) for p in pieces.pop(0)]
    while pieces:
        end = np.asarray(poly[-1])
        best, best_d, rev = 0, math.inf, False
        for i, p in enumerate(pieces):
            d0, d1 = np.linalg.norm(p[0] - end), np.linalg.norm(p[-1] - end)
            if d0 < best_d:
                best, best_d, rev = i, d0, False
            if d1 < best_d:
                best, best_d, rev = i, d1, True
        p = pieces.pop(best)
        poly.extend(tuple(q) for q in (p[::-1] if rev else p))
    out = []
    for p in poly:
        if not out or math.dist(out[-1], p) > tol:
            out.append(p)
    if len(out) > 1 and math.dist(out[0], out[-1]) <= tol:
        out.pop()
    return np.array(out)


def _region(name, kind, material, eps_r, face, points_per_edge=24, circle_n=None):
    polys = [_chain_wire(w, points_per_edge, circle_n=circle_n) for w in face.wires]
    polys = [p for p in polys if len(p) >= 3]
    if not polys:
        return None
    polys.sort(key=es._poly_area, reverse=True)
    return {"name": name, "kind": kind, "material": material, "eps_r": eps_r,
            "outer": polys[0], "holes": polys[1:], "face": face}


def cut_regions(step_path=STEP_FILE, z=None, points_per_edge=24, top_y=None, circle_n=360):
    """sim_electrostatic.cut_regions(), keeping each region's OCC face so
    the shield layers can be checked against it.

    top_y: None = the usual FRONT view (plane z = const). A number = TOP
    view: the plane y = top_y, perpendicular to the column axis. Every
    solid is then rotated -90 deg about x, (x, y, z) -> (x, z, -y), so that
    plane becomes z' = -top_y and the rest of the pipeline (which works in
    a z = const plane) is unchanged; the 2D coordinates are (x, z). The
    turns are full circles there, sampled with circle_n points each."""
    shape = OCCGeometry(step_path).shape
    bb = shape.bounding_box
    if top_y is None:
        z = es.cut_plane_z() if z is None else z
        cx, cy = (bb[0][0] + bb[1][0]) / 2.0, (bb[0][1] + bb[1][1]) / 2.0
        width = (bb[1][0] - bb[0][0]) * 1.5
        height = (bb[1][1] - bb[0][1]) * 1.5
        circle_n = None
        place = lambda s: s  # noqa: E731
    else:
        _CIRCLES.clear()
        z = -float(top_y)
        cx, cy = (bb[0][0] + bb[1][0]) / 2.0, (bb[0][2] + bb[1][2]) / 2.0
        width = (bb[1][0] - bb[0][0]) * 1.5
        height = (bb[1][2] - bb[0][2]) * 1.5
        rot = Axis(Pnt(0, 0, 0), X)
        place = lambda s: s.Rotate(rot, -90)  # noqa: E731
    cutter = WorkPlane(Axes(Pnt(cx, cy, z), Z, X)).RectangleC(width, height).Face()

    regions = []
    for solid in shape.solids:
        name = solid.name
        if name is None:
            continue
        key = es.material_key_for(name)
        for face in (place(solid) * cutter).faces:
            r = _region(name, es.kind_of(name), key, es.eps_r_of(key), face,
                        points_per_edge, circle_n)
            if r:
                regions.append(r)
    return regions


def top_cut_y(step_path=STEP_FILE, cut_y=None):
    """The y of the top-view plane. Default: the centre of the windings'
    height, moved to the nearest y that goes through BOTH a primary and a
    secondary turn (the exact centre often falls between turns, or on the
    core's air gap), in the middle of where those two turns overlap. A y
    given explicitly is kept. Either way it is nudged off any face of the
    3D model, where the cut would be ambiguous. Returns (y, cut ring names)."""
    shape = OCCGeometry(step_path).shape
    named = [(s.name, s.bounding_box) for s in shape.solids if s.name]
    rings = {k: [(n, b[0][1], b[1][1]) for n, b in named if es.kind_of(n) == k]
             for k in ("primary", "secondary")}
    if not rings["primary"] or not rings["secondary"]:
        raise ValueError("no primary/secondary rings in the STEP file")
    if cut_y is None:
        lo = min(r[1] for k in rings for r in rings[k])
        hi = max(r[2] for k in rings for r in rings[k])
        centre = (lo + hi) / 2.0
        best = None
        for _, p0, p1 in rings["primary"]:
            for _, s0, s1 in rings["secondary"]:
                a, b = max(p0, s0), min(p1, s1)
                if b - a > 1e-3 and (best is None or abs((a + b) / 2 - centre) < abs(best - centre)):
                    best = (a + b) / 2.0
        y = centre if best is None else best
        print(f"Top view: windings span y = {lo:.3f} .. {hi:.3f} mm, centre {centre:.3f} mm"
              + ("" if best is None else f" -> cut at y = {y:.3f} mm (middle of the nearest "
                                         "primary/secondary turn overlap)"))
    else:
        y = float(cut_y)
        print(f"Top view: cut at y = {y:.3f} mm (given)")
    faces = sorted({v for _, b in named for v in (b[0][1], b[1][1])})
    if any(abs(y - f) < 1e-4 for f in faces):
        y += 0.01
        print(f"  y sat on a face of the model -> moved to {y:.3f} mm")
    cut = sorted(n for k in rings for n, a, b in rings[k] if a < y < b)
    print(f"  turns in the cut: {', '.join(cut) if cut else 'none'}")
    return y, cut


# ----------------------------------------------------------------------
# Shield layers
# ----------------------------------------------------------------------
def _bbox(poly):
    return (float(poly[:, 0].min()), float(poly[:, 1].min()),
            float(poly[:, 0].max()), float(poly[:, 1].max()))


def _overlap(a, b):
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def _area(shape):
    """Area of a boolean result, summed over its faces (.mass of a COMPOUND
    of faces is 0 in netgen.occ)."""
    return sum(abs(f.mass) for f in shape.faces)


def _rect_face(rect, z):
    x0, y0, x1, y1 = rect
    return _workplane(z).MoveTo(x0, y0).Rectangle(x1 - x0, y1 - y0).Face()


def _fmt_rect(r):
    return f"x[{r[0]:.3f}, {r[2]:.3f}] y[{r[1]:.3f}, {r[3]:.3f}]"


def _is_rectangle(region):
    if region["holes"]:
        return False
    x0, y0, x1, y1 = _bbox(region["outer"])
    box_area = (x1 - x0) * (y1 - y0)
    return abs(es._poly_area(region["outer"]) - box_area) <= 1e-6 * box_area + 1e-9


def winding_stacks(regions, kind):
    """Bounding box of each stack of that winding's conductors in the cut --
    one per side of the core column. Grouped along x only: every turn of a
    layer has the same x-extent however it is pitched along y, and the
    layers of one winding are only a layer insulation apart."""
    prefix = "p" if kind == "primary" else "s"
    join = (float(getattr(config, f"{prefix}_layer_insulation", 0.0))
            + 2.0 * float(getattr(config, f"{prefix}_cond_insul_thickness", 0.0)) + 1e-3)
    stacks = []
    for b in sorted(_bbox(r["outer"]) for r in regions if r["kind"] == kind):
        if stacks and b[0] - stacks[-1][2] <= join:
            o = stacks[-1]
            stacks[-1] = (min(b[0], o[0]), min(b[1], o[1]), max(b[2], o[2]), max(b[3], o[3]))
        else:
            stacks.append(b)
    return stacks


def shield_layout(slab, p_stack, s_stack, t_p, t_s, dist=None):
    """Rectangles of the shield layers on one side of the core column:
    {"primary": [gap layer, inner layer], "secondary": [gap layer, outer layer]}.
    t_p / t_s = 0 means that winding has no shield.

    dist: {"primary": {"gap": d, "inner": d}, "secondary": {"gap": d,
    "outer": d}} -- distance (mm) from the winding's copper to that layer.
    None (or missing) = the default: the clearance between the winding and
    the insulation's face, i.e. the gap layer right on the insulation's face
    and the inner/outer layer mirrored at the same distance on the other
    side. A gap layer must stay inside the insulation (distance >= that
    clearance, and the two gap layers may not overlap).

    Each layer is as tall as ITS winding stack (same y-extent as the turns),
    not as the primary-secondary insulation; a gap layer is additionally
    clipped to the insulation's height so it never leaves it. What stays
    insulation in the gap is the slab minus the gap layers (see add_shields)."""
    sx0, sy0, sx1, sy1 = slab
    dist = dist or {}
    py0, py1 = p_stack[1], p_stack[3]
    qy0, qy1 = s_stack[1], s_stack[3]
    gpy0, gpy1 = max(py0, sy0), min(py1, sy1)   # gap layers stay inside the slab
    gqy0, gqy1 = max(qy0, sy0), min(qy1, sy1)
    lower = p_stack[2] <= sx0      # primary at lower x than the slab
    cp = sx0 - p_stack[2] if lower else p_stack[0] - sx1
    cs = s_stack[0] - sx1 if lower else sx0 - s_stack[2]

    def d(kind, where, default):
        v = (dist.get(kind) or {}).get(where)
        v = default if v is None else float(v)
        if v < 0:
            raise ValueError(f"{kind} shield, {where} layer: distance must be >= 0 (got {v:g} mm).")
        return v

    out = {"primary": [], "secondary": []}
    if t_p:
        dg, ds = d("primary", "gap", cp), d("primary", "inner", cp)
        if lower:   # gap layer towards +x from the primary, inner layer towards -x
            out["primary"] = [(p_stack[2] + dg, gpy0, p_stack[2] + dg + t_p, gpy1),
                              (p_stack[0] - ds - t_p, py0, p_stack[0] - ds, py1)]
        else:
            out["primary"] = [(p_stack[0] - dg - t_p, gpy0, p_stack[0] - dg, gpy1),
                              (p_stack[2] + ds, py0, p_stack[2] + ds + t_p, py1)]
    if t_s:
        dg, ds = d("secondary", "gap", cs), d("secondary", "outer", cs)
        if lower:   # gap layer towards -x from the secondary, outer layer towards +x
            out["secondary"] = [(s_stack[0] - dg - t_s, gqy0, s_stack[0] - dg, gqy1),
                                (s_stack[2] + ds, qy0, s_stack[2] + ds + t_s, qy1)]
        else:
            out["secondary"] = [(s_stack[2] + dg, gqy0, s_stack[2] + dg + t_s, gqy1),
                                (s_stack[0] - ds - t_s, qy0, s_stack[0] - ds, qy1)]

    tol = 1e-9
    gaps = []
    for kind, clear in (("primary", cp), ("secondary", cs)):
        if out[kind]:
            g = out[kind][0]
            if g[0] < sx0 - tol or g[2] > sx1 + tol:
                raise ValueError(
                    f"{kind} shield, gap layer at {g[0]:.3f} .. {g[2]:.3f} leaves the "
                    f"{sx1 - sx0:.3f} mm primary-secondary insulation ({sx0:.3f} .. {sx1:.3f}): "
                    f"its distance to the {kind} must be between {clear:.3f} mm (insulation face) "
                    f"and {clear + (sx1 - sx0) - (t_p if kind == 'primary' else t_s):.3f} mm.")
            gaps.append((kind, g))
    if len(gaps) == 2 and gaps[0][1][0] < gaps[1][1][2] - tol and gaps[1][1][0] < gaps[0][1][2] - tol:
        raise ValueError("the primary and secondary gap layers overlap inside the "
                         "primary-secondary insulation -- reduce a thickness or move one.")
    return out


def _gap_to(rect, stack):
    """Distance along x (front) / r (top) between a layer and a winding stack."""
    return max(rect[0] - stack[2], stack[0] - rect[2])


def _distances(shields):
    """{"primary": {"gap": d, "inner": d}, ...} from each spec's optional
    "distances" (None = default clearance, see shield_layout())."""
    return {k: dict(spec.get("distances") or {}) for k, spec in shields.items()}


def add_shields(regions, shields, z, points_per_edge=24):
    """shields: {"primary"|"secondary": {"thickness", "sigma", "eps_r",
    "voltages": {"gap"|"inner"|"outer": volts or None}}} -- a voltage is
    imposed on that layer's TOP edge; None leaves the layer floating.
    Returns (regions with the shield layers added and the primary-secondary
    insulation reduced to what is left between them, list of the layers)."""
    for kind, spec in shields.items():
        if spec["thickness"] <= 0:
            raise ValueError(f"{kind} shield: thickness must be > 0 (got {spec['thickness']:g} mm).")
        if spec["sigma"] < 0 or spec["eps_r"] <= 0:
            raise ValueError(f"{kind} shield: need conductivity >= 0 and permittivity > 0.")
    t = {k: shields[k]["thickness"] if k in shields else 0.0 for k in ("primary", "secondary")}

    slabs = [r for r in regions if is_gap(r["name"])]
    if not slabs:
        raise ValueError("no primary-secondary insulation in the cut (prim_secondary_gap = 0?) "
                         "-- the shield layers are placed relative to it.")
    p_stacks, s_stacks = winding_stacks(regions, "primary"), winding_stacks(regions, "secondary")
    regions = [r for r in regions if not is_gap(r["name"])]

    layers, new_slabs = [], []
    for side, slab in enumerate(sorted(slabs, key=lambda r: _bbox(r["outer"])[0])):
        if not _is_rectangle(slab):
            raise ValueError(f"the primary-secondary insulation at {_fmt_rect(_bbox(slab['outer']))} "
                             "is not a plain rectangle in the cut -- shield layers need a straight gap.")
        sb = _bbox(slab["outer"])
        cx = (sb[0] + sb[2]) / 2.0
        p_stack = min(p_stacks, key=lambda b: abs((b[0] + b[2]) / 2.0 - cx))
        s_stack = min(s_stacks, key=lambda b: abs((b[0] + b[2]) / 2.0 - cx))
        lay = shield_layout(sb, p_stack, s_stack, t["primary"], t["secondary"],
                            _distances(shields))

        # Insulation left in the gap = slab minus the gap layers (shorter than
        # the slab, so it keeps the slab's full height around them).
        ins_face = _rect_face(sb, z)
        for kind in ("primary", "secondary"):
            if lay[kind]:
                ins_face = ins_face - _rect_face(lay[kind][0], z)
        suffix = gap_suffix(slab["name"])
        for k, f in enumerate(ins_face.faces):
            ins = _region(slab["name"] if k == 0 else f"{slab['name']}_{k}", slab["kind"],
                          slab["material"], slab["eps_r"], f, points_per_edge)
            if ins:
                new_slabs.append(ins)
                print(f"  insulation left in the gap: {_fmt_rect(_bbox(ins['outer']))} mm "
                      f"({len(ins['outer'])} vertices, area {_area(f):.2f} mm^2)")
        for kind in ("primary", "secondary"):
            spec = shields.get(kind)
            for where, rect in zip(("gap", "inner" if kind == "primary" else "outer"), lay[kind]):
                name = f"shield_{kind}_{where}{side}"
                r = _region(name, "shield", f"shield_{kind}", spec["eps_r"],
                            _rect_face(rect, z), points_per_edge)
                volts = (spec.get("voltages") or {}).get(where)
                r.update({"winding": kind, "sigma": spec["sigma"], "thickness": spec["thickness"],
                          "where": where, "voltage": volts,
                          # One conductor per layer, shared by both sides of the
                          # column: in 3D it is the same layer. Another column's
                          # layer (in primary_secondary_insulation1) is another foil.
                          "conductor": f"shield_{kind}_{where}{suffix}"})
                layers.append(r)
                own = p_stack if kind == "primary" else s_stack
                print(f"  {name:<26} {_fmt_rect(rect)} mm  {_gap_to(rect, own):.3f} mm from the "
                      f"{kind}, t = {spec['thickness']:g} mm, "
                      f"sigma = {spec['sigma']:g} S/m, eps_r = {spec['eps_r']:g}, top edge "
                      + ("floating" if volts is None else f"at {volts:g} V"))

    # Layers in the gap replace insulation, the inner/outer ones sit in air:
    # neither may touch the winding, its insulation, the core or each other.
    others = regions + new_slabs
    for i, layer in enumerate(layers):
        lb = _bbox(layer["outer"])
        hits = [r["name"] for r in others + layers[:i]
                if (r["kind"] in PROTECTED_KINDS or r["material"] in PROTECTED_MATERIALS)
                and _overlap(lb, _bbox(r["outer"])) and _area(layer["face"] * r["face"]) > AREA_TOL]
        if hits:
            raise ValueError(
                f"{layer['name']} {_fmt_rect(lb)} overlaps {sorted(set(hits))[:8]} -- "
                "change its distance to the winding or make it thinner.")
    return others + layers, layers


class LoopFamily:
    """The concentric loops of the top view, all parallel offsets of ONE
    reference loop around the column: a rectangle with sharp corners
    (rectangular geometry, config radius = 0), a rectangle with rounded
    corners, or a circle (round turns). A loop is identified by u, its
    half-width along x; offsetting by d adds d to both half-widths and to
    the corner radius (sharp corners stay sharp, i.e. a mitred offset, the
    way the geometry builds its own successive layers)."""

    def __init__(self, ref, n):
        x0, y0, x1, y1 = _bbox(ref)
        self.cx, self.cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
        self.a0, self.b0 = (x1 - x0) / 2.0, (y1 - y0) / 2.0
        self.n, self.known = n, {}
        # Corner radius: the one that puts EVERY vertex of the reference
        # loop on the same family loop (its vertices lie exactly on the true
        # corner arcs). Candidates: sharp (0), circle (min half-width), and a
        # golden-section minimum in between; the area-based estimate alone
        # is off by the arcs' chord sag and breaks the exact reuse below.
        m = min(self.a0, self.b0)
        ref = np.asarray(ref, float)

        def spread(rc):
            self.rc0 = rc
            return float(np.ptp(self.u_of(ref)))

        lo, hi = 1e-9, m
        g = (math.sqrt(5.0) - 1.0) / 2.0
        x1, x2 = hi - g * (hi - lo), lo + g * (hi - lo)
        f1, f2 = spread(x1), spread(x2)
        for _ in range(80):
            if f1 < f2:
                hi, x2, f2 = x2, x1, f1
                x1 = hi - g * (hi - lo)
                f1 = spread(x1)
            else:
                lo, x1, f1 = x1, x2, f2
                x2 = lo + g * (hi - lo)
                f2 = spread(x2)
        cands = [(spread(0.0), 0.0), (spread(m), m), (min(f1, f2), x1 if f1 < f2 else x2)]
        rc = min(cands)[1]
        if rc < 1e-6 * m:
            rc = 0.0
        elif m - rc < 1e-6 * m:
            rc = m
        self.rc0 = rc
        self.shape = ("rectangle" if rc == 0 else
                      "circle" if abs(self.a0 - self.b0) < 1e-6 and rc == m else "rounded rectangle")

    @property
    def centre(self):
        return np.array([self.cx, self.cy])

    def u_of(self, pts):
        """u of the family loop through each point (exact on family loops)."""
        q = np.abs(np.asarray(pts, float) - [self.cx, self.cy])
        if self.rc0 == 0:
            return np.maximum(q[:, 0] - self.a0, q[:, 1] - self.b0) + self.a0
        rc = self.rc0
        qx, qy = q[:, 0] - (self.a0 - rc), q[:, 1] - (self.b0 - rc)
        out = np.hypot(np.maximum(qx, 0.0), np.maximum(qy, 0.0))
        return out + np.minimum(np.maximum(qx, qy), 0.0) - rc + self.a0

    def register(self, poly):
        """An existing loop of the cut: reused point for point by loop(u) at
        the same u, so a layer touching it shares its segments exactly."""
        u = self.u_of(poly)
        if np.ptp(u) < 1e-6:
            self.known.setdefault(round(float(u.mean()), 6), poly)

    def loop(self, u):
        key = round(float(u), 6)
        if key in self.known:
            return self.known[key]
        d = u - self.a0
        a, b = self.a0 + d, self.b0 + d
        rc = 0.0 if self.rc0 == 0 else min(max(self.rc0 + d, 0.0), a, b)
        cx, cy = self.cx, self.cy
        if rc <= 1e-9:
            pts = np.array([(cx + a, cy + b), (cx - a, cy + b), (cx - a, cy - b), (cx + a, cy - b)])
        elif abs(rc - a) < 1e-9 and abs(rc - b) < 1e-9:
            pts = circle_points(cx, cy, rc, self.n)
        else:
            m = max(self.n // 4, 2)
            raw = []
            for q, (sx, sy) in enumerate(((1, 1), (-1, 1), (-1, -1), (1, -1))):
                ccx, ccy = cx + sx * (a - rc), cy + sy * (b - rc)
                for k in range(m + 1):
                    th = math.pi / 2.0 * (q + k / m)
                    raw.append((ccx + rc * math.cos(th), ccy + rc * math.sin(th)))
            pts = [raw[0]]
            for p in raw[1:]:
                if math.dist(p, pts[-1]) > 1e-9:
                    pts.append(p)
            if math.dist(pts[0], pts[-1]) <= 1e-9:
                pts.pop()
            pts = np.array(pts)
        self.known[key] = pts
        return pts

    def u_range(self, region):
        """[min, max] u of a region's material (min 0 when it contains the centre)."""
        from matplotlib.path import Path
        u = self.u_of(np.vstack([region["outer"]] + list(region["holes"])))
        lo = float(u.min())
        if Path(region["outer"]).contains_point(self.centre) and not any(
                Path(h).contains_point(self.centre) for h in region["holes"]):
            lo = 0.0
        return lo, float(u.max())


def top_centres(regions, tol=1.0):
    """Column centres in the top view -- one per wound column: the centre of
    each turn's outline (every turn goes round its column), grouped."""
    centres = []
    for r in regions:
        if r["kind"] in ("primary", "secondary"):
            b = _bbox(r["outer"])
            c = np.array([(b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0])
            if not any(np.linalg.norm(c - q) < tol for q in centres):
                centres.append(c)
    return centres


def top_centre(regions):
    """First column's centre (see top_centres())."""
    return top_centres(regions)[0]


def _ray_hit(poly, c, theta):
    """Where the ray from c at angle theta (rad) crosses a closed loop around
    c: (point, edge index i of edge poly[i]->poly[i+1], existing vertex index
    or None)."""
    d = np.array([math.cos(theta), math.sin(theta)])
    best = None
    for i in range(len(poly)):
        p, q = poly[i], poly[(i + 1) % len(poly)]
        e = q - p
        den = d[0] * (-e[1]) - d[1] * (-e[0])
        if abs(den) < 1e-15:
            continue
        w = p - c
        t = (w[0] * (-e[1]) - w[1] * (-e[0])) / den
        s_ = (d[0] * w[1] - d[1] * w[0]) / den
        if t > 0 and -1e-12 <= s_ <= 1 + 1e-12 and (best is None or t < best[0]):
            best = (t, i, s_)
    if best is None:
        raise ValueError("contact ray does not cross the layer -- is it around the column?")
    t, i, s_ = best
    pt = c + t * d
    if s_ <= 1e-9:
        return poly[i], i, i
    if s_ >= 1 - 1e-9:
        return poly[(i + 1) % len(poly)], i, (i + 1) % len(poly)
    return pt, i, None


def _with_contact(poly, c, theta):
    """(poly with a vertex at the contact angle, that vertex)."""
    pt, i, vtx = _ray_hit(poly, c, theta)
    if vtx is not None:
        return poly, tuple(map(float, poly[vtx]))
    return np.insert(np.asarray(poly, float), i + 1, pt, axis=0), (float(pt[0]), float(pt[1]))


def enclosed_air_points(regions, c, angle_deg=37.0, step=0.005):
    """Top view: the turns and their insulation are closed rings, so the air
    between the core and the first ring, and in every gap between rings, is
    cut off from the outside air and needs its own block label (FEMM rejects
    a region without one). Walks a ray out from the column centre c and
    returns the middle of every air stretch that has material on BOTH sides
    -- each is one enclosed ring of air. The air beyond the last ring is the
    outside air, labelled separately."""
    from matplotlib.path import Path
    r_max = max(float(np.linalg.norm(r["outer"] - c, axis=1).max()) for r in regions
                if r["kind"] != "core")
    d = np.array([math.cos(math.radians(angle_deg)), math.sin(math.radians(angle_deg))])
    t = np.arange(0.0, r_max + 1.0, step)
    pts = c + t[:, None] * d
    covered = np.zeros(len(t), bool)
    for r in regions:
        inside = Path(r["outer"]).contains_points(pts)
        for h in r["holes"]:
            inside &= ~Path(h).contains_points(pts)
        covered |= inside
    out, k = [], 0
    while k < len(t):
        if covered[k]:
            k += 1
            continue
        j = k
        while j < len(t) and not covered[j]:
            j += 1
        if j < len(t):   # rings further out close it off (centre side: core or nothing)
            mid = c + 0.5 * (t[k] + t[j - 1]) * d
            out.append((float(mid[0]), float(mid[1]), float(t[k]), float(t[j - 1])))
        k = j
    return out


def _loop_ring(name, kind, material, eps_r, fam, u0, u1):
    return {"name": name, "kind": kind, "material": material, "eps_r": eps_r,
            "outer": fam.loop(u1), "holes": [fam.loop(u0)] if u0 > 1e-9 else []}


def add_shields_top(regions, shields, circle_n=360, contacts=1, contact_angle=90.0):
    """add_shields() for the TOP view: there the primary-secondary
    insulation is a loop around the column (rectangle, rounded rectangle or
    circle -- see LoopFamily), so every layer is a concentric loop with the
    same layout shield_layout() gives in the front view, along u (the
    loops' half-width): gap layers inside the insulation, inner layer at
    the primary's clearance inside it, outer layer at the secondary's
    clearance outside it, or at the distances given.

    A layer with a voltage gets `contacts` point contacts evenly spaced
    around it from `contact_angle` (deg at the column centre, from +x
    towards +z): a vertex is put on its inner and outer edge at each
    angle, listed in layer["contact_points"]. contacts = 0: the whole layer
    is held at the voltage (build_model)."""
    for kind, spec in shields.items():
        if spec["thickness"] <= 0:
            raise ValueError(f"{kind} shield: thickness must be > 0 (got {spec['thickness']:g} mm).")
        if spec["sigma"] < 0 or spec["eps_r"] <= 0:
            raise ValueError(f"{kind} shield: need conductivity >= 0 and permittivity > 0.")
    t = {k: shields[k]["thickness"] if k in shields else 0.0 for k in ("primary", "secondary")}

    slabs = [r for r in regions if is_gap(r["name"])]
    if not slabs or any(len(sl["holes"]) != 1 for sl in slabs):
        raise ValueError("top view: expected each primary-secondary insulation as ONE loop "
                         f"around its column, found {len(slabs)} piece(s).")
    fams = [LoopFamily(sl["holes"][0], circle_n) for sl in slabs]

    # Every region belongs to the column it goes round / sits by (columns
    # found from the turns); each gap insulator then takes its column's.
    rest = [r for r in regions if not is_gap(r["name"])]
    centres = top_centres(rest)

    def column_of(c):
        return int(np.argmin([np.linalg.norm(np.asarray(c) - q) for q in centres]))

    by_column = collections.defaultdict(list)
    for r in rest:
        by_column[column_of(np.mean(r["outer"], axis=0))].append(r)
    groups = {gi: by_column[column_of(f.centre)] for gi, f in enumerate(fams)}

    layers, ins_all = [], []
    for gi, (slab, fam) in enumerate(zip(slabs, fams)):
        mine = groups[gi]
        suffix = gap_suffix(slab["name"])
        for r in mine + [slab]:
            for poly in [r["outer"]] + list(r["holes"]):
                fam.register(poly)
        u_in, u_out = fam.u_range(slab)
        if np.ptp(fam.u_of(slab["outer"])) > 1e-3:
            raise ValueError(f"top view: {slab['name']}'s outer edge is not parallel to its inner "
                             "edge -- shield layers need concentric loops.")
        print(f"  {slab['name']}: {fam.shape}s around ({fam.cx:.3f}, {fam.cy:.3f}); "
              "u = half-width along x")

        stacks = {}
        for kind in ("primary", "secondary"):
            rr = [fam.u_range(r) for r in mine if r["kind"] == kind]
            if not rr:
                raise ValueError(f"top view: no {kind} turn around {slab['name']} in the cut.")
            stacks[kind] = (min(a for a, _ in rr), 0.0, max(b for _, b in rr), 1.0)
        lay = shield_layout((u_in, 0.0, u_out, 1.0), stacks["primary"], stacks["secondary"],
                            t["primary"], t["secondary"], _distances(shields))
        pieces = [(u_in, u_out)]
        for kind in ("primary", "secondary"):
            if lay[kind]:
                g0, g1 = lay[kind][0][0], lay[kind][0][2]
                pieces = [q for a, b in pieces for q in ((a, min(b, g0)), (max(a, g1), b))]
        pieces = [(a, b) for a, b in pieces if b - a > 1e-6]
        ins_rings = [_loop_ring(slab["name"] if k == 0 else f"{slab['name']}_{k}", slab["kind"],
                                slab["material"], slab["eps_r"], fam, a, b)
                     for k, (a, b) in enumerate(pieces)]
        ins_all += ins_rings

        mine_layers = []
        for kind in ("primary", "secondary"):
            spec = shields.get(kind)
            for where, rect in zip(("gap", "inner" if kind == "primary" else "outer"), lay[kind]):
                name = f"shield_{kind}_{where}{suffix}"
                r = _loop_ring(name, "shield", f"shield_{kind}", spec["eps_r"], fam, rect[0], rect[2])
                volts = (spec.get("voltages") or {}).get(where)
                r.update({"winding": kind, "sigma": spec["sigma"], "thickness": spec["thickness"],
                          "where": where, "voltage": volts, "conductor": name,
                          "radii": (rect[0], rect[2]), "contact_points": [], "family": fam,
                          "contact_angle": contact_angle,
                          "contacts": contacts if volts is not None else 0})
                if volts is not None and contacts > 0:
                    for m in range(contacts):
                        th = math.radians(contact_angle) + 2.0 * math.pi * m / contacts
                        r["outer"], p_out = _with_contact(r["outer"], fam.centre, th)
                        hole, p_in = _with_contact(r["holes"][0], fam.centre, th)
                        r["holes"] = [hole]
                        r["contact_points"] += [p_out, p_in]
                mine_layers.append(r)
                print(f"  {name:<26} loop u = {rect[0]:.3f} .. {rect[2]:.3f} mm  "
                      f"{_gap_to(rect, stacks[kind]):.3f} mm from the {kind}, "
                      f"t = {spec['thickness']:g} mm, sigma = {spec['sigma']:g} S/m, "
                      f"eps_r = {spec['eps_r']:g}, "
                      + ("floating" if volts is None else f"at {volts:g} V"))
        print("  insulation left in the gap: " + ", ".join(
            f"loop u = {a:.3f} .. {b:.3f} mm" for a, b in pieces))

        for i, layer in enumerate(mine_layers):
            u0, u1 = layer["radii"]
            hits = []
            for r in mine + ins_rings + mine_layers[:i]:
                if not (r["kind"] in PROTECTED_KINDS or r["material"] in PROTECTED_MATERIALS):
                    continue
                a, b = r["radii"] if "radii" in r else fam.u_range(r)
                if u0 < b - 1e-6 and a + 1e-6 < u1:
                    hits.append(r["name"])
            if hits:
                raise ValueError(f"{layer['name']} (u = {u0:.3f} .. {u1:.3f} mm) overlaps "
                                 f"{sorted(set(hits))[:8]} -- change its distance to the winding "
                                 "or make it thinner.")
        layers += mine_layers
    others = rest + ins_all
    return others + layers, layers


# ----------------------------------------------------------------------
# Segments
# ----------------------------------------------------------------------
def split_polygon_edges(polys, tol=1e-5):
    """Each polygon's edges, split wherever ANY polygon has a vertex lying
    on them, so an edge shared only partly by two regions becomes the same
    segment(s) in both and is drawn once (no overlapping collinear segments
    for FEMM). Returns one list of ((x0, y0), (x1, y1)) per polygon."""
    V = np.unique(np.round(np.vstack(polys), 9), axis=0)
    out = []
    for poly in polys:
        segs = []
        for i in range(len(poly)):
            a, b = poly[i], poly[(i + 1) % len(poly)]
            ab = b - a
            L = float(np.hypot(*ab))
            if L <= tol:
                continue
            rel = V - a
            t = (rel @ ab) / (L * L)
            perp = np.abs(rel[:, 0] * ab[1] - rel[:, 1] * ab[0]) / L
            on = (perp < tol) & (t * L > tol) & ((1 - t) * L > tol)
            pts = [a] + [a + s * ab for s in np.sort(t[on])] + [b]
            for p0, p1 in zip(pts[:-1], pts[1:]):
                if math.dist(p0, p1) > tol:
                    segs.append((tuple(p0), tuple(p1)))
        out.append(segs)
    return out


def _seg_key(p0, p1):
    a = (round(p0[0], 6), round(p0[1], 6))
    b = (round(p1[0], 6), round(p1[1], 6))
    return (a, b) if a <= b else (b, a)


# ----------------------------------------------------------------------
# FEMM model
# ----------------------------------------------------------------------
def build_model(v_primary, v_secondary, v_core=0.0, step_path=STEP_FILE,
                frequency=0.0, sigma_other=0.0, shields=None,
                depth_mm=None, hidden=False, abc_shells=7, abc_margin=2.0,
                points_per_edge=24, ring_voltages=None, floating=(), float_mode="turn",
                view="front", cut_y=None, circle_n=360, contacts=1, contact_angle=90.0):
    """Same voltage arguments as sim_electrostatic.build_model(). shields:
    see add_shields(); None or {} for none.

    floating: windings ("primary" / "secondary") NOT connected to any
    potential -- their voltages (uniform or per ring) are ignored and each
    becomes a FEMM conductor with zero imposed net current, i.e. a floating
    equipotential whose potential the solve finds. float_mode "turn": every
    ring floats on its own; "winding": all rings of that winding are one
    conductor (one common floating potential).

    view "front": the usual cut, plane z = cut_plane_z(), depth col_depth.
    view "top": plane y = cut_y (None = top_cut_y()'s default, through the
    middle of the windings), 2D coordinates (x, z), depth 1 mm unless
    given -- i.e. results per mm of winding height.

    Top view, shield layer with a voltage: contacts = number of contact
    points where the voltage is imposed, evenly spaced around the ring from
    contact_angle (deg, measured at the column centre from +x towards +z);
    each contact is the layer's inner and outer edge nodes at that angle
    (a point contact across the layer). contacts = 0: the whole layer is
    held at the voltage instead."""
    contacts = int(contacts)
    if contacts < 0:
        raise ValueError(f"contacts must be >= 0, got {contacts}")
    floating = set(floating or ())
    if float_mode not in ("turn", "winding"):
        raise ValueError(f"float_mode must be 'turn' or 'winding', got {float_mode!r}")
    if view not in ("front", "top"):
        raise ValueError(f"view must be 'front' or 'top', got {view!r}")
    top = view == "top"
    if top:
        y, _ = top_cut_y(step_path, cut_y)
        z = -y
        regions = es.drop_air_equivalent(
            cut_regions(step_path, points_per_edge=points_per_edge, top_y=y, circle_n=circle_n))
        plane = f"top view, plane y = {y:.3f} mm, coordinates (x, z)"
        if depth_mm is None:
            depth_mm = 1.0
    else:
        z = es.cut_plane_z()
        regions = es.drop_air_equivalent(cut_regions(step_path, z, points_per_edge))
        plane = f"front view, plane z = {z:g} mm"
        if depth_mm is None:
            depth_mm = config.col_depth
    by_kind = collections.Counter(r["kind"] for r in regions)
    print(f"Cut: {plane} -> {len(regions)} region(s) "
          f"from {len({r['name'] for r in regions})} named solid(s); depth {depth_mm:g} mm")
    print("  " + ", ".join(f"{k} {v}" for k, v in sorted(by_kind.items())))
    if not by_kind["primary"] or not by_kind["secondary"]:
        raise ValueError(
            f"No primary/secondary regions in the cut ({plane}) of "
            f"{os.path.basename(step_path)} -- "
            + ("choose a y that goes through a turn of each winding." if top
               else "wrong plane or wrong STEP file."))

    layers = []
    if shields:
        print("Shield layers:")
        if top:
            regions, layers = add_shields_top(regions, shields, circle_n, contacts, contact_angle)
        else:
            regions, layers = add_shields(regions, shields, z, points_per_edge)
    regions = es.split_insulation_regions(regions)

    mats = sorted({(r["material"], r["eps_r"]) for r in regions
                   if r["kind"] not in ELECTRODES and r["kind"] != "shield"})
    print("  materials: " + ", ".join(f"{m} (eps_r={e:g})" for m, e in mats)
          + f" -- all sigma = {sigma_other:g} S/m")

    femm.openfemm(1 if hidden else 0)
    femm.newdocument(3)  # 3 = current flow
    femm.ci_probdef(es.UNITS, es.PROBTYPE, frequency, es.PRECISION, depth_mm, es.MINANGLE)
    print(f"Current flow at f = {frequency:g} Hz")

    polys = [p for r in regions for p in [r["outer"]] + r["holes"]]
    split = split_polygon_edges(polys)
    region_segs, k = [], 0
    for r in regions:
        n = 1 + len(r["holes"])
        region_segs.append([s for segs in split[k:k + n] for s in segs])
        k += n

    drawn = set()
    for segs in region_segs:
        for p0, p1 in segs:
            key = _seg_key(p0, p1)
            if key in drawn:
                continue
            drawn.add(key)
            femm.ci_drawline(float(p0[0]), float(p0[1]), float(p1[0]), float(p1[1]))
    print(f"Drew {len(drawn)} unique segment(s)")

    # ci_addmaterial(name, sigma_x, sigma_y, eps_x, eps_y, losstan_x, losstan_y)
    for material, eps in mats:
        femm.ci_addmaterial(material, sigma_other, sigma_other, eps, eps, 0, 0)
    if not any(m == "air" for m, _ in mats):
        air = es.eps_r_of("air")
        femm.ci_addmaterial("air", sigma_other, sigma_other, air, air, 0, 0)
    for material, (sigma, eps) in {l["material"]: (l["sigma"], l["eps_r"]) for l in layers}.items():
        femm.ci_addmaterial(material, sigma, sigma, eps, eps, 0, 0)

    # Fixed-voltage conductors, exactly as the electrostatic model, for the
    # windings that are not floating.
    rings_present = sorted({r["name"] for r in regions if r["kind"] in ("primary", "secondary")})
    ring_kind = {r["name"]: r["kind"] for r in regions if r["kind"] in ("primary", "secondary")}
    conductor_names = []
    if ring_voltages:
        fixed = [n for n in rings_present if ring_kind[n] not in floating]
        missing = [n for n in fixed if n not in ring_voltages]
        if missing:
            raise ValueError(
                f"no voltage supplied for {len(missing)} ring(s) present in the "
                f"geometry, e.g. {missing[:5]} -- rebuild the geometry from the current config.py.")
        # The top view cuts only one turn (or one per layer) of each winding,
        # so voltages for the other rings are expected there, not an error.
        extra = [] if top else [n for n in ring_voltages if n not in rings_present]
        if top:
            print("Turns in the cut: " + ", ".join(
                f"{n} = {ring_voltages[n]:.1f} V" for n in rings_present if n in ring_voltages))
        if extra:
            raise ValueError(
                f"voltages were supplied for {len(extra)} ring(s) that do NOT exist in "
                f"{os.path.basename(step_path)}, e.g. {sorted(extra)[:5]} -- config.py and "
                "the STEP file have drifted apart; rebuild the geometry first.")
        for name in fixed:
            femm.ci_addconductorprop(name, float(ring_voltages[name]), 0, 1)
        if fixed:
            volts = [ring_voltages[n] for n in fixed]
            print(f"Per-ring potentials: {len(fixed)} ring(s), "
                  f"{min(volts):.1f} .. {max(volts):.1f} V")
        conductor_names += fixed
    else:
        for kind, volts in (("primary", v_primary), ("secondary", v_secondary)):
            if kind not in floating:
                femm.ci_addconductorprop(kind, float(volts), 0, 1)
                conductor_names.append(kind)
                print(f"Uniform potential: {kind} {volts:g} V")
    # Floating windings: conductortype 0 = prescribed total current, set to 0.
    for kind in ("primary", "secondary"):
        if kind not in floating:
            continue
        names = ([n for n in rings_present if ring_kind[n] == kind]
                 if float_mode == "turn" else [kind])
        for name in names:
            femm.ci_addconductorprop(name, 0, 0, 0)
        conductor_names += names
        print(f"{kind.capitalize()} FLOATING (no imposed potential, zero net current): "
              + ("each ring on its own" if float_mode == "turn" else "whole winding as one")
              + f" -- {len(names)} conductor(s)")
    femm.ci_addconductorprop("core", v_core, 0, 1)
    conductor_names.append("core")

    def conductor_of(region):
        kind = region["kind"]
        if kind == "core":
            return "core"
        if kind in floating:
            return region["name"] if float_mode == "turn" else kind
        return region["name"] if ring_voltages else kind

    # Shield layers with an imposed voltage: a fixed-voltage conductor on
    # the layer's top edge (the rest of the layer is ordinary conducting
    # material, so the potential spreads from that edge through it).
    shield_conductors = {l["conductor"]: l["voltage"] for l in layers if l["voltage"] is not None}
    for cname, volts in shield_conductors.items():
        femm.ci_addconductorprop(cname, float(volts), 0, 1)
        where = ("top edge" if not top else "whole layer" if contacts == 0 else
                 f"{contacts} point contact(s) from {contact_angle:g} deg, every "
                 f"{360.0 / contacts:g} deg")
        print(f"Shield conductor {cname}: {where} at {volts:g} V")

    for region, segs in zip(regions, region_segs):
        kind = region["kind"]
        label = es.interior_point(region)
        region["label"] = label
        if kind in ELECTRODES:
            group = ELECTRODES[kind]
            conductor = conductor_of(region)
            for p0, p1 in segs:
                femm.ci_clearselected()
                femm.ci_selectsegment((p0[0] + p1[0]) / 2.0, (p0[1] + p1[1]) / 2.0)
                femm.ci_setsegmentprop("<None>", 0, 1, 0, group, conductor)
            femm.ci_clearselected()
            block = "<No Mesh>"
        elif kind == "shield":
            group = SHIELD_GROUPS[region["winding"]]
            block = region["material"]
            if region["voltage"] is not None and top and contacts > 0:
                # Top view, point contacts: the layer's inner and outer edge
                # vertex at each contact angle (see add_shields_top()).
                for x, y in region["contact_points"]:
                    femm.ci_clearselected()
                    femm.ci_selectnode(x, y)
                    femm.ci_setnodeprop("<None>", group, region["conductor"])
                femm.ci_clearselected()
            elif region["voltage"] is not None:
                if top:
                    # Top view, contacts = 0: the whole layer at the voltage.
                    fed = segs
                else:
                    y_top = float(region["outer"][:, 1].max())
                    fed = [(p0, p1) for p0, p1 in segs
                           if abs(p0[1] - y_top) < 1e-6 and abs(p1[1] - y_top) < 1e-6]
                if not fed:
                    raise ValueError(f"no top edge found on {region['name']}")
                for p0, p1 in fed:
                    femm.ci_clearselected()
                    femm.ci_selectsegment((p0[0] + p1[0]) / 2.0, (p0[1] + p1[1]) / 2.0)
                    femm.ci_setsegmentprop("<None>", 0, 1, 0, group, region["conductor"])
                femm.ci_clearselected()
        else:
            group = 0
            block = region["material"]
        femm.ci_addblocklabel(float(label[0]), float(label[1]))
        femm.ci_selectlabel(float(label[0]), float(label[1]))
        femm.ci_setblockprop(block, 1, 0, group)
        femm.ci_clearselected()

    air_label = es.auto_air_point(regions)
    print(f"Background air label at ({air_label[0]:.1f}, {air_label[1]:.1f})")
    femm.ci_addblocklabel(*air_label)
    femm.ci_selectlabel(*air_label)
    femm.ci_setblockprop("air", 1, 0, 0)
    femm.ci_clearselected()
    if top:
        centres = top_centres(regions)
        near = collections.defaultdict(list)
        for r in regions:
            c = np.mean(r["outer"], axis=0)
            near[int(np.argmin([np.linalg.norm(c - q) for q in centres]))].append(r)
        pockets = [p for k, c in enumerate(centres) for p in enclosed_air_points(near[k], c)]
        for x, y, r0, r1 in pockets:
            femm.ci_addblocklabel(x, y)
            femm.ci_selectlabel(x, y)
            femm.ci_setblockprop("air", 1, 0, 0)
            femm.ci_clearselected()
        print(f"Enclosed air between the loops: {len(pockets)} label(s) at r = "
              + ", ".join(f"{a:.3f}..{b:.3f}" for _, _, a, b in pockets) + " mm")

    pts = np.vstack([r["outer"] for r in regions])
    cx, cy = (pts[:, 0].min() + pts[:, 0].max()) / 2, (pts[:, 1].min() + pts[:, 1].max()) / 2
    radius = abc_margin * float(np.max(np.linalg.norm(pts - [cx, cy], axis=1)))
    print(f"Open boundary: {abc_shells} shells, R = {radius:.1f} mm about ({cx:.1f}, {cy:.1f})")
    # Not femm.ci_makeABC(): pyfemm's wrapper references an undefined name
    # (`arg` for `args`) and raises NameError. Same call, sent directly.
    femm.callfemm("ci_makeABC" + femm.doargs(abc_shells, radius, cx, cy, 0))  # 0 = Dirichlet

    os.makedirs(WORK_DIR, exist_ok=True)
    femm.ci_saveas(WORK_FEC)
    print(f"Saved model: {WORK_FEC}")
    return regions, conductor_names, layers


def _fmt(z, unit):
    """A FEMM result that may be complex: plain real when it is real."""
    z = complex(z)
    if abs(z.imag) <= 1e-9 * max(abs(z.real), 1e-300):
        return f"{z.real:.4g} {unit}"
    return f"{z.real:.4g}{z.imag:+.4g}j {unit} (|{abs(z):.4g}|)"


def solve_and_show(conductor_names, layers=(), plot="J", show_plot=True, floating=()):
    print("Analysing...")
    femm.ci_analyze(0)
    femm.ci_loadsolution()

    results = {}
    for name in conductor_names:
        try:
            V, current = femm.co_getconductorproperties(name)
            results[name] = {"V": V, "I": current}
        except Exception as exc:  # noqa: BLE001 -- FEMM raises bare errors
            print(f"  [warn] could not read conductor '{name}': {exc}")

    groups = collections.defaultdict(list)
    for name, r in results.items():
        groups[es.kind_of(name) if name not in ELECTRODES else name].append(r)
    for label in ("primary", "secondary", "core"):
        rows = groups.get(label, [])
        if not rows:
            continue
        current = sum(complex(r["I"]) for r in rows)
        volts = [complex(r["V"]).real for r in rows]
        vtxt = f"V = {volts[0]:.4g} V" if len(rows) == 1 else \
            f"{len(rows):>2} conductor(s), V = {min(volts):.4g} .. {max(volts):.4g} V"
        tag = "  (floating)" if label in floating else ""
        print(f"  {label:<10} {vtxt}   total current = {_fmt(current, 'A')}{tag}")

    for cname in sorted({l["conductor"] for l in layers if l["voltage"] is not None}):
        try:
            V, current = femm.co_getconductorproperties(cname)
            print(f"  {cname:<26} fed V = {_fmt(V, 'V')}   current = {_fmt(current, 'A')}")
        except Exception as exc:  # noqa: BLE001
            print(f"  [warn] could not read conductor '{cname}': {exc}")

    for layer in layers:
        x, y = layer["label"]
        try:
            femm.co_selectblock(x, y)
            power = complex(femm.co_blockintegral(0)).real     # real power (W)
            volume = complex(femm.co_blockintegral(5)).real    # block volume (m^3)
            femm.co_clearblock()
            v = femm.co_getv(x, y)
            layer["power_W"], layer["volume_m3"], layer["V"] = power, volume, v
            print(f"  {layer['name']:<26} V(label) = {_fmt(v, 'V')}")
        except Exception as exc:  # noqa: BLE001
            print(f"  [warn] could not evaluate {layer['name']}: {exc}")

    if show_plot:
        # Bounds 0, 0 would colour nothing: the first call picks the quantity, the
        # second (legend -1) keeps it and lets FEMM choose the bounds.
        femm.co_showdensityplot(1, 0, PLOT_TYPES.get(plot, 3), 0, 0)
        femm.co_showdensityplot(-1, 0, PLOT_TYPES.get(plot, 3), 0, 0)
        femm.co_zoomnatural()
        print(f"FEMM is showing the |{plot}| density plot -- leave the window open to inspect it.")

    try:
        os.makedirs(os.path.dirname(OUTPUT_FEC), exist_ok=True)
        for ext in (".fec", ".anc"):
            src = WORK_FEC[:-4] + ext
            if os.path.exists(src):
                shutil.copyfile(src, OUTPUT_FEC[:-4] + ext)
        print(f"Copied model/solution to {OUTPUT_FEC[:-4]}.fec/.anc")
    except OSError as exc:
        print(f"[warn] could not copy the model back: {exc}")
    return results


def print_losses(layers, depth_mm, paths=None):
    """Losses of every shield layer and their mean density in mW/cm3 (losses /
    volume of the layer; 1 mW/cm3 = 1000 W/m3). Top view (paths = layer_path_voltages()): also the losses
    per metre of winding height, and the highest local density met along the
    layer's mid-line."""
    rows = [l for l in layers if "power_W" in l]
    if not rows:
        return
    print(f"\nShield losses (depth {depth_mm:g} mm):")
    print(f"  {'layer':<26} {'losses (W)':>12} "
          + (f"{'W per m height':>15} " if paths else "")
          + f"{'volume (mm3)':>13} {'density (mW/cm3)':>17}"
          + (f" {'max density (mW/cm3)':>21}" if paths else ""))
    for l in rows:
        # W/m3 -> mW/cm3
        density = 1e-3 * l["power_W"] / l["volume_m3"] if l["volume_m3"] > 0 else float("nan")
        p = (paths or {}).get(l["name"])
        print(f"  {l['name']:<26} {l['power_W']:>12.4g} "
              + (f"{l['power_W'] / (depth_mm * 1e-3):>15.4g} " if paths else "")
              + f"{l['volume_m3'] * 1e9:>13.4g} {density:>17.4g}"
              + (f" {1e-3 * p['p'].max():>21.4g}" if p else ""))
    total = sum(l["power_W"] for l in rows)
    print(f"  {'total':<26} {total:>12.4g}" + (f" {total / (depth_mm * 1e-3):>15.4g}" if paths else ""))
    if paths:
        print("  max density: along the layer's mid-line -- next to a point contact it depends on the mesh.")


# ----------------------------------------------------------------------
# Top view: potential along each shield layer
# ----------------------------------------------------------------------
SERIES_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]


def layer_midline(layer):
    """Top view: a shield layer's MID-LINE (the loop half-way through its
    thickness) as an open list of vertices, from the point where its voltage
    is applied (the first contact angle) and counter-clockwise."""
    fam, (u0, u1) = layer["family"], layer["radii"]
    poly, start = _with_contact(fam.loop(0.5 * (u0 + u1)), fam.centre,
                                math.radians(layer.get("contact_angle", 90.0)))
    return np.roll(poly, -int(np.argmin(np.linalg.norm(poly - start, axis=1))), axis=0)


def layer_path_voltages(layers, n=360):
    """Top view, after a solve: the potential along each shield layer's
    MID-LINE (the loop half-way through its thickness), n points evenly
    spaced in length, starting at the first contact angle and going round
    counter-clockwise (from +x towards +z). Returns {layer name: {"s": mm
    from the start, "V": complex volts, "p": local loss density (W/m^3),
    "L": loop length, "contacts_s": positions of the contacts along the path,
    "voltage": imposed V or None}}."""
    out = {}
    ac = complex(femm.co_getprobleminfo()[1]).real > 0
    for layer in layers:
        fam = layer.get("family")
        if fam is None:
            continue
        c = fam.centre
        ang0 = math.radians(layer.get("contact_angle", 90.0))
        poly = layer_midline(layer)
        closed = np.vstack([poly, poly[:1]])
        seg = np.linalg.norm(np.diff(closed, axis=0), axis=1)
        cum = np.concatenate([[0.0], np.cumsum(seg)])
        L = float(cum[-1])

        def at(sv):
            i = min(int(np.searchsorted(cum, sv, side="right")) - 1, len(seg) - 1)
            t = (sv - cum[i]) / seg[i] if seg[i] > 0 else 0.0
            return closed[i] + t * (closed[i + 1] - closed[i])

        s_pts = np.linspace(0.0, L, n, endpoint=False)
        # co_getpointvalues: V, Jx, Jy, Kx, Ky, Ex, Ey, ...
        pv = [femm.co_getpointvalues(*map(float, at(sv))) for sv in s_pts]
        V = np.array([complex(q[0]) for q in pv])
        # FEMM's AC quantities are peak values, hence the 1/2 (its own block
        # integral of the losses is 1/2 sigma |E|^2 too).
        p = (0.5 if ac else 1.0) * layer["sigma"] * np.array(
            [abs(complex(q[5])) ** 2 + abs(complex(q[6])) ** 2 for q in pv])
        contacts_s = []
        for m in range(layer.get("contacts", 0)):
            th = ang0 + 2.0 * math.pi * m / layer["contacts"]
            pt, i, _ = _ray_hit(poly, c, th)
            contacts_s.append(float(cum[i] + np.linalg.norm(np.asarray(pt) - closed[i])))
        out[layer["name"]] = {"s": s_pts, "V": V, "p": p, "L": L, "contacts_s": contacts_s,
                              "voltage": layer.get("voltage")}
    return out


def flat_limits(y):
    """y-axis limits for a curve that is constant to the solver's accuracy
    (e.g. a floating layer), so its rounding noise is not blown up to full
    height; None for a real curve."""
    top = float(np.max(np.abs(y)))
    if top > 0 and float(np.ptp(y)) < 1e-6 * top:
        mid = float(np.mean(y))
        return mid - 1e-3 * top, mid + 1e-3 * top
    return None


def _femm_children():
    """Window handles of the document windows inside every open FEMM (Windows)."""
    import ctypes
    from ctypes import wintypes
    user = ctypes.windll.user32
    user.GetParent.restype = wintypes.HWND
    proc = ctypes.WINFUNCTYPE(ctypes.c_bool, wintypes.HWND, wintypes.LPARAM)

    def text(get, h):
        buf = ctypes.create_unicode_buffer(256)
        get(wintypes.HWND(h), buf, 256)
        return buf.value

    tops, kids = [], set()

    def on_top(h, _):
        if text(user.GetWindowTextW, h).startswith("femm") and \
                text(user.GetClassNameW, h).startswith("Afx"):
            tops.append(h)
        return True

    def on_child(h, _):
        if text(user.GetClassNameW, user.GetParent(wintypes.HWND(h))) == "MDIClient":
            kids.add(h)
        return True

    user.EnumWindows(proc(on_top), 0)
    for top in tops:
        user.EnumChildWindows(wintypes.HWND(top), proc(on_child), 0)
    return kids


def _name_plots(titles):
    """Tiles FEMM's windows and keeps each plot named after its shield: FEMM
    has no title for a plot ("Untitled") and restores that when the window is
    clicked, so the names are put back while this script waits."""
    import ctypes
    import threading
    import time
    from ctypes import wintypes
    user = ctypes.windll.user32
    user.GetParent.restype = wintypes.HWND

    def put():
        for h, title in titles.items():
            buf = ctypes.create_unicode_buffer(256)
            user.GetWindowTextW(wintypes.HWND(h), buf, 256)
            if buf.value != title:
                user.SetWindowTextW(wintypes.HWND(h), title)

    def keep():
        while any(user.IsWindow(wintypes.HWND(h)) for h in titles):
            put()
            time.sleep(0.5)

    WM_MDITILE = 0x0226
    user.SendMessageW(user.GetParent(wintypes.HWND(next(iter(titles)))), WM_MDITILE, 0, 0)
    put()
    threading.Thread(target=keep, daemon=True).start()


def _clipboard_holder():
    """Name of the program that has the Windows clipboard open, or ""."""
    import ctypes
    from ctypes import wintypes
    try:
        user, kernel = ctypes.windll.user32, ctypes.windll.kernel32
        user.GetOpenClipboardWindow.restype = wintypes.HWND
        kernel.OpenProcess.restype = wintypes.HANDLE
        hwnd = user.GetOpenClipboardWindow()
        if not hwnd:
            return ""
        pid = wintypes.DWORD()
        user.GetWindowThreadProcessId(wintypes.HWND(hwnd), ctypes.byref(pid))
        proc = kernel.OpenProcess(0x1000, False, pid.value)  # QUERY_LIMITED_INFORMATION
        if not proc:
            return f"process {pid.value}"
        try:
            buf, size = ctypes.create_unicode_buffer(1024), wintypes.DWORD(1024)
            ok = kernel.QueryFullProcessImageNameW(wintypes.HANDLE(proc), 0, buf, ctypes.byref(size))
            return os.path.basename(buf.value) if ok else f"process {pid.value}"
        finally:
            kernel.CloseHandle(wintypes.HANDLE(proc))
    except (AttributeError, OSError):
        return ""


def _close_femm_children(handles):
    """Closes document windows inside FEMM."""
    import ctypes
    from ctypes import wintypes
    for h in handles:
        ctypes.windll.user32.SendMessageW(wintypes.HWND(h), 0x0010, 0, 0)  # WM_CLOSE


def _make_plot(quantity, points):
    """co_makeplot in FEMM's plot window, tried again until it works.

    FEMM passes the plot to its window through the Windows CLIPBOARD. When
    another program has the clipboard open at that moment, co_makeplot raises
    "Cannot access the Clipboard" (uncaught, it ended this script and FEMM
    closed with it). A failed try may leave an empty plot window: it is closed
    before the next one. Any other error is passed on. Returns the handles of
    the new plot window(s)."""
    import time
    try:
        before = _femm_children()
    except (AttributeError, OSError):
        before = None
    tries, t0, next_report = 0, time.monotonic(), 0.0
    while True:
        tries += 1
        try:
            femm.co_makeplot(quantity, points)
            break
        except Exception as exc:  # noqa: BLE001 -- pyfemm raises bare Exceptions
            if "clipboard" not in str(exc).lower():
                raise
        if before is not None:
            _close_femm_children(_femm_children() - before)
        waited = time.monotonic() - t0
        if waited >= next_report:
            who = _clipboard_holder()
            print("  clipboard busy" + (f" (held by {who})" if who else "")
                  + f" -- trying the plot again (try {tries + 1})", flush=True)
            next_report = waited + 5.0
        time.sleep(min(0.2 * tries, 1.0))
    if tries > 1:
        print(f"  plot made after {tries} tries")
    return set() if before is None else _femm_children() - before


def femm_shield_plots(layers, paths, points=721):
    """Top view: V = f(displacement) of every shield in FEMM's own plotter,
    one plot window per layer. The contour is the layer's mid-line, from the
    point where its voltage is applied and all the way round, so FEMM's
    "Length" axis is the displacement from that point."""
    titles = {}
    print("\nFEMM plots V = f(displacement from where the voltage is applied):")
    for k, layer in enumerate(layers, 1):
        poly = layer_midline(layer)
        femm.co_clearcontour()
        for x, y in np.vstack([poly, poly[:1]]):
            femm.co_addcontour(float(x), float(y))
        for h in _make_plot(0, points):   # 0 = V
            titles[h] = f"{layer['name']}: V = f(displacement)"
        d = paths[layer["name"]]
        a = np.abs(d["V"])
        print(f"  plot {k}: {layer['name']:<26} length {d['L']:.1f} mm, |V| = {a.min():.6g} .. "
              f"{a.max():.6g} V, " + ("floating, starts at the contact angle" if d["voltage"] is None
                                      else f"{d['voltage']:g} V applied at 0 mm"))
    femm.co_clearcontour()
    if titles:
        _name_plots(titles)


def plot_path_voltages(runs, png_path, title=""):
    """runs: [(label, layer_path_voltages() result), ...] -> one panel per
    layer, one line per run; contacts marked. Saves png_path and a .csv
    next to it (the table view of the same numbers)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = []
    for _, data in runs:
        names += [n for n in data if n not in names]
    if not names:
        return None
    complex_v = any(np.abs(d["V"].imag).max() > 1e-9 * max(np.abs(d["V"]).max(), 1e-30)
                    for _, data in runs for d in data.values())
    ink, muted, grid = "#0b0b0b", "#898781", "#e1e0d9"
    fig, axes = plt.subplots(len(names), 1, figsize=(9.5, 2.9 * len(names) + 0.6), squeeze=False)
    for ax, name in zip(axes[:, 0], names):
        for k, (label, data) in enumerate(runs):
            if name not in data:
                continue
            d = data[name]
            y = np.abs(d["V"]) if complex_v else d["V"].real
            color = SERIES_COLORS[k % len(SERIES_COLORS)]
            ax.plot(np.append(d["s"], d["L"]), np.append(y, y[0]), color=color, lw=2, label=label)
            lim = flat_limits(y)
            if lim:
                ax.set_ylim(*lim)
                ax.ticklabel_format(axis="y", useOffset=False)
            if d["contacts_s"]:
                yc = np.interp(d["contacts_s"], np.append(d["s"], d["L"]), np.append(y, y[0]))
                ax.plot(d["contacts_s"], yc, "o", ms=8, color=color, mec="#fcfcfb", mew=2, zorder=3)
        ax.set_title(name + (f"  (contacts at {data[name]['voltage']:g} V)"
                             if data.get(name, {}).get("voltage") is not None else "  (floating)"),
                     loc="left", fontsize=10, color=ink)
        ax.set_xlim(0, max(runs[0][1].get(name, {"L": 1})["L"], 1e-9))
        ax.set_ylabel("|V| (V)" if complex_v else "V (V)", color=muted)
        ax.grid(True, color=grid, lw=0.8)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(muted)
        ax.tick_params(colors=muted)
        if len(runs) > 1:
            ax.legend(frameon=False, fontsize=9, labelcolor=ink)
    axes[-1, 0].set_xlabel("displacement along the shield from where its voltage is applied, "
                           "counter-clockwise (mm)", color=muted)
    if title:
        fig.suptitle(title, x=0.01, ha="left", fontsize=11, color=ink)
    fig.tight_layout()
    os.makedirs(os.path.dirname(png_path), exist_ok=True)
    fig.savefig(png_path, dpi=130, facecolor="#fcfcfb")
    plt.close(fig)

    csv_path = os.path.splitext(png_path)[0] + ".csv"
    with open(csv_path, "w", encoding="utf-8") as f:
        f.write("run,layer,s_mm,V_real,V_imag,V_abs,is_contact\n")
        for label, data in runs:
            for name, d in data.items():
                for sv, v in zip(d["s"], d["V"]):
                    f.write(f"{label},{name},{sv:.6g},{v.real:.6g},{v.imag:.6g},{abs(v):.6g},0\n")
                for sv in d["contacts_s"]:
                    f.write(f"{label},{name},{sv:.6g},,,,1\n")
    print(f"Voltage-along-layer graph: {png_path}\n  data: {csv_path}")
    return png_path


def _open_file(path):
    try:
        os.startfile(path)  # Windows: default image viewer, does not block
    except (AttributeError, OSError):
        pass


PATH_PNG = os.path.join(pp.output_dir(pp.femm_dir()), "shield_voltage_along_layers.png")


def run_contact_comparison(counts, v_primary=1000.0, v_secondary=0.0, v_core=0.0, hidden=False,
                           open_plot=True, path_points=360, **build_kwargs):
    """Top view: one solve per contact count in `counts` (e.g. [1, 4]), the
    potential along every shield layer sampled after each, all overlaid in
    one graph (PATH_PNG). FEMM is closed after each solve."""
    build_kwargs = dict(build_kwargs, view="top")
    depth_mm = build_kwargs.get("depth_mm") or 1.0
    runs = []
    for n in counts:
        print(f"\n######## {n} contact(s) per layer")
        regions, conductor_names, layers = build_model(v_primary, v_secondary, v_core, hidden=hidden,
                                                       contacts=n, **build_kwargs)
        es.confirm_before_solve(f"{len(regions)} region(s), {n} contact(s) per fed layer")
        solve_and_show(conductor_names, layers, show_plot=False,
                       floating=build_kwargs.get("floating", ()))
        data = layer_path_voltages(layers, path_points)
        print_losses(layers, depth_mm, data)
        for name, d in data.items():
            a = np.abs(d["V"])
            print(f"  {name:<26} |V| along the layer: {a.min():.4g} .. {a.max():.4g} V")
        runs.append((f"{n} contact{'s' if n != 1 else ''}" if n else "whole layer", data))
        femm.closefemm()
    png = plot_path_voltages(runs, PATH_PNG, "Potential along the shield layers, top view")
    if png and open_plot:
        _open_file(png)
    return runs


def run(v_primary=1000.0, v_secondary=0.0, v_core=0.0, plot="J", show_plot=True,
        keep_open=True, hidden=False, wait=None, shield_plots=True, **build_kwargs):
    """Same open/wait behaviour as sim_electrostatic.run(). shield_plots: in
    the top view, plot V = f(displacement) of every shield layer in FEMM
    (needs FEMM's window: not with hidden or show_plot=False)."""
    if wait is None:
        wait = keep_open
    regions, conductor_names, layers = build_model(v_primary, v_secondary, v_core,
                                                   hidden=hidden, **build_kwargs)
    es.confirm_before_solve(f"{len(regions)} region(s), {len(conductor_names)} conductor(s), "
                            f"{len(layers)} shield layer(s)")
    results = solve_and_show(conductor_names, layers, plot=plot, show_plot=show_plot,
                             floating=build_kwargs.get("floating", ()))
    top = build_kwargs.get("view") == "top"
    depth_mm = build_kwargs.get("depth_mm") or (1.0 if top else config.col_depth)
    if top and layers:
        paths = layer_path_voltages(layers)
        print_losses(layers, depth_mm, paths)
        if shield_plots and show_plot and not hidden:
            femm_shield_plots(layers, paths)
    elif layers:
        print_losses(layers, depth_mm)

    if not keep_open:
        femm.closefemm()
        return results
    if wait and not hidden:
        try:
            input("\nFEMM is open -- press Enter here to close it and end this script... ")
        except (EOFError, KeyboardInterrupt):
            print("(no interactive console; leaving FEMM to close with this process)")
        femm.closefemm()
    return results


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="FEMM 2D current flow solve cut from the 3D STEP model")
    ap.add_argument("--vp", type=float, default=None, help="primary winding potential (V)")
    ap.add_argument("--vs", type=float, default=None, help="secondary winding potential (V)")
    ap.add_argument("--vcore", type=float, default=0.0, help="core potential (V, grounded core by default)")
    ap.add_argument("--from-hf", action="store_true",
                    help="give EVERY ring its own potential, from the HF Model tab's voltage snapshot")
    ap.add_argument("--shift-primary", type=float, default=0.0,
                    help="offset (V) added to every PRIMARY ring's voltage (--from-hf or --linear)")
    ap.add_argument("--shift-secondary", type=float, default=0.0,
                    help="offset (V) added to every SECONDARY ring's voltage (--from-hf or --linear)")
    ap.add_argument("--linear", action="store_true",
                    help="divide --vp / --vs evenly over each winding's turns (V/N per turn)")
    ap.add_argument("--start-primary", choices=("first", "last"), default="first",
                    help="--linear: primary ring the division starts from (it gets V/N, "
                         "the other end gets V)")
    ap.add_argument("--start-secondary", choices=("first", "last"), default="first",
                    help="--linear: same for the secondary")
    ap.add_argument("--freq", type=float, default=0.0, help="analysis frequency (Hz), 0 = DC")
    ap.add_argument("--sigma-other", type=float, default=0.0,
                    help="conductivity (S/m) of every region except the shields")
    ap.add_argument("--shield-primary", type=float, nargs=3, metavar=("THICK_MM", "SIGMA", "EPS_R"),
                    help="primary shield: layer thickness (mm), conductivity (S/m), "
                         "relative permittivity")
    ap.add_argument("--shield-secondary", type=float, nargs=3, metavar=("THICK_MM", "SIGMA", "EPS_R"),
                    help="secondary shield, same three values")
    for flag, what in (("primary-gap", "primary layer inside the primary-secondary insulation"),
                       ("primary-inner", "primary layer on the primary's inner side"),
                       ("secondary-gap", "secondary layer inside the primary-secondary insulation"),
                       ("secondary-outer", "secondary layer on the secondary's outer side")):
        ap.add_argument(f"--v-{flag}", type=float, default=None,
                        help=f"voltage (V) on the TOP edge of the {what}; omit to leave it floating")
    for flag, what in (("primary-gap", "primary gap layer"), ("primary-inner", "primary inner layer"),
                       ("secondary-gap", "secondary gap layer"),
                       ("secondary-outer", "secondary outer layer")):
        ap.add_argument(f"--d-{flag}", type=float, default=None,
                        help=f"distance (mm) from the winding's copper to the {what}; default = "
                             "the winding's clearance to the primary-secondary insulation face")
    ap.add_argument("--float-primary", action="store_true",
                    help="primary rings (ringp*) NOT connected to any potential: floating, "
                         "zero net current; its voltage is ignored")
    ap.add_argument("--float-secondary", action="store_true",
                    help="secondary rings (rings*) floating, same as --float-primary")
    ap.add_argument("--float-mode", choices=("turn", "winding"), default="turn",
                    help="floating windings: each ring floats on its own (turn, default) or "
                         "all rings of the winding share one floating potential (winding)")
    ap.add_argument("--plot", choices=sorted(PLOT_TYPES), default="J",
                    help="density plot: V (potential), J (current density), E (field)")
    ap.add_argument("--no-plot", action="store_true")
    ap.add_argument("--no-shield-plots", action="store_true",
                    help="--view top: do not plot V = f(displacement) of the shields in FEMM")
    ap.add_argument("--close", action="store_true",
                    help="close FEMM as soon as the solve finishes, without waiting")
    ap.add_argument("--no-wait", action="store_true",
                    help="don't hold the console open; FEMM closes when this script exits")
    ap.add_argument("--hidden", action="store_true", help="run FEMM minimised")
    ap.add_argument("--view", choices=("front", "top"), default="front",
                    help="front: the usual cut, plane z = const (default). top: plane y = const "
                         "through the windings, perpendicular to the column -- a top view of "
                         "the turns, coordinates (x, z)")
    ap.add_argument("--cut-y", type=float, default=None,
                    help="--view top: y of the plane (mm); default = middle of the windings, "
                         "moved onto a primary and a secondary turn")
    ap.add_argument("--depth", type=float, default=None,
                    help="planar depth (mm); default col_depth (front) or 1 mm (top, results "
                         "per mm of winding height)")
    ap.add_argument("--contacts", type=int, default=1,
                    help="--view top: number of point contacts where a shield layer's voltage "
                         "is imposed, evenly spaced around the ring (default 1); 0 = whole layer")
    ap.add_argument("--compare-contacts", default=None, metavar="N1,N2,...",
                    help="--view top: solve once per contact count (e.g. 1,4) and overlay the "
                         "potential along every shield layer in one graph")
    ap.add_argument("--contact-angle", type=float, default=90.0,
                    help="--view top: angle (deg) of the first contact, at the column centre "
                         "from +x towards +z (default 90)")
    ap.add_argument("--circle-points", type=int, default=360,
                    help="--view top: points per circular outline (default 360)")
    args = ap.parse_args()

    floating = [k for k in ("primary", "secondary") if getattr(args, f"float_{k}")]
    ring_voltages = None
    v_primary = v_secondary = 0.0
    if len(floating) == 2:
        print(f"Both windings floating ({args.float_mode} mode) -- no winding voltage used, "
              f"core = {args.vcore:g} V")
    elif args.linear and not args.from_hf:
        v_p = 0.0 if "primary" in floating else (
            args.vp if args.vp is not None else es.ask_voltage("Primary winding voltage (V)", 1000.0))
        v_s = 0.0 if "secondary" in floating else (
            args.vs if args.vs is not None else es.ask_voltage("Secondary winding voltage (V)", 0.0))
        ring_voltages = es.shift_ring_voltages(
            es.linear_ring_voltages(v_p, v_s, args.start_primary, args.start_secondary),
            args.shift_primary, args.shift_secondary)
        for kind, v, start, shift in (("primary", v_p, args.start_primary, args.shift_primary),
                                      ("secondary", v_s, args.start_secondary, args.shift_secondary)):
            print(f"Linear division, {kind}: " + ("floating" if kind in floating else
                  f"{v:g} V over its turns from the {start} ring, offset {shift:+g} V"))
    elif args.from_hf:
        print("Reading per-turn voltage snapshot exported by the HF Model tab:")
        ring_voltages = es.load_hf_voltages()
        if args.shift_primary or args.shift_secondary:
            ring_voltages = es.shift_ring_voltages(
                ring_voltages, args.shift_primary, args.shift_secondary)
            print(f"  voltage shift applied: primary {args.shift_primary:+g} V, "
                  f"secondary {args.shift_secondary:+g} V")
        vals = list(ring_voltages.values())
        print(f"  {len(ring_voltages)} ring(s), V from {min(vals):.1f} to {max(vals):.1f} V"
              f"  (core = {args.vcore:g} V)")
    else:
        if "primary" not in floating:
            v_primary = args.vp if args.vp is not None else es.ask_voltage(
                "Primary winding voltage (V)", 1000.0)
        if "secondary" not in floating:
            v_secondary = args.vs if args.vs is not None else es.ask_voltage(
                "Secondary winding voltage (V)", 0.0)
        print("Primary = " + ("floating" if "primary" in floating else f"{v_primary:g} V")
              + ", secondary = " + ("floating" if "secondary" in floating else f"{v_secondary:g} V")
              + f", core = {args.vcore:g} V")

    shields = {}
    for kind, spec, other in (("primary", args.shield_primary, "inner"),
                              ("secondary", args.shield_secondary, "outer")):
        if spec:
            shields[kind] = {"thickness": spec[0], "sigma": spec[1], "eps_r": spec[2],
                             "voltages": {"gap": getattr(args, f"v_{kind}_gap"),
                                          other: getattr(args, f"v_{kind}_{other}")},
                             "distances": {"gap": getattr(args, f"d_{kind}_gap"),
                                           other: getattr(args, f"d_{kind}_{other}")}}

    if args.compare_contacts:
        if args.view != "top":
            raise SystemExit("--compare-contacts needs --view top")
        try:
            counts = [int(c) for c in args.compare_contacts.replace(";", ",").split(",") if c.strip()]
        except ValueError:
            raise SystemExit(f"--compare-contacts: '{args.compare_contacts}' is not a list of whole numbers")
        if not counts or min(counts) < 0:
            raise SystemExit("--compare-contacts: give whole numbers >= 0, e.g. 1,4")
        run_contact_comparison(counts, v_primary=v_primary, v_secondary=v_secondary, v_core=args.vcore,
                               hidden=args.hidden, open_plot=not args.no_plot,
                               frequency=args.freq, sigma_other=args.sigma_other, shields=shields,
                               ring_voltages=ring_voltages, floating=floating, float_mode=args.float_mode,
                               cut_y=args.cut_y, depth_mm=args.depth, circle_n=args.circle_points,
                               contact_angle=args.contact_angle)
        raise SystemExit(0)

    run(v_primary=v_primary, v_secondary=v_secondary, v_core=args.vcore,
        frequency=args.freq, sigma_other=args.sigma_other, shields=shields,
        plot=args.plot, show_plot=not args.no_plot, keep_open=not args.close,
        wait=not args.no_wait, hidden=args.hidden, ring_voltages=ring_voltages,
        floating=floating, float_mode=args.float_mode, view=args.view, cut_y=args.cut_y,
        depth_mm=args.depth, circle_n=args.circle_points, contacts=args.contacts,
        contact_angle=args.contact_angle, shield_plots=not args.no_shield_plots)
