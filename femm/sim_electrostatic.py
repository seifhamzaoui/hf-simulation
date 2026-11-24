"""
FEMM 2D ELECTROSTATIC solve cut directly out of the 3D model.

The whole primary winding is held at one potential, the whole secondary at
another, and the core at 0 V; FEMM then solves the electric field between
them. A 2D mesh resolves the thin insulation gaps that the 3D NGSolve
sampling grid stepped straight over, so the peak field here is meaningful
rather than sampling-limited.

Companion to sim_fem.py (the MAGNETIC harmonic sweep on the hand-built
RL.fem).

Where the geometry comes from
-----------------------------
transformer_model.step, cut on the plane the 2D views are taken on --
NOT the DXF. transformer_geometry*.py derives its own 2D outputs with

    wp = WorkPlane(Axes(Pnt(max_r_outer, col_width+hight/2,
                            -col_depth/2+2), Z, X))

so the cut is the constant-z plane z = -col_depth/2 + 2, which
cut_plane_z() mirrors (tracking config.py rather than hardcoding -28).

Each NAMED solid is intersected with that plane one at a time, so every
resulting face already knows which solid it came from -- no matching of
2D outlines back onto 3D bounding boxes, and nothing about conductor
sizes or positions is duplicated here. Re-run the geometry with different
dimensions, turn counts or materials and this follows automatically.

Cutting the 3D model also picks up what the DXF could not: the DXF is
built from `Compound([*secondary_rings, *primary_rings, core])` only, so
it carries NO insulation. The 3D cut yields the insulators
(pinsulator_0, sinsulator_0, primary_secondary_insulation) and the
entrefer gaps as well, each as a face with the conductor positions
already subtracted out as interior holes.

Materials
---------
Every region's material is looked up in config.py's MATERIALS via that
entry's own "pattern" regex -- the same patterns simulation_ngsolve.py
matches mesh regions with -- and its eps_r is handed to FEMM. So the
dielectrics are the real ones (pinsulator/sinsulator 1.25, layer
insulators 2.1, primary-secondary 1.2) rather than everything being air.

That matters physically: with a SINGLE dielectric filling the whole
non-conductor region the field would be independent of epsilon, but with
several different ones it is not -- results here will differ from a
uniform-air model, which is the point of assigning the real materials.

Electrodes (ringp*/rings*/Core*) are held at fixed potential through FEMM
conductor properties on their boundary segments, and their interiors are
left out of the mesh ("<No Mesh>") since an ideal electrode is
equipotential inside.

Every turn of a winding sits at the SAME potential here, so there is no
turn-to-turn field within a winding by construction; this models
inter-winding and winding-to-core stress.

Requires: Windows + FEMM (C:\\femm42) + `pip install pyfemm`.
"""

# Cap OpenBLAS threads BEFORE numpy/netgen/ngsolve load: with its default
# (16 on this PC) OpenBLAS fails to allocate its buffers when NGSolve loads
# ("Memory allocation still failed after 10 retries", exit 0xC0000409);
# 8 is the largest count that works. An OPENBLAS_NUM_THREADS you set wins.
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "8")

import collections
import math
import os
import re
import shutil
import sys

import numpy as np
import femm
from netgen.occ import OCCGeometry, WorkPlane, Axes, Pnt, Z, X

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(PROJECT_DIR)

import config  # noqa: E402
import project_paths as pp  # noqa: E402

# Same file simulation_ngsolve.STEP_FILE names, but spelled out here on
# purpose rather than imported from it: that module pulls in the whole
# NGSolve SOLVER stack (H1/HCurl/sparse factorisation) at import time,
# which this script never uses -- it only needs netgen.occ for the cut --
# and which has been seen to fail outright under memory pressure with
# "Could not allocate localheap", taking the FEMM run down with it.
STEP_FILE = pp.geometry_file("transformer_model_closed.step")

# The extension MATTERS: FEMM's electrostatics solver (belasolv.exe) reads
# a ".fee" file. Saving as ".fem" (the MAGNETICS extension, which
# sim_fem.py's RL.fem uses) leaves belasolv reporting "Couldn't read from
# specified .fee file", surfaced through pyfemm as the far less obvious
# "problem loading input file".
WORK_DIR = os.path.join(os.environ.get("LOCALAPPDATA", "C:\\"), "femm_electrostatic")
WORK_FEE = os.path.join(WORK_DIR, "electrostatic.fee").replace("\\", "/")
OUTPUT_FEE = os.path.join(pp.output_dir(pp.femm_dir()), "electrostatic.fee")

UNITS = "millimeters"
PROBTYPE = "planar"
PRECISION = 1e-8
MINANGLE = 30

ELECTRODES = {"primary": 1, "secondary": 2, "core": 3}  # kind -> FEMM group

HF_VOLTAGES_PATH = pp.hf_voltages_file()


def load_hf_voltages(path=HF_VOLTAGES_PATH):
    """Per-ring voltage SNAPSHOT exported by the HF Model tab's own
    time-domain run (HF_model_ui._export_voltages_at_time() writes this
    file on every Run & Plot).

    This is every ring's ACTUAL voltage at ONE instant the tab's own
    "Export time t (s)" field chose -- a real, physically self-consistent
    state of the transformer (correct relative phase between every ring),
    NOT each ring's own independent peak. Which instant to use is a
    modelling choice made on the HF tab, not something this script decides.

    This is the ONLY way this script gets HF-derived voltages -- it does
    not run the HF ladder-network model itself. That used to be a second
    copy of it here (its own matrix loader, its own SWF driving code),
    duplicating exactly what HF_model_ui.py already does and free to drift
    out of sync with it (different default excitation, different matrix
    paths). Reading the tab's own export instead means there is exactly
    one place that computes these voltages, and what you get here is
    always whatever excitation AND export instant were actually set up on
    that tab, not a default chosen in this script."""
    import json

    if not os.path.exists(path):
        raise FileNotFoundError(
            f"{path} not found. Open the HF Model tab, set your excitation and "
            "export time, then press Run & Plot on the Time Waveforms tab -- "
            "that exports the per-turn voltages this needs.")
    with open(path) as f:
        payload = json.load(f)

    voltages = {k: float(v) for k, v in payload["voltages"].items()}
    exc = payload.get("excitation", {})
    if "time_s" in payload:
        print(f"  HF snapshot at t={payload['time_s']:.4g} s")
    if exc:
        def _pair(v):
            # rise_time_s / num_harmonics are {"hv":..,"lv":..} now that the HF
            # tab drives each winding with its own trapezoid; older snapshots
            # carry a plain scalar, so accept both rather than KeyError on them.
            if isinstance(v, dict):
                return f"HV {v.get('hv')} / LV {v.get('lv')}"
            return str(v)

        print(f"  HF run: A={exc.get('amplitude_V')} V, T={exc.get('period_s')} s, "
              f"tr={_pair(exc.get('rise_time_s'))} s, "
              f"{_pair(exc.get('num_harmonics'))} harmonics, "
              f"nodes={exc.get('nodes')}")
    return voltages


def shift_ring_voltages(ring_voltages, shift_primary=0.0, shift_secondary=0.0):
    """Adds a constant offset to every PRIMARY ring's voltage and a separate
    one to every SECONDARY ring's, on top of the per-ring snapshot.

    This is a common-mode offset per winding, not a rescaling: the
    turn-to-turn differences inside each winding are exactly preserved, so
    the field BETWEEN turns of one winding is unchanged while the stress
    between the two windings (and from each winding to the grounded core)
    moves by the offset. That is the point -- it models a winding sitting at
    a different DC potential than the snapshot happened to capture, without
    re-running the HF model.

    Classification is kind_of()'s, i.e. the STEP file's own ringp*/rings*
    naming, so it cannot disagree with how the rest of this script decides
    which winding a ring belongs to."""
    if not shift_primary and not shift_secondary:
        return ring_voltages
    shifted = {}
    for name, volts in ring_voltages.items():
        kind = kind_of(name)
        if kind == "primary":
            shifted[name] = volts + shift_primary
        elif kind == "secondary":
            shifted[name] = volts + shift_secondary
        else:
            shifted[name] = volts
    return shifted


def linear_ring_voltages(v_primary, v_secondary, start_primary="first", start_secondary="first",
                         n_primary=None, n_secondary=None):
    """Per-ring voltages with each winding's APPLIED voltage divided evenly
    over its N turns: V/N per turn, counted from the `start` ring.

      start "first": ringX1 = V/N, ringX2 = 2V/N, ..., ringXN = V
      start "last" : ringXN = V/N, ..., ringX1 = V

    i.e. turn k from the start sits at V*k/N -- the same linear distribution
    traitement_capacitance.py's series-capacitance energy method assumes.
    A common-mode offset per winding is NOT part of this: add it on top
    with shift_ring_voltages(). N defaults to config's *_n_turns_total;
    build_model() then checks those ring names against the STEP file."""
    out = {}
    for prefix, volts, start, n in (
            ("ringp", v_primary, start_primary, n_primary or int(config.primary_n_turns_total)),
            ("rings", v_secondary, start_secondary, n_secondary or int(config.secondary_n_turns_total))):
        if start not in ("first", "last"):
            raise ValueError(f"start must be 'first' or 'last', got {start!r}")
        for k in range(1, n + 1):
            step = k if start == "first" else n - k + 1
            out[f"{prefix}{k}"] = float(volts) * step / n
    return out


def cut_plane_z():
    """The z of the plane transformer_geometry*.py takes its 2D views on.
    Mirrors that script's WorkPlane origin so it follows config.py."""
    return -config.col_depth / 2.0 + 2.0


def kind_of(name):
    """primary / secondary / core / dielectric, from the STEP file's own
    solid naming (the convention simulation_ngsolve.py also relies on)."""
    if name.startswith("ringp"):
        return "primary"
    if name.startswith("rings"):
        return "secondary"
    if re.match(r"^Core\d*$", name):
        return "core"
    return "dielectric"


def material_key_for(name):
    """config.MATERIALS key for a solid, matched on that entry's own
    "pattern" regex, so the materials table stays the single source of
    truth. Core is special-cased because the geometry splits it into
    Core0/Core1 around the entrefer while its pattern is a bare "Core"."""
    if re.match(r"^Core\d*$", name):
        return "Core"
    for key, props in config.MATERIALS.items():
        pattern = props.get("pattern")
        if pattern and re.fullmatch(pattern, name):
            return key
    return "air"


def eps_r_of(material_key):
    return float(config.MATERIALS[material_key]["ngsolve"]["eps_r"])


# ----------------------------------------------------------------------
# 3D model -> planar regions
# ----------------------------------------------------------------------
def _edge_points(edge, points_per_edge=24, tol=1e-9):
    """Points along one edge of a cut face.

    A straight edge needs only its two endpoints -- sampling it would
    inflate the model with collinear sub-segments (FEMM's own DXF import
    does exactly that, 63 sub-segments per edge, which then makes each
    edge impossible to select as a unit). A curved edge (the round
    conductor option, fillets) is sampled along its parameter interval,
    the same way transformer_geometry*.py's write_dxf() handles curves."""
    p0, p1 = edge.start, edge.end
    chord = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
    if abs(edge.mass - chord) <= max(tol, 1e-6 * max(chord, 1.0)):
        return [(p0[0], p0[1]), (p1[0], p1[1])]
    t0, t1 = edge.parameter_interval
    pts = []
    for i in range(points_per_edge):
        v = edge.Value(t0 + (t1 - t0) * i / (points_per_edge - 1))
        pts.append((v[0], v[1]))
    return pts


def _wire_polygon(wire, points_per_edge=24, tol=1e-7):
    """A wire's edges walked into one closed (x, y) ring.

    Each next edge is the one with an endpoint nearest the current end of
    the chain, whatever order the wire lists its edges in. Taking them in
    list order is not safe: the rectangular geometry's faces on the +x side
    of the column come out of the cut with their edges out of walking
    order, and the old in-order walk produced a polygon running down and
    back up one side (right area, but a degenerate doubled edge that FEMM
    then got drawn twice)."""
    pieces = [list(_edge_points(e, points_per_edge)) for e in wire.edges]
    pieces = [p for p in pieces if p]
    if not pieces:
        return np.zeros((0, 2))
    poly = list(pieces.pop(0))
    while pieces:
        end = poly[-1]
        best, best_d, rev = 0, math.inf, False
        for i, p in enumerate(pieces):
            d0, d1 = math.dist(p[0], end), math.dist(p[-1], end)
            if d0 < best_d:
                best, best_d, rev = i, d0, False
            if d1 < best_d:
                best, best_d, rev = i, d1, True
        p = pieces.pop(best)
        poly.extend(p[::-1] if rev else p)
    out = []
    for p in poly:
        if not out or math.dist(out[-1], p) > tol:
            out.append(p)
    if len(out) > 1 and math.dist(out[0], out[-1]) <= tol:
        out.pop()
    return np.array(out)


def _poly_area(poly):
    x, y = poly[:, 0], poly[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))


def cut_regions(step_path=STEP_FILE, z=None, points_per_edge=24):
    """Intersects every NAMED solid of the 3D STEP with the cut plane and
    returns one entry per resulting face:
        {"name", "kind", "material", "eps_r", "outer": poly, "holes": [poly, ...]}
    Cutting solid by solid is what keeps each face's identity -- the name
    comes from the solid it was cut from, not from matching shapes."""
    z = cut_plane_z() if z is None else z
    shape = OCCGeometry(step_path).shape
    bb = shape.bounding_box
    cx, cy = (bb[0][0] + bb[1][0]) / 2.0, (bb[0][1] + bb[1][1]) / 2.0
    width = (bb[1][0] - bb[0][0]) * 1.5
    height = (bb[1][1] - bb[0][1]) * 1.5
    cutter = WorkPlane(Axes(Pnt(cx, cy, z), Z, X)).RectangleC(width, height).Face()

    regions = []
    for solid in shape.solids:
        name = solid.name
        if name is None:
            continue
        section = solid * cutter
        for face in section.faces:
            polys = [_wire_polygon(w, points_per_edge) for w in face.wires]
            polys = [p for p in polys if len(p) >= 3]
            if not polys:
                continue
            # The largest loop is the outline; the rest are holes the
            # geometry already subtracted (e.g. an insulator body carries
            # one hole per conductor embedded in it).
            polys.sort(key=_poly_area, reverse=True)
            key = material_key_for(name)
            regions.append({
                "name": name,
                "kind": kind_of(name),
                "material": key,
                "eps_r": eps_r_of(key),
                "outer": polys[0],
                "holes": polys[1:],
            })
    return regions


def drop_air_equivalent(regions):
    """Removes dielectric regions whose permittivity already equals air's.

    The entrefer is the case in point: config gives it eps_r = 1, so it is
    electrically indistinguishable from the air around it, and outlining
    it changes no field. What outlining it DOES do is wall the core window
    off from the outside air -- the gap is the only channel between them
    -- leaving the window air as an enclosed region with no block label,
    which FEMM rejects with "Material properties have not been defined for
    all regions". Electrodes are never dropped: their potential matters
    regardless of what is inside them."""
    air = eps_r_of("air")
    kept, dropped = [], []
    for r in regions:
        if r["kind"] == "dielectric" and abs(r["eps_r"] - air) < 1e-12:
            dropped.append(r["name"])
        else:
            kept.append(r)
    if dropped:
        print(f"  merged into background air (eps_r == air): "
              f"{sorted(collections.Counter(dropped).items())}")
    return kept


def _clip_polygon_horizontal_band(poly, y_min, y_max):
    """Sutherland-Hodgman clip of a simple polygon against the horizontal
    band y_min <= y <= y_max -- two parallel half-plane clips, general
    enough for a slightly-non-rectangular outer boundary (e.g. a filleted
    corner), not just a perfect rectangle."""
    def intersect_y(p0, p1, y):
        x0, y0 = p0
        x1, y1 = p1
        if y1 == y0:
            return (x0, y)
        t = (y - y0) / (y1 - y0)
        return (x0 + t * (x1 - x0), y)

    def clip_half_plane(points, keep_fn, y):
        if not points:
            return points
        out = []
        for i in range(len(points)):
            curr, prev = points[i], points[i - 1]
            curr_in, prev_in = keep_fn(curr), keep_fn(prev)
            if curr_in:
                if not prev_in:
                    out.append(intersect_y(prev, curr, y))
                out.append(curr)
            elif prev_in:
                out.append(intersect_y(prev, curr, y))
        return out

    pts = [tuple(p) for p in poly]
    pts = clip_half_plane(pts, lambda p: p[1] >= y_min - 1e-9, y_min)
    pts = clip_half_plane(pts, lambda p: p[1] <= y_max + 1e-9, y_max)
    return np.array(pts) if pts else np.zeros((0, 2))


def split_insulation_per_turn(region):
    """Splits a shared insulation region (one outer polygon with N holes,
    one per turn) into N separate per-turn regions -- each a horizontal
    slab of the outer boundary containing exactly one hole. Used only
    when the corresponding conductor is circular (config.p_conduc_circular
    / s_conduc_circular), matching individually (enamel-)insulated round
    magnet wire, where a shared potting body (the untouched case for
    rectangular/flat conductors) isn't physically accurate.

    The turns in these insulation bodies are stacked vertically with a
    real gap between neighbours (verified directly against the STEP
    geometry), so slabs are cut at the midpoint Y between each hole and
    its neighbour, clipped to the outer polygon's own boundary rather
    than assumed to already be a perfect rectangle."""
    holes = region["holes"]
    if len(holes) <= 1:
        return [region]
    outer = region["outer"]
    hole_order = sorted(range(len(holes)), key=lambda i: holes[i][:, 1].mean())
    y_min_all, y_max_all = outer[:, 1].min(), outer[:, 1].max()
    cuts = [y_min_all]
    for a, b in zip(hole_order[:-1], hole_order[1:]):
        cuts.append((holes[a][:, 1].max() + holes[b][:, 1].min()) / 2.0)
    cuts.append(y_max_all)

    sub_regions = []
    for k, hi in enumerate(hole_order):
        slab_outer = _clip_polygon_horizontal_band(outer, cuts[k], cuts[k + 1])
        if len(slab_outer) < 3:
            continue
        sub_regions.append({
            "name": f'{region["name"]}_turn{k}',
            "kind": region["kind"],
            "material": region["material"],
            "eps_r": region["eps_r"],
            "outer": slab_outer,
            "holes": [holes[hi]],
        })
    return sub_regions


def split_insulation_regions(regions):
    """Applies split_insulation_per_turn() to pinsulator/sinsulator
    regions, gated per winding on config.p_conduc_circular /
    s_conduc_circular -- non-circular windings keep their single shared
    insulation region untouched (verified: the geometry generator merges
    every turn's insulation into one solid regardless of conductor shape,
    so this split is done here, downstream, rather than in the 3D
    geometry generator, per explicit instruction)."""
    out = []
    n_split = 0
    for r in regions:
        if r["material"] == "pinsulator" and config.p_conduc_circular:
            pieces = split_insulation_per_turn(r)
            n_split += len(pieces) - 1
            out.extend(pieces)
        elif r["material"] == "sinsulator" and config.s_conduc_circular:
            pieces = split_insulation_per_turn(r)
            n_split += len(pieces) - 1
            out.extend(pieces)
        else:
            out.append(r)
    if n_split:
        print(f"  split shared insulation into {n_split} additional per-turn region(s) "
              f"(circular conductors only)")
    return out


# ----------------------------------------------------------------------
# Label placement
# ----------------------------------------------------------------------
def _seg_distance(pts, poly):
    """Min distance from each point to a polygon's edges (not just its
    vertices -- a point centred in a long thin shell is far from every
    vertex while sitting right on an edge)."""
    a = poly
    b = np.roll(poly, -1, axis=0)
    ab = b - a
    denom = np.einsum("ij,ij->i", ab, ab)
    denom[denom == 0] = 1e-30
    t = np.clip(((pts[:, None, :] - a[None]) * ab[None]).sum(-1) / denom[None], 0.0, 1.0)
    proj = a[None] + t[..., None] * ab[None]
    return np.linalg.norm(pts[:, None, :] - proj, axis=-1).min(axis=1)


def interior_point(region, grid_n=40):
    """A point genuinely inside a region's material -- inside its outline
    and outside every hole.

    Two candidate sources, because one alone is not enough:
      * a grid over the bounding box, which centres nicely in fat regions
        but steps straight over a thin shell (the insulators here are only
        0.25 mm thick across a ~200 mm span, so a usable grid would need
        thousands of points per axis);
      * points stepped inward from each outline edge at a range of
        offsets, which always lands inside a thin shell.
    Whichever valid candidate sits furthest from any boundary wins, so the
    label is never placed marginally."""
    from matplotlib.path import Path

    outer, holes = region["outer"], region["holes"]
    outer_path = Path(outer)
    hole_paths = [Path(h) for h in holes]

    xmin, ymin = outer.min(axis=0)
    xmax, ymax = outer.max(axis=0)
    cand = []

    xs = np.linspace(xmin, xmax, grid_n)[1:-1]
    ys = np.linspace(ymin, ymax, grid_n)[1:-1]
    if len(xs) and len(ys):
        cand.append(np.column_stack([a.ravel() for a in np.meshgrid(xs, ys)]))

    # inward offsets from each outline edge
    a = outer
    b = np.roll(outer, -1, axis=0)
    mid = (a + b) / 2.0
    edge = b - a
    length = np.linalg.norm(edge, axis=1, keepdims=True)
    length[length == 0] = 1e-30
    normal = np.column_stack([-edge[:, 1], edge[:, 0]]) / length
    median = float(np.median(length))
    steps = [frac * median for frac in (0.5, 0.25, 0.1, 0.05, 0.02, 0.01, 0.004, 0.002, 0.001)]
    # Plus ABSOLUTE steps down to 0.1 um: the fractions above alone never
    # get below ~0.1% of the edge length, which steps clean over a thin
    # layer on a long loop (a 0.1 mm shield on a ~140 mm side found no
    # point at all).
    steps += list(np.geomspace(1e-4, max(median, 1e-3), 40))
    for step in steps:
        cand.append(mid + normal * step)
        cand.append(mid - normal * step)

    pts = np.vstack(cand)
    ok = outer_path.contains_points(pts)
    for hp in hole_paths:
        ok &= ~hp.contains_points(pts)
    if not ok.any():
        raise ValueError(f"no interior point found for region {region['name']}")

    valid = pts[ok]
    clearance = _seg_distance(valid, outer)
    for h in holes:
        clearance = np.minimum(clearance, _seg_distance(valid, h))
    return tuple(valid[int(np.argmax(clearance))])


def auto_air_point(regions, margin_frac=0.15):
    """Where to put the single background-air label: just outside the
    model's bounding box, which is air for any geometry and sits well
    inside the ABC circle. Exactly one is correct -- FEMM refuses a second
    label in the same region."""
    pts = np.vstack([r["outer"] for r in regions])
    # np.ptp(...), not pts[:, 0].ptp(): the ndarray method was removed in
    # NumPy 2.0.
    span = max(np.ptp(pts[:, 0]), np.ptp(pts[:, 1]))
    return (float(pts[:, 0].max() + margin_frac * span),
            float((pts[:, 1].min() + pts[:, 1].max()) / 2.0))


# ----------------------------------------------------------------------
# FEMM model
# ----------------------------------------------------------------------
def build_model(v_primary, v_secondary, v_core=0.0, step_path=STEP_FILE,
                 depth_mm=None, hidden=False, abc_shells=7, abc_margin=2.0,
                 points_per_edge=24, ring_voltages=None):
    """ring_voltages: {ring_solid_name: volts} to give EVERY ring its own
    potential (e.g. load_hf_voltages()'s output). When it is None the
    whole primary sits at v_primary and the whole secondary at
    v_secondary instead. Either way the core is held at v_core."""
    regions = split_insulation_regions(drop_air_equivalent(cut_regions(step_path, points_per_edge=points_per_edge)))
    by_kind = collections.Counter(r["kind"] for r in regions)
    print(f"Cut plane z = {cut_plane_z():g} mm -> {len(regions)} region(s) "
          f"from {len({r['name'] for r in regions})} named solid(s)")
    print("  " + ", ".join(f"{k} {v}" for k, v in sorted(by_kind.items())))
    mats = sorted({(r["material"], r["eps_r"]) for r in regions})
    print("  materials: " + ", ".join(f"{m} (eps_r={e:g})" for m, e in mats))
    if not by_kind["primary"] or not by_kind["secondary"]:
        raise ValueError(
            f"No primary/secondary regions at z={cut_plane_z():g} mm in "
            f"{os.path.basename(step_path)} -- wrong plane or wrong STEP file.")

    femm.openfemm(1 if hidden else 0)
    femm.newdocument(1)  # 1 = electrostatics
    femm.ei_probdef(UNITS, PROBTYPE, PRECISION,
                    config.col_depth if depth_mm is None else depth_mm, MINANGLE)

    # Draw every boundary once. A conductor's outline is ALSO the hole in
    # the insulator wrapped around it, so the same segment shows up in two
    # regions -- drawing it twice would leave FEMM with duplicate
    # overlapping edges.
    def seg_key(p0, p1):
        a = (round(p0[0], 6), round(p0[1], 6))
        b = (round(p1[0], 6), round(p1[1], 6))
        return (a, b) if a <= b else (b, a)

    drawn = set()
    for region in regions:
        for poly in [region["outer"]] + region["holes"]:
            for i in range(len(poly)):
                p0, p1 = poly[i], poly[(i + 1) % len(poly)]
                key = seg_key(p0, p1)
                if key in drawn:
                    continue
                drawn.add(key)
                femm.ei_drawline(float(p0[0]), float(p0[1]), float(p1[0]), float(p1[1]))
    print(f"Drew {len(drawn)} unique segment(s)")

    # Materials straight from config.py, one FEMM material per key used.
    for material, eps in mats:
        femm.ei_addmaterial(material, eps, eps, 0)
    if not any(m == "air" for m, _ in mats):
        femm.ei_addmaterial("air", eps_r_of("air"), eps_r_of("air"), 0)

    # One FEMM conductor per ring when per-ring voltages were supplied,
    # otherwise one per winding. ptype 1 = fixed voltage.
    if ring_voltages:
        rings_present = sorted({r["name"] for r in regions if r["kind"] in ("primary", "secondary")})
        # Check BOTH directions. Only checking that each geometry ring has
        # a voltage is not enough: if the voltage source was built for a
        # BIGGER winding than the STEP contains, every geometry ring still
        # finds a value and the run proceeds silently -- applying voltages
        # computed for one transformer to the geometry of another. That
        # means config.py (which sizes the HF model) and the STEP file
        # have drifted apart; rebuild the geometry from the current config.
        missing = [n for n in rings_present if n not in ring_voltages]
        if missing:
            raise ValueError(
                f"no voltage supplied for {len(missing)} ring(s) present in the "
                f"geometry, e.g. {missing[:5]} -- the voltage source covers "
                f"{len(ring_voltages)} ring(s) but the STEP file has "
                f"{len(rings_present)}. Rebuild the geometry from the current config.py.")
        extra = [n for n in ring_voltages if n not in rings_present]
        if extra:
            raise ValueError(
                f"voltages were supplied for {len(extra)} ring(s) that do NOT exist "
                f"in {os.path.basename(step_path)}, e.g. {sorted(extra)[:5]} -- the "
                f"voltage source describes a {len(ring_voltages)}-turn winding while "
                f"the geometry has {len(rings_present)}. config.py and the STEP file "
                "have drifted apart; rebuild the geometry from the current config.py "
                "(or regenerate the matrices the HF model reads) before trusting any "
                "result.")
        for name in rings_present:
            femm.ei_addconductorprop(name, float(ring_voltages[name]), 0, 1)
        volts = [ring_voltages[n] for n in rings_present]
        print(f"Per-ring potentials: {len(rings_present)} ring(s), "
              f"{min(volts):.1f} .. {max(volts):.1f} V")
        conductor_names = rings_present + ["core"]
    else:
        femm.ei_addconductorprop("primary", v_primary, 0, 1)
        femm.ei_addconductorprop("secondary", v_secondary, 0, 1)
        print(f"Uniform potentials: primary {v_primary:g} V, secondary {v_secondary:g} V")
        conductor_names = ["primary", "secondary", "core"]
    femm.ei_addconductorprop("core", v_core, 0, 1)

    for region in regions:
        kind = region["kind"]
        label = interior_point(region)

        if kind in ELECTRODES:
            group = ELECTRODES[kind]
            # The core is always one electrode; the rings are either their
            # own conductor each, or lumped per winding.
            if kind == "core":
                conductor = "core"
            else:
                conductor = region["name"] if ring_voltages else kind
            # Pin the electrode surface, and leave its interior unmeshed.
            for poly in [region["outer"]] + region["holes"]:
                for i in range(len(poly)):
                    p0, p1 = poly[i], poly[(i + 1) % len(poly)]
                    mx, my = (p0[0] + p1[0]) / 2.0, (p0[1] + p1[1]) / 2.0
                    femm.ei_clearselected()
                    femm.ei_selectsegment(float(mx), float(my))
                    femm.ei_setsegmentprop("<None>", 0, 1, 0, group, conductor)
            femm.ei_clearselected()
            block = "<No Mesh>"
        else:
            group = 0
            block = region["material"]

        femm.ei_addblocklabel(float(label[0]), float(label[1]))
        femm.ei_selectlabel(float(label[0]), float(label[1]))
        femm.ei_setblockprop(block, 1, 0, group)
        femm.ei_clearselected()

    air_label = auto_air_point(regions)
    print(f"Background air label at ({air_label[0]:.1f}, {air_label[1]:.1f})")
    femm.ei_addblocklabel(*air_label)
    femm.ei_selectlabel(*air_label)
    femm.ei_setblockprop("air", 1, 0, 0)
    femm.ei_clearselected()

    # Open boundary so the field decays naturally. ei_makeABC() with no
    # arguments fails ("arithmetic on local `y0'") -- it wants all five.
    pts = np.vstack([r["outer"] for r in regions])
    cx, cy = (pts[:, 0].min() + pts[:, 0].max()) / 2, (pts[:, 1].min() + pts[:, 1].max()) / 2
    radius = abc_margin * float(np.max(np.linalg.norm(pts - [cx, cy], axis=1)))
    print(f"Open boundary: {abc_shells} shells, R = {radius:.1f} mm about ({cx:.1f}, {cy:.1f})")
    femm.ei_makeABC(abc_shells, radius, cx, cy, 0)  # 0 = Dirichlet

    os.makedirs(WORK_DIR, exist_ok=True)
    femm.ei_saveas(WORK_FEE)
    print(f"Saved model: {WORK_FEE}")
    return regions, conductor_names


def solve_and_show(conductor_names=("primary", "secondary", "core"), show_plot=True):
    print("Analysing...")
    femm.ei_analyze(0)
    femm.ei_loadsolution()

    results = {}
    for name in conductor_names:
        try:
            V, q = femm.eo_getconductorproperties(name)
            results[name] = {"V": V, "charge": q}
        except Exception as exc:  # noqa: BLE001 -- FEMM raises bare errors
            print(f"  [warn] could not read conductor '{name}': {exc}")

    # With one conductor per ring there are 60-odd of these, so summarise
    # per winding rather than printing every line.
    groups = collections.defaultdict(list)
    for name, r in results.items():
        groups[kind_of(name) if name not in ELECTRODES else name].append((name, r))
    for label in ("primary", "secondary", "core"):
        rows = groups.get(label, [])
        if not rows:
            continue
        volts = [r["V"] for _, r in rows]
        charge = sum(r["charge"] for _, r in rows)
        if len(rows) == 1:
            print(f"  {label:<10} V = {volts[0]:>10.4g} V   charge = {charge:>12.4g} C")
        else:
            print(f"  {label:<10} {len(rows):>2} conductor(s)  "
                  f"V = {min(volts):.4g} .. {max(volts):.4g} V   "
                  f"total charge = {charge:>12.4g} C")

    # Charge should sum to ~0: charge put on the driven electrode is
    # induced back onto the others. A sum that is not small next to the
    # individual charges means field is escaping somewhere (an unassigned
    # boundary, a floating region), so it is worth checking rather than
    # assuming.
    charges = [r["charge"] for r in results.values()]
    if charges:
        total, scale = sum(charges), max(abs(c) for c in charges)
        print(f"  charge balance: sum = {total:.3g} C "
              f"({abs(total) / scale * 100:.2f}% of the largest electrode charge)")
        if scale and abs(total) / scale > 0.05:
            print("  [warn] charges do not balance -- check boundaries/labels.")

    # Q/V per electrode is only a meaningful capacitance when that
    # electrode is the sole driven one; with per-ring potentials every
    # ring is driven, so the ratio is not a two-terminal capacitance and
    # is deliberately not reported as one.
    driven = [(n, r) for n, r in results.items() if r["V"]]
    if len(driven) == 1:
        name, r = driven[0]
        r["C_farads"] = abs(r["charge"] / r["V"])
        print(f"  C({name} vs rest) = {r['C_farads'] * 1e12:.4g} pF "
              f"at depth {config.col_depth:g} mm")

    if show_plot:
        femm.eo_showdensityplot(1, 0, 1, 0, 0)  # ptype 1 = |E|
        femm.eo_zoomnatural()
        print("FEMM is showing the |E| density plot -- leave the window open to inspect it.")

    try:
        os.makedirs(os.path.dirname(OUTPUT_FEE), exist_ok=True)
        for ext in (".fee", ".res"):
            src = WORK_FEE[:-4] + ext
            if os.path.exists(src):
                shutil.copyfile(src, OUTPUT_FEE[:-4] + ext)
        print(f"Copied model/solution to {OUTPUT_FEE[:-4]}.fee/.res")
    except OSError as exc:
        print(f"[warn] could not copy the model back: {exc}")
    return results


def run(v_primary=1000.0, v_secondary=0.0, v_core=0.0, show_plot=True,
        keep_open=True, hidden=False, wait=None, **build_kwargs):
    """v_primary / v_secondary: the single potential applied to EVERY turn
    of that winding. v_core: the core's potential (0 V = grounded core).

    keep_open=True leaves FEMM running when this returns -- but pyfemm
    starts FEMM as a child of THIS process, so once the script exits FEMM
    is torn down with it and the window vanishes the moment the solve
    finishes. `wait` therefore blocks on a prompt to hold the process (and
    so the window) open until you are done looking at the plot. It
    defaults to keep_open, and falls back to returning immediately if
    there is no console to prompt on (piped stdin, launched from a UI),
    where blocking forever would just hang."""
    if wait is None:
        wait = keep_open
    regions, conductor_names = build_model(v_primary, v_secondary, v_core,
                                            hidden=hidden, **build_kwargs)
    confirm_before_solve(f"{len(regions)} region(s), {len(conductor_names)} conductor(s)")
    results = solve_and_show(conductor_names, show_plot=show_plot)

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


def confirm_before_solve(detail=""):
    """Pauses after the geometry is built (drawn, labelled, materials and
    conductors assigned, saved to WORK_FEE) so it can be inspected -- e.g.
    by opening the saved .fee/.fem file in FEMM's own GUI -- before
    committing to the solve. Ctrl+C here actually ABORTS the run (the
    KeyboardInterrupt is allowed to propagate, unlike the "wait to close"
    prompt at the end of run() which swallows it): the whole point of a
    confirmation gate is that the user can stop it.

    Falls through automatically, without blocking, when there is no
    interactive console to prompt on (piped stdin, or launched from a
    UI's own subprocess) -- blocking forever there would look exactly
    like a freeze, the same reasoning as every other prompt in this file."""
    try:
        input(f"Geometry built{(' -- ' + detail) if detail else ''}. "
              f"Press Enter to run the solve (Ctrl+C to abort)... ")
    except EOFError:
        print("(no interactive console -- proceeding without confirmation)")


def ask_voltage(prompt, default):
    """Prompts for one electrode voltage, keeping the default on a bare
    Enter and re-asking on anything unparseable. Falls back to the default
    without blocking when there is no console to ask on (piped stdin, or
    launched from a UI), so an unattended run still goes through."""
    while True:
        try:
            raw = input(f"{prompt} [{default:g}]: ").strip()
        except (EOFError, KeyboardInterrupt):
            print(f"(no console -- using {default:g} V)")
            return default
        if not raw:
            return default
        try:
            return float(raw)
        except ValueError:
            print(f"  '{raw}' is not a number -- try again, or Enter for {default:g}.")


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="FEMM 2D electrostatic solve cut from the 3D STEP model")
    # Default None, not a number: that is what distinguishes "not given on
    # the command line, so ask" from "explicitly set to this value".
    ap.add_argument("--vp", type=float, default=None, help="primary winding potential (V)")
    ap.add_argument("--vs", type=float, default=None, help="secondary winding potential (V)")
    ap.add_argument("--vcore", type=float, default=0.0, help="core potential (V, grounded core by default)")
    ap.add_argument("--no-plot", action="store_true")
    ap.add_argument("--close", action="store_true",
                    help="close FEMM as soon as the solve finishes, without waiting")
    ap.add_argument("--no-wait", action="store_true",
                    help="don't hold the console open; FEMM closes when this script exits")
    ap.add_argument("--hidden", action="store_true", help="run FEMM minimised")
    ap.add_argument("--from-hf", action="store_true",
                    help="give EVERY ring its own potential, read from the voltage "
                         "snapshot the HF Model tab exported on its last Run & Plot")
    ap.add_argument("--shift-primary", type=float, default=0.0,
                    help="add this constant offset (V) to every PRIMARY ring's "
                         "per-ring voltage (--from-hf only)")
    ap.add_argument("--shift-secondary", type=float, default=0.0,
                    help="add this constant offset (V) to every SECONDARY ring's "
                         "per-ring voltage (--from-hf or --linear)")
    ap.add_argument("--linear", action="store_true",
                    help="divide --vp / --vs evenly over each winding's turns (V/N per turn) "
                         "instead of putting the whole winding at one voltage")
    ap.add_argument("--start-primary", choices=("first", "last"), default="first",
                    help="--linear: primary ring the division starts from (it gets V/N, "
                         "the other end gets V)")
    ap.add_argument("--start-secondary", choices=("first", "last"), default="first",
                    help="--linear: same for the secondary")
    args = ap.parse_args()

    ring_voltages = None
    v_primary = v_secondary = 0.0
    if args.linear and not args.from_hf:
        v_p = args.vp if args.vp is not None else ask_voltage("Primary winding voltage (V)", 1000.0)
        v_s = args.vs if args.vs is not None else ask_voltage("Secondary winding voltage (V)", 0.0)
        ring_voltages = shift_ring_voltages(
            linear_ring_voltages(v_p, v_s, args.start_primary, args.start_secondary),
            args.shift_primary, args.shift_secondary)
        print(f"Linear division: primary {v_p:g} V from its {args.start_primary} ring, "
              f"secondary {v_s:g} V from its {args.start_secondary} ring; offsets "
              f"{args.shift_primary:+g} / {args.shift_secondary:+g} V (core = {args.vcore:g} V)")
    elif args.from_hf:
        print("Reading per-turn voltage snapshot exported by the HF Model tab:")
        ring_voltages = load_hf_voltages()
        vals = list(ring_voltages.values())
        print(f"  {len(ring_voltages)} ring(s), V from {min(vals):.1f} to {max(vals):.1f} V"
              f"  (core = {args.vcore:g} V)")
        if args.shift_primary or args.shift_secondary:
            ring_voltages = shift_ring_voltages(
                ring_voltages, args.shift_primary, args.shift_secondary)
            vals = list(ring_voltages.values())
            print(f"  voltage shift applied: primary {args.shift_primary:+g} V, "
                  f"secondary {args.shift_secondary:+g} V")
            print(f"  -> V now from {min(vals):.1f} to {max(vals):.1f} V")
    else:
        v_primary = args.vp if args.vp is not None else ask_voltage(
            "Primary winding voltage (V)", 1000.0)
        v_secondary = args.vs if args.vs is not None else ask_voltage(
            "Secondary winding voltage (V)", 0.0)
        print(f"Primary = {v_primary:g} V, secondary = {v_secondary:g} V, "
              f"core = {args.vcore:g} V")

    run(v_primary=v_primary, v_secondary=v_secondary, v_core=args.vcore,
        show_plot=not args.no_plot, keep_open=not args.close,
        wait=not args.no_wait, hidden=args.hidden, ring_voltages=ring_voltages)
