"""
FEMM 2D MAGNETIC (time-harmonic) solve of the FRONT view with the shield
layers of sim_current_flow.py -- the magnetic side of the shielding effect.

Geometry
--------
Exactly the current-flow tab's front view: the 3D STEP cut on the plane
z = cut_plane_z(), and the shield layers built by the very same code
(sim_current_flow.add_shields / shield_layout): per winding a layer inside
the primary-secondary insulation and one on the winding's inner (primary)
or outer (secondary) side, each as tall as its winding, at the default
clearance or at the distance to the winding given per layer. Nothing of the
model's own geometry is moved.

Magnetically the insulators (pinsulator, sinsulator, layer insulators,
primary-secondary insulation, entrefer) are mu_r = 1 and non-conducting,
i.e. air, so only the rings, the core and the shield layers are drawn
(same choice as sim_litz_ratio.py / sim_rl_complex.py).

Excitation
----------
Two series circuits, "primary" (every ringp face) and "secondary" (every
rings face), each with a user-given current amplitude (peak, A) and phase
(deg) at a user-given frequency. A ring's two faces in the cut (left and
right of the column) carry the current in opposite directions: left face
turns = +1, right face -1, per ring -- the rule sim_litz_ratio.py uses.
Ampere-turn balance (the load condition) is I_s = I_p * N1/N2 at 180 deg.

Materials (config.MATERIALS, as sim_litz_ratio.py)
---------------------------------------------------
  * windings: FEMM litz wire (strand diameter / count / fill factor);
  * core: laminated in-plane (mu_r, lamination thickness, stacking factor),
    lossless unless --core-losses (then config's sigma_ac);
  * shield layers: conductivity and relative permeability given here.

Circuits
--------
Windings: one series circuit per winding ("primary", "secondary"), or with
ring_circuits=True one series circuit PER RING (ringp1.., rings1..), each
carrying its winding's current -- the same physics, with every turn's own
voltage and flux linkage readable (the winding's are their sums).

Shield layers: ONE circuit per layer, holding both its faces (left and
right of the column are the same foil in 3D), 0 A, in one of two modes:
  * "open" (default) -- a slit foil, as real screens are: SERIES circuit,
    left face +1 turn, right face -1, current 0 -> zero net current in each
    face; FEMM's circuit voltage is then the EMF across the slit. Eddy
    currents still circulate WITHIN each face's thickness.
  * "shorted" -- a closed foil, i.e. a shorted turn: PARALLEL circuit,
    total current 0. Both faces get the same voltage gradient (no EMF
    applied round the loop = short circuit) and their currents must cancel,
    so the induced loop current flows up one face and back down the other.

Results
-------
  * each winding circuit: current, voltage, flux linkage, apparent
    impedance Z = V/I (= R + j*omega*L, with the other winding's mutual
    contribution included), power 0.5*Re(V*conj(I));
  * each shield face: eddy-current loss (FEMM block integral 4, W) and its
    total current (should be ~0, the open-foil constraint), plus the total
    loss per layer;
  * total magnetic energy;
  * --compare: the same solve WITHOUT the shields first, then the change.

Axisymmetric option (--axi)
---------------------------
The same front cut, solved as an AXISYMMETRIC problem about the column's
axis (x = centre of the windings), COLUMN ONLY: the yokes and the outer
column are not modelled. The domain is limited in height to the column
(between the yoke faces) and runs from the axis to the outer column's
inner face. Its top and bottom ENDS carry an "ideal iron" boundary --
homogeneous Neumann, H tangential = 0 -- so the flux leaving the column
ends crosses them at right angles as into infinitely permeable iron; the
outer side is A = 0 (no iron: the flux returns through the window air), or
ideal iron too with --outer-bc neumann. The column
keeps its material and air gap. Coordinates: axis r = 0, middle of the
column y = 0. Every ring face is then a
full circular turn round the column (+1 turn), every shield layer a closed
cylinder round it: "shorted" = no circuit (the induced current goes freely
round the cylinder), "open" = series 0 A circuit (slit: no net current
round it; FEMM's circuit voltage is the slit voltage). Results (Z, L,
losses, energy) are then for the whole revolution, not per depth.

Amplitudes are PEAK values (FEMM's convention); losses are time averages.
2D planar: one cross-section extruded over config.col_depth.

Requires: Windows + FEMM (C:\\femm42) + `pip install pyfemm`.
"""

# Cap OpenBLAS threads BEFORE numpy/netgen load (see sim_electrostatic.py).
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "8")

import cmath
import collections
import contextlib
import io
import math
import re
import shutil
import sys

import numpy as np
import femm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sim_current_flow as cf  # noqa: E402
import sim_electrostatic as es  # noqa: E402

sys.path.append(es.PROJECT_DIR)
import config  # noqa: E402
import project_paths as pp  # noqa: E402

WORK_DIR = os.path.join(os.environ.get("LOCALAPPDATA", "C:\\"), "femm_magnetic_shield")
WORK_FEM = os.path.join(WORK_DIR, "magnetic_shield.fem").replace("\\", "/")
OUTPUT_FEM = os.path.join(pp.output_dir(pp.femm_dir()), "magnetic_shield.fem")

UNITS = "millimeters"
PROBTYPE = "planar"
PRECISION = 1e-8
MINANGLE = 30
ACSOLVER = 0

MAGNETIC_KINDS = ("primary", "secondary", "core", "shield")
PLOT_TYPES = {"B": "bmag", "J": "jmag"}


def phasor(amplitude, phase_deg):
    return complex(cmath.rect(float(amplitude), math.radians(float(phase_deg))))


def magnetic_regions(shields):
    """Front-view cut with the shield layers placed exactly as the current
    flow tab does, then reduced to what matters magnetically."""
    z = es.cut_plane_z()
    regions = cf.cut_regions(cf.STEP_FILE, z)
    by_kind = collections.Counter(r["kind"] for r in regions)
    if not by_kind["primary"] or not by_kind["secondary"]:
        raise ValueError(f"No primary/secondary regions at z={z:g} mm -- wrong STEP file?")
    layers = []
    if shields:
        print("Shield layers:")
        # add_shields() reports eps_r and the top-edge voltage, which mean
        # nothing magnetically: show mu_r instead.
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            regions, layers = cf.add_shields(regions, shields, z)
        for line in buf.getvalue().splitlines():
            m = re.match(r"\s*(shield_(primary|secondary)\S*)", line)
            if m:
                mu = float(shields[m.group(2)].get("mu_r", 1.0))
                line = re.sub(r", eps_r = .*$", f", mu_r = {mu:g}", line)
            print(line)
        for layer in layers:
            layer["mu_r"] = float(shields[layer["winding"]].get("mu_r", 1.0))
    kept = [r for r in regions if r["kind"] in MAGNETIC_KINDS]
    print(f"Front view z = {z:g} mm: " + ", ".join(
        f"{k} {v}" for k, v in sorted(collections.Counter(r["kind"] for r in kept).items()))
        + "  (insulators = air magnetically, not drawn)")
    return kept, layers


def _snap(v, candidates):
    c = np.asarray(candidates, float)
    return float(c[np.argmin(np.abs(c - v))])


def to_axisymmetric(regions):
    """Axisymmetric model of the COLUMN only (no yokes, no outer column).

    From the front cut: the column axis is the middle of the windings; the
    window is found from the core outline (the gap between the yokes just
    outside the column, and the outer column's inner face). Kept: the part
    of the core inside the column between the yoke faces (with its air
    gap), the rings and the shield layers -- all on the r > 0 side.
    Coordinates are shifted so the axis is r = 0 and the middle of the
    column is y = 0. Returns (regions, domain) with domain = {"r_out",
    "y_bot", "y_top"}: the window rectangle that build_model() closes with
    the "ideal iron" (homogeneous Neumann) boundary."""
    from matplotlib.path import Path

    z = es.cut_plane_z()
    core = [r for r in regions if r["kind"] == "core"]
    cpts = np.vstack([p for r in core for p in [r["outer"]] + list(r["holes"])])
    xmin, xmax = float(cpts[:, 0].min()), float(cpts[:, 0].max())
    ymin, ymax = float(cpts[:, 1].min()), float(cpts[:, 1].max())
    # The FIRST column (the core starts with it at its left edge, col_width
    # wide in both geometry builders); its axis is the axis of revolution.
    # Not the windings' centre: with a winding on the second column too,
    # the turns span both columns.
    x_axis = xmin + 0.5 * float(config.col_width)

    def in_core(pts):
        m = np.zeros(len(pts), bool)
        for r in core:
            inside = Path(r["outer"]).contains_points(pts)
            for h in r["holes"]:
                inside &= ~Path(h).contains_points(pts)
            m |= inside
        return m

    def longest_gap(t, covered):
        best, k = None, 0
        while k < len(t):
            if covered[k]:
                k += 1
                continue
            j = k
            while j < len(t) and not covered[j]:
                j += 1
            if k > 0 and j < len(t) and (best is None or t[j - 1] - t[k] > best[1] - best[0]):
                best = (t[k], t[j - 1])
            k = j
        return best

    x_col = _snap(xmin + float(config.col_width), cpts[:, 0])  # column's outer face
    ys = np.linspace(ymin, ymax, 40001)
    win = longest_gap(ys, in_core(np.column_stack([np.full_like(ys, x_col + 0.5), ys])))
    if win is None:
        raise ValueError("axisymmetric: no core window found next to the column.")
    y_bot, y_top = _snap(win[0], cpts[:, 1]), _snap(win[1], cpts[:, 1])
    # Outer column's inner face, probed away from mid-height: the outer
    # column has its own air gap there.
    xs = np.linspace(x_col + 0.5, xmax, 40001)
    hits = []
    for frac in (0.2, 0.35, 0.65, 0.8):
        cov = in_core(np.column_stack([xs, np.full_like(xs, y_bot + frac * (y_top - y_bot))]))
        if cov.any():
            hits.append(xs[int(np.argmax(cov))])
    if not hits:
        raise ValueError("axisymmetric: no outer column found across the window.")
    x_out = _snap(min(hits), cpts[:, 0])
    y_mid = 0.5 * (y_bot + y_top)
    # Only what belongs to the first column: a winding on the second column
    # (left half of the window) cannot be revolved round the first one.
    x_keep = 0.5 * (x_col + x_out)

    column = cf._rect_face((x_axis, y_bot, x_col, y_top), z)

    def shift(poly):
        q = np.asarray(poly, float) - [x_axis, y_mid]
        q[:, 0] = np.where(np.abs(q[:, 0]) < 1e-7, 0.0, q[:, 0])
        return q

    out, dropped = [], []
    for r in regions:
        if r["kind"] == "core":
            pieces = []
            for f in (r["face"] * column).faces:
                q = cf._region(r["name"], r["kind"], r["material"], r["eps_r"], f)
                if q:
                    q.update({k: v for k, v in r.items() if k not in q})
                    pieces.append(q)
        elif x_axis - 1e-7 <= cf._bbox(r["outer"])[0] and cf._bbox(r["outer"])[2] <= x_keep:
            pieces = [r]
        else:
            if cf._bbox(r["outer"])[0] >= x_keep:
                dropped.append(r["name"])
            continue
        for q in pieces:
            q = dict(q)
            q["outer"], q["holes"] = shift(q["outer"]), [shift(h) for h in q["holes"]]
            out.append(q)
    domain = {"r_out": x_out - x_axis, "y_bot": y_bot - y_mid, "y_top": y_top - y_mid}
    n_col = sum(1 for q in out if q["kind"] == "core")
    print(f"Axisymmetric, COLUMN ONLY: axis x = {x_axis:.3f} mm -> r = 0, middle of the column "
          f"y = {y_mid:.3f} mm -> y = 0; column r 0 .. {x_col - x_axis:.3f} mm in {n_col} piece(s) "
          f"(air gap between), window y {domain['y_bot']:.3f} .. {domain['y_top']:.3f} mm, "
          f"outer column face r = {domain['r_out']:.3f} mm"
          + (f"; left out (second column's side of the window): {len(dropped)} region(s)"
             if dropped else ""))
    return out, domain


def _natural(name):
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", name)]


def build_model(regions, I_primary, I_secondary, frequency, core_losses=False, hidden=False,
                abc_shells=7, abc_margin=2.0, ring_circuits=False, shield_mode="open", axi=False,
                domain=None, outer_bc="dirichlet"):
    """Returns {"faces": shield faces, "rings": ring circuit names (empty
    without ring_circuits), "layers": shield layer names, ...}. axi=True:
    regions from to_axisymmetric(), solved as an axisymmetric problem."""
    if shield_mode not in ("open", "shorted"):
        raise ValueError(f"shield_mode must be 'open' or 'shorted', got {shield_mode!r}")
    femm.openfemm(1 if hidden else 0)
    femm.newdocument(0)  # magnetics
    femm.mi_probdef(frequency, UNITS, "axi" if axi else PROBTYPE, PRECISION, config.col_depth,
                    MINANGLE, ACSOLVER)

    polys = [p for r in regions for p in [r["outer"]] + r["holes"]]
    box = None
    if axi:
        if domain is None:
            raise ValueError("axi=True needs the window `domain` from to_axisymmetric()")
        box = np.array([(0.0, domain["y_bot"]), (domain["r_out"], domain["y_bot"]),
                        (domain["r_out"], domain["y_top"]), (0.0, domain["y_top"])])
        polys = polys + [box]
    drawn = set()
    for segs in cf.split_polygon_edges(polys):
        for p0, p1 in segs:
            key = cf._seg_key(p0, p1)
            if key not in drawn:
                drawn.add(key)
                femm.mi_drawline(float(p0[0]), float(p0[1]), float(p1[0]), float(p1[1]))

    # mi_addmaterial(name, mu_x, mu_y, H_c, J, Cduct[MS/m], Lam_d[mm], Phi_hmax,
    #                Lam_fill, LamType, Phi_hx, Phi_hy, NStrands, WireD[mm])
    femm.mi_addmaterial("air", 1, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0)
    for key, mat in (("ringp", "ringp_litz"), ("rings", "rings_litz")):
        litz = config.MATERIALS[key]["litz"]
        femm.mi_addmaterial(mat, 1, 1, 0, 0, config.MATERIALS[key]["ngsolve"]["sigma"] / 1e6, 0, 0,
                            litz["fill_factor"], 5, 0, 0,
                            litz["n_strands"], litz["strand_diameter_m"] * 1000.0)
    core_ac = config.MATERIALS["Core"]["ac"]
    femm.mi_addmaterial("core_ac", core_ac["mu_r"], core_ac["mu_r"], 0, 0,
                        core_ac["sigma_ac"] / 1e6 if core_losses else 0,
                        core_ac["lamination_thickness_m"] * 1e3, 0, core_ac["fill_factor"],
                        0, 0, 0, 0, 0)
    shield_mats = {}
    for r in regions:
        if r["kind"] == "shield" and r["material"] not in shield_mats:
            shield_mats[r["material"]] = (r["sigma"], r["mu_r"])
            femm.mi_addmaterial(r["material"], r["mu_r"], r["mu_r"], 0, 0, r["sigma"] / 1e6,
                                0, 0, 1, 0, 0, 0, 0, 0)

    ring_names = sorted({r["name"] for r in regions if r["kind"] in ("primary", "secondary")},
                        key=_natural)
    if ring_circuits:
        for name in ring_names:
            femm.mi_addcircprop(name, I_primary if es.kind_of(name) == "primary" else I_secondary, 1)
    else:
        femm.mi_addcircprop("primary", I_primary, 1)
        femm.mi_addcircprop("secondary", I_secondary, 1)
    layer_names = sorted({r["conductor"] for r in regions if r["kind"] == "shield"})
    # Planar: 1 = series (open foil), 0 = parallel (shorted loop), both 0 A.
    # Axisymmetric: a layer is a closed cylinder already -- shorted = no
    # circuit at all, open = series 0 A (no net current round it).
    layer_circuits = not (axi and shield_mode == "shorted")
    if layer_circuits:
        for name in layer_names:
            femm.mi_addcircprop(name, 0, 0 if shield_mode == "shorted" else 1)

    labels = {id(r): es.interior_point(r) for r in regions}
    # Left face of each ring +1, right face -1 (see module docstring).
    ring_faces = collections.defaultdict(list)
    for r in regions:
        if r["kind"] in ("primary", "secondary"):
            ring_faces[r["name"]].append(r)
    turns = {}
    for faces in ring_faces.values():
        for i, r in enumerate(sorted(faces, key=lambda f: labels[id(f)][0])):
            turns[id(r)] = 1 if i % 2 == 0 else -1
    # Same rule for each shield layer's two faces (series / open mode).
    layer_faces = collections.defaultdict(list)
    for r in regions:
        if r["kind"] == "shield":
            layer_faces[r["conductor"]].append(r)
    for faces in layer_faces.values():
        for i, r in enumerate(sorted(faces, key=lambda f: labels[id(f)][0])):
            turns[id(r)] = 1 if i % 2 == 0 else -1
    if axi:  # one face per ring / layer, each a full turn round the axis
        turns = {k: 1 for k in turns}

    shield_faces = []
    for r in regions:
        x, y = labels[id(r)]
        r["label"] = (x, y)
        femm.mi_addblocklabel(x, y)
        femm.mi_selectlabel(x, y)
        if r["kind"] in ("primary", "secondary"):
            mat = "ringp_litz" if r["kind"] == "primary" else "rings_litz"
            circuit = r["name"] if ring_circuits else r["kind"]
            femm.mi_setblockprop(mat, 1, 0, circuit, 0, 1 if r["kind"] == "primary" else 2,
                                 turns[id(r)])
        elif r["kind"] == "core":
            femm.mi_setblockprop("core_ac", 1, 0, "<None>", 0, 3, 0)
        else:  # shield face, in its layer's circuit
            r["turns"] = 1 if shield_mode == "shorted" else turns[id(r)]
            femm.mi_setblockprop(r["material"], 1, 0, r["conductor"] if layer_circuits else "<None>",
                                 0, 10, r["turns"] if layer_circuits else 0)
            shield_faces.append(r)
        femm.mi_clearselected()

    if axi:
        # Window air: one region, inside the box, outside everything else.
        air = es.interior_point({"name": "window air", "outer": box,
                                 "holes": [r["outer"] for r in regions]}, grid_n=80)
    else:
        air = es.auto_air_point(regions)
    femm.mi_addblocklabel(*air)
    femm.mi_selectlabel(*air)
    femm.mi_setblockprop("air", 1, 0, "<None>", 0, 0, 0)
    femm.mi_clearselected()

    if axi:
        # The domain is limited in height to the column. Its two ENDS (top
        # and bottom, the yoke faces) are "ideal iron": homogeneous Neumann
        # (mixed BC with c0 = c1 = 0), H tangential = 0 -- the flux leaving
        # the column ends crosses them at right angles. The outer side
        # (r = r_out): outer_bc "dirichlet" (default) = A = 0, no iron there,
        # the flux cannot cross it and returns through the window air;
        # "neumann" = ideal iron too (an ideal outer column). The axis r = 0
        # needs nothing.
        if outer_bc not in ("dirichlet", "neumann"):
            raise ValueError(f"outer_bc must be 'dirichlet' or 'neumann', got {outer_bc!r}")
        femm.mi_addboundprop("ideal_iron", 0, 0, 0, 0, 0, 0, 0, 0, 2, 0, 0)
        femm.mi_addboundprop("A_zero", 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)
        counts = collections.Counter()
        for p0, p1 in cf.split_polygon_edges(polys)[-1]:
            if abs(p0[0]) < 1e-9 and abs(p1[0]) < 1e-9:
                continue  # on the axis
            on_end = (abs(p0[1] - p1[1]) < 1e-9 and
                      min(abs(p0[1] - domain["y_bot"]), abs(p0[1] - domain["y_top"])) < 1e-9)
            prop = "ideal_iron" if on_end or outer_bc == "neumann" else "A_zero"
            femm.mi_clearselected()
            femm.mi_selectsegment((p0[0] + p1[0]) / 2.0, (p0[1] + p1[1]) / 2.0)
            femm.mi_setsegmentprop(prop, 0, 1, 0, 0)
            counts["ends" if on_end else "outer"] += 1
        femm.mi_clearselected()
        print(f"  boundary: domain r 0 .. {domain['r_out']:.3f}, y {domain['y_bot']:.3f} .. "
              f"{domain['y_top']:.3f} mm (height = column); top/bottom ends = ideal iron "
              f"(Neumann, {counts['ends']} segment(s)); outer side r = {domain['r_out']:.3f} = "
              + ("ideal iron (Neumann)" if outer_bc == "neumann" else "A = 0 (Dirichlet: no outer iron)")
              + "; axis r = 0")
    else:
        pts = np.vstack([r["outer"] for r in regions])
        cx, cy = (pts[:, 0].min() + pts[:, 0].max()) / 2, (pts[:, 1].min() + pts[:, 1].max()) / 2
        radius = abc_margin * float(np.max(np.linalg.norm(pts - [cx, cy], axis=1)))
        femm.mi_makeABC(abc_shells, radius, cx, cy, 0)

    os.makedirs(WORK_DIR, exist_ok=True)
    femm.mi_saveas(WORK_FEM)
    print(f"Model: {len(drawn)} segments, {len(regions)} blocks, f = {frequency:g} Hz, "
          + ("AXISYMMETRIC about the column axis" if axi else f"planar, depth {config.col_depth:g} mm")
          + f" -> {WORK_FEM}")
    print("  circuits: " + (f"one per ring ({len(ring_names)})" if ring_circuits else "primary, secondary")
          + (f"; shield layers {', '.join(layer_names)} -- "
             + (("SHORTED (closed cylinder, no circuit)" if axi else
                 "SHORTED (parallel, 0 A: closed loop)") if shield_mode == "shorted"
                else "OPEN (series, 0 A: slit foil)") if layer_names else ""))
    return {"faces": shield_faces, "rings": ring_names if ring_circuits else [],
            "layers": layer_names, "shield_mode": shield_mode, "layer_circuits": layer_circuits}


def _c(v):
    return complex(v)


def _fmt(z, unit, digits=4):
    z = complex(z)
    if abs(z.imag) <= 1e-12 * max(abs(z.real), 1e-300):
        return f"{z.real:.{digits}g} {unit}"
    return f"{abs(z):.{digits}g} {unit} at {math.degrees(cmath.phase(z)):+.1f} deg"


def solve(frequency, model):
    femm.mi_analyze(0)
    femm.mi_loadsolution()
    out = {"circuits": {}, "faces": {}, "rings": {}, "layers": {},
           "shield_mode": model["shield_mode"]}
    omega = 2 * math.pi * frequency
    for name in model["rings"]:
        I, V, flux = (_c(v) for v in femm.mo_getcircuitproperties(name))
        out["rings"][name] = {"I": I, "V": V, "flux": flux}
    for name in ("primary", "secondary"):
        if model["rings"]:
            # Rings in series: the winding's voltage and flux are the sums.
            mine = [v for n, v in out["rings"].items() if es.kind_of(n) == name]
            I = mine[0]["I"]
            V = sum(v["V"] for v in mine)
            flux = sum(v["flux"] for v in mine)
        else:
            I, V, flux = (_c(v) for v in femm.mo_getcircuitproperties(name))
        rec = {"I": I, "V": V, "flux": flux, "P": 0.5 * (V * I.conjugate()).real}
        if abs(I) > 0:
            Z = V / I
            rec["Z"] = Z
            rec["R"] = Z.real
            rec["L"] = (Z.imag / omega) if omega else (flux / I).real
        out["circuits"][name] = rec
    for r in model["faces"]:
        x, y = r["label"]
        femm.mo_selectblock(x, y)
        loss = _c(femm.mo_blockintegral(4)).real   # resistive (eddy) losses, W
        total_i = _c(femm.mo_blockintegral(7))      # total current, A
        femm.mo_clearblock()
        out["faces"][r["name"]] = {"loss": loss, "I": total_i, "conductor": r["conductor"], "x": x}
    for name in model["layers"]:
        if model.get("layer_circuits", True):
            I, V, flux = (_c(v) for v in femm.mo_getcircuitproperties(name))
        else:
            V = flux = 0j
        faces = sorted((f for f in out["faces"].values() if f["conductor"] == name), key=lambda f: f["x"])
        out["layers"][name] = {"V": V, "flux": flux,
                               # loop current = current up the LEFT face (back down the right)
                               "I_loop": faces[0]["I"] if faces else 0j}
    femm.mo_groupselectblock()
    out["energy"] = _c(femm.mo_blockintegral(2)).real
    femm.mo_clearblock()
    return out


def report(res, title):
    print(f"\n=== {title} ===")
    for name, c in res["circuits"].items():
        line = (f"  {name:<9} I = {_fmt(c['I'], 'A')}   V = {_fmt(c['V'], 'V')}   "
                f"flux = {_fmt(c['flux'], 'Wb')}   P = {c['P']:.4g} W")
        if "Z" in c:
            line += f"\n            Z = V/I = {c['R']:.4g} + j*{c['Z'].imag:.4g} ohm  (L_app = {c['L']:.4g} H)"
        print(line)
    if res["rings"]:
        print("  per ring (own circuit):")
        for name, r in res["rings"].items():
            print(f"    {name:<8} I = {_fmt(r['I'], 'A')}   V = {_fmt(r['V'], 'V')}   "
                  f"flux = {_fmt(r['flux'], 'Wb')}")
    for name, L in res["layers"].items():
        if res["shield_mode"] == "shorted":
            print(f"  {name:<26} SHORTED loop: loop current = {_fmt(L['I_loop'], 'A')}")
        else:
            print(f"  {name:<26} OPEN (slit): voltage across the slit = {_fmt(L['V'], 'V')}")
    per_layer = collections.defaultdict(float)
    for name, f in res["faces"].items():
        per_layer[f["conductor"]] += f["loss"]
        print(f"  {name:<26} eddy loss = {f['loss']:.4g} W   net current = {_fmt(f['I'], 'A')}")
    for layer, loss in per_layer.items():
        print(f"  {layer:<26} TOTAL eddy loss (both faces) = {loss:.4g} W")
    if per_layer:
        print(f"  all shield layers: {sum(per_layer.values()):.4g} W")
    print(f"  magnetic energy (all blocks) = {res['energy']:.4g} J")


def compare(base, shielded):
    print("\n=== effect of the shields (with - without) ===")
    for name in ("primary", "secondary"):
        a, b = base["circuits"][name], shielded["circuits"][name]
        if "Z" in a and "Z" in b:
            dR, dL = b["R"] - a["R"], b["L"] - a["L"]
            print(f"  {name:<9} R: {a['R']:.4g} -> {b['R']:.4g} ohm ({dR:+.4g})   "
                  f"L_app: {a['L']:.4g} -> {b['L']:.4g} H "
                  f"({100 * dL / a['L'] if a['L'] else float('nan'):+.3f} %)")
    print(f"  energy: {base['energy']:.4g} -> {shielded['energy']:.4g} J "
          f"({100 * (shielded['energy'] - base['energy']) / base['energy'] if base['energy'] else float('nan'):+.3f} %)")


def run(I_primary, I_secondary, frequency, shields=None, core_losses=False, compare_without=False,
        plot="B", show_plot=True, keep_open=True, wait=True, hidden=False, ring_circuits=False,
        shield_mode="open", axi=False, outer_bc="dirichlet"):
    print(f"Excitation: primary {_fmt(I_primary, 'A')}, secondary {_fmt(I_secondary, 'A')} "
          f"(peak) at f = {frequency:g} Hz; core "
          + ("LOSSY (config sigma_ac)" if core_losses else "lossless"))
    base = None
    if compare_without and shields:
        regions0, _ = magnetic_regions({})
        dom0 = None
        if axi:
            regions0, dom0 = to_axisymmetric(regions0)
        model0 = build_model(regions0, I_primary, I_secondary, frequency, core_losses, hidden,
                             ring_circuits=ring_circuits, shield_mode=shield_mode, axi=axi,
                             domain=dom0, outer_bc=outer_bc)
        es.confirm_before_solve(f"{len(regions0)} block(s), reference solve WITHOUT shields")
        base = solve(frequency, model0)
        report(base, "without shields")
        femm.closefemm()

    regions, layers = magnetic_regions(shields or {})
    dom = None
    if axi:
        regions, dom = to_axisymmetric(regions)
    model = build_model(regions, I_primary, I_secondary, frequency, core_losses, hidden,
                        ring_circuits=ring_circuits, shield_mode=shield_mode, axi=axi, domain=dom,
                        outer_bc=outer_bc)
    es.confirm_before_solve(f"{len(regions)} block(s), {len(model['faces'])} shield face(s)")
    res = solve(frequency, model)
    report(res, "with shields" if shields else "no shields")
    if base is not None:
        compare(base, res)

    if show_plot:
        femm.mo_showdensityplot(1, 0, 0, 0, PLOT_TYPES.get(plot, "bmag"))
        femm.mo_zoomnatural()
        print(f"FEMM is showing the |{plot}| density plot.")
    try:
        os.makedirs(os.path.dirname(OUTPUT_FEM), exist_ok=True)
        for ext in (".fem", ".ans"):
            src = WORK_FEM[:-4] + ext
            if os.path.exists(src):
                shutil.copyfile(src, OUTPUT_FEM[:-4] + ext)
        print(f"Copied model/solution to {OUTPUT_FEM[:-4]}.fem/.ans")
    except OSError as exc:
        print(f"[warn] could not copy the model back: {exc}")

    if not keep_open:
        femm.closefemm()
    elif wait and not hidden:
        try:
            input("\nFEMM is open -- press Enter here to close it and end this script... ")
        except (EOFError, KeyboardInterrupt):
            pass
        femm.closefemm()
    return res


if __name__ == "__main__":
    import argparse

    n1 = int(config.primary_n_turns_total)
    n2 = int(config.secondary_n_turns_total)
    ap = argparse.ArgumentParser(description="FEMM 2D magnetic solve of the front view with shield layers")
    ap.add_argument("--ip", type=float, default=1.0, help="primary current, peak amplitude (A)")
    ap.add_argument("--ip-phase", type=float, default=0.0, help="primary current phase (deg)")
    ap.add_argument("--is", dest="i_s", type=float, default=None,
                    help=f"secondary current, peak amplitude (A); default = ampere-turn balance "
                         f"|ip|*N1/N2 = |ip|*{n1}/{n2}")
    ap.add_argument("--is-phase", type=float, default=180.0, help="secondary current phase (deg)")
    ap.add_argument("--freq", type=float, default=100e3, help="frequency (Hz), 0 = magnetostatic")
    ap.add_argument("--shield-primary", type=float, nargs=3, metavar=("THICK_MM", "SIGMA", "MU_R"),
                    help="primary shield layers: thickness (mm), conductivity (S/m), mu_r")
    ap.add_argument("--shield-secondary", type=float, nargs=3, metavar=("THICK_MM", "SIGMA", "MU_R"),
                    help="secondary shield layers, same three values")
    for flag, what in (("primary-gap", "primary gap layer"), ("primary-inner", "primary inner layer"),
                       ("secondary-gap", "secondary gap layer"),
                       ("secondary-outer", "secondary outer layer")):
        ap.add_argument(f"--d-{flag}", type=float, default=None,
                        help=f"distance (mm) from the winding's copper to the {what}; default = "
                             "the winding's clearance to the primary-secondary insulation face")
    ap.add_argument("--core-losses", action="store_true", help="give the core config's sigma_ac")
    ap.add_argument("--axi", action="store_true",
                    help="axisymmetric about the column axis (right half of the front cut, "
                         "turns and shield layers as loops round the column)")
    ap.add_argument("--outer-bc", choices=("dirichlet", "neumann"), default="dirichlet",
                    help="--axi: outer side of the domain: dirichlet = A = 0, no outer iron "
                         "(default); neumann = ideal iron (an ideal outer column). The top and "
                         "bottom ends of the column are always ideal iron (Neumann).")
    ap.add_argument("--ring-circuits", action="store_true",
                    help="one series circuit per ring (ringp1.., rings1..) instead of one per winding")
    ap.add_argument("--shield-mode", choices=("open", "shorted"), default="open",
                    help="open: slit foil, no loop current (series 0 A circuit per layer, reports "
                         "the slit voltage); shorted: closed loop / shorted turn (parallel 0 A "
                         "circuit per layer, reports the loop current)")
    ap.add_argument("--compare", action="store_true",
                    help="solve without the shields first and print the difference")
    ap.add_argument("--plot", choices=sorted(PLOT_TYPES), default="B", help="density plot: B or J")
    ap.add_argument("--no-plot", action="store_true")
    ap.add_argument("--close", action="store_true", help="close FEMM as soon as the solve finishes")
    ap.add_argument("--no-wait", action="store_true")
    ap.add_argument("--hidden", action="store_true", help="run FEMM minimised")
    args = ap.parse_args()

    i_s = abs(args.ip) * n1 / n2 if args.i_s is None else args.i_s
    shields = {}
    for kind, spec, other in (("primary", args.shield_primary, "inner"),
                              ("secondary", args.shield_secondary, "outer")):
        if spec:
            if spec[0] <= 0 or spec[1] < 0 or spec[2] <= 0:
                raise SystemExit(f"{kind} shield: need thickness > 0, conductivity >= 0, mu_r > 0")
            shields[kind] = {"thickness": spec[0], "sigma": spec[1], "eps_r": 1.0, "mu_r": spec[2],
                             "voltages": {},
                             "distances": {"gap": getattr(args, f"d_{kind}_gap"),
                                           other: getattr(args, f"d_{kind}_{other}")}}

    run(phasor(args.ip, args.ip_phase), phasor(i_s, args.is_phase), args.freq, shields=shields,
        core_losses=args.core_losses, compare_without=args.compare, plot=args.plot,
        show_plot=not args.no_plot, keep_open=not args.close, wait=not args.no_wait,
        hidden=args.hidden, ring_circuits=args.ring_circuits, shield_mode=args.shield_mode,
        axi=args.axi, outer_bc=args.outer_bc)
