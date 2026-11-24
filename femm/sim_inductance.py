"""
FEMM 2D MAGNETIC self/mutual inductance matrix -- the FEMM counterpart of
simulation_ngsolve.run_inductance().

Produces the same thing that stage does: a full (N,N) matrix whose diagonal
is each ring's self inductance and whose off-diagonal terms are the mutual
inductances between rings, written in the same file layout as induc.mat
("f_<freq>kHz" key, values in nH, plus "frequencies_hz") so the same
downstream consumers (HF_model_ui.py's L-matrix picker,
traitement_inductance.py) can read it unchanged.

What is kept the same as the NGSolve stage
-----------------------------------------
  * Geometry source: the SAME 3D STEP model, cut on the SAME config-tracked
    plane, via sim_electrostatic.cut_regions() -- no geometry is described
    here, so changing turn counts/dimensions in config.py and rebuilding
    flows through automatically, exactly as it does there.
  * One model built ONCE and reused for N excitations. NGSolve assembles and
    factors the curl-curl system once, then does N right-hand-side solves
    (one per ring's own unit current); here the geometry/mesh/materials are
    built once and FEMM re-solves it per energised ring. Either way each
    ring is driven on its own and the whole column of the matrix falls out
    of that one solve.
  * A partial run (test_rings=) writes induc_femm_test.mat, NEVER
    induc_femm.mat -- the same rule run_inductance() enforces, for the same
    reason it documents: a single-ring smoke test once clobbered induc.mat
    with a (1,1) matrix and silently broke every downstream consumer that
    broadcast it against a 60x60.
  * The confirmation gate after the geometry is built and before the solve.

Where it necessarily differs, and why
-------------------------------------
  * 2D planar, not 3D. FEMM solves one cross-section extruded over
    config.col_depth (the same depth sim_electrostatic.py uses), so these
    are per-that-depth values from a plane, not a true 3D integral over the
    real toroidal path. Expect a different absolute scale from the 3D
    stage -- which itself is documented as running ~2.1-2.3x Q3D and has
    never been root-caused, so neither number is an established reference
    for the other.
  * No EMF "battery" sub-region. run_inductance() needs one because driving
    an OPEN ring in a 3D curl-curl solve puts net current flux through the
    conductor boundary, which that operator cannot represent -- hence the
    closed-torus-plus-internal-EMF construction. In a 2D planar model the
    current is out-of-plane by construction and is divergence-free
    automatically, so that whole problem does not arise and FEMM's ordinary
    series-circuit excitation is enough.
  * L from flux linkage, not from the stored-energy integral.
    run_inductance() extracts L_ij = integral(nu*curl(A_i).curl(A_j)); here
    each ring is a FEMM circuit and L_ij = flux_linkage_i / I_j read from
    mo_getcircuitproperties() with only circuit j energised -- the same
    mechanism femm/sim_fem.py and femm/sim_litz_ratio.py already use. The
    two are equivalent for a linear problem; the energy form was not used
    because getting the MUTUAL terms that way needs a solve per PAIR
    (L_ij from W_ij - W_i - W_j), i.e. O(N^2) solves instead of N.
  * No core fill_factor weighting by default. run_inductance() multiplies
    the Core's and entrefer's share of its energy integral by the lamination
    stacking factor as a POST-SOLVE weight; there is no per-region energy
    integral to weight when L comes from a circuit's flux linkage, so the
    equivalent here would have to dilute the core's mu inside the solve
    instead -- a different approximation, which would quietly make the two
    stages non-comparable. core_fill_factor_aware=True does exactly that
    dilution if you want it, and says so when it is on; the default is off,
    leaving the raw config mu_r in play.

Materials come from config.MATERIALS: the core gets its own mu_r as a plain
linear isotropic material (Cduct=0, LamType=0 -- "not laminated"), matching
sim_litz_ratio.py's own choice and for the same reason documented there
(FEMM's directional lamination model assumes an edge-on view of the
laminations, while this cut sees them face-on, and it crashes the solver on
this geometry regardless). The windings are solved at f=0, so their
conductivity is irrelevant to the result and they are plain copper -- no
Litz homogenisation, which only matters once eddy currents do.

Every ring is its own FEMM series circuit, so one ring can be energised at a
time. A ring is a closed loop, so the cut plane gives it TWO faces carrying
current in OPPOSITE directions; both faces go in that ring's circuit with
turns=+1 on the left and turns=-1 on the right, the same rule
sim_litz_ratio.build_model() documents at length -- without it a "ring" is
modelled as two parallel wires carrying current the same way, which is not a
loop and gets the flux linkage wrong.

Requires: Windows + FEMM (C:\\femm42) + `pip install pyfemm`.
"""

# Cap OpenBLAS threads BEFORE numpy/netgen/ngsolve load: with its default
# (16 on this PC) OpenBLAS fails to allocate its buffers when NGSolve loads
# ("Memory allocation still failed after 10 retries", exit 0xC0000409);
# 8 is the largest count that works. An OPENBLAS_NUM_THREADS you set wins.
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "8")

import os
import re
import sys

import numpy as np
import femm
from scipy.io import savemat

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sim_electrostatic import (  # noqa: E402
    PROJECT_DIR, STEP_FILE, cut_plane_z, cut_regions, interior_point, auto_air_point,
    confirm_before_solve,
)

sys.path.append(PROJECT_DIR)
import config  # noqa: E402
import project_paths as pp  # noqa: E402

# Scratch .fem/.ans working files vs the real .mat result -- same split
# sim_litz_ratio.py uses, so a selected project keeps its own of each.
OUT_DIR = os.path.join(pp.femm_dir(), "inductance")
MATRIX_OUT_DIR = pp.output_dir(pp.femm_matrix_dir())

UNITS = "millimeters"
PROBTYPE = "planar"
PRECISION = 1e-8
MINANGLE = 30
ACSOLVER = 0  # successive approximation -- matches sim_fem.py / sim_litz_ratio.py


def _natural_sort_key(s):
    """'rings10' after 'rings9', not after 'rings1'. Reimplemented rather
    than imported from simulation_ngsolve, which pulls in the whole NGSolve
    solver stack at import time (see sim_electrostatic.py's note on that)."""
    return [int(c) if c.isdigit() else c.lower() for c in re.split(r"(\d+)", s)]


def winding_regions(test_rings=None):
    """The cut's conductor and core regions, plus the naturally-sorted ring
    names taken from the regions THEMSELVES rather than rebuilt from config's
    turn counts -- so this cannot drift out of step with a STEP file that was
    generated from different settings.

    test_rings keeps only those rings (plus the core), the fast smoke-test
    path run_inductance(test_rings=[...]) offers."""
    regions = [r for r in cut_regions(STEP_FILE) if r["kind"] in ("primary", "secondary", "core")]
    if test_rings is not None:
        wanted = set(test_rings)
        found = {r["name"] for r in regions if r["kind"] in ("primary", "secondary")}
        missing = wanted - found
        if missing:
            raise ValueError(
                f"test_rings not present at the cut plane (z={cut_plane_z():g} mm): "
                f"{sorted(missing)}")
        regions = [r for r in regions
                   if r["kind"] == "core" or r["name"] in wanted]

    primary = sorted({r["name"] for r in regions if r["kind"] == "primary"}, key=_natural_sort_key)
    secondary = sorted({r["name"] for r in regions if r["kind"] == "secondary"}, key=_natural_sort_key)
    ring_names = primary + secondary
    if not ring_names:
        raise ValueError(
            f"No ringp*/rings* regions at z={cut_plane_z():g} mm in "
            f"{os.path.basename(STEP_FILE)} -- wrong plane or wrong STEP file.")
    return regions, ring_names


def build_model(regions, ring_names, hidden=False, abc_shells=7, abc_margin=2.0,
                core_fill_factor_aware=False):
    """Draws the cut, assigns materials, and gives every ring its OWN series
    circuit (seeded at 0 A) so run_inductance() can energise one at a time.
    Returns the saved .fem path."""
    femm.openfemm(1 if hidden else 0)
    femm.newdocument(0)  # 0 = magnetics
    femm.mi_probdef(0, UNITS, PROBTYPE, PRECISION, config.col_depth, MINANGLE, ACSOLVER)

    core_mu_r = config.MATERIALS["Core"]["ngsolve"]["mu_r"]
    if core_fill_factor_aware:
        # Standard stacking-factor homogenisation, applied INSIDE the solve --
        # deliberately NOT what run_inductance() does (post-solve energy
        # weight), so this is off by default; see the module docstring.
        fill = config.MATERIALS["Core"]["ac"]["fill_factor"]
        core_mu_r = 1.0 + fill * (core_mu_r - 1.0)
        print(f"  core mu_r diluted by stacking fill_factor={fill:g} -> {core_mu_r:.1f} "
              f"(differs from the NGSolve stage's post-solve weighting)")

    femm.mi_addmaterial("air", 1, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0)
    femm.mi_addmaterial("copper", 1, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0)
    femm.mi_addmaterial("core", core_mu_r, core_mu_r, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0)

    for name in ring_names:
        femm.mi_addcircprop(name, 0.0, 1)  # 1 = series

    for region in regions:
        for poly in [region["outer"]] + region["holes"]:
            for i in range(len(poly)):
                p0, p1 = poly[i], poly[(i + 1) % len(poly)]
                femm.mi_drawline(float(p0[0]), float(p0[1]), float(p1[0]), float(p1[1]))

    # Opposite current directions on a ring's two cut faces -- see the module
    # docstring and sim_litz_ratio.build_model()'s own long note. Sorted by
    # each ring's OWN faces, never a global reference x.
    interior_of = {id(r): interior_point(r) for r in regions}
    faces_by_ring = {}
    for region in regions:
        if region["kind"] in ("primary", "secondary"):
            faces_by_ring.setdefault(region["name"], []).append(region)
    turns_of = {}
    for faces in faces_by_ring.values():
        for i, r in enumerate(sorted(faces, key=lambda r: interior_of[id(r)][0])):
            turns_of[id(r)] = 1 if i % 2 == 0 else -1

    for region in regions:
        label = interior_of[id(region)]
        femm.mi_addblocklabel(*label)
        femm.mi_selectlabel(*label)
        if region["kind"] == "core":
            femm.mi_setblockprop("core", 1, 0, "<None>", 0, 0, 0)
        else:
            femm.mi_setblockprop("copper", 1, 0, region["name"], 0, 0, turns_of[id(region)])
        femm.mi_clearselected()

    air_label = auto_air_point(regions)
    femm.mi_addblocklabel(*air_label)
    femm.mi_selectlabel(*air_label)
    femm.mi_setblockprop("air", 1, 0, "<None>", 0, 0, 0)
    femm.mi_clearselected()

    pts = np.vstack([r["outer"] for r in regions])
    cx, cy = (pts[:, 0].min() + pts[:, 0].max()) / 2, (pts[:, 1].min() + pts[:, 1].max()) / 2
    radius = abc_margin * float(np.max(np.linalg.norm(pts - [cx, cy], axis=1)))
    femm.mi_makeABC(abc_shells, radius, cx, cy, 0)

    os.makedirs(OUT_DIR, exist_ok=True)
    work_fem = os.path.join(OUT_DIR, "_work.fem").replace("\\", "/")
    femm.mi_saveas(work_fem)
    return work_fem


def run_inductance(test_rings=None, hidden=False, keep_open=False,
                   core_fill_factor_aware=False):
    """Solves once per ring with that ring alone carrying 1 A, reading every
    ring's flux linkage each time, so column j of L comes out of solve j:
    L[i][j] = flux_linkage_i / I_j.

    Returns (L, ring_names) with L in HENRIES; the saved .mat holds nH, the
    unit induc.mat already stores."""
    regions, ring_names = winding_regions(test_rings)
    n_core = sum(1 for r in regions if r["kind"] == "core")
    N = len(ring_names)
    print(f"Cut plane z = {cut_plane_z():g} mm -> {len(regions)} region(s): "
          f"{N} ring(s) ({len(regions) - n_core} face(s)) + {n_core} core face(s)")

    work_fem = build_model(regions, ring_names, hidden=hidden,
                           core_fill_factor_aware=core_fill_factor_aware)
    print(f"Saved model: {work_fem}")
    confirm_before_solve(f"{len(regions)} region(s), {N} ring circuit(s)")

    L = np.zeros((N, N))
    for j, drive in enumerate(ring_names):
        for name in ring_names:
            femm.mi_setcurrent(name, 1.0 if name == drive else 0.0)
        femm.mi_analyze(1)
        femm.mi_loadsolution()
        for i, probe in enumerate(ring_names):
            _, _, flux = femm.mo_getcircuitproperties(probe)
            L[i, j] = float(np.real(flux))  # 1 A drive -> L = flux linkage
        femm.mo_close()
        print(f"  {j + 1}/{N} {drive}: self L = {L[j, j] * 1e9:.3f} nH")

    # A reciprocal (linear, passive) system has L symmetric; the residual is
    # pure discretisation error, so it doubles as a solution-quality check
    # rather than something to silently average away unnoticed.
    asym = np.abs(L - L.T).max()
    scale = np.abs(L).max()
    print(f"asymmetry max|L - L.T| = {asym * 1e9:.4g} nH "
          f"({100 * asym / scale if scale else 0:.3f}% of max|L|)")
    L = 0.5 * (L + L.T)

    freq_khz = getattr(config, "min_freq_kHz", 1)
    key = f"f_{freq_khz:.6g}kHz"
    mat_name = "induc_femm.mat" if test_rings is None else "induc_femm_test.mat"
    os.makedirs(MATRIX_OUT_DIR, exist_ok=True)
    out_path = os.path.join(MATRIX_OUT_DIR, mat_name)
    savemat(out_path, {
        key: L * 1e9,  # H -> nH, matching induc.mat's stored convention
        "frequencies_hz": np.array([[freq_khz * 1e3]]),
        "ring_names": np.array(ring_names, dtype=object),
    })
    print(f"Saved {out_path} with key '{key}' ({N}x{N}, nH)")
    if test_rings is not None:
        print(f"*** Partial run ({N} ring(s)) -> {mat_name}, leaving "
              f"induc_femm.mat untouched. ***")

    if not keep_open:
        femm.closefemm()
    return L, ring_names


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(
        description="FEMM 2D magnetic self/mutual inductance matrix, cut from the "
                    "3D STEP model -- the FEMM counterpart of "
                    "simulation_ngsolve.run_inductance()")
    ap.add_argument("--hidden", action="store_true", help="run FEMM minimised")
    ap.add_argument("--keep-open", action="store_true", help="leave FEMM open afterwards")
    ap.add_argument("--test-rings", nargs="+", metavar="RING",
                    help="solve only these rings (e.g. --test-rings ringp1 ringp2); "
                         "writes induc_femm_test.mat instead of induc_femm.mat")
    ap.add_argument("--core-fill-factor", action="store_true",
                    help="dilute the core mu_r by the lamination stacking factor "
                         "(NOT what the NGSolve stage does -- see module docstring)")
    args = ap.parse_args()

    run_inductance(test_rings=args.test_rings, hidden=args.hidden,
                   keep_open=args.keep_open,
                   core_fill_factor_aware=args.core_fill_factor)
