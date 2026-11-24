"""
FEMM 2D MAGNETIC per-ring AC/DC ratios: R_ratio and COMPLEX L_ratio for
every ring at every simulated frequency, saved in the same layout as the
existing R_ratio / L_ratio files so the HF model loads them in its ratio
pickers. Each ring gets its OWN ratio (not one value broadcast per winding),
and the imaginary part of L_ratio carries that ring's losses.

Extraction
----------
Every ring is its own FEMM series circuit (same scheme as sim_inductance.py,
same per-face +1/-1 turns rule for a ring's two cut faces). At each frequency
each ring j is driven ALONE at 1 A and every ring i's circuit properties are
read, giving column j of:

    L[i, j] = flux_linkage_i / I_j                (COMPLEX)
    R[i, j] = Re( V_i - j*omega*flux_linkage_i ) / I_j

so that, element by element,  Z = V/I = R + j*omega*L  exactly. R is the part
of the voltage that is not induced (the conductors' own resistive drop); the
eddy losses FEMM computes through a complex permeability -- the litz strands'
skin/proximity homogenisation, and the core's lamination losses when enabled
-- appear as the imaginary part of L (j*omega*(L' - jL'') = omega*L'' +
j*omega*L'), which keeps every loss attached to the flux that causes it.
A DC (f = 0) solve is always done first, so the file starts at the DC values.

Materials (config.MATERIALS)
----------------------------
  * Windings: FEMM's Litz-wire material (LamType=5) with each winding's
    strand diameter / strand count / fill factor / conductivity -- the same
    definition femm/sim_litz_ratio.py uses.
  * Core: FEMM "laminated in-plane" material (LamType=0, Lam_d > 0) with
    config's mu_r, lamination thickness and stacking factor. Its conductivity
    is 0 by default (no core losses, the core is lossless and frequency-
    independent); --core-losses gives it config's sigma_ac, so the lamination
    eddy loss appears in Im(L).

2D planar caveat: the model is one cross-section extruded over
config.col_depth, like sim_inductance.py / sim_litz_ratio.py -- per-that-depth
values, not a 3D integral over the real turn path.

Ratios (DC solve = reference):
    R_ratio[f] = diag( R_ii(f) / R_ii(DC) )          per ring, diagonal --
                 the same layout as R_ratio_ngsolve.mat (a ring's resistive
                 drop needs its own current, so off-diagonal R is ~0)
    L_ratio[f] = L_ij(f) / L_ij(DC)                  element by element,
                 COMPLEX (full matrix, like L_ratio_ngsolve.mat)
In the HF model: R_f = R_ratio * R_dc, L_f = L_ratio * L_dc, i.e. the
frequency dependence found here is transferred onto the 3D DC matrices --
as ratios, the 2D cut's absolute scale cancels out.

Output: <project>/matrices/femm/R_ratio_femm_rings.mat and
L_ratio_femm_rings.mat (*_test.mat for a --test-rings run), rewritten after
EVERY frequency so an interrupted run keeps what it finished. Keys:
"f_<n>kHz" -> (N, N) ratio (including f_0kHz = identity at DC),
"frequencies_hz", "ring_names", "core_losses".

Cost: (F + 1) * N solves -- the estimate is printed after the first solve.

Requires: Windows + FEMM (C:\\femm42) + `pip install pyfemm`.
"""

# Cap OpenBLAS threads BEFORE numpy/netgen/ngsolve load: with its default
# (16 on this PC) OpenBLAS fails to allocate its buffers when NGSolve loads
# ("Memory allocation still failed after 10 retries", exit 0xC0000409);
# 8 is the largest count that works. An OPENBLAS_NUM_THREADS you set wins.
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "8")

import os
import sys
import time

import numpy as np
import femm
from scipy.io import savemat

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sim_electrostatic import (  # noqa: E402
    PROJECT_DIR, cut_plane_z, interior_point, auto_air_point, confirm_before_solve,
)
from sim_inductance import winding_regions  # noqa: E402

sys.path.append(PROJECT_DIR)
import config  # noqa: E402
import project_paths as pp  # noqa: E402

OUT_DIR = os.path.join(pp.femm_dir(), "rl_complex")
MATRIX_OUT_DIR = pp.output_dir(pp.femm_matrix_dir())

UNITS = "millimeters"
PROBTYPE = "planar"
PRECISION = 1e-8
MINANGLE = 30
ACSOLVER = 0  # successive approximation -- matches the other FEMM scripts


def build_model(regions, ring_names, core_losses=False, hidden=False,
                abc_shells=7, abc_margin=2.0):
    """Draws the cut, assigns the Litz and laminated-core materials and gives
    every ring its OWN series circuit (seeded at 0 A). Returns the .fem path."""
    femm.openfemm(1 if hidden else 0)
    femm.newdocument(0)  # 0 = magnetics
    femm.mi_probdef(0, UNITS, PROBTYPE, PRECISION, config.col_depth, MINANGLE, ACSOLVER)

    femm.mi_addmaterial("air", 1, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0)
    for mat in ("ringp", "rings"):
        litz = config.MATERIALS[mat]["litz"]
        femm.mi_addmaterial(
            f"{mat}_litz", 1, 1, 0, 0, config.MATERIALS[mat]["ngsolve"]["sigma"] / 1e6, 0, 0,
            litz["fill_factor"], 5, 0, 0, litz["n_strands"], litz["strand_diameter_m"] * 1000.0)
    ac = config.MATERIALS["Core"]["ac"]
    femm.mi_addmaterial(
        "core", ac["mu_r"], ac["mu_r"], 0, 0,
        ac["sigma_ac"] / 1e6 if core_losses else 0,   # Cduct, MS/m: 0 = lossless core
        ac["lamination_thickness_m"] * 1e3,            # Lam_d, mm
        0,                                             # no hysteresis lag
        ac["fill_factor"],                             # stacking factor
        0, 0, 0, 0, 0)                                 # LamType 0: laminated in-plane

    for name in ring_names:
        femm.mi_addcircprop(name, 0.0, 1)  # 1 = series

    for region in regions:
        for poly in [region["outer"]] + region["holes"]:
            for i in range(len(poly)):
                p0, p1 = poly[i], poly[(i + 1) % len(poly)]
                femm.mi_drawline(float(p0[0]), float(p0[1]), float(p1[0]), float(p1[1]))

    # A ring's two cut faces carry opposite currents: +1 on the left face,
    # -1 on the right, sorted by each ring's OWN faces (see sim_inductance.py).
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
            material = "ringp_litz" if region["kind"] == "primary" else "rings_litz"
            femm.mi_setblockprop(material, 1, 0, region["name"], 0, 0, turns_of[id(region)])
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


def _save_ratios(r_path, l_path, freqs, R_all, L_all, ring_names, core_losses):
    """Writes the per-ring R_ratio (diagonal) and complex L_ratio (full) for
    every frequency solved so far, referred to the DC solve (index 0)."""
    R_dc, L_dc = np.diag(R_all[0]), np.real(L_all[0])
    L_dc_safe = np.where(L_dc == 0, 1.0, L_dc)
    r_mats, l_mats = {}, {}
    for f, R, L in zip(freqs, R_all, L_all):
        key = f"f_{f / 1e3:.6g}kHz"
        r_mats[key] = np.diag(np.diag(R) / R_dc)
        l_mats[key] = np.where(L_dc == 0, 1.0, L / L_dc_safe).astype(complex)
    common = {"frequencies_hz": np.asarray(freqs, dtype=float).reshape(1, -1),
              "ring_names": np.array(ring_names, dtype=object),
              "core_losses": int(bool(core_losses))}
    savemat(r_path, {**r_mats, **common})
    savemat(l_path, {**l_mats, **common})


def run_rl_complex(frequencies_hz=None, test_rings=None, core_losses=False, hidden=False):
    """Extracts R(f) and complex L(f) at DC + every frequency (one solve per
    ring per frequency) and saves the per-ring ratios. Returns
    (freqs, R, L, ring_names) -- the raw matrices, SI units."""
    freqs = [0.0] + [float(f) for f in (frequencies_hz if frequencies_hz is not None
                                        else config.sim_frequencies) if float(f) > 0]
    regions, ring_names = winding_regions(test_rings)
    N, F = len(ring_names), len(freqs)
    print(f"Cut plane z = {cut_plane_z():g} mm -> {N} ring(s); "
          f"{F} frequencies (DC + {F - 1}); {F * N} solves; "
          f"core {'LOSSY (lamination sigma from config)' if core_losses else 'lossless'}")

    work_fem = build_model(regions, ring_names, core_losses=core_losses, hidden=hidden)
    print(f"Saved model: {work_fem}")
    confirm_before_solve(f"{N} ring circuit(s), {F * N} solves")

    os.makedirs(MATRIX_OUT_DIR, exist_ok=True)
    suffix = "" if test_rings is None else "_test"
    r_path = os.path.join(MATRIX_OUT_DIR, f"R_ratio_femm_rings{suffix}.mat")
    l_path = os.path.join(MATRIX_OUT_DIR, f"L_ratio_femm_rings{suffix}.mat")
    R_all, L_all = [], []
    t_start, solves_done = time.time(), 0
    for fi, f in enumerate(freqs):
        omega = 2 * np.pi * f
        femm.mi_probdef(f, UNITS, PROBTYPE, PRECISION, config.col_depth, MINANGLE, ACSOLVER)
        V = np.zeros((N, N), dtype=complex)
        lam = np.zeros((N, N), dtype=complex)
        for j, drive in enumerate(ring_names):
            for name in ring_names:
                femm.mi_setcurrent(name, 1.0 if name == drive else 0.0)
            femm.mi_analyze(1)
            femm.mi_loadsolution()
            for i, probe in enumerate(ring_names):
                _I, v, flux = femm.mo_getcircuitproperties(probe)
                V[i, j], lam[i, j] = v, flux  # 1 A drive: per-amp values
            femm.mo_close()
            solves_done += 1
            if solves_done == 1:
                per = time.time() - t_start
                print(f"  first solve took {per:.0f} s -> ~{per * F * N / 60:.0f} min for the "
                      f"whole run (AC solves are usually slower than this DC one)")
        R = np.real(V - 1j * omega * lam)
        L = lam
        # Reciprocity: both matrices are symmetric for a linear passive system;
        # the residual is discretisation error, reported then averaged out.
        asym = np.abs(L - L.T).max() / max(np.abs(L).max(), 1e-30)
        L = 0.5 * (L + L.T)
        R = 0.5 * (R + R.T)
        R_all.append(R)
        L_all.append(L)
        _save_ratios(r_path, l_path, freqs[:fi + 1], R_all, L_all, ring_names, core_losses)
        elapsed = time.time() - t_start
        r_ratio = R[0, 0] / R_all[0][0, 0]
        l_ratio = L[0, 0] / np.real(L_all[0][0, 0])
        print(f"[{fi + 1}/{F}] f={f:g} Hz  ring 1: R_ratio={r_ratio:.4g}  "
              f"L_ratio={l_ratio.real:.5g}{l_ratio.imag:+.3g}j  (asym {asym * 100:.3f}%)  "
              f"{elapsed / 60:.1f} min, ~{elapsed / solves_done * (F * N - solves_done) / 60:.0f} min left")

    femm.closefemm()
    print(f"Saved {r_path} (diagonal R_ratio) and {l_path} (complex L_ratio): "
          f"{F} frequencies, {N}x{N}")
    if test_rings is not None:
        print("*** Partial run -> *_test.mat (the full-winding ratio files are untouched). ***")
    return freqs, np.array(R_all), np.array(L_all), ring_names


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(
        description="FEMM 2D per-ring R_ratio and complex L_ratio (same layout "
                    "as the R_ratio / L_ratio files) for the HF model")
    ap.add_argument("--hidden", action="store_true", help="run FEMM minimised")
    ap.add_argument("--core-losses", action="store_true",
                    help="give the laminations config's sigma_ac (lossy core, loss in Im L)")
    ap.add_argument("--freqs", nargs="+", type=float, metavar="HZ",
                    help="frequencies in Hz (default: config.sim_frequencies); DC is always added")
    ap.add_argument("--test-rings", nargs="+", metavar="RING",
                    help="only these rings -> *_test.mat ratio files")
    args = ap.parse_args()
    run_rl_complex(frequencies_hz=args.freqs, test_rings=args.test_rings,
                   core_losses=args.core_losses, hidden=args.hidden)
