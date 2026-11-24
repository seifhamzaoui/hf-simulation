"""
NGSolve WHOLE-WINDING (every primary ring AND every secondary ring in the
actual 3D STEP geometry, not a representative sample) solve for the
two-winding equivalent circuit: self/mutual inductance and the
magnetizing/leakage split, printed to the terminal and saved to
full_winding.mat.

Reuses simulation_ngsolve.py's run_inductance() UNCHANGED -- imported as
`sim` -- i.e. the "normal" NGSolve magnetostatic solve (real, frequency-
independent mu_r, closed-ring/EMF-battery current sources), NOT
simulation_ngsolve_litz.py's complex-permeability/Litz-skin-effect model.
There is therefore no frequency input here: run_inductance()'s material
model has no frequency dependence at all (see its own docstring -- it's a
single lossless curl-curl solve), so what this file reports is the
DC/low-frequency magnetizing and leakage inductance, not an AC value at a
chosen operating frequency. Use simulation_ngsolve_litz.py (or a future
file built on it) if you need frequency-dependent numbers.

run_inductance() already builds the FULL STEP-file geometry (every
primary/secondary ring, glued into one mesh with Core+entrefer+Air) and
solves each ring's own independent unit-current field, and returns the
(N,N) per-ring self/mutual inductance matrix L.

Note that run_inductance() ALSO writes that matrix out (induc.mat for a
full run, induc_test.mat for a test_rings subset) -- every NGSolve stage
here saves what it produces. This file then saves its OWN derived result,
the lumped two-winding equivalent circuit, to full_winding.mat
(full_winding_test.mat for a subset run) alongside it.

Since every ring in a winding is a single physical turn carrying the SAME
current in series, summing the appropriate block of the full per-ring L
matrix gives that winding's own lumped self/mutual inductance directly
(superposition of flux linkage):
    Lp = sum over (i,j) both primary   of L[i,j]
    Ls = sum over (i,j) both secondary of L[i,j]
    M  = sum over (i primary, j secondary) of L[i,j]

Magnetizing/leakage split -- the standard "cantilever"/L-model two-winding
equivalent circuit, needing no assumption beyond the raw (Lp, Ls, M)
triple itself (no turns-ratio input required):
    k              = M / sqrt(Lp * Ls)                   (coupling coefficient)
    Lmag_primary   = M**2 / Ls      (shunt magnetizing branch, ref. primary)
    Lleak_primary  = Lp - Lmag_primary  = Lp*(1 - k**2)   (total series leakage,
                                            ref. primary -- what a secondary-
                                            shorted test would measure)
Secondary-referred equivalents (Lmag_secondary = M**2/Lp, Lleak_secondary =
Ls - Lmag_secondary) are also reported.

*** ABSOLUTE-SCALE CAVEAT (inherited from run_inductance()) ***
run_inductance()'s own docstring documents a reproducible ~2.1-2.3x gap
vs Q3D's absolute self-inductance for a lone ring against the real core
(mesh-converged, not a discretization artifact -- root cause not yet
found). Coupling STRUCTURE is more trustworthy than absolute values here;
treat Lp/Ls/M/Lmag/Lleak with that in mind.

*** COST WARNING -- read before running the full (test_rings=None) case ***
This activates every ring in the model (config.py's primary_n_turns_total +
secondary_n_turns_total, 17+43=60 by default) in ONE shared mesh/
factorization -- see run_inductance()'s own docstring for the same
warning (order=2 at default mesh sizes was already observed to exhaust
16GB RAM for a SINGLE ring; a 60-ring mesh multiplies element count/DOF
well beyond that). Pass test_rings=[...] (a plain list of ring names,
e.g. ["ringp1", "rings1"]) for a fast smoke test on a handful of rings
before attempting the full run, and/or coarsen core_maxh/ring_maxh/
battery_maxh/air_maxh/entrefer_solid_maxh (forwarded straight through to
run_inductance()) if the full run doesn't fit.
"""

import os

import numpy as np
from scipy.io import savemat

import simulation_ngsolve as sim
import project_paths as pp


def run_full_winding(test_rings=None, **inductance_kwargs):
    """test_rings: pass a list of ring names (e.g. ["ringp1", "rings1"]) to
    solve only those rings instead of every ring in the model -- a fast
    smoke test of this file's block-sum/output before paying for the full
    run (see the COST WARNING above). None (default) activates every
    primary and secondary ring -- the actual "whole winding" result.
    **inductance_kwargs: forwarded to simulation_ngsolve.run_inductance()
    (order, pad, core_maxh, ring_maxh, battery_maxh, air_maxh,
    entrefer_maxh, entrefer_solid_maxh, reg_factor,
    core_fill_factor_aware) -- see that function's docstring."""
    is_full_run = test_rings is None
    print(f"Solving {'EVERY ring (full winding)' if is_full_run else f'{len(test_rings)} ring(s) (TEST subset)'} "
          f"via simulation_ngsolve.run_inductance() (real mu_r, no Litz/skin-effect model)...")

    L, all_ring_names = sim.run_inductance(test_rings=test_rings, **inductance_kwargs)

    is_primary = np.array([name.startswith("ringp") for name in all_ring_names])

    Lp = L[np.ix_(is_primary, is_primary)].sum()
    Ls = L[np.ix_(~is_primary, ~is_primary)].sum()
    M = L[np.ix_(is_primary, ~is_primary)].sum()

    k = M / np.sqrt(Lp * Ls)
    Lmag_primary = M ** 2 / Ls
    Lleak_primary = Lp - Lmag_primary
    Lmag_secondary = M ** 2 / Lp
    Lleak_secondary = Ls - Lmag_secondary

    print(f"Lp (primary self-inductance)   = {Lp * 1e9:.3f} nH  "
          f"({is_primary.sum()} ring(s))")
    print(f"Ls (secondary self-inductance) = {Ls * 1e9:.3f} nH  "
          f"({(~is_primary).sum()} ring(s))")
    print(f"M  (mutual inductance)         = {M * 1e9:.3f} nH")
    print(f"k  (coupling coefficient)      = {k:.5f}")
    print(f"Referred to PRIMARY:   Lmag = {Lmag_primary * 1e9:.3f} nH   Lleak = {Lleak_primary * 1e9:.3f} nH")
    print(f"Referred to SECONDARY: Lmag = {Lmag_secondary * 1e9:.3f} nH   Lleak = {Lleak_secondary * 1e9:.3f} nH")

    results = {
        "Lp_H": Lp, "Ls_H": Ls, "M_H": M, "k_coupling": k,
        "Lmag_primary_H": Lmag_primary, "Lleak_primary_H": Lleak_primary,
        "Lmag_secondary_H": Lmag_secondary, "Lleak_secondary_H": Lleak_secondary,
    }

    # Same convention as every other stage here: a subset run gets its own
    # filename so it can never overwrite the real full-winding result.
    mat_name = "full_winding.mat" if is_full_run else "full_winding_test.mat"
    mat_path = pp.ensure_dir(pp.output_file(sim.MATRIX_DIR, mat_name))
    savemat(mat_path, {
        **{key: np.array([[val]]) for key, val in results.items()},
        "n_primary": np.array([[int(is_primary.sum())]]),
        "n_secondary": np.array([[int((~is_primary).sum())]]),
        "ring_names": np.array(all_ring_names, dtype=object),
    })
    print(f"Saved {mat_path}")
    if not is_full_run:
        print(f"*** Partial run -> {mat_name}, leaving full_winding.mat untouched. ***")

    return results


if __name__ == "__main__":
    run_full_winding()
