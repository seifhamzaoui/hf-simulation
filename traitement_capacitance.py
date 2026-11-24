"""
Post-processing utilities for computing derived quantities from the
capacitance matrices saved by this project's electrostatic solves
(cap_data.mat and friends) -- the capacitance counterpart of
traitement_inductance.py, with the same file layout and the same
primary-first row ordering (ringp1..Np, then rings1..Ns).

The matrix is in BRANCH (mutual) form, in pF:
  - off-diagonal C[i, j] >= 0 is the capacitance between conductors i and j,
  - diagonal C[k, k] is conductor k's own capacitance to ground/core.
That is the form SWF.create_CK() reads (its nodal diagonal is the row sum),
not the Maxwell form with negative off-diagonals.

Quantities computed:
  - Capacitance between the primary and the secondary winding, each
    winding taken as one equipotential conductor (every turn of it at the
    same potential, as when a winding is shorted on itself): the sum of
    every primary<->secondary branch capacitance.
  - Series (equivalent) capacitance of the primary winding and of the
    secondary winding, by the energy method: with a voltage V across an
    N-turn winding distributed LINEARLY along it (turn k at V*k/N, so V/N
    between adjacent turns -- the distribution the winding's own inductance
    imposes below its first resonance), the electrostatic energy stored
    between that winding's own turns is W = 1/2 * sum_{i<j} C_ij (V_i-V_j)^2,
    and C_series = 2W/V^2 = sum_{i<j} C_ij ((i-j)/N)^2.
    Only the winding's OWN turn-to-turn capacitances count: its capacitance
    to the other winding is C_ps above, and its capacitance to ground
    depends on where the winding is referenced, so neither belongs in a
    two-terminal series capacitance.
"""

import sys

import numpy as np

from traitement_inductance import load_inductance_matrix, primary_secondary_blocks


def load_capacitance_matrix(mat_path, freq_key=None, primary_count=None, secondary_count=None):
    """Loads a capacitance matrix (pF, no re-scaling) from one of this
    project's saved .mat files -- same {"f_<freq>": matrix} layout as the
    inductance files, so the same loader reads it.

    A Q3D capacitance matrix carries one extra leading Core row/column
    ("Core_V" sorts before "ringp*"); when the counts are given and the
    matrix is exactly one larger than their sum, that row is dropped and
    the second return value says so."""
    C = load_inductance_matrix(mat_path, freq_key)
    note = ""
    if primary_count is not None and secondary_count is not None:
        if C.shape[0] == primary_count + secondary_count + 1:
            C = C[1:, 1:]
            note = "leading row/column treated as Core and dropped"
    return C, note


def interwinding_capacitance(Cps_block):
    """Primary<->secondary capacitance with each winding equipotential: the
    sum of every branch capacitance between a primary and a secondary turn."""
    return float(np.sum(Cps_block))


def series_capacitance(C_block):
    """Energy-method series capacitance of one winding (see module note):
    sum over the winding's own turn pairs i<j of C_ij * ((i-j)/N)^2, the
    diagonal (capacitance to ground) left out."""
    N = C_block.shape[0]
    idx = np.arange(N)
    weight = ((idx[:, None] - idx[None, :]) / N) ** 2
    # Symmetric sum over i != j counts every pair twice; the diagonal has
    # weight 0, so it drops out on its own.
    return float(np.sum(C_block * weight) / 2.0)


def summarize_capacitance(mat_path, primary_count, secondary_count, freq_key=None):
    """Prints and returns every derived quantity above for one capacitance
    matrix file (all in pF). primary_count/secondary_count are mandatory --
    see traitement_inductance.primary_secondary_blocks()."""
    C, note = load_capacitance_matrix(mat_path, freq_key, primary_count, secondary_count)
    Cpp, Css, Cps = primary_secondary_blocks(C, primary_count, secondary_count)

    C_ps = interwinding_capacitance(Cps)
    C_P = series_capacitance(Cpp)
    C_S = series_capacitance(Css)

    print(f"--- {mat_path} ---" + (f"  ({note})" if note else ""))
    print(f"Primary <-> secondary (each winding equipotential): C_ps = {C_ps:.4f} pF")
    print(f"Primary  (ringp1..{primary_count}) series capacitance:  C_P  = {C_P:.4f} pF")
    print(f"Secondary (rings1..{secondary_count}) series capacitance: C_S  = {C_S:.4f} pF")
    print()

    return {
        "C_primary_secondary": C_ps,
        "C_primary_series": C_P,
        "C_secondary_series": C_S,
        "note": note,
    }


if __name__ == "__main__":
    if len(sys.argv) != 4:
        raise SystemExit(
            "Usage: python traitement_capacitance.py <mat_path> <primary_count> <secondary_count>\n"
            "  e.g. python traitement_capacitance.py \"./ngsolve matrices/cap_data.mat\" 17 43")
    summarize_capacitance(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))
