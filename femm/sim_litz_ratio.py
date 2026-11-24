"""
FEMM 2D MAGNETIC reimplementation of simulation_ngsolve_litz_ratio.py's
"litz ratio" methodology, adapted to the FULL winding rather than a
representative sample: AC/DC resistance and inductance ratios for the
ENTIRE primary and secondary windings (every ringp*/rings* turn, config's
own N1+N2 total), swept over config.sim_frequencies.

The NGSolve reference samples a handful of turns (config's
LITZ_RATIO_SAMPLE_COUNT_PRIMARY / _SECONDARY) and broadcasts that one
ratio across every row of the full (N,N) output matrix, because meshing
all 60 turns in a 3D solve is expensive. That reason does not apply here:
FEMM's 2D planar magnetics mesh of the WHOLE winding cross-section (all
60 rings + core, still a small 2D mesh) is cheap, so there is no need to
sample and extrapolate -- every ring is driven and meshed directly, and
the reported Rdc/Rac/Ldc/Lac are each winding's REAL aggregate value, not
an assumption that one sampled turn represents the whole stack.

Geometry comes from transformer_model.step the same way
femm/sim_electrostatic.py's does: cut_regions() there is reused directly
(cutting the plane z = cut_plane_z(), config-tracked, not hardcoded), so
this file draws no geometry of its own. EVERY ringp*/rings* region plus
the core is kept from that cut (see winding_regions()).

Unlike sim_electrostatic.py, the magnetic dielectrics (pinsulator,
sinsulator, primary_secondary_insulation, entrefer) carry NO distinguishing
property here -- they are all mu_r=1, non-conductive, so magnetically
indistinguishable from air. They are dropped from the geometry entirely
(not merged-if-mu_r==1 like the electrostatic script's entrefer handling;
here EVERY dielectric qualifies), which also means conductor outlines
never need deduplicating against an insulator's hole boundary the way the
electrostatic script's shared-segment handling does -- rings and core are
the only material regions drawn, and none of them touch each other.

Materials come from config.MATERIALS, adapted to FEMM's native magnetics
model rather than hand-derived complex numbers:

  Windings (ringp/rings): FEMM's own "Litz wire" material type (LamType=5)
  with NStrands/WireD/Lam_fill taken directly from config's ...["litz"]
  sub-dict. This is FEMM's built-in per-strand skin/proximity-effect
  homogenization (same physics as simulation_ngsolve_litz.py's
  complex_mu_litz() Bessel-function formula, computed natively by FEMM's
  own solver instead of a hand-rolled complex permeability) -- so unlike
  the ngsolve port, there is no separate strand-level formula to
  reimplement here at all.

  Core: FEMM's own lamination model, "laminated in-plane" (LamType=0
  with a non-zero Lam_d), with config's MATERIALS["Core"]["ac"] relative
  permeability mu_r, lamination thickness lamination_thickness_m (Lam_d)
  and stacking fill_factor (Lam_fill) and conductivity sigma_ac (Cduct):
  the core is LOSSY, its lamination eddy loss computed by FEMM.
  The laminations stack along Z, this planar model's own depth axis, so
  in this cut they lie IN the plane -- exactly the in-plane case, for
  which FEMM homogenises the laminations itself (frequency-dependent
  complex permeability, eddy-current loss in the laminations, stacking
  factor) with no bulk eddy currents across the core. The edge-on types
  (LamType=1/2, stacked along x or y) are the wrong orientation here and
  were found to crash the AC solver on this geometry; LamType=0 solves.
  The core loss is a PARALLEL (flux-driven) loss: read as a series
  Re(V/I) it dominated R by ~2e5 x Rdc at 100 kHz on ABB new. So R and L
  are now split as described below, which keeps that loss in Im(L), attached
  to the flux that causes it, instead of in R.

Modes (command line --injection / --core-losses, or the FEMM tab):

  COMBINED injection (default) -- the LOAD condition: both windings driven
  in ONE solve per frequency, the secondary reversed with ampere-turn
  balance, I_s = -I_p * N1/N2, so the windings see the leakage field they
  see in operation. R = Re(V/I) of each winding: the litz skin/proximity
  loss goes into R_ratio as a SERIES resistance (a loss proportional to I^2,
  which is what litz loss is). Only R_ratio_femm.mat is written -- the
  apparent L under this loading is not a winding inductance. Use it with a
  LOSSLESS core and the HF model's analytic core-loss option. (The negative
  Re(V/I) once seen with this injection came from a LOSSY core: its
  reflected term jw*M*I2/I1 then has a real part; with a lossless core the
  only real part left is the windings' own loss.)

  SEPARATE injection -- described below; complex R and L per winding, both
  R_ratio_femm.mat and L_ratio_femm.mat written.

  --core-losses gives the core config's lamination conductivity (default:
  lossless core).

Circuit setup (SEPARATE) -- each winding is excited on its own,
in two solves per frequency. Solve 1 drives every primary turn in series
(FEMM circuit type 1) with I_primary = 1 A while the secondary circuit
carries 0 A; solve 2 drives the secondary with 1 A and leaves the primary
at 0 A. Each winding's R and L are read from its OWN circuit in the solve
where it is the driven one, so they are that winding's own (isolated)
impedance, not an apparent impedance under load. The idle winding is still
meshed with its Litz material, so the proximity loss the driven winding's
field causes in it, and the core loss, still show up in the driven
circuit's Re(V/I) -- only its CURRENT is zero.

(This replaces an earlier COMBINED injection: both windings driven at once,
secondary reversed with I_secondary = -I_primary * N1/N2. Its V/I is the
reflected impedance jw(L11 + M*I2/I1), which can read below Rdc and was
patched with abs(); separate injection has no such term, so no abs() is
needed and a ratio below 0 would now be a real error, reported as such.)

R / L extraction -- WHOLE WINDING (one aggregate value per winding, no
per-ring breakdown; femm/sim_rl_complex.py is the per-ring version), from
mo_getcircuitproperties() of each circuit in each solve:
    L(f) = flux/I                 COMPLEX: Im(L) = litz proximity + core loss
    R(f) = Re(V - j*omega*flux)/I the conductors' own resistive drop
so Z = V/I = R + j*omega*L exactly. The primary-driven solve also gives the
secondary's flux, so the mutual M(f) = flux_s/I_p is extracted DIRECTLY
(averaged with flux_p/I_s from the other solve -- reciprocity) rather than
assumed as a geometric mean of the two self terms.
Ratios against the DC solve: R_ratio = R(f)/R(DC) (real), L_ratio =
L(f)/L(DC) and M(f)/M(DC) (complex). Load BOTH files in the HF model: with
this split R_ratio stays close to 1 and the AC losses live in Im(L_ratio).

That earlier method (mo_blockintegral type 4, "Resistive losses",
restricted to each winding's own ring blocks) was built specifically to
avoid a known failure mode of V/I under this reversed, ampere-turn-
balanced loading: V/I's real part is the classical "reflected impedance"
Z1_apparent = jw(L11 + M*I2/I1), which CAN legitimately read below Rdc
under an idealized reversed current ratio -- the exact issue
simulation_ngsolve_litz_ratio.py's own docstring documents for its
sample-based approach. Switching to the block-integral method was meant
to sidestep that (a real dissipated power can't be negative) -- but it
produced its own unresolved problems instead: type 4 alone gave
R(100kHz)/Rdc = 0.49 (still impossible, and unchanged by fixing the
per-face turns-sign bug in build_model(), ruling out geometry as the
cause), and combining it with mo_blockintegral type 3 ("Hysteresis
and/or lamination losses", which shares Litz wire's LamType=5 internal
machinery) gave implausibly LARGE ratios instead (~124x for primary,
~6.5x for secondary, at just 100 kHz) -- suggesting a units/parameter
issue in the Litz material setup that was never tracked down. Given
that avenue was inconclusive, R and L here both use the same direct
circuit-query mechanism instead. The reflected-impedance problem that
motivated it is gone with SEPARATE injection (the idle winding carries no
current, so there is no M*I2/I1 term): a ratio below 1 is no longer an
expected artefact.

Ldc/Lac: one aggregate value for the ENTIRE primary circuit and one for
the entire secondary circuit, broadcast to every row of that winding in
the output matrix -- each winding's own self-inductance, from the solve
in which it alone is driven.

Output: femm/litz_ratio/R_ratio_femm.mat and L_ratio_femm.mat, in the
SAME convention as simulation_ngsolve_litz_ratio.py's own
R_ratio_ngsolve.mat / L_ratio_ngsolve.mat (diagonal (N,N) R-ratio per
frequency, full (N,N) L-ratio with geometric-mean primary-secondary
cross terms) -- but in their OWN subfolder rather than overwriting either
of those, or the hand-built femm/R_Ratio.mat / femm/L_Ratio.mat from
sim_fem.py. Both R_ratio_femm.mat's and L_ratio_femm.mat's diagonals are
built from a single per-winding aggregate broadcast to every row of that
winding, with a geometric mean for L's primary-secondary cross (mutual)
entries.

Requires: Windows + FEMM (C:\\femm42) + `pip install pyfemm`.
"""

# Cap OpenBLAS threads BEFORE numpy/netgen/ngsolve load: with its default
# (16 on this PC) OpenBLAS fails to allocate its buffers when NGSolve loads
# ("Memory allocation still failed after 10 retries", exit 0xC0000409);
# 8 is the largest count that works. An OPENBLAS_NUM_THREADS you set wins.
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "8")

import collections
import os
import sys

import numpy as np
import femm
from netgen.occ import OCCGeometry  # noqa: F401 -- imported transitively via sim_electrostatic

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sim_electrostatic import (  # noqa: E402
    PROJECT_DIR, STEP_FILE, cut_plane_z, cut_regions, interior_point, auto_air_point,
    confirm_before_solve,
)

sys.path.append(PROJECT_DIR)
import config  # noqa: E402
import project_paths as pp  # noqa: E402

# Scratch .fem/.ans working files vs the real .mat results: both land in
# femm/litz_ratio with no project selected (exactly as before), and split
# apart into the project's own femm/ and matrices/femm/ when one is.
OUT_DIR = os.path.join(pp.femm_dir(), "litz_ratio")
MATRIX_OUT_DIR = pp.output_dir(pp.femm_matrix_dir())

UNITS = "millimeters"
PROBTYPE = "planar"
PRECISION = 1e-8
MINANGLE = 30
ACSOLVER = 0  # successive approximation -- matches sim_fem.py's own choice


# ----------------------------------------------------------------------
# Geometry -- reuses sim_electrostatic.cut_regions(), keeps every ring
# (primary + secondary) plus the core; drops the magnetically-inert
# dielectrics (see module docstring).
# ----------------------------------------------------------------------
def winding_regions(primary_names, secondary_names):
    all_regions = cut_regions(STEP_FILE)
    kept = [r for r in all_regions if r["kind"] in ("primary", "secondary", "core")]
    found_p = {r["name"] for r in kept if r["kind"] == "primary"}
    found_s = {r["name"] for r in kept if r["kind"] == "secondary"}
    missing_p = set(primary_names) - found_p
    missing_s = set(secondary_names) - found_s
    if missing_p or missing_s:
        raise ValueError(
            f"ring(s) present in config.py but not found at the cut plane "
            f"(z={cut_plane_z():g} mm): primary={sorted(missing_p)}, "
            f"secondary={sorted(missing_s)} -- geometry/config mismatch, "
            f"rebuild the geometry from the current config.py.")
    return kept


# ----------------------------------------------------------------------
# FEMM model
# ----------------------------------------------------------------------
def build_model(regions, I_primary, I_secondary, hidden=False, abc_shells=7, abc_margin=2.0,
                core_losses=False):
    femm.openfemm(1 if hidden else 0)
    femm.newdocument(0)  # 0 = magnetics
    femm.mi_probdef(0, UNITS, PROBTYPE, PRECISION, config.col_depth, MINANGLE, ACSOLVER)

    ringp_litz = config.MATERIALS["ringp"]["litz"]
    rings_litz = config.MATERIALS["rings"]["litz"]
    ringp_sigma_MSm = config.MATERIALS["ringp"]["ngsolve"]["sigma"] / 1e6
    rings_sigma_MSm = config.MATERIALS["rings"]["ngsolve"]["sigma"] / 1e6

    femm.mi_addmaterial("air", 1, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0)
    femm.mi_addmaterial(
        "ringp_litz", 1, 1, 0, 0, ringp_sigma_MSm, 0, 0,
        ringp_litz["fill_factor"], 5, 0, 0,
        ringp_litz["n_strands"], ringp_litz["strand_diameter_m"] * 1000.0)
    femm.mi_addmaterial(
        "rings_litz", 1, 1, 0, 0, rings_sigma_MSm, 0, 0,
        rings_litz["fill_factor"], 5, 0, 0,
        rings_litz["n_strands"], rings_litz["strand_diameter_m"] * 1000.0)
    # Laminated core, "laminated in-plane" (LamType=0, Lam_d > 0), mu_r and
    # stacking factor from config. core_losses=True also gives it config's
    # conductivity (FEMM then computes the laminations' eddy-current loss);
    # False (default) keeps it lossless -- for use with the HF model's
    # analytic core-loss option, so the core loss is not counted twice.
    core_ac = config.MATERIALS["Core"]["ac"]
    femm.mi_addmaterial(
        "core_ac", core_ac["mu_r"], core_ac["mu_r"], 0, 0,
        core_ac["sigma_ac"] / 1e6 if core_losses else 0,   # Cduct, MS/m (0 = lossless)
        core_ac["lamination_thickness_m"] * 1e3,   # Lam_d, mm
        0,                                         # Phi_hmax: no hysteresis lag
        core_ac["fill_factor"],                    # Lam_fill: stacking factor
        0, 0, 0, 0, 0)                             # LamType 0: laminated in-plane

    femm.mi_addcircprop("primary", I_primary, 1)   # 1 = series
    femm.mi_addcircprop("secondary", I_secondary, 1)

    for region in regions:
        for poly in [region["outer"]] + region["holes"]:
            for i in range(len(poly)):
                p0, p1 = poly[i], poly[(i + 1) % len(poly)]
                femm.mi_drawline(float(p0[0]), float(p0[1]), float(p1[0]), float(p1[1]))

    # A ring is a closed loop, so cutting it with a plane yields TWO faces
    # (near/far side of the loop) carrying current in OPPOSITE directions
    # -- into vs out of the page. Assigning both faces turns=+1 (as if
    # they were two independent straight wires both carrying current the
    # same way) is wrong: it is not what closes a loop. Compare each
    # ring's own two faces by their interior point's x -- the LEFT one
    # (smaller x) gets turns=+1, the RIGHT one (larger x) gets turns=-1.
    # Comparing every ring against only its OWN faces (not a global
    # reference x) is what keeps this consistent across the whole
    # winding: every ring's pair of legs sits at the same two x positions
    # (a stack of turns wound around the same two columns), so the same
    # rule applied ring-by-ring reproduces one consistent rotational
    # current sense turn after turn, exactly like a real series-wound coil.
    interior_of = {id(r): interior_point(r) for r in regions}
    ring_faces = collections.defaultdict(list)
    for region in regions:
        if region["kind"] in ("primary", "secondary"):
            ring_faces[region["name"]].append(region)
    turns_of = {}
    for faces in ring_faces.values():
        faces_sorted = sorted(faces, key=lambda r: interior_of[id(r)][0])
        for i, r in enumerate(faces_sorted):
            turns_of[id(r)] = 1 if i % 2 == 0 else -1

    for region in regions:
        label = interior_of[id(region)]
        femm.mi_addblocklabel(*label)
        femm.mi_selectlabel(*label)
        if region["kind"] == "primary":
            material, circuit = "ringp_litz", "primary"
        elif region["kind"] == "secondary":
            material, circuit = "rings_litz", "secondary"
        elif region["kind"] == "core":
            material, circuit = "core_ac", "<None>"
        else:
            continue  # unreachable -- winding_regions() already filters to these three kinds
        turns = turns_of[id(region)] if circuit != "<None>" else 0
        femm.mi_setblockprop(material, 1, 0, circuit, 0, 0, turns)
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


def run_sweep(frequencies_hz=None, hidden=False, core_losses=False, injection="combined"):
    if injection not in ("combined", "separate"):
        raise ValueError(f"injection must be 'combined' or 'separate', got {injection!r}")
    if frequencies_hz is None:
        frequencies_hz = config.sim_frequencies
    frequencies_hz = list(frequencies_hz)

    N1 = config.primary_turns_per_layer * config.primary_n_layers
    N2 = config.secondary_turns_per_layer * config.secondary_n_layers
    primary_names = [f"ringp{i}" for i in range(1, N1 + 1)]
    secondary_names = [f"rings{i}" for i in range(1, N2 + 1)]
    all_ring_names = primary_names + secondary_names
    is_primary_row = np.array([n.startswith("ringp") for n in all_ring_names])

    regions = winding_regions(primary_names, secondary_names)
    by_kind = collections.Counter(r["kind"] for r in regions)
    print(f"Cut plane z = {cut_plane_z():g} mm -> {len(regions)} region(s), "
          f"FULL winding ({N1} primary + {N2} secondary turns): "
          + ", ".join(f"{k} {v}" for k, v in sorted(by_kind.items())))

    I_drive = 1.0
    I_reversed = -I_drive * N1 / N2
    core_txt = "LOSSY (lamination sigma from config)" if core_losses else "LOSSLESS"
    if injection == "combined":
        print(f"COMBINED injection (load condition): I_p={I_drive:.4g} A, I_s={I_reversed:.4g} A "
              f"(ampere-turn balance), one solve per frequency; R = Re(V/I); core {core_txt}")
    else:
        print(f"SEPARATE injection: {I_drive:.4g} A in one winding, 0 A in the other, two solves "
              f"per frequency; complex L and R; core {core_txt}")

    build_model(regions, I_drive, 0.0, hidden=hidden, core_losses=core_losses)
    confirm_before_solve(f"{len(regions)} region(s), {len(frequencies_hz)} frequenc"
                         f"{'y' if len(frequencies_hz) == 1 else 'ies'} to sweep")

    def _set_freq(freq_hz):
        # The laminated core needs no per-frequency update: FEMM evaluates
        # the lamination model at the frequency set here.
        femm.mi_probdef(freq_hz, UNITS, PROBTYPE, PRECISION, config.col_depth, MINANGLE, ACSOLVER)

    def _solve_combined(freq_hz):
        """Both windings at once, secondary reversed (ampere-turn balance).
        Returns (R_p, R_s) = Re(V/I) of each winding."""
        _set_freq(freq_hz)
        femm.mi_modifycircprop("primary", 1, I_drive)  # prop 1 = total current
        femm.mi_modifycircprop("secondary", 1, I_reversed)
        femm.mi_analyze(1)
        femm.mi_loadsolution()
        I_p, V_p, _ = femm.mo_getcircuitproperties("primary")
        I_s, V_s, _ = femm.mo_getcircuitproperties("secondary")
        return float(np.real(V_p / I_p)), float(np.real(V_s / I_s))

    def _solve_driven(driven, omega):
        """One solve with only `driven` ("primary"/"secondary") carrying
        I_drive and the other circuit at 0 A. Returns (R, L, M) where R and
        the COMPLEX L are the driven winding's own (R = Re(V - jwL)/I,
        L = flux/I) and M = flux_idle/I is the complex mutual."""
        idle = "secondary" if driven == "primary" else "primary"
        femm.mi_modifycircprop(driven, 1, I_drive)  # prop 1 = total current
        femm.mi_modifycircprop(idle, 1, 0.0)
        femm.mi_analyze(1)
        femm.mi_loadsolution()
        I_solved, V, flux = femm.mo_getcircuitproperties(driven)
        _I_idle, _V_idle, flux_idle = femm.mo_getcircuitproperties(idle)
        L = complex(flux / I_solved)
        R = float(np.real(V / I_solved - 1j * omega * L))
        M = complex(flux_idle / I_solved)
        return R, L, M

    def _solve_separate(freq_hz):
        """(R_p, R_s, L_p, L_s, M) at freq_hz: each winding from the solve in
        which it alone is driven; M averaged over both solves (reciprocity)."""
        _set_freq(freq_hz)
        omega = 2 * np.pi * freq_hz
        R_p, L_p, M_ps = _solve_driven("primary", omega)
        R_s, L_s, M_sp = _solve_driven("secondary", omega)
        return R_p, R_s, L_p, L_s, 0.5 * (M_ps + M_sp)

    nf = len(frequencies_hz)
    ratio_R_primary = np.zeros(nf)
    ratio_R_secondary = np.zeros(nf)
    ratio_L_primary = np.ones(nf, dtype=complex)
    ratio_L_secondary = np.ones(nf, dtype=complex)
    ratio_M = np.ones(nf, dtype=complex)
    result = {"frequencies_hz": frequencies_hz, "ring_names": all_ring_names,
              "injection": injection, "core_losses": core_losses}

    print("Solving DC (f=0) baseline...")
    if injection == "combined":
        Rdc_p, Rdc_s = _solve_combined(0.0)
        print(f"Rdc_primary_bundle={Rdc_p:.6g} ohm, Rdc_secondary_bundle={Rdc_s:.6g} ohm")
        for fi, freq_hz in enumerate(frequencies_hz):
            R_p, R_s = _solve_combined(freq_hz)
            ratio_R_primary[fi] = R_p / Rdc_p
            ratio_R_secondary[fi] = R_s / Rdc_s
            if min(ratio_R_primary[fi], ratio_R_secondary[fi]) < 1 - 1e-3:
                print(f"[warn] f={freq_hz:g} Hz: R_ratio below 1 -- with a lossless core this "
                      f"should not happen, check the model")
            print(f"[{fi + 1}/{nf}] f={freq_hz:g} Hz  "
                  f"R_ratio(p,s)=({ratio_R_primary[fi]:.4f}, {ratio_R_secondary[fi]:.4f})")
        result.update(Rdc_primary=Rdc_p, Rdc_secondary=Rdc_s)
    else:
        Rdc_p, Rdc_s, Ldc_p, Ldc_s, Mdc = _solve_separate(0.0)
        Ldc_p, Ldc_s, Mdc = Ldc_p.real, Ldc_s.real, Mdc.real
        print(f"Rdc_primary_bundle={Rdc_p:.6g} ohm, Rdc_secondary_bundle={Rdc_s:.6g} ohm")
        print(f"Ldc_primary_bundle={Ldc_p * 1e9:.2f} nH, Ldc_secondary_bundle={Ldc_s * 1e9:.2f} nH, "
              f"Mdc={Mdc * 1e9:.2f} nH")
        for fi, freq_hz in enumerate(frequencies_hz):
            R_p, R_s, L_p, L_s, M = _solve_separate(freq_hz)
            ratio_R_primary[fi] = R_p / Rdc_p
            ratio_R_secondary[fi] = R_s / Rdc_s
            ratio_L_primary[fi] = L_p / Ldc_p
            ratio_L_secondary[fi] = L_s / Ldc_s
            ratio_M[fi] = M / Mdc
            # A passive winding stores energy (Re L > 0) and dissipates it
            # (Im L <= 0 with e^{jwt} phasors); anything else is a model problem.
            if (min(ratio_R_primary[fi], ratio_R_secondary[fi]) <= 0
                    or min(ratio_L_primary[fi].real, ratio_L_secondary[fi].real) <= 0
                    or max(ratio_L_primary[fi].imag, ratio_L_secondary[fi].imag) > 1e-9):
                print(f"[warn] f={freq_hz:g} Hz: a non-physical ratio -- check the model")
            print(f"[{fi + 1}/{nf}] f={freq_hz:g} Hz  "
                  f"R_ratio(p,s)=({ratio_R_primary[fi]:.4f}, {ratio_R_secondary[fi]:.4f})  "
                  f"L_ratio p={ratio_L_primary[fi].real:.4f}{ratio_L_primary[fi].imag:+.4f}j "
                  f"s={ratio_L_secondary[fi].real:.4f}{ratio_L_secondary[fi].imag:+.4f}j "
                  f"M={ratio_M[fi].real:.4f}{ratio_M[fi].imag:+.4f}j")
        result.update(Rdc_primary=Rdc_p, Rdc_secondary=Rdc_s, Ldc_primary=Ldc_p,
                      Ldc_secondary=Ldc_s, Mdc=Mdc, ratio_L_primary=ratio_L_primary,
                      ratio_L_secondary=ratio_L_secondary, ratio_M=ratio_M)

    femm.closefemm()

    from scipy.io import savemat

    def freq_label(freq_khz):
        return f"{freq_khz:.6g}kHz"

    R_ratio_mats, L_ratio_mats = {}, {}
    for fi, freq_hz in enumerate(frequencies_hz):
        key = f"f_{freq_label(freq_hz / 1e3)}"
        # Whole-winding aggregate broadcast to every row of that winding.
        diag_R = np.where(is_primary_row, ratio_R_primary[fi], ratio_R_secondary[fi])
        R_ratio_mats[key] = np.diag(diag_R)
        # Complex L_ratio (separate injection only), per winding: the primary
        # block gets the primary's own ratio, the secondary block the
        # secondary's, the primary-secondary blocks the DIRECT mutual's.
        Lr = np.full((len(all_ring_names),) * 2, ratio_M[fi], dtype=complex)
        Lr[np.ix_(is_primary_row, is_primary_row)] = ratio_L_primary[fi]
        Lr[np.ix_(~is_primary_row, ~is_primary_row)] = ratio_L_secondary[fi]
        L_ratio_mats[key] = Lr

    for mats in (R_ratio_mats, L_ratio_mats):
        mats["frequencies_hz"] = np.array(frequencies_hz).reshape(1, -1)
        mats["ring_names"] = np.array(all_ring_names, dtype=object)
        mats["injection"] = injection
        mats["core_losses"] = int(bool(core_losses))

    os.makedirs(MATRIX_OUT_DIR, exist_ok=True)
    r_path = os.path.join(MATRIX_OUT_DIR, "R_ratio_femm.mat")
    savemat(r_path, R_ratio_mats)
    if injection == "combined":
        print(f"Saved {r_path} (diagonal (N,N), litz loss as series R, load condition). "
              f"No L_ratio written: in the HF model load this R_ratio only (leave L_ratio "
              f"blank) and use the analytic core-loss option.")
    else:
        l_path = os.path.join(MATRIX_OUT_DIR, "L_ratio_femm.mat")
        savemat(l_path, L_ratio_mats)
        print(f"Saved {r_path} (diagonal (N,N), real), {l_path} (full (N,N), COMPLEX, "
              f"direct mutual in the primary-secondary blocks) -- load BOTH in the HF model")

    result.update(ratio_R_primary=ratio_R_primary, ratio_R_secondary=ratio_R_secondary)
    return result


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(
        description="FEMM 2D magnetic AC/DC R (and L) ratio sweep for the whole "
                    "primary/secondary winding, cut from the 3D STEP model")
    ap.add_argument("--hidden", action="store_true", help="run FEMM minimised")
    ap.add_argument("--injection", choices=("combined", "separate"), default="combined",
                    help="combined (default): load condition, litz loss in R_ratio only; "
                         "separate: complex R and L per winding")
    ap.add_argument("--core-losses", action="store_true",
                    help="give the core config's lamination conductivity (default lossless)")
    args = ap.parse_args()

    run_sweep(hidden=args.hidden, core_losses=args.core_losses, injection=args.injection)
