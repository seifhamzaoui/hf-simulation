"""The settings, as variables. Their VALUES come from JSON files:

    config.json                      the repo's own settings
    <project>/config/config.json     the selected project's (TMF_PROJECT_DIR)

A project's file is read AFTER the repo's and replaces its values, parameter
by parameter (MATERIALS as a whole); a parameter it does not have keeps the
repo's value. The JSON groups the parameters by section (the boxes of the UI's
Config Editor), which carry no meaning here.

To add a parameter: put it in config.json AND add its variable below.

Every name that is not a parameter starts with an underscore, so that
`from config import *` exports the parameters and nothing else.
"""

import json as _json
import os as _os
import warnings as _warnings


def _load(path):
    """{parameter: value} of one config.json, its sections flattened."""
    with open(path, "r", encoding="utf-8") as f:
        try:
            data = _json.load(f)
        except ValueError as exc:
            raise ValueError(f"{path} is not valid JSON: {exc}") from None
    values = {}
    for section, content in data.items():
        for name, value in ({section: content} if section == "MATERIALS" else content).items():
            if name in values:
                raise ValueError(f"{path}: '{name}' appears in two sections")
            values[name] = value
    return values


class _Values(dict):
    """The parameters read from the JSON files, with a clear error for one
    that none of them has."""
    def __missing__(self, name):
        raise KeyError(f"parameter '{name}' is not in config.json")


_HERE = _os.path.dirname(_os.path.abspath(__file__))
_json_values = _Values(_load(_os.path.join(_HERE, "config.json")))

_project = _os.environ.get("TMF_PROJECT_DIR", "").strip()
if _project:
    _path = _os.path.join(_project, "config", "config.json")
    if _os.path.isfile(_path):
        _json_values.update(_load(_path))
    elif _os.path.isfile(_os.path.join(_project, "config", "config.py")):
        # Falling back to the repo's values here would silently simulate the
        # wrong transformer.
        raise FileNotFoundError(
            f"{_path} not found: this project still has the old config.py -- "
            "its values must be moved to config.json.")


# Lengths are in mm, frequencies in Hz unless the name says otherwise.

# ----- CORE -----
col_width = _json_values["col_width"]  # column width (x)
col_depth = _json_values["col_depth"]  # stacking depth (z)
bobine_spacing = _json_values["bobine_spacing"]  # distance between the windings of the two columns

# ----- MANDREL -----
mandrel_thickness = _json_values["mandrel_thickness"]

# ----- SECONDARY CONDUCTOR -----
p_cond_width = _json_values["p_cond_width"]  # conductor size along the column axis (y)
p_cond_thickness = _json_values["p_cond_thickness"]  # radial size of the conductor
p_cond_insul_thickness = _json_values["p_cond_insul_thickness"]
p_conduc_circular = _json_values["p_conduc_circular"]
p_pas_de_bobinage = _json_values["p_pas_de_bobinage"]

radius = _json_values["radius"]

s_cond_width = _json_values["s_cond_width"]  # conductor size along the column axis (y)
s_cond_thickness = _json_values["s_cond_thickness"]  # radial size of the conductor
s_cond_insul_thickness = _json_values["s_cond_insul_thickness"]
s_conduc_circular = _json_values["s_conduc_circular"]
s_pas_de_bobinage = _json_values["s_pas_de_bobinage"]

primary_n_turns_total = _json_values["primary_n_turns_total"]
primary_n_layers = _json_values["primary_n_layers"]
primary_turns_per_layer = _json_values["primary_turns_per_layer"]
p_flyback = _json_values["p_flyback"]
primary_2nd_column_reverse = _json_values["primary_2nd_column_reverse"]  # reverse the primary turns on the 2nd column

secondary_n_turns_total = _json_values["secondary_n_turns_total"]
secondary_n_layers = _json_values["secondary_n_layers"]
secondary_turns_per_layer = _json_values["secondary_turns_per_layer"]
s_flyback = _json_values["s_flyback"]
secondary_2nd_column_reverse = _json_values["secondary_2nd_column_reverse"]  # reverse the secondary turns on the 2nd column

scnd_column_consideration = _json_values["scnd_column_consideration"]  # take the winding of the 2nd column into account

p_layer_insulation = _json_values["p_layer_insulation"]
s_layer_insulation = _json_values["s_layer_insulation"]
prim_secondary_gap = _json_values["prim_secondary_gap"]

# ----- DISTANCES -----
gap_winding_yoke = _json_values["gap_winding_yoke"]
gap_isulation_yoke = _json_values["gap_isulation_yoke"]

entrefer = _json_values["entrefer"]  # air gap per column
nombre_entrefer = _json_values["nombre_entrefer"]

# simulation_ngsolve.run_dc_resistance()'s litz_aware default -- False
# (solid-copper, full geometric cross-section) is what was VALIDATED
# against Q3D to <0.2% (see that function's docstring); set True to divide
# by each winding's MATERIALS[...]["litz"]["fill_factor"] instead, matching
# simulation_ngsolve_litz.py / simulation_ngsolve_litz_ratio.py's own
# fill-factor-aware Rdc, at the cost of no longer matching that Q3D check.
DC_RESISTANCE_LITZ_AWARE = _json_values["DC_RESISTANCE_LITZ_AWARE"]

# simulation_ngsolve_litz_ratio.run_ratio_sweep()'s representative-sample
# size PER WINDING (how many turns near the middle of each winding stack
# are actually meshed/solved to compute the AC/DC ratio -- see
# pick_middle() in that file). Larger = better averaging across turns,
# closer to a true whole-winding result, at the cost of a bigger mesh and
# slower solve per frequency (scales with count, not just count^2, since
# each extra ring adds its own current-source solve + mesh regions, but
# the per-frequency factorization cost also grows with total DOF count --
# LITZ_RATIO_SAMPLE_COUNT_PRIMARY + LITZ_RATIO_SAMPLE_COUNT_SECONDARY rings
# ALL share one mesh/Glue(), so cost is driven by their SUM, not either
# alone). Primary (17 total turns) and secondary (43 total turns) are
# split into separate settings since they have very different total turn
# counts and very different meshing cost per added turn -- a count that's
# fine for one winding may not be for the other. Was a single shared
# LITZ_RATIO_SAMPLE_COUNT=16 (both windings, same value); split here so
# each can be tuned independently. Pass primary_count=/secondary_count=
# to run_ratio_sweep() to override either for one call without editing
# this file -- see that function's own docstring.
LITZ_RATIO_SAMPLE_COUNT_PRIMARY = _json_values["LITZ_RATIO_SAMPLE_COUNT_PRIMARY"]
LITZ_RATIO_SAMPLE_COUNT_SECONDARY = _json_values["LITZ_RATIO_SAMPLE_COUNT_SECONDARY"]

# Simulation parameters
sim_frequencies = _json_values["sim_frequencies"]  # Hz
sweep_active = _json_values["sweep_active"]
min_freq_kHz = _json_values["min_freq_kHz"]
max_freq_kHz = _json_values["max_freq_kHz"]
number_of_point = _json_values["number_of_point"]

# ----- OPERATING POINT -----
# One entry per frequency, the first being the fundamental (0 = not set).
# Voltages: in the fundamental entry, the AMPLITUDE of the square voltage
# (+-V level); the other entries are kept but not used. Currents: RMS at each
# frequency. Read through operating_point.py by the Thermal tab (losses, flux
# density, magnetizing current, current density), the FEMM tabs and the HF
# Model tab (amplitude and period).
op_frequencies_Hz = _json_values["op_frequencies_Hz"]  # Hz, first = fundamental
op_V_primary = _json_values["op_V_primary"]  # V, fundamental: square-wave amplitude
op_V_secondary = _json_values["op_V_secondary"]  # V, fundamental: square-wave amplitude
op_I_primary = _json_values["op_I_primary"]  # A rms, at each frequency
op_I_secondary = _json_values["op_I_secondary"]  # A rms, at each frequency

# ----- MATERIALS -----
# Single source of truth for every material used across the geometry and
# every simulation backend. Keyed by the solid name/prefix exactly as it
# appears in the geometry array (transformer_geometry.py /
# transformer_geometry_rectangular.py) -- edit values here once per run.
#   "pattern" : name pattern matched against mesh region names in
#               simulation_ngsolve.py / simulation_ngsolve_cuda.py (".*"
#               suffix for solids that carry a numeric index, e.g.
#               ringp1..ringp17; exact name otherwise). None = background
#               region, not an explicit solid.
#   "aedt"    : material_name assigned on solids in Maxwell 3D
#               (simulation_Maxwell.py) -- must exist in AEDT's material
#               library under that exact name.
#   "ngsolve" : numeric properties (sigma, eps_r, mu_r) used directly as
#               coefficient-function values in simulation_ngsolve.py /
#               simulation_ngsolve_cuda.py (no external library involved),
#               and to create one material per part in simulation_Q3D.py.
#
# MATERIALS["ringp"] / ["rings"] "litz":
# Litz-wire bundle parameters for simulation_ngsolve_litz.py's
# frequency sweep -- PLACEHOLDERS, edit to match the real wire:
#   strand_diameter_m : single-strand copper diameter (m)
#   n_strands         : number of strands in the bundle
#   fill_factor       : (total strand copper area) / (bundle cross-
#                       section area actually modeled by the ringp
#                       solid) -- accounts for insulation + packing
#                       gaps between round strands (~0.6-0.8 typical
#                       for round strands, unless already baked into
#                       p_cond_width/p_cond_thickness above).
#
# MATERIALS["Core"]:
# Real physical material. In the capacitance stage the Core is
# instead assigned "ringp"/"rings" copper (see simulation.py /
# simulation_Maxwell.py) so it can be solved as a plain signal
# conductor -- that swap is a solve-stage trick, not a material
# property, so it's left as an explicit override at the call site.
#
# MATERIALS["Core"]["ac"]:
# AC/eddy-current parameters for simulation_ngsolve_litz.py's
# frequency sweep. The core gets its OWN complex-permeability
# homogenization -- the classical lamination formula
#   mu_complex/mu_r = tanh(k*d/2) / (k*d/2),  k=(1-1j)/skin_depth
# (same k as the windings' Bessel/strand formula, different closed
# form since a lamination is a slab, not a round strand) -- rather
# than the windings' explicit j*w*sigma term, because that term
# only captures loss, not the accompanying (small but real)
# reduction in effective permeability from partial flux exclusion,
# which the lamination formula gives for free.
#   sigma_ac              : core bulk conductivity for the skin-
#                           depth calc (S/m) -- ferrites are
#                           deliberately poor conductors (why
#                           ferrite beats iron at high frequency),
#                           so expect this loss channel to be small.
#   lamination_thickness_m : PLACEHOLDER -- edit to match the real
#                           core. Most soft ferrites used here are
#                           actually solid (unlaminated) blocks, in
#                           which case set this to the core's own
#                           physical thickness in the relevant
#                           cross-section (col_width or col_depth,
#                           in meters) so the formula reduces to
#                           modeling the WHOLE core cross-section
#                           as one "lamination" -- do not leave the
#                           thin-lamination placeholder below
#                           unedited if the real core isn't
#                           actually laminated.
#   mu_r                  : reuses the same real, linear low-
#                           frequency permeability as the DC stage
#                           -- core saturation/nonlinearity is not
#                           modeled (see simulation_ngsolve.py's
#                           B-field diagnostic from this session:
#                           core flux density stayed in the sub-mT
#                           range, nowhere near ferrite saturation).
#   fill_factor           : lamination STACKING factor (fraction of
#                           the core's geometric cross-section that
#                           is actually magnetic material, the rest
#                           being inter-lamination insulation) --
#                           PLACEHOLDER, 1.0 if the real core is a
#                           solid (unlaminated) block. Applied as
#                           mu_eff = 1 + fill_factor*(mu_complex-1),
#                           the standard stacking-factor
#                           homogenization (insulation layers
#                           themselves contribute mu_r=1).
#
# MATERIALS["primary_secondary_insulation"]: the pattern also covers
# primary_secondary_insulation1 (2nd column).
#
# MATERIALS["entrefer"]:
# Air-gap solid cut out of the Core (see transformer_geometry_rectangular.py) --
# now exported as its own named body ("entrefer") in transformer_model_closed.step
# instead of silently merging into the background air region, so its material
# can be set/tuned independently of "air" if needed.
MATERIALS = _json_values["MATERIALS"]

# A parameter written only in the JSON would be ignored without a word.
_unknown = sorted(set(_json_values) - set(globals()))
if _unknown:
    _warnings.warn("in config.json but without a variable in config.py: " + ", ".join(_unknown))
