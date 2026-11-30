"""Analytical steady-state thermal model of the transformer (lumped thermal
network), built from the project's config.json -- the same parameters
transformer_geometry.py / transformer_geometry_rectangular.py build the 3D
model from.

What the model contains
-----------------------
* Every turn of every layer of both windings, with its own position: the
  first primary layer starts at max(col_width, col_depth)/2 + mandrel_thickness
  (circular turns) or at the column + mandrel_thickness (rectangular turns with
  corner radius `radius`), and every following layer, the primary-secondary
  insulation and every secondary layer are stacked outwards exactly as the
  geometry scripts stack them. Perimeters (and so areas and volumes) follow
  each turn's own radius.
* Inside a turn (litz bundle): heat generation and conduction across the
  bundle, through a 2D "T" network (Mellor) in the radial and axial
  directions, whose node gives the exact MEAN temperature of the conductor.
  The bundle's conductivity comes from the copper fill factor and the
  impregnating resin between the strands.
* The insulation of every turn, the insulation between layers
  (p_layer_insulation / s_layer_insulation tubes) and the primary-secondary
  insulation tube, each with its own conductivity, with conduction through
  them and ALONG them (the tubes are split into axial segments), including
  the parts of the tubes that stick out of the winding (cooling fins).
* The thin spaces the geometry leaves between these parts are filled with the
  impregnation resin (the windings are impregnated).
* The core: columns, yokes, air gaps (entrefer), with anisotropic
  conductivity (in the lamination plane / across the laminations, stacking
  along z = col_depth).
* Cooling: natural convection (Churchill-Chu vertical surfaces, horizontal
  surfaces facing up/down, Elenbaas channel for the space between the column
  and the winding), forced convection with the given air speed (flow along
  the column axis), combined with natural convection as (hN^3 + hF^3)^(1/3),
  and radiation (emissivity). The heat transfer coefficients depend on the
  surface temperatures, so the solution is iterated.
* The core and the windings only exchange heat through the air (the space
  between the column and the first layer, the gap to the yokes): the air is
  at the given temperature everywhere.

Results: mean temperature and hot spot of each winding and of the core,
temperature of every turn. thermal_fem.py solves the same problem by 3D
finite elements on the STEP model, with the same heat transfer coefficients,
for comparison.

All inputs are SI except geometry (mm in config, converted here) and
temperatures (degC in and out).
"""

import importlib
import json
import math
import os
import sys

import numpy as np

# config.py and project_paths.py are in the folder above this one.
REPO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_DIR not in sys.path:
    sys.path.append(REPO_DIR)

SIGMA_SB = 5.670374419e-8
MU0 = 4e-7 * math.pi
GRAVITY = 9.81

# Thermal conductivities (W/m.K) offered in the UI. Typical values: check the
# datasheet of the actual material.
INSULATION_PRESETS = {
    "Nomex 410 + resin": 0.18,
    "Nomex 410 (dry)": 0.13,
    "Kapton HN + resin": 0.17,
    "Kapton HN (dry)": 0.12,
    "Epoxy resin": 0.22,
    "Polyester resin (VPI)": 0.20,
    "Silicone resin": 0.20,
    "Still air": 0.026,
}
CORE_PRESETS = {  # (in the lamination plane, across the laminations)
    "Nanocrystalline tape": (9.0, 1.0),
    "Amorphous tape": (10.0, 1.0),
    "Ferrite": (4.0, 4.0),
    "Silicon steel laminations": (25.0, 2.0),
}

# Every input of the model, with its default. Saved per project in
# <project>/thermal/thermal_settings.json (never in config.json).
DEFAULTS = {
    "shape": "circular",            # circular (transformer_geometry.py) / rectangular
    "I_primary": 100.0,              # A rms in the primary winding of the column
    "I_secondary": 40.0,             # A rms in the secondary winding of the column
    "frequency": 20000.0,            # Hz, fundamental of the current, for Fr / Gr
    "waveform": "triangle",          # sine / triangle (all its harmonics are counted)
    "triangle_rise": 0.5,            # fraction of the period the triangle rises (0.5 = symmetric)
    "temperature_dependent_resistance": True,  # copper sigma at each turn's temperature (iterated)
    "alpha_copper": 0.00393,         # 1/K, temperature coefficient of copper resistivity
    "T_ref_copper": 20.0,            # degC, temperature of the sigma in config.json
    "P_core": 10.0,                  # W, whole core
    "T_air": 25.0,                   # degC
    "air_speed": 0.0,                # m/s along the column axis, 0 = natural convection
    "emissivity_winding": 0.9,
    "emissivity_core": 0.7,
    "k_copper": 398.0,
    "k_resin": 0.22,                 # impregnation: between the strands and in every gap
    "k_litz_transverse": None,       # None = from fill factor, copper and resin
    "k_turn_ins_p": 0.18,
    "k_turn_ins_s": 0.18,
    "k_layer_ins_p": 0.18,
    "k_layer_ins_s": 0.18,
    "k_ps_ins": 0.18,
    "k_core_plane": 9.0,
    "k_core_stack": 1.0,
    "k_entrefer": 0.026,
    "material_turn_ins_p": "Nomex 410 + resin",
    "material_turn_ins_s": "Nomex 410 + resin",
    "material_layer_ins_p": "Nomex 410 + resin",
    "material_layer_ins_s": "Nomex 410 + resin",
    "material_ps_ins": "Nomex 410 + resin",
    "material_resin": "Epoxy resin",
    "material_core": "Nanocrystalline tape",
    # finite elements (thermal_fem.py)
    "fem_maxh_winding_mm": 3.0,
    "fem_maxh_core_mm": 12.0,
    "fem_order": 2,
}

CATEGORIES = ("duct", "outer", "top", "bottom", "ext", "core_v", "core_top", "core_bottom")

# Material choice for the insulation between layers / between primary and
# secondary meaning "nothing there: an open air channel" -- the two facing
# windings are then cooled by the air flowing in it (and radiate to each other).
AIR_CHANNEL = "Air channel (convection)"
CHANNEL_KEYS = ("layer_ins_p", "layer_ins_s", "ps_ins")


def is_channel(st, k_key):
    """True when the insulation of conductivity key k_key ("k_layer_ins_p"...)
    is set to an open air channel."""
    return st.get("material_" + k_key[2:]) == AIR_CHANNEL
CATEGORY_TEXT = {
    "duct": "space between column and winding (winding inner face + column)",
    "outer": "outer face of the winding",
    "top": "winding faces facing up",
    "bottom": "winding faces facing down",
    "ext": "insulation tubes outside the winding (sides)",
    "core_v": "core, vertical faces",
    "core_top": "core, faces facing up",
    "core_bottom": "core, faces facing down",
}


# ----------------------------------------------------------------------
# Files
# ----------------------------------------------------------------------
def thermal_dir():
    import project_paths as pp
    base = pp.root()
    return os.path.join(base, "thermal") if base else os.path.join(REPO_DIR, "thermal", "results")


def settings_path():
    return os.path.join(thermal_dir(), "thermal_settings.json")


def fem_input_path():
    return os.path.join(thermal_dir(), "thermal_fem_input.json")


def fem_result_path():
    return os.path.join(thermal_dir(), "thermal_fem_result.json")


def load_settings():
    s = dict(DEFAULTS)
    try:
        with open(settings_path(), "r", encoding="utf-8") as f:
            s.update(json.load(f))
    except (OSError, ValueError):
        pass
    return s


def save_settings(settings):
    os.makedirs(thermal_dir(), exist_ok=True)
    with open(settings_path(), "w", encoding="utf-8") as f:
        json.dump(settings, f, indent=1)


def load_config():
    """The config module, re-read so it reflects the selected project."""
    import config
    return importlib.reload(config)


# ----------------------------------------------------------------------
# Air, convection, radiation
# ----------------------------------------------------------------------
_AIR_T = [250.0, 300.0, 350.0, 400.0, 450.0, 500.0]
_AIR_K = [0.0223, 0.0263, 0.0300, 0.0338, 0.0373, 0.0407]
_AIR_NU = [11.44e-6, 15.89e-6, 20.92e-6, 26.41e-6, 32.39e-6, 38.79e-6]
_AIR_PR = [0.720, 0.707, 0.700, 0.690, 0.686, 0.684]


def air_properties(T_K):
    """(k, kinematic viscosity, Pr) of air at T_K (Incropera tables)."""
    return (float(np.interp(T_K, _AIR_T, _AIR_K)), float(np.interp(T_K, _AIR_T, _AIR_NU)),
            float(np.interp(T_K, _AIR_T, _AIR_PR)))


def _rayleigh(L, Ts, Ta):
    Tf = 0.5 * (Ts + Ta) + 273.15
    k, nu, pr = air_properties(Tf)
    dT = max(abs(Ts - Ta), 1e-3)
    return GRAVITY / Tf * dT * L ** 3 / (nu * nu) * pr, k, nu, pr


def h_vertical(L, Ts, Ta):
    """Churchill-Chu, vertical plate/cylinder of height L."""
    ra, k, _, pr = _rayleigh(L, Ts, Ta)
    nu_ = (0.825 + 0.387 * ra ** (1 / 6) / (1 + (0.492 / pr) ** (9 / 16)) ** (8 / 27)) ** 2
    return nu_ * k / L


def h_horizontal(Lc, Ts, Ta, facing_up):
    """Horizontal plate, Lc = area / perimeter. Hot face up: 0.54 Ra^1/4 /
    0.15 Ra^1/3; hot face down: 0.27 Ra^1/4 (Incropera)."""
    ra, k, _, _ = _rayleigh(Lc, Ts, Ta)
    hot_up = (Ts >= Ta) == facing_up
    if hot_up:
        nu_ = 0.54 * ra ** 0.25 if ra < 1e7 else 0.15 * ra ** (1 / 3)
    else:
        nu_ = 0.27 * ra ** 0.25
    return max(nu_, 1.0) * k / Lc


def h_channel(b, L, Ts, Ta):
    """Elenbaas: vertical channel of width b and height L open at both ends."""
    ra, k, _, _ = _rayleigh(b, Ts, Ta)
    ra_s = max(ra * b / L, 1e-9)
    nu_ = ra_s / 24.0 * (1 - math.exp(-35.0 / ra_s)) ** 0.75
    return max(nu_, 1e-3) * k / b


def h_forced_plate(L, u, Ts, Ta):
    """Flat plate of length L along a flow of speed u (mixed laminar /
    turbulent boundary layer, transition at Re = 5e5)."""
    if u <= 0:
        return 0.0
    k, nu, pr = air_properties(0.5 * (Ts + Ta) + 273.15)
    re = u * L / nu
    nu_ = 0.664 * re ** 0.5 * pr ** (1 / 3) if re < 5e5 else (0.037 * re ** 0.8 - 871) * pr ** (1 / 3)
    return nu_ * k / L


def h_forced_duct(Dh, L, u, Ts, Ta):
    """Air at speed u in a duct of hydraulic diameter Dh and length L:
    developing laminar flow (Hausen) or turbulent (Gnielinski)."""
    if u <= 0:
        return 0.0
    k, nu, pr = air_properties(0.5 * (Ts + Ta) + 273.15)
    re = u * Dh / nu
    if re < 2300:
        gz = re * pr * Dh / L
        nu_ = 3.66 + 0.0668 * gz / (1 + 0.04 * gz ** (2 / 3))
    else:
        f = (0.79 * math.log(re) - 1.64) ** -2
        nu_ = (f / 8) * (re - 1000) * pr / (1 + 12.7 * math.sqrt(f / 8) * (pr ** (2 / 3) - 1))
    return nu_ * k / Dh


def combine(h_nat, h_forced):
    return (h_nat ** 3 + h_forced ** 3) ** (1 / 3)


def h_radiation(eps, Ts, Ta):
    ts, ta = Ts + 273.15, Ta + 273.15
    return eps * SIGMA_SB * (ts * ts + ta * ta) * (ts + ta)


# ----------------------------------------------------------------------
# Material helpers
# ----------------------------------------------------------------------
def litz_conductivities(fill, k_copper, k_matrix):
    """(transverse, along the wire) conductivity of a litz bundle: copper
    strands (fill factor `fill`) in the impregnating resin. Transverse:
    Rayleigh/Maxwell formula for parallel cylinders; along: parallel mix."""
    f = min(max(fill, 0.0), 0.95)
    kt = k_matrix * ((1 + f) * k_copper + (1 - f) * k_matrix) / ((1 - f) * k_copper + (1 + f) * k_matrix)
    return kt, f * k_copper + (1 - f) * k_matrix


def rect_peak_minus_mean(a, ka, b, kb, q, terms=99):
    """Max minus mean temperature of a rectangle a x b with uniform volume
    heat q and conductivities ka (along a), kb (along b), all faces at the
    same temperature (double Fourier series)."""
    if q == 0 or a <= 0 or b <= 0:
        return 0.0
    m = np.arange(1, 2 * terms, 2)[:, None]
    n = np.arange(1, 2 * terms, 2)[None, :]
    lam = ka * (m * math.pi / a) ** 2 + kb * (n * math.pi / b) ** 2
    sign = (-1.0) ** ((m - 1) // 2 + (n - 1) // 2)
    tmax = np.sum(16 * q / (math.pi ** 2 * m * n * lam) * sign)
    tmean = np.sum(64 * q / (math.pi ** 4 * m ** 2 * n ** 2 * lam))
    return float(tmax - tmean)


# ----------------------------------------------------------------------
# Geometry from config (mm in, metres out)
# ----------------------------------------------------------------------
def geometry_from_config(cfg, shape="circular"):
    """Positions of every part, mirroring transformer_geometry.py (circular)
    and transformer_geometry_rectangular.py. Radial positions are offsets s
    from the inner face of the first primary layer's conductor; the perimeter
    of the contour at offset s is P(s) = P0 + slope * s."""
    mm = 1e-3
    g = lambda name, default=0.0: float(getattr(cfg, name, default))
    cw, cd, mand, rad = g("col_width"), g("col_depth"), g("mandrel_thickness"), g("radius")
    wp, tp, ip = g("p_cond_width"), g("p_cond_thickness"), g("p_cond_insul_thickness")
    ws, ts, is_ = g("s_cond_width"), g("s_cond_thickness"), g("s_cond_insul_thickness")
    np_l, npt = int(cfg.primary_n_layers), int(cfg.primary_turns_per_layer)
    ns_l, nst = int(cfg.secondary_n_layers), int(cfg.secondary_turns_per_layer)
    Lp, Ls, G = g("p_layer_insulation"), g("s_layer_insulation"), g("prim_secondary_gap")
    pas_p, pas_s = g("p_pas_de_bobinage"), g("s_pas_de_bobinage")
    gwy, giy = g("gap_winding_yoke"), g("gap_isulation_yoke")
    bs = g("bobine_spacing")
    p_circ, s_circ = bool(cfg.p_conduc_circular), bool(cfg.s_conduc_circular)
    two_cols = bool(getattr(cfg, "scnd_column_consideration", False))

    hight1 = 2 * gwy + npt * (wp + 2 * ip) + pas_p * npt
    hight2 = 2 * gwy + nst * (ws + 2 * is_) + pas_s * nst
    hight = max(hight1, hight2)
    off_p = (hight2 - hight1) / 2 if hight1 <= hight2 else 0.0
    off_s = (hight1 - hight2) / 2 if hight2 <= hight1 else 0.0

    if shape == "circular":
        R0 = max(cw, cd) / 2 + mand
        P0, slope, H0 = 2 * math.pi * R0, 2 * math.pi, R0
        base = {"R0": R0}
    else:
        W0, D0 = cw + 2 * mand, cd + 2 * mand
        if rad > 0:
            P0, slope = 2 * (W0 + D0) - 8 * rad + 2 * math.pi * rad, 2 * math.pi
        else:
            P0, slope = 2 * (W0 + D0), 8.0
        H0 = W0 / 2
        base = {"W0": W0, "D0": D0, "r0": rad}

    elements = []
    y_tube0, y_tube1 = cw + giy + 0.01, cw + hight - giy

    def add_layers(prefix, n_layers, n_turns, w, t, ins, L, pas, off, start, circ):
        pitch = t + L + 2 * ins
        for i in range(n_layers):
            a = start + i * pitch
            if i > 0 and L > 0 and L - 2 * ins > 1e-9:
                elements.append({"kind": "tube", "name": f"{prefix}_layer_ins{i}",
                                 "k": f"k_layer_ins_{prefix}", "s0": a - L, "s1": a - 2 * ins,
                                 "y0": y_tube0, "y1": y_tube1})
            stagger = (w / 2 + ins) if (circ and L == 0 and i % 2 == 1) else 0.0
            turns = []
            for j in range(n_turns):
                y0 = cw + gwy + j * (w + 2 * ins) + pas * j + off + stagger
                turns.append((y0, y0 + w))
            elements.append({"kind": "layer", "winding": prefix, "layer": i, "s0": a, "s1": a + t,
                             "ins": ins, "w": w, "t": t, "turns": turns,
                             "k": f"k_turn_ins_{prefix}"})
        return start + (n_layers - 1) * pitch + t  # outer face of the last conductor

    p_last = add_layers("p", np_l, npt, wp, tp, ip, Lp, pas_p, off_p, 0.0, p_circ)
    s_pb = p_last + 2 * ip
    if G - 2 * is_ > 1e-9:
        elements.append({"kind": "tube", "name": "ps_ins", "k": "k_ps_ins",
                         "s0": s_pb, "s1": s_pb + G - 2 * is_, "y0": y_tube0, "y1": y_tube1})
    s_last = add_layers("s", ns_l, nst, ws, ts, is_, Ls, pas_s, off_s, s_pb + G, s_circ)

    layers = [e for e in elements if e["kind"] == "layer"]
    env = {"s0": -ip, "s1": s_last + is_,
           "y0": min(e["turns"][0][0] - e["ins"] for e in layers),
           "y1": max(e["turns"][-1][1] + e["ins"] for e in layers)}
    max_r_outer = H0 + env["s1"]
    X = cw + 2 * max_r_outer + bs
    Ytot = 2 * cw + hight
    ent, n_ent = g("entrefer"), max(int(getattr(cfg, "nombre_entrefer", 1)), 1)
    gaps = []
    if ent > 0:
        for e in range(n_ent):
            yc = cw + hight / 2 + (-1) ** e * e * (hight / 2 / n_ent)
            gaps.append((yc, yc + ent / n_ent))
    # Only the winding of the FIRST column is modelled, also when the second
    # column carries one (scnd_column_consideration): the inputs are per column.
    cols = [cw / 2]

    geo = {
        "shape": shape, "P0": P0 * mm, "slope": slope, "H0": H0 * mm, **{k: v * mm for k, v in base.items()},
        "cw": cw * mm, "cd": cd * mm, "X": X * mm, "Ytot": Ytot * mm, "hight": hight * mm,
        "window": [cw * mm, (X - cw) * mm, cw * mm, (cw + hight) * mm],
        "gaps": [(a * mm, b * mm) for a, b in gaps], "wound_columns_x": [c * mm for c in cols],
        "z_center": -cd / 2 * mm, "envelope": {k: v * mm for k, v in env.items()},
        "elements": [], "fill_p": float(cfg.MATERIALS["ringp"]["litz"]["fill_factor"]),
        "fill_s": float(cfg.MATERIALS["rings"]["litz"]["fill_factor"]),
        "n_turns": (np_l * npt, ns_l * nst), "max_r_outer": max_r_outer * mm,
        "second_column_wound": two_cols, "window_height": hight * mm,
        "litz": {w: dict(cfg.MATERIALS[m]["litz"], sigma=float(cfg.MATERIALS[m]["ngsolve"]["sigma"]))
                 for w, m in (("p", "ringp"), ("s", "rings"))},
        "conductor": {"p": (wp * mm, tp * mm), "s": (ws * mm, ts * mm)},
    }
    for e in elements:
        e2 = dict(e)
        for k in ("s0", "s1", "y0", "y1", "ins", "w", "t"):
            if k in e2:
                e2[k] = e2[k] * mm
        if "turns" in e2:
            e2["turns"] = [(a * mm, b * mm) for a, b in e2["turns"]]
        geo["elements"].append(e2)
    return geo


def perimeter(geo, s):
    return geo["P0"] + geo["slope"] * s


def section_area(geo, s0, s1):
    """Area of the band between offsets s0 and s1 (a horizontal annulus)."""
    return 0.5 * (perimeter(geo, s0) + perimeter(geo, s1)) * (s1 - s0)


def radial_r(geo, s0, s1, k):
    """Thermal resistance x height (K.m/W) of the band s0..s1 for radial flow."""
    if s1 <= s0:
        return 0.0
    return math.log(perimeter(geo, s1) / perimeter(geo, s0)) / (geo["slope"] * k)


def describe_geometry(geo):
    """Text summary: the radius (or half-widths) of every layer."""
    lines = []
    if geo["shape"] == "circular":
        R0 = geo["R0"]
        lines.append(f"Circular turns: first primary conductor at R = max(col_width, col_depth)/2 "
                     f"+ mandrel = {R0 * 1e3:.2f} mm")
        rad = lambda s: f"R = {(R0 + s) * 1e3:.2f}"
    else:
        lines.append(f"Rectangular turns: inner contour {geo['W0'] * 1e3:.1f} x {geo['D0'] * 1e3:.1f} mm "
                     f"(column + 2 x mandrel), corner radius {geo['r0'] * 1e3:.1f} mm")
        rad = lambda s: (f"half-width {(geo['W0'] / 2 + s) * 1e3:.2f} / half-depth "
                         f"{(geo['D0'] / 2 + s) * 1e3:.2f}")
    for e in geo["elements"]:
        if e["kind"] == "layer":
            name = f"{'primary' if e['winding'] == 'p' else 'secondary'} layer {e['layer'] + 1}"
            lines.append(f"  {name:<22} conductor {rad(e['s0'])} -> {rad(e['s1'])} mm, "
                         f"{len(e['turns'])} turns, y {e['turns'][0][0] * 1e3:.1f}-{e['turns'][-1][1] * 1e3:.1f} mm")
        else:
            lines.append(f"  {e['name']:<22} {rad(e['s0'])} -> {rad(e['s1'])} mm")
    env = geo["envelope"]
    lines.append(f"Winding outer {rad(env['s1'])} mm; total height of the winding "
                 f"{(env['y1'] - env['y0']) * 1e3:.1f} mm; core {geo['X'] * 1e3:.1f} x "
                 f"{geo['Ytot'] * 1e3:.1f} x {geo['cd'] * 1e3:.1f} mm")
    return "\n".join(lines)


# ----------------------------------------------------------------------
# Network
# ----------------------------------------------------------------------
class _Net:
    def __init__(self):
        self.labels, self.links, self.power, self.convs = [], [], [], []
        self.rads = []       # (surface a, surface b, area, emissivity): radiation between two faces
        self.channels = {}   # category -> {"b": width, "L": height} of an air channel

    def node(self, label):
        self.labels.append(label)
        self.power.append(0.0)
        return len(self.labels) - 1

    def r(self, a, b, R):
        if R != 0:
            self.links.append((a, b, 1.0 / R))
        else:  # merge would be cleaner; a very small resistance is enough here
            self.links.append((a, b, 1e9))

    def conv(self, a, R_to_surface, area, cat):
        """Surface node behind R_to_surface, cooled with h(cat) * area."""
        s = self.node(f"surface {cat}")
        self.r(a, s, R_to_surface if R_to_surface > 0 else 1e-9)
        self.convs.append((s, area, cat))
        return s

    def solve(self, h, T_air, T_prev=None):
        """T_prev: the last temperatures, for the (linearised) radiation
        between facing surfaces; None takes T_air + 20 K."""
        n = len(self.labels)
        A = np.zeros((n, n))
        b = np.array(self.power, dtype=float)
        links = list(self.links)
        for sa, sb, area, eps in self.rads:
            ta = (T_prev[sa] if T_prev is not None else T_air + 20.0) + 273.15
            tb = (T_prev[sb] if T_prev is not None else T_air + 20.0) + 273.15
            if eps > 0:
                links.append((sa, sb, SIGMA_SB * (ta * ta + tb * tb) * (ta + tb) / (2.0 / eps - 1.0) * area))
        for i, j, gij in links:
            A[i, i] += gij
            A[j, j] += gij
            A[i, j] -= gij
            A[j, i] -= gij
        for s, area, cat in self.convs:
            ga = h[cat] * area
            A[s, s] += ga
            b[s] += ga * T_air
        return np.linalg.solve(A, b)


def winding_losses(geo, st, temps=None):
    """Losses of the windings of the column, from the current:

        R_dc of a turn = mean turn length / (sigma(T) * copper area),
        copper area = n_strands x pi d^2 / 4 (litz strands, config),
        R_ac / R_dc    = 2 F_R + (2/3) n^2 G_R (N / h)^2   (SWF.litz_r_ratio,
                         the Fr/Gr formula of the HF model, at sigma(T)),
        P              = I_rms^2 * R_dc * R_ac/R_dc,
        sigma(T)       = sigma / (1 + alpha (T - T_ref))    (copper heating).

    N = turns of the winding on the column, h = window height, n = strands,
    strand diameter and sigma (at T_ref) from config.json. `temps`: {"p": [...],
    "s": [...]} mean temperature of every turn (degC, in turn order); None or
    a temperature-independent run takes T_ref. Both the DC resistance and the
    AC/DC ratio depend on sigma(T): the skin/proximity part shrinks as the
    copper warms up. Returns, per winding, the figures behind the losses and
    the loss of every turn (in turn order)."""
    import SWF  # the HF model's Fr / Gr functions (repo folder)
    f = st["frequency"]
    t_ref = st.get("T_ref_copper", 20.0)
    alpha = st.get("alpha_copper", 0.00393) if st.get("temperature_dependent_resistance", True) else 0.0
    out = {}
    for w, name, cur in (("p", "primary", st["I_primary"]), ("s", "secondary", st["I_secondary"])):
        freqs, share = current_spectrum(st, name)  # frequencies and their share of I_rms^2
        lz = geo["litz"][w]
        width, thick = geo["conductor"][w]
        # copper area of the litz: n strands of diameter d (config.json); the
        # resistance per metre is 1 / (sigma * a_cu)
        a_cu = lz["n_strands"] * math.pi * lz["strand_diameter_m"] ** 2 / 4.0
        layers = [e for e in geo["elements"] if e["kind"] == "layer" and e["winding"] == w]
        n_turns = sum(len(e["turns"]) for e in layers)
        lengths = []
        for e in layers:
            lengths += [perimeter(geo, 0.5 * (e["s0"] + e["s1"]))] * len(e["turns"])
        tt = (temps or {}).get(w) or [t_ref] * n_turns
        ratio_of = {}

        def ratio_at(sig):
            """R_ac/R_dc of the whole current waveform: sum over its
            frequencies of (I_f / I_rms)^2 x SWF.litz_r_ratio's formula at f."""
            key = round(sig, -3)  # sigma to 1 kS/m (~0.002 K): enough, and it caches
            if key not in ratio_of:
                if np.all(freqs <= 0):
                    ratio_of[key] = 1.0
                else:
                    fn = np.maximum(freqs, 1e-9)
                    fr = np.asarray(SWF.calculate_Fr(lz["strand_diameter_m"], fn, sig), dtype=float)
                    gr = np.asarray(SWF.calculate_Gr(lz["strand_diameter_m"], fn, sig), dtype=float)
                    r_n = 2.0 * fr + (2.0 / 3.0) * lz["n_strands"] ** 2 * gr * \
                        (n_turns / geo["window_height"]) ** 2
                    ratio_of[key] = float(np.sum(share * r_n))
            return ratio_of[key]
        rdc20, rdc, p_turn = [], [], []
        for length, t in zip(lengths, tt):
            sig = lz["sigma"] / (1.0 + alpha * (t - t_ref))
            r0 = length / (lz["sigma"] * a_cu)
            r = length / (sig * a_cu)
            rdc20.append(r0)
            rdc.append(r)
            p_turn.append(cur * cur * r * ratio_at(sig))
        R20, R = sum(rdc20), sum(rdc)
        P = sum(p_turn)
        sig_mean = lz["sigma"] * R20 / R
        skin = float(np.sum(share * 2.0 * np.asarray(SWF.calculate_Fr(lz["strand_diameter_m"],
                                                                       np.maximum(freqs, 1e-9), sig_mean),
                                                     dtype=float))) \
            if np.any(freqs > 0) else 1.0
        ratio = P / (cur * cur * R) if cur else ratio_at(sig_mean)
        out[name] = {"I_rms": cur, "R_dc20_ohm": R20, "R_dc_ohm": R, "ratio": ratio, "skin": skin,
                     "proximity": ratio - skin, "R_ac_ohm": R * ratio, "P_W": P,
                     "P20_W": cur * cur * R20 * ratio_at(lz["sigma"]),
                     "T_mean_copper": t_ref + (R / R20 - 1.0) / alpha if alpha else None,
                     "n_turns": n_turns, "copper_area_mm2": a_cu * 1e6, "turn_P_W": p_turn,
                     # rms current density in the copper of the strands, and over
                     # the whole conductor section (width x thickness)
                     "J_A_mm2": cur / (a_cu * 1e6) if a_cu > 0 else 0.0,
                     "J_conductor_A_mm2": cur / (width * thick * 1e6) if width * thick > 0 else 0.0,
                     "I_peak": cur * peak_factor(st, name), "waveform": st.get("waveform", "sine"),
                     "spectrum": [list(p) for p in st.get("spectrum", {}).get(name, [])]
                     if is_config_waveform(st.get("waveform")) else None}
    return out


WAVEFORM_CONFIG = "operating point (config)"


def is_config_waveform(waveform):
    """The config's operating point (also the name an earlier version saved)."""
    return "(config)" in str(waveform or "")


def apply_operating_point(st):
    """With the config waveform: the currents of the config's operating point
    (OPERATING POINT: one row per frequency, rms current of each winding).
    Sets st["frequency"] (the fundamental), st["spectrum"] = {winding:
    [[f, I_rms], ...]} and the total rms currents I_primary / I_secondary =
    sqrt(sum I^2). Other waveforms: st unchanged."""
    if not is_config_waveform(st.get("waveform")):
        return st
    import operating_point
    op = operating_point.read()
    if not operating_point.has_currents(op):
        raise ValueError("The operating point of the config has no fundamental frequency or no current: "
                         "set them in the Config Editor, section OPERATING POINT (or choose another "
                         "current waveform).")
    st["waveform"] = WAVEFORM_CONFIG
    st["frequency"] = op["f"]
    st["spectrum"] = {w: [[f, i] for f, i in operating_point.currents(op, w)] for w in operating_point.WINDINGS}
    st["I_primary"] = operating_point.rms([i for _, i in st["spectrum"]["primary"]])
    st["I_secondary"] = operating_point.rms([i for _, i in st["spectrum"]["secondary"]])
    st.pop("harmonics", None)
    return st


def current_spectrum(st, winding=None, n_max=199):
    """(frequencies in Hz, share of I_rms^2 carried at each) of the winding
    current, zero mean.

    config:   the rows of the config's operating point, of that winding
              (st["spectrum"][winding] = [[f, I_rms], ...]), any frequencies.
    sine:     the fundamental only.
    triangle: rising during the fraction D of the period, falling during the
              rest, peak A. Fourier amplitude of harmonic n:
                  a_n = 2 A |sin(n pi D)| / (pi^2 n^2 D (1 - D))
              (D = 0.5: the symmetric triangle, odd harmonics 8A / (pi^2 n^2)),
              and I_rms = A / sqrt(3) whatever D, so the shares a_n^2 / 2 /
              I_rms^2 add up to 1 (n_max = 199 leaves < 1e-6 out)."""
    f = float(st["frequency"])
    if is_config_waveform(st.get("waveform")) and winding:
        spec = st.get("spectrum", {}).get(winding) or []
        fs = np.array([p[0] for p in spec], dtype=float)
        sq = np.array([p[1] * p[1] for p in spec], dtype=float)
        if not len(fs) or sq.sum() <= 0:
            return np.array([f]), np.array([1.0])
        return fs, sq / sq.sum()
    if st.get("waveform", "sine") != "triangle":
        return np.array([f]), np.array([1.0])
    D = min(max(float(st.get("triangle_rise", 0.5)), 1e-3), 1 - 1e-3)
    n = np.arange(1, n_max + 1, dtype=float)
    a = 2.0 * np.abs(np.sin(n * np.pi * D)) / (np.pi ** 2 * n ** 2 * D * (1 - D))  # A = 1
    share = (a ** 2 / 2.0) / (1.0 / 3.0)
    keep = share > 1e-12
    return n[keep] * f, share[keep] / share[keep].sum()


def peak_factor(st, winding=None):
    """I_peak / I_rms of the waveform. Config rows: all in phase (the
    largest peak; the phases are not in the config)."""
    if is_config_waveform(st.get("waveform")) and winding:
        cur = [p[1] for p in st.get("spectrum", {}).get(winding) or []]
        r = math.sqrt(sum(i * i for i in cur))
        return math.sqrt(2.0) * sum(cur) / r if r > 0 else math.sqrt(2.0)
    return math.sqrt(3.0) if st.get("waveform", "sine") == "triangle" else math.sqrt(2.0)


def magnetic_operating_point(cfg, geo):
    """Peak flux density and magnetizing current of the square voltage of the
    config's operating point (fundamental row: amplitude V of the +-V square
    voltage of each winding, frequency f). Over a half period the voltage is
    constant, so the flux swings by V T / 2 / N:

        B_peak = V / (4 N f Ae)          Ae = column section x stacking factor
        L_m    = N^2 / R                 R = l_iron / (mu0 mu_r Ae) + l_gaps / (mu0 A_column)
        I_m    = triangle, peak V / (4 f L_m) = B_peak Ae N / L_m, rms peak / sqrt(3)

    N = the turns of that winding linking the core flux (both columns when the
    second one is wound), l_iron = the mean path through the centres of the
    columns and yokes minus the air gaps, l_gaps = the air gaps of both
    columns, mu_r = MATERIALS Core ngsolve mu_r, stacking = its ac fill_factor.
    No fringing. None when the operating point has no square voltage."""
    import operating_point
    op = operating_point.read(reload=False)
    row = operating_point.fundamental(op)
    if row is None or not any(row["V"][w] for w in operating_point.WINDINGS):
        return None
    f = row["f"]
    mm = 1e-3
    core = cfg.MATERIALS["Core"]
    mu_r = float(core["ngsolve"]["mu_r"])
    stacking = float(core.get("ac", {}).get("fill_factor", 1.0) or 1.0)
    cw, cd = float(cfg.col_width) * mm, float(cfg.col_depth) * mm
    A_col = cw * cd
    Ae = A_col * stacking
    cols = 2 if getattr(cfg, "scnd_column_consideration", False) else 1
    N = {"primary": int(cfg.primary_n_layers) * int(cfg.primary_turns_per_layer) * cols,
         "secondary": int(cfg.secondary_n_layers) * int(cfg.secondary_turns_per_layer) * cols}
    l_gap = 2 * float(getattr(cfg, "entrefer", 0.0)) * mm          # one air gap per column
    l_mean = 2 * (geo["X"] - geo["cw"]) + 2 * (geo["Ytot"] - geo["cw"])
    l_iron = l_mean - l_gap
    R_iron = l_iron / (MU0 * mu_r * Ae)
    R_gap = l_gap / (MU0 * A_col)
    R = R_iron + R_gap
    out = {"f_Hz": f, "Ae_m2": Ae, "A_column_m2": A_col, "stacking": stacking, "mu_r": mu_r,
           "l_iron_m": l_iron, "l_gap_m": l_gap, "R_iron": R_iron, "R_gap": R_gap, "R": R,
           "N": N, "V": {}, "B_peak_T": {}, "L_m_H": {}, "I_m_peak_A": {}, "I_m_rms_A": {}}
    for w in operating_point.WINDINGS:
        V, n = row["V"][w], N[w]
        if V <= 0 or n <= 0:
            continue
        Lm = n * n / R
        ipk = V / (4.0 * f * Lm)
        out["V"][w] = V
        out["B_peak_T"][w] = V / (4.0 * n * f * Ae)
        out["L_m_H"][w] = Lm
        out["I_m_peak_A"][w] = ipk
        out["I_m_rms_A"][w] = ipk / math.sqrt(3.0)
    return out


def build_network(geo, st, losses):
    """The thermal network of the first column's winding and of the core."""
    net = _Net()
    kres = st["k_resin"]
    kt = {}
    for w in ("p", "s"):
        k_t, k_par = litz_conductivities(geo[f"fill_{w}"], st["k_copper"], kres)
        if st.get("k_litz_transverse"):
            k_t = float(st["k_litz_transverse"])
        kt[w] = (k_t, k_par)

    env = geo["envelope"]

    turns = []
    pieces = []  # per element: list of (y0, y1, node, r_in', r_out', s_in_surface, s_out_surface)
    for idx, e in enumerate(geo["elements"]):
        plist = []
        if e["kind"] == "layer":
            w = e["winding"]
            k_t = kt[w][0]
            k_ins = st[e["k"]]
            s0, s1, ins = e["s0"], e["s1"], e["ins"]
            sm = 0.5 * (s0 + s1)
            area_c = section_area(geo, s0, s1)
            prev_top = None
            for j, (y0, y1) in enumerate(e["turns"]):
                hw = y1 - y0
                lbl = f"{w}{e['layer']}.{j}"
                m, cr, cy = net.node(f"turn {lbl}"), net.node("cr"), net.node("cy")
                fin, fout, ftop, fbot = (net.node(x) for x in ("fin", "fout", "ftop", "fbot"))
                Rin, Rout = radial_r(geo, s0, sm, k_t) / hw, radial_r(geo, sm, s1, k_t) / hw
                net.r(fin, cr, Rin)
                net.r(cr, fout, Rout)
                net.r(cr, m, -(Rin + Rout) / 6)
                Rh = (hw / 2) / (k_t * area_c)
                net.r(fbot, cy, Rh)
                net.r(cy, ftop, Rh)
                net.r(cy, m, -Rh / 3)
                # the turn's loss is set by set_turn_powers()
                t = {"winding": w, "layer": e["layer"], "index": j, "node": m, "P": 0.0,
                     "s0": s0, "s1": s1, "y0": y0, "y1": y1, "q": 0.0, "V": area_c * hw, "k_t": k_t,
                     "faces": (fin, fout, ftop, fbot)}
                turns.append(t)
                if prev_top is not None:  # axial link to the turn below
                    gap = max(y0 - ins - (turns[-2]["y1"] + ins), 0.0)
                    R = 2 * ins / (k_ins * area_c) + gap / (kres * section_area(geo, s0 - ins, s1 + ins))
                    net.r(prev_top, fbot, R)
                prev_top = ftop
                plist.append((y0 - ins, y1 + ins, fin, fout,
                              radial_r(geo, s0 - ins, s0, k_ins), radial_r(geo, s1, s1 + ins, k_ins)))
            # ends of the layer: insulation, resin up to the top of the winding, air
            area_end = section_area(geo, s0 - ins, s1 + ins)
            first, last = turns[-len(e["turns"])], turns[-1]
            for t_, cat, cap in ((last, "top", env["y1"] - (last["y1"] + ins)),
                                 (first, "bottom", (first["y0"] - ins) - env["y0"])):
                R = ins / (k_ins * area_c) + max(cap, 0.0) / (kres * area_end)
                net.conv(t_["faces"][2 if cat == "top" else 3], R, area_end, cat)
            e["_surf"] = (s0 - ins, s1 + ins)
        elif is_channel(st, e["k"]):
            # open air channel: no solid, no node; its two neighbours are
            # cooled by it (below, once both are built)
            e["_surf"] = (e["s0"], e["s1"])
        else:
            k = st[e["k"]]
            s0, s1 = e["s0"], e["s1"]
            sm = 0.5 * (s0 + s1)
            area_t = section_area(geo, s0, s1)
            # breakpoints: the neighbours' pieces, the winding ends, the tube ends
            bps = {e["y0"], e["y1"], env["y0"], env["y1"]}
            for nb in (idx - 1, idx + 1):
                if 0 <= nb < len(geo["elements"]) and geo["elements"][nb]["kind"] == "layer":
                    ne = geo["elements"][nb]
                    for y0, y1 in ne["turns"]:
                        bps.update((y0 - ne["ins"], y1 + ne["ins"]))
            ext_lo = [e["y0"] + (env["y0"] - e["y0"]) * f for f in (1 / 3, 2 / 3)] if env["y0"] > e["y0"] else []
            ext_hi = [env["y1"] + (e["y1"] - env["y1"]) * f for f in (1 / 3, 2 / 3)] if e["y1"] > env["y1"] else []
            bps.update(ext_lo + ext_hi)
            bps = sorted(b for b in bps if e["y0"] <= b <= e["y1"])
            prev = None
            for y0, y1 in zip(bps[:-1], bps[1:]):
                if y1 - y0 < 1e-7:
                    continue
                nd = net.node(f"tube {e['name']}")
                r_in, r_out = radial_r(geo, s0, sm, k), radial_r(geo, sm, s1, k)
                if prev is not None:
                    py0, py1, pnd = prev
                    net.r(pnd, nd, ((py1 - py0) / 2 + (y1 - y0) / 2) / (k * area_t))
                outside = y1 <= env["y0"] + 1e-9 or y0 >= env["y1"] - 1e-9
                if outside:  # fin: both sides in the air
                    h_ = y1 - y0
                    net.conv(nd, r_in / h_, perimeter(geo, s0) * h_, "ext")
                    net.conv(nd, r_out / h_, perimeter(geo, s1) * h_, "ext")
                plist.append((y0, y1, nd, nd, r_in, r_out))
                prev = (y0, y1, nd)
            # tube ends
            top, bot = plist[-1], plist[0]
            net.conv(top[2], (top[1] - top[0]) / 2 / (k * area_t), area_t, "top")
            net.conv(bot[2], (bot[1] - bot[0]) / 2 / (k * area_t), area_t, "bottom")
            e["_surf"] = (s0, s1)
        pieces.append(plist)

    # radial links between neighbouring elements, through the resin between them
    elems = geo["elements"]
    channel = [e["kind"] == "tube" and is_channel(st, e["k"]) for e in elems]
    for i in range(len(elems) - 1):
        if channel[i] or channel[i + 1]:
            continue
        a_out, b_in = elems[i]["_surf"][1], elems[i + 1]["_surf"][0]
        r_gap = radial_r(geo, a_out, b_in, kres) if b_in > a_out else 0.0
        for (ay0, ay1, _, anode, _, ar_out) in pieces[i]:
            for (by0, by1, bnode, _, br_in, _) in pieces[i + 1]:
                ov = min(ay1, by1) - max(ay0, by0)
                if ov > 1e-9:
                    net.r(anode, bnode, (ar_out + r_gap + br_in) / ov)

    # where a tube is shorter than the layers on its sides, those layers face
    # each other through resin only (the winding is one impregnated block)
    for i in range(len(elems) - 2):
        mid = elems[i + 1]
        if mid["kind"] != "tube" or channel[i + 1]:
            continue
        a_out, b_in = elems[i]["_surf"][1], elems[i + 2]["_surf"][0]
        r_gap = radial_r(geo, a_out, b_in, kres)
        for (ay0, ay1, _, anode, _, ar_out) in pieces[i]:
            for lo, hi in ((ay0, min(ay1, mid["y0"])), (max(ay0, mid["y1"]), ay1)):
                if hi - lo <= 1e-9:
                    continue
                for (by0, by1, bnode, _, br_in, _) in pieces[i + 2]:
                    ov = min(hi, by1) - max(lo, by0)
                    if ov > 1e-9:
                        net.r(anode, bnode, (ar_out + r_gap + br_in) / ov)

    # open air channels (insulation set to "Air channel"): the faces of the two
    # neighbouring layers are cooled by the air of the channel (vertical,
    # open at both ends, width = distance between the two turn insulations)
    # and radiate to each other
    eps_w = st["emissivity_winding"]
    for j, e in enumerate(elems):
        if not channel[j]:
            continue
        inner, outer = elems[j - 1], elems[j + 1]
        s_a, s_b = inner["_surf"][1], outer["_surf"][0]
        cat = f"channel {e['name']}"
        net.channels[cat] = {
            "b": s_b - s_a,
            "L": max(max(p[1] for p in pieces[j - 1]) - min(p[0] for p in pieces[j - 1]),
                     max(p[1] for p in pieces[j + 1]) - min(p[0] for p in pieces[j + 1])),
            "name": e["name"]}
        faces_a = [(y0, y1, net.conv(anode, r_out / (y1 - y0), perimeter(geo, s_a) * (y1 - y0), cat))
                   for (y0, y1, _, anode, _, r_out) in pieces[j - 1]]
        faces_b = [(y0, y1, net.conv(bnode, r_in / (y1 - y0), perimeter(geo, s_b) * (y1 - y0), cat))
                   for (y0, y1, bnode, _, r_in, _) in pieces[j + 1]]
        p_mid = 0.5 * (perimeter(geo, s_a) + perimeter(geo, s_b))
        # air conductivity at a typical film temperature (40 K above the air)
        k_air = air_properties(st["T_air"] + 273.15 + 40.0)[0]
        for (ay0, ay1, sa) in faces_a:
            for (by0, by1, sb) in faces_b:
                ov = min(ay1, by1) - max(ay0, by0)
                if ov > 1e-9:
                    # face to face: radiation, and conduction across the air
                    # layer (dominant in a narrow channel, where little air flows)
                    net.rads.append((sa, sb, p_mid * ov, eps_w))
                    net.r(sa, sb, radial_r(geo, s_a, s_b, k_air) / ov)

    # innermost and outermost faces
    first, last = elems[0], elems[-1]
    for (y0, y1, fin, _, r_in, _) in pieces[0]:
        net.conv(fin, r_in / (y1 - y0), perimeter(geo, first["_surf"][0]) * (y1 - y0), "duct")
    for (y0, y1, _, fout, _, r_out) in pieces[-1]:
        net.conv(fout, r_out / (y1 - y0), perimeter(geo, last["_surf"][1]) * (y1 - y0), "outer")

    core = build_core(net, geo, st)
    set_turn_powers(net, turns, losses)
    return net, turns, core


def set_turn_powers(net, turns, losses):
    """Puts each turn's loss (winding_losses() order) on its node."""
    count = {"p": 0, "s": 0}
    for t in turns:
        w = t["winding"]
        P = losses["primary" if w == "p" else "secondary"]["turn_P_W"][count[w]]
        count[w] += 1
        net.power[t["node"]] = P
        t["P"], t["q"] = P, P / t["V"]


def turn_temperatures(turns, T):
    out = {"p": [], "s": []}
    for t in turns:
        out[t["winding"]].append(float(T[t["node"]]))
    return out


def build_core(net, geo, st):
    """Columns (split at the air gaps and at the winding ends), yokes (split
    in the corners and 4 window pieces); every piece has a T network across
    the laminations (z) and in its thickness, convection on its free faces."""
    cw, cd, X, Ytot = geo["cw"], geo["cd"], geo["X"], geo["Ytot"]
    kpl, kst, kgap = st["k_core_plane"], st["k_core_stack"], st["k_entrefer"]
    env = geo["envelope"]
    y_lo, y_hi = cw, Ytot - cw
    parts = []

    def piece(label, dx, dy, faces, kind="core"):
        """faces: list of (category, area, axis) with axis 'x' (thickness dx
        in the plane) or 'y'; the two z faces (front/back) are added here."""
        V = dx * dy * cd
        m = net.node(f"core {label}")
        p = {"label": label, "node": m, "V": V, "kind": kind, "dx": dx, "dy": dy}
        k_in = kpl if kind == "core" else kgap
        k_z = kst if kind == "core" else kgap
        # z: both faces, T network
        Rz = cd / (k_z * dx * dy)
        cz = net.node("cz")
        net.r(cz, m, -Rz / 6)
        for cat, area, axis in faces + [("Z", 2 * dx * dy, "z")]:
            if axis == "z":
                p["zface"] = net.conv(cz, Rz / 4, area, cat_z(label))
                continue
            thick = dx if axis == "x" else dy
            per_face_area = dy * cd if axis == "x" else dx * cd
            net.conv(m, (thick / 2) / (k_in * per_face_area) * (per_face_area / area), area, cat)
        parts.append(p)
        return p

    duct_cols = set(round(x, 9) for x in geo["wound_columns_x"])

    def cat_z(label):
        return "duct" if "duct" in label else "core_v"

    columns = []
    for xc in (cw / 2, X - cw / 2):
        wound = round(xc, 9) in duct_cols
        bps = {y_lo, y_hi}
        for a, b in geo["gaps"]:
            bps.update((a, b))
        if wound:
            bps.update((env["y0"], env["y1"]))
        bps = sorted(b for b in bps if y_lo <= b <= y_hi)
        segs = []
        for y0, y1 in zip(bps[:-1], bps[1:]):
            dy = y1 - y0
            if dy < 1e-9:
                continue
            is_gap = any(abs(y0 - a) < 1e-9 and abs(y1 - b) < 1e-9 for a, b in geo["gaps"])
            in_duct = wound and y0 >= env["y0"] - 1e-9 and y1 <= env["y1"] + 1e-9
            cat = "duct" if in_duct else "core_v"
            lbl = f"column x={xc * 1e3:.0f} y={y0 * 1e3:.0f}-{y1 * 1e3:.0f}" + (" duct" if in_duct else "")
            p = piece(lbl, cw, dy, [(cat, 2 * dy * cd, "x")], "gap" if is_gap else "core")
            segs.append((y0, y1, p))
        for (a0, a1, pa), (b0, b1, pb) in zip(segs[:-1], segs[1:]):
            ka = kpl if pa["kind"] == "core" else kgap
            kb = kpl if pb["kind"] == "core" else kgap
            net.r(pa["node"], pb["node"], (a1 - a0) / 2 / (ka * cw * cd) + (b1 - b0) / 2 / (kb * cw * cd))
        columns.append(segs)

    for yoke, (y0, y1) in (("bottom", (0.0, cw)), ("top", (Ytot - cw, Ytot))):
        outer_cat = "core_bottom" if yoke == "bottom" else "core_top"
        inner_cat = "core_top" if yoke == "bottom" else "core_bottom"
        xs = [0.0, cw] + [cw + (X - 2 * cw) * f for f in (0.25, 0.5, 0.75)] + [X - cw, X]
        ps = []
        for i, (x0, x1) in enumerate(zip(xs[:-1], xs[1:])):
            dx = x1 - x0
            corner = i == 0 or i == len(xs) - 2
            faces = [(outer_cat, dx * cd, "y")]
            if not corner:
                faces.append((inner_cat, dx * cd, "y"))
            else:
                faces.append(("core_v", cw * cd, "x"))  # the end face x = 0 or x = X
            p = piece(f"{yoke} yoke x={x0 * 1e3:.0f}-{x1 * 1e3:.0f}", dx, cw, faces)
            ps.append((x0, x1, p))
        for (a0, a1, pa), (b0, b1, pb) in zip(ps[:-1], ps[1:]):
            net.r(pa["node"], pb["node"], ((a1 - a0) / 2 + (b1 - b0) / 2) / (kpl * cw * cd))
        # corners <-> columns
        for (x0, x1, pc), segs in ((ps[0], columns[0]), (ps[-1], columns[1])):
            y0s, y1s, pcol = segs[0] if yoke == "bottom" else segs[-1]
            net.r(pc["node"], pcol["node"], cw / 2 / (kpl * cw * cd) + (y1s - y0s) / 2 / (kpl * cw * cd))
    # core losses: uniform in the core volume (none in the air gaps)
    v_core = sum(p["V"] for p in parts if p["kind"] == "core")
    for p in parts:
        if p["kind"] == "core":
            net.power[p["node"]] += st["P_core"] * p["V"] / v_core
    return parts


def surface_temperatures(net, T):
    out = {}
    for s, area, cat in net.convs:
        a, ta = out.get(cat, (0.0, 0.0))
        out[cat] = (a + area, ta + area * T[s])
    return {cat: (ta / a, a) for cat, (a, ta) in out.items() if a > 0}


def heat_transfer_coefficients(geo, st, Ts, channels=None):
    """{category: (h_convection, h_radiation)} for the surface temperatures Ts.
    channels: {category: {"b", "L"}} of the open air channels between layers
    (their faces radiate to each other, not to the room: h_rad 0 here)."""
    Ta, u = st["T_air"], st["air_speed"]
    env = geo["envelope"]
    Hw = env["y1"] - env["y0"]
    width = env["s1"] - env["s0"]
    eps_w, eps_c = st["emissivity_winding"], st["emissivity_core"]
    cw, cd, X, Ytot = geo["cw"], geo["cd"], geo["X"], geo["Ytot"]
    # duct between the column and the winding
    s_in = env["s0"]
    if geo["shape"] == "circular":
        area_in = math.pi * (geo["R0"] + s_in) ** 2
    else:
        r = geo["r0"] + s_in if geo["r0"] > 0 else 0.0
        area_in = (geo["W0"] + 2 * s_in) * (geo["D0"] + 2 * s_in) - (4 - math.pi) * r * r
    A_duct = max(area_in - cw * cd, 1e-6)
    Dh = 4 * A_duct / (perimeter(geo, s_in) + 2 * (cw + cd))
    ext = [e for e in geo["elements"] if e["kind"] == "tube"]
    L_ext = max([max(env["y0"] - e["y0"], e["y1"] - env["y1"]) for e in ext] + [1e-3])
    Lc_core = X * cd / (2 * (X + cd))

    def T(cat):
        return Ts.get(cat, Ta + 10.0)

    h = {}
    t = T("duct")
    h["duct"] = (combine(h_channel(Dh / 2, Hw, t, Ta), h_forced_duct(Dh, Hw, u, t, Ta)), 0.0)
    t = T("outer")
    h["outer"] = (combine(h_vertical(Hw, t, Ta), h_forced_plate(Hw, u, t, Ta)), h_radiation(eps_w, t, Ta))
    for cat, up in (("top", True), ("bottom", False)):
        t = T(cat)
        h[cat] = (combine(h_horizontal(width / 2, t, Ta, up), h_forced_plate(width, u, t, Ta)),
                  h_radiation(eps_w, t, Ta))
    t = T("ext")
    h["ext"] = (combine(h_vertical(L_ext, t, Ta), h_forced_plate(L_ext, u, t, Ta)), h_radiation(eps_w, t, Ta))
    t = T("core_v")
    h["core_v"] = (combine(h_vertical(Ytot, t, Ta), h_forced_plate(Ytot, u, t, Ta)), h_radiation(eps_c, t, Ta))
    for cat, up in (("core_top", True), ("core_bottom", False)):
        t = T(cat)
        h[cat] = (combine(h_horizontal(Lc_core, t, Ta, up), h_forced_plate(cd, u, t, Ta)),
                  h_radiation(eps_c, t, Ta))
    for cat, ch in (channels or {}).items():
        t = T(cat)
        h[cat] = (combine(h_channel(ch["b"], ch["L"], t, Ta), h_forced_duct(2 * ch["b"], ch["L"], u, t, Ta)), 0.0)
    return h


def solve(settings=None, cfg=None):
    """Runs the analytical model. Returns a dict of results (degC)."""
    st = dict(DEFAULTS)
    st.update(settings or {})
    cfg = cfg or load_config()
    apply_operating_point(st)
    geo = geometry_from_config(cfg, st["shape"])
    losses = winding_losses(geo, st)
    net, turns, core = build_network(geo, st, losses)
    Ta = st["T_air"]
    hot_copper = st.get("temperature_dependent_resistance", True)
    Ts, prev_tt = {}, None
    # One loop for both non-linearities: the heat transfer coefficients
    # depend on the surface temperatures, the copper resistance on the turn
    # temperatures. Each pass: h and losses from the last temperatures, solve.
    for it in range(300):
        hc = heat_transfer_coefficients(geo, st, Ts, net.channels)
        h = {c: a + b for c, (a, b) in hc.items()}
        T = net.solve(h, Ta, T if it > 0 else None)
        new = {c: v for c, (v, _) in surface_temperatures(net, T).items()}
        change = max([abs(new[c] - Ts.get(c, Ta + 10.0)) for c in new] + [0.0])
        Ts = {c: (0.5 * Ts[c] + 0.5 * new[c]) if c in Ts else new[c] for c in new}
        if hot_copper:
            tt = turn_temperatures(turns, T)
            if max(max(v) for v in tt.values() if v) > 1000.0:
                raise ValueError("thermal runaway: the winding temperature exceeds 1000 degC -- "
                                 "the losses grow faster with temperature than the cooling can follow")
            if prev_tt is not None:
                change = max(change, max(abs(a - b) for w in tt for a, b in zip(tt[w], prev_tt[w])))
            prev_tt = tt
            losses = winding_losses(geo, st, tt)
            set_turn_powers(net, turns, losses)
        if change < 1e-4 and it > 0:
            break
    else:
        raise ValueError("the thermal model did not converge in 300 iterations")
    if hot_copper:  # the result is the solution for the losses of its own temperatures
        T = net.solve(h, Ta, T)

    res_turns = []
    for t in turns:
        Tm = float(T[t["node"]])
        faces = [float(T[f]) for f in t["faces"]]
        bump = rect_peak_minus_mean(t["s1"] - t["s0"], t["k_t"], t["y1"] - t["y0"], t["k_t"], t["q"])
        res_turns.append({"winding": t["winding"], "layer": t["layer"], "index": t["index"],
                          "s_mid_m": 0.5 * (t["s0"] + t["s1"]), "y_mid_m": 0.5 * (t["y0"] + t["y1"]),
                          "T_mean": Tm, "T_hot": max(Tm + bump, max(faces)), "P_W": t["P"],
                          "V_m3": t["P"] / t["q"] if t["q"] else 0.0})
    geo_out = dict(geo, elements=[{k: v for k, v in e.items() if not k.startswith("_")}
                                  for e in geo["elements"]])
    out = {"settings": st, "geometry": geo_out,
           "geometry_text": describe_geometry(geo), "turns": res_turns, "iterations": it + 1}
    for w, name in (("p", "primary"), ("s", "secondary")):
        sel = [t for t in res_turns if t["winding"] == w]
        V = sum(t["V_m3"] for t in sel)
        hot = max(sel, key=lambda t: t["T_hot"])
        out[name] = {"T_mean": sum(t["T_mean"] * t["V_m3"] for t in sel) / V, "T_hot": hot["T_hot"],
                     "hot_turn": f"layer {hot['layer'] + 1}, turn {hot['index'] + 1} from the bottom"}
    cores = [p for p in core if p["kind"] == "core"]
    Vc = sum(p["V"] for p in cores)
    hot_c, hot_label = -1e9, ""
    for p in cores:
        Tm = float(T[p["node"]])
        q = st["P_core"] / Vc
        bump = rect_peak_minus_mean(min(p["dx"], p["dy"]), st["k_core_plane"], geo["cd"], st["k_core_stack"], q)
        if Tm + bump > hot_c:
            hot_c, hot_label = Tm + bump, p["label"]
    out["core"] = {"T_mean": sum(float(T[p["node"]]) * p["V"] for p in cores) / Vc,
                   "T_hot": hot_c, "hot_part": hot_label}
    surf = surface_temperatures(net, T)
    out["surfaces"] = {c: {"h_conv": hc[c][0], "h_rad": hc[c][1], "h": hc[c][0] + hc[c][1],
                           "T_surface": surf[c][0], "area_m2": surf[c][1],
                           "Q_W": (hc[c][0] + hc[c][1]) * surf[c][1] * (surf[c][0] - Ta)}
                       for c in surf}
    out["losses"] = {k: {kk: vv for kk, vv in v.items() if kk != "turn_P_W"} for k, v in losses.items()}
    out["power_in_W"] = losses["primary"]["P_W"] + losses["secondary"]["P_W"] + st["P_core"]
    out["power_out_W"] = sum(v["Q_W"] for v in out["surfaces"].values())
    # Peak flux density and magnetizing current of the square voltage of the
    # config's operating point (None when it has no voltage).
    try:
        out["magnetic"] = magnetic_operating_point(cfg, geo)
    except Exception as exc:  # noqa: BLE001 -- informative only, never blocks the thermal result
        out["magnetic"] = {"error": str(exc)}
    return out


def fem_input(result):
    """What thermal_fem.py needs: the settings, the geometry and the h of every
    surface category from this analytical solution."""
    st = dict(result["settings"], P_primary=result["losses"]["primary"]["P_W"],
              P_secondary=result["losses"]["secondary"]["P_W"])
    return {"settings": st, "geometry": result["geometry"],
            "h": {c: v["h"] for c, v in result["surfaces"].items()},
            "analytical": {k: result[k] for k in ("primary", "secondary", "core", "turns")}}


if __name__ == "__main__":
    r = solve(load_settings())
    print(r["geometry_text"])
    for k in ("primary", "secondary", "core"):
        print(k, r[k])
    for c, v in r["surfaces"].items():
        print(f"{c:<12} h={v['h']:.2f} (conv {v['h_conv']:.2f}, rad {v['h_rad']:.2f}) "
              f"T={v['T_surface']:.2f} A={v['area_m2'] * 1e4:.1f} cm2 Q={v['Q_W']:.3f} W")
    print("power in", r["power_in_W"], "out", r["power_out_W"], "iterations", r["iterations"])
