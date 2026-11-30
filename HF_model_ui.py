"""
Tkinter UI front-end for the HF_model.py ladder-network transformer
simulation. Replaces hand-editing HF_model.py for every experiment with:

  - file pickers for the C/L/R matrices (cap_data.mat/induc.mat/DCR.mat
    or any alternative, e.g. *_ac_corrected.mat) and for SWF.py's
    R_ratio AC/DC resistance scaling matrix,
  - a "Time Waveforms" tab: build the trapezoidal excitation (amplitude,
    period, rise time, harmonic count), pick any number of turn-to-turn
    voltage pairs (by PRIMARY/SECONDARY turn number, read from config.py's
    N1/N2 -- not raw array indices) and any number of branch currents to
    plot in the time domain,
  - a "Flat Spectrum" tab: sweep a flat (constant-amplitude) harmonic
    spectrum and plot impedance, transformation ratio, and a selected
    turn pair's amplification factor vs. frequency.

Reuses SWF.py's own functions (create_K/create_H/create_CK/create_CH,
solve_system_spectrum, get_fourier_components, get_flat_spectrum,
reconstruct_time_domain, and the turn_*_index/get_turn_voltage* helpers)
rather than re-deriving any of the circuit math here.
"""

import glob
import importlib
import json
import os
import re
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import numpy as np
from scipy.io import loadmat

import matplotlib
matplotlib.use("TkAgg")
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk

import config
import project_paths as pp
import SWF as swf

MATRIX_DIR = pp.matrix_dir()
# Where a time-domain run drops its per-turn voltage SNAPSHOT (every ring's
# actual V at one user-chosen instant, not each ring's own independent
# peak -- see _export_voltages_at_time()'s docstring for why), for other
# processes to pick up (femm/sim_electrostatic.py --from-hf). Kept out of
# MATRIX_DIR on purpose -- that directory is for solver-produced matrices.
HF_VOLTAGES_PATH = pp.hf_voltages_file()
DEFAULT_C_PATH = os.path.join(MATRIX_DIR, "cap_data.mat")
DEFAULT_L_PATH = os.path.join(MATRIX_DIR, "induc1.mat")  # induc.mat is stale (1,1) -- see HF_model_ui.py session notes
DEFAULT_R_PATH = os.path.join(MATRIX_DIR, "DCR.mat")
DEFAULT_R_RATIO_PATH = os.path.join(MATRIX_DIR, "R_ratio_ngsolve.mat")


def load_clr(c_path, l_path, r_path):
    """Mirrors HF_model.py's own C/L/R extraction exactly (same 1e-12
    F/pF and 1e-9 H/nH unit conversions it already
    uses) -- just parameterized on file path. These files only ever
    carry ONE 'f_...' entry (a single DC/base matrix, not a sweep,
    unlike R_ratio below)."""
    capa = loadmat(c_path)
    induc = loadmat(l_path)
    resis = loadmat(r_path)
    C = L = R = None
    for key in capa.keys():
        if key.startswith("f_"):
            C = capa[key] * 1e-12
    for key in induc.keys():
        if key.startswith("f_"):
            L = induc[key] * 1e-9
    for key in resis.keys():
        if key.startswith("f_"):
            R = resis[key]
    if C is None or L is None or R is None:
        raise ValueError("One of the C/L/R files has no 'f_...' matrix entry.")
    return C, L, R


def default_measured_xlsx():
    """The first .xlsx at the top of the selected project (the analyser's
    export, e.g. ABB new/ABB.xlsx), or "" when there is none."""
    found = sorted(p for p in glob.glob(os.path.join(glob.escape(pp.root() or pp.REPO_DIR), "*.xlsx"))
                   if not os.path.basename(p).startswith("~$"))
    return os.path.normpath(found[0]) if found else ""


def load_measured_z(path):
    """(frequencies in Hz, |Z| in ohm) of a measurement workbook, sorted by
    frequency. Takes the first sheet whose first row names a frequency column
    (Frequency, Frequence with or without its accent, even a wrongly encoded
    one as in ABB.xlsx, or "f") and a Z column ("Z", "|Z|" or "Z (ohm)");
    rows without two positive numbers are skipped."""
    from openpyxl import load_workbook

    def name(header):
        """Header without its unit: "Z (ohm)" -> "z"."""
        return re.split(r"[\s(\[]", str(header or "").strip().lower())[0]

    def number(value):
        try:
            return float(str(value).replace(",", "."))
        except ValueError:
            return float("nan")

    book = load_workbook(path, read_only=True, data_only=True)
    try:
        for sheet in book.worksheets:
            rows = sheet.iter_rows(values_only=True)
            headers = [name(h) for h in next(rows, ())]
            f_col = next((i for i, h in enumerate(headers) if re.match(r"f$|freq|fr.{1,4}quen", h)), None)
            z_col = next((i for i, h in enumerate(headers) if h in ("z", "|z|")), None)
            if f_col is None or z_col is None:
                continue
            data = [(number(r[f_col]), number(r[z_col])) for r in rows
                    if len(r) > max(f_col, z_col)]
            data = sorted(d for d in data if 0 < d[0] < float("inf") and 0 < d[1] < float("inf"))
            if data:
                f, z = np.array(data).T
                return f, z
    finally:
        book.close()
    raise ValueError(f"{os.path.basename(path)}: no sheet with a frequency column and a Z column.")


def turn_labels(N1, N2):
    return [f"P{k}" for k in range(1, N1 + 1)] + [f"S{k}" for k in range(1, N2 + 1)]


def parse_turn_label(label):
    winding = "primary" if label[0] == "P" else "secondary"
    return winding, int(label[1:])


class HFModelFrame(ttk.Frame):
    """Everything HF_model.py's UI needs, as an embeddable ttk.Frame --
    use HFModelUI below to run it standalone, or instantiate this
    directly and .pack()/.grid() it as one screen of a larger app (see
    simulation_ui.py)."""

    def __init__(self, master=None):
        super().__init__(master)

        self.N1 = config.primary_turns_per_layer * config.primary_n_layers
        self.N2 = config.secondary_turns_per_layer * config.secondary_n_layers
        self.turn_choices = turn_labels(self.N1, self.N2)
        first_secondary = self.turn_choices[self.N1] if self.N2 >= 1 else self.turn_choices[0]
        second_secondary = self.turn_choices[self.N1 + 1] if self.N2 >= 2 else first_secondary

        self.voltage_pairs = []  # list of (labelA, labelB)

        # Per-turn voltage SNAPSHOT at one instant, from the most recent
        # time-domain run -- kept in memory and also written to
        # HF_VOLTAGES_PATH so a SEPARATE process can use it --
        # femm/sim_electrostatic.py --from-hf drives every ring at its own
        # potential from exactly this file, so the electrostatic run
        # reflects the excitation (and the chosen instant) set up on THIS
        # tab rather than any defaults of its own.
        self.last_export_voltages = None

        # Last time-domain solve's results (see _replot_time_domain) -- lets
        # traces be added/removed and other instants exported without
        # re-solving. None until Run & Plot has been pressed once.
        self.last_time_result = None
        # Same for the three other tabs: what their JSON exports read.
        self.flat_result = self.tl_result = self.fl_result = None

        # Measured |Z| (xlsx) drawn on the impedance plot of both flat tabs:
        # one checkbox and one file, shared by the two. _imp_axes holds each
        # tab's impedance magnitude axes (None when that metric isn't plotted).
        self.show_measured = tk.BooleanVar(value=False)
        self.measured_path = tk.StringVar(value=default_measured_xlsx())
        self._imp_axes = {"flat": None, "fl": None}
        self._measured_lines = {}

        # The matrix-file box and the notebook share one vertical PanedWindow,
        # so the divider between them can be dragged to give the plots more
        # height (or the file box more room when the Fr/Gr options are used).
        self.main_pane = ttk.PanedWindow(self, orient="vertical")
        self.main_pane.pack(fill="both", expand=True, padx=8, pady=6)
        self._tab_panes = {}

        self._build_file_selectors()
        self._build_notebook(first_secondary, second_secondary)

    # ------------------------------------------------------------------
    # Matrix file selectors
    # ------------------------------------------------------------------
    def _build_file_selectors(self):
        self.files_frame = frame = ttk.LabelFrame(
            self.main_pane, text=f"Matrix files  (N1={self.N1} primary turns, N2={self.N2} secondary turns)")
        self.main_pane.add(frame, weight=0)

        self.c_path = tk.StringVar(value=DEFAULT_C_PATH)
        self.l_path = tk.StringVar(value=DEFAULT_L_PATH)
        self.r_path = tk.StringVar(value=DEFAULT_R_PATH)
        self.r_ratio_path = tk.StringVar(value=DEFAULT_R_RATIO_PATH)

        self._file_row(frame, 0, "C matrix (capacitance)", self.c_path)
        self._file_row(frame, 1, "L matrix (inductance)", self.l_path)
        self._file_row(frame, 2, "R matrix (resistance)", self.r_path)
        self._file_row(frame, 3, "R_ratio (SWF AC/DC)", self.r_ratio_path)
        self._build_fr_gr_options(frame, 4)
        self._build_core_loss_options(frame, 6)

    def _build_fr_gr_options(self, parent, row):
        """Option to take R_ratio from Ferreira's Fr/Gr litz formula
        (SWF.fr_gr_r_ratio_matrix) instead of the R_ratio .mat file. The
        defaults come from config's litz data and winding geometry; the
        implied fill factor is shown live because a strand count that does
        not fit the conductor (fill > 1) silently inflates the proximity
        loss by ~n^2."""
        self.use_fr_gr = tk.BooleanVar(value=False)
        ttk.Checkbutton(parent, variable=self.use_fr_gr,
                        text="Use the Fr/Gr litz formula instead of the R_ratio file").grid(
            row=row, column=0, columnspan=3, sticky="w", padx=4, pady=(4, 0))

        box = ttk.Frame(parent)
        box.grid(row=row + 1, column=0, columnspan=3, sticky="w", padx=22, pady=(0, 4))
        self.fr_gr = {}
        for r, (winding, mat, prefix) in enumerate((("primary", "ringp", "p"),
                                                     ("secondary", "rings", "s"))):
            litz = config.MATERIALS[mat]["litz"]
            v = {"d_mm": tk.DoubleVar(value=litz["strand_diameter_m"] * 1e3),
                 "n": tk.IntVar(value=litz["n_strands"]),
                 "sigma": tk.DoubleVar(value=config.MATERIALS[mat]["ngsolve"]["sigma"]),
                 "area_mm2": getattr(config, f"{prefix}_cond_width", 0.0)
                             * getattr(config, f"{prefix}_cond_thickness", 0.0),
                 "fill": ttk.Label(box, foreground="#666")}
            self.fr_gr[winding] = v
            ttk.Label(box, text=winding.capitalize(), width=10).grid(row=r, column=0, sticky="w")
            ttk.Label(box, text="strand d (mm)").grid(row=r, column=1, sticky="w")
            ttk.Entry(box, textvariable=v["d_mm"], width=7).grid(row=r, column=2, padx=(2, 10))
            ttk.Label(box, text="strands").grid(row=r, column=3, sticky="w")
            ttk.Entry(box, textvariable=v["n"], width=7).grid(row=r, column=4, padx=(2, 10))
            ttk.Label(box, text="sigma (S/m)").grid(row=r, column=5, sticky="w")
            ttk.Entry(box, textvariable=v["sigma"], width=9).grid(row=r, column=6, padx=(2, 10))
            v["fill"].grid(row=r, column=7, sticky="w")
            for var in (v["d_mm"], v["n"]):
                var.trace_add("write", lambda *_a, w=winding: self._update_fill(w))
            self._update_fill(winding)

        self.fr_gr_h_mm = tk.DoubleVar(value=round(self._default_window_height_mm(), 2))
        ttk.Label(box, text="window height h (mm)").grid(row=2, column=1, columnspan=2, sticky="w")
        ttk.Entry(box, textvariable=self.fr_gr_h_mm, width=9).grid(row=2, column=3, columnspan=2, sticky="w")
        ttk.Label(box, foreground="#666", text=(
            "R_ratio = 2*Fr + (2/3)*n^2*Gr*(N/h)^2 per winding -- leakage field of "
            "ampere-turn-balanced (loaded) windings")).grid(row=3, column=0, columnspan=8, sticky="w")

    def _update_fill(self, winding):
        v = self.fr_gr[winding]
        try:
            copper = v["n"].get() * np.pi * (v["d_mm"].get() / 2) ** 2
        except (tk.TclError, ValueError):
            v["fill"].config(text="")
            return
        if v["area_mm2"] > 0:
            fill = copper / v["area_mm2"]
            v["fill"].config(text=f"copper {copper:.1f} mm^2 in {v['area_mm2']:.1f} mm^2 "
                                  f"-> fill {fill:.2f}" + ("  (> 1: does not fit!)" if fill > 1 else ""),
                             foreground="#b00020" if fill > 1 else "#666")
        else:
            v["fill"].config(text=f"copper {copper:.1f} mm^2")

    @staticmethod
    def _default_window_height_mm():
        """Window height as transformer_geometry_rectangular.py builds it: the
        taller of the two winding stacks plus the yoke gap at each end."""
        def stack(prefix, turns):
            return (2 * getattr(config, "gap_winding_yoke", 0.0)
                    + turns * (getattr(config, f"{prefix}_cond_width", 0.0)
                               + 2 * getattr(config, f"{prefix}_cond_insul_thickness", 0.0)))
        return max(stack("p", config.primary_turns_per_layer),
                   stack("s", config.secondary_turns_per_layer))

    def _build_core_loss_options(self, parent, row):
        """Option to add core losses through a complex core permeability
        (SWF.core_loss_delta_L): the laminations' tanh complex mu, with the
        stacking factor, applied to the MAGNETIZING part of L only, and only
        through the core's share x of the magnetizing reluctance (the gap is
        in series and lossless). Defaults from config; x is shown live."""
        self.use_core_loss = tk.BooleanVar(value=False)
        ttk.Checkbutton(parent, variable=self.use_core_loss,
                        text="Core losses: complex permeability on the magnetizing inductance").grid(
            row=row, column=0, columnspan=3, sticky="w", padx=4, pady=(4, 0))

        box = ttk.Frame(parent)
        box.grid(row=row + 1, column=0, columnspan=3, sticky="w", padx=22, pady=(0, 4))
        ac = config.MATERIALS["Core"]["ac"]
        self.core = {
            "mu_r": tk.DoubleVar(value=ac["mu_r"]),
            "sigma": tk.DoubleVar(value=ac["sigma_ac"]),
            "thickness_um": tk.DoubleVar(value=ac["lamination_thickness_m"] * 1e6),
            "stacking": tk.DoubleVar(value=ac["fill_factor"]),
            "path_mm": tk.DoubleVar(value=round(self._default_core_path_mm(), 1)),
            "gap_mm": tk.DoubleVar(value=2 * getattr(config, "entrefer", 0.0)),
        }
        fields = (("mu_r", "mu_r"), ("sigma", "sigma (S/m)"), ("thickness_um", "lamination (um)"),
                  ("stacking", "stacking"), ("path_mm", "core path (mm)"), ("gap_mm", "total gap (mm)"))
        for k, (key, label) in enumerate(fields):
            r, c = divmod(k, 4)
            ttk.Label(box, text=label).grid(row=r, column=2 * c, sticky="w")
            ttk.Entry(box, textvariable=self.core[key], width=9).grid(row=r, column=2 * c + 1, padx=(2, 10))
            self.core[key].trace_add("write", lambda *_a: self._update_core_readout())

        # Optional frequency scaling of the REAL part of the core permeability:
        # mu(f) = g(f) * Re(mu_lam(f)) + j * Im(mu_lam(f)) -- the calculated
        # lamination loss (Im) is kept as it is. g = 1 leaves the model as is.
        self.core["re_scale"] = tk.StringVar(value="1")
        scale = ttk.Frame(box)
        scale.grid(row=2, column=0, columnspan=8, sticky="w")
        ttk.Label(scale, text="Re(mu_r) scale  g(f) =").pack(side="left")
        ttk.Entry(scale, textvariable=self.core["re_scale"], width=40).pack(side="left", padx=4)
        ttk.Label(scale, foreground="#666", text=(
            "real; f in Hz, w, pi, mu_r, sqrt, exp, log, log10, tanh...; "
            "e.g. 1/(1+(f/500e3)**2)")).pack(side="left")
        self.core["re_scale"].trace_add("write", lambda *_a: self._update_core_readout())

        self.core_readout = ttk.Label(box, foreground="#666")
        self.core_readout.grid(row=3, column=0, columnspan=8, sticky="w")
        self._update_core_readout()

    def _core_params(self):
        """(x, mu_func, stacking): the core/gap reluctance share, the core
        material's complex mu_r(f) -- the lamination formula, with its real
        part optionally scaled by the user's g(f) -- and the stacking factor."""
        c = {k: v.get() for k, v in self.core.items()}
        mu_r, sigma, t = c["mu_r"], c["sigma"], c["thickness_um"] * 1e-6
        lam = lambda f: swf.lamination_material_mu(f, mu_r, sigma, t)
        expr = c["re_scale"].strip()
        if expr in ("", "1", "1.0"):
            mu_func = lam
        else:
            g = swf.compile_mu_expression(expr, name="g(f)", mu_r=mu_r)
            for test_f in (0.0, 1e3, 1e6):
                if abs(g(test_f).imag) > 1e-12 * max(abs(g(test_f)), 1.0):
                    raise ValueError("g(f) must be real (it scales Re(mu_r) only)")
            mu_func = swf.scale_real_mu(lam, lambda f: g(f).real)
        mu0 = mu_func(0.0).real
        if mu0 <= 0:
            raise ValueError("mu_r(0) must be positive")
        x = swf.core_reluctance_share(c["path_mm"] * 1e-3, c["gap_mm"] * 1e-3, mu0, c["stacking"])
        return x, mu_func, c["stacking"]

    def _update_core_readout(self):
        try:
            x, mu_func, stacking = self._core_params()
            parts = []
            gains = False
            for f in (1e3, 1e5, 1e6):
                F = swf.magnetizing_factor_mu(f, x, mu_func, stacking)
                gains |= mu_func(f).imag > 0
                parts.append(f"{-F.imag / F.real:.3g} @ {f:g} Hz")
        except (tk.TclError, ValueError, ZeroDivisionError) as exc:
            self.core_readout.config(text=f"{exc}" if isinstance(exc, ValueError) else "",
                                     foreground="#b00020")
            return
        text = (f"core share of magnetizing reluctance x = {x:.3f} (rest is the gap) -- "
                f"magnetizing loss tangent: " + ", ".join(parts))
        if gains:
            text += "  -- WARNING: Im mu_r > 0 somewhere = energy GAIN, not loss"
        self.core_readout.config(text=text, foreground="#b00020" if gains else "#666")

    @staticmethod
    def _default_core_path_mm():
        """Mean magnetic path of the rectangular core as
        transformer_geometry_rectangular.py builds it: two columns whose
        centres are 2*max_r_outer + bobine_spacing apart, joined by yokes whose
        centres are (window height + col_width) apart. max_r_outer is
        estimated from config's radial winding build (mandrel, layers,
        insulation, primary-secondary gap) -- an estimate, editable in the UI."""
        g = lambda name: getattr(config, name, 0.0)
        build = (g("mandrel_thickness")
                 + config.primary_n_layers * (g("p_cond_thickness") + 2 * g("p_cond_insul_thickness"))
                 + (config.primary_n_layers - 1) * g("p_layer_insulation")
                 + g("prim_secondary_gap")
                 + config.secondary_n_layers * (g("s_cond_thickness") + 2 * g("s_cond_insul_thickness"))
                 + (config.secondary_n_layers - 1) * g("s_layer_insulation"))
        max_r_outer = g("col_width") / 2 + build
        width = 2 * max_r_outer + g("bobine_spacing")
        height = HFModelFrame._default_window_height_mm() + g("col_width")
        return 2 * (width + height)

    def _core_loss_model(self, L, N1, N2):
        """The freq -> complex dL callable for SWF.set_core_model()."""
        x, mu_func, stacking = self._core_params()
        L_m = swf.magnetizing_matrix(L, N1, N2)
        return lambda f: swf.core_loss_delta_L_mu(f, L_m, x, mu_func, stacking)

    def _fr_gr_source(self, N1, N2):
        """The freq -> R_ratio callable for SWF.set_r_ratio_source()."""
        params = {}
        for winding, v in self.fr_gr.items():
            params[winding] = {"strand_diameter_m": v["d_mm"].get() * 1e-3,
                               "n_strands": v["n"].get(), "sigma": v["sigma"].get()}
        h = self.fr_gr_h_mm.get() * 1e-3
        if h <= 0:
            raise ValueError("Fr/Gr: the window height must be positive.")
        return lambda f: swf.fr_gr_r_ratio_matrix(f, N1, N2, params["primary"],
                                                  params["secondary"], h)

    def _file_row(self, parent, row, label, var):
        ttk.Label(parent, text=label, width=22).grid(row=row, column=0, sticky="w", padx=4, pady=2)
        ttk.Entry(parent, textvariable=var, width=65).grid(row=row, column=1, sticky="we", padx=4)
        ttk.Button(parent, text="Browse...", command=lambda: self._browse(var)).grid(row=row, column=2, padx=4)
        parent.columnconfigure(1, weight=1)

    def _browse(self, var):
        path = filedialog.askopenfilename(initialdir=MATRIX_DIR, filetypes=[("MAT files", "*.mat"), ("All files", "*.*")])
        if path:
            var.set(path)

    # ------------------------------------------------------------------
    # Turn-count refresh
    # ------------------------------------------------------------------
    def refresh_turn_counts(self):
        """Re-derives N1/N2 from config.py and repopulates every widget that
        offers a per-turn choice (both turn-pair pickers, the branch-current
        list, and the flat tab's impedance/ratio/amplification pickers).

        Those lists were always BUILT from config, but only once, at
        construction -- so editing config.py in an editor left them offering
        the previous winding's turns until the app was restarted, which is
        indistinguishable from their being hardcoded. config is reloaded here
        because the edit may have happened on disk since it was imported.

        A no-op returning False when the counts haven't moved, so this is
        cheap to call on every screen switch. When they HAVE moved, any
        selection naming a turn that no longer exists is reset and the cached
        solve is dropped -- it belongs to a differently-sized system, and
        plotting it against the new turn numbering would silently mislabel
        which turn each trace came from."""
        importlib.reload(config)
        n1 = config.primary_turns_per_layer * config.primary_n_layers
        n2 = config.secondary_turns_per_layer * config.secondary_n_layers
        if (n1, n2) == (self.N1, self.N2):
            return False

        self.N1, self.N2 = n1, n2
        self.turn_choices = turn_labels(n1, n2)
        first_secondary = self.turn_choices[n1] if n2 >= 1 else self.turn_choices[0]
        second_secondary = self.turn_choices[n1 + 1] if n2 >= 2 else first_secondary

        for combo, var, fallback in (
            (self.vpair_a_combo, self.vpair_a, self.turn_choices[0]),
            (self.vpair_b_combo, self.vpair_b,
             self.turn_choices[1] if len(self.turn_choices) > 1 else self.turn_choices[0]),
            (self.imp_turn_combo, self.imp_turn, first_secondary),
            (self.ratio_a_combo, self.ratio_a, self.turn_choices[0]),
            (self.ratio_b_combo, self.ratio_b, first_secondary),
            (self.amp_a_combo, self.amp_a, first_secondary),
            (self.amp_b_combo, self.amp_b, second_secondary),
        ):
            combo.configure(values=self.turn_choices)
            if var.get() not in self.turn_choices:
                var.set(fallback)

        self.current_list.delete(0, "end")
        for label in self.turn_choices:
            self.current_list.insert("end", label)

        kept = [(a, b) for a, b in self.voltage_pairs
                if a in self.turn_choices and b in self.turn_choices]
        if kept != self.voltage_pairs:
            self.voltage_pairs = kept
            self.vpair_list.delete(0, "end")
            for a, b in kept:
                self.vpair_list.insert("end", f"{a} - {b}")

        self.last_time_result = None
        self.flat_result = self.tl_result = self.fl_result = None
        self.files_frame.configure(
            text=f"Matrix files  (N1={n1} primary turns, N2={n2} secondary turns)")
        self.peaks_status.config(
            text=f"Turn counts reloaded from config.py: N1={n1}, N2={n2}. "
                 f"Re-run to solve the resized system.")
        return True

    # ------------------------------------------------------------------
    # Notebook
    # ------------------------------------------------------------------
    def _build_notebook(self, first_secondary, second_secondary):
        nb = ttk.Notebook(self.main_pane)
        self.main_pane.add(nb, weight=1)

        self.time_tab = ttk.Frame(nb)
        self.flat_tab = ttk.Frame(nb)
        self.time_load_tab = ttk.Frame(nb)
        self.flat_load_tab = ttk.Frame(nb)
        nb.add(self.time_tab, text="Time Waveforms")
        nb.add(self.flat_tab, text="Flat Spectrum")
        nb.add(self.time_load_tab, text="Time Response (Load)")
        nb.add(self.flat_load_tab, text="Flat Response (Load)")

        self._build_time_tab()
        self._build_flat_tab(first_secondary, second_secondary)
        self._build_time_load_tab()
        self._build_flat_load_tab()

    def _param_row(self, parent, row, label, var, width=12):
        ttk.Label(parent, text=label, width=18).grid(row=row, column=0, sticky="w", padx=4, pady=2)
        ttk.Entry(parent, textvariable=var, width=width).grid(row=row, column=1, padx=4, pady=2)

    def _common_matrices(self):
        C, L, R = load_clr(self.c_path.get(), self.l_path.get(), self.r_path.get())
        N1, N2 = self.N1, self.N2
        if self.use_fr_gr.get():
            # The R_ratio file is not needed (and may not exist).
            swf.set_r_ratio_source(self._fr_gr_source(N1, N2))
        else:
            swf.load_ratio_matrices(self.r_ratio_path.get())
            swf.set_r_ratio_source(None)
        swf.set_core_model(self._core_loss_model(L, N1, N2) if self.use_core_loss.get() else None)
        K = swf.create_K(N1, N2)
        H = swf.create_H(N1, N2)
        C_K = swf.create_CK(C, N1, N2)
        C_H = swf.create_CH(C, N1, N2)
        return C, L, R, K, H, C_K, C_H

    def _excitation_from_config(self, quiet=False):
        """The fundamental row of the config's operating point: period
        T = 1 / f, amplitude A = the primary's square voltage (the secondary's
        when the primary's is not set), and each winding's excitation scaled
        so that its square wave has its own config voltage. A winding driven
        from both terminals keeps its split; an unexcited one is driven from
        its first terminal; a winding without voltage in the config is left
        as it is."""
        import operating_point
        op = operating_point.read(reload=not quiet)
        vp = operating_point.square_voltage(op, "primary")
        vs = operating_point.square_voltage(op, "secondary")
        if not operating_point.has_voltages(op):
            if not quiet:
                messagebox.showinfo("Operating point", "No frequency or square voltage in the fundamental row "
                                                       "of the config: set them in the Config Editor, section "
                                                       "OPERATING POINT.")
            return False
        try:
            nodes = self._parse_excitation(self.exc_var.get())
        except ValueError:
            nodes = [0.0, 0.0, 0.0, 0.0]
        A = vp or vs
        self.A_var.set(A)
        self.T_var.set(1.0 / op["f"])

        def scaled(pair, v):
            if not v:
                return pair                       # not set in the config: leave it
            a, b = pair
            if abs(a - b) > 1e-12:
                k = v / ((a - b) * A)
                return [a * k, b * k]
            return [v / A, 0.0]
        new = scaled(nodes[0:2], vp) + scaled(nodes[2:4], vs)
        self.exc_var.set(", ".join(f"{x:.6g}" for x in new))
        self.cfg_exc_label.config(text=(
            f"From the config (fundamental row): f = {op['f']:g} Hz, T = {1.0 / op['f']:.4g} s; square "
            f"voltages primary {vp:g} V, secondary {vs:g} V (amplitude A = {A:g} V, excitation scaled to "
            "each winding's voltage)."))
        return True

    @staticmethod
    def _parse_excitation(text):
        parts = [p.strip() for p in text.split(",")]
        if len(parts) != 4:
            raise ValueError("Excitation must be exactly 4 comma-separated values: "
                             "Primary1,Primary2,Secondary1,Secondary2")
        return [float(p) for p in parts]

    @staticmethod
    def _dual_spectrum(t, A, T, tr_hv, nh_hv, tr_lv, nh_lv):
        """Builds ONE frequency list with a SEPARATE amplitude series for HV
        and for LV, so the two windings can be driven by trapezoids with
        different rise times and different harmonic counts.

        Both series are odd multiples of the same f0 = 1/T, so the shorter
        one is a prefix of the longer: the union is just the longer list, and
        the winding with fewer harmonics is zero-padded above its own last
        harmonic. That keeps one vg vector per frequency, which is the
        contract solve_system_spectrum() expects -- nothing in SWF.py has to
        change to support this.

        Rise time enters only through get_fourier_components()'s own
        sin(x)/x edge attenuation, so a different tr per winding is a
        genuinely different waveform, not a rescaling."""
        _, f_hv, a_hv = swf.get_fourier_components(t, A, T, tr_hv, nh_hv)
        _, f_lv, a_lv = swf.get_fourier_components(t, A, T, tr_lv, nh_lv)
        freqs = f_hv if len(f_hv) >= len(f_lv) else f_lv
        pad = lambda a: np.concatenate([a, np.zeros(len(freqs) - len(a))])  # noqa: E731
        return freqs, pad(a_hv), pad(a_lv)

    @staticmethod
    def _shifted_vg_vectors(freqs, amps_hv, amps_lv, exc_nodes, phase_deg, f0):
        """construct_vg_vectors() with the LV pair (entries 2,3 -- LV1,LV2)
        delayed by phase_deg relative to HV (entries 0,1, untouched), as the
        list of (4,1) complex vg vectors solve_system_spectrum() consumes.

        The rotation MUST scale with frequency (exp(-j*theta*f/f0), i.e.
        harmonic n gets n*theta) because that is what a time shift actually
        is. Applying one fixed angle to every harmonic instead -- the obvious
        reading of "phase shift", and what this did at first -- rotates every
        harmonic equally and so does NOT translate the waveform: it destroys
        its shape, turning the trapezoidal/square LV excitation into narrow
        spikes over 3x the correct amplitude (each harmonic still has its own
        amplitude, but they no longer line up to build flat tops). With the
        frequency-proportional form the LV waveform is bit-for-bit the HV one
        translated by phase_deg/360 of a period, which is the whole point.

        Sign convention: positive phase_deg LAGS (delays) LV behind HV,
        matching reconstruct_time_domain()'s v(t) = Re(V)sin + Im(V)cos."""
        hv1, hv2, lv1, lv2 = exc_nodes
        theta = np.radians(phase_deg)
        vg_list = []
        for freq, a_hv, a_lv in zip(freqs, amps_hv, amps_lv):
            rot = np.exp(-1j * theta * (freq / f0))
            vg_list.append(np.array([[hv1 * a_hv], [hv2 * a_hv],
                                     [lv1 * a_lv * rot], [lv2 * a_lv * rot]],
                                    dtype=complex))
        return vg_list

    def _tab_pane(self, tab):
        """The horizontal PanedWindow splitting `tab` into its controls column
        and its plot area -- created on first use, so the two helpers below can
        each add their section to it and the divider between them can be
        dragged."""
        pane = self._tab_panes.get(tab)
        if pane is None:
            pane = ttk.PanedWindow(tab, orient="horizontal")
            pane.pack(fill="both", expand=True)
            self._tab_panes[tab] = pane
        return pane

    def _make_scrollable_controls(self, parent, width=340):
        """Wraps a controls column in a vertically scrollable Canvas so
        every widget -- including the Run & Plot button at the bottom --
        stays reachable even when the window is shorter than the
        controls' natural height (e.g. when this frame is embedded in
        simulation_ui.py's master app, which leaves much less vertical
        room than running HF_model_ui.py standalone)."""
        pane = self._tab_pane(parent)
        container = ttk.Frame(pane, padding=6)
        pane.add(container, weight=0)
        canvas = tk.Canvas(container, highlightthickness=0, width=width)
        vscroll = ttk.Scrollbar(container, orient="vertical", command=canvas.yview)
        inner = ttk.Frame(canvas)
        inner.bind("<Configure>", lambda e: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.create_window((0, 0), window=inner, anchor="nw")
        canvas.configure(yscrollcommand=vscroll.set)
        canvas.pack(side="left", fill="both", expand=True)
        vscroll.pack(side="left", fill="y")
        canvas.bind("<MouseWheel>", lambda e: canvas.yview_scroll(int(-e.delta / 120), "units"))
        return inner

    PANEL_HEIGHT_PX = 260

    def _make_scrollable_plot(self, parent):
        """The right-hand plot area: the figure sits in a vertically
        scrollable Canvas, so each subplot keeps a readable height
        (PANEL_HEIGHT_PX, see _fit_plot) however many are stacked, instead of
        all of them being squeezed into the window. The figure follows the
        window's width; the navigation toolbar stays fixed below the scrolled
        area. Returns (figure, figure canvas, view) -- view is what
        _fit_plot() takes."""
        pane = self._tab_pane(parent)
        plot_frame = ttk.Frame(pane)
        pane.add(plot_frame, weight=1)
        fig = Figure(figsize=(8, 8))
        scroll = tk.Canvas(plot_frame, highlightthickness=0, yscrollincrement=20)
        vscroll = ttk.Scrollbar(plot_frame, orient="vertical", command=scroll.yview)
        scroll.configure(yscrollcommand=vscroll.set)
        holder = tk.Frame(scroll)
        window = scroll.create_window((0, 0), window=holder, anchor="nw")
        canvas = FigureCanvasTkAgg(fig, master=holder)
        canvas.get_tk_widget().pack(fill="both", expand=True)
        toolbar = NavigationToolbar2Tk(canvas, plot_frame, pack_toolbar=False)
        toolbar.update()
        # Packed before the scrolled area so it is never pushed out of view.
        toolbar.pack(side="bottom", fill="x")
        vscroll.pack(side="right", fill="y")
        scroll.pack(side="left", fill="both", expand=True)

        view = {"fig": fig, "scroll": scroll, "window": window, "needed": 0}

        def resize(_event=None):
            width = max(scroll.winfo_width(), 1)
            height = max(scroll.winfo_height(), view["needed"], 1)
            scroll.itemconfigure(window, width=width, height=height)
            scroll.configure(scrollregion=(0, 0, width, height))
            return width, height

        view["resize"] = resize
        scroll.bind("<Configure>", resize)
        # add="+" keeps matplotlib's own wheel binding on its widget.
        wheel = lambda e: scroll.yview_scroll(int(-e.delta / 120), "units")
        for widget in (scroll, canvas.get_tk_widget()):
            widget.bind("<MouseWheel>", wheel, add="+")
        return fig, canvas, view

    def _fit_plot(self, view, n_panels):
        """Sizes the figure for n_panels stacked subplots before they are
        drawn: PANEL_HEIGHT_PX each, never less than the visible area. The
        figure's size is set directly as well as through the widget, so
        tight_layout() lays out at the new size rather than the old one."""
        view["needed"] = n_panels * self.PANEL_HEIGHT_PX
        width, height = view["resize"]()
        fig = view["fig"]
        fig.set_size_inches(width / fig.dpi, height / fig.dpi, forward=False)
        view["scroll"].yview_moveto(0)

    # ------------------------------------------------------------------
    # Time Waveforms tab
    # ------------------------------------------------------------------
    def _build_time_tab(self):
        controls = self._make_scrollable_controls(self.time_tab)

        wf = ttk.LabelFrame(controls, text="Trapezoidal excitation waveform")
        wf.pack(fill="x", pady=4)
        self.A_var = tk.DoubleVar(value=1000.0)
        self.T_var = tk.DoubleVar(value=1e-4)
        self.tr_hv_var = tk.DoubleVar(value=0.0)
        self.tr_lv_var = tk.DoubleVar(value=0.0)
        self.numharm_hv_var = tk.IntVar(value=500)
        self.numharm_lv_var = tk.IntVar(value=500)
        self.exc_var = tk.StringVar(value="0.869, 0, 2.2, 0")
        self.phase_shift_var = tk.DoubleVar(value=0.0)
        self._param_row(wf, 0, "Amplitude A (V)", self.A_var)
        self._param_row(wf, 1, "Period T (s)", self.T_var)
        self._param_row(wf, 2, "Rise time tr Primary (s)", self.tr_hv_var)
        self._param_row(wf, 3, "Rise time tr Secondary (s)", self.tr_lv_var)
        self._param_row(wf, 4, "Num. harmonics Primary", self.numharm_hv_var)
        self._param_row(wf, 5, "Num. harmonics Secondary", self.numharm_lv_var)
        ttk.Label(wf, text="Excitation [Prim1,Prim2,Sec1,Sec2]").grid(row=6, column=0, sticky="w", padx=4, pady=2)
        ttk.Entry(wf, textvariable=self.exc_var, width=22).grid(row=6, column=1, padx=4, pady=2)
        ttk.Label(wf, text="Phase shift Secondary vs Primary (deg)").grid(row=7, column=0, sticky="w", padx=4, pady=2)
        ttk.Entry(wf, textvariable=self.phase_shift_var, width=12).grid(row=7, column=1, sticky="w", padx=4, pady=2)
        ttk.Label(wf, justify="left", wraplength=300, foreground="#666", text=(
            "Primary and Secondary each get their own trapezoid: a different rise time changes "
            "that winding's edge attenuation, a different harmonic count truncates "
            "its series earlier. Both share the amplitude A and period T."
        )).grid(row=8, column=0, columnspan=2, sticky="w", padx=4, pady=(2, 0))
        ttk.Button(wf, text="Period and voltages from config",
                   command=self._excitation_from_config).grid(row=9, column=0, columnspan=2, sticky="we",
                                                               padx=4, pady=(6, 2))
        self.cfg_exc_label = ttk.Label(wf, justify="left", wraplength=300, foreground="#666", text=(
            "Fundamental row of the config's operating point: T = 1/f, amplitude = the square "
            "voltage of each winding."))
        self.cfg_exc_label.grid(row=10, column=0, columnspan=2, sticky="w", padx=4)
        self._excitation_from_config(quiet=True)

        exp = ttk.LabelFrame(controls, text="Export to FEMM (voltage snapshot)")
        exp.pack(fill="x", pady=4)
        self.export_time_var = tk.DoubleVar(value=0.0)
        ttk.Label(exp, text="Export time t (s)", width=18).grid(row=0, column=0, sticky="w", padx=4, pady=2)
        ttk.Entry(exp, textvariable=self.export_time_var, width=12).grid(row=0, column=1, padx=4, pady=2)
        ttk.Button(exp, text="Set to T/4", width=10,
                   command=lambda: self.export_time_var.set(self.T_var.get() / 4.0)
                   ).grid(row=0, column=2, padx=4, pady=2)
        ttk.Button(exp, text="Export at this time (no re-solve)",
                   command=self._export_from_last_run
                   ).grid(row=1, column=0, columnspan=3, sticky="we", padx=4, pady=(2, 2))
        self.export_dir_var = tk.StringVar(value=os.path.dirname(HF_VOLTAGES_PATH))
        ttk.Label(exp, text="Save to", width=18).grid(row=2, column=0, sticky="w", padx=4, pady=2)
        ttk.Entry(exp, textvariable=self.export_dir_var, width=12).grid(
            row=2, column=1, sticky="we", padx=4, pady=2)
        ttk.Button(exp, text="Browse...", width=10, command=self._browse_export_dir).grid(
            row=2, column=2, padx=4, pady=2)
        ttk.Label(exp, justify="left", wraplength=290, foreground="#666", text=(
            "Every ring's ACTUAL voltage at this one instant -- a real, "
            "self-consistent snapshot of the transformer, not each ring's own "
            "independent peak. Clamped into [0, T] if out of range."
        )).grid(row=3, column=0, columnspan=3, sticky="w", padx=4, pady=(0, 2))

        vp = ttk.LabelFrame(controls, text="Turn-to-turn voltages (pick 2 turns per trace)")
        vp.pack(fill="x", pady=4)
        self.vpair_a = tk.StringVar(value=self.turn_choices[0])
        self.vpair_b = tk.StringVar(value=self.turn_choices[1] if len(self.turn_choices) > 1 else self.turn_choices[0])
        self.vpair_a_combo = ttk.Combobox(vp, textvariable=self.vpair_a, values=self.turn_choices, width=8, state="readonly")
        self.vpair_a_combo.grid(row=0, column=0, padx=4, pady=2)
        ttk.Label(vp, text="-").grid(row=0, column=1)
        self.vpair_b_combo = ttk.Combobox(vp, textvariable=self.vpair_b, values=self.turn_choices, width=8, state="readonly")
        self.vpair_b_combo.grid(row=0, column=2, padx=4, pady=2)
        ttk.Button(vp, text="Add pair", command=self._add_voltage_pair).grid(row=0, column=3, padx=6)
        self.vpair_list = tk.Listbox(vp, height=6, width=26)
        self.vpair_list.grid(row=1, column=0, columnspan=4, sticky="we", padx=4, pady=2)
        ttk.Button(vp, text="Remove selected", command=self._remove_voltage_pair).grid(row=2, column=0, columnspan=3, pady=2)
        self._export_button(vp, lambda: self._export_pairs(
            self.last_time_result, self.vpair_list, self.voltage_pairs, None, "time",
            self.peaks_status)).grid(row=2, column=3, padx=6, pady=2)
        ttk.Label(vp, text="Terminal voltages (top plot)", foreground="#666").grid(
            row=3, column=0, columnspan=3, sticky="w", padx=4)
        self._export_button(vp, self._export_time_terminals).grid(row=3, column=3, sticky="e", padx=4, pady=2)

        cur = ttk.LabelFrame(controls, text="Branch currents (ctrl/shift-click multiple)")
        cur.pack(fill="both", pady=4, expand=True)
        self.current_list = tk.Listbox(cur, selectmode="extended", height=10, exportselection=False)
        for lab in self.turn_choices:
            self.current_list.insert("end", lab)
        self.current_list.pack(fill="both", expand=True, padx=4, pady=2)
        self.current_list.bind("<<ListboxSelect>>", lambda e: self._replot_time_domain())
        self._export_button(cur, lambda: self._export_currents(
            self.last_time_result, self.current_list, "time", self.peaks_status)
            ).pack(anchor="w", padx=4, pady=2)

        ttk.Button(controls, text="Run & Plot", command=self._run_time_domain).pack(fill="x", pady=8)
        self.peaks_status = ttk.Label(
            controls, justify="left", wraplength=310, foreground="#444",
            text="Per-turn peak voltages are exported on each run, for\n"
                 "femm/sim_electrostatic.py --from-hf.")
        self.peaks_status.pack(anchor="w", pady=(0, 6))

        self.time_fig, self.time_canvas, self.time_view = self._make_scrollable_plot(self.time_tab)

    def _browse_export_dir(self):
        path = filedialog.askdirectory(
            title="Save the voltage snapshot to",
            initialdir=self.export_dir_var.get() or os.path.dirname(HF_VOLTAGES_PATH))
        if path:
            self.export_dir_var.set(os.path.normpath(path))

    def export_path(self):
        """Where the snapshot is written: the Save-to field's directory, which
        starts at the selected project's own hf/ folder. Keeps the file NAME
        fixed, since femm/sim_electrostatic.py --from-hf looks it up by that
        name -- only the directory is the user's choice."""
        directory = self.export_dir_var.get().strip() or os.path.dirname(HF_VOLTAGES_PATH)
        return os.path.join(directory, os.path.basename(HF_VOLTAGES_PATH))

    def _add_voltage_pair(self):
        a, b = self.vpair_a.get(), self.vpair_b.get()
        if a == b:
            messagebox.showwarning("Invalid pair", "Pick two different turns.")
            return
        self.voltage_pairs.append((a, b))
        self.vpair_list.insert("end", f"{a} - {b}")
        self._replot_time_domain()

    def _remove_voltage_pair(self):
        for i in reversed(self.vpair_list.curselection()):
            self.vpair_list.delete(i)
            del self.voltage_pairs[i]
        self._replot_time_domain()

    # ------------------------------------------------------------------
    # JSON export of the plotted quantities
    # ------------------------------------------------------------------
    @staticmethod
    def _json_list(values):
        """Plain numbers (9 significant digits); None where not finite, which
        JSON cannot carry."""
        return [float(f"{x:.9g}") if np.isfinite(x) else None for x in np.asarray(values)]

    def _run_inputs(self):
        """The matrix files and options in effect when a solve is run."""
        return {"C": self.c_path.get(), "L": self.l_path.get(), "R": self.r_path.get(),
                "R_ratio": ("Fr/Gr litz formula" if self.use_fr_gr.get()
                            else self.r_ratio_path.get()),
                "core_loss": bool(self.use_core_loss.get()),
                "N1": self.N1, "N2": self.N2}

    def _save_json(self, name, payload, status):
        """Asks where to save and writes payload, one key per line."""
        path = filedialog.asksaveasfilename(
            title="Export to JSON", defaultextension=".json",
            initialdir=os.path.dirname(HF_VOLTAGES_PATH),
            initialfile=re.sub(r"[^A-Za-z0-9_.-]+", "_", name).strip("_") + ".json",
            filetypes=[("JSON files", "*.json"), ("All files", "*.*")])
        if not path:
            return
        if os.path.basename(path).lower() == os.path.basename(HF_VOLTAGES_PATH):
            messagebox.showerror("Export to JSON",
                                 f"{os.path.basename(HF_VOLTAGES_PATH)} is the file the FEMM "
                                 "run reads -- choose another name.")
            return
        lines = [f" {json.dumps(k)}: {json.dumps(v, allow_nan=False)}" for k, v in payload.items()]
        try:
            with open(path, "w", encoding="utf-8") as f:
                f.write("{\n" + ",\n".join(lines) + "\n}\n")
        except OSError as exc:
            messagebox.showerror("Export to JSON", str(exc))
            return
        status.config(text=f"Exported: {path}")

    # ------------------------------------------------------------------
    # Measured impedance (xlsx) on the impedance plots
    # ------------------------------------------------------------------
    def _measured_box(self, parent):
        box = ttk.LabelFrame(parent, text="Measured impedance (xlsx)")
        box.pack(fill="x", pady=4)
        ttk.Checkbutton(box, text="Show the Z column on the impedance plot",
                        variable=self.show_measured, command=self._refresh_measured
                        ).grid(row=0, column=0, columnspan=2, sticky="w", pady=(4, 0))
        entry = ttk.Entry(box, textvariable=self.measured_path, width=30)
        entry.grid(row=1, column=0, sticky="we", padx=4, pady=4)
        entry.bind("<Return>", lambda _e: self._refresh_measured())
        ttk.Button(box, text="Browse...", command=self._browse_measured
                   ).grid(row=1, column=1, padx=4, pady=4)
        box.columnconfigure(0, weight=1)

    def _browse_measured(self):
        current = self.measured_path.get()
        path = filedialog.askopenfilename(
            title="Measured impedance",
            initialdir=os.path.dirname(current) if current else (pp.root() or pp.REPO_DIR),
            filetypes=[("Excel files", "*.xlsx *.xlsm"), ("All files", "*.*")])
        if path:
            self.measured_path.set(os.path.normpath(path))
            self.show_measured.set(True)
            self._refresh_measured()

    def _refresh_measured(self):
        """Adds/updates/removes the measured curve on what is already drawn --
        no new solve."""
        for tab, canvas in (("flat", self.flat_canvas), ("fl", self.fl_canvas)):
            self._draw_measured(tab)
            canvas.draw_idle()

    def _draw_measured(self, tab):
        """The Z column over this tab's impedance magnitude. Z is a magnitude,
        so nothing is added to the phase panel. A file that cannot be read
        unticks the box instead of stopping the plot."""
        ax, line = self._imp_axes[tab], self._measured_lines.pop(tab, None)
        if line is not None and line.axes is ax:
            line.remove()
        if ax is None:
            return
        if ax.get_legend() is not None:
            ax.get_legend().remove()
        if self.show_measured.get():
            path = self.measured_path.get().strip()
            try:
                if not path:
                    raise ValueError("Pick the xlsx file first (Browse...).")
                f, z = load_measured_z(path)
            except Exception as exc:
                self.show_measured.set(False)
                messagebox.showerror("Measured impedance", str(exc))
            else:
                self._measured_lines[tab], = ax.loglog(
                    f, z, color="darkorange", linewidth=1.5, ls="--",
                    label=f"Measured ({os.path.basename(path)})")
                ax.lines[0].set_label("Model")
                ax.legend(fontsize=8)
        ax.relim()
        ax.autoscale_view()

    @staticmethod
    def _not_solved():
        messagebox.showinfo("Nothing solved yet", "Press Run & Plot once first.")

    @staticmethod
    def _ratio(num, den):
        """num/den as plotted: a zero denominator is replaced by 1e-15."""
        den = np.asarray(den)
        return np.asarray(num) / np.where(den == 0, 1e-15, den)

    def _export_metric(self, res, metric, status):
        """One frequency curve. metric() returns (name, title, unit, numerator,
        denominator) from the cached solve, for the turns CURRENTLY selected."""
        if res is None:
            return self._not_solved()
        try:
            name, title, unit, num, den = metric()
            ratio = self._ratio(num, den)
            self._save_json(name, {
                "quantity": title, "unit": unit,
                "frequency_Hz": self._json_list(res["freqs"]),
                "magnitude": self._json_list(np.abs(ratio)),
                "phase_deg": self._json_list(np.angle(ratio, deg=True)),
                "real": self._json_list(ratio.real), "imag": self._json_list(ratio.imag),
                "settings": res["settings"], "inputs": res["inputs"]}, status)
        except Exception as exc:
            messagebox.showerror("Error", str(exc))

    def _export_traces(self, res, name, quantity, unit, traces, status):
        """Time curves. traces: {label: values over res["t"]}."""
        self._save_json(name, {
            "quantity": quantity, "unit": unit,
            "time_s": self._json_list(res["t"]),
            "traces": {k: self._json_list(v) for k, v in traces.items()},
            "settings": res["settings"], "inputs": res["inputs"]}, status)

    @staticmethod
    def _export_button(parent, command):
        return ttk.Button(parent, text="Export JSON", width=12, command=command)

    def _chosen_pairs(self, listbox, pairs):
        """The pairs selected in the list, or all of them when none is."""
        sel = listbox.curselection()
        return [pairs[i] for i in sel] if sel else list(pairs)

    def _export_pairs(self, res, listbox, pairs, vg_ref, tag, status):
        if res is None:
            return self._not_solved()
        chosen = self._chosen_pairs(listbox, pairs)
        if not chosen:
            messagebox.showinfo("Nothing to export", "Add at least one turn pair first.")
            return
        try:
            traces = {}
            for a, b in chosen:
                va = self._turn_trace(res["v_time"], vg_ref, *parse_turn_label(a))
                vb = self._turn_trace(res["v_time"], vg_ref, *parse_turn_label(b))
                traces[f"V({a}) - V({b})"] = va - vb
            name = f"{tag}_voltage_" + "_".join(f"{a}-{b}" for a, b in chosen[:4])
            self._export_traces(res, name, "Turn-to-turn voltages", "V", traces, status)
        except Exception as exc:
            messagebox.showerror("Error", str(exc))

    def _export_currents(self, res, listbox, tag, status):
        if res is None:
            return self._not_solved()
        labels = [self.turn_choices[i] for i in listbox.curselection()]
        if not labels:
            messagebox.showinfo("Nothing to export", "Select at least one branch current.")
            return
        try:
            traces = {f"I({lab})": res["i_time"][swf.turn_current_index(
                *parse_turn_label(lab), self.N1, self.N2), :] for lab in labels}
            self._export_traces(res, f"{tag}_current_" + "_".join(labels[:4]),
                                "Branch currents", "A", traces, status)
        except Exception as exc:
            messagebox.showerror("Error", str(exc))

    def _turn_trace(self, v_time, vg_time, winding, turn):
        """One turn's voltage over time. With vg_time (floating load) the last
        turn of a winding is its solved terminal potential; with None it is the
        model's 0V reference."""
        if vg_time is None:
            return swf.get_turn_voltage(v_time, winding, turn, self.N1, self.N2)
        return swf.get_turn_voltage_with_terminals(v_time, vg_time, winding, turn,
                                                   self.N1, self.N2)

    def _turn_phasors(self, v_freq, vg_freq, winding, turn):
        """_turn_trace() for per-frequency phasors."""
        if vg_freq is None:
            return swf.get_turn_voltage_freq(v_freq, winding, turn, self.N1, self.N2)
        return swf.get_turn_voltage_freq_with_terminals(v_freq, vg_freq, winding, turn,
                                                        self.N1, self.N2)

    def _export_voltages_at_time(self, v_time, t, N1, N2, A, T, tr, num_harm, exc_nodes,
                                 t_export, lv_phase_shift_deg=0.0, status=None, vg_time=None):
        """Writes every ring's ACTUAL voltage at ONE instant t_export to
        HF_VOLTAGES_PATH, keyed by the STEP file's own ring SOLID names
        (ringp1.., rings1..) so femm/sim_electrostatic.py can apply them
        to the geometry directly with no label translation.

        This is a real, physically self-consistent snapshot: every ring's
        voltage at the SAME moment, with its actual relative phase to every
        other ring -- unlike a "peak" export (each ring maximised
        INDEPENDENTLY over time, so different rings' maxima never occur at
        the same instant and the result cannot correspond to any moment
        the real transformer passes through). t_export is user-chosen (the
        Export time field on this tab) precisely because there is no
        single "correct" instant -- worst-case stress may occur anywhere
        across the waveform, so which moment matters is a modelling choice
        for whoever is driving the electrostatic study, not something this
        function should decide on its own.

        t_export is clamped into [t[0], t[-1]] (the simulated time range)
        and snapped to the nearest sample actually computed -- the excitation
        settings are written alongside the voltages, including the EXACT
        sampled time, so a later electrostatic run can be traced back to
        precisely which instant and HF setup produced it.

        exc_nodes entries are recorded by their NORM (JSON cannot carry a
        complex number at all), with the LV/HV shift kept alongside as
        lv_phase_shift_deg so those norms stay interpretable.

        vg_time: the (4, n) terminal voltages of a FLOATING-load run, so each
        winding's last ring is exported at its real potential; None (every
        other run) keeps it at the 0V reference."""
        t_export_clamped = min(max(t_export, float(t[0])), float(t[-1]))
        idx = int(np.argmin(np.abs(t - t_export_clamped)))
        t_actual = float(t[idx])

        voltages = {}
        for winding, count, prefix in (("primary", N1, "ringp"), ("secondary", N2, "rings")):
            for turn in range(1, count + 1):
                trace = self._turn_trace(v_time, vg_time, winding, turn)
                voltages[f"{prefix}{turn}"] = float(trace[idx])
        self.last_export_voltages = voltages

        payload = {
            "voltages": voltages,
            "time_s": t_actual,
            "requested_time_s": t_export,
            "source": "HF_model_ui time-domain run (instantaneous snapshot, not peak)",
            # tr / num_harm arrive as (HV, LV) pairs since the two windings
            # are driven by separate trapezoids; recorded per winding so a
            # later electrostatic run can be traced back to the exact drive.
            "excitation": {"amplitude_V": A, "period_s": T,
                            "rise_time_s": {"hv": float(tr[0]), "lv": float(tr[1])},
                            "num_harmonics": {"hv": int(num_harm[0]), "lv": int(num_harm[1])},
                            "nodes": [float(abs(v)) for v in exc_nodes],
                            "lv_phase_shift_deg": float(lv_phase_shift_deg)},
            "matrices": {"C": self.c_path.get(), "L": self.l_path.get(), "R": self.r_path.get()},
            "turn_counts": {"primary": N1, "secondary": N2},
        }
        target = self.export_path()
        try:
            pp.ensure_dir(target)
            with open(target, "w") as f:
                json.dump(payload, f, indent=1)
            vals = list(voltages.values())
            (status or self.peaks_status).config(
                text=f"Voltages exported at t={t_actual:.4g} s: {len(voltages)} turns, "
                     f"{min(vals):.0f} .. {max(vals):.0f} V  ->  {target}")
        except OSError as exc:
            (status or self.peaks_status).config(text=f"Could not write voltages: {exc}")

    def _run_time_domain(self):
        try:
            C, L, R, K, H, C_K, C_H = self._common_matrices()
            N1, N2 = self.N1, self.N2

            A = self.A_var.get()
            T = self.T_var.get()
            tr_hv = self.tr_hv_var.get()
            tr_lv = self.tr_lv_var.get()
            nh_hv = self.numharm_hv_var.get()
            nh_lv = self.numharm_lv_var.get()
            exc_nodes = self._parse_excitation(self.exc_var.get())
            phase_shift = self.phase_shift_var.get()

            t = np.linspace(0, T, 100000)
            freqs, amps_hv, amps_lv = self._dual_spectrum(t, A, T, tr_hv, nh_hv, tr_lv, nh_lv)
            vg_list = self._shifted_vg_vectors(freqs, amps_hv, amps_lv, exc_nodes,
                                                phase_shift, 1.0 / T)
            v_freq_res, i_freq_res = swf.solve_system_spectrum(freqs, vg_list, C_K, K, C_H, H, R, L)

            vg_time = swf.reconstruct_time_domain(t, freqs, vg_list)
            v_time = swf.reconstruct_time_domain(t, freqs, v_freq_res)
            i_time = swf.reconstruct_time_domain(t, freqs, i_freq_res)
            self._export_voltages_at_time(v_time, t, N1, N2, A, T,
                                          (tr_hv, tr_lv), (nh_hv, nh_lv),
                                          exc_nodes, self.export_time_var.get(),
                                          phase_shift)

            # Everything the plots and the JSON export need, kept so adding a
            # turn pair / branch current, or exporting a different instant, can
            # work from here instead of paying for another
            # solve_system_spectrum sweep (the expensive part by far: one
            # linear solve per harmonic).
            self.last_time_result = {"t": t, "vg_time": vg_time, "v_time": v_time,
                                      "i_time": i_time, "A": A, "T": T,
                                      "tr": (tr_hv, tr_lv), "num_harm": (nh_hv, nh_lv),
                                      "exc_nodes": exc_nodes,
                                      "phase_shift": phase_shift,
                                      "inputs": self._run_inputs(),
                                      "settings": {
                                          "model": "all sources", "amplitude_V": A, "period_s": T,
                                          "rise_time_s": {"primary": tr_hv, "secondary": tr_lv},
                                          "num_harmonics": {"primary": nh_hv, "secondary": nh_lv},
                                          "excitation": exc_nodes,
                                          "phase_shift_deg": phase_shift}}
            self._replot_time_domain()
        except Exception as exc:
            messagebox.showerror("Error", str(exc))

    def _replot_time_domain(self):
        """Redraws the time-domain figure from the last solve's cached
        results, so the set of traces on show can be changed freely without
        re-solving. Silently does nothing when nothing has been solved yet --
        it is wired to the turn-pair and branch-current widgets, which the
        user may well touch before ever pressing Run."""
        res = self.last_time_result
        if res is None:
            return
        t, N1, N2 = res["t"], self.N1, self.N2

        selected_currents = list(self.current_list.curselection())
        n_plots = 1 + len(self.voltage_pairs) + len(selected_currents)

        self._fit_plot(self.time_view, n_plots)
        self.time_fig.clear()
        axes = self.time_fig.subplots(n_plots, 1, sharex=True)
        if n_plots == 1:
            axes = [axes]

        axes[0].plot(t, res["vg_time"][0, :], label="Primary,1", color="black")
        axes[0].plot(t, res["vg_time"][2, :], label="Secondary,1", color="red")
        tr_hv, tr_lv = res["tr"]
        nh_hv, nh_lv = res["num_harm"]
        axes[0].set_title(f"Excitation (A={res['A']:g}V, T={res['T']:g}s, "
                          f"Primary: tr={tr_hv:g}s/{nh_hv}h, Secondary: tr={tr_lv:g}s/{nh_lv}h, "
                          f"shift={res['phase_shift']:g}deg)", fontsize=9)
        axes[0].set_ylabel("V")
        axes[0].legend(loc="upper right", fontsize=8)
        axes[0].grid(True)

        ax_i = 1
        for a, b in self.voltage_pairs:
            wa, ta = parse_turn_label(a)
            wb, tb = parse_turn_label(b)
            va = swf.get_turn_voltage(res["v_time"], wa, ta, N1, N2)
            vb = swf.get_turn_voltage(res["v_time"], wb, tb, N1, N2)
            axes[ax_i].plot(t, va - vb, color="blue")
            axes[ax_i].set_title(f"V({a}) - V({b})")
            axes[ax_i].set_ylabel("V")
            axes[ax_i].grid(True)
            ax_i += 1

        for idx in selected_currents:
            label = self.turn_choices[idx]
            w, tn = parse_turn_label(label)
            cidx = swf.turn_current_index(w, tn, N1, N2)
            axes[ax_i].plot(t, res["i_time"][cidx, :], color="darkgreen")
            axes[ax_i].set_title(f"Current I({label})")
            axes[ax_i].set_ylabel("A")
            axes[ax_i].grid(True)
            ax_i += 1

        axes[-1].set_xlabel("Time (s)")
        self.time_fig.tight_layout()
        self.time_canvas.draw()

    def _export_time_terminals(self):
        res = self.last_time_result
        if res is None:
            return self._not_solved()
        self._export_traces(res, "time_terminal_voltages", "Terminal voltages", "V",
                            {"Primary,1": res["vg_time"][0], "Secondary,1": res["vg_time"][2]},
                            self.peaks_status)

    def _export_from_last_run(self):
        """Re-exports the voltage snapshot at the Export time field's current
        value from the last solve's cached results -- picking a different
        instant out of an already-solved waveform needs no new solve, since
        the whole time range was computed in one go."""
        res = self.last_time_result
        if res is None:
            messagebox.showinfo("Nothing solved yet",
                                "Run the time-domain simulation once first, then any "
                                "number of instants can be exported from it.")
            return
        try:
            self._export_voltages_at_time(
                res["v_time"], res["t"], self.N1, self.N2, res["A"], res["T"],
                res["tr"], res["num_harm"], res["exc_nodes"],
                self.export_time_var.get(), res["phase_shift"])
        except Exception as exc:
            messagebox.showerror("Error", str(exc))

    # ------------------------------------------------------------------
    # Flat Spectrum tab
    # ------------------------------------------------------------------
    def _build_flat_tab(self, first_secondary, second_secondary):
        controls = self._make_scrollable_controls(self.flat_tab)

        p = ttk.LabelFrame(controls, text="Flat spectrum parameters")
        p.pack(fill="x", pady=4)
        self.flatA_var = tk.DoubleVar(value=1000.0)
        self.flatT_var = tk.DoubleVar(value=1e-4)
        self.flat_numharm_var = tk.IntVar(value=1000)
        self.flat_exc_var = tk.StringVar(value="0.85, 0, 2.2, 0")
        self.flat_phase_shift_var = tk.DoubleVar(value=0.0)
        self._param_row(p, 0, "Amplitude A", self.flatA_var)
        self._param_row(p, 1, "Period T (s)", self.flatT_var)
        self._param_row(p, 2, "Num. harmonics", self.flat_numharm_var)
        ttk.Label(p, text="Excitation [Prim1,Prim2,Sec1,Sec2]").grid(row=3, column=0, sticky="w", padx=4, pady=2)
        ttk.Entry(p, textvariable=self.flat_exc_var, width=22).grid(row=3, column=1, padx=4, pady=2)
        ttk.Label(p, text="Phase shift Secondary vs Primary (deg)").grid(row=4, column=0, sticky="w", padx=4, pady=2)
        ttk.Entry(p, textvariable=self.flat_phase_shift_var, width=12).grid(row=4, column=1, sticky="w", padx=4, pady=2)

        metrics = ttk.LabelFrame(controls, text="Metrics to plot")
        metrics.pack(fill="x", pady=4)

        self.show_impedance = tk.BooleanVar(value=True)
        ttk.Checkbutton(metrics, text="Impedance (Vexc,Sec1 / I(turn))", variable=self.show_impedance).grid(row=0, column=0, columnspan=4, sticky="w", pady=(4, 0))
        self.imp_turn = tk.StringVar(value=first_secondary)
        ttk.Label(metrics, text="turn:").grid(row=1, column=0, sticky="e")
        self.imp_turn_combo = ttk.Combobox(metrics, textvariable=self.imp_turn, values=self.turn_choices, width=8, state="readonly")
        self.imp_turn_combo.grid(row=1, column=1, sticky="w", pady=2)
        self._export_button(metrics, lambda: self._export_metric(
            self.flat_result, lambda: self._flat_metric("impedance"), self.flat_status)
            ).grid(row=1, column=3, sticky="e", padx=4, pady=2)
        self.show_ratio = tk.BooleanVar(value=True)
        ttk.Checkbutton(metrics, text="Transformation ratio  I(A)/I(B)", variable=self.show_ratio).grid(row=2, column=0, columnspan=4, sticky="w", pady=(8, 0))
        self.ratio_a = tk.StringVar(value=self.turn_choices[0])
        self.ratio_b = tk.StringVar(value=first_secondary)
        self.ratio_a_combo = ttk.Combobox(metrics, textvariable=self.ratio_a, values=self.turn_choices, width=8, state="readonly")
        self.ratio_a_combo.grid(row=3, column=0, padx=2, pady=2)
        ttk.Label(metrics, text="/").grid(row=3, column=1)
        self.ratio_b_combo = ttk.Combobox(metrics, textvariable=self.ratio_b, values=self.turn_choices, width=8, state="readonly")
        self.ratio_b_combo.grid(row=3, column=2, padx=2, pady=2)
        self._export_button(metrics, lambda: self._export_metric(
            self.flat_result, lambda: self._flat_metric("ratio"), self.flat_status)
            ).grid(row=3, column=3, sticky="e", padx=4, pady=2)
        self.show_amplification = tk.BooleanVar(value=True)
        ttk.Checkbutton(metrics, text="Amplification factor  (V(A)-V(B))/Vexc,Sec1", variable=self.show_amplification).grid(row=4, column=0, columnspan=4, sticky="w", pady=(8, 0))
        self.amp_a = tk.StringVar(value=first_secondary)
        self.amp_b = tk.StringVar(value=second_secondary)
        self.amp_a_combo = ttk.Combobox(metrics, textvariable=self.amp_a, values=self.turn_choices, width=8, state="readonly")
        self.amp_a_combo.grid(row=5, column=0, padx=2, pady=2)
        ttk.Label(metrics, text="-").grid(row=5, column=1)
        self.amp_b_combo = ttk.Combobox(metrics, textvariable=self.amp_b, values=self.turn_choices, width=8, state="readonly")
        self.amp_b_combo.grid(row=5, column=2, padx=2, pady=2)
        self._export_button(metrics, lambda: self._export_metric(
            self.flat_result, lambda: self._flat_metric("amplification"), self.flat_status)
            ).grid(row=5, column=3, sticky="e", padx=4, pady=2)
        self._measured_box(controls)
        ttk.Button(controls, text="Run & Plot", command=self._run_flat_spectrum).pack(fill="x", pady=8)
        self.flat_status = ttk.Label(controls, justify="left", wraplength=310, foreground="#444")
        self.flat_status.pack(anchor="w", pady=(0, 6))

        self.flat_fig, self.flat_canvas, self.flat_view = self._make_scrollable_plot(self.flat_tab)

    def _flat_metric(self, kind):
        """(file name, title, unit, numerator, denominator) of one metric, from
        the cached solve and the turns currently selected."""
        res, N1, N2 = self.flat_result, self.N1, self.N2
        i_arr, v_exc = res["i_arr"], res["vg_arr"][:, 2, 0]
        current = lambda label: i_arr[:, swf.turn_current_index(*parse_turn_label(label), N1, N2), 0]
        if kind == "impedance":
            turn = self.imp_turn.get()
            return (f"flat_impedance_{turn}", f"Impedance seen at {turn}  (Vexc,Sec1 / I)", "ohm",
                    v_exc, current(turn))
        if kind == "ratio":
            a, b = self.ratio_a.get(), self.ratio_b.get()
            return (f"flat_ratio_{a}_{b}", f"Transformation ratio  I({a}) / I({b})", "",
                    current(a), current(b))
        a, b = self.amp_a.get(), self.amp_b.get()
        va = swf.get_turn_voltage_freq(res["v_freq"], *parse_turn_label(a), N1, N2)
        vb = swf.get_turn_voltage_freq(res["v_freq"], *parse_turn_label(b), N1, N2)
        return (f"flat_amplification_{a}_{b}",
                f"Amplification factor  (V({a})-V({b})) / Vexc,Sec1", "", va - vb, v_exc)

    def _run_flat_spectrum(self):
        try:
            C, L, R, K, H, C_K, C_H = self._common_matrices()
            N1, N2 = self.N1, self.N2

            A = self.flatA_var.get()
            T = self.flatT_var.get()
            num_harm = self.flat_numharm_var.get()
            exc_nodes = self._parse_excitation(self.flat_exc_var.get())

            freqs, amps = swf.get_flat_spectrum(A, T, num_harm)
            # Same amplitude series for both windings: a flat spectrum is one
            # constant-amplitude drive, with no rise time and no per-winding
            # harmonic count to differ over. Passing `amps` twice reproduces
            # exactly what this tab did before the time-domain tab gained
            # separate primary/secondary trapezoids.
            vg_list = self._shifted_vg_vectors(freqs, amps, amps, exc_nodes,
                                               self.flat_phase_shift_var.get(), 1.0 / T)
            v_freq_res, i_freq_res = swf.solve_system_spectrum(freqs, vg_list, C_K, K, C_H, H, R, L)

            self.flat_result = {
                "freqs": np.asarray(freqs), "v_freq": v_freq_res,
                "i_arr": np.array(i_freq_res), "vg_arr": np.array(vg_list),
                "inputs": self._run_inputs(),
                "settings": {"model": "all sources", "amplitude": A, "period_s": T,
                             "num_harmonics": num_harm, "excitation": exc_nodes,
                             "phase_shift_deg": self.flat_phase_shift_var.get()}}

            plots = [self._flat_metric(kind)[1:] for kind, shown in (
                ("impedance", self.show_impedance), ("ratio", self.show_ratio),
                ("amplification", self.show_amplification)) if shown.get()]

            if not plots:
                messagebox.showinfo("Nothing to plot", "Check at least one metric.")
                return

            self._fit_plot(self.flat_view, 2 * len(plots))
            self.flat_fig.clear()
            self._imp_axes["flat"] = None
            axes = self.flat_fig.subplots(2 * len(plots), 1, sharex=True)
            if len(plots) == 1:
                axes = [axes[0], axes[1]]

            for k, (title, _unit, num, den) in enumerate(plots):
                ratio = self._ratio(num, den)
                mag = np.abs(ratio)
                phase = np.angle(ratio, deg=True)

                ax_mag = axes[2 * k]
                ax_phase = axes[2 * k + 1]
                ax_mag.loglog(freqs, mag, color="blue", linewidth=1.5)
                ax_mag.set_title(title, fontsize=10)
                ax_mag.set_ylabel("Magnitude")
                ax_mag.grid(True, which="both", ls="--")
                ax_phase.semilogx(freqs, phase, color="red", linewidth=1.5)
                ax_phase.set_ylabel("Phase (deg)")
                ax_phase.grid(True, which="both", ls="--")

            if self.show_impedance.get():  # always the first metric plotted
                self._imp_axes["flat"] = axes[0]
                self._draw_measured("flat")
            axes[-1].set_xlabel("Frequency (Hz)")
            self.flat_fig.tight_layout()
            self.flat_canvas.draw()
        except Exception as exc:
            messagebox.showerror("Error", str(exc))


    # ------------------------------------------------------------------
    # Loaded-terminal tabs
    # ------------------------------------------------------------------
    # The two tabs below solve the SAME winding as the two above, but with the
    # secondary terminals closed onto a load instead of driven by sources --
    # SWF.solve_loaded()'s bordered system, where the LV terminal voltages
    # become unknowns solved alongside v and i.
    #
    # Nothing above is touched: _run_time_domain/_run_flat_spectrum and
    # solve_system_spectrum stay exactly as they were, so the all-sources
    # results are unchanged and the two can be compared directly.
    #
    # Only the PRIMARY terminals are sources here. There is no excitation
    # vector and no primary/secondary phase shift, because the secondary is no
    # longer driven -- its voltage is an output of the solve, set by the load.

    def _source_box(self, parent, with_rise_time):
        """Primary-terminal source settings. Self-contained rather than read
        from the all-sources tabs: here only the primary is driven, so a
        four-entry excitation vector would be three-quarters meaningless."""
        box = ttk.LabelFrame(parent, text="Source terminals")
        box.pack(fill="x", pady=4)
        v = {}
        v["A"] = tk.DoubleVar(value=1000.0)
        v["T"] = tk.DoubleVar(value=1e-4)
        v["tr"] = tk.DoubleVar(value=0.0)
        v["nh"] = tk.IntVar(value=200)
        v["hv1"] = tk.DoubleVar(value=0.869)
        v["hv2"] = tk.DoubleVar(value=0.0)
        rows = [("Amplitude A (V)", v["A"]), ("Period T (s)", v["T"])]
        if with_rise_time:
            rows.append(("Rise time tr (s)", v["tr"]))
        rows += [("Num. harmonics", v["nh"]),
                 ("terminal 1 weight", v["hv1"]), ("terminal 2 weight", v["hv2"])]
        for r, (label, var) in enumerate(rows):
            ttk.Label(box, text=label, width=18).grid(row=r, column=0, sticky="w", padx=4, pady=2)
            ttk.Entry(box, textvariable=var, width=12).grid(row=r, column=1, padx=4, pady=2)
        ttk.Label(box, justify="left", wraplength=300, foreground="#666", text=(
            "The two weights scale the source at each DRIVEN terminal (chosen "
            "below), like the excitation vector entries of the other tabs. The "
            "loaded winding is not driven -- its voltage comes out of the solve."
        )).grid(row=len(rows), column=0, columnspan=2, sticky="w", padx=4, pady=(2, 4))
        return v

    def _load_box(self, parent):
        """Which two terminals are driven, which two carry the load, and how.

        The model is symmetric, so driving the secondary and loading the
        primary is the same formulation with S and T swapped -- not a separate
        derivation -- which is why this is a plain choice rather than two
        different code paths."""
        box = ttk.LabelFrame(parent, text="Source / load arrangement")
        box.pack(fill="x", pady=4)
        driven = tk.StringVar(value="primary")
        row = ttk.Frame(box)
        row.pack(anchor="w", padx=6, pady=(4, 2))
        ttk.Label(row, text="source on").pack(side="left")
        ttk.Radiobutton(row, text="Primary (1,2)", variable=driven,
                        value="primary").pack(side="left", padx=4)
        ttk.Radiobutton(row, text="Secondary (3,4)", variable=driven,
                        value="secondary").pack(side="left", padx=4)
        ttk.Label(box, foreground="#666",
                  text="the other winding's two terminals carry the load"
                  ).pack(anchor="w", padx=10)
        case = tk.StringVar(value="A")
        ttk.Radiobutton(box, text="A: floating ZL across the two load terminals",
                        variable=case, value="A").pack(anchor="w", padx=6, pady=(4, 0))
        ttk.Radiobutton(box, text="B: last-turn terminal grounded, ZL to ground",
                        variable=case, value="B").pack(anchor="w", padx=6)
        form = ttk.Frame(box)
        form.pack(anchor="w", padx=6, pady=4)
        rl = tk.DoubleVar(value=50.0)
        ll = tk.DoubleVar(value=0.0)
        cl = tk.DoubleVar(value=0.0)
        ttk.Label(form, text="R_load (ohm)", width=14).grid(row=0, column=0, sticky="w")
        ttk.Entry(form, textvariable=rl, width=12).grid(row=0, column=1, padx=4, pady=1)
        ttk.Label(form, text="L_load (H)", width=14).grid(row=1, column=0, sticky="w")
        ttk.Entry(form, textvariable=ll, width=12).grid(row=1, column=1, padx=4, pady=1)
        ttk.Label(form, text="C_load (F)", width=14).grid(row=2, column=0, sticky="w")
        ttk.Entry(form, textvariable=cl, width=12).grid(row=2, column=1, padx=4, pady=1)
        ttk.Label(box, justify="left", wraplength=300, foreground="#666",
                  text="ZL = R_load + jw*L_load + 1/(jw*C_load), in series. "
                       "C_load = 0 means no capacitor; R = L = 0 with C > 0 "
                       "is a purely capacitive load.").pack(anchor="w", padx=6, pady=(0, 4))
        return driven, case, rl, ll, cl

    @staticmethod
    def _zl_text(rl, ll, cl):
        text = f"ZL = {rl.get():g} + jw*{ll.get():g}"
        if cl.get():
            text += f" + 1/(jw*{cl.get():g})"
        return text

    def _loaded_sweep(self, freqs, amps, hv1, hv2, driven, case, rl, ll, cl=0.0):
        """The loaded solve over all harmonics -- SWF.solve_loaded_spectrum()
        does the circuit work; this only supplies the matrices."""
        C, L, R, K, H, C_K, C_H = self._common_matrices()
        connection = "floating" if case == "A" else "grounded"
        return swf.solve_loaded_spectrum(freqs, amps, driven, connection, hv1, hv2,
                                         rl, ll, C, R, L, K, H, C_K, C_H,
                                         self.N1, self.N2, CL=cl)

    # ---------------- Time response with a load ----------------
    def _build_time_load_tab(self):
        controls = self._make_scrollable_controls(self.time_load_tab)
        self.tl_src = self._source_box(controls, with_rise_time=True)
        self.tl_driven, self.tl_case, self.tl_rl, self.tl_ll, self.tl_cl = self._load_box(controls)

        exp = ttk.LabelFrame(controls, text="Export to FEMM (voltage snapshot)")
        exp.pack(fill="x", pady=4)
        self.tl_export_time = tk.DoubleVar(value=0.0)
        ttk.Label(exp, text="Export time t (s)", width=18).grid(row=0, column=0, sticky="w", padx=4, pady=2)
        ttk.Entry(exp, textvariable=self.tl_export_time, width=12).grid(row=0, column=1, padx=4, pady=2)
        ttk.Button(exp, text="Set to T/4", width=10,
                   command=lambda: self.tl_export_time.set(self.tl_src["T"].get() / 4.0)
                   ).grid(row=0, column=2, padx=4, pady=2)
        ttk.Button(exp, text="Export at this time (no re-solve)",
                   command=self._tl_export_from_last_run
                   ).grid(row=1, column=0, columnspan=3, sticky="we", padx=4, pady=2)
        ttk.Label(exp, justify="left", wraplength=290, foreground="#666", text=(
            "Every ring's ACTUAL voltage at this one instant, written to the same "
            "hf_voltages.json the FEMM electrostatic run reads -- so a loaded "
            "solution can drive it just as an all-sources one can."
        )).grid(row=2, column=0, columnspan=3, sticky="w", padx=4, pady=(0, 2))

        also = ttk.Frame(controls)
        also.pack(fill="x", pady=(2, 0))
        also.columnconfigure(0, weight=1)
        ttk.Label(also, text="Winding terminal voltages (top plot)").grid(row=0, column=0, sticky="w")
        self._export_button(also, lambda: self._tl_export_json("terminals")).grid(row=0, column=1, padx=6, pady=1)
        self.tl_show_iload = tk.BooleanVar(value=False)
        ttk.Checkbutton(also, variable=self.tl_show_iload,
                        text="Also plot the load current",
                        command=self._replot_time_load).grid(row=1, column=0, sticky="w")
        self._export_button(also, lambda: self._tl_export_json("load_current")).grid(row=1, column=1, padx=6, pady=1)
        self.tl_show_spec = tk.BooleanVar(value=False)
        ttk.Checkbutton(also, variable=self.tl_show_spec,
                        text="Also plot the frequency spectrum",
                        command=self._replot_time_load).grid(row=2, column=0, sticky="w")
        self._export_button(also, lambda: self._tl_export_json("spectrum")).grid(row=2, column=1, padx=6, pady=1)

        self.tl_pairs = []
        vp = ttk.LabelFrame(controls, text="Turn-to-turn voltages (pick 2 turns per trace)")
        vp.pack(fill="x", pady=4)
        self.tl_a = tk.StringVar(value=self.turn_choices[0])
        self.tl_b = tk.StringVar(value=self.turn_choices[1] if len(self.turn_choices) > 1
                                 else self.turn_choices[0])
        self.tl_a_combo = ttk.Combobox(vp, textvariable=self.tl_a, values=self.turn_choices,
                                       width=8, state="readonly")
        self.tl_a_combo.grid(row=0, column=0, padx=4, pady=2)
        ttk.Label(vp, text="-").grid(row=0, column=1)
        self.tl_b_combo = ttk.Combobox(vp, textvariable=self.tl_b, values=self.turn_choices,
                                       width=8, state="readonly")
        self.tl_b_combo.grid(row=0, column=2, padx=4, pady=2)
        ttk.Button(vp, text="Add pair", command=self._tl_add_pair).grid(row=0, column=3, padx=6)
        self.tl_pair_list = tk.Listbox(vp, height=5, width=26)
        self.tl_pair_list.grid(row=1, column=0, columnspan=4, sticky="we", padx=4, pady=2)
        ttk.Button(vp, text="Remove selected", command=self._tl_remove_pair
                   ).grid(row=2, column=0, columnspan=3, pady=2)
        self._export_button(vp, lambda: self._export_pairs(
            self.tl_result, self.tl_pair_list, self.tl_pairs, self._tl_vg_ref(), "time_load",
            self.tl_status)).grid(row=2, column=3, padx=6, pady=2)

        cur = ttk.LabelFrame(controls, text="Branch currents (ctrl/shift-click multiple)")
        cur.pack(fill="both", pady=4, expand=True)
        self.tl_current_list = tk.Listbox(cur, selectmode="extended", height=8,
                                          exportselection=False)
        for lab in self.turn_choices:
            self.tl_current_list.insert("end", lab)
        self.tl_current_list.pack(fill="both", expand=True, padx=4, pady=2)
        self.tl_current_list.bind("<<ListboxSelect>>", lambda e: self._replot_time_load())
        self._export_button(cur, lambda: self._export_currents(
            self.tl_result, self.tl_current_list, "time_load", self.tl_status)
            ).pack(anchor="w", padx=4, pady=2)

        ttk.Button(controls, text="Run & Plot", command=self._run_time_load).pack(fill="x", pady=8)
        self.tl_status = ttk.Label(controls, justify="left", wraplength=310, foreground="#444")
        self.tl_status.pack(anchor="w", pady=(0, 6))

        self.tl_fig, self.tl_canvas, self.tl_view = self._make_scrollable_plot(self.time_load_tab)

    def _tl_add_pair(self):
        a, b = self.tl_a.get(), self.tl_b.get()
        if a == b:
            messagebox.showwarning("Invalid pair", "Pick two different turns.")
            return
        self.tl_pairs.append((a, b))
        self.tl_pair_list.insert("end", f"{a} - {b}")
        self._replot_time_load()

    def _tl_remove_pair(self):
        for idx in reversed(self.tl_pair_list.curselection()):
            self.tl_pair_list.delete(idx)
            del self.tl_pairs[idx]
        self._replot_time_load()

    def _run_time_load(self):
        """Solves once and caches everything the plots and the export need, so
        adding a trace or exporting another instant afterwards costs nothing --
        the same split the all-sources Time Waveforms tab uses, and for the same
        reason: the per-harmonic solve is the expensive part by far."""
        try:
            s = self.tl_src
            A, T, tr, nh = s["A"].get(), s["T"].get(), s["tr"].get(), s["nh"].get()
            hv1, hv2 = s["hv1"].get(), s["hv2"].get()
            driven, case = self.tl_driven.get(), self.tl_case.get()

            t = np.linspace(0, T, 100000)
            _, freqs, amps = swf.get_fourier_components(t, A, T, tr, nh)
            v_f, i_f, vout_f, iload_f, vt_f, vg_f = self._loaded_sweep(
                freqs, amps, hv1, hv2, driven, case,
                self.tl_rl.get(), self.tl_ll.get(), self.tl_cl.get())

            one = lambda seq: swf.reconstruct_time_domain(
                t, freqs, [np.array([[x]]) for x in seq])[0]
            self.tl_result = {
                "t": t,
                "vg_time": swf.reconstruct_time_domain(t, freqs, vg_f),
                "v_time": swf.reconstruct_time_domain(t, freqs, v_f),
                "i_time": swf.reconstruct_time_domain(t, freqs, i_f),
                "iload_t": one(iload_f),
                "vout_t": one(vout_f),
                "freqs": np.asarray(freqs),
                "vg_freq": np.hstack(vg_f),
                "A": A, "T": T, "tr": tr, "nh": nh,
                "hv1": hv1, "hv2": hv2, "driven": driven, "case": case,
                "inputs": self._run_inputs(),
                "settings": self._load_settings(driven, case, A, T, nh, hv1, hv2, self.tl_rl,
                                                self.tl_ll, self.tl_cl, rise_time_s=tr),
            }
            self._replot_time_load()
        except Exception as exc:
            messagebox.showerror("Error", str(exc))

    @staticmethod
    def _winding_traces(vg, driven, case):
        """(label, color, linestyle, trace) per winding, from a (4, n) array of
        terminal values -- vg_time or the per-harmonic phasors alike. The
        source winding and a floating load give the voltage across the
        winding; a grounded load (case B) holds its second terminal at 0V, so
        only its ungrounded first terminal is given."""
        out = []
        for winding, name, top, color in (("primary", "Prim", 0, "black"),
                                          ("secondary", "Sec", 2, "red")):
            if winding == driven:
                trace = vg[top] - vg[top + 1]
                label = f"V({name},1) - V({name},2)  [source]"
            elif case == "B":
                trace = vg[top]
                label = f"V({name},1)  [load, {name},2 grounded]"
            else:
                trace = vg[top] - vg[top + 1]
                label = f"V({name},1) - V({name},2)  [load]"
            out.append((label, color, "-" if winding == driven else "--", trace))
        return out

    def _replot_time_load(self):
        """Redraws from the cached solve. A no-op before the first run, since
        the trace widgets can be touched at any time."""
        res = getattr(self, "tl_result", None)
        if res is None:
            return
        t = res["t"]
        driven, case = res["driven"], res["case"]
        vg_time = res["vg_time"]
        # Floating load: the last turn sits at its solved terminal potential.
        # Grounded load: the last turn is the 0V reference.
        vg_ref = self._tl_vg_ref()

        sel = list(self.tl_current_list.curselection())
        show_spec = self.tl_show_spec.get() and "vg_freq" in res
        n_time = 1 + (1 if self.tl_show_iload.get() else 0) + len(self.tl_pairs) + len(sel)
        n_plots = n_time + (1 if show_spec else 0)
        self._fit_plot(self.tl_view, n_plots)
        self.tl_fig.clear()
        axes = np.atleast_1d(self.tl_fig.subplots(n_plots, 1))
        # Time panels share their x-axis; the spectrum (last) has its own.
        for ax in axes[1:n_time]:
            ax.sharex(axes[0])

        # The voltage ACROSS each winding -- the difference between its two
        # terminals -- rather than the four terminal potentials separately.
        # That is v_HV and v_LV as Fig. 3 draws them, and it does not depend on
        # where the reference node sits. Both on one axes: comparing the driven
        # winding against the loaded one is the point.
        # With a grounded load (case B) the load winding's second terminal is
        # held at 0V, so only its ungrounded first terminal is plotted.
        for label, color, ls, trace in self._winding_traces(vg_time, driven, case):
            axes[0].plot(t, trace, color=color, linestyle=ls, label=label)
        axes[0].set_title(
            f"Winding terminal voltages -- source on {driven}, case {case}, "
            f"{self._zl_text(self.tl_rl, self.tl_ll, self.tl_cl)}", fontsize=9)
        axes[0].set_ylabel("V")
        axes[0].legend(loc="upper right", fontsize=8)
        axes[0].grid(True)

        ax_i = 1
        if self.tl_show_iload.get():
            axes[ax_i].plot(t, res["iload_t"], color="darkgreen")
            axes[ax_i].set_title("Load current", fontsize=9)
            axes[ax_i].set_ylabel("A")
            axes[ax_i].grid(True)
            ax_i += 1

        for a, b in self.tl_pairs:
            wa, ta = parse_turn_label(a)
            wb, tb = parse_turn_label(b)
            va = self._turn_trace(res["v_time"], vg_ref, wa, ta)
            vb = self._turn_trace(res["v_time"], vg_ref, wb, tb)
            axes[ax_i].plot(t, va - vb, color="blue")
            axes[ax_i].set_title(f"V({a}) - V({b})", fontsize=9)
            axes[ax_i].set_ylabel("V")
            axes[ax_i].grid(True)
            ax_i += 1

        for idx in sel:
            label = self.turn_choices[idx]
            w, tn = parse_turn_label(label)
            axes[ax_i].plot(t, res["i_time"][swf.turn_current_index(w, tn, self.N1, self.N2), :],
                            color="darkgreen")
            axes[ax_i].set_title(f"Current I({label})", fontsize=9)
            axes[ax_i].set_ylabel("A")
            axes[ax_i].grid(True)
            ax_i += 1

        axes[n_time - 1].set_xlabel("Time (s)")

        if show_spec:
            # Amplitude of each harmonic of the same two curves as the top
            # panel: reconstruct_time_domain() adds Re*sin + Im*cos per
            # harmonic, so |phasor| is that harmonic's peak amplitude. Each
            # winding is normalised to its OWN fundamental (lowest harmonic),
            # so the two share one scale that starts at 1.
            ax = axes[-1]
            f = res["freqs"]
            k1 = int(np.argmin(f))
            for label, color, ls, trace in self._winding_traces(res["vg_freq"], driven, case):
                amp = np.abs(trace)
                if amp[k1] == 0:
                    continue  # no fundamental to normalise by
                ax.plot(f, amp / amp[k1], color=color, linestyle=ls, linewidth=0.8,
                        marker="o", markersize=3, label=label)
            ax.set_yscale("log")
            ax.set_title(f"Frequency spectrum -- amplitude per harmonic, "
                         f"normalised to the fundamental ({f[k1]:g} Hz) of each winding",
                         fontsize=9)
            ax.set_xlabel("Frequency (Hz)")
            ax.set_ylabel("|V(f)| / |V(f1)|")
            ax.legend(loc="upper right", fontsize=8)
            ax.grid(True, which="both", alpha=0.4)

        self.tl_fig.tight_layout()
        self.tl_canvas.draw()
        self.tl_status.config(
            text=f"Source on {driven}, case {case}, "
                 f"{self._zl_text(self.tl_rl, self.tl_ll, self.tl_cl)}. "
                 f"Load voltage peak {np.max(np.abs(res['vout_t'])):.4g} V, "
                 f"current peak {np.max(np.abs(res['iload_t'])):.4g} A.")

    def _tl_vg_ref(self):
        """Terminal voltages to read the last turn from: the solved ones when
        the load is floating, None (0V reference) when it is grounded."""
        res = self.tl_result
        return res["vg_time"] if res is not None and res["case"] == "A" else None

    @staticmethod
    def _load_settings(driven, case, A, T, nh, hv1, hv2, rl, ll, cl, **extra):
        return {"model": "with load", "source_on": driven,
                "load": "A: floating" if case == "A" else "B: last turn grounded",
                "R_load_ohm": rl.get(), "L_load_H": ll.get(), "C_load_F": cl.get(),
                "amplitude_V": A, "period_s": T, "num_harmonics": nh,
                "terminal_weights": [hv1, hv2], **extra}

    def _tl_export_json(self, what):
        res = self.tl_result
        if res is None:
            return self._not_solved()
        try:
            if what == "load_current":
                return self._export_traces(res, "time_load_current", "Load current", "A",
                                           {"I(load)": res["iload_t"]}, self.tl_status)
            if what == "terminals":
                traces = {label: trace for label, _c, _ls, trace in self._winding_traces(
                    res["vg_time"], res["driven"], res["case"])}
                return self._export_traces(res, "time_load_terminal_voltages",
                                           "Winding terminal voltages", "V", traces, self.tl_status)
            k1 = int(np.argmin(res["freqs"]))
            spectra = {}
            for label, _c, _ls, trace in self._winding_traces(
                    res["vg_freq"], res["driven"], res["case"]):
                amp = np.abs(trace)
                spectra[label] = {
                    "amplitude": self._json_list(amp),
                    "phase_deg": self._json_list(np.angle(trace, deg=True)),
                    "normalised_to_fundamental": (self._json_list(amp / amp[k1])
                                                  if amp[k1] else None)}
            self._save_json("time_load_spectrum", {
                "quantity": "Frequency spectrum of the winding terminal voltages", "unit": "V",
                "frequency_Hz": self._json_list(res["freqs"]), "spectra": spectra,
                "settings": res["settings"], "inputs": res["inputs"]}, self.tl_status)
        except Exception as exc:
            messagebox.showerror("Error", str(exc))

    def _tl_export_from_last_run(self):
        """Writes the per-ring voltage snapshot from the cached loaded solve,
        into the same hf_voltages.json the all-sources tab writes -- the FEMM
        electrostatic run reads that one file and does not care which of the two
        produced it."""
        res = getattr(self, "tl_result", None)
        if res is None:
            messagebox.showinfo("Nothing solved yet",
                                "Run the loaded time-domain solve once first.")
            return
        try:
            # The driven terminals' weights placed in their own slots of the
            # four-entry excitation record, so the exported provenance says
            # which winding was driving and how hard.
            nodes = [0.0, 0.0, 0.0, 0.0]
            base = 0 if res["driven"] == "primary" else 2
            nodes[base], nodes[base + 1] = res["hv1"], res["hv2"]
            self._export_voltages_at_time(
                res["v_time"], res["t"], self.N1, self.N2, res["A"], res["T"],
                (res["tr"], res["tr"]), (res["nh"], res["nh"]), nodes,
                self.tl_export_time.get(), 0.0, status=self.tl_status,
                vg_time=res["vg_time"] if res["case"] == "A" else None)
        except Exception as exc:
            messagebox.showerror("Error", str(exc))

    # ---------------- Flat frequency response with a load ----------------
    def _build_flat_load_tab(self):
        controls = self._make_scrollable_controls(self.flat_load_tab)
        self.fl_src = self._source_box(controls, with_rise_time=False)
        self.fl_driven, self.fl_case, self.fl_rl, self.fl_ll, self.fl_cl = self._load_box(controls)

        first_secondary = self.turn_choices[self.N1] if self.N2 >= 1 else self.turn_choices[0]
        second_secondary = self.turn_choices[self.N1 + 1] if self.N2 >= 2 else first_secondary

        m = ttk.LabelFrame(controls, text="Metrics to plot")
        m.pack(fill="x", pady=4)
        # The same three metrics the all-sources Flat Spectrum tab offers, so
        # the two tabs can be read side by side.
        self.fl_show_imp = tk.BooleanVar(value=True)
        ttk.Checkbutton(m, text="Impedance (applied source / I(turn))", variable=self.fl_show_imp
                        ).grid(row=2, column=0, columnspan=4, sticky="w", pady=(4, 0))
        self.fl_imp_turn = tk.StringVar(value=self.turn_choices[0])
        ttk.Label(m, text="turn:").grid(row=3, column=0, sticky="e")
        self.fl_imp_combo = ttk.Combobox(m, textvariable=self.fl_imp_turn,
                                         values=self.turn_choices, width=8, state="readonly")
        self.fl_imp_combo.grid(row=3, column=1, sticky="w", pady=2)
        self._export_button(m, lambda: self._export_metric(
            self.fl_result, lambda: self._fl_metric("impedance"), self.fl_status)
            ).grid(row=3, column=3, sticky="e", padx=4, pady=2)

        self.fl_show_ratio = tk.BooleanVar(value=True)
        ttk.Checkbutton(m, text="Transformation ratio  V(A)/V(B)", variable=self.fl_show_ratio
                        ).grid(row=4, column=0, columnspan=4, sticky="w", pady=(8, 0))
        self.fl_ratio_a = tk.StringVar(value=self.turn_choices[0])
        self.fl_ratio_b = tk.StringVar(value=first_secondary)
        self.fl_ratio_a_combo = ttk.Combobox(m, textvariable=self.fl_ratio_a,
                                             values=self.turn_choices, width=8, state="readonly")
        self.fl_ratio_a_combo.grid(row=5, column=0, padx=2, pady=2)
        ttk.Label(m, text="/").grid(row=5, column=1)
        self.fl_ratio_b_combo = ttk.Combobox(m, textvariable=self.fl_ratio_b,
                                             values=self.turn_choices, width=8, state="readonly")
        self.fl_ratio_b_combo.grid(row=5, column=2, padx=2, pady=2)
        self._export_button(m, lambda: self._export_metric(
            self.fl_result, lambda: self._fl_metric("ratio"), self.fl_status)
            ).grid(row=5, column=3, sticky="e", padx=4, pady=2)

        self.fl_show_amp = tk.BooleanVar(value=True)
        ttk.Checkbutton(m, text="Amplification factor  (V(A)-V(B))/applied source", variable=self.fl_show_amp
                        ).grid(row=6, column=0, columnspan=4, sticky="w", pady=(8, 0))
        self.fl_amp_a = tk.StringVar(value=first_secondary)
        self.fl_amp_b = tk.StringVar(value=second_secondary)
        self.fl_amp_a_combo = ttk.Combobox(m, textvariable=self.fl_amp_a,
                                           values=self.turn_choices, width=8, state="readonly")
        self.fl_amp_a_combo.grid(row=7, column=0, padx=2, pady=2)
        ttk.Label(m, text="-").grid(row=7, column=1)
        self.fl_amp_b_combo = ttk.Combobox(m, textvariable=self.fl_amp_b,
                                           values=self.turn_choices, width=8, state="readonly")
        self.fl_amp_b_combo.grid(row=7, column=2, padx=2, pady=2)
        self._export_button(m, lambda: self._export_metric(
            self.fl_result, lambda: self._fl_metric("amplification"), self.fl_status)
            ).grid(row=7, column=3, sticky="e", padx=4, pady=2)

        self._measured_box(controls)
        ttk.Button(controls, text="Run & Plot", command=self._run_flat_load).pack(fill="x", pady=8)
        self.fl_status = ttk.Label(controls, justify="left", wraplength=310, foreground="#444")
        self.fl_status.pack(anchor="w", pady=(0, 6))

        self.fl_fig, self.fl_canvas, self.fl_view = self._make_scrollable_plot(self.flat_load_tab)

    def _fl_metric(self, kind):
        """_flat_metric() for the loaded model."""
        res = self.fl_result
        # The APPLIED source, on whichever winding is driven: the voltage
        # across its two terminals. Taking it from the driven side (rather
        # than always from Secondary1, as the all-sources tab does) is what
        # keeps the impedance below an input impedance -- dividing by a
        # current on the driven side by a voltage that is itself an
        # unknown on the loaded side would not be one.
        top, vref_name = (0, "Vsrc,Prim") if res["driven"] == "primary" else (2, "Vsrc,Sec")
        vref = res["vg_arr"][:, top, 0] - res["vg_arr"][:, top + 1, 0]
        # Same rule as the time tab: real last-turn potential when floating,
        # 0V reference when grounded.
        vg_ref = res["vg_freq"] if res["case"] == "A" else None
        volt = lambda label: self._turn_phasors(res["v_freq"], vg_ref, *parse_turn_label(label))
        if kind == "impedance":
            turn = self.fl_imp_turn.get()
            cidx = swf.turn_current_index(*parse_turn_label(turn), self.N1, self.N2)
            return (f"flat_load_impedance_{turn}",
                    f"Impedance seen at {turn}  ({vref_name} / I)", "ohm",
                    vref, res["i_arr"][:, cidx, 0])
        if kind == "ratio":
            # Voltage ratio, not current ratio: with one winding loaded the
            # turns ratio shows up in the node VOLTAGES, while the currents
            # are set by the load as much as by the winding.
            a, b = self.fl_ratio_a.get(), self.fl_ratio_b.get()
            return (f"flat_load_ratio_{a}_{b}", f"Transformation ratio  V({a}) / V({b})", "",
                    volt(a), volt(b))
        a, b = self.fl_amp_a.get(), self.fl_amp_b.get()
        return (f"flat_load_amplification_{a}_{b}",
                f"Amplification factor  (V({a})-V({b})) / {vref_name}", "",
                volt(a) - volt(b), vref)

    def _run_flat_load(self):
        try:
            s = self.fl_src
            A, T, nh = s["A"].get(), s["T"].get(), s["nh"].get()
            hv1, hv2 = s["hv1"].get(), s["hv2"].get()

            freqs, amps = swf.get_flat_spectrum(A, T, nh)
            v_f, i_f, vout_f, iload_f, vt_f, vg_f = self._loaded_sweep(
                freqs, amps, hv1, hv2, self.fl_driven.get(), self.fl_case.get(),
                self.fl_rl.get(), self.fl_ll.get(), self.fl_cl.get())

            driven, case = self.fl_driven.get(), self.fl_case.get()
            self.fl_result = {
                "freqs": np.asarray(freqs), "v_freq": v_f, "vg_freq": vg_f,
                "i_arr": np.array(i_f), "vg_arr": np.array(vg_f),
                "driven": driven, "case": case, "inputs": self._run_inputs(),
                "settings": self._load_settings(driven, case, A, T, nh, hv1, hv2, self.fl_rl,
                                                self.fl_ll, self.fl_cl)}

            plots = [self._fl_metric(kind)[1:] for kind, shown in (
                ("impedance", self.fl_show_imp), ("ratio", self.fl_show_ratio),
                ("amplification", self.fl_show_amp)) if shown.get()]
            if not plots:
                messagebox.showinfo("Nothing to plot", "Check at least one metric.")
                return

            self._fit_plot(self.fl_view, 2 * len(plots))
            self.fl_fig.clear()
            self._imp_axes["fl"] = None
            axes = self.fl_fig.subplots(2 * len(plots), 1, sharex=True)
            if len(plots) == 1:
                axes = [axes[0], axes[1]]
            for k, (title, _unit, num, den) in enumerate(plots):
                ratio = self._ratio(num, den)
                axes[2 * k].loglog(freqs, np.abs(ratio), color="blue", linewidth=1.5)
                axes[2 * k].set_title(title, fontsize=9)
                axes[2 * k].set_ylabel("Magnitude")
                axes[2 * k].grid(True, which="both", ls="--")
                axes[2 * k + 1].semilogx(freqs, np.angle(ratio, deg=True), color="red", linewidth=1.5)
                axes[2 * k + 1].set_ylabel("Phase (deg)")
                axes[2 * k + 1].grid(True, which="both", ls="--")

            if self.fl_show_imp.get():  # always the first metric plotted
                self._imp_axes["fl"] = axes[0]
                self._draw_measured("fl")
            axes[-1].set_xlabel("Frequency (Hz)")
            self.fl_fig.tight_layout()
            self.fl_canvas.draw()
            self.fl_status.config(
                text=f"Source on {self.fl_driven.get()}, case {self.fl_case.get()}, "
                     f"{self._zl_text(self.fl_rl, self.fl_ll, self.fl_cl)}. "
                     f"{len(freqs)} harmonics solved.")
        except Exception as exc:
            messagebox.showerror("Error", str(exc))

class HFModelUI(tk.Tk):
    """Standalone window wrapping HFModelFrame -- kept so `python
    HF_model_ui.py` still works on its own. simulation_ui.py's master app
    embeds HFModelFrame directly instead of using this."""

    def __init__(self):
        super().__init__()
        self.title("HF Transformer Model")
        self.geometry("1300x850")
        HFModelFrame(self).pack(fill="both", expand=True)


if __name__ == "__main__":
    HFModelUI().mainloop()
