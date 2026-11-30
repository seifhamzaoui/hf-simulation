"""Thermal screen of simulation_ui.py: inputs of the analytical thermal model
(thermal_model.py), its results, the picture of its resistance network, and
the 3D finite-element check (thermal_fem.py) with the comparison.

The inputs are saved per project in <project>/thermal/thermal_settings.json;
config.json is only read (geometry, turn counts, litz fill factors)."""

import json
import os
import sys
import time
import tkinter as tk
from tkinter import ttk, messagebox

import numpy as np
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import thermal_model as tm  # noqa: E402  (puts the repo folder on sys.path)
import thermal_network_figure as tnf  # noqa: E402
import operating_point  # noqa: E402  (the config's operating point)

LAYER_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
INK, MUTED = "#0b0b0b", "#6f6d66"

INSULATIONS = (  # (settings key suffix, label)
    ("turn_ins_p", "Turn insulation, primary"),
    ("turn_ins_s", "Turn insulation, secondary"),
    ("layer_ins_p", "Between layers, primary"),
    ("layer_ins_s", "Between layers, secondary"),
    ("ps_ins", "Primary-secondary insulation"),
)


class ThermalFrame(ttk.Frame):
    def __init__(self, master, runner=None):
        super().__init__(master)
        self.runner = runner
        self.result = None
        self.fem = None
        self._fem_started = None
        self.st = tm.load_settings()
        self.vars = {}
        self.entries = {}

        pane = ttk.PanedWindow(self, orient="horizontal")
        pane.pack(fill="both", expand=True)
        left = ttk.Frame(pane)
        pane.add(left, weight=0)
        right = ttk.Frame(pane)
        pane.add(right, weight=1)

        canvas = tk.Canvas(left, highlightthickness=0, width=440)
        sb = ttk.Scrollbar(left, orient="vertical", command=canvas.yview)
        self.controls = ttk.Frame(canvas)
        self.controls.bind("<Configure>", lambda e: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.create_window((0, 0), window=self.controls, anchor="nw")
        canvas.configure(yscrollcommand=sb.set)
        canvas.pack(side="left", fill="both", expand=True)
        sb.pack(side="left", fill="y")
        canvas.bind("<MouseWheel>", lambda e: canvas.yview_scroll(int(-e.delta / 120), "units"))
        self._build_controls(self.controls)
        self._sync_waveform(quiet=True)

        self.nb = ttk.Notebook(right)
        self.nb.pack(fill="both", expand=True)
        self.text = self._text_tab("Results")
        self.fig_turns, self.cv_turns = self._fig_tab("Temperatures")
        self.fig_net, self.cv_net = self._fig_tab("Resistance network")
        self.cmp_text = self._text_tab("FEM comparison")
        tnf.draw(self.fig_net)
        self.cv_net.draw_idle()
        self._show_text(self.text, "Set the inputs on the left and press 'Compute (analytical)'.\n\n"
                        + self._geometry_text())
        if os.path.exists(tm.fem_result_path()):
            self._show_text(self.cmp_text, "A finite-element result exists for this project: compute "
                                           "the analytical model, then 'Load FEM result'.")

    # ------------------------------------------------------------ widgets
    def _text_tab(self, title):
        frame = ttk.Frame(self.nb)
        self.nb.add(frame, text=title)
        t = tk.Text(frame, wrap="none", font=("Consolas", 9))
        ys = ttk.Scrollbar(frame, orient="vertical", command=t.yview)
        xs = ttk.Scrollbar(frame, orient="horizontal", command=t.xview)
        t.configure(yscrollcommand=ys.set, xscrollcommand=xs.set, state="disabled")
        ys.pack(side="right", fill="y")
        xs.pack(side="bottom", fill="x")
        t.pack(fill="both", expand=True)
        return t

    def _fig_tab(self, title):
        frame = ttk.Frame(self.nb)
        self.nb.add(frame, text=title)
        fig = Figure(figsize=(9, 7))
        cv = FigureCanvasTkAgg(fig, master=frame)
        tb = NavigationToolbar2Tk(cv, frame, pack_toolbar=False)
        tb.update()
        tb.pack(side="bottom", fill="x")
        cv.get_tk_widget().pack(fill="both", expand=True)
        return fig, cv

    @staticmethod
    def _show_text(widget, text):
        widget.configure(state="normal")
        widget.delete("1.0", "end")
        widget.insert("end", text)
        widget.configure(state="disabled")

    def _var(self, key, kind=float):
        value = self.st.get(key, tm.DEFAULTS.get(key))
        if kind is bool:
            v = tk.BooleanVar(value=bool(value))
        elif kind is str:
            v = tk.StringVar(value="" if value is None else str(value))
        else:
            v = tk.StringVar(value=f"{value:g}" if isinstance(value, (int, float)) else "")
        self.vars[key] = (v, kind)
        return v

    def _row(self, parent, r, label, key, unit="", width=10, kind=float):
        ttk.Label(parent, text=label).grid(row=r, column=0, sticky="w", padx=4, pady=1)
        entry = ttk.Entry(parent, textvariable=self._var(key, kind), width=width)
        entry.grid(row=r, column=1, sticky="w", padx=4)
        self.entries[key] = entry
        if unit:
            ttk.Label(parent, text=unit, foreground=MUTED).grid(row=r, column=2, sticky="w")
        return entry

    def _material_row(self, parent, r, label, key, presets):
        """Material picker that fills the conductivity entry next to it."""
        ttk.Label(parent, text=label).grid(row=r, column=0, sticky="w", padx=4, pady=1)
        mat = self._var(f"material_{key}", str)
        k = self._var(f"k_{key}")
        box = ttk.Combobox(parent, textvariable=mat, values=list(presets) + ["custom"], width=20,
                           state="readonly")
        box.grid(row=r, column=1, sticky="w", padx=4)
        ttk.Entry(parent, textvariable=k, width=7).grid(row=r, column=2, sticky="w")
        ttk.Label(parent, text="W/m.K", foreground=MUTED).grid(row=r, column=3, sticky="w", padx=(2, 0))

        def picked(_e=None):
            if mat.get() in presets:
                k.set(f"{presets[mat.get()]:g}")
        box.bind("<<ComboboxSelected>>", picked)

    def _build_controls(self, root):
        geo = ttk.LabelFrame(root, text="Geometry (from config.json, read only)")
        geo.pack(fill="x", padx=6, pady=4)
        ttk.Label(geo, text="Turn shape").grid(row=0, column=0, sticky="w", padx=4)
        ttk.Combobox(geo, textvariable=self._var("shape", str), values=["circular", "rectangular"],
                     width=12, state="readonly").grid(row=0, column=1, sticky="w", padx=4)
        ttk.Label(geo, foreground=MUTED, wraplength=420, justify="left", text=(
            "circular = transformer_geometry.py, rectangular = transformer_geometry_rectangular.py "
            "-- the script the STEP model was built with. Radii, layers, insulation thicknesses "
            "and the core come from config.json. Only the winding of the first column is "
            "modelled (also with scnd_column_consideration).")).grid(
            row=1, column=0, columnspan=4, sticky="w", padx=4)

        loss = ttk.LabelFrame(root, text="Currents and losses (one column)")
        loss.pack(fill="x", padx=6, pady=4)
        self._row(loss, 0, "Primary current", "I_primary", "A rms")
        self._row(loss, 1, "Secondary current", "I_secondary", "A rms")
        self._row(loss, 2, "Frequency", "frequency", "Hz (fundamental)")
        ttk.Label(loss, text="Current waveform").grid(row=3, column=0, sticky="w", padx=4, pady=1)
        # The config's operating point (one row per frequency) is the default
        # when it has currents; triangle / sine stay for what-if studies.
        try:
            has_op = operating_point.has_currents(operating_point.read())
        except Exception:  # noqa: BLE001
            has_op = False
        if has_op:
            self.st["waveform"] = tm.WAVEFORM_CONFIG
        elif tm.is_config_waveform(self.st.get("waveform")):
            self.st["waveform"] = "triangle"
        wave = ttk.Combobox(loss, textvariable=self._var("waveform", str),
                            values=[tm.WAVEFORM_CONFIG, "triangle", "sine"], width=27, state="readonly")
        wave.grid(row=3, column=1, columnspan=3, sticky="w", padx=4)
        wave.bind("<<ComboboxSelected>>", lambda e: self._sync_waveform())
        self._row(loss, 4, "Triangle: rising part", "triangle_rise", "of the period (0.5 = symmetric)")
        self._row(loss, 5, "Core losses", "P_core", "W, whole core")
        hot = ttk.Frame(loss)
        hot.grid(row=6, column=0, columnspan=4, sticky="w", padx=4, pady=(2, 0))
        ttk.Checkbutton(hot, text="copper resistance at each turn's temperature (iterated), alpha",
                        variable=self._var("temperature_dependent_resistance", bool)).pack(side="left")
        ttk.Entry(hot, textvariable=self._var("alpha_copper"), width=8).pack(side="left", padx=2)
        ttk.Label(hot, text="1/K, sigma of config.json at").pack(side="left")
        ttk.Entry(hot, textvariable=self._var("T_ref_copper"), width=5).pack(side="left", padx=2)
        ttk.Label(hot, text="degC").pack(side="left")
        ttk.Label(loss, foreground=MUTED, wraplength=420, justify="left", text=(
            "With 'operating point (config)' the currents are those of the config's OPERATING POINT "
            "(Config Editor): the rms current of each winding at every frequency of its table; the "
            "fields above then show the total rms and the fundamental, read-only. The results also "
            "give the current densities and, from the square voltage of the fundamental row, the "
            "peak flux density B = V / (4 N f Ae) and the magnetizing current. "
            "Winding losses = Rdc(T) x sum over the current's frequencies of I_f^2 x Rac/Rdc(f). "
            "Rdc of each turn = its length / (sigma x n strands x pi d^2/4), strands from config.json; "
            "Rac/Rdc = 2Fr + (2/3) n^2 Gr (N/h)^2, the Fr/Gr formula of the HF model (strands from "
            "config.json, N turns of the column, h window height). A triangle of rms I has its peak "
            "at sqrt(3) I. Losses uniform in the copper and in the core.")).grid(
            row=7, column=0, columnspan=4, sticky="w", padx=4)
        self.loss_label = ttk.Label(loss, foreground=INK, wraplength=420, justify="left")
        self.loss_label.grid(row=8, column=0, columnspan=4, sticky="w", padx=4, pady=(2, 0))

        air = ttk.LabelFrame(root, text="Cooling")
        air.pack(fill="x", padx=6, pady=4)
        self._row(air, 0, "Air temperature", "T_air", "degC")
        self._row(air, 1, "Air speed (0 = natural)", "air_speed", "m/s")
        self._row(air, 2, "Emissivity, winding", "emissivity_winding", "0 = no radiation")
        self._row(air, 3, "Emissivity, core", "emissivity_core")
        ttk.Label(air, foreground=MUTED, wraplength=420, justify="left", text=(
            "Forced air flows along the column axis. Natural and forced convection are combined; "
            "radiation is added on every face except inside the space between the column and "
            "the winding.")).grid(row=4, column=0, columnspan=4, sticky="w", padx=4)

        cond = ttk.LabelFrame(root, text="Conductors (litz) and impregnation")
        cond.pack(fill="x", padx=6, pady=4)
        self._row(cond, 0, "Copper", "k_copper", "W/m.K")
        self._material_row(cond, 1, "Impregnation resin", "resin", tm.INSULATION_PRESETS)
        self._row(cond, 2, "Litz across the wire", "k_litz_transverse", "W/m.K (empty = computed)",
                  kind=str)
        self.litz_label = ttk.Label(cond, foreground=MUTED, wraplength=420, justify="left")
        self.litz_label.grid(row=3, column=0, columnspan=4, sticky="w", padx=4)
        self._update_litz_label()
        for key in ("k_copper", "k_resin"):
            self.vars[key][0].trace_add("write", lambda *_: self._update_litz_label())

        ins = ttk.LabelFrame(root, text="Insulation (Nomex / Kapton, impregnated)")
        ins.pack(fill="x", padx=6, pady=4)
        for r, (key, label) in enumerate(INSULATIONS):
            presets = dict(tm.INSULATION_PRESETS)
            if key in tm.CHANNEL_KEYS:
                presets[tm.AIR_CHANNEL] = 0.026  # k unused: the faces are cooled by the air instead
            self._material_row(ins, r, label, key, presets)
        ttk.Label(ins, foreground=MUTED, wraplength=420, justify="left", text=(
            "Typical values -- check the datasheet. The thin spaces between the parts are "
            "filled with the impregnation resin. 'Air channel (convection)' between layers or "
            "between primary and secondary: no insulation there, the two facing windings are "
            "cooled by the air in that open channel and radiate to each other.")).grid(row=len(INSULATIONS), column=0,
                                                          columnspan=4, sticky="w", padx=4)

        core = ttk.LabelFrame(root, text="Core")
        core.pack(fill="x", padx=6, pady=4)
        ttk.Label(core, text="Material").grid(row=0, column=0, sticky="w", padx=4)
        cmat = self._var("material_core", str)
        cbox = ttk.Combobox(core, textvariable=cmat, values=list(tm.CORE_PRESETS) + ["custom"],
                            width=24, state="readonly")
        cbox.grid(row=0, column=1, columnspan=2, sticky="w", padx=4)
        self._row(core, 1, "In the lamination plane", "k_core_plane", "W/m.K")
        self._row(core, 2, "Across the laminations (z)", "k_core_stack", "W/m.K")
        self._row(core, 3, "Air gap (entrefer) filling", "k_entrefer", "W/m.K")

        def core_picked(_e=None):
            if cmat.get() in tm.CORE_PRESETS:
                a, b = tm.CORE_PRESETS[cmat.get()]
                self.vars["k_core_plane"][0].set(f"{a:g}")
                self.vars["k_core_stack"][0].set(f"{b:g}")
        cbox.bind("<<ComboboxSelected>>", core_picked)

        btn = ttk.Frame(root)
        btn.pack(fill="x", padx=6, pady=6)
        ttk.Button(btn, text="Compute (analytical)", command=self.compute).pack(fill="x", pady=2)

        fem = ttk.LabelFrame(root, text="Finite elements (NGSolve 3D, STEP model)")
        fem.pack(fill="x", padx=6, pady=4)
        self._row(fem, 0, "Mesh size, winding", "fem_maxh_winding_mm", "mm")
        self._row(fem, 1, "Mesh size, core", "fem_maxh_core_mm", "mm")
        self._row(fem, 2, "Element order", "fem_order", "1 or 2", kind=int)
        self.vtk = tk.BooleanVar(value=False)
        ttk.Checkbutton(fem, text="also save the temperature field for ParaView (.vtu)",
                        variable=self.vtk).grid(row=3, column=0, columnspan=4, sticky="w", padx=4)
        ttk.Label(fem, foreground=MUTED, wraplength=420, justify="left", text=(
            "Solves the same problem on transformer_model_closed.step, with the heat transfer "
            "coefficients of the analytical model on the same faces: the comparison checks the "
            "conduction model. Runs in its own console window.")).grid(
            row=4, column=0, columnspan=4, sticky="w", padx=4)
        ttk.Button(fem, text="Run FEM", command=self.run_fem).grid(row=5, column=0, sticky="we", padx=4, pady=4)
        ttk.Button(fem, text="Load FEM result", command=self.load_fem).grid(row=5, column=1, columnspan=2,
                                                                          sticky="we", padx=4, pady=4)
        self.status = ttk.Label(root, foreground=MUTED, wraplength=440, justify="left")
        self.status.pack(fill="x", padx=8, pady=(0, 8))

    def _update_litz_label(self):
        try:
            cfg = tm.load_config()
            kcu, kr = float(self.vars["k_copper"][0].get()), float(self.vars["k_resin"][0].get())
            parts = []
            for w, name in (("ringp", "primary"), ("rings", "secondary")):
                fill = cfg.MATERIALS[w]["litz"]["fill_factor"]
                kt, kp = tm.litz_conductivities(fill, kcu, kr)
                parts.append(f"{name}: fill {fill:g} -> across {kt:.3g}, along {kp:.3g} W/m.K")
            self.litz_label.config(text="Computed from the copper fill factor (config.json):\n"
                                        + "\n".join(parts))
        except Exception as exc:  # noqa: BLE001
            self.litz_label.config(text=f"({exc})")

    def _geometry_text(self):
        try:
            geo = tm.geometry_from_config(tm.load_config(), self.vars["shape"][0].get())
            return tm.describe_geometry(geo)
        except Exception as exc:  # noqa: BLE001
            return f"Geometry: {exc}"

    # ------------------------------------------------------------ actions
    def _sync_waveform(self, quiet=False):
        """Config waveform: the current and frequency fields show the config's
        operating point (total rms over its frequencies, fundamental) and are
        read-only; triangle / sine: editable again."""
        config_mode = tm.is_config_waveform(self.vars["waveform"][0].get())
        if config_mode:
            try:
                st = tm.apply_operating_point({"waveform": tm.WAVEFORM_CONFIG})
            except ValueError as exc:
                if not quiet:
                    messagebox.showwarning("Operating point", str(exc))
                self.vars["waveform"][0].set("triangle")
                config_mode = False
            else:
                self.vars["waveform"][0].set(tm.WAVEFORM_CONFIG)
                for key in ("I_primary", "I_secondary", "frequency"):
                    self.vars[key][0].set(f"{st[key]:.6g}")
                spec = st["spectrum"]
                txt = lambda w: " + ".join(f"{i:g} A @ {f:g} Hz" for f, i in spec[w]) or "none"
                self.loss_label.config(text=(
                    f"Config operating point, rms currents -- primary: {txt('primary')}; "
                    f"secondary: {txt('secondary')}."))
        for key in ("I_primary", "I_secondary", "frequency", "triangle_rise"):
            if key in self.entries:
                self.entries[key].configure(state="disabled" if config_mode else "normal")
        if not config_mode and "triangle_rise" in self.entries:
            self.entries["triangle_rise"].configure(
                state="normal" if self.vars["waveform"][0].get() == "triangle" else "disabled")

    def _read_settings(self):
        st = dict(self.st)
        for key, (var, kind) in self.vars.items():
            raw = var.get()
            if kind is bool:
                st[key] = bool(raw)
                continue
            if kind is str:
                if key == "k_litz_transverse":
                    raw = raw.strip()
                    st[key] = float(raw) if raw else None
                else:
                    st[key] = raw
                continue
            try:
                st[key] = int(float(raw)) if kind is int else float(raw)
            except ValueError:
                raise ValueError(f"'{key}': {raw!r} is not a number") from None
        for key in ("k_copper", "k_resin", "k_core_plane", "k_core_stack", "k_entrefer") + \
                tuple(f"k_{k}" for k, _ in INSULATIONS):
            if st[key] <= 0:
                raise ValueError(f"{key} must be > 0")
        if not 0 < st["triangle_rise"] < 1:
            raise ValueError("the rising part of the triangle must be between 0 and 1 (0.5 = symmetric)")
        return st

    def compute(self):
        try:
            self.st = self._read_settings()
            self.result = tm.solve(self.st)
            tm.save_settings(self.st)
        except Exception as exc:  # noqa: BLE001
            messagebox.showerror("Thermal model", str(exc))
            return
        self._show_results()
        lo = self.result["losses"]
        self.loss_label.config(text="Computed: primary {:.2f} W (Rac/Rdc {:.3f}), secondary {:.2f} W "
                                    "(Rac/Rdc {:.3f}), core {:.2f} W".format(
                                        lo["primary"]["P_W"], lo["primary"]["ratio"],
                                        lo["secondary"]["P_W"], lo["secondary"]["ratio"],
                                        self.result["settings"]["P_core"]))
        self._plot()
        if self.fem:
            self._compare()
        self.status.config(text=f"Computed; inputs saved in {tm.settings_path()}")

    @staticmethod
    def _magnetic_lines(mg):
        """Peak flux density and magnetizing current of the config's square
        voltage (thermal_model.magnetic_operating_point)."""
        lines = ["", "MAGNETIC: square voltage of the config's operating point (fundamental row)"]
        if not mg:
            return lines + ["  no square voltage in the config (Config Editor, OPERATING POINT, fundamental row)"]
        if "error" in mg:
            return lines + [f"  could not compute: {mg['error']}"]
        lines += [f"  f = {mg['f_Hz']:g} Hz; column {mg['A_column_m2'] * 1e6:.0f} mm2 x stacking "
                  f"{mg['stacking']:g} = Ae {mg['Ae_m2'] * 1e6:.0f} mm2; core mu_r {mg['mu_r']:g}; iron path "
                  f"{mg['l_iron_m'] * 1e3:.1f} mm; air gaps {mg['l_gap_m'] * 1e3:.4g} mm (both columns)",
                  f"  reluctance: iron {mg['R_iron']:.4g} + air gaps {mg['R_gap']:.4g} = {mg['R']:.4g} A/Wb",
                  f"{'':<12}{'V square':>10}{'turns N':>9}{'B peak':>9}{'L_m':>11}{'I_m peak':>10}{'I_m rms':>9}",
                  f"{'':<12}{'V':>10}{'':>9}{'T':>9}{'mH':>11}{'A':>10}{'A':>9}"]
        for w in ("primary", "secondary"):
            if w in mg["B_peak_T"]:
                lines.append(f"{w.capitalize():<12}{mg['V'][w]:>10.4g}{mg['N'][w]:>9}{mg['B_peak_T'][w]:>9.4f}"
                             f"{mg['L_m_H'][w] * 1e3:>11.4g}{mg['I_m_peak_A'][w]:>10.4g}{mg['I_m_rms_A'][w]:>9.4g}")
        lines.append("  B peak = V / (4 N f Ae) (flux swing of the half period at constant voltage); L_m = N^2 / R; "
                     "magnetizing current = triangle of peak V / (4 f L_m), rms = peak / sqrt(3), seen from that "
                     "winding (linear core, no fringing).")
        return lines

    def _show_results(self):
        r = self.result
        st = r["settings"]
        lines = [f"ANALYTICAL MODEL   air {st['T_air']:g} degC, "
                 + (f"forced air {st['air_speed']:g} m/s" if st["air_speed"] > 0 else "natural convection")
                 + ("   -- first column only (scnd_column_consideration is on)"
                    if r["geometry"].get("second_column_wound") else ""),
                 "", f"WINDING LOSSES, {st.get('waveform', 'sine')} current, fundamental {st['frequency']:g} Hz"
                     + (f" (rising {st['triangle_rise']:g} of the period, all harmonics)"
                        if st.get("waveform") == "triangle" else "") + ", one column"]
        if tm.is_config_waveform(st.get("waveform")):
            for key in ("primary", "secondary"):
                spec = r["losses"][key].get("spectrum") or []
                lines.append(f"  {key} rms currents: " + (", ".join(f"{i:g} A at {f:g} Hz" for f, i in spec)
                                                          or "none"))
        lines += [f"{'':<12}{'I rms':>8}{'I peak':>8}{'turns':>7}{'Cu mm2':>8}{'J Cu':>8}{'J cond':>8}"
                  f"{'Rdc 20C':>9}{'Rdc hot':>9}{'Rac/Rdc':>9}{'(skin':>8}{'+ prox)':>9}{'losses W':>10}{'at 20C':>8}",
                  f"{'':<12}{'A':>8}{'A':>8}{'':>7}{'':>8}{'A/mm2':>8}{'A/mm2':>8}{'mOhm':>9}{'mOhm':>9}"]
        for key, label in (("primary", "Primary"), ("secondary", "Secondary")):
            v = r["losses"][key]
            lines.append(f"{label:<12}{v['I_rms']:>8.2f}{v['I_peak']:>8.1f}{v['n_turns']:>7}"
                         f"{v['copper_area_mm2']:>8.1f}{v.get('J_A_mm2', 0):>8.2f}{v.get('J_conductor_A_mm2', 0):>8.2f}"
                         f"{v['R_dc20_ohm'] * 1e3:>9.3f}{v['R_dc_ohm'] * 1e3:>9.3f}"
                         f"{v['ratio']:>9.3f}{v['skin']:>8.3f}{v['proximity']:>9.3f}{v['P_W']:>10.2f}"
                         f"{v['P20_W']:>8.2f}")
        lines += [f"{'Core':<12}{'':>91}{st['P_core']:>10.2f}  (input)",
                  "Current density (rms): J Cu = I / copper area of the strands; J cond = I / conductor "
                  "section (width x thickness).",
                  ("Copper resistance at each turn's temperature (alpha {:g} /K): Rdc hot and the "
                   "losses are those of the converged temperatures.".format(st["alpha_copper"])
                   if st.get("temperature_dependent_resistance") else
                   "Copper resistance at {:g} degC (temperature not taken into account).".format(
                       st["T_ref_copper"]))]
        lines += self._magnetic_lines(r.get("magnetic"))
        lines += ["", f"{'':<12}{'mean (degC)':>12}{'hot spot (degC)':>17}   where"]
        for key, label in (("primary", "Primary"), ("secondary", "Secondary"), ("core", "Core")):
            v = r[key]
            lines.append(f"{label:<12}{v['T_mean']:>12.1f}{v['T_hot']:>17.1f}   "
                         f"{v.get('hot_turn', v.get('hot_part', ''))}")
        lines += ["", f"Energy balance: losses {r['power_in_W']:.3f} W, given to the air "
                      f"{r['power_out_W']:.3f} W",
                  "", "Surfaces" + " " * 50 + "h conv   h rad  h total  T surface   area    heat",
                  " " * 58 + "W/m2K   W/m2K  W/m2K    degC       cm2     W"]
        for c in list(tm.CATEGORIES) + [c for c in r["surfaces"] if c not in tm.CATEGORIES]:
            if c in r["surfaces"]:
                s = r["surfaces"][c]
                lines.append(f"{tm.CATEGORY_TEXT.get(c, c):<56}{s['h_conv']:>7.2f} {s['h_rad']:>7.2f} {s['h']:>7.2f}"
                             f"{s['T_surface']:>10.1f} {s['area_m2'] * 1e4:>8.1f} {s['Q_W']:>7.2f}")
        lines += ["", "Turns (layer 1 = innermost; turn 1 = bottom)", f"{'winding':<10}{'layer':>6}{'turn':>6}"
                  f"{'mean':>9}{'hot':>9}{'loss W':>9}"]
        for t in r["turns"]:
            lines.append(f"{'primary' if t['winding'] == 'p' else 'secondary':<10}{t['layer'] + 1:>6}"
                         f"{t['index'] + 1:>6}{t['T_mean']:>9.1f}{t['T_hot']:>9.1f}{t['P_W']:>9.3f}")
        lines += ["", r["geometry_text"]]
        self._show_text(self.text, "\n".join(lines))

    def _fem_turn_map(self):
        """{(winding, layer, index): FEM turn} -- each FEM ring of the first wound
        column matched to the nearest analytical turn."""
        if not (self.fem and self.result):
            return {}
        col0 = self.result["geometry"]["wound_columns_x"][0]
        out = {}
        an = self.result["turns"]
        for ft in self.fem["turns"]:
            if abs(ft["column_x_m"] - col0) > 1e-6:
                continue
            best = min((t for t in an if t["winding"] == ft["winding"]),
                       key=lambda t: (t["s_mid_m"] - ft["s_mid_m"]) ** 2 + (t["y_mid_m"] - ft["y_mid_m"]) ** 2)
            out[(best["winding"], best["layer"], best["index"])] = ft
        return out

    def _plot(self):
        r = self.result
        fig = self.fig_turns
        fig.clear()
        ax1, ax2 = fig.subplots(1, 2, gridspec_kw={"width_ratios": [1.0, 1.25]})
        turns = r["turns"]
        tmin = min(t["T_mean"] for t in turns)
        tmax = max(t["T_hot"] for t in turns)
        import matplotlib
        cmap = matplotlib.colormaps["YlOrRd"]
        norm = matplotlib.colors.Normalize(vmin=tmin, vmax=tmax)
        geo = r["geometry"]
        rad = (lambda s: (geo["R0"] + s) * 1e3) if geo["shape"] == "circular" else \
            (lambda s: (geo["W0"] / 2 + s) * 1e3)
        for e in geo["elements"]:
            if e["kind"] == "tube":
                air = tm.is_channel(r["settings"], e["k"])
                ax1.add_patch(matplotlib.patches.Rectangle(
                    (rad(e["s0"]), e["y0"] * 1e3), rad(e["s1"]) - rad(e["s0"]), (e["y1"] - e["y0"]) * 1e3,
                    fc="#dcecfb" if air else "#d9d7cf", ec="#2a78d6" if air else "none",
                    ls="--", lw=0.6))
        for t in turns:
            el = next(e for e in geo["elements"] if e["kind"] == "layer"
                      and e["winding"] == t["winding"] and e["layer"] == t["layer"])
            y0, y1 = el["turns"][t["index"]]
            ax1.add_patch(matplotlib.patches.Rectangle(
                (rad(el["s0"]), y0 * 1e3), rad(el["s1"]) - rad(el["s0"]), (y1 - y0) * 1e3,
                fc=cmap(norm(t["T_mean"])), ec="white", lw=0.6))
        for key, mark in (("primary", "P"), ("secondary", "S")):
            w = key[0]
            hot = max((t for t in turns if t["winding"] == w), key=lambda t: t["T_hot"])
            ax1.annotate(f"hot spot {mark}\n{hot['T_hot']:.1f} C", (rad(hot["s_mid_m"]), hot["y_mid_m"] * 1e3),
                         xytext=(12, 0), textcoords="offset points", fontsize=7, color=INK, va="center",
                         arrowprops=dict(arrowstyle="-", color=INK, lw=0.7))
        env = geo["envelope"]
        ax1.set_xlim(rad(env["s0"]) - 3, rad(env["s1"]) + 14)
        ax1.set_ylim(env["y0"] * 1e3 - 8, env["y1"] * 1e3 + 8)
        ax1.set_xlabel("radius (mm)" if geo["shape"] == "circular" else "half-width (mm)")
        ax1.set_ylabel("height (mm)")
        ax1.set_title("Mean temperature of each turn (analytical)", fontsize=9, loc="left")
        sm = matplotlib.cm.ScalarMappable(norm=norm, cmap=cmap)
        fig.colorbar(sm, ax=ax1, label="mean temperature (degC)", location="bottom", shrink=0.9, pad=0.14)

        fem_map = self._fem_turn_map()
        layers = sorted({(t["winding"], t["layer"]) for t in turns})
        for k, (w, lay) in enumerate(layers):
            color = LAYER_COLORS[k % len(LAYER_COLORS)]
            sel = sorted((t for t in turns if t["winding"] == w and t["layer"] == lay), key=lambda t: t["y_mid_m"])
            yy = [t["y_mid_m"] * 1e3 for t in sel]
            name = f"{'primary' if w == 'p' else 'secondary'} layer {lay + 1}"
            ax2.plot([t["T_mean"] for t in sel], yy, color=color, lw=2, label=name)
            ax2.plot([t["T_hot"] for t in sel], yy, color=color, lw=1, ls="--")
            if fem_map:
                pts = [(fem_map[(w, lay, t["index"])]["T_mean"], t["y_mid_m"] * 1e3)
                       for t in sel if (w, lay, t["index"]) in fem_map]
                if pts:
                    ax2.plot(*zip(*pts), "o", ms=6, color=color, mec="white", mew=1.5)
        ax2.set_xlabel("temperature (degC)")
        ax2.set_ylabel("height (mm)")
        ttl = "Turn temperatures: mean (solid), hot spot (dashed)"
        if fem_map:
            ttl += ", FEM mean (dots)"
        ax2.set_title(ttl, fontsize=9, loc="left")
        ax2.grid(True, color="#e1e0d9", lw=0.8)
        for side in ("top", "right"):
            ax2.spines[side].set_visible(False)
        ax2.legend(frameon=False, fontsize=7)
        fig.tight_layout()
        self.cv_turns.draw_idle()

    def run_fem(self):
        if self.runner is None:
            messagebox.showerror("Thermal FEM", "No process runner available.")
            return
        self.compute()
        if not self.result:
            return
        if any(tm.is_channel(self.result["settings"], "k_" + k) for k in tm.CHANNEL_KEYS):
            if not messagebox.askokcancel(
                    "Thermal FEM", "An insulation is set to 'Air channel': the FEM does not model "
                    "the channel -- it keeps the solid insulation of the STEP model there, with the "
                    "conductivity of still air, and no cooling in it. Run it anyway?"):
                return
        os.makedirs(tm.thermal_dir(), exist_ok=True)
        with open(tm.fem_input_path(), "w", encoding="utf-8") as f:
            json.dump(tm.fem_input(self.result), f, indent=1)
        cmd = [sys.executable, "-u", os.path.join(HERE, "thermal_fem.py")]
        if self.vtk.get():
            cmd.append("--vtk")
        self._fem_started = time.time()
        self.runner.run_own_console(cmd, cwd=HERE, label="thermal_fem.py")
        self.status.config(text="FEM running in its own console window; the result is loaded "
                                "here when it is written.")
        self.after(3000, self._watch_fem)

    def _watch_fem(self):
        path = tm.fem_result_path()
        if self._fem_started and os.path.exists(path) and os.path.getmtime(path) >= self._fem_started:
            self._fem_started = None
            self.load_fem()
            return
        if self._fem_started and self.runner is not None and not self.runner.is_running():
            self._fem_started = None
            self.status.config(text="The FEM process ended without writing a result -- see its console.")
            return
        if self._fem_started:
            self.after(3000, self._watch_fem)

    def load_fem(self):
        try:
            with open(tm.fem_result_path(), "r", encoding="utf-8") as f:
                self.fem = json.load(f)
        except (OSError, ValueError) as exc:
            messagebox.showerror("Thermal FEM", f"No FEM result: {exc}")
            return
        if self.result is None:
            self.compute()
        else:
            self._plot()
            self._compare()
        self.nb.select(3)

    def _compare(self):
        r, f = self.result, self.fem
        same = all(abs(float(f["settings"].get(k, 0) or 0) - float(r["settings"].get(k, 0) or 0)) < 1e-12
                   for k in tm.DEFAULTS if isinstance(tm.DEFAULTS[k], (int, float)) and not k.startswith("fem_"))
        lines = ["ANALYTICAL vs FINITE ELEMENTS (NGSolve 3D)", ""]
        if not same:
            lines += ["WARNING: the FEM was run with other inputs than the analytical model shown here.", ""]
        lines.append(f"{'':<22}{'analytical':>12}{'FEM':>10}{'difference':>12}")
        for key, label in (("primary", "Primary"), ("secondary", "Secondary"), ("core", "Core")):
            for q, ql in (("T_mean", "mean"), ("T_hot", "hot spot")):
                a, b = r[key][q], f[key][q]
                lines.append(f"{label + ' ' + ql:<22}{a:>12.1f}{b:>10.1f}{a - b:>+10.1f} K")
        lines += ["", "Rises above the air (the part the models compute):"]
        Ta = r["settings"]["T_air"]
        for key, label in (("primary", "Primary"), ("secondary", "Secondary"), ("core", "Core")):
            a, b = r[key]["T_mean"] - Ta, f[key]["T_mean"] - Ta
            lines.append(f"  {label:<10} mean rise {a:6.1f} K vs {b:6.1f} K  "
                         f"({(a - b) / b * 100 if b else float('nan'):+.1f} %)")
        hot = f["primary"]["hot_xyz_mm"], f["secondary"]["hot_xyz_mm"], f["core"]["hot_xyz_mm"]
        lines += ["", "FEM hot spots (x, y, z mm): primary ({:.1f}, {:.1f}, {:.1f}), secondary "
                      "({:.1f}, {:.1f}, {:.1f}), core ({:.1f}, {:.1f}, {:.1f})".format(*hot[0], *hot[1], *hot[2]),
                  f"FEM: {f['elements']} elements, {f['ndof']} unknowns, {f['time_s']:.0f} s; energy "
                  f"balance {f['power_in_W']:.3f} W in, {f['power_out_W']:.3f} W out"]
        fem_map = self._fem_turn_map()
        if fem_map:
            lines += ["", f"{'winding':<10}{'layer':>6}{'turn':>6}{'analytical':>12}{'FEM':>8}{'diff':>8}"]
            for t in r["turns"]:
                ft = fem_map.get((t["winding"], t["layer"], t["index"]))
                if ft:
                    lines.append(f"{'primary' if t['winding'] == 'p' else 'secondary':<10}{t['layer'] + 1:>6}"
                                 f"{t['index'] + 1:>6}{t['T_mean']:>12.1f}{ft['T_mean']:>8.1f}"
                                 f"{t['T_mean'] - ft['T_mean']:>+8.1f}")
        self._show_text(self.cmp_text, "\n".join(lines))
