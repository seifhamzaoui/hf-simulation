"""Lumped inductance screen of simulation_ui.py: the turn-by-turn inductance
matrix from the reluctance networks of lumped_inductance.py, saved in the
project's matrices folder, and its comparison with the FEMM matrix
(induc_femm.mat).

The computation runs as its own process (it reads the STEP with Netgen/OCC),
in the process console; this screen then loads its result file.
"""

import json
import math
import os
import re
import sys
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import numpy as np
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk

import project_paths as pp
import lumped_inductance as li

HERE = os.path.dirname(os.path.abspath(__file__))


def _natural(s):
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", str(s))]


def load_femm(path):
    """(names, L in H) of an induc*.mat (first 'f_' entry, nH)."""
    from scipy.io import loadmat
    d = loadmat(path)
    key = next(k for k in d if k.startswith("f_"))
    L = np.real(np.array(d[key], dtype=complex)) * 1e-9
    if "ring_names" in d:
        names = [str(np.ravel(x)[0]) for x in np.ravel(d["ring_names"])]
    else:
        n = L.shape[0]
        names = None if n == 0 else []
    return names, L


def pair_leakage(L):
    d = np.diag(L)
    return d[:, None] + d[None, :] - 2 * L


class LumpedInductanceFrame(ttk.Frame):
    def __init__(self, master, runner):
        super().__init__(master)
        self.runner = runner
        self.result = None

        # Settings column, scrollable (it is taller than small screens).
        holder = ttk.Frame(self)
        holder.pack(side="left", fill="y", padx=(6, 0), pady=6)
        canvas = tk.Canvas(holder, width=440, highlightthickness=0)
        sb = ttk.Scrollbar(holder, orient="vertical", command=canvas.yview)
        canvas.configure(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y")
        canvas.pack(side="left", fill="y", expand=True)
        left = ttk.Frame(canvas, width=430)
        win = canvas.create_window((0, 0), window=left, anchor="nw", width=430)
        left.bind("<Configure>", lambda e: canvas.configure(scrollregion=canvas.bbox("all")))

        def _wheel(event):
            canvas.yview_scroll(int(-event.delta / 120), "units")
        canvas.bind("<Enter>", lambda e: canvas.bind_all("<MouseWheel>", _wheel))
        canvas.bind("<Leave>", lambda e: canvas.unbind_all("<MouseWheel>"))
        del win
        right = ttk.Frame(self)
        right.pack(side="left", fill="both", expand=True, padx=6, pady=6)

        ttk.Label(left, wraplength=410, justify="left", text=(
            "Turn-by-turn inductance matrix (ringp1.., rings1..) from a lumped magnetic "
            "circuit, a 3D reluctance network built on the STEP of the geometry: the cut "
            "through the column axes is divided into reluctance cells (iron, air gaps, air), "
            "every turn of every layer is a current source at its real position, and every cell "
            "has its real length along the turns (core depth for the iron and under the yokes, "
            "the rest of the turn contour outside the window, growing as 2 pi r), so each turn "
            "has its real length and the field outside the window spreads in 3D. The matrix is "
            "saved in the project's matrices folder.")).pack(anchor="w", pady=(0, 6))

        g = ttk.LabelFrame(left, text="Geometry")
        g.pack(fill="x", pady=3)
        self.source_var = tk.StringVar(value="step")
        ttk.Radiobutton(g, text="STEP: the geometry as built now", variable=self.source_var, value="step",
                        command=self._update_infos).pack(anchor="w", padx=4)
        self.step_var = tk.StringVar(value=pp.geometry_file("transformer_model_closed.step"))
        self._path_row(g, self.step_var, "STEP", [("STEP", "*.step *.stp")])
        ttk.Radiobutton(g, text="FEMM model of the last FEMM inductance run (the cut its matrix was "
                                "computed on; the STEP only gives the turn length)",
                        variable=self.source_var, value="fem", command=self._update_infos).pack(anchor="w", padx=4)
        self.fem_var = tk.StringVar(value=os.path.join(pp.femm_dir(), "inductance", "_work.fem"))
        self._path_row(g, self.fem_var, "FEMM model", [("FEMM", "*.fem")])
        self.step_info = tk.StringVar()
        ttk.Label(g, textvariable=self.step_info, foreground="#555", wraplength=400,
                  justify="left").pack(anchor="w", padx=4)
        self.geo_warn = tk.StringVar()
        ttk.Label(g, textvariable=self.geo_warn, foreground="#a33", wraplength=400,
                  justify="left").pack(anchor="w", padx=4)

        c = ttk.LabelFrame(left, text="Core and model")
        c.pack(fill="x", pady=3)
        try:
            mu = li.config_mu_r()
        except Exception:  # noqa: BLE001
            mu = 30000.0
        self.vars = {
            "mu_r": tk.StringVar(value=f"{mu:g}"),
            "stacking": tk.StringVar(value="1"),
            "cells_per_conductor": tk.StringVar(value="3"),
            "cells_core": tk.StringVar(value="60"),
        }
        for key, label in (("mu_r", "core mu_r (config: MATERIALS Core)"),
                           ("stacking", "core stacking factor (1 = as FEMM / NGSolve)"),
                           ("cells_per_conductor", "network: cells across a conductor"),
                           ("cells_core", "network: cells across the core")):
            row = ttk.Frame(c)
            row.pack(fill="x", padx=4, pady=1)
            ttk.Label(row, text=label).pack(side="left")
            ttk.Entry(row, textvariable=self.vars[key], width=9).pack(side="right")

        f = ttk.LabelFrame(left, text="Comparison with the matrices folder")
        f.pack(fill="x", pady=3)
        ttk.Label(f, wraplength=400, justify="left", foreground="#555", text=(
            "Every induc*.mat of the project's matrices folder (NGSolve induc.mat, FEMM "
            "femm/induc_femm.mat, Q3D q3d/induc.mat) against the 3D network. FEMM is a 2D planar "
            "model (the cut extruded over the depth): its leakage is not that of the 3D "
            "transformer. A matrix with fewer turns than the STEP (one wound column) is compared "
            "with the turns of column 1.")).pack(anchor="w", padx=4)
        self.femm_var = tk.StringVar(value="")
        self._path_row(f, self.femm_var, "other matrix (optional)", [("MAT", "*.mat")])
        self.femm_info = tk.StringVar()
        ttk.Label(f, textvariable=self.femm_info, foreground="#a33", wraplength=400,
                  justify="left").pack(anchor="w", padx=4)

        b = ttk.Frame(left)
        b.pack(fill="x", pady=6)
        ttk.Button(b, text="Compute", command=self.compute).pack(side="left")
        ttk.Button(b, text="Load last result", command=self.load_result).pack(side="left", padx=4)
        ttk.Button(b, text="Compare", command=self.compare).pack(side="left")
        self.status = tk.StringVar()
        ttk.Label(left, textvariable=self.status, foreground="#555", wraplength=410,
                  justify="left").pack(anchor="w")

        self.nb = ttk.Notebook(right)
        self.nb.pack(fill="both", expand=True)
        self.text = self._text_tab("Results")
        self.cmp_text = self._text_tab("Comparison")
        self.fig, self.canvas = self._fig_tab("Comparison plots")
        self.mfig, self.mcanvas = self._fig_tab("Matrix")
        self._update_infos()
        if os.path.isfile(self.result_path()):
            self.load_result(quiet=True)

    # ------------------------------------------------------------ widgets
    def _path_row(self, parent, var, label, types):
        row = ttk.Frame(parent)
        row.pack(fill="x", padx=4, pady=2)
        ttk.Label(row, text=label).pack(side="left")
        ttk.Entry(row, textvariable=var).pack(side="left", fill="x", expand=True, padx=4)

        def browse():
            p = filedialog.askopenfilename(initialdir=os.path.dirname(var.get()) or HERE, filetypes=types)
            if p:
                var.set(os.path.normpath(p))
                self._update_infos()
        ttk.Button(row, text="...", width=3, command=browse).pack(side="left")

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
    def _show(widget, text):
        widget.configure(state="normal")
        widget.delete("1.0", "end")
        widget.insert("end", text)
        widget.configure(state="disabled")

    # ------------------------------------------------------------ files
    @staticmethod
    def result_path():
        return os.path.join(pp.matrix_dir(), "lumped", li.RESULT_NAME)

    @staticmethod
    def mat_path(source="step"):
        """induc_lumped.mat on the current geometry; on the geometry of the
        FEMM model it gets a '_femm_geometry' suffix, so it never passes for
        the current one."""
        name = li.MAT_NAME if source == "step" else li.MAT_NAME.replace(".mat", "_femm_geometry.mat")
        return os.path.join(pp.matrix_dir(), name)

    def reference_matrices(self):
        """(label, path, kind) of every inductance matrix of the matrices
        folder, plus the optional other file; kind is "2D" for FEMM."""
        d = pp.matrix_dir()
        out = []
        for root, _, files in os.walk(d):
            if "lumped" in os.path.relpath(root, d).lower():
                continue
            for fn in sorted(files):
                low = fn.lower()
                if not (low.startswith("induc") and low.endswith(".mat")) or "lumped" in low or "_test" in low:
                    continue
                p = os.path.join(root, fn)
                rel = os.path.relpath(p, d)
                if "femm" in rel.lower():
                    out.append((f"FEMM 2D ({rel})", p, "2D"))
                elif "q3d" in rel.lower():
                    out.append((f"Q3D 3D ({rel})", p, "3D"))
                else:
                    out.append((f"NGSolve 3D ({rel})", p, "3D"))
        extra = self.femm_var.get().strip()
        if extra and os.path.isfile(extra):
            out.append((f"other ({os.path.basename(extra)})", extra, "2D" if "femm" in extra.lower() else "3D"))
        return out

    def _update_infos(self):
        step, fem = self.step_var.get(), self.fem_var.get()
        import datetime
        stamp = lambda p: datetime.datetime.fromtimestamp(os.path.getmtime(p)).strftime("%Y-%m-%d %H:%M")
        info = [f"STEP built {stamp(step)}" if os.path.isfile(step) else "STEP not found -- build the geometry"]
        info.append(f"FEMM model written {stamp(fem)}" if os.path.isfile(fem) else "no FEMM model")
        self.step_info.set("; ".join(info))
        self.geo_warn.set(self._stale_step_message() if self.source_var.get() == "step" else "")
        geo = fem if self.source_var.get() == "fem" else step
        msg = []
        refs = self.reference_matrices()
        if not refs:
            msg.append("No induc*.mat in the matrices folder.")
        stale = [(label, p) for label, p, _ in refs
                 if os.path.isfile(geo) and os.path.getmtime(p) < os.path.getmtime(geo) - 120]
        for label, p in stale:
            msg.append(f"{label}: computed {stamp(p)}, before the geometry ({stamp(geo)}) -- possibly on "
                       "another geometry.")
        if stale and self.source_var.get() == "step" and os.path.isfile(fem):
            msg.append("To compare on the geometry these matrices were computed on, choose 'FEMM model' above.")
        self.femm_info.set("\n".join(msg))

    # ------------------------------------------------------------ compute
    def _read_options(self):
        o = {}
        for k in ("mu_r", "stacking", "cells_per_conductor", "cells_core"):
            try:
                o[k] = float(self.vars[k].get())
            except ValueError:
                raise ValueError(f"{k}: not a number")
            if o[k] <= 0:
                raise ValueError(f"{k} must be positive")
        return o

    def _stale_step_message(self, result=None):
        """Why the STEP may not be the geometry of the config: the config was
        saved after the STEP was built, or (after a computation) the air gap
        measured in the STEP is not the config's. The model reads the whole
        geometry -- air gaps included -- from the STEP, never from the config."""
        step = self.step_var.get()
        msgs = []
        cfg = pp.config_file()
        if os.path.isfile(step) and os.path.isfile(cfg) and os.path.getmtime(cfg) > os.path.getmtime(step) + 1:
            msgs.append("config.json was saved after the STEP was built: the model reads the geometry (air "
                        "gaps included) from the STEP -- run Geometry Builder > Build geometry again first.")
        r = self.result if result is None else result
        if r and r.get("source") == "step":
            try:
                import config
                import importlib
                importlib.reload(config)
                per_gap = float(config.entrefer) / max(int(getattr(config, "nombre_entrefer", 1)), 1)
                measured = sorted({round(g["t"], 4) for g in r["geometry"]["gaps"]})
                if (per_gap > 0) != bool(measured) or any(abs(t - per_gap) > 1e-3 for t in measured):
                    msgs.append(f"Air gap: config entrefer = {float(config.entrefer):g} mm in "
                                f"{getattr(config, 'nombre_entrefer', 1)} piece(s) per column, but the STEP "
                                f"has {', '.join(f'{t:g}' for t in measured) or 'none'} mm -- rebuild the geometry.")
            except Exception:  # noqa: BLE001
                pass
        return "\n".join(msgs)

    def compute(self):
        step = self.step_var.get()
        source = self.source_var.get()
        fem = self.fem_var.get()
        if source == "fem" and not os.path.isfile(fem):
            messagebox.showerror("No FEMM model", f"{fem} not found -- run the FEMM inductance once.")
            return
        if source == "step" and not os.path.isfile(step):
            messagebox.showerror("No geometry", f"{step} not found -- build the geometry first.")
            return
        if source == "step":
            stale = self._stale_step_message(result={})
            if stale and not messagebox.askyesno("Geometry not rebuilt", stale + "\n\nCompute on the STEP as "
                                                 "it is anyway?"):
                return
        try:
            o = self._read_options()
        except ValueError as exc:
            messagebox.showerror("Invalid value", str(exc))
            return
        out = self.result_path()
        cmd = [sys.executable, "-u", os.path.join(HERE, "lumped_inductance.py"), "--step", step, "--out", out,
               "--mat", self.mat_path(source), "--mu-r", str(o["mu_r"]), "--stacking", str(o["stacking"]),
               "--cells-per-conductor", str(o["cells_per_conductor"]), "--cells-core", str(o["cells_core"])]
        if source == "fem":
            cmd += ["--fem", fem]
        before = os.path.getmtime(out) if os.path.isfile(out) else None
        proc_before = self.runner.proc
        self.runner.run(cmd, cwd=HERE, label="lumped_inductance.py")
        if self.runner.proc is proc_before:
            return
        self.status.set("Computing (see the process console) ...")
        self._wait(self.runner.proc, out, before)

    def _wait(self, proc, out, before):
        if proc.poll() is None:
            self.after(400, self._wait, proc, out, before)
            return
        if proc.returncode == 0 and os.path.isfile(out) and (before is None or os.path.getmtime(out) > before):
            self.load_result()
        else:
            self.status.set(f"The computation failed (exit code {proc.returncode}) -- see the process console.")

    def load_result(self, quiet=False):
        p = self.result_path()
        try:
            with open(p, encoding="utf-8") as f:
                self.result = json.load(f)
        except (OSError, ValueError) as exc:
            if not quiet:
                messagebox.showerror("No result", f"{p}:\n{exc}")
            return
        if not all(k in self.result for k in li.MODELS):
            self.result = None
            self.status.set("The last result was made by an older version -- click Compute.")
            return
        src = self.result.get("source", "step")
        self.source_var.set(src)          # the geometry this result was computed on
        if os.path.isfile(self.result.get("step", "")):
            (self.fem_var if src == "fem" else self.step_var).set(self.result["step"])
        self._show_results()
        self._plot_matrix()
        self._update_infos()
        what = "geometry of the FEMM model" if src == "fem" else "current geometry, for the HF model"
        self.status.set(f"Result loaded ({what}). Matrix: {self.mat_path(src)}")
        if self.reference_matrices():
            self.compare(quiet=True)

    # ------------------------------------------------------------ display
    def _show_results(self):
        r = self.result
        st, geo = r["settings"], r["geometry"]
        rings = r["rings"]
        lines = [("Geometry of the FEMM model: " if r.get("source") == "fem" else "STEP: ") + r["step"],
                 f"core mu_r {st['mu_r']:g}, stacking {st['stacking']:g}, depth {geo['depth']:.4g} mm, "
                 f"window {geo['wx1'] - geo['wx0']:.4g} x {geo['wy1'] - geo['wy0']:.4g} mm, "
                 f"air gaps {', '.join(f'{g['t']:.3g}' for g in geo['gaps']) or 'none'} mm", ""]
        for c in (0, 1):
            mine = [q for q in rings if q["col"] == c]
            if not mine:
                continue
            lines.append(f"Winding on column {c + 1}:")
            for w, name in (("p", "primary"), ("s", "secondary")):
                ww = [q for q in mine if q["winding"] == w]
                if not ww:
                    continue
                layers = sorted({round(q["r0"], 2) for q in ww})
                lines.append(f"  {name}: {len(ww)} turns in {len(layers)} layer(s) at r = "
                             f"{', '.join(f'{x:.4g}' for x in layers)} mm (from the axis), "
                             f"turn length {np.mean([q['P'] or 0 for q in ww]):.4g} mm")
        s = r["net3d"]["summary"]
        info = r["net3d"]["info"]
        lines += ["", "3D reluctance network (all turns of a winding in series; on column 2 connected so that",
                  "the ampere-turns add):",
                  f"  Lp = {s['Lp_H'] * 1e3:.5g} mH, Ls = {s['Ls_H'] * 1e3:.5g} mH, M = {s['M_H'] * 1e3:.5g} mH, "
                  f"k = {s['k']:.6f}",
                  f"  leakage seen from the primary Lp (1 - k2) = {s['L_leak_p_H'] * 1e6:.5g} uH"]
        cf = info.get("column_flux_per_A_H")
        if cf:
            lines.append(f"  flux of column 1 per ampere in {rings[0]['name']} (the magnetizing part every turn "
                         f"of column 1 links): {cf[0] * 1e6:.5g} uH")
        lines.append(f"  network: {info['grid'][0]} x {info['grid'][1]} nodes, cells of "
                     f"{info['h_fine_mm']:.3g} mm in the windings")
        L = np.array(r["net3d"]["L_H"])
        lines.append("")
        lines.append("Turn self inductances, 3D network (uH):")
        for i in range(0, len(rings), 8):
            lines.append("  " + "  ".join(f"{rings[j]['name']:>7} {L[j, j] * 1e6:8.4f}"
                                          for j in range(i, min(i + 8, len(rings)))))
        self._show(self.text, "\n".join(lines))

    def _plot_matrix(self):
        r = self.result
        L = np.array(r["net3d"]["L_H"])
        fig = self.mfig
        fig.clear()
        ax1, ax2 = fig.subplots(1, 2)
        im = ax1.imshow(L * 1e6, cmap="viridis")
        fig.colorbar(im, ax=ax1, fraction=0.046, label="L (uH)")
        ax1.set_title("L, 3D network", fontsize=9)
        K = pair_leakage(L)
        im2 = ax2.imshow(K * 1e6, cmap="magma")
        fig.colorbar(im2, ax=ax2, fraction=0.046, label="uH")
        ax2.set_title("pair leakage L_ii + L_jj - 2 L_ij", fontsize=9)
        n_p = sum(1 for q in r["rings"] if q["winding"] == "p")
        for ax in (ax1, ax2):
            ax.axhline(n_p - 0.5, color="w", lw=0.6)
            ax.axvline(n_p - 0.5, color="w", lw=0.6)
            ax.set_xlabel("turn")
            ax.set_ylabel("turn")
        fig.tight_layout()
        self.mcanvas.draw_idle()

    def _match(self, names_ref, n_ref):
        """Indices in the lumped matrix of the reference's turns, in the
        reference's order (None when they cannot be matched)."""
        names = self.result["names"]
        rings = self.result["rings"]
        if names_ref:
            if all(n in names for n in names_ref):
                return [names.index(n) for n in names_ref]
            return None
        order = lambda ks: sorted(ks, key=lambda k: (not names[k].startswith("ringp"), _natural(names[k])))
        if len(names) == n_ref:
            return order(range(len(names)))
        col1 = [k for k, q in enumerate(rings) if q["col"] == 0]
        if len(col1) == n_ref:
            return order(col1)
        return None

    def compare(self, quiet=False):
        if self.result is None:
            if not quiet:
                messagebox.showinfo("No result", "Compute first.")
            return
        self._update_infos()
        refs = self.reference_matrices()
        if not refs:
            if not quiet:
                messagebox.showinfo("No matrix", "No induc*.mat in the matrices folder.")
            return
        rings_all = self.result["rings"]
        models = {k: np.array(self.result[k]["L_H"]) for k in li.MODELS}
        lines = ["Turn by turn, every matrix of the matrices folder against the lumped model computed on",
                 ("  the geometry of the FEMM model " if self.result.get("source") == "fem" else "  the STEP ")
                 + self.result["step"], ""]
        if self.femm_info.get():
            lines += ["WARNING:"] + ["  " + m for m in self.femm_info.get().splitlines()] + [""]
        lines += ["Errors of the 3D network against each matrix. self L: median error on the self inductance of",
                  "the turns L_ii; pair leakage: L_ii + L_jj - 2 L_ij, the leakage inductance between two turns",
                  "(it sets the voltage between turns in the HF model).",
                  "FEMM is a 2D planar model (the cut extruded over the depth): its magnetizing part is comparable,",
                  "its leakage is that of a planar model, not of the 3D transformer.", ""]
        compared = []
        for label, path, kind in refs:
            try:
                names_f, Lf = load_femm(path)
            except Exception as exc:  # noqa: BLE001
                lines += [f"{label}: cannot read ({exc})", ""]
                continue
            idx = self._match(names_f, Lf.shape[0])
            if idx is None:
                lines += [f"{label}: {Lf.shape[0]} turns, cannot be matched with the {len(rings_all)} turns of "
                          "the STEP", ""]
                continue
            rings = [rings_all[k] for k in idx]
            sf = li.winding_summary(Lf, rings)
            Kf = pair_leakage(Lf)
            iu = np.triu_indices(len(idx), 1)
            lines.append(f"=== {label}: {len(idx)} turns" + ("" if len(idx) == len(rings_all) else " (column 1)"))
            lines.append(f"{'':<34}{'Lp (mH)':>10}{'Ls (mH)':>10}{'M (mH)':>10}{'Lp(1-k2) uH':>13}"
                         f"{'self L':>10}{'pair leakage med / p10 / p90':>32}")
            lines.append(f"{'reference':<34}{sf['Lp_H'] * 1e3:>10.4g}{sf['Ls_H'] * 1e3:>10.4g}"
                         f"{sf['M_H'] * 1e3:>10.4g}{sf['L_leak_p_H'] * 1e6:>13.4g}")
            L = models["net3d"][np.ix_(idx, idx)]
            s = li.winding_summary(L, rings)
            e = lambda a, b: f"{(a / b - 1) * 100:+.1f}%"
            de = np.median(np.diag(L) / np.diag(Lf) - 1) * 100
            rel = (pair_leakage(L)[iu] / Kf[iu] - 1) * 100
            p50, p10, p90 = np.percentile(rel, [50, 10, 90])
            lines.append(f"{'3D network, error':<34}{e(s['Lp_H'], sf['Lp_H']):>10}{e(s['Ls_H'], sf['Ls_H']):>10}"
                         f"{e(s['M_H'], sf['M_H']):>10}{e(s['L_leak_p_H'], sf['L_leak_p_H']):>13}"
                         f"{de:>+9.1f}%{f'{p50:+.1f} / {p10:+.1f} / {p90:+.1f} %':>32}")
            if kind == "2D":
                lines.append("  (2D planar reference: compare the magnetizing part, Lp / Ls / M, not the leakage)")
            lines.append("")
            compared.append((label, Lf, idx, kind))
        self._show(self.cmp_text, "\n".join(lines))
        if compared:
            self._plot_compare(compared, models)
        self.nb.select(1)

    def _plot_compare(self, compared, models):
        rings_all = self.result["rings"]
        fig = self.fig
        fig.clear()
        axs = fig.subplots(2, 2)
        colors = ["k", "#7b3294", "#008837", "#e66101", "#555555"]
        idx0 = compared[0][2]
        n = len(idx0)
        n_p = sum(1 for k in idx0 if rings_all[k]["winding"] == "p")
        t = np.arange(1, n + 1)
        rows = [(0, rings_all[idx0[0]]["name"])] + ([(n_p, rings_all[idx0[n_p]]["name"])] if n_p < n else [])
        for c, (label, Lf, idx, kind) in enumerate(compared):
            if len(idx) != n:
                continue
            col = colors[c % len(colors)]
            axs[0, 0].plot(t, np.diag(Lf) * 1e6, ".-", color=col, lw=0.8, ms=3, label=label)
            for ax, (i, _) in zip((axs[0, 1], axs[1, 0]), rows):
                ax.plot(t, pair_leakage(Lf)[i] * 1e6, ".-", color=col, lw=0.8, ms=3, label=label)
        L = models["net3d"][np.ix_(idx0, idx0)]
        axs[0, 0].plot(t, np.diag(L) * 1e6, "-", color="#1f6fb4", lw=1.6, label="lumped 3D network")
        for ax, (i, _) in zip((axs[0, 1], axs[1, 0]), rows):
            ax.plot(t, pair_leakage(L)[i] * 1e6, "-", color="#1f6fb4", lw=1.6, label="lumped 3D network")
        axs[0, 0].set_title("self inductance of each turn", fontsize=9)
        for ax, (_, name) in zip((axs[0, 1], axs[1, 0]), rows):
            ax.set_title(f"leakage between {name} and every turn", fontsize=9)
        if len(rows) < 2:
            axs[1, 0].axis("off")
        for ax in (axs[0, 0], axs[0, 1], axs[1, 0]):
            ax.axvline(n_p + 0.5, color="#bbb", lw=0.6)
            ax.set_xlabel("turn (primary, then secondary)", fontsize=8)
            ax.set_ylabel("uH", fontsize=8)
            ax.tick_params(labelsize=7)
        axs[0, 0].legend(fontsize=6)
        # Winding leakage of every reference and lumped model.
        ax = axs[1, 1]
        labels, vals, cols = [], [], []
        for c, (label, Lf, idx, kind) in enumerate(compared):
            rings = [rings_all[k] for k in idx]
            labels.append(label.split(" (")[0])
            vals.append(li.winding_summary(Lf, rings)["L_leak_p_H"] * 1e6)
            cols.append(colors[c % len(colors)])
        rings = [rings_all[k] for k in idx0]
        labels.append("lumped 3D network")
        vals.append(li.winding_summary(models["net3d"][np.ix_(idx0, idx0)], rings)["L_leak_p_H"] * 1e6)
        cols.append("#1f6fb4")
        ax.barh(range(len(vals)), vals, color=cols)
        ax.set_yticks(range(len(vals)), labels, fontsize=7)
        ax.invert_yaxis()
        for i, v in enumerate(vals):
            ax.text(v, i, f" {v:.3g}", va="center", fontsize=7)
        ax.set_title("leakage seen from the primary, Lp (1 - k2)", fontsize=9)
        ax.set_xlabel("uH", fontsize=8)
        ax.tick_params(labelsize=7)
        fig.tight_layout()
        self.canvas.draw_idle()
