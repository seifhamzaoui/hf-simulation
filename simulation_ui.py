"""
Master Tkinter application tying together every stage of this project's
workflow into one multi-screen UI, so none of it requires hand-editing a
script or retyping CLI prompts for every experiment:

  - Config Editor      : edit config.json's values through a form (numbers,
                          booleans, strings); config.py loads that file for
                          every script.
  - Geometry Builder    : launch transformer_geometry.py / _rectangular.py
                          to (re)build the STEP/DXF geometry from
                          config.py's current parameters.
  - NGSolve Simulations : launch simulation_ngsolve.py's and
                          simulation_ngsolve_cuda.py's own CLI stages
                          (Capacitance/DC Resistance/Inductance, CPU or
                          GPU), the AC Litz frequency sweep, and the R/L
                          AC-DC ratio sweeps (CPU and GPU). Its last tab
                          is post-processing rather than a solve:
                          traitement_inductance.py's series-equivalent
                          L_P/L_S, mutual, coupling and leakage read
                          straight off a saved induc.mat.
  - Q3D Simulation      : launch simulation_Q3D.py (Ansys AEDT), whose
                          matrices go to the project's matrices/q3d/.
  - HF Model            : the existing HF_model_ui.HFModelFrame (time-
                          domain waveforms and flat-spectrum transfer
                          functions).

Every long-running / heavy operation (geometry meshing, GPU/CPU field
solves) is launched as a SEPARATE SUBPROCESS -- both because several of
those scripts open their own native GUI (Netgen's viewer, a separate
Tcl/Tk runtime) that would conflict with this app's own Tkinter mainloop
if imported in-process, and because a crash or out-of-memory condition in
one of those heavy solves should not be able to take this whole UI down
with it. All such launches share ONE ProcessRunnerPanel (a persistent
console pinned at the bottom of the window) so at most one heavy job runs
at a time.
"""

import ast
import csv
import importlib
import json
import os
import queue
import re
import shutil
import subprocess
import sys
import threading
import zipfile
import webbrowser
import numpy as np
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import config
import project_paths as pp
import operating_point
import HF_model_ui as hf_ui
import traitement_inductance
import traitement_capacitance

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "thermal"))
import thermal_ui  # noqa: E402  (thermal/ -- analytical + FEM thermal model)
import lumped_inductance_ui  # noqa: E402  (reluctance-network inductance matrix)
PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
UI_SETTINGS_PATH = os.path.join(PROJECT_DIR, ".tmf_ui_settings.json")


def _fmt_pair(v):
    """HF snapshots now record rise time / harmonic count as {"hv":..,"lv":..}
    (each winding has its own trapezoid); older ones carry a plain scalar."""
    if isinstance(v, dict):
        return f"HV {v.get('hv')} / LV {v.get('lv')}"
    return str(v)


def config_path():
    """Resolved on every call rather than frozen into a constant: the
    selected project (see project_paths) can change while the app runs,
    and the Config Editor must then edit the NEW project's config.json."""
    return pp.config_file()

CPU_STAGES = [
    ("1", "Capacitance (Electrostatics)"),
    ("2", "DC Resistance (DC Conduction)"),
    ("3", "Inductance (curl-curl field solve, closed rings)"),
    ("3t", "Inductance -- QUICK TEST (ringp1 self-inductance only)"),
]
GPU_STAGES = [
    ("1", "Capacitance (Electrostatics) -- GPU solve"),
    ("2", "DC Resistance (DC Conduction) -- GPU solve"),
    ("2p", "PEEC self-inductance (ringp1, free space/no core) -- GPU"),
    ("2c", "PEEC self-inductance WITH core (ringp1, BEM) -- GPU"),
    ("3", "Inductance (curl-curl field solve, closed rings) -- GPU solve"),
    ("3t", "Inductance -- QUICK TEST (ringp1 self-inductance only) -- GPU solve"),
]


# ======================================================================
# Shared process console
# ======================================================================
class ProcessRunnerPanel(ttk.LabelFrame):
    """Console for launching project scripts as subprocesses. Streams
    stdout+stderr live into a log, and lets you answer a script's own
    input() prompts (the "press Enter to continue" safety gates several
    simulation functions use before an expensive meshing/factorization
    step) via the Send Enter button -- a subprocess's stdin here is a
    pipe, not a real interactive terminal, so those prompts would
    otherwise block forever with no way to satisfy them."""

    def __init__(self, master):
        super().__init__(master, text="Process console")
        self.proc = None
        self.out_queue = queue.Queue()

        top = ttk.Frame(self)
        top.pack(fill="x", padx=4, pady=2)
        self.status_var = tk.StringVar(value="Idle")
        ttk.Label(top, textvariable=self.status_var).pack(side="left")
        ttk.Button(top, text="Clear log", command=self.clear_log).pack(side="right", padx=2)
        ttk.Button(top, text="Stop", command=self.stop).pack(side="right", padx=2)
        ttk.Button(top, text="Send Enter", command=self.send_enter).pack(side="right", padx=2)

        text_frame = ttk.Frame(self)
        text_frame.pack(fill="both", expand=True, padx=4, pady=4)
        self.text = tk.Text(text_frame, height=12, wrap="word", state="disabled",
                             font=("Consolas", 9), background="#111318", foreground="#dddddd",
                             insertbackground="#dddddd")
        scroll = ttk.Scrollbar(text_frame, orient="vertical", command=self.text.yview)
        self.text.configure(yscrollcommand=scroll.set)
        self.text.pack(side="left", fill="both", expand=True)
        scroll.pack(side="right", fill="y")

        self.after(100, self._poll_queue)

    def is_running(self):
        return self.proc is not None and self.proc.poll() is None

    @staticmethod
    def _child_env(env_extra):
        """Environment for a launched script: this process's own (which
        already carries TMF_PROJECT_DIR) plus env_extra, and a cap on
        OpenBLAS threads unless the user set one -- with its default thread
        count (16 on this PC) OpenBLAS fails to allocate its buffers when
        NGSolve/NetGen load ("Memory allocation still failed after 10
        retries", exit code 0xC0000409); 8 is the largest count that works."""
        env = {**os.environ}
        env.setdefault("OPENBLAS_NUM_THREADS", "8")
        env.update(env_extra or {})
        return env

    def run(self, cmd, cwd=None, initial_input=None, label=None, env_extra=None):
        if self.is_running():
            messagebox.showwarning(
                "Busy", "A process is already running in the console below -- "
                        "stop it or wait for it to finish first.")
            return
        self._log(f"$ {' '.join(cmd)}\n")
        self.status_var.set(f"Running: {label or os.path.basename(cmd[-1])}")
        try:
            # Binary pipes (no text=True) -- see _read_output()'s docstring
            # for why: text-mode line iteration hides any prompt that
            # doesn't end in '\n', which is exactly what input()'s prompt
            # text always looks like, making a script correctly WAITING
            # at a prompt look identical to a hung/broken one.
            self.proc = subprocess.Popen(
                cmd, cwd=cwd or PROJECT_DIR,
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                bufsize=0,
                # Merged onto this process's own environment (which already
                # carries TMF_PROJECT_DIR) rather than replacing it, and
                # passed per launch rather than by mutating os.environ, so a
                # tab's one-off "Save results to" cannot leak into the next
                # tab's run.
                env=self._child_env(env_extra),
            )
        except Exception as exc:
            self._log(f"[failed to start] {exc}\n")
            self.status_var.set("Idle")
            return

        if initial_input:
            try:
                self.proc.stdin.write(initial_input.encode("utf-8"))
                self.proc.stdin.flush()
            except Exception:
                pass

        threading.Thread(target=self._read_output, args=(self.proc,), daemon=True).start()

    def _read_output(self, proc):
        """Reads raw bytes as soon as they're available (os.read returns
        whatever the pipe currently has, it does NOT wait for a full
        buffer or a newline) instead of iterating proc.stdout line by
        line. Line iteration silently withholds any partial/unterminated
        line from the log until either more data or EOF arrives -- and
        every input() prompt (e.g. transformer_geometry.py's trailing
        "click to end", or the CPU stages' "press Enter to continue"
        gates) is written WITHOUT a trailing newline, so with line-based
        reading the log would show nothing at all while the process sat
        correctly waiting for Send Enter, making it look hung."""
        try:
            while True:
                chunk = os.read(proc.stdout.fileno(), 4096)
                if not chunk:
                    break
                self.out_queue.put(chunk.decode("utf-8", errors="replace"))
        except Exception as exc:
            self.out_queue.put(f"[reader error] {exc}\n")
        finally:
            proc.wait()
            self.out_queue.put(f"\n[process exited with code {proc.returncode}]\n")
            self.out_queue.put(None)  # sentinel -> back to Idle

    def _poll_queue(self):
        try:
            while True:
                item = self.out_queue.get_nowait()
                if item is None:
                    self.status_var.set("Idle")
                    continue
                self._log(item)
        except queue.Empty:
            pass
        self.after(100, self._poll_queue)

    def _log(self, text):
        self.text.configure(state="normal")
        self.text.insert("end", text)
        self.text.see("end")
        self.text.configure(state="disabled")

    def clear_log(self):
        self.text.configure(state="normal")
        self.text.delete("1.0", "end")
        self.text.configure(state="disabled")

    def run_own_console(self, cmd, cwd=None, label=None, env_extra=None):
        """Launches cmd with its OWN new console window (Windows) instead
        of piping stdio into this panel's log. Some native-GUI scripts
        (Netgen's 3D viewer via `from netgen.gui import *` / Draw()) open
        a window whose background Tcl/Tk event-pump thread apparently
        needs a real attached console/TTY to stay responsive -- with
        piped stdio the surrounding input()/exit flow works fine (see
        _read_output's docstring for that separate, already-fixed bug),
        but the viewer window itself sat frozen/"Not Responding" the
        whole time it was open. Giving the child its own real console
        (exactly like launching it by hand from a terminal) fixes that.
        Trade-off: no live log capture and no Send Enter here -- the
        script's own console window shows its output, and you answer its
        "press Enter" prompts by clicking into THAT window directly."""
        if self.is_running():
            messagebox.showwarning(
                "Busy", "A process is already running -- "
                        "stop it or wait for it to finish first.")
            return
        self._log(f"$ {' '.join(cmd)}  (opened in its own console window)\n")
        self.status_var.set(f"Running: {label or os.path.basename(cmd[-1])}")
        try:
            self.proc = subprocess.Popen(
                cmd, cwd=cwd or PROJECT_DIR,
                creationflags=subprocess.CREATE_NEW_CONSOLE,
                env=self._child_env(env_extra),
            )
        except Exception as exc:
            self._log(f"[failed to start] {exc}\n")
            self.status_var.set("Idle")
            return
        threading.Thread(target=self._wait_only, args=(self.proc,), daemon=True).start()

    def _wait_only(self, proc):
        proc.wait()
        self.out_queue.put(f"\n[process exited with code {proc.returncode}]\n")
        self.out_queue.put(None)

    def send_enter(self):
        if self.is_running() and self.proc.stdin is None:
            self._log("[this process has its own console window -- click into it and press Enter there]\n")
            return
        if self.is_running():
            try:
                self.proc.stdin.write(b"\n")
                self.proc.stdin.flush()
            except Exception as exc:
                self._log(f"[send enter failed] {exc}\n")
        else:
            self._log("[no process running]\n")

    def stop(self):
        if self.is_running():
            self._log("[stopping process...]\n")
            try:
                self.proc.terminate()
            except Exception as exc:
                self._log(f"[stop failed] {exc}\n")
        else:
            self._log("[no process running]\n")


# ======================================================================
# Config Editor screen -- edits config.json
# ======================================================================
class ConfigField:
    """One editable value of config.json: a label to show, a Tk variable to
    edit it with, and its path (tuple of keys) in the file."""

    def __init__(self, label, kind, path, value):
        self.label = label
        self.kind = kind  # "bool" | "number" | "string"
        self.path = path
        shown = json.dumps(value) if kind == "number" else value
        self.var = tk.BooleanVar(value=shown) if kind == "bool" else tk.StringVar(value=shown)
        self._shown = shown

    def changed(self):
        return self.var.get() != self._shown

    def validate(self):
        if self.kind == "number":
            text = self.var.get().strip()
            try:
                value = ast.literal_eval(text)
            except Exception:
                return f"{self.label}: {text!r} is not a valid number"
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value):
                return f"{self.label}: {text!r} is not a number"
        return None

    def value(self):
        if self.kind == "number":
            return ast.literal_eval(self.var.get().strip())
        return self.var.get()


def _field_for(label, path, value):
    if isinstance(value, bool):
        return ConfigField(label, "bool", path, value)
    if isinstance(value, (int, float)):
        return ConfigField(label, "number", path, value)
    if isinstance(value, str):
        return ConfigField(label, "string", path, value)
    return None  # null / list -- not a value this form edits


def parse_config_fields(data):
    """Returns (general_fields, material_fields) of a config.json's content:
      general_fields  : list of (section_title, ConfigField).
      material_fields : {material_name: [ConfigField, ...]} from MATERIALS --
                         only the leaves of each material's "ngsolve"/"litz"/
                         "ac" sub-dicts (pattern/aedt are identifiers matched
                         elsewhere in the code, not physical values to tune)."""
    general_fields, material_fields = [], {}
    for section, content in data.items():
        if section == "MATERIALS":
            for mat, props in content.items():
                fields = [_field_for(f"{sub}.{key}", (section, mat, sub, key), value)
                          for sub in ("ngsolve", "litz", "ac") for key, value in props.get(sub, {}).items()]
                fields = [f for f in fields if f]
                if fields:
                    material_fields[mat] = fields
            continue
        for name, value in content.items():
            field = _field_for(name, (section, name), value)
            if field:
                general_fields.append((section, field))
    return general_fields, material_fields


def apply_fields(data, fields):
    """Writes every CHANGED field into data (a config.json's content)."""
    for field in fields:
        if field.changed():
            node = data
            for key in field.path[:-1]:
                node = node.setdefault(key, {})
            node[field.path[-1]] = field.value()
    return data


def dump_config(value, depth=0):
    """config.json's text: one parameter per line, innermost dicts and lists
    kept on one line."""
    nested = isinstance(value, dict) and (
        depth <= 1 or any(isinstance(v, (dict, list)) for v in value.values()))
    if not nested:
        return json.dumps(value, ensure_ascii=False)
    pad = "    " * (depth + 1)
    lines = [f"{pad}{json.dumps(k, ensure_ascii=False)}: {dump_config(v, depth + 1)}" for k, v in value.items()]
    return "{\n" + ",\n".join(lines) + "\n" + "    " * depth + "}"


class OperatingPointTable(ttk.LabelFrame):
    """The OPERATING POINT section of config.json as a table: one row per
    frequency, the first being the fundamental, with the voltage and the
    current of each winding (see operating_point.py). Rows can be added and
    removed; apply() writes the columns back as the section's lists."""

    COLS = ((operating_point.KEY_F, "frequency (Hz)"),
            (operating_point.KEYS[("V", "primary")], "V primary (V)"),
            (operating_point.KEYS[("V", "secondary")], "V secondary (V)"),
            (operating_point.KEYS[("I", "primary")], "I primary (A rms)"),
            (operating_point.KEYS[("I", "secondary")], "I secondary (A rms)"))

    def __init__(self, master, values):
        super().__init__(master, text=operating_point.SECTION)
        self._section = dict(values)
        self._initial = self._rows_of(values)
        self.rows = []          # [label widget, [StringVar x 5], [Entry x 5], ratio label]
        self.table = ttk.Frame(self)
        self.table.pack(anchor="w", padx=4, pady=(4, 2))
        for c, (_, text) in enumerate(self.COLS):
            ttk.Label(self.table, text=text).grid(row=0, column=c + 1, padx=4)
        for row in self._initial or [[0.0] * len(self.COLS)]:
            self._add_row(row)
        buttons = ttk.Frame(self)
        buttons.pack(anchor="w", padx=4, pady=2)
        ttk.Button(buttons, text="Add a frequency", command=self._add_row).pack(side="left")
        ttk.Button(buttons, text="Remove the last one", command=self._remove_row).pack(side="left", padx=4)
        ttk.Label(self, foreground="#666", wraplength=700, justify="left", text=(
            "First row = the fundamental (frequency 0 = operating point not set). Voltage of the "
            "fundamental row = AMPLITUDE of the square voltage (+-V level); the voltages of the other "
            "rows are kept but not used. Currents = RMS at each frequency. Used by the Thermal tab "
            "(losses = sum of I_rms^2 Rac(f) over the rows, current densities, peak flux density "
            "B = V / (4 N f Ae) and magnetizing current of the square voltage), the HF Model tab "
            "(amplitude = the fundamental's square voltage, T = 1/f) and the FEMM tabs (voltages, "
            "currents, frequency).")).pack(anchor="w", padx=4, pady=(2, 6))

    def _rows_of(self, values):
        cols = []
        for key, _ in self.COLS:
            v = values.get(key) or []
            cols.append([float(x) for x in (v if isinstance(v, list) else [v])])
        n = len(cols[0])
        return [[col[i] if i < len(col) else 0.0 for col in cols] for i in range(n)]

    def _add_row(self, values=None):
        r = len(self.rows) + 1
        values = values if values is not None else [0.0] * len(self.COLS)
        label = ttk.Label(self.table, text="fundamental" if r == 1 else f"frequency {r}", width=14)
        label.grid(row=r, column=0, sticky="w", padx=4, pady=1)
        svars, entries = [], []
        for c, v in enumerate(values):
            sv = tk.StringVar(value=f"{v:g}")
            e = ttk.Entry(self.table, textvariable=sv, width=13)
            e.grid(row=r, column=c + 1, padx=4, pady=1)
            svars.append(sv)
            entries.append(e)
        ratio = ttk.Label(self.table, foreground="#666", width=10)
        ratio.grid(row=r, column=len(self.COLS) + 1, sticky="w", padx=4)
        self.rows.append([label, svars, entries, ratio])
        svars[0].trace_add("write", lambda *_: self._ratios())
        self._ratios()

    def _remove_row(self):
        if len(self.rows) <= 1:
            return
        label, _, entries, ratio = self.rows.pop()
        for w in [label, ratio] + entries:
            w.destroy()
        self._ratios()

    def _ratios(self):
        """f / f0 next to every row but the first."""
        try:
            f0 = float(self.rows[0][1][0].get())
        except (ValueError, IndexError):
            f0 = 0.0
        for k, (_, svars, _, ratio) in enumerate(self.rows):
            try:
                f = float(svars[0].get())
            except ValueError:
                f = 0.0
            ratio.config(text=f"= {f / f0:.3g} f0" if k and f0 > 0 and f > 0 else "")

    def values(self):
        return [[float(sv.get()) for sv in svars] for _, svars, _, _ in self.rows]

    def validate(self):
        errors = []
        for k, (_, svars, _, _) in enumerate(self.rows):
            for (key, text), sv in zip(self.COLS, svars):
                try:
                    v = float(sv.get())
                except ValueError:
                    errors.append(f"OPERATING POINT, row {k + 1}, {text}: {sv.get()!r} is not a number")
                    continue
                if not np.isfinite(v) or v < 0:
                    errors.append(f"OPERATING POINT, row {k + 1}, {text}: must be >= 0")
            if k:
                try:
                    if float(svars[0].get()) <= 0:
                        errors.append(f"OPERATING POINT, row {k + 1}: the frequency must be > 0")
                except ValueError:
                    pass
        return errors

    def changed(self):
        try:
            return self.values() != self._initial
        except ValueError:
            return True

    def apply(self, data):
        """Writes the table into data (a config.json's content)."""
        rows = self.values()
        section = data.setdefault(operating_point.SECTION, {})
        for c, (key, _) in enumerate(self.COLS):
            section[key] = [int(r[c]) if float(r[c]).is_integer() else r[c] for r in rows]
        return data


class ConfigEditorFrame(ttk.Frame):
    """Form editor for config.json (the selected project's, or the repo's).
    Save validates every value, then writes only the fields that changed into
    the file as it is on disk at that moment, and keeps a .bak of it."""

    def __init__(self, master, on_config_reloaded=None):
        super().__init__(master)
        self.on_config_reloaded = on_config_reloaded
        self.general_fields = []
        self.material_fields = {}
        self._op_values = None
        self.op_table = None

        toolbar = ttk.Frame(self)
        toolbar.pack(fill="x", padx=6, pady=4)
        ttk.Button(toolbar, text="Reload from disk", command=self.reload_from_disk).pack(side="left", padx=2)
        ttk.Button(toolbar, text="Save", command=self.save).pack(side="left", padx=2)
        ttk.Button(toolbar, text="Save and reload into app", command=self.save_and_reload).pack(side="left", padx=2)
        self.status_var = tk.StringVar(value="")
        ttk.Label(toolbar, textvariable=self.status_var).pack(side="left", padx=10)

        outer = ttk.Frame(self)
        outer.pack(fill="both", expand=True, padx=6, pady=4)
        self._canvas = tk.Canvas(outer, highlightthickness=0)
        vscroll = ttk.Scrollbar(outer, orient="vertical", command=self._canvas.yview)
        self.form = ttk.Frame(self._canvas)
        self.form.bind("<Configure>", lambda e: self._canvas.configure(scrollregion=self._canvas.bbox("all")))
        self._canvas.create_window((0, 0), window=self.form, anchor="nw")
        self._canvas.configure(yscrollcommand=vscroll.set)
        self._canvas.pack(side="left", fill="both", expand=True)
        vscroll.pack(side="right", fill="y")
        self._canvas.bind("<MouseWheel>", lambda e: self._canvas.yview_scroll(int(-e.delta / 120), "units"))

        self.reload_from_disk()

    @staticmethod
    def _read():
        with open(config_path(), "r", encoding="utf-8") as f:
            return json.load(f)

    def reload_from_disk(self):
        try:
            data = self._read()
        except (OSError, ValueError) as exc:
            self.status_var.set(f"Could not read {config_path()}: {exc}")
            return
        self.general_fields, self.material_fields = parse_config_fields(data)
        self._op_values = data.get(operating_point.SECTION)
        self._build_form()
        self.status_var.set(f"Loaded {os.path.basename(config_path())}")

    def _build_form(self):
        for child in self.form.winfo_children():
            child.destroy()

        sections, order = {}, []
        for section, field in self.general_fields:
            if section not in sections:
                sections[section] = []
                order.append(section)
            sections[section].append(field)

        for section in order:
            box = ttk.LabelFrame(self.form, text=section)
            box.pack(fill="x", padx=4, pady=4, anchor="w")
            self._render_fields(box, sections[section])

        # The operating point is a table of lists, which the scalar fields
        # above cannot edit.
        self.op_table = None
        if isinstance(self._op_values, dict):
            self.op_table = OperatingPointTable(self.form, self._op_values)
            self.op_table.pack(fill="x", padx=4, pady=4, anchor="w")

        if self.material_fields:
            mat_box = ttk.LabelFrame(self.form, text="MATERIALS")
            mat_box.pack(fill="x", padx=4, pady=4, anchor="w")
            for mat_name, fields in self.material_fields.items():
                sub = ttk.LabelFrame(mat_box, text=mat_name)
                sub.pack(fill="x", padx=4, pady=4, anchor="w")
                self._render_fields(sub, fields)

        ttk.Label(
            self.form, foreground="#666", wraplength=700, justify="left",
            text="Note: sim_frequencies (a list) isn't shown here -- edit it directly "
                 "in config.json.",
        ).pack(anchor="w", padx=8, pady=(4, 10))

    def _render_fields(self, parent, fields):
        for i, field in enumerate(fields):
            ttk.Label(parent, text=field.label, width=28).grid(row=i, column=0, sticky="w", padx=4, pady=2)
            if field.kind == "bool":
                ttk.Checkbutton(parent, variable=field.var).grid(row=i, column=1, sticky="w", padx=4, pady=2)
            else:
                ttk.Entry(parent, textvariable=field.var, width=24).grid(row=i, column=1, sticky="w", padx=4, pady=2)

    def _all_fields(self):
        fields = [f for _, f in self.general_fields]
        for mat_fields in self.material_fields.values():
            fields.extend(mat_fields)
        return fields

    def save(self):
        fields = self._all_fields()
        errors = [msg for msg in (f.validate() for f in fields) if msg]
        if self.op_table is not None:
            errors += self.op_table.validate()
        if errors:
            messagebox.showerror("Invalid value(s)", "\n".join(errors))
            return False

        try:
            data = apply_fields(self._read(), fields)
            if self.op_table is not None and self.op_table.changed():
                self.op_table.apply(data)
            text = dump_config(data) + "\n"
            backup_path = config_path() + ".bak"
            shutil.copy2(config_path(), backup_path)
            with open(config_path(), "w", encoding="utf-8") as f:
                f.write(text)
        except (OSError, ValueError) as exc:
            messagebox.showerror("Could not save", f"{config_path()}:\n{exc}")
            return False
        self.general_fields, self.material_fields = parse_config_fields(data)
        self._op_values = data.get(operating_point.SECTION)
        self._build_form()
        self.status_var.set(f"Saved (backup: {os.path.basename(backup_path)})")
        return True

    def save_and_reload(self):
        if not self.save():
            return
        importlib.reload(config)
        if self.on_config_reloaded:
            self.on_config_reloaded()
        self.status_var.set("Saved and reloaded into running app")


# ======================================================================
# Geometry Builder screen
# ======================================================================
class GeometryBuilderFrame(ttk.Frame):
    def __init__(self, master, runner):
        super().__init__(master)
        self.runner = runner

        ttk.Label(self, justify="left", wraplength=700, text=(
            "Builds the transformer geometry from config.py's CURRENT parameters and "
            "writes transformer_model.step / transformer_model_closed.step (plus a 2D "
            "DXF export). Opens Netgen's own 3D viewer in its OWN console window (not "
            "piped into the process console below) -- Netgen's viewer needs a real "
            "attached console to stay responsive, otherwise it shows as frozen/'Not "
            "Responding'. When you're done looking at it, click into that console "
            "window and press Enter there to let the script exit (or use Stop below "
            "to force it closed)."
        )).pack(anchor="w", padx=10, pady=10)

        row = ttk.Frame(self)
        row.pack(fill="x", padx=10, pady=6)

        round_box = ttk.LabelFrame(row, text="Round conductors")
        round_box.pack(side="left", fill="both", expand=True, padx=(0, 6))
        ttk.Label(round_box, text="transformer_geometry.py", foreground="#555").pack(anchor="w", padx=6, pady=(4, 0))
        ttk.Button(round_box, text="Build geometry",
                   command=lambda: self._build("transformer_geometry.py")).pack(anchor="w", padx=6, pady=6)

        rect_box = ttk.LabelFrame(row, text="Rectangular conductors")
        rect_box.pack(side="left", fill="both", expand=True, padx=(6, 0))
        ttk.Label(rect_box, text="transformer_geometry_rectangular.py", foreground="#555").pack(anchor="w", padx=6, pady=(4, 0))
        ttk.Button(rect_box, text="Build geometry",
                   command=lambda: self._build("transformer_geometry_rectangular.py")).pack(anchor="w", padx=6, pady=6)

        self.out_dir = OutputDirRow(
            self, lambda: os.path.dirname(pp.geometry_file("transformer_model.step")),
            label="Save geometry to")
        self.out_dir.pack(fill="x", padx=10, pady=(4, 6))

        # Section of the built STEP with its dimensions (geometry_dimensions.py,
        # its own process since it loads Netgen/OCC): opened by itself once a
        # Build has written transformer_model_closed.step, or with the button.
        dim_box = ttk.LabelFrame(self, text="Section with dimensions (measured on the STEP)")
        dim_box.pack(fill="x", padx=10, pady=(0, 10))
        ttk.Label(dim_box, wraplength=700, justify="left", text=(
            "Opens by itself as soon as Build geometry has written transformer_model_closed.step: "
            "the section through the column axes with the core, window, yokes, winding heights, "
            "radial build, insulations and air gaps, every distance measured on the STEP, plus "
            "the table of every value. The button opens it for the STEP already in the "
            "geometry folder.")).pack(anchor="w", padx=6, pady=(4, 0))
        row = ttk.Frame(dim_box)
        row.pack(anchor="w", padx=6, pady=6)
        ttk.Button(row, text="Show section with dimensions",
                   command=self._show_dimensions).pack(side="left")
        self.dim_status = tk.StringVar()
        ttk.Label(row, textvariable=self.dim_status, foreground="#555").pack(side="left", padx=8)

    @staticmethod
    def _closed_step():
        return pp.geometry_file("transformer_model_closed.step")

    def _show_dimensions(self, step=None):
        step = step or self._closed_step()
        if not os.path.isfile(step):
            messagebox.showinfo("No geometry", f"{step} not found -- build the geometry first.")
            return
        try:
            subprocess.Popen([sys.executable, "-u", "geometry_dimensions.py", "--step", step],
                             cwd=PROJECT_DIR, env=self.runner._child_env(None),
                             creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        except OSError as exc:
            self.dim_status.set(f"Could not open the section: {exc}")
            return
        self.dim_status.set(f"Opening the section of {step} ...")

    def _build(self, script_name):
        step = self._closed_step()
        before = os.path.getmtime(step) if os.path.isfile(step) else None
        proc_before = self.runner.proc
        self.runner.run_own_console([sys.executable, "-u", script_name], cwd=PROJECT_DIR,
                                     label=script_name, env_extra=self.out_dir.env())
        if self.runner.proc is proc_before:
            return  # not started (another process is running)
        self.dim_status.set("Waiting for the build to write the STEP ...")
        self._watch_step(step, before, None, self.runner.proc, 0)

    def _watch_step(self, step, before, last_size, proc, n):
        """Opens the section once the build has (re)written the closed STEP
        and its size has stopped changing for one poll."""
        size = None
        if os.path.isfile(step) and (before is None or os.path.getmtime(step) > before):
            size = os.path.getsize(step)
            if size > 0 and size == last_size:
                self._show_dimensions(step)
                return
        if size is None and proc.poll() is not None:
            self.dim_status.set("The build ended without writing the STEP.")
            return
        if n < 7200:
            self.after(1000, self._watch_step, step, before, size, proc, n + 1)


# ======================================================================
# NGSolve Simulations screen
# ======================================================================
class StagesTab(ttk.Frame):
    """Mirrors a script's own STAGES dict (simulation_ngsolve.py /
    simulation_ngsolve_cuda.py) as Checkbuttons. Run launches that
    script unmodified as a subprocess and answers its "which stage(s)?"
    input() prompt with the selected keys -- exactly what typing them at
    a real terminal would do. Any FURTHER input() prompts inside the
    stage functions themselves (the CPU stages' own "press Enter to
    continue" gates before an expensive step -- the GPU stages have
    none) need Send Enter in the process console to advance."""

    def __init__(self, master, runner, script_name, stages):
        super().__init__(master)
        self.runner = runner
        self.script_name = script_name
        self.vars = {}
        for key, label in stages:
            var = tk.BooleanVar(value=False)
            ttk.Checkbutton(self, text=f"{key}) {label}", variable=var).pack(anchor="w", padx=10, pady=2)
            self.vars[key] = var
        ttk.Button(self, text=f"Run selected on {script_name}", command=self._run).pack(anchor="w", padx=10, pady=10)
        self.out_dir = OutputDirRow(self, pp.matrix_dir)
        self.out_dir.pack(fill="x", padx=10, pady=(0, 10))

    def _run(self):
        selected = [k for k, v in self.vars.items() if v.get()]
        if not selected:
            messagebox.showinfo("Nothing selected", "Check at least one stage first.")
            return
        self.runner.run([sys.executable, "-u", self.script_name], cwd=PROJECT_DIR,
                         initial_input=",".join(selected) + "\n", label=self.script_name,
                         env_extra=self.out_dir.env())


class LitzSweepTab(ttk.Frame):
    """simulation_ngsolve_litz.py's full AC frequency sweep (CPU only --
    see that file's docstring for why there's no GPU equivalent here)."""

    def __init__(self, master, runner):
        super().__init__(master)
        self.runner = runner
        ttk.Label(self, justify="left", wraplength=560, text=(
            "Full N-ring x frequency-sweep AC inductance/resistance "
            "(simulation_ngsolve_litz.py). A full sweep is FAR more expensive than the "
            "quick single-ring smoke test -- see that file's own docstring/memory "
            "warnings. Uncheck 'quick test' only once you actually mean to run the "
            "full sweep."
        )).pack(anchor="w", padx=10, pady=10)
        self.quick_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(self, text="Quick test only (ringp1)", variable=self.quick_var).pack(anchor="w", padx=10)
        ttk.Button(self, text="Run AC sweep", command=self._run).pack(anchor="w", padx=10, pady=10)
        self.out_dir = OutputDirRow(self, pp.matrix_dir)
        self.out_dir.pack(fill="x", padx=10, pady=(0, 10))

    def _run(self):
        if self.quick_var.get():
            code = "import simulation_ngsolve_litz as lz; lz.run_litz_sweep(test_rings=['ringp1'])"
        else:
            if not messagebox.askyesno(
                "Full sweep",
                "This solves every ring at every swept frequency -- can take a very "
                "long time and a lot of RAM. Continue?",
            ):
                return
            code = "import simulation_ngsolve_litz as lz; lz.run_litz_sweep()"
        self.runner.run([sys.executable, "-u", "-c", code], cwd=PROJECT_DIR,
                         label="simulation_ngsolve_litz.py", env_extra=self.out_dir.env())


class RatioSweepTab(ttk.Frame):
    """simulation_ngsolve_litz_ratio(.py|_cuda.py)'s run_ratio_sweep* --
    the small-representative-sample AC/DC ratio sweep used to scale the
    full DCR.mat/induc.mat matrices, far cheaper than LitzSweepTab's full
    sweep. primary_count/secondary_count default to config.py's own
    LITZ_RATIO_SAMPLE_COUNT_PRIMARY/_SECONDARY but are overridable here
    per run without editing config.py."""

    def __init__(self, master, runner, module_name, function_name, warning=None):
        super().__init__(master)
        self.runner = runner
        self.module_name = module_name
        self.function_name = function_name

        if warning:
            ttk.Label(self, text=warning, justify="left", wraplength=560,
                      foreground="#b30000").pack(anchor="w", padx=10, pady=(10, 4))

        form = ttk.Frame(self)
        form.pack(anchor="w", padx=10, pady=6)
        self.primary_count = tk.IntVar(value=getattr(config, "LITZ_RATIO_SAMPLE_COUNT_PRIMARY", 3))
        self.secondary_count = tk.IntVar(value=getattr(config, "LITZ_RATIO_SAMPLE_COUNT_SECONDARY", 3))
        ttk.Label(form, text="primary_count").grid(row=0, column=0, sticky="w", padx=4, pady=2)
        ttk.Entry(form, textvariable=self.primary_count, width=8).grid(row=0, column=1, padx=4, pady=2)
        ttk.Label(form, text="secondary_count").grid(row=1, column=0, sticky="w", padx=4, pady=2)
        ttk.Entry(form, textvariable=self.secondary_count, width=8).grid(row=1, column=1, padx=4, pady=2)

        self.quick_freq_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(
            self, text="Quick test: only 2 frequencies (1kHz, 1MHz) instead of the full config.sim_frequencies sweep",
            variable=self.quick_freq_var,
        ).pack(anchor="w", padx=10, pady=4)

        ttk.Button(self, text="Run ratio sweep", command=self._run).pack(anchor="w", padx=10, pady=10)
        self.out_dir = OutputDirRow(self, pp.matrix_dir)
        self.out_dir.pack(fill="x", padx=10, pady=(0, 10))

    def _run(self):
        freq_arg = ", frequencies_hz=[1e3, 1e6]" if self.quick_freq_var.get() else ""
        code = (f"import {self.module_name} as m; "
                f"m.{self.function_name}(primary_count={self.primary_count.get()}, "
                f"secondary_count={self.secondary_count.get()}{freq_arg})")
        self.runner.run([sys.executable, "-u", "-c", code], cwd=PROJECT_DIR,
                         label=self.module_name, env_extra=self.out_dir.env())


class InductancePostProcTab(ttk.Frame):
    """traitement_inductance.py's derived quantities, read straight off a
    saved inductance matrix (induc.mat and friends).

    Runs IN-PROCESS rather than through the shared console: this only
    loads a .mat and sums sub-blocks, so there is no meshing or solving to
    wait on and the numbers can just be shown here.

    primary_count/secondary_count are deliberately editable and not
    inferred: a matrix's own size cannot tell you how many of its rows are
    primary (a test_rings subset has fewer rows than config.py's design
    totals, and a Q3D capacitance matrix carries an extra Core row), which
    is exactly why traitement_inductance requires them explicitly."""

    FILE_LABEL = "Inductance .mat"
    DEFAULT_FILE = "induc.mat"

    def __init__(self, master):
        super().__init__(master)

        form = ttk.Frame(self)
        form.pack(fill="x", padx=10, pady=8)

        self.mat_path = tk.StringVar(value=pp.matrix_file(self.DEFAULT_FILE))
        ttk.Label(form, text=self.FILE_LABEL, width=16).grid(row=0, column=0, sticky="w", pady=2)
        ttk.Entry(form, textvariable=self.mat_path, width=52).grid(row=0, column=1, sticky="we", padx=4)
        ttk.Button(form, text="Browse...", command=self._browse).grid(row=0, column=2, padx=2)
        form.columnconfigure(1, weight=1)

        self.primary_count = tk.IntVar(
            value=config.primary_turns_per_layer * config.primary_n_layers)
        self.secondary_count = tk.IntVar(
            value=config.secondary_turns_per_layer * config.secondary_n_layers)
        ttk.Label(form, text="primary_count", width=16).grid(row=1, column=0, sticky="w", pady=2)
        ttk.Entry(form, textvariable=self.primary_count, width=10).grid(row=1, column=1, sticky="w", padx=4)
        ttk.Label(form, text="secondary_count", width=16).grid(row=2, column=0, sticky="w", pady=2)
        ttk.Entry(form, textvariable=self.secondary_count, width=10).grid(row=2, column=1, sticky="w", padx=4)

        self.freq_key = tk.StringVar(value="(first in file)")
        ttk.Label(form, text="frequency key", width=16).grid(row=3, column=0, sticky="w", pady=2)
        self.freq_combo = ttk.Combobox(form, textvariable=self.freq_key, width=20,
                                        values=["(first in file)"], state="readonly")
        self.freq_combo.grid(row=3, column=1, sticky="w", padx=4)
        ttk.Button(form, text="Read keys", command=self._load_keys).grid(row=3, column=2, padx=2)

        ttk.Button(self, text="Compute", command=self._run).pack(anchor="w", padx=10, pady=(0, 6))

        self.out = tk.Text(self, height=16, wrap="word", state="disabled",
                           font=("Consolas", 9), background="#111318", foreground="#dddddd")
        self.out.pack(fill="both", expand=True, padx=10, pady=(0, 10))

    def _browse(self):
        path = filedialog.askopenfilename(
            initialdir=pp.matrix_dir(),
            filetypes=[("MAT files", "*.mat"), ("All files", "*.*")])
        if path:
            self.mat_path.set(path)
            self._load_keys()

    def _load_keys(self):
        """Populates the frequency dropdown from the file itself -- a sweep
        output (litz_sweep-style) can hold several, a single-point solve
        only one."""
        try:
            from scipy.io import loadmat
            keys = [k for k in loadmat(self.mat_path.get()) if k.startswith("f_")]
        except Exception as exc:
            messagebox.showerror("Error", f"Could not read that file:\n{exc}")
            return
        if not keys:
            messagebox.showwarning("No matrices", "That file has no 'f_<freq>' matrix key.")
            return
        self.freq_combo["values"] = ["(first in file)"] + keys
        self.freq_key.set("(first in file)")
        self._log(f"{os.path.basename(self.mat_path.get())}: {len(keys)} frequency key(s) -> {keys}\n")

    def _log(self, text):
        self.out.configure(state="normal")
        self.out.insert("end", text)
        self.out.see("end")
        self.out.configure(state="disabled")

    def _run(self):
        try:
            key = self.freq_key.get()
            res = traitement_inductance.summarize_inductance(
                self.mat_path.get(),
                self.primary_count.get(),
                self.secondary_count.get(),
                freq_key=None if key.startswith("(") else key,
            )
        except Exception as exc:
            messagebox.showerror("Error", str(exc))
            return

        # Values are in nH: every inductance .mat this project writes is
        # saved with display_scale=1e9, and traitement_inductance does not
        # re-scale them.
        self._log(
            f"\n--- {self.mat_path.get()}"
            f"  [{'first key' if key.startswith('(') else key}]"
            f"  P={self.primary_count.get()} S={self.secondary_count.get()} ---\n"
            f"  L_P (primary in series)      = {res['L_primary_series']:.4f} nH\n"
            f"  L_S (secondary in series)    = {res['L_secondary_series']:.4f} nH\n"
            f"  M   (mutual P<->S)           = {res['M']:.4f} nH\n"
            f"  k   (coupling coefficient)   = {res['k']:.6f}\n"
            f"  L_leak referred to primary   = {res['L_leakage_primary']:.4f} nH\n"
            f"  L_leak referred to secondary = {res['L_leakage_secondary']:.4f} nH\n")


class CapacitancePostProcTab(InductancePostProcTab):
    """traitement_capacitance.py's derived quantities, read straight off a
    saved capacitance matrix (cap_data.mat and friends) -- the same form,
    counts and frequency-key picker as the inductance summary, only the
    quantities differ. Values are in pF, as the matrices are stored."""

    FILE_LABEL = "Capacitance .mat"
    DEFAULT_FILE = "cap_data.mat"

    def _run(self):
        try:
            key = self.freq_key.get()
            res = traitement_capacitance.summarize_capacitance(
                self.mat_path.get(),
                self.primary_count.get(),
                self.secondary_count.get(),
                freq_key=None if key.startswith("(") else key,
            )
        except Exception as exc:
            messagebox.showerror("Error", str(exc))
            return

        self._log(
            f"\n--- {self.mat_path.get()}"
            f"  [{'first key' if key.startswith('(') else key}]"
            f"  P={self.primary_count.get()} S={self.secondary_count.get()} ---\n"
            + (f"  ({res['note']})\n" if res["note"] else "")
            + f"  C_ps (primary <-> secondary)    = {res['C_primary_secondary']:.4f} pF\n"
            f"  C_P  (primary series)           = {res['C_primary_series']:.4f} pF\n"
            f"  C_S  (secondary series)         = {res['C_secondary_series']:.4f} pF\n"
            "  C_ps: each winding equipotential (sum of all P<->S capacitances).\n"
            "  C_P/C_S: energy method, voltage linear along the winding\n"
            "           (V/N per turn), own turn-to-turn capacitances only.\n")


def turn_labels_for(n):
    """Turn names for an n x n matrix, and the primary/secondary split point.

    Falls back to plain indices when the matrix disagrees with config (a
    test_rings subset, or a Q3D matrix carrying an extra Core row) rather than
    handing out turn names that would be wrong."""
    n1 = config.primary_turns_per_layer * config.primary_n_layers
    n2 = config.secondary_turns_per_layer * config.secondary_n_layers
    if n1 + n2 == n:
        return ([f"P{i}" for i in range(1, n1 + 1)]
                + [f"S{i}" for i in range(1, n2 + 1)], n1)
    return [str(i) for i in range(n)], 0


class MatrixGrid(ttk.Frame):
    """A read-only matrix table with the winding blocks and the diagonal
    coloured in.

    Built on tk.Text rather than ttk.Treeview for two reasons, both fatal for
    the Treeview here: its tag background colours are silently ignored by the
    native Windows ttk theme, and it can only colour whole ROWS -- there is no
    per-cell background, so the diagonal could not be picked out at all. Text
    tags colour arbitrary character ranges, which is exactly one cell of a
    fixed-width grid."""

    PRIMARY_BG = "#dce9fb"
    SECONDARY_BG = "#ffeccc"
    DIAG_BG = "#ffd34d"
    RULE_FG = "#b0b4b8"
    LABEL_W = 6
    V = "│"
    H = "─"
    X = "┼"

    def __init__(self, master, cell_w=10):
        super().__init__(master)
        self.CELL_W = cell_w
        self.text = tk.Text(self, wrap="none", font=("Consolas", 9),
                            state="disabled", background="#ffffff",
                            foreground="#202124", borderwidth=1, relief="solid")
        vsb = ttk.Scrollbar(self, orient="vertical", command=self.text.yview)
        hsb = ttk.Scrollbar(self, orient="horizontal", command=self.text.xview)
        self.text.configure(yscrollcommand=vsb.set, xscrollcommand=hsb.set)
        self.text.grid(row=0, column=0, sticky="nsew")
        vsb.grid(row=0, column=1, sticky="ns")
        hsb.grid(row=1, column=0, sticky="we")
        self.rowconfigure(0, weight=1)
        self.columnconfigure(0, weight=1)

        self.text.tag_configure("primary", background=self.PRIMARY_BG)
        self.text.tag_configure("secondary", background=self.SECONDARY_BG)
        self.text.tag_configure("head", font=("Consolas", 9, "bold"),
                                background="#eceff1")
        self.text.tag_configure("diag", background=self.DIAG_BG,
                                font=("Consolas", 9, "bold"))
        # Grid lines kept pale so they frame the numbers without competing
        # with them for attention.
        self.text.tag_configure("rule", foreground=self.RULE_FG)
        self.text.tag_raise("diag")

    def legend(self, parent):
        """Colour key, packed by the caller next to its own buttons."""
        tk.Label(parent, text="  primary  ", background=self.PRIMARY_BG).pack(side="left", padx=(12, 2))
        tk.Label(parent, text="  secondary  ", background=self.SECONDARY_BG).pack(side="left", padx=2)
        tk.Label(parent, text="  diagonal  ", background=self.DIAG_BG).pack(side="left", padx=2)

    def show(self, matrix, labels, n_primary, fmt="{:.4g}"):
        """Renders a numeric matrix, formatting each entry with `fmt`."""
        cells = [["" if not np.isfinite(v) else fmt.format(v) for v in row]
                 for row in matrix]
        self.show_cells(cells, labels, n_primary)

    def show_cells(self, cells, labels, n_primary, header=""):
        """Renders a grid of already-formatted strings -- which is what lets one
        cell carry two quantities side by side. Every row is shaded by its
        winding and each row's DIAGONAL cell is highlighted on top."""
        t = self.text
        t.configure(state="normal")
        t.delete("1.0", "end")

        def cell(s):
            # Hard-clipped to CELL_W: a value wider than the column would push
            # every later column along that line and silently misalign both the
            # borders and the diagonal tag against the numbers they mark.
            return f"{s[:self.CELL_W]:>{self.CELL_W}}"

        def data_line(first, values):
            return (f"{first:>{self.LABEL_W}}" + self.V
                    + self.V.join(cell(v) for v in values) + self.V)

        # Box-drawing rules, one per row boundary: a 60-column grid of bare
        # numbers is very hard to track across, and the ruled cells make each
        # row/column pair findable by eye. The separator inside a cell (" | ",
        # for the L|C view) is a different character from the border on purpose,
        # so the two never read as the same thing.
        rule = (self.H * self.LABEL_W + self.X
                + self.X.join(self.H * self.CELL_W for _ in labels) + self.X)

        t.insert("end", data_line(header, labels) + "\n")
        t.tag_add("head", "1.0", "1.end")
        t.insert("end", rule + "\n")
        t.tag_add("rule", "2.0", "2.end")

        # Header plus its rule occupy lines 1-2, then each row costs two lines
        # (the row itself, then the rule under it).
        for i, name in enumerate(labels):
            line = 3 + 2 * i
            t.insert("end", data_line(name, cells[i]) + "\n")
            t.insert("end", rule + "\n")
            t.tag_add("rule", f"{line + 1}.0", f"{line + 1}.end")
            if n_primary:
                t.tag_add("primary" if i < n_primary else "secondary",
                          f"{line}.0", f"{line}.end")
            start = self.LABEL_W + 1 + i * (self.CELL_W + 1)
            t.tag_add("diag", f"{line}.{start}", f"{line}.{start + self.CELL_W}")

        t.tag_raise("diag")
        t.configure(state="disabled")


def _load_matrix(path, key_wanted):
    """The chosen (or first) 'f_<freq>' matrix from a .mat, plus its key."""
    from scipy.io import loadmat
    data = loadmat(path)
    keys = [k for k in data if k.startswith("f_")]
    if not keys:
        raise ValueError(f"{os.path.basename(path)} has no 'f_<freq>' matrix key.")
    key = keys[0] if key_wanted == "(first in file)" else key_wanted
    if key not in data:
        raise ValueError(f"{os.path.basename(path)} has no key '{key}'.")
    return np.asarray(data[key], dtype=float), key


def _export_grid(matrix, labels, unit_label, fmt="{:.6g}"):
    """Writes the displayed matrix to CSV. Returns the path, or None if the
    user cancelled."""
    path = filedialog.asksaveasfilename(
        defaultextension=".csv", initialdir=pp.matrix_dir(),
        filetypes=[("CSV", "*.csv"), ("All files", "*.*")])
    if not path:
        return None
    with open(path, "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow([unit_label] + labels)
        for i, name in enumerate(labels):
            w.writerow([name] + ["" if not np.isfinite(v) else fmt.format(v)
                                  for v in matrix[i]])
    return path


class LCTableTab(ttk.Frame):
    """Inductance and capacitance side by side -- both values of a turn pair in
    ONE cell, separated by SEP.

    Shown together rather than in two tables because the pair is what matters:
    L_ij and C_ij describe the same two turns, and reading them next to each
    other is what makes an outlier (a large mutual inductance against a
    negligible capacitance, say) visible at a glance.

    Two unit dropdowns per matrix, not one: what the file HOLDS and what you
    want to SEE are independent, and neither can be inferred from the numbers.
    This project writes induc.mat in nH and cap_data.mat in pF (Q3D's
    per-quantity report unit), which is why those are the stored defaults --
    but a matrix from elsewhere may be in SI, and reading it as nH would be off
    by a factor of 1e9 while still looking like a plausible table."""

    SEP = " | "
    UNITS = {"H": 1.0, "mH": 1e-3, "uH": 1e-6, "nH": 1e-9, "pH": 1e-12,
             "F": 1.0, "mF": 1e-3, "uF": 1e-6, "nF": 1e-9, "pF": 1e-12}
    L_UNITS = ("H", "mH", "uH", "nH", "pH")
    C_UNITS = ("F", "mF", "uF", "nF", "pF")

    def __init__(self, master):
        super().__init__(master)
        self.L = self.C = None
        self.labels = []

        form = ttk.LabelFrame(self, text="Matrices")
        form.pack(fill="x", padx=10, pady=(10, 4))
        self.l_path = tk.StringVar(value=pp.matrix_file("induc.mat"))
        self.c_path = tk.StringVar(value=pp.matrix_file("cap_data.mat"))
        self.l_key = tk.StringVar(value="(first in file)")
        self.c_key = tk.StringVar(value="(first in file)")
        self.l_stored = tk.StringVar(value="nH")
        self.l_show = tk.StringVar(value="nH")
        self.c_stored = tk.StringVar(value="pF")
        self.c_show = tk.StringVar(value="pF")
        self.l_combo = self._row(form, 0, "Inductance .mat", self.l_path, self.l_key,
                                 self.l_stored, self.l_show, self.L_UNITS)
        self.c_combo = self._row(form, 1, "Capacitance .mat", self.c_path, self.c_key,
                                 self.c_stored, self.c_show, self.C_UNITS)
        form.columnconfigure(1, weight=1)
        ttk.Label(form, justify="left", wraplength=640, foreground="#666", text=(
            "Each cell shows  inductance | capacitance  for that pair of turns. "
            "'in' is the unit the FILE holds, 'show' the unit displayed -- leave both "
            "at nH / pF for this project's own output. The diagonal is each turn "
            "with itself."
        )).grid(row=2, column=0, columnspan=8, sticky="w", padx=6, pady=(2, 6))

        bar = ttk.Frame(self)
        bar.pack(fill="x", padx=10, pady=(0, 4))
        ttk.Button(bar, text="Show L | C", command=self._run).pack(side="left")
        ttk.Button(bar, text="Export CSV...", command=self._export).pack(side="left", padx=6)
        self.status = ttk.Label(bar, foreground="#444")

        # Wider cells than the single-value grids: two numbers plus the
        # separator do not fit in ten characters, and an overflowing cell would
        # shift every column after it and misalign the diagonal highlight.
        self.grid_view = MatrixGrid(self, cell_w=18)
        self.grid_view.legend(bar)
        self.status.pack(side="left", padx=10)
        self.grid_view.pack(fill="both", expand=True, padx=10, pady=(0, 10))

    def _row(self, parent, r, label, path_var, key_var, stored_var, show_var, units):
        ttk.Label(parent, text=label, width=16).grid(row=r, column=0, sticky="w", padx=6, pady=3)
        ttk.Entry(parent, textvariable=path_var).grid(row=r, column=1, sticky="we", padx=4)
        ttk.Button(parent, text="Browse...", width=9,
                   command=lambda: self._browse(path_var)).grid(row=r, column=2, padx=2)
        combo = ttk.Combobox(parent, textvariable=key_var, width=15, state="readonly",
                             values=["(first in file)"])
        combo.grid(row=r, column=3, padx=4)
        ttk.Label(parent, text="in").grid(row=r, column=4, sticky="e")
        ttk.Combobox(parent, textvariable=stored_var, width=4, state="readonly",
                     values=list(units)).grid(row=r, column=5, padx=(2, 6))
        ttk.Label(parent, text="show").grid(row=r, column=6, sticky="e")
        ttk.Combobox(parent, textvariable=show_var, width=4, state="readonly",
                     values=list(units)).grid(row=r, column=7, padx=2)
        ttk.Button(parent, text="Read keys", width=10,
                   command=self._load_keys).grid(row=r, column=8, padx=2)
        return combo

    def _browse(self, var):
        path = filedialog.askopenfilename(
            initialdir=pp.matrix_dir(),
            filetypes=[("MAT files", "*.mat"), ("All files", "*.*")])
        if path:
            var.set(path)
            self._load_keys()

    def _load_keys(self):
        from scipy.io import loadmat
        for path_var, combo, key_var in ((self.l_path, self.l_combo, self.l_key),
                                          (self.c_path, self.c_combo, self.c_key)):
            try:
                keys = [k for k in loadmat(path_var.get()) if k.startswith("f_")]
            except Exception:  # noqa: BLE001 -- the other file may still be readable
                continue
            combo["values"] = ["(first in file)"] + keys
            if key_var.get() not in combo["values"]:
                key_var.set("(first in file)")

    def _run(self):
        try:
            L, l_key = _load_matrix(self.l_path.get(), self.l_key.get())
            C, c_key = _load_matrix(self.c_path.get(), self.c_key.get())
        except Exception as exc:  # noqa: BLE001
            messagebox.showerror("Could not read a matrix", str(exc))
            return
        if L.shape != C.shape:
            messagebox.showerror(
                "Shape mismatch",
                f"The two matrices describe different systems:\n"
                f"  inductance  {L.shape}\n  capacitance {C.shape}\n\n"
                "They must be the same size to sit in the same table.")
            return

        # stored -> shown, via SI. Converting through the base unit means the
        # two dropdowns stay independent instead of needing a factor per pair.
        L = L * (self.UNITS[self.l_stored.get()] / self.UNITS[self.l_show.get()])
        C = C * (self.UNITS[self.c_stored.get()] / self.UNITS[self.c_show.get()])

        self.L, self.C = L, C
        self.labels, n_primary = turn_labels_for(L.shape[0])
        cells = [[f"{L[i, j]:.3g}{self.SEP}{C[i, j]:.3g}" for j in range(L.shape[1])]
                 for i in range(L.shape[0])]
        head = f"{self.l_show.get()}|{self.c_show.get()}"
        self.grid_view.show_cells(cells, self.labels, n_primary, header=head)
        self.status.config(
            text=f"{L.shape[0]}x{L.shape[1]}  L from {l_key} "
                 f"({np.diag(L).min():.4g}..{np.diag(L).max():.4g} {self.l_show.get()} diag), "
                 f"C from {c_key} "
                 f"({np.diag(C).min():.4g}..{np.diag(C).max():.4g} {self.c_show.get()} diag)")

    def _export(self):
        if self.L is None:
            messagebox.showinfo("Nothing to export", "Show the table first.")
            return
        path = filedialog.asksaveasfilename(
            defaultextension=".csv", initialdir=pp.matrix_dir(),
            initialfile="inductance_capacitance.csv",
            filetypes=[("CSV", "*.csv"), ("All files", "*.*")])
        if not path:
            return
        try:
            with open(path, "w", encoding="utf-8", newline="") as fh:
                w = csv.writer(fh)
                # Two columns per turn in the CSV rather than one packed string:
                # a spreadsheet should get numbers it can compute with, even
                # though the on-screen grid packs them for readability.
                head = [f"L[{self.l_show.get()}]|C[{self.c_show.get()}]"]
                for lab in self.labels:
                    head += [f"{lab} L", f"{lab} C"]
                w.writerow(head)
                for i, name in enumerate(self.labels):
                    row = [name]
                    for j in range(len(self.labels)):
                        row += [f"{self.L[i, j]:.6g}", f"{self.C[i, j]:.6g}"]
                    w.writerow(row)
        except OSError as exc:
            messagebox.showerror("Could not write CSV", str(exc))
            return
        self.status.config(text=f"Exported to {path}")


class ResonanceTab(ttk.Frame):
    """Resonant frequencies between the SUMMARY quantities of an inductance
    and a capacitance matrix: every inductance of the Inductance Summary
    (L_P, L_S, M, leakage referred to either side) against every capacitance
    of the Capacitance Summary (C_ps, C_P, C_S), f = 1 / (2*pi*sqrt(L*C)) in Hz.

    The table carries BOTH the raw capacitances and a primary-referred version
    of each ('->prim' columns): C_ps and C_S are secondary-side quantities,
    referred by C' = C*(Ns/Np)^2 = C/n^2 (n=Np/Ns), while C_P is already a
    primary-side quantity (its referred value equals the raw one). Every
    inductance resonates against all columns, so the L_P row with the '->prim'
    columns is the resonance viewed from the primary.

    Both summaries come from the same functions the two summary sub-tabs
    use, so the numbers here are exactly the ones shown there.

    Units are asked for rather than assumed: this project's files are not in
    SI (induc.mat stores nH, cap_data.mat stores pF, following Q3D's
    per-quantity report unit), and getting that wrong moves every frequency by
    orders of magnitude while still looking like a plausible number."""

    UNITS = {"H": 1.0, "mH": 1e-3, "uH": 1e-6, "nH": 1e-9, "pH": 1e-12,
             "F": 1.0, "mF": 1e-3, "uF": 1e-6, "nF": 1e-9, "pF": 1e-12}

    # (summary key, label) -- the inductances and capacitances combined.
    INDUCTANCES = (("L_primary_series", "L_P  primary series"),
                   ("L_secondary_series", "L_S  secondary series"),
                   ("M", "M    mutual P<->S"),
                   ("L_leakage_primary", "L_leak referred to primary"),
                   ("L_leakage_secondary", "L_leak referred to secondary"))
    CAPACITANCES = (("C_primary_secondary", "C_ps"),
                    ("C_primary_series", "C_P"),
                    ("C_secondary_series", "C_S"))

    def __init__(self, master):
        super().__init__(master)
        self.rows = None  # [(L label, L value, [f per capacitance])] of the last run
        self.cols = None  # [(C label, C value)]

        form = ttk.LabelFrame(self, text="Matrices")
        form.pack(fill="x", padx=10, pady=(10, 4))

        self.l_path = tk.StringVar(value=pp.matrix_file("induc.mat"))
        self.c_path = tk.StringVar(value=pp.matrix_file("cap_data.mat"))
        self.l_key = tk.StringVar(value="(first in file)")
        self.c_key = tk.StringVar(value="(first in file)")
        self.l_unit = tk.StringVar(value="nH")
        self.c_unit = tk.StringVar(value="pF")

        self.l_combo = self._row(form, 0, "Inductance .mat", self.l_path, self.l_key,
                                 self.l_unit, ("H", "mH", "uH", "nH", "pH"))
        self.c_combo = self._row(form, 1, "Capacitance .mat", self.c_path, self.c_key,
                                 self.c_unit, ("F", "mF", "uF", "nF", "pF"))
        form.columnconfigure(1, weight=1)

        counts = ttk.Frame(form)
        counts.grid(row=2, column=0, columnspan=6, sticky="w", padx=6, pady=(4, 0))
        self.primary_count = tk.IntVar(
            value=config.primary_turns_per_layer * config.primary_n_layers)
        self.secondary_count = tk.IntVar(
            value=config.secondary_turns_per_layer * config.secondary_n_layers)
        ttk.Label(counts, text="primary_count").pack(side="left")
        ttk.Entry(counts, textvariable=self.primary_count, width=8).pack(side="left", padx=(4, 14))
        ttk.Label(counts, text="secondary_count").pack(side="left")
        ttk.Entry(counts, textvariable=self.secondary_count, width=8).pack(side="left", padx=4)

        ttk.Label(form, justify="left", wraplength=640, foreground="#666", text=(
            "Defaults match what this project writes: induc.mat in nH, cap_data.mat "
            "in pF. Each cell is f = 1/(2*pi*sqrt(L*C)) in Hz; a blank cell means "
            "L*C <= 0 (e.g. a negative mutual), which has no real resonance."
        )).grid(row=3, column=0, columnspan=6, sticky="w", padx=6, pady=(2, 6))

        bar = ttk.Frame(self)
        bar.pack(fill="x", padx=10, pady=(0, 4))
        ttk.Button(bar, text="Compute resonant frequencies", command=self._run).pack(side="left")
        ttk.Button(bar, text="Export CSV...", command=self._export).pack(side="left", padx=6)
        self.status = ttk.Label(bar, foreground="#444")
        self.status.pack(side="left", padx=10)

        table_wrap = ttk.Frame(self)
        table_wrap.pack(fill="both", expand=True, padx=10, pady=(0, 10))
        self.table = ttk.Treeview(table_wrap, show="headings", height=8)
        xscroll = ttk.Scrollbar(table_wrap, orient="horizontal", command=self.table.xview)
        self.table.configure(xscrollcommand=xscroll.set)
        self.table.pack(side="top", fill="both", expand=True)
        xscroll.pack(side="bottom", fill="x")

        # The table carries BOTH the raw capacitances and a primary-referred
        # version of each. Referral secondary->primary is C' = C*(Ns/Np)^2 =
        # C/n^2 (n=Np/Ns); C_P is already a primary-side quantity, so its
        # referred value equals the raw one.
        self.primary_view = None  # [(cap label, C referred (file unit), None)]
        self.primary_frame = ttk.LabelFrame(
            self, text="Primary referral (the '->prim' columns above)")
        self.primary_frame.pack(fill="x", padx=10, pady=(0, 10))
        self.primary_readout = ttk.Label(self.primary_frame, justify="left", font="TkFixedFont")
        self.primary_readout.pack(anchor="w", padx=8, pady=6)

    def _row(self, parent, r, label, path_var, key_var, unit_var, units):
        ttk.Label(parent, text=label, width=16).grid(row=r, column=0, sticky="w", padx=6, pady=3)
        ttk.Entry(parent, textvariable=path_var).grid(row=r, column=1, sticky="we", padx=4)
        ttk.Button(parent, text="Browse...", width=9,
                   command=lambda: self._browse(path_var)).grid(row=r, column=2, padx=2)
        combo = ttk.Combobox(parent, textvariable=key_var, width=16, state="readonly",
                             values=["(first in file)"])
        combo.grid(row=r, column=3, padx=4)
        ttk.Combobox(parent, textvariable=unit_var, width=5, state="readonly",
                     values=list(units)).grid(row=r, column=4, padx=2)
        ttk.Button(parent, text="Read keys", width=10,
                   command=self._load_keys).grid(row=r, column=5, padx=2)
        return combo

    def _browse(self, var):
        path = filedialog.askopenfilename(
            initialdir=pp.matrix_dir(),
            filetypes=[("MAT files", "*.mat"), ("All files", "*.*")])
        if path:
            var.set(path)
            self._load_keys()

    def _load_keys(self):
        from scipy.io import loadmat
        for path_var, combo, key_var in ((self.l_path, self.l_combo, self.l_key),
                                          (self.c_path, self.c_combo, self.c_key)):
            try:
                keys = [k for k in loadmat(path_var.get()) if k.startswith("f_")]
            except Exception:  # noqa: BLE001 -- the other file may still be readable
                continue
            combo["values"] = ["(first in file)"] + keys
            if key_var.get() not in combo["values"]:
                key_var.set("(first in file)")

    @staticmethod
    def _key(var):
        return None if var.get().startswith("(") else var.get()

    def _run(self):
        try:
            p, s = self.primary_count.get(), self.secondary_count.get()
            ind = traitement_inductance.summarize_inductance(
                self.l_path.get(), p, s, freq_key=self._key(self.l_key))
            cap = traitement_capacitance.summarize_capacitance(
                self.c_path.get(), p, s, freq_key=self._key(self.c_key))
        except Exception as exc:  # noqa: BLE001
            messagebox.showerror("Could not compute a summary", str(exc))
            return

        l_unit, c_unit = self.l_unit.get(), self.c_unit.get()
        l_scale, c_scale = self.UNITS[l_unit], self.UNITS[c_unit]

        # Each capacitance is REFERRED TO THE PRIMARY before being used in the
        # table: C_ps and C_S are secondary-side quantities, referred by
        # C' = C*(Ns/Np)^2 = C/n^2 (n = Np/Ns); C_P is already a primary-side
        # quantity, so it is left unscaled. These referred values then resonate
        # against EVERY inductance in the table, f = 1/(2*pi*sqrt(L*C')).
        n_inv2 = (s / p) ** 2 if p > 0 else float("nan")  # (Ns/Np)^2 = 1/n^2
        referral = {
            "C_primary_series": 1.0,     # C_P already on the primary
            "C_primary_secondary": n_inv2,
            "C_secondary_series": n_inv2,
        }
        # Keep the raw capacitances AND add a primary-referred version of each,
        # so every inductance resonates against both sets of columns.
        raw_cols = [(label, cap[key]) for key, label in self.CAPACITANCES]
        ref_cols = [(f"{label}->prim", cap[key] * referral[key]) for key, label in self.CAPACITANCES]
        self.cols = raw_cols + ref_cols
        self.rows = []
        for key, label in self.INDUCTANCES:
            L = ind[key]
            freqs = []
            for _, C in self.cols:
                product = (L * l_scale) * (C * c_scale)
                freqs.append(1.0 / (2.0 * np.pi * np.sqrt(product)) if product > 0 else None)
            self.rows.append((label, L, freqs))

        columns = ["L", "value"] + [f"c{k}" for k in range(len(self.cols))]
        self.table.configure(columns=columns)
        self.table.heading("L", text="Inductance", anchor="w")
        self.table.column("L", width=210, anchor="w")
        self.table.heading("value", text=f"L ({l_unit})")
        self.table.column("value", width=110, anchor="e")
        for k, (label, C) in enumerate(self.cols):
            self.table.heading(f"c{k}", text=f"{label} = {C:.4g} {c_unit}")
            self.table.column(f"c{k}", width=160, anchor="e")
        self.table.delete(*self.table.get_children())
        for label, L, freqs in self.rows:
            self.table.insert("", "end", values=[label, f"{L:.4f}"] + [
                "" if f is None else f"{f:,.0f} Hz" for f in freqs])

        # Context note: the '->prim' columns are the primary-referred values;
        # every inductance row resonates against both the raw and the referred
        # columns.
        self.primary_view = [(label, C, None) for label, C in ref_cols]
        if s > 0:
            note = (f"'->prim' columns = capacitances REFERRED TO THE PRIMARY.   "
                    f"n = Np/Ns = {p}/{s} = {p / s:.4f}   "
                    f"referral x (Ns/Np)^2 = {n_inv2:.4f}\n"
                    f"  C_ps    : {cap['C_primary_secondary']:.4f} -> {cap['C_primary_secondary'] * n_inv2:.4f} {c_unit}\n"
                    f"  C_S     : {cap['C_secondary_series']:.4f} -> {cap['C_secondary_series'] * n_inv2:.4f} {c_unit}\n"
                    f"  C_P     : {cap['C_primary_series']:.4f} {c_unit} (unchanged, already on the primary)\n"
                    f"Every inductance row resonates against all columns; the L_P row with "
                    f"the '->prim' columns is the resonance viewed from the primary.")
        else:
            note = "secondary_count = 0"
        self.primary_readout.config(text=note)

        valid = [f for _, _, freqs in self.rows for f in freqs if f is not None]
        self.status.config(
            text=f"{len(valid)} of {len(self.rows) * len(self.cols)} combinations resonate"
                 + (f"; {min(valid):,.0f} .. {max(valid):,.0f} Hz" if valid else "")
                 + (f"  ({cap['note']})" if cap.get("note") else ""))

    def _export(self):
        if self.rows is None:
            messagebox.showinfo("Nothing to export", "Compute the table first.")
            return
        path = filedialog.asksaveasfilename(
            initialdir=pp.output_dir(pp.matrix_dir()), defaultextension=".csv",
            initialfile="resonant_frequencies.csv",
            filetypes=[("CSV files", "*.csv"), ("All files", "*.*")])
        if not path:
            return
        try:
            with open(path, "w", newline="") as fh:
                w = csv.writer(fh)
                w.writerow(["raw capacitances and their primary-referred ('->prim') versions; "
                            "the L_P row with the '->prim' columns is the resonance viewed from the primary"])
                w.writerow(["inductance", f"L ({self.l_unit.get()})"]
                           + [f"f with {label} = {C:.6g} {self.c_unit.get()} (Hz)"
                              for label, C in self.cols])
                for label, L, freqs in self.rows:
                    w.writerow([label, f"{L:.6g}"] + ["" if f is None else f"{f:.6g}" for f in freqs])
        except OSError as exc:
            messagebox.showerror("Could not write CSV", str(exc))
            return
        self.status.config(text=f"Exported to {path}")


class PostProcessingFrame(ttk.Frame):
    """Everything that derives numbers from already-saved matrices rather than
    solving anything: no meshing, no subprocess, just file in / table out."""

    def __init__(self, master):
        super().__init__(master)
        nb = ttk.Notebook(self)
        nb.pack(fill="both", expand=True, padx=6, pady=6)
        nb.add(InductancePostProcTab(nb), text="Inductance Summary")
        nb.add(CapacitancePostProcTab(nb), text="Capacitance Summary")
        nb.add(LCTableTab(nb), text="Inductance | Capacitance")
        nb.add(ResonanceTab(nb), text="Resonant Frequencies")

class ColabTab(ttk.Frame):
    """Hands the NGSolve stages off to Google Colab, for solves this machine
    cannot fit. colab_ngsolve.ipynb is SELF-CONTAINED: it clones nothing and
    imports no project module -- the simulation code is inlined in the notebook
    itself (generated from simulation_ngsolve.py, so it is the same physics),
    you upload the STEP files, and the result matrices land in your Drive.

    That matters because the direct sparse factorisation is what runs out of
    memory here: capacitance and the finer inductance meshes both die with
    'bad allocation' on 16GB once other things are open, while a Colab
    High-RAM runtime has the headroom."""

    NOTEBOOKS = (
        ("colab_ngsolve.ipynb",
         "CPU  -- direct sparse factorisation. The dependable one; the "
         "factorisation is what runs out of memory, so use a High-RAM runtime."),
        ("colab_ngsolve_gpu.ipynb",
         "GPU  -- CuPy conjugate gradient. Far lighter on memory (no fill-in), "
         "needs a T4 runtime. The AC path is known not to converge; DC stages only."),
    )
    NOTEBOOK = NOTEBOOKS[0][0]   # the one 'Show notebook in folder' reveals

    def __init__(self, master):
        super().__init__(master)

        ttk.Label(self, justify="left", wraplength=620, text=(
            "Run the NGSolve stages (capacitance, DC resistance, inductance) on "
            "Google Colab instead of this machine. The notebook is self-contained: "
            "no repo clone, no local imports -- it asks you to upload the STEP "
            "file(s), runs the stage, and writes the .mat matrices to your Google "
            "Drive. Download them into the project's matrices/ folder afterwards "
            "and the rest of the app reads them like a local run."
        )).pack(anchor="w", padx=10, pady=(10, 6))

        steps = ttk.LabelFrame(self, text="How to use it")
        steps.pack(fill="x", padx=10, pady=4)
        ttk.Label(steps, justify="left", wraplength=600, text=(
            "1.  Open Colab below, then File > Upload notebook and pick the file "
            "shown here.\n"
            "2.  Runtime > Change runtime type > High-RAM for the heavy solves.\n"
            "3.  Run the cells top to bottom; upload transformer_model.step "
            "(capacitance, DC resistance) and/or transformer_model_closed.step "
            "(inductance) when asked, plus this project's config.py so Colab uses "
            "your settings rather than the notebook's defaults.\n"
            "4.  Results appear in your Drive folder; download them back here."
        )).pack(anchor="w", padx=8, pady=6)

        loc = ttk.LabelFrame(self, text="Notebook and geometry for this project")
        loc.pack(fill="x", padx=10, pady=4)
        self.nb_var = tk.StringVar()
        ttk.Label(loc, textvariable=self.nb_var, justify="left",
                  font=("Consolas", 8)).pack(anchor="w", padx=8, pady=(6, 0))

        src_row = ttk.Frame(loc)
        src_row.pack(fill="x", padx=8, pady=(6, 0))
        ttk.Label(src_row, text="Folder to bundle", width=15).pack(side="left")
        self.src_var = tk.StringVar()
        ttk.Entry(src_row, textvariable=self.src_var).pack(side="left", fill="x", expand=True, padx=4)
        ttk.Button(src_row, text="Choose...", width=9, command=self._choose_src).pack(side="left", padx=2)

        row = ttk.Frame(loc)
        row.pack(anchor="w", padx=8, pady=6)
        ttk.Button(row, text="Create upload bundle", command=self._make_bundle).pack(side="left", padx=(0, 4))
        ttk.Button(row, text="Open Google Colab", command=self._open_colab).pack(side="left", padx=4)
        ttk.Button(row, text="Show notebook in folder", command=self._reveal).pack(side="left", padx=4)
        ttk.Button(row, text="Refresh", command=self.refresh).pack(side="left", padx=4)

        self.status = ttk.Label(self, justify="left", wraplength=620, foreground="#444")
        self.status.pack(anchor="w", padx=10, pady=(2, 8))
        self.refresh()

    def notebook_path(self):
        return os.path.join(PROJECT_DIR, self.NOTEBOOK)

    def refresh(self):
        """Points the bundle at the CURRENT project, so switching project and
        coming back here picks up that project's own files rather than whatever
        was selected last time."""
        lines = []
        for name, blurb in self.NOTEBOOKS:
            path = os.path.join(PROJECT_DIR, name)
            mark = "" if os.path.isfile(path) else "   (MISSING)"
            lines.append(f"{name}{mark}\n    {blurb}")
        self.nb_var.set("\n".join(lines))
        self.src_var.set(pp.root() or PROJECT_DIR)
        self.status.config(text=self._describe(self.src_var.get()))

    def _choose_src(self):
        path = filedialog.askdirectory(title="Folder to bundle for Colab",
                                        initialdir=self.src_var.get() or PROJECT_DIR)
        if path:
            self.src_var.set(os.path.normpath(path))
            self.status.config(text=self._describe(path))

    @staticmethod
    def _collect(folder):
        """The files Colab actually needs, found anywhere under `folder` -- a
        project keeps them in geometry/ and config/, a flat repo keeps them side
        by side, and this handles both without asking which layout it is.

        Only *.step and config.json: the notebook inlines its own simulation code,
        so shipping .py sources would just risk Colab importing a stale copy."""
        found = {}
        for root, _dirs, names in os.walk(folder):
            for n in names:
                if n.lower().endswith(".step") or n == "config.json":
                    found.setdefault(n, os.path.join(root, n))
        return found

    def _describe(self, folder):
        if not folder or not os.path.isdir(folder):
            return "Pick a folder to bundle."
        found = self._collect(folder)
        if not found:
            return f"No .step or config.json found under {folder}"
        total = sum(os.path.getsize(p) for p in found.values()) / 1e6
        return (f"{len(found)} file(s) to bundle ({total:.1f} MB): "
                f"{', '.join(sorted(found))}")

    def _make_bundle(self):
        """Zips those files FLAT (no directory prefixes) next to the notebook.
        Flat because the notebook searches recursively for *.step and config.py
        after unpacking -- keeping the tree would still work, but a flat archive
        makes it obvious at a glance what Colab is about to receive.

        The notebooks import a config.py: the archive holds one generated from
        config.json (inside the archive only)."""
        folder = self.src_var.get()
        found = self._collect(folder)
        if not found:
            messagebox.showerror("Nothing to bundle",
                                 f"No .step or config.json found under\n{folder}")
            return
        label = os.path.basename(os.path.normpath(folder)) or "project"
        out = os.path.join(PROJECT_DIR, f"colab_upload_{label}.zip")
        try:
            with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
                for name, path in sorted(found.items()):
                    if name == "config.json":
                        values = config._load(path)
                        z.writestr("config.py", "".join(f"{k} = {v!r}\n" for k, v in values.items()))
                    else:
                        z.write(path, arcname=name)
        except (OSError, ValueError) as exc:
            messagebox.showerror("Could not write bundle", str(exc))
            return
        size = os.path.getsize(out) / 1e6
        self.status.config(
            text=f"Bundle ready ({size:.1f} MB): {out}\n"
                 f"contains {', '.join(sorted(found))} -- upload this single file "
                 f"in the notebook's step 3.")
        try:
            subprocess.Popen(["explorer", "/select,", os.path.normpath(out)])
        except Exception:  # noqa: BLE001
            pass

    def _open_colab(self):
        webbrowser.open("https://colab.research.google.com/")
        self.status.config(
            text="Colab opened in your browser -- use File > Upload notebook and pick "
                 f"{self.NOTEBOOK} from the path above.")

    def _reveal(self):
        nb = self.notebook_path()
        if not os.path.isfile(nb):
            messagebox.showerror("Notebook missing", f"{nb}\n\nnot found.")
            return
        try:
            subprocess.Popen(["explorer", "/select,", os.path.normpath(nb)])
        except Exception as exc:  # noqa: BLE001
            messagebox.showinfo("Notebook location", nb)


class NGSolveSimulationsFrame(ttk.Frame):
    def __init__(self, master, runner):
        super().__init__(master)
        nb = ttk.Notebook(self)
        nb.pack(fill="both", expand=True, padx=6, pady=6)

        nb.add(StagesTab(nb, runner, "simulation_ngsolve.py", CPU_STAGES), text="CPU Stages")
        nb.add(StagesTab(nb, runner, "simulation_ngsolve_cuda.py", GPU_STAGES), text="GPU Stages")
        nb.add(LitzSweepTab(nb, runner), text="AC Sweep (Litz, CPU)")
        nb.add(RatioSweepTab(nb, runner, "simulation_ngsolve_litz_ratio", "run_ratio_sweep"),
               text="R/L Ratio (CPU)")
        nb.add(RatioSweepTab(
            nb, runner, "simulation_ngsolve_litz_ratio_cuda", "run_ratio_sweep_gpu",
            warning=("Known issue (see this project's own dev history): the AC (f>0) GPU "
                     "solve currently fails to converge/factor (ILU+GMRES never got a "
                     "working preconditioner). Only the DC (f=0) baseline is confirmed "
                     "working -- expect a real sweep to error out partway through."),
        ), text="R/L Ratio (GPU)")
        nb.add(ColabTab(nb), text="Run on Colab")


class FemmElectrostaticFrame(ttk.Frame):
    """femm/sim_electrostatic.py -- the FEMM 2D electrostatic solve, cut
    from transformer_model.step with materials from config.py.

    Its default voltage source is the HF Model screen's own export: that
    screen writes every ring's ACTUAL voltage at one user-chosen instant
    (its "Export time t (s)" field) to hf_voltages.json on every Run &
    Plot -- a real, self-consistent snapshot of the transformer, not each
    ring's own independent peak -- and this passes --from-hf so every ring
    is driven at its own snapshot voltage rather than one lumped value per
    winding.

    Runs as a subprocess through the shared console, like the other heavy
    jobs here. Note it deliberately BLOCKS at the end: pyfemm starts FEMM
    as a child of that process, so FEMM would vanish the moment the script
    returned -- the script waits on a prompt to hold the window open, and
    Send Enter in the console below is what finally closes it.

    Subclasses (FemmCurrentFlowFrame) reuse the whole voltage form and swap
    the script, the texts and their own extra inputs through the class
    attributes and the _build_extra() / _extra_args() hooks below."""

    SCRIPT = "sim_electrostatic.py"
    INTRO = ("FEMM 2D electrostatic field. Geometry is cut from the 3D STEP at "
             "z = -col_depth/2 + 2 and every material comes from config.py's "
             "MATERIALS, so the insulators are modelled with their real permittivity.")
    PLOT_TEXT = "Show the |E| density plot in FEMM and keep it open"
    RUN_TEXT = "Run FEMM electrostatic solve"
    OUT_LABEL = "Save .fee/.res to"

    def __init__(self, master, runner):
        super().__init__(master)
        self.runner = runner

        ttk.Label(self, justify="left", wraplength=620, text=self.INTRO
                  ).pack(anchor="w", padx=10, pady=(10, 6))

        src = ttk.LabelFrame(self, text="Ring voltages")
        src.pack(fill="x", padx=10, pady=4)
        self.mode = tk.StringVar(value="hf")
        ttk.Radiobutton(src, text="Per-ring, from the HF Model screen's voltage snapshot",
                        variable=self.mode, value="hf",
                        command=self._sync).pack(anchor="w", padx=6, pady=(4, 0))
        self.hf_status = ttk.Label(src, justify="left", wraplength=600, foreground="#444")
        self.hf_status.pack(anchor="w", padx=26)
        ttk.Button(src, text="Refresh", command=self._refresh_hf).pack(anchor="w", padx=26, pady=(2, 4))

        # Common-mode offset per winding, added ON TOP of the snapshot's own
        # per-ring voltages -- turn-to-turn differences within a winding are
        # untouched, only each winding's level relative to the other (and to
        # the core) moves. Only meaningful for the per-ring source, so it
        # follows the mode like the uniform fields do.
        shift = ttk.Frame(src)
        shift.pack(anchor="w", padx=26, pady=(0, 6))
        self.shift_p = tk.DoubleVar(value=0.0)
        self.shift_s = tk.DoubleVar(value=0.0)
        ttk.Label(shift, text="shift primary (V)", width=17).grid(row=0, column=0, sticky="w")
        self.shift_p_entry = ttk.Entry(shift, textvariable=self.shift_p, width=10)
        self.shift_p_entry.grid(row=0, column=1, padx=4, pady=1)
        ttk.Label(shift, text="shift secondary (V)", width=17).grid(row=1, column=0, sticky="w")
        self.shift_s_entry = ttk.Entry(shift, textvariable=self.shift_s, width=10)
        self.shift_s_entry.grid(row=1, column=1, padx=4, pady=1)
        ttk.Label(shift, justify="left", wraplength=420, foreground="#666", text=(
            "Added to every ring of that winding on top of the snapshot. Leaves "
            "turn-to-turn stress within a winding unchanged; moves winding-to-winding "
            "and winding-to-core stress."
        )).grid(row=2, column=0, columnspan=2, sticky="w", pady=(2, 0))

        ttk.Radiobutton(src, text="Uniform: one voltage for the whole primary, one for the secondary",
                        variable=self.mode, value="uniform",
                        command=self._sync).pack(anchor="w", padx=6)
        form = ttk.Frame(src)
        form.pack(anchor="w", padx=26, pady=(2, 8))
        self.vp = tk.DoubleVar(value=1000.0)
        self.vs = tk.DoubleVar(value=0.0)
        ttk.Label(form, text="primary (V)", width=12).grid(row=0, column=0, sticky="w")
        self.vp_entry = ttk.Entry(form, textvariable=self.vp, width=10)
        self.vp_entry.grid(row=0, column=1, padx=4)
        ttk.Label(form, text="secondary (V)", width=12).grid(row=1, column=0, sticky="w")
        self.vs_entry = ttk.Entry(form, textvariable=self.vs, width=10)
        self.vs_entry.grid(row=1, column=1, padx=4)
        ttk.Button(form, text="From config", command=self._voltages_from_config).grid(
            row=0, column=2, rowspan=2, padx=(10, 4))
        ttk.Label(form, foreground="#666", justify="left", wraplength=330, text=(
            "operating point of the config: the amplitude of each winding's square "
            "voltage (fundamental row)")).grid(row=0, column=3, rowspan=2, sticky="w")
        op = operating_point.read(reload=False)
        if operating_point.has_voltages(op):
            self.vp.set(operating_point.square_voltage(op, "primary"))
            self.vs.set(operating_point.square_voltage(op, "secondary"))

        # Linear: each winding's voltage has TWO components -- an offset,
        # constant on every ring, and an applied voltage distributed evenly
        # over the turns (V/N per turn) from the chosen end ring:
        #   V(ring k-th from start) = offset + applied * k / N
        ttk.Radiobutton(src, text="Linear: offset (same on every ring) + applied voltage "
                                  "distributed evenly over the turns",
                        variable=self.mode, value="linear",
                        command=self._sync).pack(anchor="w", padx=6)
        lin = ttk.Frame(src)
        lin.pack(anchor="w", padx=26, pady=(2, 8))
        n_p = int(getattr(config, "primary_n_turns_total", 0))
        n_s = int(getattr(config, "secondary_n_turns_total", 0))
        self.start_choices = {
            "primary": {"first ring (ringp1)": "first", f"last ring (ringp{n_p})": "last"},
            "secondary": {"first ring (rings1)": "first", f"last ring (rings{n_s})": "last"}}
        for c, text in enumerate(("", "offset (V)", "applied voltage (V)", "starts from")):
            ttk.Label(lin, text=text).grid(row=0, column=c, sticky="w", padx=4)
        self.lin = {}
        self.lin_widgets = []
        for r, (kind, applied) in enumerate((("primary", 1000.0), ("secondary", 0.0)), start=1):
            v = {"offset": tk.DoubleVar(value=0.0), "applied": tk.DoubleVar(value=applied),
                 "start": tk.StringVar(value=next(iter(self.start_choices[kind])))}
            ttk.Label(lin, text=kind, width=10).grid(row=r, column=0, sticky="w", padx=4)
            e1 = ttk.Entry(lin, textvariable=v["offset"], width=10)
            e1.grid(row=r, column=1, padx=4, pady=1, sticky="w")
            e2 = ttk.Entry(lin, textvariable=v["applied"], width=10)
            e2.grid(row=r, column=2, padx=4, pady=1, sticky="w")
            box = ttk.Combobox(lin, textvariable=v["start"], width=20, state="readonly",
                               values=list(self.start_choices[kind]))
            box.grid(row=r, column=3, padx=4, pady=1, sticky="w")
            self.lin[kind] = v
            self.lin_widgets += [(e1, "normal"), (e2, "normal"), (box, "readonly")]
        ttk.Label(lin, justify="left", wraplength=520, foreground="#666", text=(
            "V(ring) = offset + applied x k/N, k = 1 for the start ring ... N for the ring at "
            "the other end: the start ring sits at offset + applied/N, the far end at "
            "offset + applied. The offset is NOT divided."
        )).grid(row=3, column=0, columnspan=4, sticky="w", padx=4, pady=(2, 0))

        opts = ttk.LabelFrame(self, text="Options")
        opts.pack(fill="x", padx=10, pady=4)
        self.vcore = tk.DoubleVar(value=0.0)
        row = ttk.Frame(opts)
        row.pack(anchor="w", padx=6, pady=4)
        ttk.Label(row, text="core voltage (V)", width=16).grid(row=0, column=0, sticky="w")
        ttk.Entry(row, textvariable=self.vcore, width=10).grid(row=0, column=1, padx=4)
        self.show_plot = tk.BooleanVar(value=True)
        ttk.Checkbutton(opts, text=self.PLOT_TEXT,
                        variable=self.show_plot).pack(anchor="w", padx=6, pady=(0, 6))
        self.opts = opts
        self._build_extra()

        ttk.Button(self, text=self.RUN_TEXT, command=self._run).pack(anchor="w", padx=10, pady=8)
        self.out_dir = OutputDirRow(self, pp.femm_dir, label=self.OUT_LABEL)
        self.out_dir.pack(fill="x", padx=10, pady=(0, 8))

        ttk.Label(self, justify="left", wraplength=620, foreground="#666", text=(
            "While FEMM is open the script waits -- pyfemm runs FEMM as its child, so "
            "the window would close with it otherwise. Press Send Enter in the console "
            "below when you're done looking at the plot."
        )).pack(anchor="w", padx=10)

        self._refresh_hf()
        self._sync()

    def _voltages_from_config(self):
        """Uniform winding voltages = the amplitudes of the config's square
        voltages (fundamental row of the operating point)."""
        op = operating_point.read()
        if not operating_point.has_voltages(op):
            messagebox.showinfo("Operating point", "No voltage in the config: set it in the Config "
                                                   "Editor, section OPERATING POINT (fundamental row).")
            return
        self.vp.set(operating_point.square_voltage(op, "primary"))
        self.vs.set(operating_point.square_voltage(op, "secondary"))
        self.mode.set("uniform")
        self._sync()

    def _sync(self):
        mode = self.mode.get()
        # Each mode's own fields are live, the others greyed out.
        state = "normal" if mode == "uniform" else "disabled"
        self.vp_entry.configure(state=state)
        self.vs_entry.configure(state=state)
        shift_state = "normal" if mode == "hf" else "disabled"
        self.shift_p_entry.configure(state=shift_state)
        self.shift_s_entry.configure(state=shift_state)
        for widget, on in self.lin_widgets:
            widget.configure(state=on if mode == "linear" else "disabled")

    def _refresh_hf(self):
        """Reports what the HF screen last exported, so it's obvious which
        excitation (and which instant) these voltages came from rather
        than having to trust that the right run happened."""
        path = hf_ui.HF_VOLTAGES_PATH
        if not os.path.exists(path):
            self.hf_status.config(
                text="No export yet -- run the HF Model screen's Time Waveforms tab first.")
            return
        try:
            with open(path) as f:
                payload = json.load(f)
            voltages = payload["voltages"]
            exc = payload.get("excitation", {})
            vals = list(voltages.values())
            self.hf_status.config(
                text=f"{len(voltages)} turns at t={payload.get('time_s', '?')} s, "
                     f"{min(vals):.0f} .. {max(vals):.0f} V   "
                     f"(A={exc.get('amplitude_V')} V, T={exc.get('period_s')} s, "
                     f"{_fmt_pair(exc.get('num_harmonics'))} harmonics, "
                     f"nodes={exc.get('nodes')})")
        except Exception as exc:  # noqa: BLE001
            self.hf_status.config(text=f"Could not read {os.path.basename(path)}: {exc}")

    def _build_extra(self):
        """Hook: subclasses add their own inputs here (below Options)."""

    def _extra_args(self):
        """Hook: extra command-line arguments; None aborts the run."""
        return []

    def _uses_winding_voltages(self):
        """Hook: False when no winding is driven, so the voltage source
        (snapshot or uniform fields) is not passed nor required."""
        return True

    def _run(self):
        try:
            extra = self._extra_args()
        except (tk.TclError, ValueError) as exc:
            messagebox.showerror("Invalid input", str(exc))
            return
        if extra is None:
            return
        cmd = [sys.executable, "-u", os.path.join("femm", self.SCRIPT),
               "--vcore", str(self.vcore.get())] + extra
        if not self._uses_winding_voltages():
            pass  # no winding is driven: neither the snapshot nor V fields matter
        elif self.mode.get() == "hf":
            if not os.path.exists(hf_ui.HF_VOLTAGES_PATH):
                messagebox.showinfo(
                    "No voltage snapshot",
                    "Run the HF Model screen's Time Waveforms tab first -- it exports the "
                    "per-turn voltage snapshot this mode uses.")
                return
            cmd.append("--from-hf")
            if self.shift_p.get():
                cmd += ["--shift-primary", str(self.shift_p.get())]
            if self.shift_s.get():
                cmd += ["--shift-secondary", str(self.shift_s.get())]
        elif self.mode.get() == "linear":
            # applied -> --vp/--vs (divided over the turns), offset -> --shift-*
            # (added to every ring as is).
            p, s = self.lin["primary"], self.lin["secondary"]
            cmd += ["--linear", "--vp", str(p["applied"].get()), "--vs", str(s["applied"].get()),
                    "--shift-primary", str(p["offset"].get()),
                    "--shift-secondary", str(s["offset"].get())]
            for kind in ("primary", "secondary"):
                start = self.start_choices[kind].get(self.lin[kind]["start"].get(), "first")
                cmd += [f"--start-{kind}", start]
        else:
            cmd += ["--vp", str(self.vp.get()), "--vs", str(self.vs.get())]
        if not self.show_plot.get():
            # Nothing to look at, so don't hold the console waiting.
            cmd += ["--no-plot", "--close"]
        self.runner.run(cmd, cwd=PROJECT_DIR, label=f"femm/{self.SCRIPT}",
                         env_extra=self.out_dir.env())


class FemmCurrentFlowFrame(FemmElectrostaticFrame):
    """femm/sim_current_flow.py -- FEMM 2D CURRENT FLOW solve with the very
    same geometry, materials and voltage sources as the Electrostatic tab
    (this class inherits that whole form), every region at conductivity
    sigma_other (0 by default) and the solve at `frequency` (0 Hz by
    default), plus optional shield layers per winding: a layer inside the
    primary-secondary insulation on that winding's face and one of the same
    thickness on the winding's other side (inner side of the primary, outer
    side of the secondary). The geometry itself is never changed."""

    def _freq_from_config(self):
        op = operating_point.read()
        if op["f"] <= 0:
            messagebox.showinfo("Operating point", "No frequency in the config: set it in the Config "
                                                   "Editor, section OPERATING POINT.")
            return
        self.freq.set(op["f"])

    def _config_rows(self, reload=True):
        """(label, row) of the operating point's rows that have a frequency."""
        op = operating_point.read(reload=reload)
        out = []
        for k, row in enumerate(op["rows"]):
            if row["f"] > 0:
                out.append((f"{row['f']:g} Hz" + (" (fundamental)" if k == 0 else ""), row))
        return out

    def _mag_from_config(self, label=None, quiet=False):
        """Magnetics currents (peak = sqrt(2) x rms) and frequency = one row of
        the config's operating point (the fundamental by default); the phases
        are left as they are."""
        rows = self._config_rows(reload=not quiet)
        if hasattr(self, "mag_row_box"):
            self.mag_row_box.configure(values=[lab for lab, _ in rows])
        row = dict(rows).get(label) if label else (rows[0][1] if rows else None)
        if row is None or not (row["I"]["primary"] or row["I"]["secondary"]):
            if not quiet:
                messagebox.showinfo("Operating point", "No current at that frequency in the config: set "
                                                       "it in the Config Editor, section OPERATING POINT.")
            return
        self.mag["ip"].set(round(operating_point.SQRT2 * row["I"]["primary"], 4))
        self.mag["is"].set(round(operating_point.SQRT2 * row["I"]["secondary"], 4))
        self.mag["freq"].set(row["f"])
        if hasattr(self, "mag_row_var"):
            self.mag_row_var.set(next(lab for lab, r in rows if r is row))

    SCRIPT = "sim_current_flow.py"
    INTRO = ("FEMM 2D current flow, same cut, materials and voltages as the Electrostatic "
             "tab. Every region has the conductivity below (0 = insulating), solved at the "
             "frequency below (0 Hz = DC). Optional shield layers: the geometry is kept as it "
             "is, each layer takes the given thickness, conductivity and permittivity.")
    PLOT_TEXT = "Show the density plot chosen below in FEMM and keep it open"
    RUN_TEXT = "Run FEMM current flow solve"
    OUT_LABEL = "Save .fec/.anc to"

    def _build_extra(self):
        row = ttk.Frame(self.opts)
        row.pack(anchor="w", padx=6, pady=(0, 6))
        self.freq = tk.DoubleVar(value=0.0)
        self.sigma_other = tk.DoubleVar(value=0.0)
        self.plot = tk.StringVar(value="|J| current density")
        ttk.Label(row, text="frequency (Hz)", width=24).grid(row=0, column=0, sticky="w")
        ttk.Entry(row, textvariable=self.freq, width=12).grid(row=0, column=1, padx=4, pady=1)
        ttk.Button(row, text="f from config", command=self._freq_from_config).grid(row=0, column=2, padx=4)
        op = operating_point.read(reload=False)
        if op["f"] > 0:
            self.freq.set(op["f"])
        ttk.Label(row, text="conductivity of all regions (S/m)", width=30).grid(row=1, column=0, sticky="w")
        ttk.Entry(row, textvariable=self.sigma_other, width=12).grid(row=1, column=1, padx=4, pady=1)
        ttk.Label(row, text="density plot", width=24).grid(row=2, column=0, sticky="w")
        ttk.Combobox(row, textvariable=self.plot, width=20, state="readonly",
                     values=list(self.PLOTS)).grid(row=2, column=1, padx=4, pady=1, sticky="w")

        # Cut plane: the usual front view, or a top view (plane y = const,
        # perpendicular to the column) of the same 3D model.
        self.view = tk.StringVar(value=next(iter(self.VIEWS)))
        self.cut_y = tk.StringVar(value="")
        self.depth = tk.StringVar(value="")
        ttk.Label(row, text="cut plane", width=24).grid(row=3, column=0, sticky="w")
        ttk.Combobox(row, textvariable=self.view, width=44, state="readonly",
                     values=list(self.VIEWS)).grid(row=3, column=1, columnspan=3, padx=4, pady=1,
                                                   sticky="w")
        ttk.Label(row, text="top view: cut at y (mm)", width=24).grid(row=4, column=0, sticky="w")
        ttk.Entry(row, textvariable=self.cut_y, width=12).grid(row=4, column=1, padx=4, pady=1,
                                                               sticky="w")
        ttk.Label(row, text="empty = middle of the windings, on a primary + secondary turn",
                  foreground="#666").grid(row=4, column=2, sticky="w")
        ttk.Label(row, text="depth (mm)", width=24).grid(row=5, column=0, sticky="w")
        ttk.Entry(row, textvariable=self.depth, width=12).grid(row=5, column=1, padx=4, pady=1,
                                                               sticky="w")
        ttk.Label(row, text="empty = col_depth (front) / 1 mm (top, per mm of height)",
                  foreground="#666").grid(row=5, column=2, sticky="w")
        # Top view: where a shield layer's voltage is imposed on its ring.
        self.contacts = tk.StringVar(value="1")
        self.contact_angle = tk.DoubleVar(value=90.0)
        ttk.Label(row, text="top view: shield V contacts", width=24).grid(row=6, column=0, sticky="w")
        ttk.Entry(row, textvariable=self.contacts, width=12).grid(row=6, column=1, padx=4, pady=1,
                                                                  sticky="w")
        ttk.Label(row, text="number of points, evenly spaced around the ring (0 = whole layer)",
                  foreground="#666").grid(row=6, column=2, sticky="w")
        ttk.Label(row, text="top view: first contact (deg)", width=24).grid(row=7, column=0, sticky="w")
        ttk.Entry(row, textvariable=self.contact_angle, width=12).grid(row=7, column=1, padx=4,
                                                                       pady=1, sticky="w")
        ttk.Label(row, text="angle at the column centre, from +x towards +z (90 = +z side)",
                  foreground="#666").grid(row=7, column=2, sticky="w")
        self.compare_contacts = tk.StringVar(value="")
        ttk.Label(row, text="top view: compare contacts", width=24).grid(row=8, column=0, sticky="w")
        ttk.Entry(row, textvariable=self.compare_contacts, width=12).grid(row=8, column=1, padx=4,
                                                                          pady=1, sticky="w")
        ttk.Label(row, text="e.g. 1,4: one solve per count, potential along each shield layer "
                            "overlaid in one graph (empty = single solve)",
                  foreground="#666").grid(row=8, column=2, sticky="w")
        self.shield_plots = tk.BooleanVar(value=True)
        ttk.Checkbutton(row, variable=self.shield_plots, text=(
            "top view: plot the voltage along each shield in FEMM's plotter, V = f(displacement "
            "from where it is applied)")).grid(row=9, column=0, columnspan=4, sticky="w", pady=(4, 0))
        ttk.Label(row, foreground="#666", text=(
            "Needs FEMM's window (not hidden) and the density plot option above. The losses and "
            "loss density of every shield layer are printed in the console.")
            ).grid(row=10, column=0, columnspan=4, sticky="w", padx=(20, 0))
        ttk.Label(self.opts, justify="left", wraplength=600, foreground="#b06000", text=(
            "At 0 Hz with every conductivity 0, nothing fixes the potential of the "
            "insulators or of a floating shield and FEMM answers \"Couldn't solve the "
            "problem\". If so, give a frequency > 0 or a small conductivity."
        )).pack(anchor="w", padx=6, pady=(0, 6))

        wb = ttk.LabelFrame(self, text="Windings not connected to a potential (floating)")
        wb.pack(fill="x", padx=10, pady=4)
        self.float_p = tk.BooleanVar(value=False)
        self.float_s = tk.BooleanVar(value=False)
        self.float_mode = tk.StringVar(value="each ring on its own")
        ttk.Checkbutton(wb, text="Primary rings (ringp) floating", variable=self.float_p
                        ).grid(row=0, column=0, sticky="w", padx=6, pady=(4, 0))
        ttk.Checkbutton(wb, text="Secondary rings (rings) floating", variable=self.float_s
                        ).grid(row=0, column=1, sticky="w", padx=6, pady=(4, 0))
        ttk.Label(wb, text="floating as").grid(row=1, column=0, sticky="e", padx=6, pady=2)
        ttk.Combobox(wb, textvariable=self.float_mode, width=26, state="readonly",
                     values=list(self.FLOAT_MODES)).grid(row=1, column=1, sticky="w", padx=6, pady=2)
        ttk.Label(wb, justify="left", wraplength=620, foreground="#666", text=(
            "A floating winding ignores the voltages above: its rings carry no imposed "
            "potential and zero net current, and the solve finds the potential they take. "
            "'each ring on its own' = every turn floats independently; 'whole winding as one' "
            "= all turns of that winding share one floating potential."
        )).grid(row=2, column=0, columnspan=2, sticky="w", padx=6, pady=(0, 4))

        box = ttk.LabelFrame(self, text="Shield layers (geometry unchanged)")
        box.pack(fill="x", padx=10, pady=4)
        ttk.Label(box, justify="left", wraplength=620, foreground="#666", text=(
            "Primary: one layer inside the primary-secondary insulation on the primary's "
            "face + one on the primary's inner side. Secondary: one layer inside the "
            "insulation on the secondary's face + one on the secondary's outer side. Each "
            "layer spans its own winding's height. Its distance to the winding's copper can "
            "be set below; empty = the winding's clearance to the insulation's face (gap "
            "layer on that face, inner/outer layer mirrored at the same distance)."
        )).grid(row=0, column=0, columnspan=8, sticky="w", padx=6, pady=(4, 2))
        self.shields = {}
        for k, (kind, label, other) in enumerate((("primary", "Primary shield", "inner"),
                                                  ("secondary", "Secondary shield", "outer"))):
            r = 1 + 3 * k
            v = {"on": tk.BooleanVar(value=False), "t": tk.DoubleVar(value=0.2),
                 "sigma": tk.DoubleVar(value=1e3), "eps": tk.DoubleVar(value=1.0),
                 # Voltage on each layer's top edge; text so it can be left
                 # empty (= floating layer).
                 "v_gap": tk.StringVar(value="0"), f"v_{other}": tk.StringVar(value="0"),
                 # Distance layer <-> winding copper; empty = default clearance.
                 "d_gap": tk.StringVar(value=""), f"d_{other}": tk.StringVar(value=""),
                 "other": other}
            ttk.Checkbutton(box, text=label, variable=v["on"]).grid(
                row=r, column=0, sticky="w", padx=6, pady=(4, 0))
            for c, (key, text) in enumerate((("t", "thickness (mm)"),
                                             ("sigma", "conductivity (S/m)"),
                                             ("eps", "eps_r"))):
                ttk.Label(box, text=text).grid(row=r, column=1 + 2 * c, sticky="e", padx=(8, 2))
                ttk.Entry(box, textvariable=v[key], width=10).grid(row=r, column=2 + 2 * c, padx=2)
            for c, (key, text) in enumerate((("v_gap", "V top, gap layer"),
                                             (f"v_{other}", f"V top, {other} layer"))):
                ttk.Label(box, text=text).grid(row=r + 1, column=1 + 2 * c, sticky="e", padx=(8, 2))
                ttk.Entry(box, textvariable=v[key], width=10).grid(row=r + 1, column=2 + 2 * c,
                                                                   padx=2, pady=(0, 2))
            for c, (key, text) in enumerate((("d_gap", "distance to winding, gap layer (mm)"),
                                             (f"d_{other}", f"distance to winding, {other} layer (mm)"))):
                ttk.Label(box, text=text).grid(row=r + 2, column=1 + 2 * c, sticky="e", padx=(8, 2))
                ttk.Entry(box, textvariable=v[key], width=10).grid(row=r + 2, column=2 + 2 * c,
                                                                   padx=2, pady=(0, 4))
            self.shields[kind] = v
        ttk.Label(box, justify="left", foreground="#666", text=(
            "V top = voltage imposed on the layer's top edge (top view: at the contact points "
            "set above, or the whole ring); leave empty for a floating layer. Distance: from the "
            "winding's copper; empty = default."
        )).grid(row=7, column=0, columnspan=8, sticky="w", padx=6, pady=(0, 4))

    PLOTS = {"|J| current density": "J", "|V| potential": "V", "|E| field": "E"}
    FLOAT_MODES = {"each ring on its own": "turn", "whole winding as one": "winding"}
    VIEWS = {"front view (plane z = const, as before)": "front",
             "top view (plane y = const, through the windings)": "top"}

    def _uses_winding_voltages(self):
        return not (self.float_p.get() and self.float_s.get())

    def _extra_args(self):
        args = ["--freq", str(self.freq.get()), "--sigma-other", str(self.sigma_other.get()),
                "--plot", self.PLOTS.get(self.plot.get(), "J")]
        if self.float_p.get():
            args.append("--float-primary")
        if self.float_s.get():
            args.append("--float-secondary")
        if self.float_p.get() or self.float_s.get():
            args += ["--float-mode", self.FLOAT_MODES.get(self.float_mode.get(), "turn")]
        view = self.VIEWS.get(self.view.get(), "front")
        if view == "top":
            args += ["--view", "top"]
            text = self.cut_y.get().strip()
            if text:
                try:
                    args += ["--cut-y", str(float(text))]
                except ValueError:
                    raise ValueError(f"cut y: '{text}' is not a number (leave it empty for "
                                     "the automatic position).") from None
            text = self.contacts.get().strip()
            try:
                contacts = int(text)
            except ValueError:
                contacts = -1
            if contacts < 0:
                raise ValueError(f"shield V contacts: '{text}' must be a whole number >= 0 "
                                 "(0 = whole layer).")
            args += ["--contacts", str(contacts), "--contact-angle", str(self.contact_angle.get())]
            if not self.shield_plots.get():
                args.append("--no-shield-plots")
            text = self.compare_contacts.get().strip()
            if text:
                try:
                    counts = [int(c) for c in text.replace(";", ",").split(",") if c.strip()]
                except ValueError:
                    counts = []
                if not counts or min(counts) < 0:
                    raise ValueError(f"compare contacts: '{text}' must be whole numbers >= 0 "
                                     "separated by commas, e.g. 1,4.")
                args += ["--compare-contacts", ",".join(map(str, counts))]
        text = self.depth.get().strip()
        if text:
            try:
                depth = float(text)
            except ValueError:
                depth = -1.0
            if depth <= 0:
                raise ValueError(f"depth: '{text}' must be a number > 0 (or empty).")
            args += ["--depth", str(depth)]
        for kind, v in self.shields.items():
            if not v["on"].get():
                continue
            t, sigma, eps = v["t"].get(), v["sigma"].get(), v["eps"].get()
            if t <= 0 or sigma < 0 or eps <= 0:
                raise ValueError(f"{kind} shield: thickness must be > 0, conductivity >= 0 "
                                 "and eps_r > 0.")
            args += [f"--shield-{kind}", str(t), str(sigma), str(eps)]
            for where in ("gap", v["other"]):
                text = v[f"v_{where}"].get().strip()
                if not text:
                    continue  # floating layer
                try:
                    volts = float(text)
                except ValueError:
                    raise ValueError(f"{kind} shield, {where} layer: '{text}' is not a voltage "
                                     "(leave it empty for a floating layer).") from None
                args += [f"--v-{kind}-{where}", str(volts)]
            args += self._distance_args(kind, v)
        return args

    @staticmethod
    def _distance_args(kind, v):
        """--d-<kind>-<where> for every distance field filled in (empty =
        default clearance) -- shared by the current-flow and magnetic runs."""
        args = []
        for where in ("gap", v["other"]):
            text = v[f"d_{where}"].get().strip()
            if not text:
                continue  # default clearance
            try:
                dist = float(text)
            except ValueError:
                dist = -1.0
            if dist < 0:
                raise ValueError(f"{kind} shield, {where} layer: distance '{text}' must be a "
                                 "number >= 0 mm (leave it empty for the default).")
            args += [f"--d-{kind}-{where}", str(dist)]
        return args

    # ------------------------------------------------------------------
    # Magnetic solve (front view) with the SAME shield layers
    # ------------------------------------------------------------------
    def __init__(self, master, runner):
        super().__init__(master, runner)
        n1 = int(getattr(config, "primary_n_turns_total", 1)) or 1
        n2 = int(getattr(config, "secondary_n_turns_total", 1)) or 1
        mag = ttk.LabelFrame(self, text="Magnetic simulation (front view) with the shield layers above")
        mag.pack(fill="x", padx=10, pady=(10, 4))
        ttk.Label(mag, justify="left", wraplength=640, foreground="#666", text=(
            "FEMM time-harmonic magnetics on the front-view cut, with exactly the shield layers "
            "set above (on/off, thickness, conductivity, distances to the winding); their "
            "permeability is set here. Primary and secondary are driven with the currents below "
            "(peak amplitude, phase). Shield faces are open foils (zero net current each), so "
            "only eddy currents flow in them. The voltages, eps_r, conductivity of all regions "
            "and cut-plane settings above do not apply to this solve."
        )).grid(row=0, column=0, columnspan=6, sticky="w", padx=6, pady=(4, 4))
        self.mag = {
            "ip": tk.DoubleVar(value=1.0), "ip_phase": tk.DoubleVar(value=0.0),
            "is": tk.DoubleVar(value=round(n1 / n2, 6)), "is_phase": tk.DoubleVar(value=180.0),
            "freq": tk.DoubleVar(value=100e3),
            "mu_primary": tk.DoubleVar(value=1.0), "mu_secondary": tk.DoubleVar(value=1.0),
            "core_losses": tk.BooleanVar(value=False), "compare": tk.BooleanVar(value=True),
            "plot": tk.StringVar(value="|B| flux density"),
            "ring_circuits": tk.BooleanVar(value=False),
            "axi": tk.BooleanVar(value=True),
            "outer_bc": tk.StringVar(value=next(iter(self.OUTER_BCS))),
            "shield_mode": tk.StringVar(value=next(iter(self.SHIELD_MODES))),
        }
        grid = (
            (1, "primary current, peak (A)", "ip", "phase (deg)", "ip_phase"),
            (2, "secondary current, peak (A)", "is", "phase (deg)", "is_phase"),
            (3, "frequency (Hz)", "freq", None, None),
            (4, "mu_r, primary shield", "mu_primary", "mu_r, secondary shield", "mu_secondary"),
        )
        for row, l1, k1, l2, k2 in grid:
            ttk.Label(mag, text=l1, width=26).grid(row=row, column=0, sticky="w", padx=6)
            ttk.Entry(mag, textvariable=self.mag[k1], width=12).grid(row=row, column=1, padx=4, pady=1)
            if l2:
                ttk.Label(mag, text=l2).grid(row=row, column=2, sticky="e", padx=(10, 2))
                ttk.Entry(mag, textvariable=self.mag[k2], width=10).grid(row=row, column=3, padx=4)
        ttk.Label(mag, foreground="#666", text=(
            f"default secondary = ampere-turn balance: N1/N2 = {n1}/{n2} at 180 deg")
        ).grid(row=2, column=4, columnspan=2, sticky="w", padx=6)
        cfg_row = ttk.Frame(mag)
        cfg_row.grid(row=3, column=2, columnspan=4, sticky="w", padx=(10, 0))
        ttk.Label(cfg_row, text="currents + frequency from config, at").pack(side="left")
        self.mag_row_var = tk.StringVar()
        self.mag_row_box = ttk.Combobox(cfg_row, textvariable=self.mag_row_var, width=22, state="readonly",
                                        postcommand=lambda: self.mag_row_box.configure(
                                            values=[lab for lab, _ in self._config_rows()]))
        self.mag_row_box.pack(side="left", padx=2)
        ttk.Button(cfg_row, text="Apply",
                   command=lambda: self._mag_from_config(self.mag_row_var.get() or None)).pack(side="left", padx=2)
        if operating_point.has_currents(operating_point.read(reload=False)):
            self._mag_from_config(quiet=True)
        ttk.Checkbutton(mag, text="core losses (config sigma_ac)", variable=self.mag["core_losses"]
                        ).grid(row=5, column=0, columnspan=2, sticky="w", padx=6, pady=(4, 0))
        ttk.Checkbutton(mag, text="also solve WITHOUT the shields and show the difference",
                        variable=self.mag["compare"]).grid(row=5, column=2, columnspan=4, sticky="w",
                                                           pady=(4, 0))
        ttk.Label(mag, text="density plot", width=26).grid(row=6, column=0, sticky="w", padx=6)
        ttk.Combobox(mag, textvariable=self.mag["plot"], width=20, state="readonly",
                     values=list(self.MAG_PLOTS)).grid(row=6, column=1, columnspan=2, sticky="w",
                                                       padx=4, pady=2)
        ttk.Checkbutton(mag, text="one circuit per ring (ringp1.., rings1..: each turn's V and flux)",
                        variable=self.mag["ring_circuits"]).grid(row=7, column=0, columnspan=3,
                                                                 sticky="w", padx=6, pady=(4, 0))
        ttk.Checkbutton(mag, text="axisymmetric about the column axis",
                        variable=self.mag["axi"]).grid(row=7, column=3, columnspan=3, sticky="w",
                                                       pady=(4, 0))
        ttk.Label(mag, text="axi: outer side of domain", width=26).grid(row=12, column=0, sticky="w",
                                                                         padx=6)
        ttk.Combobox(mag, textvariable=self.mag["outer_bc"], width=44, state="readonly",
                     values=list(self.OUTER_BCS)).grid(row=12, column=1, columnspan=4, sticky="w",
                                                       padx=4, pady=2)
        ttk.Label(mag, justify="left", wraplength=640, foreground="#666", text=(
            "Axisymmetric = column only, domain limited in height to the column; its top and "
            "bottom ends are ideal iron (Neumann: the flux leaves the column at right angles)."
        )).grid(row=13, column=0, columnspan=6, sticky="w", padx=6, pady=(0, 4))
        ttk.Label(mag, text="shield layers", width=26).grid(row=8, column=0, sticky="w", padx=6)
        ttk.Combobox(mag, textvariable=self.mag["shield_mode"], width=44, state="readonly",
                     values=list(self.SHIELD_MODES)).grid(row=8, column=1, columnspan=4, sticky="w",
                                                          padx=4, pady=2)
        ttk.Label(mag, justify="left", wraplength=640, foreground="#666", text=(
            "Each shield layer is ONE circuit holding both its faces (left and right of the "
            "column = the same foil), 0 A. Open: series circuit, faces +1/-1 turn -> no net "
            "current in either face, FEMM gives the voltage across the slit. Short-circuited: "
            "parallel circuit -> same voltage gradient on both faces (no EMF round the loop) and "
            "opposite currents, i.e. a closed loop carrying the induced loop current."
        )).grid(row=9, column=0, columnspan=6, sticky="w", padx=6, pady=(0, 4))
        ttk.Button(mag, text="Run FEMM magnetic solve", command=self._run_magnetic
                   ).grid(row=14, column=0, columnspan=2, sticky="w", padx=6, pady=(4, 8))
        self.mag_out_dir = OutputDirRow(mag, pp.femm_dir, label="Save .fem/.ans to")
        self.mag_out_dir.grid(row=15, column=0, columnspan=6, sticky="we", padx=6, pady=(0, 6))

    MAG_PLOTS = {"|B| flux density": "B", "|J| current density": "J"}
    OUTER_BCS = {"A = 0 (no outer iron, flux returns through the air)": "dirichlet",
                 "ideal iron (Neumann, ideal outer column)": "neumann"}
    SHIELD_MODES = {"open (slit foil, no loop current)": "open",
                    "short-circuited (closed loop, loop current flows)": "shorted"}

    def _magnetic_args(self):
        m = self.mag
        freq = m["freq"].get()
        if freq < 0:
            raise ValueError("frequency must be >= 0 Hz.")
        args = ["--ip", str(m["ip"].get()), "--ip-phase", str(m["ip_phase"].get()),
                "--is", str(m["is"].get()), "--is-phase", str(m["is_phase"].get()),
                "--freq", str(freq), "--plot", self.MAG_PLOTS.get(m["plot"].get(), "B")]
        any_shield = False
        for kind, v in self.shields.items():
            if not v["on"].get():
                continue
            t, sigma, mu = v["t"].get(), v["sigma"].get(), m[f"mu_{kind}"].get()
            if t <= 0 or sigma < 0 or mu <= 0:
                raise ValueError(f"{kind} shield: thickness must be > 0, conductivity >= 0 "
                                 "and mu_r > 0.")
            args += [f"--shield-{kind}", str(t), str(sigma), str(mu)]
            args += self._distance_args(kind, v)
            any_shield = True
        if m["core_losses"].get():
            args.append("--core-losses")
        if m["ring_circuits"].get():
            args.append("--ring-circuits")
        if m["axi"].get():
            args += ["--axi", "--outer-bc", self.OUTER_BCS.get(m["outer_bc"].get(), "dirichlet")]
        args += ["--shield-mode", self.SHIELD_MODES.get(m["shield_mode"].get(), "open")]
        if m["compare"].get() and any_shield:
            args.append("--compare")
        if not self.show_plot.get():
            args += ["--no-plot", "--close"]
        return args

    def _run_magnetic(self):
        try:
            args = self._magnetic_args()
        except (tk.TclError, ValueError) as exc:
            messagebox.showerror("Invalid input", str(exc))
            return
        cmd = [sys.executable, "-u", os.path.join("femm", "sim_magnetic_shield.py")] + args
        self.runner.run(cmd, cwd=PROJECT_DIR, label="femm/sim_magnetic_shield.py",
                        env_extra=self.mag_out_dir.env())


class FemmLitzRatioFrame(ttk.Frame):
    """femm/sim_litz_ratio.py -- FEMM 2D MAGNETIC AC/DC resistance and
    inductance ratio sweep for the WHOLE primary and secondary winding
    (every turn, each winding injected SEPARATELY: 1 A in one, 0 A in
    the other, two solves per frequency), cut from the same 3D
    STEP model the Electrostatic tab uses, with Litz-wire windings and a
    laminated core (FEMM in-plane lamination from config.py; lossless unless
    "Include core losses"). Combined injection (default, load condition) gives
    R_ratio only; separate injection gives complex R and L per winding.

    Runs as a subprocess through the shared console, like the other heavy
    jobs here -- a full sweep (config.sim_frequencies, 19 points by
    default) takes several minutes. The script pauses once, after the
    geometry is built and before the sweep starts, for a confirmation
    gate: press Send Enter in the console below to let it proceed, or
    stop the process there to abort before any solving happens."""

    def __init__(self, master, runner):
        super().__init__(master)
        self.runner = runner

        ttk.Label(self, justify="left", wraplength=620, text=(
            "FEMM 2D magnetic AC/DC ratio sweep for the WHOLE primary and secondary "
            "winding, one aggregate value per winding (broadcast across that "
            "winding's rows), laminated core from config."
        )).pack(anchor="w", padx=10, pady=(10, 6))

        opts = ttk.LabelFrame(self, text="Options")
        opts.pack(fill="x", padx=10, pady=4)
        self.hidden = tk.BooleanVar(value=False)
        ttk.Checkbutton(opts, text="Run FEMM hidden (minimised) instead of visible",
                        variable=self.hidden).pack(anchor="w", padx=6, pady=(6, 2))
        self.injection = tk.StringVar(value="combined")
        ttk.Radiobutton(opts, variable=self.injection, value="combined", text=(
            "Combined injection (load condition: secondary reversed, ampere-turn "
            "balance) -> R_ratio only, litz loss as series R")).pack(anchor="w", padx=6)
        ttk.Radiobutton(opts, variable=self.injection, value="separate", text=(
            "Separate injection (each winding alone) -> complex R_ratio and L_ratio "
            "per winding")).pack(anchor="w", padx=6)
        self.core_losses = tk.BooleanVar(value=False)
        ttk.Checkbutton(opts, variable=self.core_losses, text=(
            "Include core losses (laminations get config's sigma_ac). Leave OFF when "
            "using the HF Model's analytic core-loss option.")).pack(anchor="w", padx=6, pady=(2, 6))

        ttk.Button(self, text="Run litz ratio sweep", command=self._run).pack(anchor="w", padx=10, pady=8)
        self.out_dir = OutputDirRow(self, pp.femm_matrix_dir)
        self.out_dir.pack(fill="x", padx=10, pady=(0, 8))

        ttk.Label(self, justify="left", wraplength=620, foreground="#666", text=(
            "After the geometry is built, the script pauses for confirmation before "
            "solving -- press Send Enter in the console below to proceed. A full "
            "sweep takes several minutes. Combined: one solve per frequency, writes "
            "R_ratio_femm.mat -- in the HF Model load it as R_ratio, leave L_ratio blank "
            "and use the analytic core-loss option. Separate: two solves per frequency, "
            "writes R_ratio_femm.mat and L_ratio_femm.mat (load both)."
        )).pack(anchor="w", padx=10)

    def _run(self):
        cmd = [sys.executable, "-u", os.path.join("femm", "sim_litz_ratio.py")]
        if self.hidden.get():
            cmd.append("--hidden")
        cmd += ["--injection", self.injection.get()]
        if self.core_losses.get():
            cmd.append("--core-losses")
        self.runner.run(cmd, cwd=PROJECT_DIR, label="femm/sim_litz_ratio.py",
                         env_extra=self.out_dir.env())


class FemmInductanceFrame(ttk.Frame):
    """femm/sim_inductance.py -- FEMM 2D MAGNETIC self/mutual inductance
    matrix, the FEMM counterpart of simulation_ngsolve.run_inductance():
    every ring gets its own series circuit, each is driven alone at 1 A,
    and L[i][j] is read as ring i's flux linkage during ring j's solve,
    giving the full (N,N) matrix in induc.mat's own file layout.

    One FEMM solve per ring, so cost scales with turn count -- use the
    test-rings box to smoke-test a few rings first. That writes
    induc_femm_test.mat instead of induc_femm.mat, so a partial run can
    never overwrite the real full-winding matrix."""

    def __init__(self, master, runner):
        super().__init__(master)
        self.runner = runner

        ttk.Label(self, justify="left", wraplength=620, text=(
            "FEMM 2D magnetic self/mutual inductance matrix, cut from the same 3D "
            "STEP model the Electrostatic tab uses. Each ring is energised alone at "
            "1 A and every ring's flux linkage is read from FEMM's circuit "
            "properties, so one solve fills a whole column of L -- the same "
            "one-excitation-per-ring scheme the NGSolve inductance stage uses."
        )).pack(anchor="w", padx=10, pady=(10, 6))

        opts = ttk.LabelFrame(self, text="Options")
        opts.pack(fill="x", padx=10, pady=4)
        self.hidden = tk.BooleanVar(value=False)
        ttk.Checkbutton(opts, text="Run FEMM hidden (minimised) instead of visible",
                        variable=self.hidden).pack(anchor="w", padx=6, pady=(6, 0))
        self.core_fill = tk.BooleanVar(value=False)
        ttk.Checkbutton(
            opts, variable=self.core_fill,
            text="Dilute core mu_r by the lamination stacking factor "
                 "(NOT what the NGSolve stage does -- see the script's docstring)",
        ).pack(anchor="w", padx=6, pady=(0, 4))

        row = ttk.Frame(opts)
        row.pack(fill="x", padx=6, pady=(0, 6))
        ttk.Label(row, text="Test rings (blank = all)", width=22).pack(side="left")
        self.test_rings = tk.StringVar(value="")
        ttk.Entry(row, textvariable=self.test_rings).pack(side="left", fill="x", expand=True, padx=4)
        ttk.Label(opts, justify="left", wraplength=600, foreground="#666", text=(
            "Space- or comma-separated ring names, e.g. 'ringp1 ringp2 rings1'. "
            "Any subset writes induc_femm_test.mat, never induc_femm.mat."
        )).pack(anchor="w", padx=6, pady=(0, 6))

        ttk.Button(self, text="Run inductance matrix", command=self._run).pack(anchor="w", padx=10, pady=8)
        self.out_dir = OutputDirRow(self, pp.femm_matrix_dir)
        self.out_dir.pack(fill="x", padx=10, pady=(0, 8))

        ttk.Label(self, justify="left", wraplength=620, foreground="#666", text=(
            "After the geometry is built the script pauses for confirmation before "
            "solving -- press Send Enter in the console below to proceed. A full run "
            "is one FEMM solve per ring, so it takes a while on a full winding. "
            "Values are 2D planar over config.col_depth, so their absolute scale is "
            "NOT comparable with the 3D NGSolve stage's."
        )).pack(anchor="w", padx=10)

    def _run(self):
        cmd = [sys.executable, "-u", os.path.join("femm", "sim_inductance.py")]
        if self.hidden.get():
            cmd.append("--hidden")
        if self.core_fill.get():
            cmd.append("--core-fill-factor")
        rings = [r for r in self.test_rings.get().replace(",", " ").split() if r]
        if rings:
            cmd += ["--test-rings"] + rings
        self.runner.run(cmd, cwd=PROJECT_DIR, label="femm/sim_inductance.py",
                         env_extra=self.out_dir.env())


class FemmRLComplexFrame(ttk.Frame):
    """femm/sim_rl_complex.py -- per-ring R_ratio and COMPLEX L_ratio from
    FEMM 2D, at every chosen frequency, in the same file layout as the
    existing R_ratio / L_ratio files (R_ratio_femm_rings.mat,
    L_ratio_femm_rings.mat) for the HF Model's ratio pickers. One solve per
    ring per frequency (plus DC), so the cost is (F + 1) x N solves."""

    def __init__(self, master, runner):
        super().__init__(master)
        self.runner = runner

        ttk.Label(self, justify="left", wraplength=620, text=(
            "Per-ring AC/DC ratios from FEMM 2D: every ring is driven alone at 1 A, at DC "
            "and at each frequency, and every ring's voltage and flux linkage are read "
            "(L = flux/I, complex; R = Re(V - jwL)/I). R_ratio = R(f)/R(DC) per ring "
            "(diagonal) and complex L_ratio = L(f)/L(DC) element by element -- its "
            "imaginary part carries the litz proximity loss (and the core loss, if "
            "enabled). Saved like R_ratio/L_ratio, to load in the HF Model."
        )).pack(anchor="w", padx=10, pady=(10, 6))

        opts = ttk.LabelFrame(self, text="Options")
        opts.pack(fill="x", padx=10, pady=4)
        self.hidden = tk.BooleanVar(value=True)
        ttk.Checkbutton(opts, text="Run FEMM hidden (minimised) instead of visible",
                        variable=self.hidden).pack(anchor="w", padx=6, pady=(6, 0))
        self.core_losses = tk.BooleanVar(value=False)
        ttk.Checkbutton(opts, variable=self.core_losses, text=(
            "Include core losses (laminations get config's sigma_ac; the loss "
            "appears in Im L). Off = lossless core.")).pack(anchor="w", padx=6, pady=(0, 4))

        row = ttk.Frame(opts)
        row.pack(fill="x", padx=6, pady=(0, 4))
        ttk.Label(row, text="Frequencies (Hz)", width=22).pack(side="left")
        self.freqs = tk.StringVar(value=" ".join(f"{f:g}" for f in config.sim_frequencies))
        ttk.Entry(row, textvariable=self.freqs).pack(side="left", fill="x", expand=True, padx=4)
        row2 = ttk.Frame(opts)
        row2.pack(fill="x", padx=6, pady=(0, 4))
        ttk.Label(row2, text="Test rings (blank = all)", width=22).pack(side="left")
        self.test_rings = tk.StringVar(value="")
        ttk.Entry(row2, textvariable=self.test_rings).pack(side="left", fill="x", expand=True, padx=4)
        self.estimate = ttk.Label(opts, foreground="#666", justify="left", wraplength=600)
        self.estimate.pack(anchor="w", padx=6, pady=(0, 6))
        for var in (self.freqs, self.test_rings):
            var.trace_add("write", lambda *_a: self._update_estimate())
        self._update_estimate()

        ttk.Button(self, text="Run per-ring R_ratio / complex L_ratio", command=self._run).pack(anchor="w", padx=10, pady=8)
        self.out_dir = OutputDirRow(self, pp.femm_matrix_dir)
        self.out_dir.pack(fill="x", padx=10, pady=(0, 8))
        ttk.Label(self, justify="left", wraplength=620, foreground="#666", text=(
            "The script pauses for confirmation after building the geometry -- press "
            "Send Enter in the console. Both files are rewritten after every frequency, "
            "so an interrupted run keeps what it finished. Test rings write *_test.mat "
            "files (too small for the full HF model). The geometry is a 2D planar cut; "
            "as RATIOS, the results scale the 3D DC matrices loaded in the HF Model."
        )).pack(anchor="w", padx=10)

    def _parse(self):
        freqs = [float(f) for f in self.freqs.get().replace(",", " ").split() if f]
        rings = [r for r in self.test_rings.get().replace(",", " ").split() if r]
        return freqs, rings

    def _update_estimate(self):
        try:
            freqs, rings = self._parse()
        except ValueError:
            self.estimate.config(text="Frequencies must be numbers (Hz).")
            return
        n = len(rings) or (config.primary_turns_per_layer * config.primary_n_layers
                           + config.secondary_turns_per_layer * config.secondary_n_layers)
        solves = (len([f for f in freqs if f > 0]) + 1) * n
        self.estimate.config(text=(
            f"{len(freqs)} frequencies + DC, {n} rings -> {solves} FEMM solves "
            f"(~{solves * 40 / 3600:.1f} h at ~40 s per full-winding AC solve)."))

    def _run(self):
        try:
            freqs, rings = self._parse()
        except ValueError:
            messagebox.showerror("Frequencies", "Frequencies must be numbers in Hz.")
            return
        cmd = [sys.executable, "-u", os.path.join("femm", "sim_rl_complex.py")]
        if self.hidden.get():
            cmd.append("--hidden")
        if self.core_losses.get():
            cmd.append("--core-losses")
        if freqs:
            cmd += ["--freqs"] + [f"{f:g}" for f in freqs]
        if rings:
            cmd += ["--test-rings"] + rings
        self.runner.run(cmd, cwd=PROJECT_DIR, label="femm/sim_rl_complex.py",
                         env_extra=self.out_dir.env())


class ScrollableFrame(ttk.Frame):
    """A frame whose content (built inside .body) scrolls vertically when it
    is taller than the window. The body follows the canvas width, and is at
    least as tall as the canvas so content that expands still fills it.
    The mouse wheel scrolls it while the pointer is over it, except over
    widgets that scroll on their own (text boxes, lists, tables)."""

    _SELF_SCROLLING = ("Text", "Listbox", "Treeview", "TCombobox")

    def __init__(self, master):
        super().__init__(master)
        self.canvas = tk.Canvas(self, highlightthickness=0, borderwidth=0)
        vscroll = ttk.Scrollbar(self, orient="vertical", command=self.canvas.yview)
        self.canvas.configure(yscrollcommand=vscroll.set)
        vscroll.pack(side="right", fill="y")
        self.canvas.pack(side="left", fill="both", expand=True)

        self.body = ttk.Frame(self.canvas)
        self._win = self.canvas.create_window((0, 0), window=self.body, anchor="nw")
        self.body.bind("<Configure>", self._resize)
        self.canvas.bind("<Configure>", self._resize)
        # One app-wide handler per instance; each only acts when the pointer
        # is over its own (visible) frame. Enter/Leave would not do: moving
        # onto a child widget sends <Leave> to the frame.
        self.bind_all("<MouseWheel>", self._on_wheel, add="+")

    def _resize(self, _event=None):
        need = self.body.winfo_reqheight()
        self.canvas.itemconfigure(self._win, width=self.canvas.winfo_width(),
                                  height=max(need, self.canvas.winfo_height()))
        self.canvas.configure(scrollregion=(0, 0, self.canvas.winfo_width(), need))

    def _on_wheel(self, event):
        w = event.widget
        try:
            if not self.winfo_exists() or not self.winfo_viewable():
                return
            path = str(w)
            if not (path == str(self) or path.startswith(str(self) + ".")) \
                    or w.winfo_class() in self._SELF_SCROLLING:
                return
        except (tk.TclError, AttributeError):  # destroyed / non-tkinter widget
            return
        if self.body.winfo_reqheight() > self.canvas.winfo_height():
            self.canvas.yview_scroll(int(-event.delta / 120), "units")


class FemmSimulationsFrame(ttk.Frame):
    """Groups every FEMM-based simulation (electrostatic field, magnetic
    inductance matrix, magnetic litz AC/DC ratio sweep) as tabs of one
    screen, the same way NGSolveSimulationsFrame groups the NGSolve
    stages. Each tab scrolls when its form is taller than the window."""

    def __init__(self, master, runner):
        super().__init__(master)
        nb = ttk.Notebook(self)
        nb.pack(fill="both", expand=True, padx=6, pady=6)
        for cls, title in ((FemmElectrostaticFrame, "Electrostatic"),
                           (FemmCurrentFlowFrame, "Current Flow"),
                           (FemmInductanceFrame, "Inductance (Magnetic)"),
                           (FemmLitzRatioFrame, "Litz Ratio (Magnetic)"),
                           (FemmRLComplexFrame, "R & complex L (2D)")):
            holder = ScrollableFrame(nb)
            cls(holder.body, runner).pack(fill="both", expand=True)
            nb.add(holder, text=title)


# ======================================================================
# Q3D Simulation screen
# ======================================================================
class Q3DSimulationFrame(ttk.Frame):
    """simulation_Q3D.py -- the Q3D Extractor (AEDT) matrices, extracted into
    the project's matrices/q3d/ so they never replace the NGSolve ones that
    sit in matrices/ under the same file names."""

    def __init__(self, master, runner):
        super().__init__(master)
        self.runner = runner

        ttk.Label(self, justify="left", wraplength=620, text=(
            "Q3D Extractor (Ansys AEDT) simulation of the project's "
            "transformer_model.step. Opens a new AEDT project, imports the geometry, "
            "creates one material per part from config.json's sigma / eps_r / mu_r, assigns "
            "one net per ring with its source and sink, solves, then extracts the matrices. "
            "The frequency and the sweep are the ones of "
            "config.json (min_freq_kHz, sweep_active, ...)."
        )).pack(anchor="w", padx=10, pady=(10, 6))

        stages = ttk.LabelFrame(self, text="Stages")
        stages.pack(fill="x", padx=10, pady=4)
        self.cap = tk.BooleanVar(value=True)
        ttk.Checkbutton(stages, variable=self.cap,
                        text="Capacitance + DC resistance  (cap_data.mat, DCR.mat)"
                        ).pack(anchor="w", padx=6, pady=(6, 0))
        self.induc = tk.BooleanVar(value=True)
        ttk.Checkbutton(stages, variable=self.induc,
                        text="Inductance + AC resistance  (induc.mat, Resis.mat)"
                        ).pack(anchor="w", padx=6, pady=(0, 6))

        opts = ttk.LabelFrame(self, text="Options")
        opts.pack(fill="x", padx=10, pady=4)
        self.pause = tk.BooleanVar(value=True)
        ttk.Checkbutton(opts, variable=self.pause,
                        text="Pause before each solve, to check the model in AEDT "
                             "(Send Enter in the console to go on)"
                        ).pack(anchor="w", padx=6, pady=(6, 0))
        self.hidden = tk.BooleanVar(value=False)
        ttk.Checkbutton(opts, variable=self.hidden,
                        text="Run AEDT without its window (closed at the end)"
                        ).pack(anchor="w", padx=6, pady=(0, 6))

        ttk.Button(self, text="Run Q3D simulation", command=self._run).pack(
            anchor="w", padx=10, pady=8)
        self.out_dir = OutputDirRow(self, pp.q3d_matrix_dir)
        self.out_dir.pack(fill="x", padx=10, pady=(0, 8))

        ttk.Label(self, justify="left", wraplength=620, foreground="#666", text=(
            "Needs AEDT and its license. The files already in that folder are replaced. "
            "Stop only ends the script: AEDT and a solve it has started keep running, "
            "close them in AEDT itself."
        )).pack(anchor="w", padx=10)

    def _run(self):
        stages = [key for key, var in (("cap", self.cap), ("induc", self.induc)) if var.get()]
        if not stages:
            messagebox.showinfo("Nothing selected", "Check at least one stage first.")
            return
        step = pp.geometry_file("transformer_model.step")
        if not os.path.isfile(step):
            messagebox.showerror("No geometry", f"{step}\n\nnot found -- build the geometry first.")
            return
        cmd = [sys.executable, "-u", "simulation_Q3D.py", "--stages"] + stages
        if not self.pause.get():
            cmd.append("--no-pause")
        if self.hidden.get():
            cmd.append("--non-graphical")
        self.runner.run(cmd, cwd=PROJECT_DIR, label="simulation_Q3D.py",
                        env_extra=self.out_dir.env())


# ======================================================================
# Master app
# ======================================================================
SCREENS = ["Config Editor", "Geometry Builder", "NGSolve Simulations", "HF Model",
           "FEMM Simulations", "Q3D Simulation", "Lumped Inductance", "Thermal", "Post-Processing"]


class OutputDirRow(ttk.Frame):
    """A simulation tab's "Save results to" row: shows where this tab will
    write, pre-filled from the selected project and editable for a one-off
    destination elsewhere.

    env() turns the current value into the TMF_OUTPUT_DIR override the
    launched script reads (see project_paths.output_dir). It returns {} while
    the field still matches the project default, so an untouched field adds
    nothing to the environment and the project layout stays in charge."""

    def __init__(self, master, default_provider, label="Save results to"):
        super().__init__(master)
        self.default_provider = default_provider
        self.path_var = tk.StringVar(value=default_provider())

        ttk.Label(self, text=label, width=15).pack(side="left")
        ttk.Entry(self, textvariable=self.path_var, width=46).pack(
            side="left", fill="x", expand=True, padx=4)
        ttk.Button(self, text="Browse...", width=9, command=self._browse).pack(side="left", padx=2)
        ttk.Button(self, text="Reset", width=6, command=self.reset).pack(side="left", padx=2)

    def _browse(self):
        path = filedialog.askdirectory(title="Save results to",
                                        initialdir=self.path_var.get() or PROJECT_DIR)
        if path:
            self.path_var.set(os.path.normpath(path))

    def reset(self):
        self.path_var.set(self.default_provider())

    def env(self):
        value = self.path_var.get().strip()
        if not value or os.path.normpath(value) == os.path.normpath(self.default_provider()):
            return {}
        return {pp.OUTPUT_ENV_VAR: value}


class ProjectBar(ttk.LabelFrame):
    """Picks the project directory every screen and every launched script
    resolves its files from (see project_paths.py for the layout).

    Selecting one sets TMF_PROJECT_DIR on THIS process, which every
    subprocess the console launches then inherits -- so a script started
    from the UI reads and writes the same project as the UI without
    anything being passed on its command line."""

    def __init__(self, master, on_project_changed):
        super().__init__(master, text="Project")
        self.on_project_changed = on_project_changed

        row = ttk.Frame(self)
        row.pack(fill="x", padx=6, pady=4)
        self.path_var = tk.StringVar()
        ttk.Label(row, text="Directory", width=9).pack(side="left")
        ttk.Entry(row, textvariable=self.path_var, state="readonly").pack(
            side="left", fill="x", expand=True, padx=4)
        ttk.Button(row, text="Select...", command=self.select).pack(side="left", padx=2)
        ttk.Button(row, text="Use repo files", command=self.clear).pack(side="left", padx=2)

        self.status_var = tk.StringVar()
        ttk.Label(self, textvariable=self.status_var, foreground="#444").pack(
            anchor="w", padx=10, pady=(0, 4))
        self._refresh_labels()

    def _refresh_labels(self):
        root = pp.root()
        self.path_var.set(root or "(none -- using this repo's own files)")
        if root is None:
            self.status_var.set("config.json, *.step/.dxf, ./ngsolve matrices and ./femm "
                                "are read straight from the repo folder.")
            return
        present, missing = [], []
        for label, path in (("config", pp.config_file()),
                            ("geometry", pp.geometry_file("transformer_model.step")),
                            ("matrices", pp.matrix_file("cap_data.mat")),
                            ("hf", pp.hf_voltages_file())):
            (present if os.path.exists(path) else missing).append(label)
        text = f"found: {', '.join(present) or 'nothing yet'}"
        if missing:
            text += f"   |   not present yet: {', '.join(missing)}"
        self.status_var.set(text)

    def select(self):
        path = filedialog.askdirectory(
            title="Select project directory", initialdir=pp.root() or PROJECT_DIR)
        if not path:
            return
        if not pp.is_project(path):
            if not messagebox.askyesno(
                    "Not a project yet",
                    f"{path}\n\nhas no {pp.MARKER}, so it isn't a project directory yet.\n\n"
                    "Create the folder structure (config/, geometry/, matrices/, "
                    "matrices/femm/, matrices/q3d/, femm/, hf/) there and use it?"):
                return
            try:
                self._initialize(path)
            except OSError as exc:
                messagebox.showerror("Could not create project", str(exc))
                return
        self.apply(path)

    @staticmethod
    def _initialize(path):
        for sub in (pp.CONFIG_SUBDIR, pp.GEOMETRY_SUBDIR, pp.MATRIX_SUBDIR,
                    pp.FEMM_MATRIX_SUBDIR, pp.Q3D_MATRIX_SUBDIR, pp.FEMM_SUBDIR, pp.HF_SUBDIR):
            os.makedirs(os.path.join(path, sub), exist_ok=True)
        with open(pp.manifest_path(path), "w", encoding="utf-8") as f:
            json.dump({"name": os.path.basename(path.rstrip("/\\")),
                        "layout": "role-based-v1",
                        "created_from": "simulation_ui.py ProjectBar"}, f, indent=1)
        # A project with no config.json of its own would silently fall back to
        # the repo's, so seed it from whatever is in effect right now.
        target = os.path.join(path, pp.CONFIG_SUBDIR, "config.json")
        if not os.path.exists(target):
            shutil.copy2(pp.config_file(), target)

    def clear(self):
        self.apply(None)

    def apply(self, path):
        pp.set_root(path)
        self._save_last(path)
        self._refresh_labels()
        self.on_project_changed()

    @staticmethod
    def _save_last(path):
        try:
            with open(UI_SETTINGS_PATH, "w", encoding="utf-8") as f:
                json.dump({"last_project": path}, f, indent=1)
        except OSError:
            pass

    @staticmethod
    def restore_last():
        """Re-selects the project from the previous session, so the app opens
        where it was left. Ignores one that has since been moved or deleted
        rather than starting up pointed at a directory that isn't there."""
        try:
            with open(UI_SETTINGS_PATH, "r", encoding="utf-8") as f:
                last = json.load(f).get("last_project")
        except (OSError, ValueError):
            return
        if last and pp.is_project(last):
            pp.set_root(last)


class MasterApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Transformer HF/TMF Simulation Suite")
        self.geometry("1400x950")

        paned = ttk.PanedWindow(self, orient="vertical")
        paned.pack(fill="both", expand=True)

        top = ttk.Frame(paned)
        paned.add(top, weight=4)

        self.runner = ProcessRunnerPanel(paned)
        paned.add(self.runner, weight=1)

        # Restored BEFORE any screen is built, so every screen's path
        # variables derive from the right project on the very first draw.
        ProjectBar.restore_last()
        self.project_bar = ProjectBar(top, on_project_changed=self._on_project_changed)
        self.project_bar.pack(side="top", fill="x", padx=6, pady=(6, 2))

        sidebar = ttk.Frame(top, width=190)
        sidebar.pack(side="left", fill="y")
        sidebar.pack_propagate(False)

        self.content = ttk.Frame(top)
        self.content.pack(side="left", fill="both", expand=True)
        self.content.rowconfigure(0, weight=1)
        self.content.columnconfigure(0, weight=1)

        self.screens = {}
        self.hf_frame = None
        self._build_screens()

        ttk.Label(sidebar, text="Screens", font=("Segoe UI", 10, "bold")).pack(fill="x", padx=8, pady=(10, 4))
        for name in SCREENS:
            ttk.Button(sidebar, text=name, command=lambda n=name: self._show(n)).pack(fill="x", padx=8, pady=4)

        self._show(SCREENS[0])

    def _build_screens(self):
        self.screens["Config Editor"] = ConfigEditorFrame(self.content, on_config_reloaded=self._on_config_reloaded)
        self.screens["Geometry Builder"] = GeometryBuilderFrame(self.content, self.runner)
        self.screens["NGSolve Simulations"] = NGSolveSimulationsFrame(self.content, self.runner)
        self.hf_frame = hf_ui.HFModelFrame(self.content)
        self.screens["HF Model"] = self.hf_frame
        self.screens["FEMM Simulations"] = FemmSimulationsFrame(self.content, self.runner)
        self.screens["Q3D Simulation"] = Q3DSimulationFrame(self.content, self.runner)
        self.screens["Lumped Inductance"] = lumped_inductance_ui.LumpedInductanceFrame(self.content, self.runner)
        self.screens["Thermal"] = thermal_ui.ThermalFrame(self.content, self.runner)
        self.screens["Post-Processing"] = PostProcessingFrame(self.content)
        for frame in self.screens.values():
            frame.grid(row=0, column=0, sticky="nsew")

    def _show(self, name):
        self._current = name
        screen = self.screens[name]
        # The HF screen's turn-pair and branch-current lists are built from
        # config.py's turn counts; re-derive them on the way in so editing
        # config.py on disk doesn't leave stale turns on offer. A no-op when
        # the counts haven't changed.
        refresh = getattr(screen, "refresh_turn_counts", None)
        if refresh is not None:
            try:
                refresh()
            except Exception as exc:  # noqa: BLE001
                print(f"[warn] could not refresh turn counts: {exc}")
        screen.tkraise()

    def _on_project_changed(self):
        """Rebuilds every screen after the project switches. A rebuild rather
        than a refresh because each screen reads its paths (and the HF screen
        its turn counts) at CONSTRUCTION time -- the same reason
        _on_config_reloaded() rebuilds instead of poking at widgets. config is
        reloaded first so its project overlay re-runs against the new root and
        every screen derives from the new project's own settings."""
        try:
            importlib.reload(config)
        except Exception as exc:
            messagebox.showerror(
                "Project config error",
                f"Could not load this project's config.json:\n{exc}\n\n"
                "Screens were left on the previous project.")
            return
        importlib.reload(hf_ui)  # picks up the new MATRIX_DIR / HF_VOLTAGES_PATH
        current = getattr(self, "_current", SCREENS[0])
        for frame in self.screens.values():
            frame.destroy()
        self.screens.clear()
        self._build_screens()
        self._show(current)

    def _on_config_reloaded(self):
        """config.py itself was already reloaded in-place by
        ConfigEditorFrame (importlib.reload mutates the same module
        object every importer shares) -- but the HF Model screen copied
        N1/N2 and built its turn-choice widgets at CONSTRUCTION time, so
        those need re-deriving from the fresh values by rebuilding the
        screen, not just reloading the module."""

        old = self.hf_frame
        new_frame = hf_ui.HFModelFrame(self.content)
        new_frame.grid(row=0, column=0, sticky="nsew")
        self.screens["HF Model"] = new_frame
        self.hf_frame = new_frame
        new_frame.tkraise()
        old.destroy()


if __name__ == "__main__":
    MasterApp().mainloop()
