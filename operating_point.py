"""The operating point of the transformer, from config.json (section
OPERATING POINT): a table with one row per frequency -- the first row is the
fundamental -- and, for each row, the primary and secondary voltage and
current:

    op_frequencies_Hz  [f0, f1, f2, ...]   Hz, f0 = the fundamental
    op_V_primary       [...]               V   fundamental row: the AMPLITUDE of
    op_V_secondary     [...]               V   the square voltage (+-V level);
                                               other rows: kept, not used
    op_I_primary       [...]               A rms, at each frequency
    op_I_secondary     [...]               A rms, at each frequency

A fundamental frequency of 0 means "not set": the tabs then keep their own
inputs.

Used by:
  * Thermal tab: winding losses = sum over the rows of I_rms^2 x Rac(f), the
    current densities, and the peak flux density of the square voltage
    B = V / (4 N f Ae);
  * HF model: amplitude = the square voltage of the fundamental row, T = 1/f0;
  * FEMM electrostatic / current flow: winding voltages (square amplitude)
    and the fundamental frequency;
  * FEMM magnetics (shields): the currents (peak = sqrt(2) x rms) and the
    frequency of one row.
"""

import importlib
import math

SECTION = "OPERATING POINT"
KEY_F = "op_frequencies_Hz"
KEYS = {("V", "primary"): "op_V_primary", ("V", "secondary"): "op_V_secondary",
        ("I", "primary"): "op_I_primary", ("I", "secondary"): "op_I_secondary"}
WINDINGS = ("primary", "secondary")
SQRT2 = math.sqrt(2.0)


def _floats(values):
    out = []
    for v in values or []:
        try:
            out.append(float(v))
        except (TypeError, ValueError):
            out.append(0.0)
    return out


def from_values(values):
    """The operating point from a {parameter: value} mapping (config module
    attributes or a config.json section): {"rows": [{"f", "V": {w: V},
    "I": {w: I}}], "f": fundamental frequency (0 = not set)}."""
    fs = _floats(values.get(KEY_F))
    cols = {qw: _floats(values.get(name)) for qw, name in KEYS.items()}
    rows = []
    for i, f in enumerate(fs):
        row = {"f": f, "V": {}, "I": {}}
        for (q, w), col in cols.items():
            row[q][w] = col[i] if i < len(col) else 0.0
        rows.append(row)
    return {"rows": rows, "f": rows[0]["f"] if rows else 0.0}


def read(reload=True):
    """The operating point of the selected project's config."""
    import config
    if reload:
        importlib.reload(config)
    return from_values({name: getattr(config, name, []) for name in [KEY_F] + list(KEYS.values())})


def fundamental(op):
    """The fundamental row, or None when it is not set (f0 <= 0)."""
    return op["rows"][0] if op["rows"] and op["rows"][0]["f"] > 0 else None


def square_voltage(op, winding):
    """Amplitude of the square voltage of a winding (fundamental row), 0 when
    not set."""
    row = fundamental(op)
    return row["V"][winding] if row else 0.0


def currents(op, winding):
    """[(f, I_rms)] of the rows with a frequency and a current."""
    return [(r["f"], r["I"][winding]) for r in op["rows"] if r["f"] > 0 and r["I"][winding] > 0]


def has_currents(op):
    return fundamental(op) is not None and any(currents(op, w) for w in WINDINGS)


def has_voltages(op):
    return fundamental(op) is not None and any(square_voltage(op, w) for w in WINDINGS)


def rms(values):
    return math.sqrt(sum(v * v for v in values))


def describe(op):
    """One-line summary for the tabs."""
    row = fundamental(op)
    if row is None:
        return "operating point not set in the config (Config Editor, OPERATING POINT)"
    parts = [f"f = {row['f']:g} Hz ({len(op['rows'])} frequenc{'y' if len(op['rows']) == 1 else 'ies'})"]
    for w in WINDINGS:
        if row["V"][w]:
            parts.append(f"V {w} +-{row['V'][w]:g} V square")
    for w in WINDINGS:
        cur = currents(op, w)
        if cur:
            parts.append(f"I {w} {rms([i for _, i in cur]):.4g} A rms")
    return ", ".join(parts)
