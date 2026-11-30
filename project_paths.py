"""Single place that resolves every data file this project reads or writes,
so picking a project directory in simulation_ui.py repoints all of them at
once instead of each script carrying its own hardcoded path.

Project layout (organized by what a file IS, not by which script made it):

    <project>/
      project.json                  marker + manifest -- identifies a project dir
      config/config.json            this project's own settings
      geometry/                     transformer_model.step, *_closed.step,
                                    2D_transformer_model.step, *.dxf
      matrices/                     cap_data.mat, DCR.mat, induc*.mat,
                                    R_ratio_ngsolve.mat, L_ratio_ngsolve.mat
      matrices/femm/                R_ratio_femm.mat, L_ratio_femm.mat
      matrices/q3d/                 cap_data.mat, DCR.mat, induc.mat, Resis.mat
      femm/                         electrostatic.fee / .res
      hf/                           hf_voltages.json

The root comes from the TMF_PROJECT_DIR environment variable, which
simulation_ui.py sets on ITSELF -- subprocess.Popen inherits the parent's
environment, so every script the UI launches resolves the same paths as the
UI with nothing passed down the command line.

With TMF_PROJECT_DIR unset (running any of these scripts directly, which
has always been supported) every accessor falls back to the repo's original
flat layout, so nothing that worked before this module existed changes.
"""

import json
import os

REPO_DIR = os.path.dirname(os.path.abspath(__file__))
ENV_VAR = "TMF_PROJECT_DIR"
# Per-run destination override, set by a simulation tab's "Save results to"
# field (simulation_ui.OutputDirRow) on the launched process only. WRITES
# consult it, reads never do -- so overriding where one run's results land
# can't also silently change which inputs it reads.
OUTPUT_ENV_VAR = "TMF_OUTPUT_DIR"
MARKER = "project.json"

# Subdirectories, relative to a project root.
CONFIG_SUBDIR = "config"
GEOMETRY_SUBDIR = "geometry"
MATRIX_SUBDIR = "matrices"
FEMM_MATRIX_SUBDIR = os.path.join("matrices", "femm")
Q3D_MATRIX_SUBDIR = os.path.join("matrices", "q3d")
FEMM_SUBDIR = "femm"
HF_SUBDIR = "hf"


def root():
    """The selected project directory, or None when running against the
    repo's own original layout."""
    value = os.environ.get(ENV_VAR, "").strip()
    return value or None


def in_project():
    return root() is not None


def set_root(path):
    """Points this process (and every subprocess it later spawns) at a
    project directory. Passing None returns to the repo's flat layout."""
    if path:
        os.environ[ENV_VAR] = os.path.abspath(path)
    else:
        os.environ.pop(ENV_VAR, None)


def is_project(path):
    return bool(path) and os.path.isfile(os.path.join(path, MARKER))


def _resolve(subdir, filename, legacy):
    """Project path when a project is selected, else the repo's original
    location. Never creates anything -- see ensure_dir() for writes."""
    base = root()
    if base is None:
        return legacy
    return os.path.join(base, subdir, filename) if filename else os.path.join(base, subdir)


def output_dir(default):
    """Where the running script should WRITE its results: the per-run
    override when a tab set one, otherwise the project's own location.

    Only writers call this. Readers stay on the plain accessors, so a
    one-off destination never changes which inputs a run picks up."""
    override = os.environ.get(OUTPUT_ENV_VAR, "").strip()
    return override or default


def output_file(default_dir, filename):
    return os.path.join(output_dir(default_dir), filename)


def ensure_dir(path):
    """Creates the directory a file is about to be written into. Writers
    call this because a fresh project has only the folders its files were
    copied into, not the ones a later stage will produce."""
    directory = path if not os.path.splitext(path)[1] else os.path.dirname(path)
    if directory:
        os.makedirs(directory, exist_ok=True)
    return path


# ----------------------------------------------------------------------
# Accessors -- one per kind of file the project deals in
# ----------------------------------------------------------------------

def config_file():
    return _resolve(CONFIG_SUBDIR, "config.json", os.path.join(REPO_DIR, "config.json"))


def geometry_file(name):
    """A .step/.dxf by its bare filename, e.g. "transformer_model.step"."""
    return _resolve(GEOMETRY_SUBDIR, name, os.path.join(REPO_DIR, name))


def matrix_dir():
    return _resolve(MATRIX_SUBDIR, None, os.path.join(REPO_DIR, "ngsolve matrices"))


def matrix_file(name):
    return os.path.join(matrix_dir(), name)


def femm_matrix_dir():
    return _resolve(FEMM_MATRIX_SUBDIR, None, os.path.join(REPO_DIR, "femm", "litz_ratio"))


def q3d_matrix_dir():
    return _resolve(Q3D_MATRIX_SUBDIR, None, os.path.join(REPO_DIR, "traited Values"))


def femm_dir():
    return _resolve(FEMM_SUBDIR, None, os.path.join(REPO_DIR, "femm"))


def hf_voltages_file():
    return _resolve(HF_SUBDIR, "hf_voltages.json", os.path.join(REPO_DIR, "hf_voltages.json"))


def manifest_path(project_dir=None):
    return os.path.join(project_dir or root() or REPO_DIR, MARKER)


def describe():
    base = root()
    return f"project: {base}" if base else "project: (none -- repo layout)"


def load_manifest(project_dir=None):
    try:
        with open(manifest_path(project_dir), "r", encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}
