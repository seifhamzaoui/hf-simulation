"""Q3D Extractor (AEDT) simulation: capacitance + DC resistance, then
inductance + AC resistance, from this project's transformer_model.step.

Writes, in <project>/matrices/q3d/ (the repo's "traited Values" when no
project is selected, or TMF_OUTPUT_DIR when a UI tab sets one):

    cap_data.mat   capacitance, pF  (the Core nets folded into the diagonal)
    DCR.mat        DC resistance, ohm (solved as solid copper, then divided by the
                   litz fill factor when DC_RESISTANCE_LITZ_AWARE is true)
    induc.mat      inductance, nH
    Resis.mat      AC resistance, ohm

    python simulation_Q3D.py                  both stages, pausing before each solve
    python simulation_Q3D.py --stages cap     capacitance + DC resistance only
    python simulation_Q3D.py --stages induc   inductance + AC resistance only
    --no-pause         do not wait for Enter before the solves
    --non-graphical    run AEDT without its window (closed at the end)

One AEDT material is created per part (TMF_ringp, TMF_Core...) from the sigma,
eps_r and mu_r of MATERIALS[part]["ngsolve"] in config.json -- the same values
as the NGSolve and FEMM simulations, no AEDT library material is used.

Every run opens a NEW AEDT project (Q3D_<project>_<date>), so two runs -- or
two transformers -- never share one design.
"""

import argparse
import math
import os
import re
import time

import numpy as np
from ansys.aedt.core import Q3d
from scipy.io import savemat

import project_paths as pp
from config import *
from traitement import extract_matrix_dict


def objects_by_prefix(app, prefix):
    """Objects whose name starts with prefix. AEDT names cannot hold a space,
    so "s_layer insulator1" may have been imported as "s_layer_insulator1"."""
    prefixes = (prefix, prefix.replace(" ", "_"))
    return [n for n in app.modeler.object_names if n.startswith(prefixes)]


# Parts of the geometry, by the key they have in MATERIALS (which is also the
# start of their solids' names).
PARTS = ("ringp", "rings", "Core", "pinsulator", "sinsulator", "p_layer insulator",
         "s_layer insulator", "primary_secondary_insulation", "entrefer")


def create_materials(app):
    """One new AEDT material per part, from config.json. Returns {part: name}."""
    names = {}
    print("Materials (from config.json):")
    for part in PARTS:
        values = MATERIALS[part]["ngsolve"]
        name = "TMF_" + re.sub(r"\W", "_", part)
        mat = app.materials.add_material(name)
        if not mat:
            raise RuntimeError(f"AEDT could not create the material {name}.")
        mat.conductivity = values["sigma"]
        mat.permittivity = values["eps_r"]
        mat.permeability = values["mu_r"]
        names[part] = name
        print(f"  {name}: sigma = {values['sigma']:g} S/m, eps_r = {values['eps_r']:g}, "
              f"mu_r = {values['mu_r']:g}")
    air = MATERIALS["air"]["ngsolve"]
    if air["eps_r"] != 1 or air["mu_r"] != 1:
        print(f"WARNING: 'air' has eps_r = {air['eps_r']:g}, mu_r = {air['mu_r']:g} in "
              "config.json, but Q3D's background is always vacuum -- not applied.")
    return names


def set_material(app, object_name, material):
    obj = app.modeler.get_object_from_name(object_name)
    obj.material_name = material
    # pyaedt only logs a warning when it does not know the material.
    if (obj.material_name or "").lower() != material.lower():
        raise RuntimeError(f"{object_name}: material {material} was not applied "
                           f"(it has {obj.material_name!r}).")


def delete_net_by_name(app, net_name):
    for b in app.boundaries:
        if b.name == net_name:
            b.delete()
            print(f"Deleted net: {net_name}")
            return True
    print(f"Net '{net_name}' not found")
    return False


def terminal_area(width, thickness, circular):
    """Area (mm2) of a ring's two cut faces: the conductor cross-section. A
    "circular" conductor is a width x thickness rectangle whose edges are
    rounded by thickness/2 -- a circle when width == thickness."""
    area = width * thickness
    return area - (4 - math.pi) * (thickness / 2) ** 2 if circular else area


def assign_rings(app, prefix, area):
    """One signal net per ring, with a source and a sink on its cut faces."""
    for name in objects_by_prefix(app, prefix):
        ring = app.modeler.get_object_from_name(name)
        app.assign_net(assignment=ring.name, net_name=ring.name, net_type="Signal")
        faces = [f for f in ring.faces if 0.9 * area <= f.area <= 1.1 * area]
        print(f"{ring.name}: {len(faces)} terminal faces found in range")
        if len(faces) != 2:
            raise RuntimeError(
                f"{ring.name}: {len(faces)} faces of about {area:.4g} mm2 (the conductor "
                "cross-section) instead of 2 -- is the geometry built from this config?")
        app.source(assignment=faces[0].id, name=f"{ring.name}_src",
                   net_name=ring.name, terminal_type="voltage")
        app.sink(assignment=faces[1].id, name=f"{ring.name}_snk",
                 net_name=ring.name, terminal_type="voltage")


def open_model(non_graphical):
    step = os.path.abspath(pp.geometry_file("transformer_model.step"))
    if not os.path.isfile(step):
        raise SystemExit(f"{step} not found -- build the geometry first.")
    label = re.sub(r"\W+", "_", os.path.basename(os.path.normpath(pp.root() or "repo")))
    print(f"Geometry: {step}")
    app = Q3d(
        project=f"Q3D_{label}_{time.strftime('%Y%m%d_%H%M%S')}",
        design="Q3D",
        non_graphical=non_graphical,   # True = run headless
        new_desktop=False,             # True = launch a new AEDT instance
    )
    app.modeler.import_3d_cad(
        input_file=step,
        healing=False,              # attempt geometry healing on import
        refresh_all_ids=True,       # refresh object IDs after import (slow on big files)
        import_materials=False,     # pull material names from the CAD file if present
        create_lightweight_part=False,
        group_by_assembly=False,    # group imported bodies by their CAD assembly structure
        create_group=True,          # wrap imported bodies in an AEDT group
        merge_planar_faces=True
    )
    return app


def assign_model(app):
    """Materials of every solid (the Core's is set by each stage), and the
    rings' nets and terminals. Returns the names of the core solids and the
    material name of each part."""
    materials = create_materials(app)
    cores = objects_by_prefix(app, "Core")
    if not cores:
        raise RuntimeError("no 'Core' solid in the imported geometry.")
    done = set(cores)
    for part in PARTS:
        if part == "Core":
            continue
        for name in objects_by_prefix(app, part):
            set_material(app, name, materials[part])
            done.add(name)
    others = sorted(set(app.modeler.object_names) - done)
    if others:
        print(f"WARNING: no material assigned to: {', '.join(others)}")

    assign_rings(app, "ringp", terminal_area(p_cond_width, p_cond_thickness, p_conduc_circular))
    assign_rings(app, "rings", terminal_area(s_cond_width, s_cond_thickness, s_conduc_circular))
    return cores, materials


def solve(app, setup_name):
    if app.analyze_setup(setup_name) is False:
        raise RuntimeError(f"AEDT could not solve {setup_name} -- see its message window.")


def litz_fill_factors(net_names):
    """The litz fill factor of each net (1 for a net that is not a ring)."""
    return np.array([next((MATERIALS[kind]["litz"]["fill_factor"]
                           for kind in ("ringp", "rings") if name.startswith(kind)), 1.0)
                     for name in net_names])


def extract(app, quantity, setup_sweep_name, mat_name, reduce_core=False, litz_fill=False):
    freq_dict, net_names, freqs_hz = extract_matrix_dict(
        app, quantity,
        setup_sweep_name=setup_sweep_name,
        quantities_category=f"{quantity} Matrix",
        matrix_context=None,
        apply_reduction=reduce_core,
        target_freq_unit="kHz",
    )
    mat_safe_dict = {f"f_{k}": v for k, v in freq_dict.items()}
    if litz_fill:
        # Q3D solved solid copper: the litz bundle only has fill_factor of that
        # section, so each ring's resistance is divided by it.
        fill = litz_fill_factors(net_names)
        mat_safe_dict = {k: v / fill[:, None] for k, v in mat_safe_dict.items()}
        mat_safe_dict["litz_fill_factor"] = fill   # what each row was divided by
        print(f"{quantity}: divided by the litz fill factor (primary "
              f"{MATERIALS['ringp']['litz']['fill_factor']:g}, secondary "
              f"{MATERIALS['rings']['litz']['fill_factor']:g})")
    mat_safe_dict["frequencies_hz"] = freqs_hz   # ground-truth numeric array, always trust this over the labels
    path = pp.ensure_dir(pp.output_file(pp.q3d_matrix_dir(), mat_name))
    savemat(path, mat_safe_dict)
    print(mat_safe_dict)
    print(f"Saved {path}")


def set_adaptive(setup, stage):
    setup.props["SaveFields"] = False
    setup.props[stage]["MaxPass"] = 10
    setup.props[stage]["MinPass"] = 1
    setup.props[stage]["MinConvPass"] = 1
    setup.props[stage]["PerError"] = 1     # % convergence
    setup.props["AdaptiveFreq"] = f"{min_freq_kHz}kHz"


def add_sweep(setup, name):
    if sweep_active:
        setup.create_frequency_sweep(
            unit="kHz",
            start_frequency=min_freq_kHz,
            stop_frequency=max_freq_kHz,
            num_of_freq_points=number_of_point,
            name=name,
            sweep_type="Interpolating"
        )


# Capacitance + DC resistance ------------------------------------------------
def run_capacitance(app, cores, materials, pause):
    # solved as plain conductor nets for this stage, so in the primary
    # conductor's material: the Core's own is not a conductor
    for core in cores:
        set_material(app, core, materials["ringp"])
        app.assign_net(assignment=core, net_name=core, net_type="Signal")

    setup = app.create_setup(name="CapSetup")
    if "AC" in setup.props:
        del setup.props["AC"]
    set_adaptive(setup, "Cap")
    set_adaptive(setup, "DC")
    add_sweep(setup, "CapSweep")
    setup.update()

    pause("Check the capacitance / DC resistance model, then press Enter to solve")
    solve(app, "CapSetup")

    source = "CapSweep" if sweep_active else "CapSetup : LastAdaptive"
    extract(app, "C", source, "cap_data.mat", reduce_core=True)
    extract(app, "DCR", source, "DCR.mat", litz_fill=DC_RESISTANCE_LITZ_AWARE)


# Inductance + AC resistance -------------------------------------------------
def run_inductance(app, cores, materials, pause, core_nets):
    for core in cores:
        set_material(app, core, materials["Core"])
        if core_nets:
            delete_net_by_name(app, core)

    setup = app.create_setup(name="InducSetup")
    if "DC" in setup.props:
        del setup.props["DC"]
    if "Cap" in setup.props:
        del setup.props["Cap"]
    set_adaptive(setup, "AC")
    add_sweep(setup, "Induc_Sweep")
    setup.update()

    pause("Check the inductance / AC resistance model, then press Enter to solve")
    solve(app, "InducSetup")

    source = "Induc_Sweep" if sweep_active else "InducSetup : LastAdaptive"
    extract(app, "ACL", source, "induc.mat")
    extract(app, "ACR", source, "Resis.mat")


def main(argv=None):
    ap = argparse.ArgumentParser(description="Q3D Extractor simulation of the transformer")
    ap.add_argument("--stages", nargs="+", choices=("cap", "induc"), default=["cap", "induc"],
                    help="cap: capacitance + DC resistance; induc: inductance + AC resistance")
    ap.add_argument("--no-pause", action="store_true", help="do not wait for Enter before each solve")
    ap.add_argument("--non-graphical", action="store_true", help="run AEDT without its window")
    args = ap.parse_args(argv)

    def pause(message):
        if not args.no_pause:
            input(f"{message} ")

    app = open_model(args.non_graphical)
    try:
        cores, materials = assign_model(app)
        if "cap" in args.stages:
            run_capacitance(app, cores, materials, pause)
        if "induc" in args.stages:
            run_inductance(app, cores, materials, pause, core_nets="cap" in args.stages)
        app.save_project()
        print("Q3D simulation finished.")
    finally:
        # With its window AEDT stays open, to look at the model and results;
        # without one nobody could close it.
        if args.non_graphical:
            app.release_desktop(close_projects=True, close_desktop=True)


if __name__ == "__main__":
    main()
