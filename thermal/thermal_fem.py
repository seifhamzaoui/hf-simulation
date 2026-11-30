"""3D finite-element steady heat conduction on the project's STEP model, to
check the analytical model of thermal_model.py.

Same problem as the analytical model:
  * every solid of transformer_model_closed.step with its own conductivity:
    turns (litz bundle: transverse conductivity across the wire, copper along
    it, around the column axis), turn insulation, layer insulation,
    primary-secondary insulation, core (laminations stacked along z), air
    gaps;
  * the thin spaces between these parts inside the winding are filled with
    the impregnation resin (a solid added here: the winding volume minus all
    its parts);
  * uniform losses in the turns of each winding and in the core;
  * on every outer face, convection + radiation with the heat transfer
    coefficient the analytical model computed for that kind of surface
    (same categories), so the two models differ only in how they conduct heat.

Input: <project>/thermal/thermal_fem_input.json (written by the Thermal tab).
Output: <project>/thermal/thermal_fem_result.json (+ thermal_fem.vtu with --vtk).

    python thermal_fem.py [--input file] [--vtk] [--no-pause]
"""

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "8")

import argparse
import json
import math
import re
import time

import numpy as np
from netgen.occ import OCCGeometry, Glue, Cylinder, Box, Pnt, Y
from ngsolve import (H1, BilinearForm, LinearForm, GridFunction, Mesh, CoefficientFunction,
                     IfPos, sqrt, x, y, z, grad, dx, ds, Integrate, TaskManager, SetNumThreads,
                     Preconditioner, BND, VTKOutput)
from ngsolve import solvers

import thermal_model as tm  # also puts the repo folder on sys.path
import project_paths as pp


def material_of(name):
    """Thermal material key of a solid name from the geometry scripts."""
    if name is None:
        return None
    if re.match(r"^ringp\d+$", name):
        return "cond_p"
    if re.match(r"^rings\d+$", name):
        return "cond_s"
    if name.startswith("pinsulator"):
        return "turn_ins_p"
    if name.startswith("sinsulator"):
        return "turn_ins_s"
    if name.startswith("p_layer insulator"):
        return "layer_ins_p"
    if name.startswith("s_layer insulator"):
        return "layer_ins_s"
    if name.startswith("primary_secondary_insulation"):
        return "ps_ins"
    if re.match(r"^Core\d*$", name):
        return "core"
    if "entrefer" in name.lower():
        return "gap"
    return None


def offset_cf(geo, xc):
    """CoefficientFunction: offset s of a point from the contour of the first
    primary conductor (radial distance for circular turns)."""
    zc = geo["z_center"]
    dxx, dzz = x - xc, z - zc
    if geo["shape"] == "circular":
        return sqrt(dxx * dxx + dzz * dzz) - geo["R0"]
    r0 = geo["r0"]
    ax, az = geo["W0"] / 2 - r0, geo["D0"] / 2 - r0
    qx = IfPos(dxx - ax, dxx - ax, IfPos(-ax - dxx, dxx + ax, 0))
    qz = IfPos(dzz - az, dzz - az, IfPos(-az - dzz, dzz + az, 0))
    return sqrt(qx * qx + qz * qz + 1e-30) - r0


def offset_np(geo, xc, pts):
    """Same as offset_cf for an (n, 3) array of points."""
    dxx, dzz = pts[:, 0] - xc, pts[:, 2] - geo["z_center"]
    if geo["shape"] == "circular":
        return np.hypot(dxx, dzz) - geo["R0"]
    r0 = geo["r0"]
    ax, az = geo["W0"] / 2 - r0, geo["D0"] / 2 - r0
    qx = np.where(dxx > ax, dxx - ax, np.where(dxx < -ax, dxx + ax, 0.0))
    qz = np.where(dzz > az, dzz - az, np.where(dzz < -az, dzz + az, 0.0))
    return np.hypot(qx, qz) - r0


def tangent_cf(geo, xc):
    """Unit vector along the wire (around the column axis)."""
    zc = geo["z_center"]
    dxx, dzz = x - xc, z - zc
    if geo["shape"] == "circular":
        qx, qz = dxx, dzz
    else:
        r0 = geo["r0"]
        ax, az = geo["W0"] / 2 - r0, geo["D0"] / 2 - r0
        qx = IfPos(dxx - ax, dxx - ax, IfPos(-ax - dxx, dxx + ax, 0))
        qz = IfPos(dzz - az, dzz - az, IfPos(-az - dzz, dzz + az, 0))
    n = sqrt(qx * qx + qz * qz + 1e-30)
    return (-qz / n, 0, qx / n)


def envelope_solid(geo, xc):
    """The winding volume (between the inner and outer winding faces, over
    the winding height), slightly inside the outermost insulation so that the
    resin filling never makes slivers against them."""
    env = geo["envelope"]
    layers = [e for e in geo["elements"] if e["kind"] == "layer"]
    d_in, d_out = layers[0]["ins"] / 2, layers[-1]["ins"] / 2
    dy = min(e["ins"] for e in layers) / 2
    s0, s1 = env["s0"] + d_in, env["s1"] - d_out
    y0, y1 = env["y0"] + dy, env["y1"] - dy
    zc = geo["z_center"]
    if geo["shape"] == "circular":
        R0 = geo["R0"]
        outer = Cylinder(Pnt(xc, y0, zc), Y, R0 + s1, y1 - y0)
        inner = Cylinder(Pnt(xc, y0, zc), Y, R0 + s0, y1 - y0)
        return outer - inner

    def rounded(s):
        hw, hd = geo["W0"] / 2 + s, geo["D0"] / 2 + s
        b = Box(Pnt(xc - hw, y0, zc - hd), Pnt(xc + hw, y1, zc + hd))
        r = geo["r0"] + s
        if geo["r0"] > 0 and r > 1e-6:
            edges = [e for e in b.edges if abs(e.start.x - e.end.x) < 1e-12 and abs(e.start.z - e.end.z) < 1e-12]
            b = b.MakeFillet(edges, r)
        return b
    return rounded(s1) - rounded(s0)


def main(input_path=None, vtk=False, output_path=None):
    t0 = time.time()
    input_path = input_path or tm.fem_input_path()
    with open(input_path, "r", encoding="utf-8") as f:
        inp = json.load(f)
    st, geo, h = inp["settings"], inp["geometry"], inp["h"]
    Ta = st["T_air"]
    print(f"[paths] {pp.describe()}")
    step = pp.geometry_file("transformer_model_closed.step")
    print(f"Reading {step}")
    shape = OCCGeometry(step).shape.Scale(Pnt(0, 0, 0), 1e-3)

    solids, unknown = [], []
    for s in shape.solids:
        mat = material_of(s.name)
        if mat is None:
            unknown.append(s.name)
            continue
        solids.append((s.name, mat, s))
    if unknown:
        print(f"[warn] solids not used (unknown name): {unknown}")
    count = {}
    for _, mat, _ in solids:
        count[mat] = count.get(mat, 0) + 1
    print("Solids: " + ", ".join(f"{k} {v}" for k, v in sorted(count.items())))

    mh_w, mh_c = st["fem_maxh_winding_mm"] * 1e-3, st["fem_maxh_core_mm"] * 1e-3
    winding_parts = []
    for name, mat, s in solids:
        s.mat(name if mat in ("cond_p", "cond_s") else mat)
        s.maxh = mh_c if mat in ("core", "gap") else mh_w
        if mat not in ("core", "gap"):
            winding_parts.append(s)

    fills = []
    for xc in geo["wound_columns_x"]:
        fill = envelope_solid(geo, xc) - Glue(winding_parts)
        fill.mat("resin")
        fill.maxh = mh_w
        fills.append(fill)
    print(f"Geometry ready ({time.time() - t0:.0f} s); gluing...")
    glued = Glue([s for _, _, s in solids] + fills)
    print(f"Meshing (winding maxh {mh_w * 1e3:g} mm, core {mh_c * 1e3:g} mm)...")
    t1 = time.time()
    with TaskManager():
        ngmesh = OCCGeometry(glued).GenerateMesh(maxh=mh_c)
    print(f"  {ngmesh.ne} elements, {time.time() - t1:.0f} s")

    # --- exterior faces: classify each, by kind of part, orientation and position
    pts = np.array([[p[0], p[1], p[2]] for p in ngmesh.Points()])
    mats = [ngmesh.GetMaterial(i + 1) for i in range(ngmesh.GetNDomains())]
    el2 = ngmesh.Elements2D().NumPy()
    tri = el2["nodes"][:, :3].astype(np.int64) - 1
    fidx = el2["index"].astype(np.int64)
    v0, v1, v2 = pts[tri[:, 0]], pts[tri[:, 1]], pts[tri[:, 2]]
    nrm = np.cross(v1 - v0, v2 - v0) / 2.0   # area-weighted normals
    cen = (v0 + v1 + v2) / 3.0
    env = geo["envelope"]
    layers = [e for e in geo["elements"] if e["kind"] == "layer"]
    tol_in, tol_out = layers[0]["t"] / 2, layers[-1]["t"] / 2
    cols = geo["wound_columns_x"]
    X = geo["X"]
    names = {}
    for fi in range(1, ngmesh.GetNFaceDescriptors() + 1):
        fd = ngmesh.FaceDescriptor(fi)
        if fd.domin != 0 and fd.domout != 0:
            continue
        sel = fidx == fi
        if not sel.any():
            continue
        # per triangle: a curved face (a cylinder) has normals that cancel out
        nt = nrm[sel] * (-1.0 if fd.domout != 0 else 1.0)  # netgen: normal points towards domout
        area = np.linalg.norm(nt, axis=1) + 1e-30
        horizontal = np.sum(np.abs(nt[:, 1])) / np.sum(area) > 0.7
        up = np.sum(nt[:, 1]) > 0
        dom = fd.domin if fd.domin != 0 else fd.domout
        mat = mats[dom - 1]
        if mat in ("core", "gap"):
            cat = ("core_top" if up else "core_bottom") if horizontal else "core_v"
        elif horizontal:
            cat = "top" if up else "bottom"
        else:
            c = cen[sel]
            xc = np.where(c[:, 0] > X / 2, cols[-1], cols[0])
            s_mean = float(np.mean(offset_np(geo, xc, c)))
            cat = ("duct" if s_mean < env["s0"] + tol_in else
                   "outer" if s_mean > env["s1"] - tol_out else "ext")
        names[fi] = cat
    for fi, cat in names.items():
        ngmesh.SetBCName(fi - 1, cat)
    mesh = Mesh(ngmesh)
    if st["fem_order"] > 1:
        mesh.Curve(min(int(st["fem_order"]), 3))
    found = sorted(set(names.values()))
    print("Outer faces: " + ", ".join(f"{c} ({sum(1 for v in names.values() if v == c)})" for c in found))

    # --- conductivities
    k_t = {}
    for w, mat in (("p", "ringp"), ("s", "rings")):
        kt_, kpar = tm.litz_conductivities(geo[f"fill_{w}"], st["k_copper"], st["k_resin"])
        if st.get("k_litz_transverse"):
            kt_ = float(st["k_litz_transverse"])
        k_t[w] = (kt_, kpar)
    iso = lambda k: CoefficientFunction((k, 0, 0, 0, k, 0, 0, 0, k), dims=(3, 3))
    if len(cols) > 1:
        tx, ty, tz = (IfPos(x - X / 2, a, b) for a, b in zip(tangent_cf(geo, cols[1]), tangent_cf(geo, cols[0])))
    else:
        tx, ty, tz = tangent_cf(geo, cols[0])
    t_vec = (tx, ty, tz)

    def litz(w):
        kt_, kpar = k_t[w]
        d = kpar - kt_
        return CoefficientFunction(tuple((kt_ if i == j else 0) + d * t_vec[i] * t_vec[j]
                                         for i in range(3) for j in range(3)), dims=(3, 3))
    k_of = {"turn_ins_p": iso(st["k_turn_ins_p"]), "turn_ins_s": iso(st["k_turn_ins_s"]),
            "layer_ins_p": iso(st["k_layer_ins_p"]), "layer_ins_s": iso(st["k_layer_ins_s"]),
            "ps_ins": iso(st["k_ps_ins"]), "resin": iso(st["k_resin"]), "gap": iso(st["k_entrefer"]),
            "core": CoefficientFunction((st["k_core_plane"], 0, 0, 0, st["k_core_plane"], 0,
                                         0, 0, st["k_core_stack"]), dims=(3, 3))}
    lit = {"p": litz("p"), "s": litz("s")}
    dom_mats = mesh.GetMaterials()
    kcf = CoefficientFunction([lit["p"] if m.startswith("ringp") else lit["s"] if m.startswith("rings")
                               else k_of[m] for m in dom_mats])

    # --- losses, uniform per volume in each winding and in the core
    vol = {}
    for m in set(dom_mats):
        vol[m] = Integrate(CoefficientFunction(1), mesh, definedon=mesh.Materials("^" + re.escape(m) + "$"))
    # The winding losses are those of the FIRST column (thermal_model models
    # that column only): rings of a second column, if the STEP has them, get none.
    first = {}
    for m in set(dom_mats):
        if m.startswith("ringp") or m.startswith("rings"):
            xm = Integrate(x, mesh, definedon=mesh.Materials("^" + re.escape(m) + "$")) / vol[m]
            first[m] = xm < X / 2
    v_p = sum(v for m, v in vol.items() if m.startswith("ringp") and first[m])
    v_s = sum(v for m, v in vol.items() if m.startswith("rings") and first[m])
    v_c = vol.get("core", 0.0)
    q_p, q_s = st["P_primary"] / v_p, st["P_secondary"] / v_s
    q_c = st["P_core"] / v_c if v_c else 0.0
    qcf = CoefficientFunction([(q_p if first[m] else 0.0) if m.startswith("ringp")
                               else (q_s if first[m] else 0.0) if m.startswith("rings")
                               else q_c if m == "core" else 0.0 for m in dom_mats])

    # --- heat transfer coefficients (the column inside the winding: duct)
    in_duct = 0
    for xc in cols:
        in_duct = in_duct + IfPos(geo["cw"] / 2 + 1e-4 - abs_cf(x - xc), 1, 0) * \
            IfPos(y - env["y0"], 1, 0) * IfPos(env["y1"] - y, 1, 0)
    h_core_v = IfPos(in_duct - 0.5, h["duct"], h["core_v"])
    hcf = mesh.BoundaryCF({c: (h_core_v if c == "core_v" else h[c]) for c in found}, default=0)

    fes = H1(mesh, order=int(st["fem_order"]))
    u, v = fes.TnT()
    a = BilinearForm(fes, symmetric=True)
    a += (kcf * grad(u)) * grad(v) * dx
    a += hcf * u * v * ds
    f = LinearForm(fes)
    f += qcf * v * dx
    f += hcf * Ta * v * ds
    gfu = GridFunction(fes)
    print(f"Solving ({fes.ndof} unknowns, order {st['fem_order']})...")
    t2 = time.time()
    SetNumThreads(os.cpu_count() or 4)
    with TaskManager():
        pre = Preconditioner(a, "bddc")
        try:
            a.Assemble()
        except Exception as exc:  # noqa: BLE001 -- NgException
            if "alloc" in str(exc).lower():
                raise MemoryError(
                    f"not enough memory for {fes.ndof} unknowns: increase the mesh sizes or use "
                    "element order 1") from None
            raise
        f.Assemble()
        gfu.vec[:] = Ta
        solvers.CG(mat=a.mat, pre=pre.mat, rhs=f.vec, sol=gfu.vec, tol=1e-11, maxsteps=5000,
                   printrates=False, initialize=False)
    print(f"  solved in {time.time() - t2:.0f} s")

    # --- results
    nv = mesh.nv
    Tv = np.array(gfu.vec)[:nv]
    el3 = ngmesh.Elements3D().NumPy()
    tet = el3["nodes"][:, :4].astype(np.int64) - 1
    eidx = el3["index"].astype(np.int64)

    def region_vertices(pred):
        ids = [i + 1 for i, m in enumerate(mats) if pred(m)]
        sel = np.isin(eidx, ids)
        return np.unique(tet[sel].ravel())

    def summary(pred, label):
        ms = [m for m in set(dom_mats) if pred(m)]
        V = sum(vol[m] for m in ms)
        Tm = sum(Integrate(gfu, mesh, definedon=mesh.Materials("^" + re.escape(m) + "$")) for m in ms) / V
        vids = region_vertices(pred)
        k = vids[np.argmax(Tv[vids])]
        p = pts[k]
        print(f"  {label:<10} mean {Tm:8.2f} C   hot spot {Tv[k]:8.2f} C at "
              f"({p[0] * 1e3:.1f}, {p[1] * 1e3:.1f}, {p[2] * 1e3:.1f}) mm")
        return {"T_mean": Tm, "T_hot": float(Tv[k]), "hot_xyz_mm": [float(c * 1e3) for c in p]}

    out = {"settings": st, "elements": ngmesh.ne, "ndof": fes.ndof,
           "time_s": time.time() - t0, "step": step}
    print("Results:")
    out["primary"] = summary(lambda m: m.startswith("ringp") and first.get(m, False), "primary")
    out["secondary"] = summary(lambda m: m.startswith("rings") and first.get(m, False), "secondary")
    out["core"] = summary(lambda m: m == "core", "core")
    turns = []
    for m in sorted(set(dom_mats), key=lambda s: [int(c) if c.isdigit() else c for c in re.split(r"(\d+)", s)]):
        if not (m.startswith("ringp") or m.startswith("rings")):
            continue
        reg = mesh.Materials("^" + re.escape(m) + "$")
        V = vol[m]
        c = [Integrate(cf, mesh, definedon=reg) / V for cf in (x, y, z)]
        xc = cols[-1] if (len(cols) > 1 and c[0] > X / 2) else cols[0]
        s_mid = float(Integrate(offset_cf(geo, xc), mesh, definedon=reg) / V)
        vids = region_vertices(lambda mm, m=m: mm == m)
        turns.append({"name": m, "winding": "p" if m.startswith("ringp") else "s",
                      "T_mean": Integrate(gfu, mesh, definedon=reg) / V,
                      "T_hot": float(Tv[vids].max()), "s_mid_m": s_mid, "y_mid_m": float(c[1]),
                      "column_x_m": xc})
    out["turns"] = turns
    q_out = {c: Integrate((h_core_v if c == "core_v" else h[c]) * (gfu - Ta), mesh,
                          definedon=mesh.Boundaries("^" + c + "$")) for c in found}
    out["Q_out_W"] = q_out
    out["power_in_W"] = st["P_primary"] + st["P_secondary"] + st["P_core"]
    out["power_out_W"] = float(sum(q_out.values()))
    print(f"Power in {out['power_in_W']:.3f} W, out through the faces {out['power_out_W']:.3f} W")
    if vtk:
        path = os.path.splitext(output_path or tm.fem_result_path())[0]
        VTKOutput(mesh, coefs=[gfu], names=["T"], filename=path, subdivision=0).Do()
        print(f"Saved {path}.vtu")
    output_path = output_path or tm.fem_result_path()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)
    print(f"Saved {output_path} ({time.time() - t0:.0f} s in all)")
    return out


def abs_cf(cf):
    return IfPos(cf, cf, -cf)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--input", default=None)
    ap.add_argument("--output", default=None, help="result file (default: <project>/thermal/thermal_fem_result.json)")
    ap.add_argument("--vtk", action="store_true", help="also save the temperature field as .vtu (ParaView)")
    ap.add_argument("--no-pause", action="store_true")
    args = ap.parse_args()
    try:
        main(args.input, args.vtk, args.output)
    finally:
        if not args.no_pause:
            try:
                input("\nPress Enter to close...")
            except (EOFError, KeyboardInterrupt):
                pass
