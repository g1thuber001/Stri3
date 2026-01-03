# run_dynamic_implicit.py
"""
Assemble K, M, read load vector from Abaqus-like *.mtx (global DOF index + value),
read amplitude table from Excel (time, scale factor), apply Dirichlet BCs (elimination),
and run linear implicit dynamics (HHT).

Outputs are CSV (faster than Excel).
"""

import numpy as np
import pandas as pd

from planestress import (
    project_to_local_2d,
    cst_membrane_stiffness,
    compute_transform_matrices,
    compute_triangle_geom_2d,
)
from bending import (
    build_all_H_symbolic,
    bending_constitutive_matrix,
    bending_element_stiffness_local,
    add_drilling_stiffness_local,
)
from boundary_condition import build_fixed_dofs
from mass import assemble_global_lumped_mass_diag
from implicit_dynamics import piecewise_linear_amplitude, solve_linear_dynamic_hht
from solver import nodal_table


def read_abaqus_mesh(filename: str):
    """Read *NODE and *ELEMENT, TYPE=STRI3 from an Abaqus .inp mesh."""
    node_coords = {}
    elements = []
    mode = None

    with open(filename, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if (not line) or line.startswith("**"):
                continue

            u = line.upper()
            if u.startswith("*NODE"):
                mode = "node"
                continue
            if u.startswith("*ELEMENT") and "STRI3" in u:
                mode = "elem"
                continue
            if line.startswith("*"):
                mode = None
                continue

            if mode == "node":
                parts = [p.strip() for p in line.split(",")]
                nid = int(parts[0])
                node_coords[nid] = np.array(
                    [float(parts[1]), float(parts[2]), float(parts[3])], dtype=float
                )
            elif mode == "elem":
                parts = [p.strip() for p in line.split(",")]
                eid = int(parts[0])
                conn = [int(parts[1]), int(parts[2]), int(parts[3])]
                elements.append((eid, conn))

    return node_coords, elements


def read_cload_vector_from_mtx_like(filename: str, ndof: int) -> np.ndarray:
    """
    Read Abaqus-like CLOAD export file that looks like:
        ** Assembled nodal loads
        *CLOAD, REAL
        1  3.362675800373347e+04
        2  1.671722963301059e+03
        ...
    Here the first column is the *global DOF number* (1-based), second is value.
    Returns P_base of length ndof.
    """
    P = np.zeros(ndof, dtype=float)

    with open(filename, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            s = line.strip()
            if (not s) or s.startswith("*") or s.startswith("**"):
                continue
            parts = s.split()
            if len(parts) < 2:
                continue
            try:
                dof_id = int(parts[0])
                val = float(parts[1])
            except ValueError:
                continue

            if 1 <= dof_id <= ndof:
                P[dof_id - 1] = val
            # else: ignore out-of-range

    return P


def read_amplitude_table_from_excel(
    xlsx_file: str,
    sheet_name=0,
    time_col=0,
    factor_col=1,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Excel table: column1=time, column2=factor (scale multiplier).
    Your uploaded table has no header -> we use header=None.
    """
    df = pd.read_excel(xlsx_file, sheet_name=sheet_name, header=None)

    # pick columns, coerce to numeric, drop NaNs
    t = pd.to_numeric(df.iloc[:, time_col], errors="coerce")
    a = pd.to_numeric(df.iloc[:, factor_col], errors="coerce")
    ok = t.notna() & a.notna()
    t = t[ok].to_numpy(dtype=float)
    a = a[ok].to_numpy(dtype=float)

    # sort by time just in case
    order = np.argsort(t)
    t = t[order]
    a = a[order]

    # remove duplicates in time (keep last)
    # (optional, but avoids issues if Excel has repeated times)
    _, idx_last = np.unique(t, return_index=True)
    # unique returns first; so we do a safe approach:
    # keep all, but compress if duplicates exist
    # If you don't have duplicates, this does nothing.
    if len(idx_last) != len(t):
        # keep last occurrence
        uniq_times = {}
        for ti, ai in zip(t, a):
            uniq_times[ti] = ai
        t = np.array(sorted(uniq_times.keys()), dtype=float)
        a = np.array([uniq_times[ti] for ti in t], dtype=float)

    return t, a


def assemble_Ke_from_Km_Kb(Km, Kb, T, E, nu, t, A_e, coords2d, drilling_factor=1.0):
    Ke_local = np.zeros((18, 18), dtype=float)

    # 1) membrane -> u,v
    m_dofs = [0, 1, 6, 7, 12, 13]
    for i in range(3):
        for j in range(3):
            Ke_local[
                m_dofs[2 * i] : m_dofs[2 * i] + 2,
                m_dofs[2 * j] : m_dofs[2 * j] + 2,
            ] = Km[2 * i : 2 * i + 2, 2 * j : 2 * j + 2]

    # 2) bending -> w,thx,thy
    b_dofs = [2, 3, 4, 8, 9, 10, 14, 15, 16]
    for i in range(3):
        for j in range(3):
            Ke_local[
                b_dofs[3 * i] : b_dofs[3 * i] + 3,
                b_dofs[3 * j] : b_dofs[3 * j] + 3,
            ] = Kb[3 * i : 3 * i + 3, 3 * j : 3 * j + 3]

    # 3) drilling
    Ke_local = add_drilling_stiffness_local(
        Ke_local,
        E=E,
        nu=nu,
        t=t,
        A_e=A_e,
        coords2d=coords2d,
        drilling_factor=drilling_factor,
    )

    # 4) rotate to global
    return T @ Ke_local @ T.T


if __name__ == "__main__":
    # ---------------- user settings ----------------
    E = 200000.0
    nu = 0.33
    t = 1.0
    rho = 2.4E-09
    drilling_factor = 0.2

    # --- files (改这里) ---
    mesh_file = "final_yz_node.inp"
    load_mtx_file = "final_yz_node_LOAD1.mtx"   # 你上传的那个
    amp_xlsx_file = "工作簿.xlsx"               # 你上传的那个
    amp_sheet = 0                                # Sheet1 -> 0

    # --- time integration ---
    dt = 1.0
    alpha = -0.05  # Abaqus HHT-TF default-like (numerical damping)

    # --- output ---
    CSV_DELIM = ","  # csv分隔符
    OUT_NODE_HISTORY = "dynimp_node1_history.csv"
    OUT_LAST_BY_NODE = "dynimp_displacement_last_by_node.csv"

    # ---------------- read mesh ----------------
    node_coords, elements = read_abaqus_mesh(mesh_file)
    node_ids = sorted(node_coords.keys())
    nnode = len(node_ids)
    ndof = 6 * nnode
    id2idx = {nid: i for i, nid in enumerate(node_ids)}

    # ---------------- read amplitude from Excel ----------------
    t_pts, a_vals = read_amplitude_table_from_excel(
        amp_xlsx_file, sheet_name=amp_sheet, time_col=0, factor_col=1
    )

    # total_time：建议取幅值表最后一个时间（避免表到10s但你写total_time=9.0这种不一致）
    total_time = float(t_pts[-1])

    # build amp(t)
    amp = piecewise_linear_amplitude(t_pts.tolist(), a_vals.tolist())

    # ---------------- assemble stiffness K ----------------
    H_dict, symbols = build_all_H_symbolic()
    D_b = bending_constitutive_matrix(E, nu, t)

    K_global = np.zeros((ndof, ndof), dtype=float)

    ne = len(elements)
    for eidx, (_, conn) in enumerate(elements, 1):
        if eidx == 1 or eidx % 100 == 0 or eidx == ne:
            print(f"[ASSEMBLE] elem {eidx}/{ne}", flush=True)

        n1, n2, n3 = conn
        X1, X2, X3 = node_coords[n1], node_coords[n2], node_coords[n3]

        coords2d = project_to_local_2d(X1, X2, X3)
        A_e, _, _ = compute_triangle_geom_2d(coords2d)
        _, _, T = compute_transform_matrices(X1, X2, X3)

        Km = cst_membrane_stiffness(X1, X2, X3, E, nu, t)
        Kb = bending_element_stiffness_local(X1, X2, X3, H_dict, symbols, D_b)
        Ke = assemble_Ke_from_Km_Kb(Km, Kb, T, E, nu, t, A_e, coords2d, drilling_factor)

        elem_dofs = []
        for nid in conn:
            base = 6 * id2idx[nid]
            elem_dofs.extend([base + k for k in range(6)])
        elem_dofs = np.asarray(elem_dofs, dtype=int)

        K_global[np.ix_(elem_dofs, elem_dofs)] += Ke

    # ---------------- assemble mass (lumped diag) ----------------
    M_diag = assemble_global_lumped_mass_diag(
        node_coords=node_coords,
        elements=elements,
        node_ids=node_ids,
        id2idx=id2idx,
        rho=rho,
        t=t,
        include_rotary=True,
    )

    # ---------------- base load vector from mtx ----------------
    # P(t) = amp(t) * P_base
    P_base = read_cload_vector_from_mtx_like(load_mtx_file, ndof=ndof)

    # ---------------- BC: fix nodes (改这里) ----------------
    fixed_nodes = [
        4, 8, 19, 20, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113,
        114, 115, 116, 117, 118, 119, 120, 121, 122, 123, 124, 125, 149, 150,
        151, 152, 153, 154, 253, 254, 255, 256, 257, 258, 259, 260, 261, 262,
        263, 264, 265, 596, 597, 598, 599, 600, 601, 602, 603, 604, 605, 606,
        607, 608, 609, 610, 611, 612, 613, 614, 615, 616, 617, 618, 619, 620,
        621, 622, 623, 624, 625, 626, 627, 628, 629, 630, 631, 632, 633, 634,
        635, 636, 637, 638, 639, 640, 641, 642, 643, 644, 645, 646, 647, 648,
        649, 650, 651, 652, 653, 654, 655, 656, 657, 658, 659, 660, 661, 662,
        663, 664, 665, 666, 667, 1223, 1224, 1225, 1226, 1227, 1228, 1229,
        1230, 1231, 1232, 1233,
    ]
    fixed_dof_numbers = [1, 2, 3, 4, 5, 6]
    fixed_dofs = build_fixed_dofs(fixed_nodes, fixed_dof_numbers, id2idx)

    # ---------------- run implicit dynamics ----------------
    t_hist, u_hist = solve_linear_dynamic_hht(
        K=K_global,
        M_diag=M_diag,
        P_base=P_base,
        fixed_dofs=fixed_dofs,
        total_time=total_time,
        dt=dt,
        amp=amp,
        alpha=alpha,
        u0=None,
        v0=None,
        store_every=1,
        progress_every=1,  # dt=0.01时：200步=2秒打印一次
        progress_prefix="[DYN-IMP]",
    )

    # ---------------- export results (CSV, faster than Excel) ----------------
    # A) node 1 history (6 dofs) + time
    node1 = 1
    i = id2idx[node1]
    cols = ["U1", "U2", "U3", "UR1", "UR2", "UR3"]
    u1_hist = u_hist[:, 6 * i : 6 * i + 6]

    df_node1 = pd.DataFrame(u1_hist, columns=cols)
    df_node1.insert(0, "time", t_hist)
    df_node1.to_csv(OUT_NODE_HISTORY, index=False, sep=CSV_DELIM, float_format="%.12E")

    # B) last-step displacements by node (nnode x 6)
    u_last = u_hist[-1, :]
    Xnodal, cols = nodal_table(u_last, node_ids=node_ids, id2idx=id2idx, abaqus_names=True)
    df_last = pd.DataFrame(Xnodal, index=node_ids, columns=cols)
    df_last.index.name = "node_id"
    df_last.to_csv(OUT_LAST_BY_NODE, sep=CSV_DELIM, float_format="%.12E")

    print(f"Wrote {OUT_NODE_HISTORY} and {OUT_LAST_BY_NODE}")
