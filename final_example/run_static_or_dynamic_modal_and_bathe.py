# run_static_or_dynamic_input.py
import numpy as np
import pandas as pd
import re
import os
import sys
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
from boundary_condition import build_fixed_dofs, apply_dirichlet_full
from load import create_load_vector, add_nodal_load
from solver import solve_displacements, nodal_table
from mass import assemble_global_lumped_mass_diag, diag_to_full_matrix
from read import read_abaqus_mesh, read_abaqus_load_mtx

from implicit_dynamics import piecewise_linear_amplitude, solve_linear_dynamic_hht
from dynamic_bathe import NovelCompositeSubstepAlgorithm

#边界条件，需要配置
FIXED_NODES = [
    2,  3, 12, 13, 14, 15, 16, 17, 18, 19, 20
]

FIXED_DOF_NUMBERS = [1, 2, 3, 4, 5, 6]


def assemble_Ke_from_Km_Kb(Km, Kb, T, E, nu, t, A_e, coords2d, drilling_factor=1.0):
    Ke_local = np.zeros((18, 18), dtype=float)

    #1) Km平面应力 u,v
    m_dofs = [0, 1, 6, 7, 12, 13]  # [u1,v1,u2,v2,u3,v3]在矩阵中的位置
    for i in range(3):
        for j in range(3):
            Km_ij = Km[2 * i : 2 * i + 2, 2 * j : 2 * j + 2]
            r0 = m_dofs[2 * i]
            c0 = m_dofs[2 * j]
            Ke_local[r0 : r0 + 2, c0 : c0 + 2] = Km_ij

    #2) Kb弯曲应力w,thx,thy
    b_dofs = [2, 3, 4, 8, 9, 10, 14, 15, 16]  # 在矩阵中的位置
    for i in range(3):
        for j in range(3):
            Kb_ij = Kb[3 * i : 3 * i + 3, 3 * j : 3 * j + 3]
            r0 = b_dofs[3 * i]
            c0 = b_dofs[3 * j]
            Ke_local[r0 : r0 + 3, c0 : c0 + 3] = Kb_ij

    #3)钻孔刚度
    Ke_local = add_drilling_stiffness_local(
        Ke_local,
        E=E,
        nu=nu,
        t=t,
        A_e=A_e,
        coords2d=coords2d,
        drilling_factor=drilling_factor,
    )

    #4)旋转
    Ke_global = T @ Ke_local @ T.T
    return Ke_global


def export_matrix_head_csv(A, N, out_csv, fmt="%.6E", delim=",", add_header_index=False):
    n = min(N, A.shape[0], A.shape[1])
    sub = A[:n, :n]
    if not add_header_index:
        np.savetxt(out_csv, sub, delimiter=delim, fmt=fmt)
    else:
        idx = np.arange(1, n + 1)
        df = pd.DataFrame(sub, index=idx, columns=idx)
        df.to_csv(out_csv, float_format=fmt, sep=delim, index=True, header=True)


def export_vector_head_csv(v, N, out_csv, fmt="%.6E", delim=",", add_index=False):
    n = min(N, v.shape[0])
    sub = v[:n]
    if not add_index:
        np.savetxt(out_csv, sub.reshape(-1, 1), delimiter=delim, fmt=fmt)
    else:
        idx = np.arange(1, n + 1)
        df = pd.DataFrame(sub, index=idx, columns=["val"])
        df.to_csv(out_csv, float_format=fmt, sep=delim, index=True, header=True)


def read_cload_vector_from_mtx_like(filename: str, ndof: int) -> np.ndarray:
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
    return P


def read_amplitude_table_from_excel(
    xlsx_file: str,
    sheet_name=0,
    time_col=0,
    factor_col=1,
) -> tuple[np.ndarray, np.ndarray]:
    df = pd.read_excel(xlsx_file, sheet_name=sheet_name, header=None)
    t = pd.to_numeric(df.iloc[:, time_col], errors="coerce")
    a = pd.to_numeric(df.iloc[:, factor_col], errors="coerce")
    ok = t.notna() & a.notna()
    t = t[ok].to_numpy(dtype=float)
    a = a[ok].to_numpy(dtype=float)

    order = np.argsort(t)
    t = t[order]
    a = a[order]

    if len(t) > 0:
        uniq_times = {}
        for ti, ai in zip(t, a):
            uniq_times[ti] = ai
        t = np.array(sorted(uniq_times.keys()), dtype=float)
        a = np.array([uniq_times[ti] for ti in t], dtype=float)
    return t, a


def assemble_global_K(
    node_coords,
    elements,
    node_ids,
    id2idx,
    E,
    nu,
    t,
    drilling_factor,
    progress=False,
    progress_every=100,
    progress_prefix="[ASSEMBLE]",
):
    nnode = len(node_ids)
    ndof = 6 * nnode

    H_dict, symbols = build_all_H_symbolic()
    D_b = bending_constitutive_matrix(E, nu, t)

    K_global = np.zeros((ndof, ndof), dtype=float)

    ne = len(elements)
    for eidx, (_, conn) in enumerate(elements, 1):
        if progress and (eidx == 1 or eidx % progress_every == 0 or eidx == ne):
            print(f"{progress_prefix} elem {eidx}/{ne}", flush=True)

        n1, n2, n3 = conn
        X1, X2, X3 = node_coords[n1], node_coords[n2], node_coords[n3]

        coords2d = project_to_local_2d(X1, X2, X3)
        A_e, _, _ = compute_triangle_geom_2d(coords2d)
        _, _, T = compute_transform_matrices(X1, X2, X3)

        Km_local = cst_membrane_stiffness(X1, X2, X3, E, nu, t)
        Kb_local = bending_element_stiffness_local(X1, X2, X3, H_dict, symbols, D_b)

        Ke_elem = assemble_Ke_from_Km_Kb(
            Km_local,
            Kb_local,
            T,
            E,
            nu,
            t,
            A_e=A_e,
            coords2d=coords2d,
            drilling_factor=drilling_factor,
        )

        elem_dofs = []
        for nid in conn:
            base = 6 * id2idx[nid]
            elem_dofs.extend([base + k for k in range(6)])
        elem_dofs = np.array(elem_dofs, dtype=int)

        K_global[np.ix_(elem_dofs, elem_dofs)] += Ke_elem

    return K_global



def assemble_global_K_sparse(
    node_coords,
    elements,
    node_ids,
    id2idx,
    E,
    nu,
    t,
    drilling_factor,
    progress=False,
    progress_every=100,
    progress_prefix="[MODAL][ASSEMBLE]",
):
    """装配全局刚度矩阵K（稀疏COO→CSR）。

    目的：仅用于模态分析分支，避免 ndof×ndof 稠密矩阵初始化导致的卡顿/内存占用。
    求解阶段保持与 modal_analysis2 一致：对自由自由度子块转为 dense 后调用 scipy.linalg.eigh。
    """
    import scipy.sparse as sp

    nnode = len(node_ids)
    ndof = 6 * nnode

    H_dict, symbols = build_all_H_symbolic()
    D_b = bending_constitutive_matrix(E, nu, t)

    rows = []
    cols = []
    data = []

    ne = len(elements)
    for eidx, (_, conn) in enumerate(elements, 1):
        if progress and (eidx == 1 or eidx % progress_every == 0 or eidx == ne):
            print(f"{progress_prefix} elem {eidx}/{ne}", flush=True)

        if len(conn) != 3:
            raise ValueError(f"仅支持三角形壳单元(3节点)，但遇到 conn={conn}")

        n1, n2, n3 = conn
        i1 = id2idx[n1]
        i2 = id2idx[n2]
        i3 = id2idx[n3]

        X1 = np.asarray(node_coords[n1], dtype=float)
        X2 = np.asarray(node_coords[n2], dtype=float)
        X3 = np.asarray(node_coords[n3], dtype=float)

        coords2d = project_to_local_2d(X1, X2, X3)
        A_e, _, _ = compute_triangle_geom_2d(coords2d)
        _, _, T = compute_transform_matrices(X1, X2, X3)

        Km_local = cst_membrane_stiffness(X1, X2, X3, E, nu, t)
        Kb_local = bending_element_stiffness_local(X1, X2, X3, H_dict, symbols, D_b)

        Ke_elem = assemble_Ke_from_Km_Kb(
            Km_local,
            Kb_local,
            T,
            E,
            nu,
            t,
            A_e=A_e,
            coords2d=coords2d,
            drilling_factor=drilling_factor,
        )

        # 3节点壳单元，每节点6DOF，总18DOF
        elem_dofs = np.array(
            [
                6 * i1 + 0, 6 * i1 + 1, 6 * i1 + 2, 6 * i1 + 3, 6 * i1 + 4, 6 * i1 + 5,
                6 * i2 + 0, 6 * i2 + 1, 6 * i2 + 2, 6 * i2 + 3, 6 * i2 + 4, 6 * i2 + 5,
                6 * i3 + 0, 6 * i3 + 1, 6 * i3 + 2, 6 * i3 + 3, 6 * i3 + 4, 6 * i3 + 5,
            ],
            dtype=int,
        )

        ii, jj = np.nonzero(Ke_elem)
        rows.extend(elem_dofs[ii].tolist())
        cols.extend(elem_dofs[jj].tolist())
        data.extend(Ke_elem[ii, jj].astype(float).tolist())

    K = sp.coo_matrix((data, (rows, cols)), shape=(ndof, ndof)).tocsr()
    # 保守起见：确保对称
    K = (K + K.T) * 0.5
    return K

def run_static(
    mesh_file: str,
    load_file: str,
    E: float,
    nu: float,
    t: float,
    drilling_factor: float,
    fixed_nodes: list[int],
    fixed_dof_numbers: list[int],
    EXPORT_TO_CSV: bool,
    EXPORT_HEAD_N: int,
    CSV_DELIM: str,
    export_mass: bool,
    rho: float,
):
    node_coords, elements = read_abaqus_mesh(mesh_file)

    node_ids = sorted(node_coords.keys())
    nnode = len(node_ids)
    ndof = 6 * nnode
    id2idx = {nid: i for i, nid in enumerate(node_ids)}
    index = np.arange(1, ndof + 1)

    K_global = assemble_global_K(
        node_coords=node_coords,
        elements=elements,
        node_ids=node_ids,
        id2idx=id2idx,
        E=E,
        nu=nu,
        t=t,
        drilling_factor=drilling_factor,
        progress=True,
        progress_every=100,
        progress_prefix="[STATIC][ASSEMBLE]",
    )
    print("全局刚度矩阵 K_global 维度:", K_global.shape)

    if EXPORT_TO_CSV:
        export_matrix_head_csv(
            K_global,
            EXPORT_HEAD_N,
            out_csv=f"noBC_head{EXPORT_HEAD_N}.csv",
            fmt="%.6E",
            delim=CSV_DELIM,
            add_header_index=False,
        )
        print(f"已写入: noBC_head{EXPORT_HEAD_N}.csv")

    # 静载：只需要载荷文件
    P_global = read_abaqus_load_mtx(load_file, nnode=nnode, id2idx=id2idx, tol=0.0)

    dfP = pd.DataFrame(P_global, index=index, columns=["P"])
    dfP.to_excel("load_noBC.xlsx", sheet_name="P", float_format="%.6E")
    print("已写入: load_noBC.xlsx")

    fixed_dofs = build_fixed_dofs(fixed_nodes, fixed_dof_numbers, id2idx)

    K_bc, _P_bc = apply_dirichlet_full(
        K_global,
        P=P_global,
        fixed_dofs=fixed_dofs,
        values=0.0,
        method="abaqus",
        penalty_value=1e36,
        overwrite_diag=True,
    )

    if EXPORT_TO_CSV:
        export_matrix_head_csv(
            K_bc,
            EXPORT_HEAD_N,
            out_csv=f"withBC_head{EXPORT_HEAD_N}.csv",
            fmt="%.6E",
            delim=CSV_DELIM,
            add_header_index=False,
        )
        print(f"已写入: withBC_head{EXPORT_HEAD_N}.csv")

    if export_mass:
        M_diag = assemble_global_lumped_mass_diag(
            node_coords=node_coords,
            elements=elements,
            node_ids=node_ids,
            id2idx=id2idx,
            rho=rho,
            t=t,
            include_rotary=True,
        )
        dfMdiag = pd.DataFrame(M_diag, index=index, columns=["M_diag"])
        dfMdiag.to_excel("mass_diag.xlsx", sheet_name="Mdiag", float_format="%.12E")
        print("已写入: mass_diag.xlsx")

    x = solve_displacements(
        K_global,
        P_global,
        fixed_dofs=fixed_dofs,
        values=0.0,
    )

    dfx = pd.DataFrame(x, index=index, columns=["x"])
    dfx.to_excel("displacement_vector.xlsx", sheet_name="x", float_format="%.12E")
    print("已写入: displacement_vector.xlsx")

    Xnodal, cols = nodal_table(x, node_ids=node_ids, id2idx=id2idx, abaqus_names=True)
    dfnode = pd.DataFrame(Xnodal, index=node_ids, columns=cols)
    dfnode.to_excel("displacement_by_node.xlsx", sheet_name="U", float_format="%.12E")
    print("已写入: displacement_by_node.xlsx")


def run_dynamic_implicit(
    mesh_file: str,
    load_mtx_file: str,
    amp_xlsx_file: str | None,
    amp_sheet: int,
    E: float,
    nu: float,
    t: float,
    rho: float,
    drilling_factor: float,
    fixed_nodes: list[int],
    fixed_dof_numbers: list[int],
    dt: float,
    alpha: float,
    CSV_DELIM: str,
    OUT_NODE_HISTORY: str,
    OUT_LAST_BY_NODE: str,
    EXPORT_FIELD_EVERY: int,     #每隔多少步导出一次全场
    OUT_FIELD_DIR: str,          #输出文件夹
    INCLUDE_LAST: bool = True,   #强制包含最后一步
):

    node_coords, elements = read_abaqus_mesh(mesh_file)
    node_ids = sorted(node_coords.keys())
    nnode = len(node_ids)
    ndof = 6 * nnode
    id2idx = {nid: i for i, nid in enumerate(node_ids)}

    # amplitude
    if amp_xlsx_file:
        t_pts, a_vals = read_amplitude_table_from_excel(
            amp_xlsx_file, sheet_name=amp_sheet, time_col=0, factor_col=1
        )
        if len(t_pts) == 0:
            raise ValueError("Amplitude Excel读取为空：请检查工作表/列索引。")
        total_time = float(t_pts[-1])
        amp = piecewise_linear_amplitude(t_pts.tolist(), a_vals.tolist())
    else:
        # 没有幅值表：默认 amp(t)=1
        total_time = dt
        amp = (lambda _t: 1.0)

    K_global = assemble_global_K(
        node_coords=node_coords,
        elements=elements,
        node_ids=node_ids,
        id2idx=id2idx,
        E=E,
        nu=nu,
        t=t,
        drilling_factor=drilling_factor,
        progress=True,
        progress_every=100,
        progress_prefix="[DYN-IMP][ASSEMBLE]",
    )

    M_diag = assemble_global_lumped_mass_diag(
        node_coords=node_coords,
        elements=elements,
        node_ids=node_ids,
        id2idx=id2idx,
        rho=rho,
        t=t,
        include_rotary=True,
    )

    P_base = read_cload_vector_from_mtx_like(load_mtx_file, ndof=ndof)

    fixed_dofs = build_fixed_dofs(fixed_nodes, fixed_dof_numbers, id2idx)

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
        progress_every=1,
        progress_prefix="[DYN-IMP]",
    )

    node1 = 1
    i = id2idx[node1]
    cols = ["U1", "U2", "U3", "UR1", "UR2", "UR3"]
    u1_hist = u_hist[:, 6 * i : 6 * i + 6]

    df_node1 = pd.DataFrame(u1_hist, columns=cols)
    df_node1.insert(0, "time", t_hist)
    df_node1.to_csv(OUT_NODE_HISTORY, index=False, sep=CSV_DELIM, float_format="%.12E")

    u_last = u_hist[-1, :]
    Xnodal, cols = nodal_table(u_last, node_ids=node_ids, id2idx=id2idx, abaqus_names=True)
    df_last = pd.DataFrame(Xnodal, index=node_ids, columns=cols)
    df_last.index.name = "node_id"
    df_last.to_csv(OUT_LAST_BY_NODE, sep=CSV_DELIM, float_format="%.12E")

    print(f"Wrote {OUT_NODE_HISTORY} and {OUT_LAST_BY_NODE}")

    #全场抽样输出（按步长 + 强制最后一步）
    if EXPORT_FIELD_EVERY is None or EXPORT_FIELD_EVERY <= 0:
        EXPORT_FIELD_EVERY = 1  # 防呆：<=0 就当每步都导出

    os.makedirs(OUT_FIELD_DIR, exist_ok=True)

    nstep = len(t_hist)
    selected = set(range(0, nstep, EXPORT_FIELD_EVERY))
    if INCLUDE_LAST:
        selected.add(nstep - 1)

    selected = sorted(selected)

    manifest_rows = []
    for it in selected:
        u_it = u_hist[it, :]
        Xnodal_it, cols_it = nodal_table(u_it, node_ids=node_ids, id2idx=id2idx, abaqus_names=True)
        df_it = pd.DataFrame(Xnodal_it, index=node_ids, columns=cols_it)
        df_it.index.name = "node_id"

        tcur = t_hist[it]
        fname = f"U_step{it:06d}_t{tcur:.6E}.csv"
        fpath = os.path.join(OUT_FIELD_DIR, fname)
        df_it.to_csv(fpath, sep=CSV_DELIM, float_format="%.12E")

        manifest_rows.append({"step": it, "time": tcur, "file": fname})

    # 写一个索引清单，方便后处理批量读取
    df_manifest = pd.DataFrame(manifest_rows)
    df_manifest.to_csv(os.path.join(OUT_FIELD_DIR, "index.csv"),
                       index=False, sep=CSV_DELIM, float_format="%.12E")

    print(f"[DYN-IMP] Exported {len(selected)} full-field snapshots to folder: {OUT_FIELD_DIR}")


def run_modal(
    mesh_file: str,
    E: float,
    nu: float,
    t: float,
    drilling_factor: float,
    fixed_nodes: list[int],
    fixed_dof_numbers: list[int],
    num_modes: int,
    rho: float,
    out_dir: str,
    out_prefix: str,
    progress: bool = True,
):
    """模态分析：稀疏装配K，dense eigh 求解（与 modal_analysis2 一致）。"""
    from scipy.linalg import eigh

    # 读取网格（与 run_static/run_dynamic 同一来源），不复用其分支变量，避免影响其他部分
    node_coords, elements = read_abaqus_mesh(mesh_file)
    node_ids = sorted(node_coords.keys())
    nnode = len(node_ids)
    ndof = 6 * nnode
    id2idx = {nid: i for i, nid in enumerate(node_ids)}

    # 装配稀疏K
    K_sparse = assemble_global_K_sparse(
        node_coords=node_coords,
        elements=elements,
        node_ids=node_ids,
        id2idx=id2idx,
        E=E,
        nu=nu,
        t=t,
        drilling_factor=drilling_factor,
        progress=progress,
        progress_every=100,
        progress_prefix="[MODAL][ASSEMBLE]",
    )

    # 集中质量对角
    print("[MODAL][MASS] assembling lumped mass diagonal ...", flush=True)
    M_diag = assemble_global_lumped_mass_diag(
        node_coords=node_coords,
        elements=elements,
        node_ids=node_ids,
        id2idx=id2idx,
        rho=rho,
        t=t,
        include_rotary=True,
    )

    # 边界条件：仅用于构造自由DOF集合
    fixed_dofs = build_fixed_dofs(fixed_nodes, fixed_dof_numbers, id2idx)
    fixed_dofs = np.asarray(sorted(set(fixed_dofs)), dtype=int)
    all_dofs = np.arange(ndof, dtype=int)
    free_dofs = np.setdiff1d(all_dofs, fixed_dofs, assume_unique=False)
    if free_dofs.size == 0:
        raise ValueError("自由自由度为空：请检查 FIXED_NODES / FIXED_DOF_NUMBERS")

    # 自由自由度子块（转dense求解）
    print("[MODAL] slicing K_ff/M_ff and converting to dense ...", flush=True)
    K_ff = K_sparse[free_dofs][:, free_dofs].toarray()
    M_ff = np.diag(M_diag[free_dofs].astype(float))

    # 求解广义特征值问题
    print("[MODAL] solving eigenproblem with scipy.linalg.eigh ...", flush=True)
    evals, evecs = eigh(K_ff, M_ff)

    # 过滤数值上非正的特征值（刚体模态/数值噪声）
    mask = evals > 1e-12
    evals = evals[mask]
    evecs = evecs[:, mask]
    if evals.size == 0:
        raise ValueError("未得到正特征值（可能约束不足导致刚体模态占主导）。")

    # 排序并截取前 num_modes
    idx = np.argsort(evals)
    evals = evals[idx]
    evecs = evecs[:, idx]
    nm = min(num_modes, evals.size)
    evals = evals[:nm]
    Phi = evecs[:, :nm]

    omegas = np.sqrt(evals)
    freqs = omegas / (2.0 * np.pi)

    os.makedirs(out_dir, exist_ok=True)

    # 1) 频率表
    df = pd.DataFrame({
        "mode": np.arange(1, nm + 1),
        "lambda": evals,
        "omega_rad_s": omegas,
        "freq_hz": freqs,
        "period_s": 1.0 / np.where(freqs > 0, freqs, np.nan),
    })
    df.to_csv(os.path.join(out_dir, f"{out_prefix}_modal_summary.csv"), index=False)
    try:
        df.to_excel(os.path.join(out_dir, f"{out_prefix}_modal_summary.xlsx"), index=False)
    except Exception:
        pass

    # 2) 有效质量（按平动x/y/z参与向量）
    Mdiag_ff = M_diag[free_dofs].astype(float)

    def make_r_full(trans_dof_local: int):
        r = np.zeros(ndof, dtype=float)
        for i in range(nnode):
            r[6 * i + trans_dof_local] = 1.0
        return r

    eff_rows = []
    for name, dof_local in (("X", 0), ("Y", 1), ("Z", 2)):
        r_full = make_r_full(dof_local)
        r_ff = r_full[free_dofs]
        Mr = Mdiag_ff * r_ff  # M * r
        # denominators: phi^T M phi
        Mphi = Mdiag_ff[:, None] * Phi
        den = np.sum(Phi * Mphi, axis=0)
        num = np.dot(Phi.T, Mr)
        gamma = num / den
        meff = (gamma ** 2) * den
        mtotal = np.sum(Mdiag_ff * (r_ff ** 2))
        cum = np.cumsum(meff) / (mtotal if mtotal != 0 else np.nan)
        for i in range(nm):
            eff_rows.append({
                "dir": name,
                "mode": i + 1,
                "meff": float(meff[i]),
                "cum_ratio": float(cum[i]),
            })

    df_eff = pd.DataFrame(eff_rows)
    df_eff.to_csv(os.path.join(out_dir, f"{out_prefix}_effective_mass.csv"), index=False)
    try:
        df_eff.to_excel(os.path.join(out_dir, f"{out_prefix}_effective_mass.xlsx"), index=False)
    except Exception:
        pass

    # 3) 正交性热力图
    try:
        import matplotlib.pyplot as plt
        Mphi = Mdiag_ff[:, None] * Phi
        ortho = Phi.T @ Mphi  # Phi^T M Phi
        plt.figure()
        plt.imshow(np.abs(ortho), aspect="equal")
        plt.colorbar()
        plt.title("Orthogonality |Phi^T M Phi|")
        plt.xlabel("Mode")
        plt.ylabel("Mode")
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, f"{out_prefix}_Orthogonality_Heatmap.png"), dpi=200)
        plt.close()
    except Exception:
        pass

    print(f"[MODAL] wrote: {os.path.join(out_dir, f'{out_prefix}_modal_summary.csv')}", flush=True)
    print(f"[MODAL] wrote: {os.path.join(out_dir, f'{out_prefix}_effective_mass.csv')}", flush=True)

def run_dynamic_bathe(
    mesh_file: str,
    load_mtx_file: str,
    amp_xlsx_file: str | None,
    amp_sheet: int,
    E: float,
    nu: float,
    t: float,
    rho: float,
    drilling_factor: float,
    fixed_nodes: list[int],
    fixed_dof_numbers: list[int],
    dt: float,
    gamma_type: int,
    rho_inf: float,
    CSV_DELIM: str,
    OUT_NODE_HISTORY: str,
    OUT_LAST_BY_NODE: str,
    EXPORT_FIELD_EVERY: int,     #每隔多少步导出一次全场
    OUT_FIELD_DIR: str,          #输出文件夹
    INCLUDE_LAST: bool = True,   #强制包含最后一步
):
    #对算法部分进行修改
    node_coords, elements = read_abaqus_mesh(mesh_file)
    node_ids = sorted(node_coords.keys())
    nnode = len(node_ids)
    ndof = 6 * nnode
    id2idx = {nid: i for i, nid in enumerate(node_ids)}

    # amplitude
    if amp_xlsx_file:
        t_pts, a_vals = read_amplitude_table_from_excel(
            amp_xlsx_file, sheet_name=amp_sheet, time_col=0, factor_col=1
        )
        if len(t_pts) == 0:
            raise ValueError("Amplitude Excel读取为空：请检查工作表/列索引。")
        total_time = float(t_pts[-1])
        amp = piecewise_linear_amplitude(t_pts.tolist(), a_vals.tolist())
    else:
        # 没有幅值表：默认 amp(t)=1
        total_time = dt
        amp = (lambda _t: 1.0)

    K_global = assemble_global_K(
        node_coords=node_coords,
        elements=elements,
        node_ids=node_ids,
        id2idx=id2idx,
        E=E,
        nu=nu,
        t=t,
        drilling_factor=drilling_factor,
        progress=True,
        progress_every=100,
        progress_prefix="[DYN-IMP][ASSEMBLE]",
    )

    M_diag = assemble_global_lumped_mass_diag(
        node_coords=node_coords,
        elements=elements,
        node_ids=node_ids,
        id2idx=id2idx,
        rho=rho,
        t=t,
        include_rotary=True,
    )

    P_base = read_cload_vector_from_mtx_like(load_mtx_file, ndof=ndof)

    fixed_dofs = build_fixed_dofs(fixed_nodes, fixed_dof_numbers, id2idx)
    
    C_dense = np.zeros((ndof, ndof))  #默认阻尼阵为0
    M_dense = np.diag(M_diag)
    def K_func_linear(u):
        return K_global
    def F_func(t):
        return P_base * amp(t) 
    
    algo = NovelCompositeSubstepAlgorithm(
        M = M_dense, 
        C = C_dense, 
        K_func = K_func_linear, 
        rho_inf=rho_inf, 
        gamma_type=gamma_type,
        F_int_func= None,
        is_linear=True,
        fixed_dofs=fixed_dofs
        )
    
    t_hist, u_hist, v_this,a_this = algo.solve_bathe(    #如有需要可以使用加速度和速度
        t_range = (0,total_time),  
        h=dt,
        F_func= F_func,
        u0=None,
        v0=None,
        is_linear=True,
        store_every=1,
        progress_every=1,
        progress_prefix="[DYN-IMP]",
    )

    #后续处理不变
    node1 = 1
    i = id2idx[node1]
    cols = ["U1", "U2", "U3", "UR1", "UR2", "UR3"]
    u1_hist = u_hist[:, 6 * i : 6 * i + 6]

    df_node1 = pd.DataFrame(u1_hist, columns=cols)
    df_node1.insert(0, "time", t_hist)
    df_node1.to_csv(OUT_NODE_HISTORY, index=False, sep=CSV_DELIM, float_format="%.12E")

    u_last = u_hist[-1, :]
    Xnodal, cols = nodal_table(u_last, node_ids=node_ids, id2idx=id2idx, abaqus_names=True)
    df_last = pd.DataFrame(Xnodal, index=node_ids, columns=cols)
    df_last.index.name = "node_id"
    df_last.to_csv(OUT_LAST_BY_NODE, sep=CSV_DELIM, float_format="%.12E")

    print(f"Wrote {OUT_NODE_HISTORY} and {OUT_LAST_BY_NODE}")

    #全场抽样输出（按步长 + 强制最后一步）
    if EXPORT_FIELD_EVERY is None or EXPORT_FIELD_EVERY <= 0:
        EXPORT_FIELD_EVERY = 1  # 防呆：<=0 就当每步都导出

    os.makedirs(OUT_FIELD_DIR, exist_ok=True)

    nstep = len(t_hist)
    selected = set(range(0, nstep, EXPORT_FIELD_EVERY))
    if INCLUDE_LAST:
        selected.add(nstep - 1)

    selected = sorted(selected)

    manifest_rows = []
    for it in selected:
        u_it = u_hist[it, :]
        Xnodal_it, cols_it = nodal_table(u_it, node_ids=node_ids, id2idx=id2idx, abaqus_names=True)
        df_it = pd.DataFrame(Xnodal_it, index=node_ids, columns=cols_it)
        df_it.index.name = "node_id"

        tcur = t_hist[it]
        fname = f"U_step{it:06d}_t{tcur:.6E}.csv"
        fpath = os.path.join(OUT_FIELD_DIR, fname)
        df_it.to_csv(fpath, sep=CSV_DELIM, float_format="%.12E")

        manifest_rows.append({"step": it, "time": tcur, "file": fname})

    # 写一个索引清单，方便后处理批量读取
    df_manifest = pd.DataFrame(manifest_rows)
    df_manifest.to_csv(os.path.join(OUT_FIELD_DIR, "index.csv"),
                       index=False, sep=CSV_DELIM, float_format="%.12E")

    print(f"[DYN-IMP] Exported {len(selected)} full-field snapshots to folder: {OUT_FIELD_DIR}")

def _input_str(prompt: str, default: str | None = None) -> str:
    s = input(prompt).strip()
    if s == "" and default is not None:
        return default
    return s


def _input_float(prompt: str, default: float) -> float:
    s = input(prompt).strip()
    if s == "":
        return float(default)
    return float(s)


def _input_int(prompt: str, default: int) -> int:
    s = input(prompt).strip()
    if s == "":
        return int(default)
    return int(s)


def _input_bool(prompt: str, default: bool) -> bool:
    s = input(prompt).strip().lower()
    if s == "":
        return bool(default)
    return s in ("1", "true", "t", "yes", "y")


def _call_module_main_with_argv(module_name: str, argv: list[str]):
    """调用指定模块的 main()，并临时替换 sys.argv。

    这样可以把原本基于 argparse 的脚本（truss_static / run_dynamic_sparse_from_npz_v3_stress_patch）
    作为“子功能”集成到本脚本的交互入口里。
    """
    mod = __import__(module_name)
    if not hasattr(mod, "main"):
        raise AttributeError(f"Module '{module_name}' has no main()")

    old_argv = sys.argv
    try:
        sys.argv = argv
        mod.main()
    finally:
        sys.argv = old_argv


if __name__ == "__main__":
    #BC nodes
    fixed_nodes = FIXED_NODES
    fixed_dof_numbers = FIXED_DOF_NUMBERS

    print("===================================================")
    print("  合并版：静力学 / 动力学（隐式HHT/BATHE）")
    print("  提示：直接回车=使用默认值")
    print("===================================================")

    # 0) 选择模型类型（两层判断的第一层）
    print("\n【步骤0】选择模型类型")
    print("  shell = 本脚本原有：壳/板 STRI3（static/dynamic/modal）")
    print("  truss = 稀疏装配/消元流程（调用 truss_static / run_dynamic_sparse_from_npz_v3_stress_patch）")
    model_type = _input_str("请输入模型类型 model_type [shell]: ", default="shell").lower()
    if model_type not in ("shell", "truss"):
        raise ValueError("model_type只能是 shell / truss")

    # ---------------------- TRUSS 分支 ----------------------
    # 两层判断的第二层：static -> truss_static；dynamic -> run_dynamic_sparse_from_npz_v3_stress_patch
    if model_type == "truss":
        print("\n【TRUSS】选择分析模式")
        print("  static  = 稀疏装配 +（可选）静力求解（truss_static）")
        print("  dynamic = 读取 <prefix>_K_ff 等文件做动力学（run_dynamic_sparse_from_npz_v3_stress_patch）")
        truss_mode = _input_str("请输入 truss_mode [static]: ", default="static").lower()
        if truss_mode not in ("static", "dynamic"):
            raise ValueError("truss_mode只能是 static / dynamic")

        if truss_mode == "static":
            print("\n【TRUSS-STATIC】输入文件与参数")
            inp = _input_str("Abaqus inp 文件 inp [pv2_2.inp]: ", default="pv2_2.inp")
            out_prefix = _input_str("输出前缀 out_prefix [model]: ", default="model")

            print("  nodes3dof：既可输入 '1,2,3'，也可输入 txt 文件路径")
            nodes3dof = _input_str("nodes3dof [nodes3dof.txt]: ", default="nodes3dof.txt")
            print("  fixed_nodes：既可输入 '1,2,3'，也可输入 txt 文件路径")
            fixed_nodes_arg = _input_str("fixed_nodes [fixed_nodes.txt]: ", default="fixed_nodes.txt")

            E_shell = _input_float("E_shell [200000.0]: ", 200000.0)
            nu_shell = _input_float("nu_shell [0.33]: ", 0.33)
            t_shell = _input_float("t_shell [1.0]: ", 1.0)
            E_truss = _input_float("E_truss [200000.0]: ", float(E_shell))
            A_truss = _input_float("A_truss [1.0]: ", 1.0)
            rho = _input_float("rho（质量密度，用于集中质量）[10.0]: ", 10.0)
            no_shell_rotary = _input_bool("是否禁用壳单元转动惯量？no_shell_rotary (0/1) [0]: ", False)

            do_solve = _input_bool("装配后是否进行静力求解？solve (0/1) [1]: ", True)
            if do_solve:
                load_node = _input_int("载荷节点 load_node [6]: ", 6)
                load_dof = _input_int("载荷自由度(局部) load_dof (0=u,1=v,2=w...) [0]: ", 0)
                load_value = _input_float("载荷值 load_value [100.0]: ", 100.0)
                solver_name = _input_str("求解器 solver (spsolve/cg/lsqr) [spsolve]: ", default="spsolve")
                if solver_name not in ("spsolve", "cg", "lsqr"):
                    solver_name = "spsolve"
            else:
                load_node = 6
                load_dof = 0
                load_value = 100.0
                solver_name = "spsolve"

            no_save_matrices = _input_bool("不保存 K/M 等矩阵文件？no_save_matrices (0/1) [0]: ", False)
            no_export_u = _input_bool("不导出位移 CSV？no_export_u (0/1) [0]: ", False)

            argv = [
                "truss_static",
                inp,
                "--out",
                out_prefix,
                "--nodes3dof",
                nodes3dof,
                "--fixed_nodes",
                fixed_nodes_arg,
                "--E_shell",
                str(E_shell),
                "--nu_shell",
                str(nu_shell),
                "--t_shell",
                str(t_shell),
                "--E_truss",
                str(E_truss),
                "--A_truss",
                str(A_truss),
                "--rho",
                str(rho),
            ]
            if no_shell_rotary:
                argv.append("--no_shell_rotary")
            if do_solve:
                argv.extend(
                    [
                        "--solve",
                        "--load_node",
                        str(load_node),
                        "--load_dof",
                        str(load_dof),
                        "--load_value",
                        str(load_value),
                        "--solver",
                        solver_name,
                    ]
                )
            if no_save_matrices:
                argv.append("--no_save_matrices")
            if no_export_u:
                argv.append("--no_export_u")

            print("\n========== 开始 TRUSS 静力（truss_static）==========")
            _call_module_main_with_argv("truss_static", argv)
            print("========== TRUSS 静力完成 ==========")

        else:
            print("\n【TRUSS-DYNAMIC】输入文件与时间积分参数")
            prefix = _input_str("装配输出前缀 prefix [model]: ", default="model")
            load_file = _input_str("载荷文件 load_file（.mtx）[final_test_load_LOAD1.mtx]: ", default="final_test_load_LOAD1.mtx")

            total_time = _input_float("总时长 total_time [1.0]: ", 1.0)
            dt = _input_float("时间步长 dt [0.01]: ", 0.01)
            alpha = _input_float("HHT alpha [-0.05]: ", -0.05)

            dof_base = _input_int("载荷文件 DOF 编号基准 dof_base(1=1-based) [1]: ", 1)
            ramp = _input_float("载荷 ramp 时间（0=无）ramp [0.0]: ", 0.0)

            hist_nodes = _input_str("输出时程节点 hist_nodes [55,57]: ", default="55,57")
            hist_out = _input_str("时程输出文件 hist_out（空=默认）[]: ", default="").strip()

            write_vtk = _input_bool("是否输出 VTK（并附带应力历史）vtk (0/1) [0]: ", False)
            if write_vtk:
                vtk_dir = _input_str("VTK 输出目录 vtk_dir（空=默认 vtk_<prefix>）[]: ", default="").strip()
                vtk_every = _input_int("VTK 输出间隔步 vtk_every [1]: ", 1)
                inp_path = _input_str("VTK 需要 inp 网格文件 inp（空=默认 <prefix>.inp）[]: ", default="").strip()
            else:
                vtk_dir = ""
                vtk_every = 1
                inp_path = ""

            argv = [
                "run_dynamic_sparse_from_npz_v3_stress_patch",
                prefix,
                load_file,
                str(total_time),
                str(dt),
                str(alpha),
                "--dof_base",
                str(dof_base),
                "--ramp",
                str(ramp),
                "--hist_nodes",
                hist_nodes,
            ]
            if hist_out:
                argv.extend(["--hist_out", hist_out])
            if write_vtk:
                argv.append("--vtk")
                if vtk_dir:
                    argv.extend(["--vtk_dir", vtk_dir])
                if vtk_every and int(vtk_every) != 1:
                    argv.extend(["--vtk_every", str(int(vtk_every))])
                if inp_path:
                    argv.extend(["--inp", inp_path])

            print("\n========== 开始 TRUSS 动力（run_dynamic_sparse_from_npz_v3_stress_patch）==========")
            _call_module_main_with_argv("run_dynamic_sparse_from_npz_v3_stress_patch", argv)
            print("========== TRUSS 动力完成 ==========")

        raise SystemExit(0)

    # ---------------------- SHELL（原逻辑）----------------------
    # 1) 选择模式
    print("\n【步骤1】选择分析模式")
    print("  static  = 静力学（只用载荷文件 .mtx，不需要幅值表）")
    print("  dynamic = 动力学（隐式HHT/BATHE，需要载荷 .mtx，可选幅值表Excel）")
    print("  modal   = 模态分析（不需要载荷文件）")
    mode = _input_str("请输入模式 mode [static]: ", default="static").lower()
    if mode not in ("static", "dynamic", "modal"):
        raise ValueError("mode只能是 static / dynamic / modal")

    # 2) 文件输入
    print("\n【步骤2】输入文件名")
    mesh_file = _input_str("请输入网格文件 mesh_file [final_yz_node.inp]: ", default="final_yz_node.inp")
    if mode in ("static", "dynamic"):
        load_file = _input_str("请输入载荷文件 load_file（.mtx）[final_yz_node_LOAD1.mtx]: ", default="final_yz_node_LOAD1.mtx")
    else:
        load_file = ""  # modal不需要载荷文件

    # 3) 材料参数
    print("\n【步骤3】材料与单元参数")
    E = _input_float("请输入弹性模量 E [200000.0]: ", 200000.0)
    nu = _input_float("请输入泊松比 nu [0.33]: ", 0.33)
    t = _input_float("请输入厚度 t [1.0]: ", 1.0)
    drilling_factor = _input_float("请输入 drilling_factor（钻孔刚度系数）[0.2]: ", 0.2)

    # 4) CSV分隔符
    print("\n【步骤4】输出CSV分隔符设置")
    print("  逗号: ,    空格: ' '    制表符: \\t")
    CSV_DELIM = _input_str("请输入CSV分隔符 CSV_DELIM [,]: ", default=",")

    if mode == "static":
        # 静力学参数
        print("\n【步骤5-静力】导出设置（可选）")
        EXPORT_TO_CSV = _input_bool("是否导出刚度矩阵前N×N到CSV？EXPORT_TO_CSV (0/1) [1]: ", True)
        EXPORT_HEAD_N = _input_int("导出矩阵左上角的N（即导出N×N）EXPORT_HEAD_N [1000]: ", 1000)

        print("\n【步骤6-静力】质量矩阵导出（可选）")
        export_mass = _input_bool("是否计算并导出集中质量对角向量？export_mass (0/1) [0]: ", False)
        rho_static = _input_float("材料密度 rho（仅当export_mass=1需要）[2.4E-09]: ", 2.4E-09)

        print("\n========== 开始静力学计算 ==========")
        run_static(
            mesh_file=mesh_file,
            load_file=load_file,
            E=E,
            nu=nu,
            t=t,
            drilling_factor=drilling_factor,
            fixed_nodes=fixed_nodes,
            fixed_dof_numbers=fixed_dof_numbers,
            EXPORT_TO_CSV=EXPORT_TO_CSV,
            EXPORT_HEAD_N=EXPORT_HEAD_N,
            CSV_DELIM=CSV_DELIM,
            export_mass=export_mass,
            rho=rho_static,
        )
        print("========== 静力学计算完成 ==========")

    elif mode == "modal":
        print("\n【步骤5-模态】模态分析参数")
        num_modes = _input_int("需要计算的模态阶数 num_modes [20]: ", 20)
        rho_modal = _input_float("材料密度 rho（用于质量矩阵）[2.4E-09]: ", 2.4e-9)
        out_dir = _input_str("输出目录 out_dir [modal_out]: ", default="modal_out")
        out_prefix = _input_str("输出前缀 out_prefix [modal]: ", default="modal")

        print("\n========== 开始模态分析 ==========")
        run_modal(
            mesh_file=mesh_file,
            E=E,
            nu=nu,
            t=t,
            drilling_factor=drilling_factor,
            fixed_nodes=FIXED_NODES,
            fixed_dof_numbers=FIXED_DOF_NUMBERS,
            num_modes=num_modes,
            rho=rho_modal,
            out_dir=out_dir,
            out_prefix=out_prefix,
            progress=True,
        )
        print("========== 模态分析完成 ==========")
        raise SystemExit(0)

    else:
        # 动力学参数
        print("\n【步骤5-动力】幅值表（可选）")
        print("  说明：动力学载荷 P(t) = amp(t) * P_base")
        print("  规则统一：1=使用/开启，0=不使用/关闭")
        use_amp = _input_bool("是否使用幅值表？use_amp (0/1) [1]: ", True)

        if use_amp:
            amp_xlsx_file = _input_str("请输入幅值表Excel文件 amp_xlsx_file [工作簿.xlsx]: ", default="工作簿.xlsx")
            amp_sheet = _input_int("请输入幅值表所在sheet序号（Sheet1=0）amp_sheet [0]: ", 0)
        else:
            amp_xlsx_file = None
            amp_sheet = 0

        print("\n【步骤6-动力】选择动力学求解方法）")
        METHOD = _input_str("请输入动力学求解方法BATHE/HHT[HHT]", default="HHT")
        
        #添加两种方法
        if METHOD == "HHT":
            print("\n【步骤7-动力】时间积分参数（隐式HHT）")
            dt = _input_float("请输入时间步长 dt [1.0]: ", 1.0)
            alpha = _input_float("请输入HHT参数 alpha（Abaqus常用约-0.05）[-0.05]: ", -0.05)
            rho_dynamic = _input_float("请输入密度 rho_dynamic [2.4e-09]: ", 2.4e-09)

            print("\n【步骤8-动力】输出文件名（可选）")
            print("  OUT_NODE_HISTORY：节点1的6自由度时程（time + U1..UR3）")
            print("  OUT_LAST_BY_NODE：最后一步的全节点位移（每节点6自由度）")
            OUT_NODE_HISTORY = _input_str(
                "请输入OUT_NODE_HISTORY [dynimp_node1_history.csv]: ",
                default="dynimp_node1_history.csv",
            )
            OUT_LAST_BY_NODE = _input_str(
                "请输入OUT_LAST_BY_NODE [dynimp_displacement_last_by_node.csv]: ",
                default="dynimp_displacement_last_by_node.csv",
            )
            print("\n【步骤9-动力】全场抽样输出设置")
            EXPORT_FIELD_EVERY = _input_int("请输入全场输出间隔步数（每N步导出一次）EXPORT_FIELD_EVERY [10]: ", 10)
            OUT_FIELD_DIR = _input_str("请输入全场快照输出文件夹 OUT_FIELD_DIR [dynimp_snapshots]: ",
                                    default="dynimp_snapshots")

            print("\n========== 开始动力学计算（隐式HHT） ==========")
            run_dynamic_implicit(
                mesh_file=mesh_file,
                load_mtx_file=load_file,
                amp_xlsx_file=amp_xlsx_file,
                amp_sheet=amp_sheet,
                E=E,
                nu=nu,
                t=t,
                rho=rho_dynamic,
                drilling_factor=drilling_factor,
                fixed_nodes=fixed_nodes,
                fixed_dof_numbers=fixed_dof_numbers,
                dt=dt,
                alpha=alpha,
                CSV_DELIM=CSV_DELIM,
                OUT_NODE_HISTORY=OUT_NODE_HISTORY,
                OUT_LAST_BY_NODE=OUT_LAST_BY_NODE,
                EXPORT_FIELD_EVERY=EXPORT_FIELD_EVERY,
                OUT_FIELD_DIR=OUT_FIELD_DIR,
                INCLUDE_LAST=True,                       # 强制最后一步
            )

            print("========== 动力学计算完成 ==========")
            
        else:
            print("\n【步骤7-动力】时间积分参数（BATHE）")
            dt = _input_float("请输入时间步长 dt [1.0]: ", 1.0)
            gamma_type = _input_int("请输入BATHE方法gamma参数选择（默认使用type1）[1]: ", 1)
            rho_inf = _input_float("请输入BATHE方法参数rho_inf（默认使用0.5）[0.5]: ", 0.5)
            rho_dynamic = _input_float("请输入密度 rho_dynamic [2.4e-09]: ", 2.4e-09)

            print("\n【步骤8-动力】输出文件名（可选）")
            print("  OUT_NODE_HISTORY：节点1的6自由度时程（time + U1..UR3）")
            print("  OUT_LAST_BY_NODE：最后一步的全节点位移（每节点6自由度）")
            OUT_NODE_HISTORY = _input_str(
                "请输入OUT_NODE_HISTORY [dynimp_node1_history.csv]: ",
                default="dynimp_node1_history.csv",
            )
            OUT_LAST_BY_NODE = _input_str(
                "请输入OUT_LAST_BY_NODE [dynimp_displacement_last_by_node.csv]: ",
                default="dynimp_displacement_last_by_node.csv",
            )
            print("\n【步骤9-动力】全场抽样输出设置")
            EXPORT_FIELD_EVERY = _input_int("请输入全场输出间隔步数（每N步导出一次）EXPORT_FIELD_EVERY [10]: ", 10)
            OUT_FIELD_DIR = _input_str("请输入全场快照输出文件夹 OUT_FIELD_DIR [dynimp_snapshots]: ",
                                    default="dynimp_snapshots")

            print("\n========== 开始动力学计算（新型Bathe方法） ==========")
            run_dynamic_bathe(
                mesh_file=mesh_file,
                load_mtx_file=load_file,
                amp_xlsx_file=amp_xlsx_file,
                amp_sheet=amp_sheet,
                E=E,
                nu=nu,
                t=t,
                rho=rho_dynamic,
                drilling_factor=drilling_factor,
                fixed_nodes=fixed_nodes,
                fixed_dof_numbers=fixed_dof_numbers,
                dt=dt,
                gamma_type = gamma_type,
                rho_inf=rho_inf,
                CSV_DELIM=CSV_DELIM,
                OUT_NODE_HISTORY=OUT_NODE_HISTORY,
                OUT_LAST_BY_NODE=OUT_LAST_BY_NODE,
                EXPORT_FIELD_EVERY=EXPORT_FIELD_EVERY,
                OUT_FIELD_DIR=OUT_FIELD_DIR,
                INCLUDE_LAST=True,                       # 强制包括最后一步
            )

            print("========== 动力学计算完成 ==========")