# run_static_or_dynamic_input.py
import numpy as np
import pandas as pd
import re
import os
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
#边界条件，需要配置
FIXED_NODES = [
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


if __name__ == "__main__":
    #BC nodes
    fixed_nodes = FIXED_NODES
    fixed_dof_numbers = FIXED_DOF_NUMBERS

    print("===================================================")
    print("  合并版：静力学 / 动力学（隐式HHT）")
    print("  提示：直接回车=使用默认值")
    print("===================================================")

    # 1) 选择模式
    print("\n【步骤1】选择分析模式")
    print("  static  = 静力学（只用载荷文件 .mtx，不需要幅值表）")
    print("  dynamic = 动力学（隐式HHT，需要载荷 .mtx，可选幅值表Excel）")
    mode = _input_str("请输入模式 mode [static]: ", default="static").lower()
    if mode not in ("static", "dynamic"):
        raise ValueError("mode只能是 static 或 dynamic")

    # 2) 文件输入
    print("\n【步骤2】输入文件名")
    mesh_file = _input_str("请输入网格文件 mesh_file [final_yz_node.inp]: ", default="final_yz_node.inp")
    load_file = _input_str("请输入载荷文件 load_file（.mtx）[final_yz_node_LOAD1.mtx]: ", default="final_yz_node_LOAD1.mtx")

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

        print("\n【步骤6-动力】时间积分参数（隐式HHT）")
        dt = _input_float("请输入时间步长 dt [1.0]: ", 1.0)
        alpha = _input_float("请输入HHT参数 alpha（Abaqus常用约-0.05）[-0.05]: ", -0.05)
        rho_dynamic = _input_float("请输入密度 rho_dynamic [2.4e-09]: ", 2.4e-09)

        print("\n【步骤7-动力】输出文件名（可选）")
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
        print("\n【步骤8-动力】全场抽样输出设置")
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
