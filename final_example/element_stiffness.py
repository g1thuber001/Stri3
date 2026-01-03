import numpy as np
import pandas as pd
import re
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


def assemble_Ke_from_Km_Kb(Km, Kb, T, E, nu, t, A_e, coords2d, drilling_factor=1.0):
    Ke_local = np.zeros((18, 18), dtype=float)

    # ---- 1) Km -> u,v ----
    m_dofs = [0, 1, 6, 7, 12, 13]  # [u1,v1,u2,v2,u3,v3]
    for i in range(3):
        for j in range(3):
            Km_ij = Km[2*i:2*i+2, 2*j:2*j+2]
            r0 = m_dofs[2*i]
            c0 = m_dofs[2*j]
            Ke_local[r0:r0+2, c0:c0+2] = Km_ij

    # ---- 2) Kb -> w,thx,thy ----
    b_dofs = [2, 3, 4, 8, 9, 10, 14, 15, 16]  # [w1,thx1,thy1,...]
    for i in range(3):
        for j in range(3):
            Kb_ij = Kb[3*i:3*i+3, 3*j:3*j+3]
            r0 = b_dofs[3*i]
            c0 = b_dofs[3*j]
            Ke_local[r0:r0+3, c0:c0+3] = Kb_ij

    # ---- 3) drilling (局部) ----
    Ke_local = add_drilling_stiffness_local(
        Ke_local,
        E=E, nu=nu, t=t,
        A_e=A_e,
        coords2d=coords2d,
        drilling_factor=drilling_factor
    )

    # ---- 4) rotate to global ----
    Ke_global = T @ Ke_local @ T.T
    return Ke_global
def export_matrix_head_csv(A, N, out_csv, fmt="%.6E", delim=",", add_header_index=False):
    """
    导出矩阵A的左上角 N×N 子块到CSV。
    add_header_index=False：不写行列标签（最快）
    add_header_index=True ：写1..N行列标签（更易读，但慢一点）
    """
    n = min(N, A.shape[0], A.shape[1])
    sub = A[:n, :n]

    if not add_header_index:
        # 最快：直接写numpy数组
        np.savetxt(out_csv, sub, delimiter=delim, fmt=fmt)
    else:
        # 带行列号（可读性强，但慢一点）
        idx = np.arange(1, n + 1)
        df = pd.DataFrame(sub, index=idx, columns=idx)
        df.to_csv(out_csv, float_format=fmt, sep=delim, index=True, header=True)


def export_vector_head_csv(v, N, out_csv, fmt="%.6E", delim=",", add_index=False):
    """导出向量前N项到CSV。"""
    n = min(N, v.shape[0])
    sub = v[:n]

    if not add_index:
        np.savetxt(out_csv, sub.reshape(-1, 1), delimiter=delim, fmt=fmt)
    else:
        idx = np.arange(1, n + 1)
        df = pd.DataFrame(sub, index=idx, columns=["val"])
        df.to_csv(out_csv, float_format=fmt, sep=delim, index=True, header=True)


if __name__ == "__main__":
    # ---------------- 1) 材料参数 ----------------
    E  = 200000.0
    nu = 0.33
    t  = 1.0
    drilling_factor = 0.2
    # ---------------- 导出设置（新增）----------------
    EXPORT_HEAD_N = 1000        # 只导出前 N 行/列（比如 1000）
    EXPORT_TO_CSV = True        # True: 导出CSV；False: 不导出
    CSV_DELIM = ","             # 分隔符，想用空格就改成 " "

    # ---------------- 2) 读取网格 ----------------
    mesh_file = "final_yz_node.inp"
    node_coords, elements = read_abaqus_mesh(mesh_file)

    node_ids = sorted(node_coords.keys())
    nnode = len(node_ids)
    ndof  = 6 * nnode
    id2idx = {nid: i for i, nid in enumerate(node_ids)}

    # ---------------- 3) 预计算弯曲符号/本构 ----------------
    H_dict, symbols = build_all_H_symbolic()
    D_b = bending_constitutive_matrix(E, nu, t)

    # ---------------- 4) 装配整体刚度 ----------------
    K_global = np.zeros((ndof, ndof), dtype=float)

    for eid, conn in elements:
        n1, n2, n3 = conn
        X1 = node_coords[n1]
        X2 = node_coords[n2]
        X3 = node_coords[n3]

        coords2d = project_to_local_2d(X1, X2, X3)
        A_e, _, _ = compute_triangle_geom_2d(coords2d)

        lam, T0, T = compute_transform_matrices(X1, X2, X3)

        Km_local = cst_membrane_stiffness(X1, X2, X3, E, nu, t)
        Kb_local = bending_element_stiffness_local(X1, X2, X3, H_dict, symbols, D_b)

        Ke_elem = assemble_Ke_from_Km_Kb(
            Km_local, Kb_local,
            T,
            E, nu, t,
            A_e=A_e,
            coords2d=coords2d,
            drilling_factor=drilling_factor
        )

        elem_dofs = []
        for nid in conn:
            base = 6 * id2idx[nid]
            elem_dofs.extend([base + k for k in range(6)])
        elem_dofs = np.array(elem_dofs, dtype=int)

        K_global[np.ix_(elem_dofs, elem_dofs)] += Ke_elem

    print("全局刚度矩阵 K_global 维度:", K_global.shape)

    # # ---------------- 5) 导出无BC（可选） ----------------
    # index = np.arange(1, ndof + 1)
    # df0 = pd.DataFrame(K_global, index=index, columns=index)
    # df0.to_excel("xxmesh_noBC.xlsx", sheet_name="K", float_format="%.6E")
    # print("已写入: xxmesh_noBC.xlsx")
    # ---------------- 5) 导出无BC（只导出前N×N，CSV更快） ----------------
    index = np.arange(1, ndof + 1)  # 你后面P/x等还用得到就保留

    if EXPORT_TO_CSV:
        export_matrix_head_csv(
            K_global,
            EXPORT_HEAD_N,
            out_csv=f"xxmesh_noBC_head{EXPORT_HEAD_N}.csv",
            fmt="%.6E",
            delim=CSV_DELIM,
            add_header_index=False  # True更易读但慢一些
        )
        print(f"已写入: xxmesh_noBC_head{EXPORT_HEAD_N}.csv")



    # ---------------- 6) 生成整体载荷向量 P ----------------
    # P_global = create_load_vector(nnode)   # 可保留也可不用（它就是全零）
    load_file = "final_yz_node_LOAD1.mtx"
    P_global = read_abaqus_load_mtx(load_file, nnode=nnode, id2idx=id2idx, tol=0.0)

    # print("载荷非零项数量:", np.count_nonzero(P_global))
    # print("载荷向量长度:", P_global.shape[0])
    #
    # # 给结点1施加 Mx=My=Mz=1（对应 DOF 4,5,6）
    # add_nodal_load(P_global, node_id=1, id2idx=id2idx, Mx=10.0, My=10.0, Mz=10.0)

    # （可选）导出载荷向量
    dfP = pd.DataFrame(P_global, index=index, columns=["P"])
    dfP.to_excel("xxmesh_load_noBC.xlsx", sheet_name="P", float_format="%.6E")
    print("已写入: xxmesh_load_noBC.xlsx")

    # ---------------- 7) 施加边界条件（节点2和3全固定）----------------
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

    # Abaqus 风格：只改对角线为 1e36（不清零行列），同时处理 P
    K_bc, P_bc = apply_dirichlet_full(
        K_global,
        P=P_global,
        fixed_dofs=fixed_dofs,
        values=0.0,
        method="abaqus",
        penalty_value=1e36,
        overwrite_diag=True
    )

    # # ---------------- 8) 导出带BC的 K 和 P ----------------
    # df1 = pd.DataFrame(K_bc, index=index, columns=index)
    # df1.to_excel("xxmesh_withBC.xlsx", sheet_name="K", float_format="%.6E")
    # print("已写入: xxmesh_withBC.xlsx")
    #
    # dfPbc = pd.DataFrame(P_bc, index=index, columns=["P_bc"])
    # dfPbc.to_excel("xxmesh_load_withBC.xlsx", sheet_name="P", float_format="%.6E")
    # print("已写入: xxmesh_load_withBC.xlsx")
    # ---------------- 8) 导出带BC的K（只导出前N×N，CSV更快） ----------------
    if EXPORT_TO_CSV:
        export_matrix_head_csv(
            K_bc,
            EXPORT_HEAD_N,
            out_csv=f"xxmesh_withBC_head{EXPORT_HEAD_N}.csv",
            fmt="%.6E",
            delim=CSV_DELIM,
            add_header_index=False
        )
        print(f"已写入: xxmesh_withBC_head{EXPORT_HEAD_N}.csv")


# ---------------- 10) 质量矩阵 ----------------注意加了边界条件的
rho = 10   # 举例：若你用的是 N, mm, tonne 单位系；按你的单位体系改
M_diag = assemble_global_lumped_mass_diag(
    node_coords=node_coords,
    elements=elements,
    node_ids=node_ids,
    id2idx=id2idx,
    rho=rho,
    t=t,
    include_rotary=True,
    # include_thz=True
)

# 导出：方式A（推荐）导出对角向量
dfMdiag = pd.DataFrame(M_diag, index=index, columns=["M_diag"])
dfMdiag.to_excel("xxmesh_mass_diag.xlsx", sheet_name="Mdiag", float_format="%.12E")

# 导出：方式B 导出完整对角矩阵（小规模对比 Abaqus 很方便）
# M_full = diag_to_full_matrix(M_diag)
# dfM = pd.DataFrame(M_full, index=index, columns=index)
# dfM.to_excel("xxmesh_mass_full.xlsx", sheet_name="M", float_format="%.12E")


# ---------------- 9) 求解位移（推荐：消元法） ----------------
x = solve_displacements(
    K_global,
    P_global,
    fixed_dofs=fixed_dofs,
    values=0.0
)

# 方式A：输出“全局DOF位移列向量”（1..ndof）
dfx = pd.DataFrame(x, index=index, columns=["x"])
dfx.to_excel("xxmesh_displacement_vector.xlsx", sheet_name="x", float_format="%.12E")
print("已写入: xxmesh_displacement_vector.xlsx")

# 方式B：输出“按节点分组的 6DOF 位移表”
Xnodal, cols = nodal_table(x, node_ids=node_ids, id2idx=id2idx, abaqus_names=True)
dfnode = pd.DataFrame(Xnodal, index=node_ids, columns=cols)
dfnode.to_excel("xxmesh_displacement_by_node.xlsx", sheet_name="U", float_format="%.12E")
print("已写入: xxmesh_displacement_by_node.xlsx")

