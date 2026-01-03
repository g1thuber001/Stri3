import numpy as np
import sympy as sp

from planestress import (
    project_to_local_2d,
    compute_triangle_geom_2d,
    area_coordinates,
)

# ------------------------------------------------------
# 1. 符号定义：面积坐标 + 边系数 a_k..e_k
# ------------------------------------------------------

def define_bending_symbols():
    L1, L2, L3 = sp.symbols("L1 L2 L3")

    # k = 4,5,6 -> 对应边 (2-3), (3-1), (1-2)
    a4, a5, a6 = sp.symbols("a4 a5 a6")
    b4, b5, b6 = sp.symbols("b4 b5 b6")
    c4, c5, c6 = sp.symbols("c4 c5 c6")
    d4, d5, d6 = sp.symbols("d4 d5 d6")
    e4, e5, e6 = sp.symbols("e4 e5 e6")

    symbols = {
        "L1": L1, "L2": L2, "L3": L3,
        "a4": a4, "a5": a5, "a6": a6,
        "b4": b4, "b5": b5, "b6": b6,
        "c4": c4, "c5": c5, "c6": c6,
        "d4": d4, "d5": d5, "d6": d6,
        "e4": e4, "e5": e5, "e6": e6,
    }
    return symbols


def build_all_H_symbolic():
    """
    预先用 SymPy 构造 DKT 的 H_x, H_y 形函数，并对 L1,L2,L3 求一阶导数。

    返回:
        H_dict[("x", alpha)] -> dH_xα/dL 的 3x1 向量
        H_dict[("y", alpha)] -> dH_yα/dL 的 3x1 向量
        symbols              -> 符号字典
    """
    symbols = define_bending_symbols()
    L1 = symbols["L1"]
    L2 = symbols["L2"]
    L3 = symbols["L3"]

    # 二次三角形的 6 个形函数 (用 L1,L2,L3 表示)
    N1 = L1 * (2 * L1 - 1)
    N2 = L2 * (2 * L2 - 1)
    N3 = L3 * (2 * L3 - 1)
    N4 = 4 * L2 * L3
    N5 = 4 * L3 * L1
    N6 = 4 * L1 * L2

    a4 = symbols["a4"]; a5 = symbols["a5"]; a6 = symbols["a6"]
    b4 = symbols["b4"]; b5 = symbols["b5"]; b6 = symbols["b6"]
    c4 = symbols["c4"]; c5 = symbols["c5"]; c6 = symbols["c6"]
    d4 = symbols["d4"]; d5 = symbols["d5"]; d6 = symbols["d6"]
    e4 = symbols["e4"]; e5 = symbols["e5"]; e6 = symbols["e6"]

    # --------------------------------------------------
    # 论文 (27) 里的 18 个 H 分量
    # 记 alpha = 3*(i_node-1) + j_comp, 1..9
    # --------------------------------------------------
    Hx = {}
    Hy = {}

    # --- 节点 1: alpha = 1,2,3 ---
    Hx[1] = 1.5 * (a6 * N6 - a5 * N5)
    Hx[2] = b5 * N5 + b6 * N6
    Hx[3] = N1 - c5 * N5 - c6 * N6

    Hy[1] = 1.5 * (d6 * N6 - d5 * N5)
    Hy[2] = -N1 + e5 * N5 + e6 * N6
    Hy[3] = -Hx[2]

    # --- 节点 2: alpha = 4,5,6 ---
    # N1 -> N2, 5->6, 6->4
    Hx[4] = 1.5 * (a4 * N4 - a6 * N6)
    Hx[5] = b4 * N4 + b6 * N6
    Hx[6] = N2 - c4 * N4 - c6 * N6

    Hy[4] = 1.5 * (d4 * N4 - d6 * N6)
    Hy[5] = -N2 + e4 * N4 + e6 * N6
    Hy[6] = -b4 * N4 - b6 * N6

    # --- 节点 3: alpha = 7,8,9 ---
    # N1 -> N3, 5->4, 6->5
    Hx[7] = 1.5 * (a5 * N5 - a4 * N4)
    Hx[8] = b4 * N4 + b5 * N5
    Hx[9] = N3 - c4 * N4 - c5 * N5

    Hy[7] = 1.5 * (d5 * N5 - d4 * N4)
    Hy[8] = -N3 + e4 * N4 + e5 * N5
    Hy[9] = -b4 * N4 - b5 * N5

    # --------------------------------------------------
    # 对 L1,L2,L3 求一阶导，存进 H_dict
    # --------------------------------------------------
    H_dict = {}
    for alpha in range(1, 10):
        Hx_a = Hx[alpha]
        Hy_a = Hy[alpha]

        dHx_dL = sp.Matrix([
            sp.diff(Hx_a, L1),
            sp.diff(Hx_a, L2),
            sp.diff(Hx_a, L3),
        ])
        dHy_dL = sp.Matrix([
            sp.diff(Hy_a, L1),
            sp.diff(Hy_a, L2),
            sp.diff(Hy_a, L3),
        ])

        H_dict[("x", alpha)] = dHx_dL
        H_dict[("y", alpha)] = dHy_dL

    return H_dict, symbols


# --------------------- 利用数值 H 得到二阶导 --------------------- #

def second_derivatives_from_H_numeric(H_num, A, c, d):
    c = np.asarray(c, dtype=float).reshape(3, 1)
    d = np.asarray(d, dtype=float).reshape(3, 1)
    factor = 1.0 / (4.0 * A * A)

    N_xx = float(c.T @ H_num @ c) * factor
    N_yy = float(d.T @ H_num @ d) * factor
    N_xy = float(c.T @ H_num @ d) * factor
    return N_xx, N_yy, N_xy


# ---------- 新：在给定面积坐标 (L1,L2,L3) 处计算 B^b ---------- #

# ------------------------------------------------------
# 2. 在给定面积坐标 (L1,L2,L3) 处计算 B^b
# ------------------------------------------------------

def _edge_coeffs(p_i, p_j):
    """
    根据论文 (28) 计算边 ij 上的 a_k..e_k。
    p_i, p_j : (x,y)
    """
    x_i, y_i = p_i
    x_j, y_j = p_j
    xij = x_j - x_i
    yij = y_j - y_i
    lij2 = xij * xij + yij * yij

    a = -xij / lij2
    b = 0.75 * xij * yij / lij2
    c = (0.25 * xij * xij - 0.5 * yij * yij) / lij2
    d = -yij / lij2
    e = (0.25 * yij * yij - 0.5 * xij * xij) / lij2
    return a, b, c, d, e


def compute_Bb_at_area_coordinates(
    X1, X2, X3, L1, L2, L3,
    H_dict, symbols
):
    """
    在给定面积坐标 (L1,L2,L3) 处计算弯曲 B^b (3x9)。

    自由度顺序:
        [w1,θx1,θy1, w2,θx2,θy2, w3,θx3,θy3]
    """

    # 2D 局部坐标：用来算 A, c, d 以及边系数
    coords2d = project_to_local_2d(X1, X2, X3)
    A, c, d = compute_triangle_geom_2d(coords2d)  # c,d 长度 3

    # 三条边的 a_k..e_k, k = 4,5,6
    # k=4: 边 (2-3),  k=5: 边 (3-1),  k=6: 边 (1-2)
    a4, b4, c4, d4, e4 = _edge_coeffs(coords2d[1], coords2d[2])
    a5, b5, c5, d5, e5 = _edge_coeffs(coords2d[2], coords2d[0])
    a6, b6, c6, d6, e6 = _edge_coeffs(coords2d[0], coords2d[1])

    subs = {
        symbols["L1"]: L1,
        symbols["L2"]: L2,
        symbols["L3"]: L3,
        symbols["a4"]: a4,
        symbols["a5"]: a5,
        symbols["a6"]: a6,
        symbols["b4"]: b4,
        symbols["b5"]: b5,
        symbols["b6"]: b6,
        symbols["c4"]: c4,
        symbols["c5"]: c5,
        symbols["c6"]: c6,
        symbols["d4"]: d4,
        symbols["d5"]: d5,
        symbols["d6"]: d6,
        symbols["e4"]: e4,
        symbols["e5"]: e5,
        symbols["e6"]: e6,
    }

    c_vec = np.asarray(c, dtype=float).reshape(1, 3)  # 1x3
    d_vec = np.asarray(d, dtype=float).reshape(1, 3)

    B_b = np.zeros((3, 9), dtype=float)

    for alpha in range(1, 10):
        # dH/dL 的 3x1 向量
        dHx_dL_sym = H_dict[("x", alpha)]
        dHy_dL_sym = H_dict[("y", alpha)]

        dHx_dL_num = np.array(dHx_dL_sym.subs(subs), dtype=float).reshape(3, 1)
        dHy_dL_num = np.array(dHy_dL_sym.subs(subs), dtype=float).reshape(3, 1)

        # 链式法则: ∂/∂x = (1/(2A)) * Σ c_i ∂/∂L_i
        dHx_dx = float(c_vec @ dHx_dL_num) / (2.0 * A)
        dHx_dy = float(d_vec @ dHx_dL_num) / (2.0 * A)
        dHy_dx = float(c_vec @ dHy_dL_num) / (2.0 * A)
        dHy_dy = float(d_vec @ dHy_dL_num) / (2.0 * A)

        col = alpha - 1
        # κ_x = -β_{x,x}
        B_b[0, col] = -dHx_dx
        # κ_y = -β_{y,y}
        B_b[1, col] = -dHy_dy
        # κ_xy = -(β_{x,y} + β_{y,x})
        B_b[2, col] = -(dHx_dy + dHy_dx)

    return B_b, A



# --------------------- （保留）按 (x,y) 计算 B^b 的接口 --------------------- #
# 如果你外面已有代码在用 compute_Bb_for_element_at_point，可以保留这个壳，
# 内部改为调用上面那个新函数，避免大改外部代码。

def compute_Bb_for_element_at_point(
    X1, X2, X3, x_local, y_local,
    H_dict, symbols
):
    """
    兼容旧接口：在给定局部 2D 坐标点 (x_local, y_local) 处，
    计算弯曲 B^b 矩阵 (3x9) 以及面积 A。
    """

    coords2d = project_to_local_2d(X1, X2, X3)
    A, _, _ = compute_triangle_geom_2d(coords2d)

    # 由 (x,y) 反算面积坐标 L1,L2,L3
    L1, L2, L3 = area_coordinates(coords2d, x_local, y_local)

    B_b, A = compute_Bb_at_area_coordinates(
        X1, X2, X3, L1, L2, L3,
        H_dict, symbols
    )
    return B_b, A


# --------------------- 本构矩阵 & 单刚 --------------------- #

def bending_constitutive_matrix(E, nu, t):
    coeff = E * t**3 / (12.0 * (1.0 - nu**2))
    D = coeff * np.array([
        [1.0, nu,  0.0],
        [nu,  1.0, 0.0],
        [0.0, 0.0, (1.0 - nu) / 2.0],
    ])
    return D


def bending_element_stiffness_local(X1, X2, X3, H_dict, symbols, D_b):
    """
    使用三角形 3 点 Gauss 积分计算弯曲单刚度矩阵 K^b_local (9x9)。

    这里直接把几何和 H_dict、symbols、D_b 作为输入，
    更方便在外面调用时只传一次符号预处理结果。
    """

    # 3 个 Gauss 点的面积坐标 (L1,L2,L3)
    gauss_L = [
        (2.0/3.0, 1.0/6.0, 1.0/6.0),
        (1.0/6.0, 2.0/3.0, 1.0/6.0),
        (1.0/6.0, 1.0/6.0, 2.0/3.0),
    ]

    Kb = np.zeros((9, 9), dtype=float)

    # 先算一次面积 A，用于权重 A/3
    coords2d = project_to_local_2d(X1, X2, X3)
    A, _, _ = compute_triangle_geom_2d(coords2d)
    w = A / 3.0  # 三点权重相同

    for (L1, L2, L3) in gauss_L:
        B_b, _ = compute_Bb_at_area_coordinates(
            X1, X2, X3, L1, L2, L3,
            H_dict, symbols
        )
        DB = D_b @ B_b          # 3x9
        Kb += w * (B_b.T @ DB)  # 累加三点
    S = np.diag([1, -1, -1, 1, -1, -1, 1, -1, -1])
    Kb = S @ Kb @ S
    return Kb
# ----------------------------------------------------------------------
# NEW: 针对 18x18 局部壳单元刚度矩阵，按 Abaqus 规律加入 drilling 刚度
# ----------------------------------------------------------------------
# ----------------------------------------------------------------------
# NEW: 针对 18x18 局部壳单元刚度矩阵，按 Abaqus 规律加入 drilling 刚度（含 θz-u/v 耦合）
# ----------------------------------------------------------------------
def add_drilling_stiffness_local(Ke_local, E, nu, t, A_e, coords2d, drilling_factor=1.0):
    """
    在 18x18 的“局部”壳单元刚度矩阵 Ke_local 上加入 drilling 稳定化。

    关键：Abaqus 的 drilling 不是只加 Ke(θz,θz) 对角线，
    它还通过罚项 (θz_i - ω_i(u,v))^2 产生 θz 与 (u,v) 的耦合项，
    因此会出现你看到的 K(6,1), K(6,2) 等非零项。

    coords2d: (3,2) 单元在局部平面内的坐标（project_to_local_2d 的结果），顺序必须与单元节点顺序一致。
    """
    Ke_new = Ke_local.copy()

    coords2d = np.asarray(coords2d, dtype=float)
    if coords2d.shape != (3, 2):
        raise ValueError("coords2d 必须是 (3,2)，且节点顺序与单元一致")

    # 剪切模量
    G = E / (2.0 * (1.0 + nu))

    # 你已经反推对了：每节点 drilling 对角线刚度 = k_d
    k_d = drilling_factor * G * A_e / 3000.0

    # 18DOF 中：u,v 的位置 & drilling(θz) 的位置
    uv_dofs    = [0, 1, 6, 7, 12, 13]   # [u1,v1,u2,v2,u3,v3]
    theta_dofs = [5, 11, 17]            # [θz1,θz2,θz3]

    # -----------------------------
    # 1) 构造 ω = Bω * [u1 v1 u2 v2 u3 v3]^T
    #    这里用 Abaqus/常见做法：每个节点 i 的 ω_i 取相邻两条边(i-j, i-k)的平均
    #    r(i-j) = (-dy*(u_j-u_i) + dx*(v_j-v_i)) / L^2
    #    ω_i = 0.5*( r(i-j) + r(i-k) )
    # -----------------------------
    Bomega = np.zeros((3, 6), dtype=float)

    def _add_edge(i, j, w=0.5):
        xi, yi = coords2d[i]
        xj, yj = coords2d[j]
        dx = xj - xi
        dy = yj - yi
        L2 = dx*dx + dy*dy
        if L2 < 1e-14:
            raise ValueError("边长过小，无法计算 drilling 稳定化项")

        ui, vi = 2*i, 2*i + 1
        uj, vj = 2*j, 2*j + 1

        # r = (-dy*(u_j-u_i)+dx*(v_j-v_i))/L2
        # 展开后对 u/v 的系数：
        Bomega[i, ui] += w * ( dy / L2)
        Bomega[i, vi] += w * (-dx / L2)
        Bomega[i, uj] += w * (-dy / L2)
        Bomega[i, vj] += w * ( dx / L2)

    for i in range(3):
        others = [0, 1, 2]
        others.remove(i)
        j, k = others[0], others[1]
        _add_edge(i, j, w=0.5)
        _add_edge(i, k, w=0.5)

    # -----------------------------
    # 2) 由 Π = 0.5*k_d*||θ - Bω u||^2 得到刚度增量：
    #    Kθθ += k_d I
    #    Kθu += -k_d Bω
    #    Kuθ += -k_d Bω^T
    #    Kuu +=  k_d Bω^T Bω
    # -----------------------------
    # θ-θ（对角线）
    for d in theta_dofs:
        Ke_new[d, d] += k_d

    # θ-u/v 耦合
    Ke_new[np.ix_(theta_dofs, uv_dofs)] += -k_d * Bomega
    Ke_new[np.ix_(uv_dofs, theta_dofs)] += -k_d * Bomega.T

    # u/v-u/v 子块也会被 drilling 稳定化轻微改变（Abaqus 也会这样）
    Ke_new[np.ix_(uv_dofs, uv_dofs)] += k_d * (Bomega.T @ Bomega)

    return Ke_new
