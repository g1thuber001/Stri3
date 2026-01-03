#planestress.py
import numpy as np
def compute_local_frame(X1, X2, X3):
	# 局部坐标
    # 边向量
    v1 = X2 - X1
    v2 = X3 - X1
    #局部x轴
    ex = v1 / np.linalg.norm(v1)
    #法向z轴
    ez = np.cross(v1, v2)
    ez = ez / np.linalg.norm(ez)
    #局部y轴
    ey = np.cross(ez, ex)
    return ex, ey, ez
def compute_transform_matrices(X1, X2, X3):
	# 坐标转换矩阵
    ex, ey, ez = compute_local_frame(X1, X2, X3)

    # lam_ij = e_i' · e_j
    # 行 i: 全局基 e_i' (X',Y',Z')
    # 列 j: 局部基 e_j  (x ,y ,z )
    lam = np.column_stack((ex, ey, ez))
    # T_0
    T0 = np.block([
        [lam,              np.zeros((3, 3))],
        [np.zeros((3, 3)), lam             ]
    ])  # (6,6)

    #坐标变换矩阵
    T = np.zeros((18, 18))
    for a in range(3):          # 3 个结点
        i = 6 * a
        T[i:i+6, i:i+6] = T0
    return lam, T0, T

def project_to_local_2d(X1, X2, X3):
	# 整体坐标映射到局部坐标
    ex, ey, ez = compute_local_frame(X1, X2, X3)
    x1 = np.array([0.0, 0.0])
    r2 = X2 - X1
    r3 = X3 - X1
    x2 = np.array([np.dot(r2, ex), np.dot(r2, ey)])
    x3 = np.array([np.dot(r3, ex), np.dot(r3, ey)])
    coords2d = np.vstack((x1, x2, x3))   # (3,2)
    return coords2d
def cst_membrane_stiffness(X1, X2, X3, E, nu, t):
 # 计算平面应力单刚
    # 1) 局部节点坐标
    coords2d = project_to_local_2d(X1, X2, X3)
    x1, y1 = coords2d[0]
    x2, y2 = coords2d[1]
    x3, y3 = coords2d[2]

    # 2) 单元面积
    A = 0.5 * ((x2 - x1) * (y3 - y1) - (x3 - x1) * (y2 - y1))
    if A == 0:
        raise ValueError("三节点共线，单元面积为 0！")
    # 传入结点注意保持逆时针
    A = abs(A)

    # 3) 计算形函数参数
    c1 = y2 - y3
    c2 = y3 - y1
    c3 = y1 - y2

    d1 = x3 - x2
    d2 = x1 - x3
    d3 = x2 - x1

    # 4) B 矩阵 (3x6)
    B = (1.0 / (2.0 * A)) * np.array([
        [c1, 0.0, c2, 0.0, c3, 0.0],
        [0.0, d1, 0.0, d2, 0.0, d3],
        [d1, c1, d2, c2, d3, c3]
    ])

    # 5) 平面应力D 矩阵
    coeff = E * t / (1.0 - nu ** 2)
    D = coeff * np.array([
        [1.0, nu,  0.0],
        [nu,  1.0, 0.0],
        [0.0, 0.0, (1.0 - nu) / 2.0]
    ])

    # 6) 单元刚度矩阵 K^m (6x6)
    Km = A * (B.T @ D @ B)
    return Km
def compute_triangle_geom_2d(coords2d):
    (x1, y1), (x2, y2), (x3, y3) = coords2d

    A = 0.5 * ((x2 - x1) * (y3 - y1) - (x3 - x1) * (y2 - y1))
    if abs(A) < 1e-14:
        raise ValueError("三节点共线，面积为 0")
    A = abs(A)

    c1 = y2 - y3
    c2 = y3 - y1
    c3 = y1 - y2

    d1 = x3 - x2
    d2 = x1 - x3
    d3 = x2 - x1

    c = np.array([c1, c2, c3], dtype=float)
    d = np.array([d1, d2, d3], dtype=float)
    return A, c, d


def delta_from_c_d(c, d):
    c1, c2, c3 = c
    d1, d2, d3 = d
    Delta23 = c2 * d3 - c3 * d2
    Delta31 = c3 * d1 - c1 * d3
    Delta12 = c1 * d2 - c2 * d1
    return Delta23, Delta31, Delta12
def area_coordinates(coords2d, x, y):
    #面积坐标
    (x1, y1), (x2, y2), (x3, y3) = coords2d

    A = 0.5 * ((x2 - x1) * (y3 - y1) - (x3 - x1) * (y2 - y1))

    A1 = 0.5 * ((x2 - x) * (y3 - y) - (x3 - x) * (y2 - y))
    A2 = 0.5 * ((x3 - x) * (y1 - y) - (x1 - x) * (y3 - y))
    A3 = 0.5 * ((x1 - x) * (y2 - y) - (x2 - x) * (y1 - y))

    L1 = A1 / A
    L2 = A2 / A
    L3 = A3 / A
    return L1, L2, L3