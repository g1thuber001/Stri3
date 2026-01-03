# mass.py
"""
用于 STRI3 壳单元的质量矩阵工具函数。

每个节点的自由度（DOF）顺序（共 6 个 DOF）与刚度装配一致：
    [u, v, w, thx, thy, thz]  <=>  [U1, U2, U3, UR1, UR2, UR3]（Abaqus 命名）。

这里默认构建 Abaqus/Explicit 风格的*对角（集总/lumped）*质量矩阵，
并以对角向量 M_diag（长度为 ndof）的形式返回。显式时间积分时可以直接使用向量（更快），
如果确实需要导出/对比，也可以再展开成完整矩阵。

关键公式（对每个单元 e，面积为 A_e）：
    m_t = rho * t      * A_e / 3          （每个节点、每个平移分量的集总质量）
    j_r = rho * t**3   * A_e / 36         （每个节点、每个转动分量的“转动惯量质量”/集总项）

转动项来自厚度方向对 z^2 的积分：∫_{-t/2}^{t/2} z^2 dz = t^3/12，
然后集总到 3 个节点： (rho * A_e * (t^3/12)) / 3 = rho * t^3 * A_e / 36。
"""

from __future__ import annotations

from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np

from planestress import project_to_local_2d, compute_triangle_geom_2d


def triangle_area(X1: np.ndarray, X2: np.ndarray, X3: np.ndarray) -> float:
    """Area of the STRI3 triangle (using your local 2D projection)."""
    coords2d = project_to_local_2d(X1, X2, X3)
    A, _, _ = compute_triangle_geom_2d(coords2d)
    return float(A)


def element_lumped_mass_diag(
    X1: np.ndarray,
    X2: np.ndarray,
    X3: np.ndarray,
    rho: float,
    t: float,
    include_rotary: bool = True,
    # include_thz: bool = True,
) -> Tuple[np.ndarray, float]:
    """
    Element diagonal mass contributions in the 18-DOF order:
        [u1 v1 w1 thx1 thy1 thz1  u2 v2 w2 thx2 thy2 thz2  u3 v3 w3 thx3 thy3 thz3]

    Returns
    -------
    diag18 : (18,) ndarray
        Diagonal entries (to be assembled into global diagonal).
    A_e : float
        Element area.
    """
    A_e = triangle_area(X1, X2, X3)

    # translational lumped mass per node per component
    m_t = float(rho) * float(t) * A_e / 3.0

    # rotary inertia per node per rotational component
    j_r = 0.0
    if include_rotary:
        j_r = float(rho) * (float(t) ** 3) * A_e / 36.0

    diag18 = np.zeros(18, dtype=float)
    for a in (0, 6, 12):
        # u,v,w
        diag18[a + 0] = m_t
        diag18[a + 1] = m_t
        diag18[a + 2] = m_t
        # thx, thy, thz
        # diag18[a + 3] = j_r
        # diag18[a + 4] = j_r
        # diag18[a + 5] = j_r if include_thz else 0.0
        # thx, thy, thz  —— Abaqus 风格：三转角都给等效转动惯量
        diag18[a + 3] = j_r
        diag18[a + 4] = j_r
        diag18[a + 5] = j_r

    return diag18, A_e


def assemble_global_lumped_mass_diag(
    node_coords: Dict[int, np.ndarray],
    elements: Sequence[Tuple[int, Sequence[int]]],
    node_ids: Sequence[int],
    id2idx: Dict[int, int],
    rho: float,
    t: float,
    include_rotary: bool = True,
    # include_thz: bool = True,
) -> np.ndarray:
    """
    Assemble global diagonal mass vector M_diag (length ndof = 6*nnode).

    Parameters
    ----------
    node_coords : dict[node_id] -> (3,) ndarray
    elements : list[(elem_id, [n1,n2,n3])]
    node_ids : sorted node ids defining your global ordering
    id2idx : node_id -> 0..nnode-1
    rho, t : density and thickness
    include_rotary : include rotary inertia for (thx, thy, thz)
    include_thz : whether to also give thz a rotary term (Abaqus often does)

    Returns
    -------
    M_diag : (6*nnode,) ndarray
        Global diagonal entries.
    """
    nnode = len(node_ids)
    ndof = 6 * nnode
    M_diag = np.zeros(ndof, dtype=float)

    for _, conn in elements:
        n1, n2, n3 = conn
        X1 = node_coords[n1]
        X2 = node_coords[n2]
        X3 = node_coords[n3]

        diag18, A_e = element_lumped_mass_diag(
            X1, X2, X3, rho=rho, t=t,
            include_rotary=include_rotary,
            # include_thz=include_thz,
        )

        # global dof indices for this element
        elem_dofs: List[int] = []
        for nid in conn:
            base = 6 * id2idx[nid]
            elem_dofs.extend([base + k for k in range(6)])

        elem_dofs = np.asarray(elem_dofs, dtype=int)

        # Since it's diagonal, just add diag entries onto the global diagonal
        M_diag[elem_dofs] += diag18

    return M_diag


def diag_to_full_matrix(diag: np.ndarray) -> np.ndarray:
    """Expand a diagonal vector into a full diagonal matrix (useful for small problems / Excel export)."""
    diag = np.asarray(diag, dtype=float).ravel()
    return np.diag(diag)


def diag_to_coordinate(diag: np.ndarray) -> np.ndarray:
    """
    Return coordinate format array with rows [i, j, value] (1-based i,j),
    only for nonzero diagonal entries.
    """
    d = np.asarray(diag, dtype=float).ravel()
    idx = np.nonzero(d)[0]
    out = np.zeros((idx.size, 3), dtype=float)
    out[:, 0] = idx + 1  # 1-based
    out[:, 1] = idx + 1
    out[:, 2] = d[idx]
    return out
