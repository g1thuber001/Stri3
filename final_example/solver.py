# solver.py
"""
用于已组装 STRI3 全局系统的线性求解器工具函数。

目标：
  在满足约束的情况下，从下式求解节点位移向量 x：
      K x = P
  并以数值稳定的方式施加迪里克雷约束（固定自由度）。

推荐做法：
  - 使用消元（也称“分块/分区法 partitioning”）来处理约束，而不是使用超大的罚因子（例如 1e36）。
    因为罚函数法会导致矩阵病态（条件数很差），从而降低求解精度。

本模块依赖 boundary_condition.reduce_by_elimination()。
"""

from __future__ import annotations

from typing import Dict, Optional, Sequence, Tuple, Union

import numpy as np

from boundary_condition import reduce_by_elimination, DOF_NAMES


def _solve_spd_or_fallback(K: np.ndarray, b: np.ndarray) -> np.ndarray:
    """
    Try Cholesky (fast/accurate for SPD), fallback to np.linalg.solve.
    """
    K = np.asarray(K, dtype=float)
    b = np.asarray(b, dtype=float)

    try:
        L = np.linalg.cholesky(K)
        # Solve L y = b
        y = np.linalg.solve(L, b)
        # Solve L^T x = y
        x = np.linalg.solve(L.T, y)
        return x
    except np.linalg.LinAlgError:
        # Not SPD or numerically singular -> general solve
        return np.linalg.solve(K, b)


def solve_displacements(
    K: np.ndarray,
    P: np.ndarray,
    fixed_dofs: Sequence[int],
    values: Optional[Union[float, Sequence[float], Dict[int, float]]] = None,
) -> np.ndarray:
    """
    Solve full displacement vector x (length ndof) using elimination of constrained DOFs.

    Parameters
    ----------
    K : (ndof, ndof) ndarray
        Assembled global stiffness matrix BEFORE penalty/abaqus-style BC modification.
    P : (ndof,) ndarray
        Assembled global load vector.
    fixed_dofs : sequence[int]
        0-based constrained DOF indices.
    values : prescribed values for constrained DOFs (default 0)

    Returns
    -------
    x_full : (ndof,) ndarray
        Full displacement vector with constrained DOFs set to prescribed values.
    """
    K_ff, P_eff, free_dofs, x_c_full = reduce_by_elimination(K, P, fixed_dofs, values=values)
    x_f = _solve_spd_or_fallback(K_ff, P_eff)
    x_full = x_c_full.copy()
    x_full[free_dofs] = x_f
    return x_full


def nodal_table(
    x_full: np.ndarray,
    node_ids: Sequence[int],
    id2idx: Dict[int, int],
    abaqus_names: bool = True,
) -> Tuple[np.ndarray, Sequence[str]]:
    """
    Convert full DOF vector x_full into (nnode,6) nodal array.

    Returns
    -------
    X : (nnode, 6)
    colnames : list[str]
        Either ["U1","U2","U3","UR1","UR2","UR3"] or internal names.
    """
    x_full = np.asarray(x_full, dtype=float)
    nnode = len(node_ids)
    X = np.zeros((nnode, 6), dtype=float)
    for nid in node_ids:
        i = id2idx[nid]
        X[i, :] = x_full[6*i:6*i+6]

    if abaqus_names:
        cols = ["U1", "U2", "U3", "UR1", "UR2", "UR3"]
    else:
        cols = list(DOF_NAMES)
    return X, cols
