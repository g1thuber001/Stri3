# load.py
"""
面向 STRI3 壳单元代码的全局载荷向量（load vector）工具函数。

假定每个节点的全局自由度（DOF）排序为（共 6 个 DOF）：
    [u, v, w, thx, thy, thz]  <=>  [U1, U2, U3, UR1, UR2, UR3]

本模块用于构建/装配全局右端项向量 P，以便求解：
    K x = P
"""

from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np

# Reuse the same mapping logic as boundary_condition.py (keeps node-id mapping consistent)
from boundary_condition import dof_index


def create_load_vector(nnode: int) -> np.ndarray:
    """Create a zero global load vector of length 6*nnode."""
    return np.zeros(6 * int(nnode), dtype=float)


def add_nodal_load(
    P: np.ndarray,
    node_id: int,
    id2idx: Dict[int, int],
    Fx: float = 0.0,
    Fy: float = 0.0,
    Fz: float = 0.0,
    Mx: float = 0.0,
    My: float = 0.0,
    Mz: float = 0.0,
) -> np.ndarray:
    """
    Add a nodal force/moment to P in-place (and returns P for chaining).

    Parameters are in the global coordinate system:
      Fx,Fy,Fz act on [u,v,w]
      Mx,My,Mz act on [thx,thy,thz]  (UR1,UR2,UR3)

    Example:
      add_nodal_load(P, 1, id2idx, Mx=1, My=1, Mz=1)
    """
    P = np.asarray(P, dtype=float)
    if P.ndim != 1:
        raise ValueError("P must be a 1D vector")

    P[dof_index(node_id, 1, id2idx)] += float(Fx)
    P[dof_index(node_id, 2, id2idx)] += float(Fy)
    P[dof_index(node_id, 3, id2idx)] += float(Fz)
    P[dof_index(node_id, 4, id2idx)] += float(Mx)
    P[dof_index(node_id, 5, id2idx)] += float(My)
    P[dof_index(node_id, 6, id2idx)] += float(Mz)
    return P


def add_cload(
    P: np.ndarray,
    cloads: Sequence[Tuple[int, int, float]],
    id2idx: Dict[int, int],
) -> np.ndarray:
    """
    Abaqus *CLOAD-style input: list of (node_id, dof_number(1..6), value).
    Adds them to P in-place (and returns P).
    """
    P = np.asarray(P, dtype=float)
    if P.ndim != 1:
        raise ValueError("P must be a 1D vector")

    for nid, dof, val in cloads:
        P[dof_index(int(nid), int(dof), id2idx)] += float(val)
    return P
