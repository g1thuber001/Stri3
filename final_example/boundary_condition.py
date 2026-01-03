# boundary_condition.py
"""
Utilities for applying Dirichlet boundary conditions (constraints) to the assembled
global stiffness matrix/vector.

Global DOF ordering per node (6 DOFs) is assumed:
    [u, v, w, thx, thy, thz]  <=>  [U1, U2, U3, UR1, UR2, UR3] in Abaqus naming.

Supported methods (keep full system size):
1) method="abaqus":
      Abaqus-like export style often seen in STIF/MTX:
      - ONLY set/overwrite the constrained DOF diagonal to a huge value (default 1e36)
      - DO NOT zero row/col
      - If P is provided, set P[d] = diag_value * prescribed_value
      This corresponds to adding a large penalty term on that DOF.

2) method="penalty":
      "Hard" penalty enforcement (common in custom codes):
      - zero row/col
      - set diagonal to a huge value (or auto)
      - set P[d] = diag_value * prescribed_value

3) method="identity":
      - zero row/col
      - set diagonal to 1
      - set P[d] = prescribed_value

For numerically clean solving, elimination is recommended:
    reduce_by_elimination()
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np


DOF_NAMES = ("u", "v", "w", "thx", "thy", "thz")


def dof_index(node_id: int, dof_number: int, id2idx: Dict[int, int]) -> int:
    """Map (node_id, dof_number 1..6) to 0-based global DOF index."""
    if dof_number < 1 or dof_number > 6:
        raise ValueError(f"dof_number must be in 1..6, got {dof_number}")
    if node_id not in id2idx:
        raise KeyError(f"node_id {node_id} not in id2idx mapping")
    return 6 * id2idx[node_id] + (dof_number - 1)


def build_fixed_dofs(
    fixed_nodes: Sequence[int],
    fixed_dof_numbers: Sequence[int],
    id2idx: Dict[int, int],
) -> List[int]:
    """Build a sorted unique list of 0-based constrained DOF indices."""
    dofs: List[int] = []
    for nid in fixed_nodes:
        for dof in fixed_dof_numbers:
            dofs.append(dof_index(nid, dof, id2idx))
    return sorted(set(dofs))


def apply_dirichlet_full(
    K: np.ndarray,
    P: Optional[np.ndarray],
    fixed_dofs: Sequence[int],
    values: Optional[Union[float, Sequence[float], Dict[int, float]]] = None,
    method: str = "abaqus",
    penalty_value: Optional[float] = None,
    penalty_factor: float = 1e12,
    overwrite_diag: bool = True,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """
    Apply Dirichlet BCs while keeping matrix size unchanged.

    Parameters
    ----------
    K : (ndof, ndof)
    P : (ndof,) or None
    fixed_dofs : 0-based indices
    values :
        prescribed values for constrained dofs:
          None -> all zeros
          float -> same for all
          sequence -> same order as fixed_dofs
          dict -> {dof_index: value}
    method : {"abaqus", "penalty", "identity"}
    penalty_value :
        if None:
          - method="abaqus": default 1e36
          - method="penalty": auto = penalty_factor * max(abs(diag(K)))
    penalty_factor :
        used only for method="penalty" when penalty_value is None
    overwrite_diag :
        for method="abaqus" or "penalty": True -> set K[d,d]=diag_value
                                         False -> add K[d,d]+=diag_value

    Returns
    -------
    K_bc, P_bc (copies)
    """
    K = np.asarray(K, dtype=float)
    if K.ndim != 2 or K.shape[0] != K.shape[1]:
        raise ValueError("K must be a square 2D array")
    ndof = K.shape[0]

    P_bc = None if P is None else np.asarray(P, dtype=float).copy()
    if P_bc is not None and (P_bc.ndim != 1 or P_bc.shape[0] != ndof):
        raise ValueError("P must be a 1D array with length ndof")

    fixed = np.array(sorted(set(int(i) for i in fixed_dofs)), dtype=int)
    if fixed.size == 0:
        return K.copy(), P_bc
    if fixed.min() < 0 or fixed.max() >= ndof:
        raise ValueError("fixed_dofs contains out-of-range indices")

    # resolve prescribed values
    if values is None:
        val = np.zeros(fixed.size, dtype=float)
    elif isinstance(values, (int, float)):
        val = np.full(fixed.size, float(values), dtype=float)
    elif isinstance(values, dict):
        val = np.array([float(values.get(int(d), 0.0)) for d in fixed], dtype=float)
    else:
        seq = list(values)
        if len(seq) != fixed.size:
            raise ValueError("values sequence must have same length as fixed_dofs")
        val = np.array([float(x) for x in seq], dtype=float)

    m = method.lower().strip()
    K_bc = K.copy()

    if m == "abaqus":
        diag_value = float(1e36 if penalty_value is None else penalty_value)
        for d, vd in zip(fixed, val):
            if overwrite_diag:
                K_bc[d, d] = diag_value
            else:
                K_bc[d, d] += diag_value
            if P_bc is not None:
                # penalty term enforces x_d ~= vd
                P_bc[d] = diag_value * vd

    elif m == "penalty":
        if penalty_value is None:
            diag = np.abs(np.diag(K_bc))
            maxd = float(diag.max()) if diag.size else 1.0
            if maxd <= 0.0:
                maxd = 1.0
            diag_value = float(penalty_factor * maxd)
        else:
            diag_value = float(penalty_value)

        for d, vd in zip(fixed, val):
            K_bc[d, :] = 0.0
            K_bc[:, d] = 0.0
            K_bc[d, d] = diag_value
            if P_bc is not None:
                P_bc[d] = diag_value * vd

    elif m == "identity":
        for d, vd in zip(fixed, val):
            K_bc[d, :] = 0.0
            K_bc[:, d] = 0.0
            K_bc[d, d] = 1.0
            if P_bc is not None:
                P_bc[d] = vd

    else:
        raise ValueError("method must be one of: 'abaqus', 'penalty', 'identity'")

    return K_bc, P_bc


def reduce_by_elimination(
    K: np.ndarray,
    P: np.ndarray,
    fixed_dofs: Sequence[int],
    values: Optional[Union[float, Sequence[float], Dict[int, float]]] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Numerically clean Dirichlet handling: eliminate constrained DOFs.
    Returns reduced system plus bookkeeping:

        K_ff x_f = P_f - K_fc x_c

    Returns:
        K_ff, P_eff, free_dofs, x_c_full
    """
    K = np.asarray(K, dtype=float)
    P = np.asarray(P, dtype=float)

    if K.ndim != 2 or K.shape[0] != K.shape[1]:
        raise ValueError("K must be square")
    ndof = K.shape[0]
    if P.ndim != 1 or P.shape[0] != ndof:
        raise ValueError("P must be length ndof")

    fixed = np.array(sorted(set(int(i) for i in fixed_dofs)), dtype=int)
    if fixed.size == 0:
        free = np.arange(ndof, dtype=int)
        return K.copy(), P.copy(), free, np.zeros(ndof)

    if values is None:
        x_c = np.zeros(fixed.size, dtype=float)
    elif isinstance(values, (int, float)):
        x_c = np.full(fixed.size, float(values), dtype=float)
    elif isinstance(values, dict):
        x_c = np.array([float(values.get(int(d), 0.0)) for d in fixed], dtype=float)
    else:
        seq = list(values)
        if len(seq) != fixed.size:
            raise ValueError("values sequence must have same length as fixed_dofs")
        x_c = np.array([float(x) for x in seq], dtype=float)

    mask = np.ones(ndof, dtype=bool)
    mask[fixed] = False
    free = np.nonzero(mask)[0]

    K_ff = K[np.ix_(free, free)]
    K_fc = K[np.ix_(free, fixed)]
    P_f = P[free]

    P_eff = P_f - K_fc @ x_c

    x_c_full = np.zeros(ndof, dtype=float)
    x_c_full[fixed] = x_c
    return K_ff, P_eff, free, x_c_full
