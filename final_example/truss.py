# truss.py
"""
2-node truss (bar) element for coupling with the existing shell code base.

Assumptions / conventions
-------------------------
- The global system uses 6 DOFs per node in this project:
      [u, v, w, thx, thy, thz]  <=>  [U1, U2, U3, UR1, UR2, UR3]
- A truss only carries axial force, so it uses ONLY translational DOFs (u,v,w).
  The rotational DOFs (thx,thy,thz) are left as zeros in the element stiffness.
- The returned element stiffness matrix is sized (2*ndof_per_node) x (2*ndof_per_node),
  ready to assemble into the global K_global just like the shell elements.

Element stiffness (3D truss)
----------------------------
For nodes 1 and 2 with coordinates X1, X2:
    L = ||X2 - X1||
    n = (X2 - X1) / L  (direction cosines)
    k = A*E/L
The translational part (6x6 for 3 dof/node) in global coordinates is:
    k * [[ nn^T, -nn^T],
         [-nn^T,  nn^T]]
"""

from __future__ import annotations
import numpy as np


def truss_stiffness_3d(
    X1: np.ndarray,
    X2: np.ndarray,
    E: float,
    A: float,
    ndof_per_node: int = 6,
    trans_dof_idx: tuple[int, int, int] = (0, 1, 2),
) -> tuple[np.ndarray, float, np.ndarray]:
    """
    Compute the global stiffness matrix for a 2-node 3D truss element.

    Parameters
    ----------
    X1, X2 : array_like shape (3,)
        Global coordinates of the two nodes.
    E : float
        Young's modulus.
    A : float
        Cross-sectional area.
    ndof_per_node : int
        Global DOFs per node used by the whole model (default 6 in this codebase).
    trans_dof_idx : (int,int,int)
        Indices (within the node's DOF block) corresponding to (u,v,w).
        Default matches [u,v,w,thx,thy,thz] -> (0,1,2).

    Returns
    -------
    Ke : ndarray shape (2*ndof_per_node, 2*ndof_per_node)
        Element stiffness matrix in *global* coordinates, embedded into the full DOF block.
        Rotational rows/cols are zero.
    L : float
        Element length.
    n : ndarray shape (3,)
        Direction cosines (unit vector from node 1 to node 2).
    """
    X1 = np.asarray(X1, dtype=float).reshape(3,)
    X2 = np.asarray(X2, dtype=float).reshape(3,)

    d = X2 - X1
    L = float(np.linalg.norm(d))
    if L <= 0.0:
        raise ValueError("Truss element has zero length (X1 == X2).")

    n = d / L  # direction cosines
    k = (A * E) / L

    # 3x3 outer product nn^T
    nnT = np.outer(n, n)

    # Translational stiffness in global coords (6x6 for 2 nodes with 3 dof each)
    Ktt = k * np.block([
        [ nnT, -nnT],
        [-nnT,  nnT],
    ])  # shape (6,6)

    # Embed into the project DOF layout (default 12x12)
    Ke = np.zeros((2 * ndof_per_node, 2 * ndof_per_node), dtype=float)

    # DOF indices (within element block) for translations
    i1 = np.array(list(trans_dof_idx), dtype=int)               # node 1 translational dofs
    i2 = np.array(list(trans_dof_idx), dtype=int) + ndof_per_node  # node 2 translational dofs
    map12 = np.concatenate([i1, i2])  # length 6

    Ke[np.ix_(map12, map12)] = Ktt
    return Ke, L, n


def truss_element_dofs(
    node_ids: tuple[int, int] | list[int],
    id2idx: dict[int, int],
    ndof_per_node: int = 6
) -> np.ndarray:
    """
    Convenience: map two node ids to the global DOF indices for assembly.

    Returns
    -------
    elem_dofs : ndarray of int, length 2*ndof_per_node
        Global DOF indices for node1 block then node2 block.
    """
    if len(node_ids) != 2:
        raise ValueError("Truss element must have exactly 2 node ids.")
    n1, n2 = int(node_ids[0]), int(node_ids[1])
    if n1 not in id2idx or n2 not in id2idx:
        raise KeyError("Unknown node id in truss_element_dofs().")

    base1 = ndof_per_node * id2idx[n1]
    base2 = ndof_per_node * id2idx[n2]
    dofs = np.concatenate([
        np.arange(base1, base1 + ndof_per_node, dtype=int),
        np.arange(base2, base2 + ndof_per_node, dtype=int),
    ])
    return dofs


if __name__ == "__main__":
    # Minimal sanity check: axial bar along global X
    X1 = np.array([0.0, 0.0, 0.0])
    X2 = np.array([2.0, 0.0, 0.0])
    E, A = 210e9, 1e-4
    Ke, L, n = truss_stiffness_3d(X1, X2, E, A)
    print("L =", L, "n =", n)
    # Expect stiffness only in u-u coupling for the two nodes
    np.set_printoptions(precision=3, suppress=True)
    print(Ke)
