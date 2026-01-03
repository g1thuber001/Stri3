#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
integrated_assemble_and_solve_sparse.py

功能（把你两份脚本合并到一个文件里）：
1) 从 Abaqus .inp 读取 *NODE / *ELEMENT
   - 支持 STRI3（壳三角形）+ T3D2（杆/桁架）
2) 变自由度规则：
   - --nodes3dof 指定节点：3 DOF [u,v,w]
   - 其余节点：6 DOF [u,v,w,thx,thy,thz]
3) 约束：
   - --fixed_nodes 指定节点“全固定”（该节点现有 DOF 全部约束）
4) 稀疏装配并消元输出：
   - <prefix>_K_ff.npz (CSR)
   - <prefix>_K_fc.npz (CSR)
   - <prefix>_M_f.npy
   - <prefix>_free_dofs.npy / <prefix>_fixed_dofs.npy
   - <prefix>_meta.npz / <prefix>_meta.json
5) （可选）静力求解：
   - 施加单点单自由度外载：--load_node / --load_dof / --load_value
   - 解 K_ff * U_f = B_f
   - 导出：<prefix>_U_full.csv, <prefix>_U_by_node.csv
   - 额外导出：<prefix>_R_fixed.csv（固定自由度反力向量，基于 K_fc^T * U_f）

依赖：numpy, scipy，以及你工程现有的 planestress / bending / truss / mass 模块
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from typing import Dict, List, Sequence, Set, Tuple, Optional

import numpy as np
from scipy.sparse import coo_matrix, csr_matrix, save_npz
from scipy.sparse.linalg import spsolve, cg, lsqr

# 你现有的单元实现模块（保持与你原装配脚本一致）
import planestress
import bending
import truss
import mass


DOF_NAMES_6 = ["u", "v", "w", "thx", "thy", "thz"]
DOF_NAMES_3 = ["u", "v", "w"]


# ----------------------------- .inp reader -----------------------------

def read_mixed_inp(path: str) -> Tuple[Dict[int, np.ndarray], List[Tuple[int, List[int]]], List[Tuple[int, List[int]]]]:
    """Return nodes (nid->xyz), shell elements [(eid,[n1,n2,n3])], truss elements [(eid,[n1,n2])]."""
    nodes: Dict[int, np.ndarray] = {}
    shells: List[Tuple[int, List[int]]] = []
    trusses: List[Tuple[int, List[int]]] = []

    mode = None
    elem_type = None

    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            s = line.strip()
            if (not s) or s.startswith("**"):
                continue

            if s.startswith("*"):
                u = s.upper()
                if u.startswith("*NODE"):
                    mode = "NODE"
                    elem_type = None
                elif u.startswith("*ELEMENT"):
                    mode = "ELEM"
                    m = re.search(r"TYPE\s*=\s*([A-Z0-9_]+)", u)
                    elem_type = m.group(1) if m else ""
                else:
                    mode = None
                    elem_type = None
                continue

            if mode == "NODE":
                parts = [p.strip() for p in s.split(",") if p.strip() != ""]
                if len(parts) >= 4:
                    nid = int(parts[0])
                    nodes[nid] = np.array([float(parts[1]), float(parts[2]), float(parts[3])], dtype=float)

            elif mode == "ELEM":
                parts = [p.strip() for p in s.split(",") if p.strip() != ""]
                if len(parts) >= 3:
                    eid = int(parts[0])
                    conn = [int(p) for p in parts[1:]]
                    if elem_type == "STRI3" and len(conn) >= 3:
                        shells.append((eid, conn[:3]))
                    elif elem_type == "T3D2" and len(conn) >= 2:
                        trusses.append((eid, conn[:2]))

    return nodes, shells, trusses


# ----------------------------- DOF utilities -----------------------------

def build_variable_dof_map(node_ids: Sequence[int], nodes_3dof: Set[int]) -> Tuple[Dict[int, int], Dict[int, int], int]:
    """Return node_start, node_ndof, ndof."""
    node_start: Dict[int, int] = {}
    node_ndof: Dict[int, int] = {}
    cursor = 0
    for nid in sorted(node_ids):
        nd = 3 if nid in nodes_3dof else 6
        node_start[nid] = cursor
        node_ndof[nid] = nd
        cursor += nd
    return node_start, node_ndof, cursor


def node_dofs(nid: int, node_start: Dict[int, int], node_ndof: Dict[int, int]) -> List[int]:
    s = node_start[nid]
    nd = node_ndof[nid]
    return list(range(s, s + nd))


def node_trans_dofs(nid: int, node_start: Dict[int, int]) -> List[int]:
    s = node_start[nid]
    return [s + 0, s + 1, s + 2]


def build_fixed_dofs(fixed_nodes: Sequence[int], node_start: Dict[int, int], node_ndof: Dict[int, int]) -> np.ndarray:
    dofs: List[int] = []
    for nid in fixed_nodes:
        if nid not in node_start:
            raise ValueError(f"Fixed node {nid} not found in inp nodes.")
        s = node_start[nid]
        nd = node_ndof[nid]
        dofs.extend(range(s, s + nd))
    return np.array(sorted(set(dofs)), dtype=np.int32)


# ----------------------------- parsing helpers -----------------------------

def _tokenize_ints(text: str) -> List[int]:
    """Parse ints/ranges from a string like '1,2 3-5'."""
    if text is None:
        return []
    # strip comments
    text = re.sub(r"#.*$", "", text).strip()
    if not text:
        return []

    tokens = re.split(r"[\s,;]+", text)
    out: List[int] = []
    for tok in tokens:
        if not tok:
            continue
        if re.fullmatch(r"-?\d+", tok):
            out.append(int(tok))
        else:
            m = re.fullmatch(r"(-?\d+)\s*-\s*(-?\d+)", tok)
            if m:
                a = int(m.group(1))
                b = int(m.group(2))
                step = 1 if b >= a else -1
                out.extend(list(range(a, b + step, step)))
            else:
                raise ValueError(f"Cannot parse token '{tok}'")
    return out


def parse_int_list(arg: str) -> List[int]:
    """arg can be a path to a file, or a literal list/range string."""
    if arg is None:
        return []
    if os.path.isfile(arg):
        vals: List[int] = []
        with open(arg, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                vals.extend(_tokenize_ints(line))
        return sorted(set(vals))
    else:
        vals = _tokenize_ints(arg)
        return sorted(set(vals))


# ----------------------------- element assembly -----------------------------

def assemble_stri3_shell_ke(
    X1: np.ndarray,
    X2: np.ndarray,
    X3: np.ndarray,
    E: float,
    nu: float,
    t: float,
    H_dict,
    symbols,
    D_b,
    drilling_factor: float = 0.5,
) -> np.ndarray:
    """Return 18x18 Ke in global coordinates (same as your original script)."""
    coords2d = planestress.project_to_local_2d(X1, X2, X3)
    A_e, _, _ = planestress.compute_triangle_geom_2d(coords2d)
    _, _, T = planestress.compute_transform_matrices(X1, X2, X3)

    Km = planestress.cst_membrane_stiffness(X1, X2, X3, E, nu, t)  # 6x6 (u,v)
    Kb = bending.bending_element_stiffness_local(X1, X2, X3, H_dict, symbols, D_b)  # 9x9 (w,thx,thy)

    Ke_local = np.zeros((18, 18), dtype=float)

    # membrane dofs (u,v)
    m_dofs = [0, 1, 6, 7, 12, 13]
    Ke_local[np.ix_(m_dofs, m_dofs)] = Km

    # bending dofs (w,thx,thy)
    b_dofs = [2, 3, 4, 8, 9, 10, 14, 15, 16]
    for i in range(3):
        for j in range(3):
            Ke_local[np.ix_(b_dofs[3 * i : 3 * i + 3], b_dofs[3 * j : 3 * j + 3])] = Kb[
                3 * i : 3 * i + 3, 3 * j : 3 * j + 3
            ]

    # drilling stabilization on thz
    Ke_local = bending.add_drilling_stiffness_local(
        Ke_local, E=E, nu=nu, t=t, A_e=A_e, coords2d=coords2d, drilling_factor=drilling_factor
    )

    return T @ Ke_local @ T.T


def _append_triplets(rows_list, cols_list, data_list, row_ids: np.ndarray, col_ids: np.ndarray, block: np.ndarray):
    """Append COO triplets for a dense block."""
    m = row_ids.size
    n = col_ids.size
    if m == 0 or n == 0:
        return
    ii = np.repeat(row_ids, n)
    jj = np.tile(col_ids, m)
    rows_list.append(ii)
    cols_list.append(jj)
    data_list.append(block.reshape(-1))


# ----------------------------- solver + export -----------------------------

def export_u_by_node(out_path: str, node_ids: Sequence[int], node_start: Dict[int, int], node_ndof: Dict[int, int], U: np.ndarray):
    rows = []
    for nid in node_ids:
        s = node_start[nid]
        nd = node_ndof[nid]
        if nd == 6:
            vals = U[s:s + 6]
            row = [nid] + [float(v) for v in vals]
        else:
            vals = U[s:s + 3]
            # 3DOF 节点：补 0 旋转用于报表
            row = [nid, float(vals[0]), float(vals[1]), float(vals[2]), 0.0, 0.0, 0.0]
        rows.append(row)

    header = "node,u,v,w,thx,thy,thz"
    np.savetxt(out_path, np.array(rows, dtype=float), delimiter=",", header=header, comments="", fmt="%.16e")


def solve_sparse_system(K_ff: csr_matrix, B_f: np.ndarray, solver: str = "spsolve") -> Tuple[np.ndarray, str]:
    """
    Solve K_ff * U_f = B_f.
    solver:
      - spsolve: sparse direct
      - cg: conjugate gradient (SPD assumed)
      - lsqr: least squares (robust for near-singular)
    """
    if solver == "spsolve":
        try:
            Uf = spsolve(K_ff, B_f)
            return np.asarray(Uf, dtype=float), "spsolve"
        except Exception:
            # fallback
            Uf = lsqr(K_ff, B_f)[0]
            return np.asarray(Uf, dtype=float), "lsqr(fallback)"

    if solver == "cg":
        Uf, info = cg(K_ff, B_f, atol=0.0, rtol=1e-10, maxiter=20000)
        if info == 0:
            return np.asarray(Uf, dtype=float), "cg"
        # fallback
        Uf = lsqr(K_ff, B_f)[0]
        return np.asarray(Uf, dtype=float), f"lsqr(fallback_from_cg_info={info})"

    if solver == "lsqr":
        Uf = lsqr(K_ff, B_f)[0]
        return np.asarray(Uf, dtype=float), "lsqr"

    raise ValueError(f"Unknown solver: {solver}")


# ----------------------------- main -----------------------------

def main():
    ap = argparse.ArgumentParser()

    # ---- assembly args (same spirit as your sparse assembly script) ----
    ap.add_argument("inp", help="Abaqus inp path")
    ap.add_argument("--out", default="model", help="output prefix")
    ap.add_argument("--nodes3dof", required=True, help="3DOF node list or a text file path")
    ap.add_argument("--fixed_nodes", required=True, help="fixed node list or a text file path")

    ap.add_argument("--E_shell", type=float, default=200000.0)
    ap.add_argument("--nu_shell", type=float, default=0.33)
    ap.add_argument("--t_shell", type=float, default=1.0)

    ap.add_argument("--E_truss", type=float, default=200000.0)
    ap.add_argument("--A_truss", type=float, default=1.0)

    ap.add_argument("--rho", type=float, default=10.0)
    ap.add_argument("--no_shell_rotary", action="store_true", help="disable shell rotary inertia (default: enabled)")

    # ---- optional static solve args (integrated from solve_KU.py logic) ----
    ap.add_argument("--solve", action="store_true", help="do static solve after assembly (default: off)")
    ap.add_argument("--load_node", type=int, default=6, help="load node id (default: 6)")
    ap.add_argument("--load_dof", type=int, default=0, help="local dof index at node: 0=u,1=v,2=w,(3=thx...) (default: 0)")
    ap.add_argument("--load_value", type=float, default=100.0, help="load value (default: 100)")
    ap.add_argument("--solver", choices=["spsolve", "cg", "lsqr"], default="spsolve", help="solver for K_ff*U=B")

    ap.add_argument("--no_save_matrices", action="store_true", help="do not save K_ff/K_fc/M_f/... files")
    ap.add_argument("--no_export_u", action="store_true", help="do not export U csv even if solved")

    args = ap.parse_args()

    out_prefix = args.out
    include_shell_rotary = (not bool(args.no_shell_rotary))

    nodes_3dof = set(parse_int_list(args.nodes3dof))
    fixed_nodes = parse_int_list(args.fixed_nodes)
    if len(fixed_nodes) == 0:
        raise ValueError("fixed_nodes is empty. Provide at least one fixed node.")

    # read inp
    t_read = time.time()
    nodes, shells, trusses = read_mixed_inp(args.inp)
    node_ids = sorted(nodes.keys())
    if len(node_ids) == 0:
        raise RuntimeError("No *NODE found in inp.")

    # sanity checks on user-provided node lists
    missing_fixed = [n for n in fixed_nodes if n not in nodes]
    if missing_fixed:
        raise RuntimeError(f"fixed_nodes contains node IDs not in inp: {missing_fixed}")
    missing_3dof = [n for n in nodes_3dof if n not in nodes]
    if missing_3dof:
        print(f"[WARN] nodes3dof contains node IDs not in inp; they will be ignored: {sorted(set(missing_3dof))}")
        nodes_3dof.difference_update(missing_3dof)

    # dof mapping
    node_start, node_ndof, ndof = build_variable_dof_map(node_ids, nodes_3dof)
    fixed = build_fixed_dofs(fixed_nodes, node_start, node_ndof)
    mask = np.ones(ndof, dtype=bool)
    mask[fixed] = False
    free = np.nonzero(mask)[0].astype(np.int32)

    nfree = int(free.size)
    nfixed = int(fixed.size)

    # global_dof -> free/fixed position maps
    g2f = -np.ones(ndof, dtype=np.int32)
    g2c = -np.ones(ndof, dtype=np.int32)
    g2f[free] = np.arange(nfree, dtype=np.int32)
    g2c[fixed] = np.arange(nfixed, dtype=np.int32)

    print("Parsed:", args.inp)
    print(f"  nodes : {len(node_ids)}")
    print(f"  STRI3 : {len(shells)}")
    print(f"  T3D2  : {len(trusses)}")
    print(f"  ndof(full): {ndof}")
    print(f"  fixed dofs: {nfixed}, free dofs: {nfree}")
    print("  reading+mapping time: {:.2f}s".format(time.time() - t_read))

    # precompute bending symbols once
    t0 = time.time()
    H_dict, symbols = bending.build_all_H_symbolic()
    D_b = bending.bending_constitutive_matrix(args.E_shell, args.nu_shell, args.t_shell)
    print("Precompute bending symbols done in {:.2f}s".format(time.time() - t0))

    # mass diag (global) then slice
    Mdiag = np.zeros(ndof, dtype=np.float64)

    # COO triplets for K_ff and K_fc
    ff_r: List[np.ndarray] = []
    ff_c: List[np.ndarray] = []
    ff_v: List[np.ndarray] = []

    fc_r: List[np.ndarray] = []
    fc_c: List[np.ndarray] = []
    fc_v: List[np.ndarray] = []

    # --- shells ---
    t_shell_asm = time.time()
    for eid, (n1, n2, n3) in shells:
        # 壳单元节点必须是 6DOF
        for nid in (n1, n2, n3):
            if node_ndof[nid] != 6:
                raise RuntimeError(
                    f"Shell element {eid} uses node {nid} which is set to 3-DOF. "
                    "Any node touched by STRI3 must be 6-DOF."
                )

        Ke = assemble_stri3_shell_ke(
            nodes[n1], nodes[n2], nodes[n3],
            args.E_shell, args.nu_shell, args.t_shell,
            H_dict, symbols, D_b,
        )

        edofs = np.array(
            node_dofs(n1, node_start, node_ndof)
            + node_dofs(n2, node_start, node_ndof)
            + node_dofs(n3, node_start, node_ndof),
            dtype=np.int32,
        )

        # split to free/fixed
        fpos = g2f[edofs]
        cpos = g2c[edofs]
        idx_f = np.nonzero(fpos >= 0)[0]
        idx_c = np.nonzero(cpos >= 0)[0]

        if idx_f.size:
            rf = fpos[idx_f]
            cf = fpos[idx_f]
            Ke_ff = Ke[np.ix_(idx_f, idx_f)]
            _append_triplets(ff_r, ff_c, ff_v, rf, cf, Ke_ff)

        if idx_f.size and idx_c.size:
            rf = fpos[idx_f]
            cc = cpos[idx_c]
            Ke_fc = Ke[np.ix_(idx_f, idx_c)]
            _append_triplets(fc_r, fc_c, fc_v, rf, cc, Ke_fc)

        # mass (lumped, 18 entries matching edofs)
        diag18, _A = mass.element_lumped_mass_diag(
            nodes[n1], nodes[n2], nodes[n3],
            rho=float(args.rho), t=float(args.t_shell), include_rotary=include_shell_rotary
        )
        Mdiag[edofs.astype(np.int64)] += diag18

    print("Shell assembly done in {:.2f}s".format(time.time() - t_shell_asm))

    # --- trusses ---
    t_tr = time.time()
    tr_idx = [0, 1, 2, 6, 7, 8]  # translation indices in 12x12

    for eid, (n1, n2) in trusses:
        Ke12, _, _ = truss.truss_stiffness_3d(nodes[n1], nodes[n2], float(args.E_truss), float(args.A_truss))
        Ke6 = Ke12[np.ix_(tr_idx, tr_idx)]
        edofs = np.array(node_trans_dofs(n1, node_start) + node_trans_dofs(n2, node_start), dtype=np.int32)

        fpos = g2f[edofs]
        cpos = g2c[edofs]
        idx_f = np.nonzero(fpos >= 0)[0]
        idx_c = np.nonzero(cpos >= 0)[0]

        if idx_f.size:
            rf = fpos[idx_f]
            cf = fpos[idx_f]
            Ke_ff = Ke6[np.ix_(idx_f, idx_f)]
            _append_triplets(ff_r, ff_c, ff_v, rf, cf, Ke_ff)

        if idx_f.size and idx_c.size:
            rf = fpos[idx_f]
            cc = cpos[idx_c]
            Ke_fc = Ke6[np.ix_(idx_f, idx_c)]
            _append_triplets(fc_r, fc_c, fc_v, rf, cc, Ke_fc)

        # truss lumped mass: m = rho*A*L, nodal m/2, apply to u,v,w only
        L = float(np.linalg.norm(nodes[n2] - nodes[n1]))
        m_total = float(args.rho) * float(args.A_truss) * L
        m_node = 0.5 * m_total
        for nid in (n1, n2):
            td = node_trans_dofs(nid, node_start)
            Mdiag[td[0]] += m_node
            Mdiag[td[1]] += m_node
            Mdiag[td[2]] += m_node

    print("Truss assembly done in {:.2f}s".format(time.time() - t_tr))

    # build sparse blocks
    t_build = time.time()
    ff_rows = np.concatenate(ff_r) if ff_r else np.array([], dtype=np.int32)
    ff_cols = np.concatenate(ff_c) if ff_c else np.array([], dtype=np.int32)
    ff_data = np.concatenate(ff_v) if ff_v else np.array([], dtype=np.float64)

    fc_rows = np.concatenate(fc_r) if fc_r else np.array([], dtype=np.int32)
    fc_cols = np.concatenate(fc_c) if fc_c else np.array([], dtype=np.int32)
    fc_data = np.concatenate(fc_v) if fc_v else np.array([], dtype=np.float64)

    K_ff = coo_matrix((ff_data, (ff_rows, ff_cols)), shape=(nfree, nfree)).tocsr()
    K_ff.sum_duplicates()

    K_fc = coo_matrix((fc_data, (fc_rows, fc_cols)), shape=(nfree, nfixed)).tocsr()
    K_fc.sum_duplicates()

    M_f = Mdiag[free.astype(np.int64)].astype(np.float64, copy=True)

    print("Sparse build done in {:.2f}s".format(time.time() - t_build))
    print("  K_ff: shape", K_ff.shape, ", nnz", K_ff.nnz)
    print("  K_fc: shape", K_fc.shape, ", nnz", K_fc.nnz)

    # save matrices / meta
    if not args.no_save_matrices:
        t_save = time.time()
        save_npz(f"{out_prefix}_K_ff.npz", K_ff)
        save_npz(f"{out_prefix}_K_fc.npz", K_fc)

        np.save(f"{out_prefix}_M_f.npy", M_f)
        np.save(f"{out_prefix}_free_dofs.npy", free)
        np.save(f"{out_prefix}_fixed_dofs.npy", fixed)

        node_ids_arr = np.array(sorted(node_ids), dtype=np.int32)
        node_start_arr = np.array([node_start[n] for n in node_ids_arr], dtype=np.int32)
        node_ndof_arr = np.array([node_ndof[n] for n in node_ids_arr], dtype=np.int8)

        np.savez_compressed(
            f"{out_prefix}_meta.npz",
            node_ids=node_ids_arr,
            node_start=node_start_arr,
            node_ndof=node_ndof_arr,
            ndof=np.int32(ndof),
            nfree=np.int32(nfree),
            nfixed=np.int32(nfixed),
            nodes_3dof=np.array(sorted(nodes_3dof), dtype=np.int32),
            fixed_nodes=np.array(fixed_nodes, dtype=np.int32),
        )

        meta_json = {
            "inp": os.path.abspath(args.inp),
            "out_prefix": out_prefix,
            "counts": {"nodes": int(len(node_ids)), "shell_STRI3": int(len(shells)), "truss_T3D2": int(len(trusses))},
            "ndof_full": int(ndof),
            "nfree": int(nfree),
            "nfixed": int(nfixed),
            "E_shell": float(args.E_shell),
            "nu_shell": float(args.nu_shell),
            "t_shell": float(args.t_shell),
            "E_truss": float(args.E_truss),
            "A_truss": float(args.A_truss),
            "rho": float(args.rho),
            "include_shell_rotary": bool(include_shell_rotary),
            "nodes_3dof": sorted([int(x) for x in nodes_3dof]),
            "fixed_nodes": [int(x) for x in fixed_nodes],
        }
        with open(f"{out_prefix}_meta.json", "w", encoding="utf-8") as f:
            json.dump(meta_json, f, ensure_ascii=False, indent=2)

        print("Saved in {:.2f}s:".format(time.time() - t_save))
        print(" ", f"{out_prefix}_K_ff.npz")
        print(" ", f"{out_prefix}_K_fc.npz")
        print(" ", f"{out_prefix}_M_f.npy")
        print(" ", f"{out_prefix}_free_dofs.npy")
        print(" ", f"{out_prefix}_fixed_dofs.npy")
        print(" ", f"{out_prefix}_meta.npz")
        print(" ", f"{out_prefix}_meta.json")

    # ----------------- optional static solve -----------------
    if args.solve:
        load_node = int(args.load_node)
        load_dof = int(args.load_dof)
        load_value = float(args.load_value)

        if load_node not in node_start:
            raise RuntimeError(f"Load node {load_node} not found in inp.")
        nd_here = node_ndof[load_node]
        if load_dof < 0 or load_dof >= nd_here:
            raise RuntimeError(f"Load dof {load_dof} out of range for node {load_node} (ndof={nd_here}).")

        load_g = node_start[load_node] + load_dof
        load_fpos = int(g2f[load_g])
        if load_fpos < 0:
            raise RuntimeError(
                f"Load DOF is constrained (node={load_node}, dof={load_dof}). "
                "Put load on a free DOF or change fixed_nodes."
            )

        B_f = np.zeros(nfree, dtype=float)
        B_f[load_fpos] = load_value

        Uf, method = solve_sparse_system(K_ff, B_f, solver=args.solver)

        # reconstruct full U (fixed dofs are 0)
        U = np.zeros(ndof, dtype=float)
        U[free] = Uf
        U[fixed] = 0.0

        # residual on free part
        r_f = K_ff.dot(Uf) - B_f
        rel_res = np.linalg.norm(r_f) / (np.linalg.norm(B_f) + 1e-30)

        dof_names = DOF_NAMES_6 if nd_here == 6 else DOF_NAMES_3
        print("[SOLVE] Load: node {} {} = {}".format(load_node, dof_names[load_dof], load_value))
        print("[SOLVE] Method:", method)
        print("[SOLVE] Relative residual (free part) ||Kff*Uf-Bf||/||Bf|| = {:.3e}".format(rel_res))
        print("[SOLVE] U(load dof) = {:.16e}".format(U[load_g]))

        # fixed reactions (assuming symmetric K: K_cf = K_fc^T, and B_c = 0)
        R_fixed = K_fc.T.dot(Uf)
        out_R = out_prefix + "_R_fixed.csv"
        np.savetxt(
            out_R,
            np.column_stack([fixed.astype(np.int64), np.asarray(R_fixed, dtype=float)]),
            delimiter=",",
            header="global_dof,reaction",
            comments="",
            fmt=["%d", "%.16e"],
        )
        print("[SOLVE] Saved:", out_R)

        if not args.no_export_u:
            out_full = out_prefix + "_U_full.csv"
            out_by_node = out_prefix + "_U_by_node.csv"
            np.savetxt(out_full, U.reshape(-1, 1), delimiter=",", header="U", comments="", fmt="%.16e")
            export_u_by_node(out_by_node, node_ids, node_start, node_ndof, U)
            print("[SOLVE] Saved:", out_full)
            print("[SOLVE] Saved:", out_by_node)


if __name__ == "__main__":
    main()

