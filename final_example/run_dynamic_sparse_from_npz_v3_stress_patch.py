#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
run_dynamic_sparse_from_npz_v3.py

在 v2 的基础上新增：
1) 自动输出指定节点（默认 55、57）的位移时程（U1,U2,U3,UR1,UR2,UR3）
2) 可选输出全场位移随时间变化的 VTK（.vtu + .pvd），用 ParaView 直接播放

输入（同一 prefix）：
  <prefix>_K_ff.npz
  <prefix>_M_f.npy
  <prefix>_free_dofs.npy
  <prefix>_meta.npz   (必需：提供 ndof_full + node_start/node_ndof)

此外若需要 VTK：
  需要提供网格几何（nodes + elements），默认从 --inp 读取。

载荷文件格式（与你给的一致）：
  每行： <dof> <value>
  - dof 为“全局 DOF 编号”，默认按 1-based（例：7 对应第二个节点 x）
  - 以 ** 或 * 开头的行会被忽略（兼容 Abaqus .mtx/.inp 片段）

运行示例：
  python run_dynamic_sparse_from_npz_v3.py pv2_2 final_test_load_LOAD1.mtx 1.0 0.01 -0.05 --ramp 0.02 \
      --hist_nodes 55,57 --vtk --inp pv2_2.inp

输出：
  node55_57_history.csv         节点位移时程
  vtk_pv2_2/step_0000.vtu ...    每步网格（点数据包含 U, UR）
  vtk_pv2_2/series.pvd           ParaView 时间序列入口
"""
from __future__ import annotations

import argparse
import csv
import os
import re
import json
import math
from pathlib import Path
from typing import Dict, List, Sequence, Tuple, Optional

# --- stress recovery helpers (membrane von Mises for STRI3, axial stress for T3D2) ---
from planestress import compute_local_frame, project_to_local_2d
from truss import truss_stiffness_3d

import numpy as np
from scipy.sparse import load_npz

from implicit_dynamics_sparse_hht_v3 import solve_linear_dynamic_hht_sparse_stream


# ----------------------------- helpers -----------------------------

def read_mixed_inp(path: str):
    """Parse *NODE, *ELEMENT TYPE=STRI3 and TYPE=T3D2 from Abaqus inp."""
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


def parse_load_file(path: str, dof_base: int = 1) -> List[Tuple[int, float]]:
    """Return list of (global_dof_0based, value). Skip lines starting with * or **."""
    out: List[Tuple[int, float]] = []
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            if s.startswith("**") or s.startswith("*"):
                continue
            parts = re.split(r"\s+", s)
            if len(parts) < 2:
                continue
            try:
                dof_in = int(float(parts[0]))
                val = float(parts[1])
            except Exception:
                continue
            gdof = dof_in - int(dof_base)
            if gdof < 0:
                continue
            out.append((gdof, val))
    return out


def ramp_amplitude(t: float, ramp_time: float) -> float:
    if ramp_time <= 0:
        return 1.0
    if t <= 0:
        return 0.0
    if t >= ramp_time:
        return 1.0
    return float(t / ramp_time)


def parse_int_list(s: str) -> List[int]:
    if s is None or str(s).strip() == "":
        return []
    parts = re.split(r"[,\s]+", str(s).strip())
    out = []
    for p in parts:
        if not p:
            continue
        if "-" in p:
            a, b = p.split("-", 1)
            a = int(a); b = int(b)
            step = 1 if b >= a else -1
            out.extend(list(range(a, b + step, step)))
        else:
            out.append(int(p))
    return sorted(set(out))


def write_vtu(
    path: str,
    points_xyz: np.ndarray,
    conn: np.ndarray,
    offsets: np.ndarray,
    types: np.ndarray,
    U: np.ndarray,
    UR: np.ndarray,
    cell_scalars: Optional[Dict[str, np.ndarray]] = None,
):
    """Write VTK XML UnstructuredGrid (.vtu) in ASCII for ParaView.

    Parameters
    ----------
    cell_scalars : dict[str, ndarray], optional
        CellData scalar arrays. Each value must have shape (ncells,).
    """
    pts = points_xyz.astype(np.float32, copy=False)
    U32 = U.astype(np.float32, copy=False)
    UR32 = UR.astype(np.float32, copy=False)

    def fmt_arr(a: np.ndarray) -> str:
        return " ".join(str(x) for x in a.reshape(-1))

    ncells = int(types.size)
    if cell_scalars is not None:
        for k, v in cell_scalars.items():
            if v is None:
                continue
            if int(np.asarray(v).size) != ncells:
                raise ValueError(f"CellData '{k}' has size {np.asarray(v).size}, expected {ncells}.")

    with open(path, "w", encoding="utf-8") as f:
        f.write('<?xml version="1.0"?>\n')
        f.write('<VTKFile type="UnstructuredGrid" version="0.1" byte_order="LittleEndian">\n')
        f.write('  <UnstructuredGrid>\n')
        f.write(f'    <Piece NumberOfPoints="{pts.shape[0]}" NumberOfCells="{ncells}">\n')

        f.write('      <Points>\n')
        f.write('        <DataArray type="Float32" Name="Points" NumberOfComponents="3" format="ascii">\n')
        f.write("          " + fmt_arr(pts) + "\n")
        f.write('        </DataArray>\n')
        f.write('      </Points>\n')

        f.write('      <Cells>\n')
        f.write('        <DataArray type="Int32" Name="connectivity" format="ascii">\n')
        f.write("          " + fmt_arr(conn.astype(np.int32, copy=False)) + "\n")
        f.write('        </DataArray>\n')
        f.write('        <DataArray type="Int32" Name="offsets" format="ascii">\n')
        f.write("          " + fmt_arr(offsets.astype(np.int32, copy=False)) + "\n")
        f.write('        </DataArray>\n')
        f.write('        <DataArray type="UInt8" Name="types" format="ascii">\n')
        f.write("          " + fmt_arr(types.astype(np.uint8, copy=False)) + "\n")
        f.write('        </DataArray>\n')
        f.write('      </Cells>\n')

        f.write('      <PointData>\n')
        f.write('        <DataArray type="Float32" Name="U" NumberOfComponents="3" format="ascii">\n')
        f.write("          " + fmt_arr(U32) + "\n")
        f.write('        </DataArray>\n')
        f.write('        <DataArray type="Float32" Name="UR" NumberOfComponents="3" format="ascii">\n')
        f.write("          " + fmt_arr(UR32) + "\n")
        f.write('        </DataArray>\n')
        f.write('      </PointData>\n')

        if cell_scalars:
            f.write('      <CellData>\n')
            for name, arr in cell_scalars.items():
                if arr is None:
                    continue
                a32 = np.asarray(arr, dtype=np.float32)
                f.write(f'        <DataArray type="Float32" Name="{name}" NumberOfComponents="1" format="ascii">\n')
                f.write("          " + fmt_arr(a32) + "\n")
                f.write('        </DataArray>\n')
            f.write('      </CellData>\n')

        f.write('    </Piece>\n')
        f.write('  </UnstructuredGrid>\n')
        f.write('</VTKFile>\n')

def write_pvd(path: str, entries: List[Tuple[float, str]]):
    with open(path, "w", encoding="utf-8") as f:
        f.write('<?xml version="1.0"?>\n')
        f.write('<VTKFile type="Collection" version="0.1" byte_order="LittleEndian">\n')
        f.write('  <Collection>\n')
        for t, rel in entries:
            f.write(f'    <DataSet timestep="{t:.16e}" group="" part="0" file="{rel}"/>\n')
        f.write('  </Collection>\n')
        f.write('</VTKFile>\n')


# ----------------------------- main -----------------------------

def _precompute_shell_membrane_ops(
    pts: np.ndarray,
    shell_tris_pi: List[Tuple[int, int, int]],
    E: float,
    nu: float,
):
    """Precompute per-shell quantities for membrane stress recovery (CST in local 2D)."""
    D = (E / (1.0 - nu ** 2)) * np.array([
        [1.0, nu,  0.0],
        [nu,  1.0, 0.0],
        [0.0, 0.0, (1.0 - nu) / 2.0],
    ], dtype=float)

    ops = []
    for (p1, p2, p3) in shell_tris_pi:
        X1 = pts[p1].astype(float)
        X2 = pts[p2].astype(float)
        X3 = pts[p3].astype(float)

        # local frame + 2D coordinates
        ex, ey, _ez = compute_local_frame(X1, X2, X3)
        coords2d = project_to_local_2d(X1, X2, X3)
        x1, y1 = coords2d[0]
        x2, y2 = coords2d[1]
        x3, y3 = coords2d[2]

        A = 0.5 * ((x2 - x1) * (y3 - y1) - (x3 - x1) * (y2 - y1))
        if abs(A) < 1e-14:
            # degenerate; still keep placeholder
            ops.append((ex, ey, None, 0.0, D))
            continue
        A = abs(A)

        c1 = y2 - y3
        c2 = y3 - y1
        c3 = y1 - y2
        d1 = x3 - x2
        d2 = x1 - x3
        d3 = x2 - x1

        B = (1.0 / (2.0 * A)) * np.array([
            [c1, 0.0, c2, 0.0, c3, 0.0],
            [0.0, d1, 0.0, d2, 0.0, d3],
            [d1, c1, d2, c2, d3, c3],
        ], dtype=float)

        ops.append((ex, ey, B, A, D))
    return ops


def _von_mises_plane_stress(sig: np.ndarray) -> float:
    """sig = [sx, sy, txy]"""
    sx, sy, txy = float(sig[0]), float(sig[1]), float(sig[2])
    return float(math.sqrt(max(0.0, sx * sx - sx * sy + sy * sy + 3.0 * txy * txy)))
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("prefix", help="prefix of assembled files, e.g. pv2_2")
    ap.add_argument("load_file", help="text load file, e.g. final_test_load_LOAD1.mtx")
    ap.add_argument("total_time", type=float)
    ap.add_argument("dt", type=float)
    ap.add_argument("alpha", type=float, help="HHT-alpha, e.g. -0.05")

    ap.add_argument("--dof_base", type=int, default=1, help="load file DOF indexing base (default 1)")
    ap.add_argument("--ramp", type=float, default=0.0, help="ramp time for loads (seconds)")

    ap.add_argument("--hist_nodes", default="55,57", help="node IDs for history output, e.g. 55,57")
    ap.add_argument("--hist_out", default="", help="csv output path (default: node55_57_history.csv)")

    ap.add_argument("--vtk", action="store_true", help="write VTK .vtu + .pvd for full-field animation")
    ap.add_argument("--vtk_dir", default="", help="VTK output dir (default: vtk_<prefix>)")
    ap.add_argument("--vtk_every", type=int, default=1, help="write VTK every N stored steps")
    ap.add_argument("--inp", default="", help="inp path for mesh (needed for --vtk). Default: <prefix>.inp")

    args = ap.parse_args()

    prefix = args.prefix
    K_path = prefix + "_K_ff.npz"
    M_path = prefix + "_M_f.npy"
    free_path = prefix + "_free_dofs.npy"
    meta_path = prefix + "_meta.npz"

    if not os.path.exists(meta_path):
        raise FileNotFoundError(f"Missing {meta_path}. VTK/history需要 node_start/node_ndof/ndof_full。")

    # load assembled system
    K_ff = load_npz(K_path).tocsr()
    M_f = np.load(M_path)
    free = np.load(free_path).astype(np.int64)
    meta = np.load(meta_path)

    node_ids = meta["node_ids"].astype(np.int64)
    node_start = meta["node_start"].astype(np.int64)
    node_ndof = meta["node_ndof"].astype(np.int64)
    ndof_full = int(meta["ndof"])

    nfree = int(K_ff.shape[0])
    if M_f.size != nfree:
        raise ValueError(f"M_f length {M_f.size} != nfree {nfree}")

    # build global_dof -> free_index map
    g2f = -np.ones(ndof_full, dtype=np.int64)
    if free.max() >= ndof_full:
        raise ValueError("free_dofs contains index >= ndof_full; meta.npz may not match prefix.")
    g2f[free] = np.arange(nfree, dtype=np.int64)

    # parse load file and map to free
    load_pairs = parse_load_file(args.load_file, dof_base=args.dof_base)
    P_base_f = np.zeros(nfree, dtype=float)
    ignored = []
    used = 0
    for gdof, val in load_pairs:
        if gdof >= ndof_full:
            ignored.append((gdof, val, "out_of_range"))
            continue
        fi = int(g2f[gdof])
        if fi < 0:
            ignored.append((gdof, val, "fixed/eliminated"))
            continue
        P_base_f[fi] += val
        used += 1

    print("Loaded assembled system:")
    print("  K_ff:", K_ff.shape, "nnz=", K_ff.nnz)
    print("  M_f :", M_f.shape, "(diag)")
    print("  ndof_full:", ndof_full, "nfree:", nfree)
    print(f"Load file lines: {len(load_pairs)}  mapped-to-free: {used}  ignored: {len(ignored)}")

    # history nodes
    hist_nodes = parse_int_list(args.hist_nodes)
    if len(hist_nodes) == 0:
        hist_nodes = [55, 57]

    # node_id -> index in node_ids array
    node_pos = {int(nid): i for i, nid in enumerate(node_ids.tolist())}

    missing = [nid for nid in hist_nodes if nid not in node_pos]
    if missing:
        raise ValueError(f"hist_nodes not found in meta: {missing}")

    # for each node, precompute free indices for 6 dofs (u1,u2,u3,ur1,ur2,ur3)
    def node_free_indices(nid: int):
        i = node_pos[nid]
        s = int(node_start[i])
        nd = int(node_ndof[i])
        # global dof ids (0-based)
        g_u = [s + 0, s + 1, s + 2]
        g_r = [s + 3, s + 4, s + 5] if nd >= 6 else [-1, -1, -1]
        idx = []
        for g in (g_u + g_r):
            if g < 0 or g >= ndof_full:
                idx.append(-1)
            else:
                idx.append(int(g2f[g]))
        return idx  # length 6, -1 means fixed/eliminated or not-exist

    hist_free_idx = {nid: node_free_indices(nid) for nid in hist_nodes}

    # VTK mesh prep if needed
    vtk_entries: List[Tuple[float, str]] = []
    if args.vtk:
        inp_path = args.inp.strip() if args.inp.strip() else (prefix + ".inp")
        if not os.path.exists(inp_path):
            raise FileNotFoundError(f"VTK requires inp mesh. Not found: {inp_path}. Use --inp <path>")

        nodes_dict, shells, trusses = read_mixed_inp(inp_path)

        # build point order consistent with meta node_ids
        pts = np.zeros((node_ids.size, 3), dtype=float)
        for i, nid in enumerate(node_ids.tolist()):
            if int(nid) not in nodes_dict:
                raise RuntimeError(f"Node {nid} exists in meta but not found in inp.")
            pts[i, :] = nodes_dict[int(nid)]

        nid_to_pi = {int(nid): i for i, nid in enumerate(node_ids.tolist())}

        # build cell arrays: lines + triangles
        conns = []
        offsets = []
        types = []
        off = 0

        # truss -> VTK_LINE (3)
        for _, (n1, n2) in trusses:
            conns.extend([nid_to_pi[n1], nid_to_pi[n2]])
            off += 2
            offsets.append(off)
            types.append(3)

        # shell -> VTK_TRIANGLE (5)
        for _, (n1, n2, n3) in shells:
            conns.extend([nid_to_pi[n1], nid_to_pi[n2], nid_to_pi[n3]])
            off += 3
            offsets.append(off)
            types.append(5)

        conn = np.array(conns, dtype=np.int32)
        offsets = np.array(offsets, dtype=np.int32)
        types = np.array(types, dtype=np.uint8)
        # --- stress recovery precompute (uses E/nu from <prefix>_meta.json) ---
        meta_json_path = f"{prefix}_meta.json"
        if os.path.exists(meta_json_path):
            with open(meta_json_path, "r", encoding="utf-8") as jf:
                meta_j = json.load(jf)
            E_shell = float(meta_j.get("E_shell", 200000.0))
            nu_shell = float(meta_j.get("nu_shell", 0.33))
            E_truss = float(meta_j.get("E_truss", 200000.0))
            A_truss = float(meta_j.get("A_truss", 1.0))
        else:
            # fall back (should not happen if you ran the assembler)
            E_shell, nu_shell, E_truss, A_truss = 200000.0, 0.33, 200000.0, 1.0

        # precompute element-to-point-index connectivity (cell order: truss then shell)
        truss_pairs_pi = [(nid_to_pi[n1], nid_to_pi[n2]) for _, (n1, n2) in trusses]
        shell_tris_pi = [(nid_to_pi[n1], nid_to_pi[n2], nid_to_pi[n3]) for _, (n1, n2, n3) in shells]

        # precompute per-truss geometry
        truss_geom = []
        for (p1, p2) in truss_pairs_pi:
            X1 = pts[p1].astype(float)
            X2 = pts[p2].astype(float)
            _Ke, L, n = truss_stiffness_3d(X1, X2, E_truss, A_truss)
            truss_geom.append((L, n))

        # precompute per-shell membrane operators (B, local axes, area)
        shell_ops = _precompute_shell_membrane_ops(pts, shell_tris_pi, E_shell, nu_shell)

        # precompute adjacency for node stress histories (area-weighted average over adjacent shells)
        target_nodes = [55, 57]
        target_pis = {nid: nid_to_pi.get(nid, None) for nid in target_nodes}
        shell_adj = {nid: [] for nid in target_nodes}  # list of (shell_idx, area)
        for si_shell, (p1, p2, p3) in enumerate(shell_tris_pi):
            for nid, pidx in target_pis.items():
                if pidx is None:
                    continue
                if pidx in (p1, p2, p3):
                    _ex, _ey, _B, A, _D = shell_ops[si_shell]
                    shell_adj[nid].append((si_shell, A))

        stress_hist_rows = []  # [t, svm55, svm57]

        vtk_dir = args.vtk_dir.strip() if args.vtk_dir.strip() else f"vtk_{prefix}"
        Path(vtk_dir).mkdir(parents=True, exist_ok=True)
        print(f"VTK enabled: writing to {vtk_dir}  (cells={types.size}, points={pts.shape[0]})")

        # precompute per-point free-index map (vectorized)
        # u indices
        uidx = np.full((node_ids.size, 3), -1, dtype=np.int64)
        ridx = np.full((node_ids.size, 3), -1, dtype=np.int64)
        for i in range(node_ids.size):
            s = int(node_start[i]); nd = int(node_ndof[i])
            gu = [s+0, s+1, s+2]
            gr = [s+3, s+4, s+5] if nd >= 6 else [-1, -1, -1]
            for j in range(3):
                g = gu[j]
                uidx[i, j] = int(g2f[g]) if (0 <= g < ndof_full) else -1
                g = gr[j]
                ridx[i, j] = int(g2f[g]) if (0 <= g < ndof_full) else -1

        # we will fill U/UR from u_f at each step
        uidx_flat = uidx.reshape(-1)
        ridx_flat = ridx.reshape(-1)

    else:
        pts = conn = offsets = types = None
        vtk_dir = ""

    # history csv output
    if args.hist_out.strip():
        hist_csv = args.hist_out.strip()
    else:
        hist_csv = "node" + "_".join(str(n) for n in hist_nodes) + "_history.csv"

    # store times + node histories in memory (small)
    times: List[float] = []
    hist_rows: List[List[float]] = []

    # callback on stored steps
    vtk_every = max(1, int(args.vtk_every))

    step_counter = {"store_index": 0}  # counts stored frames (including t=0)

    def on_step(k: int, t: float, u_f: np.ndarray, v_f: np.ndarray, a_f: np.ndarray):
        # history
        times.append(float(t))
        row = [float(t)]
        for nid in hist_nodes:
            idx6 = hist_free_idx[nid]
            for fi in idx6:
                row.append(float(u_f[fi]) if fi >= 0 else 0.0)
        hist_rows.append(row)

        # vtk
        if args.vtk:
            si = step_counter["store_index"]
            if (si % vtk_every) == 0:
                # build U/UR arrays
                U_flat = np.zeros(uidx_flat.size, dtype=float)
                m = uidx_flat >= 0
                U_flat[m] = u_f[uidx_flat[m]]
                U = U_flat.reshape((-1, 3))

                UR_flat = np.zeros(ridx_flat.size, dtype=float)
                m2 = ridx_flat >= 0
                UR_flat[m2] = u_f[ridx_flat[m2]]
                UR = UR_flat.reshape((-1, 3))

                # --- recover stresses (CellData) ---
                n_tr = len(truss_pairs_pi)
                n_sh = len(shell_tris_pi)
                ncells = n_tr + n_sh

                # allocate with NaN so each field naturally applies to its element type
                S_axial = np.full((ncells,), np.nan, dtype=float)
                S_vm_mem = np.full((ncells,), np.nan, dtype=float)

                # truss axial stress (first n_tr cells)
                for ei, ((p1, p2), (L, nvec)) in enumerate(zip(truss_pairs_pi, truss_geom)):
                    du = (U[p2] - U[p1]).astype(float)
                    eps = float(np.dot(du, nvec) / L)
                    S_axial[ei] = E_truss * eps

                # shell membrane von Mises (next n_sh cells)
                for si_shell, (tri, op) in enumerate(zip(shell_tris_pi, shell_ops)):
                    p1, p2, p3 = tri
                    ex, ey, B, _A, D = op
                    if B is None:
                        continue
                    # local 2D displacements [u1x,u1y,u2x,u2y,u3x,u3y]
                    u1 = U[p1].astype(float); u2 = U[p2].astype(float); u3 = U[p3].astype(float)
                    u2d = np.array([
                        np.dot(u1, ex), np.dot(u1, ey),
                        np.dot(u2, ex), np.dot(u2, ey),
                        np.dot(u3, ex), np.dot(u3, ey),
                    ], dtype=float)
                    strain = B @ u2d
                    sig = D @ strain  # [sx, sy, txy] in local axes
                    S_vm_mem[n_tr + si_shell] = _von_mises_plane_stress(sig)

                # node stress history (area-weighted average over adjacent shells)
                svm55 = float("nan"); svm57 = float("nan")
                for nid, out_var in [(55, "svm55"), (57, "svm57")]:
                    acc = 0.0
                    wsum = 0.0
                    for (si_shell, area) in shell_adj.get(nid, []):
                        val = S_vm_mem[n_tr + si_shell]
                        if not np.isnan(val) and area > 0.0:
                            acc += val * area
                            wsum += area
                    val_avg = (acc / wsum) if wsum > 0.0 else float("nan")
                    if nid == 55:
                        svm55 = val_avg
                    else:
                        svm57 = val_avg
                stress_hist_rows.append([float(t), svm55, svm57])

                fname = f"step_{si:04d}.vtu"
                out_path = os.path.join(vtk_dir, fname)
                write_vtu(
                    out_path, pts, conn, offsets, types, U, UR,
                    cell_scalars={"S_vm_mem": S_vm_mem, "S_axial": S_axial},
                )
                vtk_entries.append((float(t), fname))
            step_counter["store_index"] += 1
        else:
            step_counter["store_index"] += 1

    # amplitude function
    def amp(t: float) -> float:
        return ramp_amplitude(float(t), float(args.ramp))

    # run solver (stream)
    t_hist, u_last, v_last = solve_linear_dynamic_hht_sparse_stream(
        K_ff=K_ff,
        M_f_diag=M_f,
        P_base_f=P_base_f,
        total_time=float(args.total_time),
        dt=float(args.dt),
        amp=amp,
        alpha=float(args.alpha),
        u0=None,
        v0=None,
        store_every=1,   # 我们在 on_step 内部控制 vtk_every；history默认每步都写
        on_step=on_step,
    )

    # write history csv
    header = ["time"]
    dof_names = ["U1", "U2", "U3", "UR1", "UR2", "UR3"]
    for nid in hist_nodes:
        for dn in dof_names:
            header.append(f"node{nid}_{dn}")

    with open(hist_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(hist_rows)

    print(f"Saved node history: {hist_csv}")

    # stress history (area-weighted shell membrane von Mises at nodes 55 and 57)
    if args.vtk and len(stress_hist_rows) > 0:
        stress_csv = "node55_57_stress_history.csv"
        with open(stress_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["t", "node55_S_vm_mem", "node57_S_vm_mem"])
            w.writerows(stress_hist_rows)
        print(f"Saved stress history: {stress_csv}")

    # write pvd
    if args.vtk:
        pvd_path = os.path.join(vtk_dir, "series.pvd")
        write_pvd(pvd_path, vtk_entries)
        print(f"Saved ParaView series: {pvd_path}")

    # also save last free vector
    np.save("dyn_sparse_u_last_free.npy", u_last)
    print("Saved last free-DOF displacement: dyn_sparse_u_last_free.npy")

    if ignored:
        # print a short summary
        n_show = min(10, len(ignored))
        print(f"[NOTE] {len(ignored)} load lines were ignored (fixed/eliminated/out_of_range). Showing first {n_show}:")
        for (gdof, val, reason) in ignored[:n_show]:
            print(f"  gdof0={gdof}  val={val:.6e}  reason={reason}")


if __name__ == "__main__":
    main()