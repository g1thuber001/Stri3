import numpy as np
import re
def read_abaqus_mesh(filename):
    node_coords = {}
    elements = []

    mode = None
    with open(filename, "r") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("**"):
                continue

            if line.upper().startswith("*NODE"):
                mode = "node"
                continue

            if line.upper().startswith("*ELEMENT") and "STRI3" in line.upper():
                mode = "elem"
                continue

            if line.startswith("*"):
                mode = None
                continue

            if mode == "node":
                parts = [p.strip() for p in line.split(",")]
                nid = int(parts[0])
                x = float(parts[1])
                y = float(parts[2])
                z = float(parts[3])
                node_coords[nid] = np.array([x, y, z], dtype=float)

            elif mode == "elem":
                parts = [p.strip() for p in line.split(",")]
                eid = int(parts[0])
                n1 = int(parts[1])
                n2 = int(parts[2])
                n3 = int(parts[3])
                elements.append((eid, [n1, n2, n3]))

    return node_coords, elements
def read_abaqus_load_mtx(load_file, nnode, id2idx, ndof_per_node=6, tol=0.0):
    """
    读取 Abaqus 导出的 *CLOAD/assembled nodal loads 文件，支持两种数据行：
    1) 两列：  global_dof   value        (global_dof 为 1-based)
    2) 三列：  node_id      dof_number   value   (dof_number 为 1..6)
    返回：P_global (长度 = nnode*ndof_per_node)
    """
    ndof = nnode * ndof_per_node
    P = np.zeros(ndof, dtype=float)

    with open(load_file, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if (not line) or line.startswith("**") or line.startswith("*"):
                continue

            parts = re.split(r"[,\s]+", line)
            if len(parts) < 2:
                continue

            # 两列：global dof + value
            if len(parts) == 2:
                gdof = int(parts[0])          # 1-based
                val  = float(parts[1])
                if abs(val) <= tol:
                    continue
                idx = gdof - 1                # 转成 0-based
                if 0 <= idx < ndof:
                    P[idx] += val
                else:
                    raise ValueError(f"载荷文件里出现超范围 DOF={gdof}，但 ndof={ndof}")

            # 三列：node + dof + value
            else:
                nid  = int(parts[0])
                dof  = int(parts[1])          # 1..6
                val  = float(parts[2])
                if abs(val) <= tol:
                    continue
                if nid not in id2idx:
                    raise ValueError(f"载荷文件里出现未知节点 nid={nid}")
                idx = ndof_per_node * id2idx[nid] + (dof - 1)
                P[idx] += val

    return P