# post_dyn_to_vtk.py
import os
import re
import numpy as np
import pandas as pd

DEFAULT_INP = "final_yz_node.inp"
DEFAULT_SNAPSHOT_DIR = "dynimp_snapshots"   # 动力学输出目录
DEFAULT_OUT_DIR = "dynimp_vtk"              # 转换后的 vtu/pvd 输出目录
DEFAULT_PVD_NAME = "series.pvd"             # ParaView 打开这个文件即可得到时间序列


def pick_file_dialog(title, filetypes):
    """Windows 下双击/右键运行时，用弹窗选择文件（用 tkinter，失败就返回 None）"""
    try:
        import tkinter as tk
        from tkinter import filedialog
        root = tk.Tk()
        root.withdraw()
        path = filedialog.askopenfilename(title=title, filetypes=filetypes)
        root.destroy()
        return path if path else None
    except Exception:
        return None


def pick_dir_dialog(title):
    """Windows 下用弹窗选择文件夹（失败就返回 None）"""
    try:
        import tkinter as tk
        from tkinter import filedialog
        root = tk.Tk()
        root.withdraw()
        path = filedialog.askdirectory(title=title)
        root.destroy()
        return path if path else None
    except Exception:
        return None


def read_abaqus_mesh_inp(filename, tri_types=None):
    """
    从 Abaqus .inp 里读节点与三节点三角单元。
    常见三角面单元类型：S3/S3R/STRI3/CPS3/CPS3R/CPE3/CPE3R
    """
    if tri_types is None:
        tri_types = {"S3", "S3R", "STRI3", "CPS3", "CPS3R", "CPE3", "CPE3R"}

    node_coords = {}
    elements = []

    mode = None
    accept_elem = False

    with open(filename, "r", errors="ignore") as f:
        for raw in f:
            line = raw.strip()
            if (not line) or line.startswith("**"):
                continue

            up = line.upper()

            if up.startswith("*NODE"):
                mode = "node"
                continue

            if up.startswith("*ELEMENT"):
                mode = "elem"
                m = re.search(r"TYPE\s*=\s*([A-Z0-9_]+)", up)
                etype = m.group(1) if m else ""
                accept_elem = (etype in tri_types)
                continue

            # 进入新的关键字段，关闭当前模式
            if line.startswith("*"):
                mode = None
                accept_elem = False
                continue

            if mode == "node":
                parts = [p.strip() for p in raw.split(",") if p.strip()]
                if len(parts) < 3:
                    continue
                nid = int(parts[0])
                x = float(parts[1])
                y = float(parts[2])
                z = float(parts[3]) if len(parts) >= 4 else 0.0
                node_coords[nid] = np.array([x, y, z], dtype=float)

            elif mode == "elem" and accept_elem:
                parts = [p.strip() for p in raw.split(",") if p.strip()]
                if len(parts) >= 4:
                    eid = int(parts[0])
                    n1, n2, n3 = int(parts[1]), int(parts[2]), int(parts[3])
                    elements.append((eid, [n1, n2, n3]))

    return node_coords, elements


def read_displacement_csv(csv_path):
    """
    读取单个时刻的“全场位移”CSV。
    期望列里包含：U1/U2/U3（可选 UR1/UR2/UR3）
    行索引是 node_id（有时会以列形式出现）
    """
    df = pd.read_csv(csv_path)

    if "node_id" in df.columns:
        df = df.set_index("node_id")
    else:
        df = df.set_index(df.columns[0])

    df.columns = [str(c).upper() for c in df.columns]

    if not all(c in df.columns for c in ["U1", "U2", "U3"]):
        raise ValueError(f"CSV 里缺少 U1/U2/U3：{csv_path}")

    ucols = ["U1", "U2", "U3"]
    rcols = ["UR1", "UR2", "UR3"] if all(c in df.columns for c in ["UR1", "UR2", "UR3"]) else None

    # 避免节点号变成 1.0 / 字符串等，尽量转为 int
    try:
        df.index = df.index.astype(int)
    except Exception:
        pass

    return df, ucols, rcols


def write_vtu_unstructured(out_vtu, node_ids, node_coords, elements, disp_map, rot_map=None, time_value=None):
    """
    写一个 VTK XML UnstructuredGrid（.vtu，ASCII）。
    ParaView 的 .pvd 时间序列只能索引 XML 格式（vtu/vtp），所以这里用 vtu。
    三角形单元类型号为 5（VTK_TRIANGLE）。
    """
    nnode = len(node_ids)
    nid2vtk = {nid: i for i, nid in enumerate(node_ids)}

    # 组织单元拓扑：connectivity / offsets / types
    if elements:
        conn = []
        offsets = []
        types = []
        off = 0
        for _, tri in elements:
            conn.extend([nid2vtk[tri[0]], nid2vtk[tri[1]], nid2vtk[tri[2]]])
            off += 3
            offsets.append(off)
            types.append(5)  # triangle
        conn = np.array(conn, dtype=int)
        offsets = np.array(offsets, dtype=int)
        types = np.array(types, dtype=np.uint8)
        ncell = len(elements)
    else:
        # 极端情况：没有单元，就退化成点集（每个点一个 cell）
        conn = np.arange(nnode, dtype=int)
        offsets = np.arange(1, nnode + 1, dtype=int)
        types = np.ones(nnode, dtype=np.uint8)  # VTK_VERTEX=1
        ncell = nnode

    # 点数据：U、|U|，可选 UR
    U = np.zeros((nnode, 3), dtype=float)
    UR = np.zeros((nnode, 3), dtype=float) if rot_map is not None else None
    Umag = np.zeros(nnode, dtype=float)

    for i, nid in enumerate(node_ids):
        u = disp_map.get(nid, np.zeros(3))
        U[i, :] = u
        Umag[i] = float(np.linalg.norm(u))
        if UR is not None:
            r = rot_map.get(nid, np.zeros(3))
            UR[i, :] = r

    tval = float(time_value) if (time_value is not None and np.isfinite(time_value)) else None

    with open(out_vtu, "w", encoding="utf-8") as f:
        f.write('<?xml version="1.0"?>\n')
        f.write('<VTKFile type="UnstructuredGrid" version="0.1" byte_order="LittleEndian">\n')
        f.write('  <UnstructuredGrid>\n')
        f.write(f'    <Piece NumberOfPoints="{nnode}" NumberOfCells="{ncell}">\n')

        # ---- PointData ----
        f.write('      <PointData>\n')

        # 给每个点都写一份 time，方便在 ParaView 里核对帧对应的时刻
        if tval is not None:
            f.write('        <DataArray type="Float32" Name="time" NumberOfComponents="1" format="ascii">\n')
            f.write("          " + " ".join([f"{tval:.8g}"] * nnode) + "\n")
            f.write('        </DataArray>\n')

        f.write('        <DataArray type="Float32" Name="U" NumberOfComponents="3" format="ascii">\n')
        for i in range(nnode):
            f.write(f"          {U[i,0]:.8g} {U[i,1]:.8g} {U[i,2]:.8g}\n")
        f.write('        </DataArray>\n')

        f.write('        <DataArray type="Float32" Name="Umag" NumberOfComponents="1" format="ascii">\n')
        f.write("          " + " ".join(f"{v:.8g}" for v in Umag) + "\n")
        f.write('        </DataArray>\n')

        if UR is not None:
            f.write('        <DataArray type="Float32" Name="UR" NumberOfComponents="3" format="ascii">\n')
            for i in range(nnode):
                f.write(f"          {UR[i,0]:.8g} {UR[i,1]:.8g} {UR[i,2]:.8g}\n")
            f.write('        </DataArray>\n')

        f.write('      </PointData>\n')

        # ---- Points ----
        f.write('      <Points>\n')
        f.write('        <DataArray type="Float32" NumberOfComponents="3" format="ascii">\n')
        for nid in node_ids:
            x, y, z = node_coords[nid]
            f.write(f"          {x:.8g} {y:.8g} {z:.8g}\n")
        f.write('        </DataArray>\n')
        f.write('      </Points>\n')

        # ---- Cells ----
        f.write('      <Cells>\n')

        f.write('        <DataArray type="Int32" Name="connectivity" format="ascii">\n')
        # 太长会影响可读性，分段写
        chunk = 60
        for i in range(0, len(conn), chunk):
            f.write("          " + " ".join(str(int(v)) for v in conn[i:i + chunk]) + "\n")
        f.write('        </DataArray>\n')

        f.write('        <DataArray type="Int32" Name="offsets" format="ascii">\n')
        for i in range(0, len(offsets), chunk):
            f.write("          " + " ".join(str(int(v)) for v in offsets[i:i + chunk]) + "\n")
        f.write('        </DataArray>\n')

        f.write('        <DataArray type="UInt8" Name="types" format="ascii">\n')
        chunk2 = 120
        for i in range(0, len(types), chunk2):
            f.write("          " + " ".join(str(int(v)) for v in types[i:i + chunk2]) + "\n")
        f.write('        </DataArray>\n')

        f.write('      </Cells>\n')

        f.write('    </Piece>\n')
        f.write('  </UnstructuredGrid>\n')
        f.write('</VTKFile>\n')


def load_manifest(snapshot_dir, csv_delim=","):
    """
    读取快照清单。
    优先用 index.csv（更可靠）；如果没有，就扫描目录里的 U_step*.csv。
    返回：[(step, time, csv_path), ...]
    """
    idx_path = os.path.join(snapshot_dir, "index.csv")
    if os.path.isfile(idx_path):
        df = pd.read_csv(idx_path, sep=csv_delim)
        cols = {c.lower(): c for c in df.columns}
        step_col = cols.get("step")
        time_col = cols.get("time")
        file_col = cols.get("file")
        if not (step_col and time_col and file_col):
            raise ValueError(f"index.csv 里找不到 step/time/file 列：{idx_path}")

        items = []
        for _, row in df.iterrows():
            step = int(row[step_col])
            t = float(row[time_col])
            fname = str(row[file_col])
            csv_path = os.path.join(snapshot_dir, fname)
            if os.path.isfile(csv_path):
                items.append((step, t, csv_path))
        items.sort(key=lambda x: x[0])
        return items

    files = [fn for fn in os.listdir(snapshot_dir)
             if fn.lower().endswith(".csv") and fn.startswith("U_step")]

    def step_of(fn):
        m = re.search(r"U_step(\d+)_", fn)
        return int(m.group(1)) if m else 10**18

    files.sort(key=step_of)

    items = []
    for fn in files:
        step = step_of(fn)
        m = re.search(r"_t([0-9Ee+\-\.]+)\.csv$", fn)
        t = float(m.group(1)) if m else np.nan
        items.append((step, t, os.path.join(snapshot_dir, fn)))
    return items


def write_pvd(out_pvd_path, datasets):
    """
    生成 .pvd 文件，把每一帧的 vtu 按时间串起来。
    datasets: [(time, vtu_filename), ...]，vtu_filename 用相对路径（和 pvd 放同目录最省事）
    """
    with open(out_pvd_path, "w", encoding="utf-8") as f:
        f.write('<?xml version="1.0"?>\n')
        f.write('<VTKFile type="Collection" version="0.1" byte_order="LittleEndian">\n')
        f.write("  <Collection>\n")
        for t, vtu_name in datasets:
            if t is None or (isinstance(t, float) and (not np.isfinite(t))):
                t = 0.0
            f.write(f'    <DataSet timestep="{float(t):.12g}" group="" part="0" file="{vtu_name}"/>\n')
        f.write("  </Collection>\n")
        f.write("</VTKFile>\n")


def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))

    # 网格文件（尽量默认同目录；找不到就弹窗选）
    inp_path = os.path.join(script_dir, DEFAULT_INP)
    if not os.path.isfile(inp_path):
        picked = pick_file_dialog("选择 Abaqus 网格文件 .inp",
                                  [("Abaqus INP", "*.inp"), ("All files", "*.*")])
        if not picked:
            print("没有找到/没有选择 inp 文件，程序结束。")
            input("回车退出...")
            return
        inp_path = picked

    # 快照目录（同理：默认 dynimp_snapshots；找不到就选文件夹）
    snap_dir = os.path.join(script_dir, DEFAULT_SNAPSHOT_DIR)
    if not os.path.isdir(snap_dir):
        picked = pick_dir_dialog("选择动力学全场快照目录（例如 dynimp_snapshots）")
        if not picked:
            print("没有找到/没有选择快照目录，程序结束。")
            input("回车退出...")
            return
        snap_dir = picked

    # 输出目录
    out_dir = os.path.join(script_dir, DEFAULT_OUT_DIR)
    os.makedirs(out_dir, exist_ok=True)

    print("读取网格:", inp_path)
    node_coords, elements = read_abaqus_mesh_inp(inp_path)
    node_ids = sorted(node_coords.keys())
    print(f"节点数: {len(node_ids)}")
    print(f"三角单元数: {len(elements)}")

    print("读取快照目录:", snap_dir)
    items = load_manifest(snap_dir, csv_delim=",")  # 如果你的 index.csv 不是逗号分隔，这里改成实际分隔符
    if not items:
        print("快照目录里没有找到快照 CSV（也没有 index.csv），程序结束。")
        input("回车退出...")
        return
    print(f"快照数: {len(items)}")

    missing_total = 0
    pvd_datasets = []

    for k, (step, t, csv_path) in enumerate(items, 1):
        df, ucols, rcols = read_displacement_csv(csv_path)

        disp_map = {}
        rot_map = {} if rcols else None

        # 有些情况下快照里可能不包含所有节点，这里缺的就补 0
        missing = 0
        for nid in node_ids:
            if nid in df.index:
                disp_map[nid] = df.loc[nid, ucols].to_numpy(dtype=float)
                if rcols:
                    rot_map[nid] = df.loc[nid, rcols].to_numpy(dtype=float)
            else:
                disp_map[nid] = np.zeros(3)
                if rot_map is not None:
                    rot_map[nid] = np.zeros(3)
                missing += 1

        missing_total += missing

        # 文件名用纯步号，ParaView 识别时间序列更稳
        vtu_name = f"U_{step:06d}.vtu"
        out_vtu = os.path.join(out_dir, vtu_name)

        write_vtu_unstructured(
            out_vtu,
            node_ids=node_ids,
            node_coords=node_coords,
            elements=elements,
            disp_map=disp_map,
            rot_map=rot_map,
            time_value=t if np.isfinite(t) else None,
        )

        pvd_datasets.append((t if np.isfinite(t) else 0.0, vtu_name))

        if k == 1 or k % 20 == 0 or k == len(items):
            print(f"[{k}/{len(items)}] 写出: {out_vtu}")

    out_pvd = os.path.join(out_dir, DEFAULT_PVD_NAME)
    write_pvd(out_pvd, pvd_datasets)

    if missing_total > 0:
        print(f"提示：有 {missing_total} 次节点数据缺失（已按 0 填充）。")

    print("\n转换完成：")
    print(f"- vtu 文件目录：{out_dir}")
    print(f"- 时间序列文件：{out_pvd}")
    print("ParaView 里打开 series.pvd，Apply 后即可拖动/播放时间。")
    input("\n回车退出...")


if __name__ == "__main__":
    main()
