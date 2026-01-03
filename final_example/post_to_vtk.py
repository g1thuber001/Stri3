#post_to_vtk.py
import os
import re
import numpy as np
import pandas as pd

#参考的inp文件和结点位移文件
DEFAULT_INP = "final_yz_node.inp"
DEFAULT_XLSX = "xxmesh_displacement_by_node.xlsx"


def pick_file_dialog(title, filetypes):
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


def read_abaqus_mesh_inp(filename, tri_types=None):
    """
    读取 Abaqus .inp 的节点和三节点三角单元
    支持：S3, S3R, STRI3, CPS3, CPS3R, CPE3, CPE3R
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


def read_displacement_excel(xlsx_path):

    df = pd.read_excel(xlsx_path)

    if "Unnamed: 0" in df.columns:
        df = df.set_index("Unnamed: 0")
    else:

        if df.shape[1] >= 2 and np.issubdtype(df.iloc[:, 0].dtype, np.number):
            df = df.set_index(df.columns[0])

    # 统一列名大写
    df.columns = [str(c).upper() for c in df.columns]

    if all(c in df.columns for c in ["U1", "U2", "U3"]):
        ucols = ["U1", "U2", "U3"]
    elif all(c in df.columns for c in ["UX", "UY", "UZ"]):
        ucols = ["UX", "UY", "UZ"]
    else:
        raise ValueError(f"Excel里找不到 U1/U2/U3 或 UX/UY/UZ 列。当前列：{list(df.columns)}")

    # 可选旋转
    rcols = ["UR1", "UR2", "UR3"] if all(c in df.columns for c in ["UR1", "UR2", "UR3"]) else None

    # index 转成 int（避免 1.0 这种）
    try:
        df.index = df.index.astype(int)
    except Exception:
        pass

    return df, ucols, rcols


def write_vtk_unstructured(out_vtk, node_ids, node_coords, elements, disp_map, rot_map=None):
    """
    写 ParaView 可读的 legacy ASCII VTK:
      - 有 elements：三角面网格（推荐：云图/变形更好）
      - 无 elements：点集（也能看箭头/点云）
    """
    nnode = len(node_ids)
    nid2vtk = {nid: i for i, nid in enumerate(node_ids)}

    with open(out_vtk, "w", encoding="utf-8") as f:
        f.write("# vtk DataFile Version 3.0\n")
        f.write("FE nodal results\n")
        f.write("ASCII\n")
        f.write("DATASET UNSTRUCTURED_GRID\n")

        # POINTS
        f.write(f"POINTS {nnode} float\n")
        for nid in node_ids:
            x, y, z = node_coords[nid]
            f.write(f"{x:.16g} {y:.16g} {z:.16g}\n")

        # elem
        if elements:
            ncell = len(elements)
            total = ncell * (1 + 3)
            f.write(f"CELLS {ncell} {total}\n")
            for _, conn in elements:
                i1 = nid2vtk[conn[0]]
                i2 = nid2vtk[conn[1]]
                i3 = nid2vtk[conn[2]]
                f.write(f"3 {i1} {i2} {i3}\n")

            f.write(f"CELL_TYPES {ncell}\n")
            f.write(("5\n" * ncell))  # VTK_TRIANGLE=5
        else:
            # 点集：每个点一个 vertex cell
            f.write(f"CELLS {nnode} {nnode * 2}\n")
            for i in range(nnode):
                f.write(f"1 {i}\n")
            f.write(f"CELL_TYPES {nnode}\n")
            f.write(("1\n" * nnode))  # VTK_VERTEX=1

        f.write(f"POINT_DATA {nnode}\n")

        f.write("VECTORS U float\n")
        Umag = []
        for nid in node_ids:
            u = disp_map.get(nid, np.zeros(3))
            f.write(f"{u[0]:.16g} {u[1]:.16g} {u[2]:.16g}\n")
            Umag.append(float(np.linalg.norm(u)))

        f.write("SCALARS Umag float 1\n")
        f.write("LOOKUP_TABLE default\n")
        for val in Umag:
            f.write(f"{val:.16g}\n")

        if rot_map is not None:
            f.write("VECTORS UR float\n")
            for nid in node_ids:
                r = rot_map.get(nid, np.zeros(3))
                f.write(f"{r[0]:.16g} {r[1]:.16g} {r[2]:.16g}\n")


def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))

    inp_path = os.path.join(script_dir, DEFAULT_INP)
    xlsx_path = os.path.join(script_dir, DEFAULT_XLSX)

    if not os.path.isfile(inp_path):
        picked = pick_file_dialog("选择 Abaqus 网格文件 .inp", [("Abaqus INP", "*.inp"), ("All files", "*.*")])
        if not picked:
            print("未找到/未选择 inp 文件，退出。")
            input("回车退出...")
            return
        inp_path = picked

    if not os.path.isfile(xlsx_path):
        picked = pick_file_dialog("选择结点位移 Excel（xxmesh_displacement_by_node.xlsx）", [("Excel", "*.xlsx"), ("All files", "*.*")])
        if not picked:
            print("未找到/未选择 xlsx 文件，退出。")
            input("回车退出...")
            return
        xlsx_path = picked

    print("读取网格:", inp_path)
    node_coords, elements = read_abaqus_mesh_inp(inp_path)
    node_ids = sorted(node_coords.keys())

    print("读取位移:", xlsx_path)
    df, ucols, rcols = read_displacement_excel(xlsx_path)

    disp_map = {}
    rot_map = {} if rcols else None

    # 把 Excel 位移映射到每个 node_id
    missing_count = 0
    for nid in node_ids:
        if nid in df.index:
            u = df.loc[nid, ucols].to_numpy(dtype=float)
            disp_map[nid] = u
            if rcols:
                rot_map[nid] = df.loc[nid, rcols].to_numpy(dtype=float)
        else:
            disp_map[nid] = np.zeros(3)
            if rot_map is not None:
                rot_map[nid] = np.zeros(3)
            missing_count += 1

    out_dir = os.path.dirname(os.path.abspath(xlsx_path))
    stem = os.path.splitext(os.path.basename(xlsx_path))[0]
    out_vtk = os.path.join(out_dir, f"{stem}_paraview.vtk")

    print(f"节点数: {len(node_ids)}")
    print(f"三角单元数: {len(elements)}  （为 0 就会输出点云）")
    print(f"Excel中缺失节点数（自动补0）: {missing_count}")
    print("写出:", out_vtk)

    write_vtk_unstructured(out_vtk, node_ids, node_coords, elements, disp_map, rot_map=rot_map)

    print("\n完成！ParaView 打开该 vtk 后：")
    print("1) Coloring 选 Umag 做云图")
    print("2) Filter -> Warp By Vector，Vectors 选 U，可看变形")
    input("\n回车退出...")


if __name__ == "__main__":
    main()
