import numpy as np
import pandas as pd

# ======== 配置部分 ========
input_txt = "final_yz_node_STIF1.mtx"          # Abaqus 刚度矩阵文本 (i j val)
HEAD_N = 1000                                  # 只导出前 N 行/列（左上角 N×N）
output_csv = f"final_yz_node_STIF1_head{HEAD_N}.csv"
CSV_DELIM = ","                                # 分隔符，逗号就是标准CSV；想用空格就改成 " "
FMT = "%.6E"                                   # 科学计数格式
ASSUME_SYMMETRIC = True                        # 若 .mtx 只给上/下三角，可设 True 来补对称项
ADD_ROWCOL_LABELS = False                      # True：带1..N行列号（更易读但更慢）；False：纯数字最快
# ==========================

# 预分配：只建 N×N 子块，避免创建 max_index×max_index 大矩阵
K_head = np.zeros((HEAD_N, HEAD_N), dtype=float)

max_index_seen = 0
nnz_in_head = 0

with open(input_txt, "r") as f:
    for line in f:
        parts = line.split()
        if len(parts) != 3:
            continue

        i = int(parts[0])
        j = int(parts[1])
        val = float(parts[2])

        # 记录全局最大自由度编号（仅用于打印）
        if i > max_index_seen:
            max_index_seen = i
        if j > max_index_seen:
            max_index_seen = j

        # 只填前 N×N 子块
        if i <= HEAD_N and j <= HEAD_N:
            K_head[i - 1, j - 1] = val
            nnz_in_head += 1

            # 可选：补齐对称项（常用于 .mtx 只输出半边的情况）
            if ASSUME_SYMMETRIC and i != j:
                K_head[j - 1, i - 1] = val

if max_index_seen == 0:
    raise RuntimeError("文件里没有读到任何有效的 (i, j, val) 三列数据。")

# 如果实际矩阵阶数 < HEAD_N，就只输出实际大小（避免导出多余的全零行列）
n_out = min(HEAD_N, max_index_seen)
K_out = K_head[:n_out, :n_out]

# 导出 CSV
if not ADD_ROWCOL_LABELS:
    # 最快：直接写 numpy 数组
    np.savetxt(output_csv, K_out, delimiter=CSV_DELIM, fmt=FMT)
else:
    # 带行列标签（可读性强，但比 savetxt 慢一些）
    idx = np.arange(1, n_out + 1)
    df = pd.DataFrame(K_out, index=idx, columns=idx)
    df.to_csv(output_csv, sep=CSV_DELIM, float_format=FMT, index=True, header=True)

print(f"读取完成：全局阶数估计 max_index = {max_index_seen}")
print(f"已导出左上角子矩阵：{n_out} × {n_out} -> {output_csv}")
print(f"子块内读到的条目数（含对称补齐前的原始计数）: {nnz_in_head}")
