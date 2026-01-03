#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
implicit_dynamics_sparse_hht_v3.py

稀疏版线性隐式动力学（HHT-α / Newmark 形式），适配：
- K_ff : scipy.sparse CSR/CSC
- M_f  : lumped mass 对角向量 (n,)
- P(t) : 标量幅值 amp(t) * P_base_f

新增：
- on_step 回调：每当保存一步时，把 (k, t, u_f, v_f, a_f) 传给用户，便于写 VTK/自定义输出，
  这样不需要把全场时程存在内存里。
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Callable, Optional, Sequence, Tuple

import numpy as np
from scipy.sparse import csr_matrix, diags
from scipy.sparse.linalg import splu


@dataclass(frozen=True)
class HHTParams:
    alpha: float
    gamma: float
    beta: float


def hht_parameters(alpha: float) -> HHTParams:
    """
    Abaqus/Standard-like 取值：
      gamma = 0.5 - alpha
      beta  = (1 - alpha)^2 / 4
    常用 alpha ∈ [-0.33, 0]
    """
    alpha = float(alpha)
    gamma = 0.5 - alpha
    beta = (1.0 - alpha) ** 2 / 4.0
    return HHTParams(alpha=alpha, gamma=gamma, beta=beta)


def _prepare_lu(K: csr_matrix, Mdiag: np.ndarray, prm: HHTParams, dt: float):
    a0 = 1.0 / (prm.beta * dt * dt)
    Keff = (1.0 + prm.alpha) * K
    Keff = Keff.tocsr() + diags(a0 * Mdiag, 0, shape=K.shape, format="csr")
    lu = splu(Keff.tocsc())
    return lu, a0


def solve_linear_dynamic_hht_sparse_stream(
    *,
    K_ff: csr_matrix,
    P_base_f: np.ndarray,
    total_time: float,
    dt: float,
    amp: Callable[[float], float],
    alpha: float = -0.05,
    M_f_diag: Optional[np.ndarray] = None,
    M_diag: Optional[np.ndarray] = None,  # backward alias
    u0: Optional[np.ndarray] = None,
    v0: Optional[np.ndarray] = None,
    store_every: int = 1,
    on_step: Optional[Callable[[int, float, np.ndarray, np.ndarray, np.ndarray], None]] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    稀疏 HHT-α，流式输出版本。

    返回：
      t_hist : (nstore,) 保存时刻
      u_last : (n,) 最后一步位移（自由DOF）
      v_last : (n,) 最后一步速度（自由DOF）

    如果你希望同时拿到每一步的位移时程，用 on_step 在外部接收并写文件。
    """
    if M_f_diag is None:
        if M_diag is None:
            raise ValueError("Provide M_f_diag (or legacy keyword M_diag)")
        M_f_diag = M_diag

    K = K_ff.tocsr()
    n = K.shape[0]
    Mvec = np.asarray(M_f_diag, dtype=float).ravel()
    if Mvec.size != n:
        raise ValueError("M_f_diag must have length n")

    P0 = np.asarray(P_base_f, dtype=float).ravel()
    if P0.size != n:
        raise ValueError("P_base_f must have length n")

    total_time = float(total_time)
    dt = float(dt)
    if total_time <= 0 or dt <= 0:
        raise ValueError("total_time and dt must be positive")

    prm = hht_parameters(alpha)

    # steps count (like v2)
    nstep = int(np.floor(total_time / dt + 1e-12))
    if abs(nstep * dt - total_time) > 1e-12:
        nstep += 1

    u_n = np.zeros(n, dtype=float) if u0 is None else np.asarray(u0, dtype=float).ravel().copy()
    v_n = np.zeros(n, dtype=float) if v0 is None else np.asarray(v0, dtype=float).ravel().copy()
    if u_n.size != n or v_n.size != n:
        raise ValueError("u0/v0 must have length n")

    # initial acceleration: M a0 = P(0) - K u0
    rhs_a0 = amp(0.0) * P0 - (K @ u_n)
    a_n = np.zeros_like(u_n)
    nz = np.abs(Mvec) > 0
    a_n[nz] = rhs_a0[nz] / Mvec[nz]

    store_every = max(1, int(store_every))

    # initial LU for dt
    lu, a0 = _prepare_lu(K, Mvec, prm, dt)

    # storage of times only (small)
    t_hist = [0.0]
    if on_step is not None:
        on_step(0, 0.0, u_n, v_n, a_n)

    t_n = 0.0
    for k in range(nstep):
        t_np1 = min((k + 1) * dt, total_time)
        dt_use = t_np1 - t_n
        if dt_use <= 0:
            break

        # if last step is shorter, rebuild LU once
        if abs(dt_use - dt) > 1e-12:
            lu, a0 = _prepare_lu(K, Mvec, prm, dt_use)

        # Newmark predictors
        u_pred = u_n + dt_use * v_n + (dt_use ** 2) * (0.5 - prm.beta) * a_n
        v_pred = v_n + dt_use * (1.0 - prm.gamma) * a_n

        P_n = amp(t_n) * P0
        P_np1 = amp(t_np1) * P0

        # RHS: a0*M*u_pred + (1+α)P_{n+1} - α P_n + α K u_n
        rhs = a0 * (Mvec * u_pred) + (1.0 + prm.alpha) * P_np1 - prm.alpha * P_n + prm.alpha * (K @ u_n)

        # solve
        u_np1 = lu.solve(rhs)

        # update a, v
        a_np1 = a0 * (u_np1 - u_pred)
        v_np1 = v_pred + prm.gamma * dt_use * a_np1

        u_n, v_n, a_n = u_np1, v_np1, a_np1
        t_n = t_np1

        if ((k + 1) % store_every) == 0 or abs(t_n - total_time) < 1e-12:
            t_hist.append(t_n)
            if on_step is not None:
                on_step(k + 1, t_n, u_n, v_n, a_n)

    return np.asarray(t_hist, dtype=float), u_n.copy(), v_n.copy()
