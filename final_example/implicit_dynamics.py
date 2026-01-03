# implicit_dynamics.py
"""
用于已组装 STRI3 系统的线性隐式动力学（类似 Abaqus/Standard）。

我们求解*线性*二阶系统（默认不包含物理阻尼）：
    M ü + K u = P(t)

- 迪里克雷位移约束通过消去固定自由度（fixed DOF elimination）来处理（数值上更干净稳定）。
- 采用 HHT-α（Hilber–Hughes–Taylor）方法，遵循 Abaqus/Standard 的参数约定：
    alpha = 0      -> Newmark 平均加速度法（梯形法）
    alpha < 0      -> 算法性高频阻尼（数值阻尼，用于抑制高频振荡）

对于无阻尼的线性情形，HHT-α 只会修改刚度项和外载项（带“滞后/加权”），
而质量项仍然取在 (n+1) 步：

    M a_{n+1} + K[(1+α)u_{n+1} - α u_n] = (1+α)P_{n+1} - α P_n

这与常见教材中使用 α' >= 0 的写法等价，可通过映射 α' = -α 来对应。
"""


from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np


def piecewise_linear_amplitude(
    t_pts: Sequence[float],
    a_pts: Sequence[float],
) -> Callable[[float], float]:
    """
    Piecewise-linear amplitude a(t) defined by (t_pts, a_pts).
    - t <= t_pts[0] -> a_pts[0]
    - t >= t_pts[-1] -> a_pts[-1]
    """
    t = np.asarray(t_pts, dtype=float).ravel()
    a = np.asarray(a_pts, dtype=float).ravel()
    if t.size != a.size or t.size < 2:
        raise ValueError("t_pts and a_pts must have same length >= 2")
    if not np.all(np.diff(t) >= 0):
        raise ValueError("t_pts must be non-decreasing")

    def _amp(tt: float) -> float:
        tt = float(tt)
        if tt <= t[0]:
            return float(a[0])
        if tt >= t[-1]:
            return float(a[-1])
        i = int(np.searchsorted(t, tt, side="right") - 1)
        t0, t1 = t[i], t[i + 1]
        a0, a1 = a[i], a[i + 1]
        if t1 == t0:
            return float(a1)
        w = (tt - t0) / (t1 - t0)
        return float((1.0 - w) * a0 + w * a1)

    return _amp


@dataclass(frozen=True)
class HHTParams:
    alpha: float
    beta: float
    gamma: float


def hht_parameters(alpha: float) -> HHTParams:
    """
    Abaqus/Standard convention (alpha in [-1/3, 0]):

        gamma = 0.5 - alpha
        beta  = (1 - alpha)^2 / 4

    alpha = 0 -> Newmark average acceleration (gamma=0.5, beta=0.25)
    """
    alpha = float(alpha)
    gamma = 0.5 - alpha
    beta = (1.0 - alpha) ** 2 / 4.0
    return HHTParams(alpha=alpha, beta=beta, gamma=gamma)


def _add_diag_inplace(A: np.ndarray, d: np.ndarray) -> None:
    """A += diag(d) in-place."""
    n = A.shape[0]
    A.flat[:: n + 1] += d


def _cholesky_solve(L: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Solve (L L^T) x = b."""
    y = np.linalg.solve(L, b)
    return np.linalg.solve(L.T, y)


def solve_linear_dynamic_hht(
    K: np.ndarray,
    M_diag: np.ndarray,
    P_base: np.ndarray,
    fixed_dofs: Sequence[int],
    total_time: float,
    dt: float,
    amp: Callable[[float], float],
    alpha: float = -0.05,
    u0: Optional[np.ndarray] = None,
    v0: Optional[np.ndarray] = None,
    store_every: int = 1,
    progress_every: int = 200,          # 新增：每隔多少步打印一次；设0/None表示不打印
    progress_prefix: str = "[HHT]",     # 新增：打印前缀
) -> Tuple[np.ndarray, np.ndarray]:

    """
    Integrate:
        M u_ddot + K u = P(t)
    using HHT-α (Abaqus/Standard-like), with lumped mass (diagonal) M.

    Returns
    -------
    t_hist : (nrec,)
    u_hist : (nrec, ndof)  full displacement history (including fixed DOFs as zeros)
    """
    K = np.asarray(K, dtype=float)
    M_diag = np.asarray(M_diag, dtype=float).ravel()
    P_base = np.asarray(P_base, dtype=float).ravel()

    if K.ndim != 2 or K.shape[0] != K.shape[1]:
        raise ValueError("K must be square")
    ndof = K.shape[0]
    if M_diag.size != ndof or P_base.size != ndof:
        raise ValueError("M_diag and P_base must have length ndof")

    total_time = float(total_time)
    dt = float(dt)
    if total_time <= 0 or dt <= 0:
        raise ValueError("total_time and dt must be positive")

    # number of steps (include last partial)
    nstep = int(np.floor(total_time / dt + 1e-12))
    if abs(nstep * dt - total_time) > 1e-12:
        nstep += 1

    # fixed/free DOFs
    fixed = np.array(sorted(set(int(i) for i in fixed_dofs)), dtype=int)
    mask = np.ones(ndof, dtype=bool)
    if fixed.size:
        mask[fixed] = False
    free = np.nonzero(mask)[0]

    # reduced system
    K_ff = K[np.ix_(free, free)]
    M_f = M_diag[free]
    P0_f = P_base[free]

    # initial conditions
    u_full = np.zeros(ndof, dtype=float) if u0 is None else np.asarray(u0, dtype=float).ravel().copy()
    v_full = np.zeros(ndof, dtype=float) if v0 is None else np.asarray(v0, dtype=float).ravel().copy()
    if u_full.size != ndof or v_full.size != ndof:
        raise ValueError("u0/v0 must have length ndof")

    u_n = u_full[free].copy()
    v_n = v_full[free].copy()

    # HHT/Newmark params
    prm = hht_parameters(alpha)

    def newmark_constants(dt_use: float) -> float:
        return 1.0 / (prm.beta * dt_use * dt_use)  # a0

    # initial acceleration from physical equilibrium at t=0:
    #    M a0 = P(0) - K u0   (reduced, diagonal M)
    P_t0 = amp(0.0) * P0_f
    rhs_a0 = P_t0 - K_ff @ u_n
    a_n = np.zeros_like(u_n)
    nz = np.abs(M_f) > 0
    a_n[nz] = rhs_a0[nz] / M_f[nz]

    rec_t: List[float] = []
    rec_u: List[np.ndarray] = []

    def record(tt: float, u_free: np.ndarray) -> None:
        u_out = np.zeros(ndof, dtype=float)
        u_out[free] = u_free
        rec_t.append(tt)
        rec_u.append(u_out)

    record(0.0, u_n)

    # pre-factor for constant dt
    dt_use = dt
    a0 = newmark_constants(dt_use)

    # Keff = (1+alpha)K + a0*M
    K_eff = (1.0 + prm.alpha) * K_ff
    K_eff = K_eff.copy()
    _add_diag_inplace(K_eff, a0 * M_f)
    L = np.linalg.cholesky(K_eff)

    # time loop
    for n in range(nstep):
        t_n = n * dt
        t_np1 = min((n + 1) * dt, total_time)
        dt_n = t_np1 - t_n
        if dt_n <= 0:
            break
        # ---- progress print（新增）----
        if progress_every:
            step_id = n + 1  # 从1开始更符合习惯
            if step_id == 1 or (step_id % progress_every == 0) or abs(t_np1 - total_time) < 1e-12:
                pct = 100.0 * (t_np1 / total_time) if total_time > 0 else 0.0
                print(
                    f"{progress_prefix} step {step_id}/{nstep}  "
                    f"t={t_np1:.6f}/{total_time:.6f}  ({pct:.1f}%)",
                    flush=True
                )
        # ----------------------------
        # last step shorter -> rebuild Keff
        if abs(dt_n - dt_use) > 1e-12:
            dt_use = dt_n
            a0 = newmark_constants(dt_use)
            K_eff = (1.0 + prm.alpha) * K_ff
            K_eff = K_eff.copy()
            _add_diag_inplace(K_eff, a0 * M_f)
            L = np.linalg.cholesky(K_eff)

        # Newmark predictors
        u_pred = u_n + dt_use * v_n + (dt_use ** 2) * (0.5 - prm.beta) * a_n
        v_pred = v_n + dt_use * (1.0 - prm.gamma) * a_n

        # loads
        P_n = amp(t_n) * P0_f
        P_np1 = amp(t_np1) * P0_f

        # HHT-α effective RHS (undamped):
        #   (a0 M + (1+α)K) u_{n+1} =
        #       a0 M u_pred + (1+α)P_{n+1} - α P_n + α K u_n
        rhs = (
            a0 * (M_f * u_pred)
            + (1.0 + prm.alpha) * P_np1
            - prm.alpha * P_n
            + prm.alpha * (K_ff @ u_n)
        )

        # solve u_{n+1}
        u_np1 = _cholesky_solve(L, rhs)

        # update acceleration/velocity
        a_np1 = a0 * (u_np1 - u_pred)
        v_np1 = v_pred + prm.gamma * dt_use * a_np1

        # advance
        u_n, v_n, a_n = u_np1, v_np1, a_np1

        if (n + 1) % max(1, int(store_every)) == 0 or abs(t_np1 - total_time) < 1e-12:
            record(t_np1, u_n)

    return np.asarray(rec_t, dtype=float), np.vstack(rec_u)
