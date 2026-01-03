import numpy as np
from scipy.sparse import csc_matrix
from scipy.sparse.linalg import splu, spsolve
from typing import Optional, Sequence, Callable, Tuple, Union
import warnings

class NovelCompositeSubstepAlgorithm:
   
    """
    新型复合子步算法 - Li和Yu (2020)
    是对于传统Bathe方法的改进，通过修改gamma和rho的值可以退化为传统的Bathe方法和rho_inf-Bathe方法
    Bathe方法采用两步，第一步为梯形规则，第二步采用三点后退微分方案。
    特点：
    1. 两子步复合算法，具有可控数值耗散
    2. 无条件稳定，二阶精度
    3. 两个子步始终使用相同的有效刚度矩阵
    4. 通过ρ∞参数控制耗散水平（0:最大耗散，1:无耗散)

    参数：
    - M: 质量矩阵
    - C: 阻尼矩阵
    - K_func: 刚度矩阵函数 K(u) 或常数刚度矩阵
    - rho_inf: 高频耗散参数 (0≤ρ∞≤1)
    - gamma_type: γ类型选择 (1, 2, 3, 4)，推荐使用1或2，其性质较好
    - fixed_dofs: 固定自由度索引列表，默认None表示无固定自由度
    """
        
    def __init__(self, M, C, K_func, rho_inf=0.0, gamma_type=1,
                  F_int_func=None, is_linear=False, fixed_dofs=None):
        # 存储原始系统矩阵
        self.M_full = M
        self.C_full = C
        self.K_func_full = K_func
        self.F_int_func_full = F_int_func
        
        # 处理固定自由度
        self.fixed_dofs = fixed_dofs
        if fixed_dofs is not None:
            self.fixed_dofs = np.asarray(sorted(set(int(i) for i in fixed_dofs)), dtype=int)
            ndof = M.shape[0] if hasattr(M, 'shape') else len(M)
            self.free_mask = np.ones(ndof, dtype=bool)
            self.free_mask[self.fixed_dofs] = False
            self.free_dofs = np.nonzero(self.free_mask)[0]
            
            # 缩减系统矩阵
            self.M = self._extract_free_dofs_matrix(M)
            self.C = self._extract_free_dofs_matrix(C) if C is not None else None
            
            # 包装刚度函数以处理缩减系统
            self.K_func = self._wrap_K_func(K_func)
            if F_int_func is not None:
                self.F_int_func = self._wrap_F_int_func(F_int_func)
            else:
                self.F_int_func = None
        else:
            # 无固定自由度，使用完整系统
            self.free_mask = None
            self.free_dofs = None
            self.fixed_dofs = None
            self.M = M
            self.C = C
            self.K_func = K_func
            self.F_int_func = F_int_func
        
        self.rho_inf = rho_inf
        self.gamma_type = gamma_type
        self.is_linear = is_linear
        
        # 根据ρ∞和γ类型计算γ
        self.gamma = self.compute_gamma(rho_inf, gamma_type)
        
        # 计算系数c1, c2, c3
        self.c1, self.c2, self.c3 = self.compute_coefficients()
        
        # 初始化分解矩阵为None
        self.lu_factor = None
        self._prev_h = None
        self._prev_gamma_h = None
        
    def _extract_free_dofs_matrix(self, matrix):
        """从完整矩阵中提取自由自由度的子矩阵"""
        if matrix is None:
            return None
            
        if hasattr(matrix, 'shape'):
            # 矩阵类型
            if self.free_dofs is not None and len(self.free_dofs) > 0:
                if matrix.shape[0] == matrix.shape[1]:  # 方阵
                    return matrix[np.ix_(self.free_dofs, self.free_dofs)]
                else:  # 向量
                    return matrix[self.free_dofs]
        return matrix
    
    def _wrap_K_func(self, K_func):
        """包装刚度函数以处理缩减系统"""
        if callable(K_func):
            def wrapped_K_func(u_free):
                # 如果有固定自由度，u_free只包含自由自由度
                if self.fixed_dofs is not None:
                    # 创建完整位移向量
                    u_full = np.zeros(self.free_mask.shape[0])
                    u_full[self.free_dofs] = u_free
                    # 计算完整刚度矩阵
                    K_full = K_func(u_full)
                    # 提取自由自由度部分
                    return K_full[np.ix_(self.free_dofs, self.free_dofs)]
                else:
                    return K_func(u_free)
            return wrapped_K_func
        else:
            # 常数刚度矩阵
            if self.fixed_dofs is not None:
                return K_func[np.ix_(self.free_dofs, self.free_dofs)]
            else:
                return K_func
    
    def _wrap_F_int_func(self, F_int_func):
        """包装内力函数以处理缩减系统"""
        if callable(F_int_func):
            def wrapped_F_int_func(u_free):
                if self.fixed_dofs is not None:
                    # 创建完整位移向量
                    u_full = np.zeros(self.free_mask.shape[0])
                    u_full[self.free_dofs] = u_free
                    # 计算完整内力
                    F_full = F_int_func(u_full)
                    # 提取自由自由度部分
                    return F_full[self.free_dofs]
                else:
                    return F_int_func(u_free)
            return wrapped_F_int_func
        else:
            return F_int_func
        
    def compute_gamma(self, rho_inf, gamma_type):
        """计算γ参数"""
        if gamma_type == 1:
            if rho_inf >= 1.0 - 1e-12:
                return 0.5  # ρ∞=1时的特殊情况
            else:
                return (2 - np.sqrt(2*(1 + rho_inf))) / (1 - rho_inf)
        
        elif gamma_type == 2:
            return (2 - np.sqrt(2*(1 - rho_inf))) / (1 + rho_inf)
        
        elif gamma_type == 3:
            return (2 + np.sqrt(2*(1 - rho_inf))) / (1 + rho_inf)
        
        elif gamma_type == 4:
            if rho_inf >= 1.0 - 1e-12:
                # 避免除以零
                return (2 + np.sqrt(2*(1 - 0.95))) / (1 + 0.95)  # 近似处理
            else:
                return (2 + np.sqrt(2*(1 + rho_inf))) / (1 - rho_inf)
        else:
            raise ValueError("gamma_type must be 1, 2, 3, or 4")
        
    def compute_coefficients(self):
        """计算系数c1, c2, c3 (公式21)"""
        gamma = self.gamma
        c1 = (3*gamma - gamma**2 - 1) / (2*gamma)
        c2 = (1 - gamma) / (2*gamma)
        c3 = gamma / 2
        return c1, c2, c3

    def compute_effective_stiffness_linear(self, h):
        """计算线性问题的有效刚度矩阵"""
        gamma = self.gamma
        factor = gamma * h / 2
        
        # 有效刚度矩阵: (γh/2)^2 * K + (γh/2) * C + M
        K_eff = self.M.copy()
        
        if isinstance(K_eff, np.ndarray):
            if self.C is not None:
                K_eff += factor * self.C
            K_eff += (factor**2) * self.K_func(None)  # 线性问题，刚度矩阵与位移无关
        else:
            # 稀疏矩阵处理
            if self.C is not None:
                K_eff += factor * self.C
            K_eff += (factor**2) * self.K_func(None)
        
        return K_eff

    def step_linear(self, u_t, v_t, a_t, t, h, F_func):
        """
        线性问题的时间步进
        """
        gamma = self.gamma
        c1, c2, c3 = self.c1, self.c2, self.c3
        
        # 计算有效刚度矩阵
        K_eff = self.compute_effective_stiffness_linear(h)
        
        # 第一子步时间
        t_gamma = t + gamma * h
        
        # 计算右端项 R1
        if isinstance(self.M, np.ndarray):
            term_v = v_t + (gamma * h / 2) * a_t
            term_u = u_t + gamma * h * v_t + ((gamma * h)**2 / 4) * a_t
            
            if callable(F_func):
                F_gamma = F_func(t_gamma)
                if self.fixed_dofs is not None and hasattr(F_gamma, '__len__'):
                    # 提取自由自由度的荷载
                    F_gamma = F_gamma[self.free_dofs]
            else:
                F_gamma = F_func
            
            R1 = F_gamma - self.C @ term_v - self.K_func(None) @ term_u
            
            # 求解线性系统
            if (self.lu_factor is None or self._prev_h != h or 
                self._prev_gamma_h != gamma * h):
                self.lu_factor = np.linalg.solve(K_eff, np.eye(K_eff.shape[0]))
                self._prev_h = h
                self._prev_gamma_h = gamma * h
            
            a_gamma = self.lu_factor @ R1
        else:
            # 稀疏矩阵处理
            term_v = v_t + (gamma * h / 2) * a_t
            term_u = u_t + gamma * h * v_t + ((gamma * h)**2 / 4) * a_t
            
            if callable(F_func):
                F_gamma = F_func(t_gamma)
                if self.fixed_dofs is not None and hasattr(F_gamma, '__len__'):
                    # 提取自由自由度的荷载
                    F_gamma = F_gamma[self.free_dofs]
            else:
                F_gamma = F_func
            
            R1 = F_gamma - self.C @ term_v - self.K_func(None) @ term_u
            
            if (self.lu_factor is None or self._prev_h != h or 
                self._prev_gamma_h != gamma * h):
                self.lu_factor = splu(csc_matrix(K_eff))
                self._prev_h = h
                self._prev_gamma_h = gamma * h
            
            a_gamma = self.lu_factor.solve(R1)
        
        # 更新第一子步的速度和位移
        v_gamma = v_t + (gamma * h / 2) * (a_t + a_gamma)
        u_gamma = u_t + (gamma * h / 2) * (v_t + v_gamma)
        
        # 第二步：第二子步
        t_next = t + h
        
        # 计算右端项 R2
        term_v2 = v_t + h * (c1 * a_t + c2 * a_gamma)
        term_u2 = (u_t + h * (c1 * v_t + c2 * v_gamma) + 
                    h * c3 * v_t + 
                    h**2 * c3 * (c1 * a_t + c2 * a_gamma))
        
        if callable(F_func):
            F_next = F_func(t_next)
            if self.fixed_dofs is not None and hasattr(F_next, '__len__'):
                # 提取自由自由度的荷载
                F_next = F_next[self.free_dofs]
        else:
            F_next = F_func
        
        R2 = F_next - self.C @ term_v2 - self.K_func(None) @ term_u2
        
        # 求解线性系统
        if isinstance(self.M, np.ndarray):
            a_next = self.lu_factor @ R2
        else:
            a_next = self.lu_factor.solve(R2)
        
        # 更新第二子步的速度和位移
        v_next = v_t + h * (c1 * a_t + c2 * a_gamma + c3 * a_next)
        u_next = u_t + h * (c1 * v_t + c2 * v_gamma + c3 * v_next)
        
        return u_next, v_next, a_next

    def _extract_free_dofs_vector(self, vector):
        """从完整向量中提取自由自由度的子向量"""
        if vector is None:
            return None
        if self.fixed_dofs is not None and hasattr(vector, '__len__'):
            return vector[self.free_dofs]
        return vector
    
    def _reconstruct_full_vector(self, free_vector, ndof=None):
        """从自由自由度向量重建完整向量"""
        if self.fixed_dofs is None:
            return free_vector
        
        if ndof is None:
            ndof = self.free_mask.shape[0]
        
        full_vector = np.zeros(ndof)
        if free_vector is not None:
            full_vector[self.free_dofs] = free_vector
        return full_vector

    def solve_bathe(self, t_range, h, F_func, u0, v0, is_linear=None,
                    store_every: int = 1,
                    progress_every: int = 200,
                    progress_prefix: str = "[Bathe]",
                    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        求解动力系统（线性）
        
        参数:
        - t_range: 时间范围 (开始, 结束)
        - h: 时间步长
        - F_func: 外力函数 F(t) 或外力向量
        - u0, v0: 初始位移和速度
        - is_linear: 是否线性问题 (None: 自动判断)
        - store_every: 每隔多少步存储一次结果
        - progress_every: 每隔多少步打印一次进度（0或None表示不打印）
        - progress_prefix: 进度打印前缀
        
        返回:
        - t_sol: 时间点数组
        - u_sol: 位移解数组（完整自由度）
        - v_sol: 速度解数组（完整自由度）
        - a_sol: 加速度解数组（完整自由度）
        """
        if is_linear is None:
            is_linear = self.is_linear
        
        t_start, t_end = t_range
        n_steps = int(np.floor((t_end - t_start) / h + 1e-12))
        if abs(n_steps * h - (t_end - t_start)) > 1e-12:
            n_steps += 1
        
        # 确定完整系统的自由度数量
        if self.fixed_dofs is not None:
            ndof_full = self.free_mask.shape[0]
        else:
            # 从矩阵M的形状确定自由度数量
            if hasattr(self.M_full, 'shape'):
                ndof_full = self.M_full.shape[0]
            else:
                # 如果没有固定自由度，从当前M的形状确定
                if hasattr(self.M, 'shape'):
                    ndof_full = self.M.shape[0]
                else:
                    # 默认为初始条件长度，如果u0不为None
                    if u0 is not None:
                        ndof_full = len(u0)
                    elif v0 is not None:
                        ndof_full = len(v0)
                    else:
                        # 如果都无法确定，使用M的长度
                        ndof_full = len(self.M) if hasattr(self.M, '__len__') else 1
        
        # 处理初始条件：如果为None则设为0
        if u0 is None:
            u0 = np.zeros(ndof_full, dtype=float)
        else:
            u0 = np.asarray(u0, dtype=float).ravel()
        
        if v0 is None:
            v0 = np.zeros(ndof_full, dtype=float)
        else:
            v0 = np.asarray(v0, dtype=float).ravel()
        
        # 检查初始条件维度
        if u0.size != ndof_full or v0.size != ndof_full:
            raise ValueError(f"初始条件维度不匹配：u0长度={u0.size}, v0长度={v0.size}, 系统自由度={ndof_full}")
        
        # 提取自由自由度的初始条件
        u0_free = self._extract_free_dofs_vector(u0)
        v0_free = self._extract_free_dofs_vector(v0)
        
        if u0_free is None or v0_free is None:
            raise ValueError("初始条件u0和v0不能为None")
        
        # 初始化存储数组
        t_sol = []
        u_sol = []
        v_sol = []
        a_sol = []
        
        # 当前状态（自由自由度）
        u_curr = u0_free.copy()
        v_curr = v0_free.copy()
        
        # 计算初始加速度，默认线性问题
        if is_linear:
            if callable(F_func):
                F0 = F_func(t_start)
                if self.fixed_dofs is not None and hasattr(F0, '__len__'):
                    # 提取自由自由度的荷载
                    F0 = F0[self.free_dofs]
            else:
                F0 = self._extract_free_dofs_vector(F_func)
            
            if isinstance(self.M, np.ndarray):
                R0 = F0 - self.C @ v_curr - self.K_func(None) @ u_curr
                a_curr = np.linalg.solve(self.M, R0)
            else:
                R0 = F0 - self.C @ v_curr - self.K_func(None) @ u_curr
                a_curr = spsolve(self.M, R0)
        else:
            # 非线性问题需要迭代，这里简化为零加速度
            warnings.warn("非线性求解未完全实现，使用零初始加速度")
            a_curr = np.zeros_like(u_curr)
        
        # 记录初始状态
        def record_state(t, u_free, v_free, a_free):
            """记录完整自由度的状态"""
            u_full = self._reconstruct_full_vector(u_free, ndof_full)
            v_full = self._reconstruct_full_vector(v_free, ndof_full)
            a_full = self._reconstruct_full_vector(a_free, ndof_full)
            
            t_sol.append(t)
            u_sol.append(u_full)
            v_sol.append(v_full)
            a_sol.append(a_full)
        
        record_state(t_start, u_curr, v_curr, a_curr)
        
        # 时间步进
        for n in range(n_steps):
            t_curr = t_start + n * h
            t_next = min(t_start + (n + 1) * h, t_end)
            dt = t_next - t_curr
            
            if dt <= 0:
                break
                
            # ---- 进度打印 ----
            if progress_every and (n == 0 or (n + 1) % progress_every == 0 or 
                                abs(t_next - t_end) < 1e-12):
                step_id = n + 1
                pct = 100.0 * (t_next - t_start) / (t_end - t_start) if (t_end - t_start) > 0 else 0.0
                print(
                    f"{progress_prefix} step {step_id}/{n_steps}  "
                    f"t={t_next:.6f}/{t_end:.6f}  ({pct:.1f}%)",
                    flush=True
                )
            
            if abs(dt - h) > 1e-12:
                # 重置分解矩阵，强制重新计算
                self.lu_factor = None
                self._prev_h = None
                self._prev_gamma_h = None
            
            if is_linear:
                u_next, v_next, a_next = self.step_linear(
                    u_curr, v_curr, a_curr, t_curr, dt, F_func
                )
            else:
                warnings.warn("非线性求解未完全实现，使用线性近似")
                u_next, v_next, a_next = self.step_linear(
                    u_curr, v_curr, a_curr, t_curr, dt, F_func
                )
            
            # 更新当前状态
            u_curr, v_curr, a_curr = u_next, v_next, a_next
            
            # 存储结果
            if (n + 1) % max(1, int(store_every)) == 0 or abs(t_next - t_end) < 1e-12:
                record_state(t_next, u_curr, v_curr, a_curr)
        
        # 转换为numpy数组
        return (np.array(t_sol), 
                np.vstack(u_sol), 
                np.vstack(v_sol), 
                np.vstack(a_sol))
