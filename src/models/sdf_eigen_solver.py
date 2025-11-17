import numpy as np
from scipy import sparse
from scipy.sparse.linalg import eigs
from scipy.stats import norm
from scipy.interpolate import LinearNDInterpolator, griddata
import time
import matplotlib.pyplot as plt
from numpy.polynomial.hermite import hermgauss
import torch

class SDFEigenSolver:
    """
    基于Hansen & Scheinkman (2012, PNAS)方法的SDF求解器
    
    该求解器通过求解函数f和g的不动点来构建解，并从此解中内生推导SDF。
    严格遵循论文中的四步算法：
    1. 求解Perron-Frobenius问题 (找到e和λ)
    2. 迭代求解不动点g(s)
    3. 还原最终解f(s)
    4. 计算SDF
    """
    
    def __init__(self, params, path):
        """
        初始化SDF特征值求解器
        
        参数:
        params: 包含以下键的字典
            - beta: 主观贴现因子
            - gamma: 相对风险厌恶系数
            - psi: 跨期替代弹性 (EIS)
            - alpha_coeff: [α0, α1, α2, α3, α4, α5] 消费方程系数
            - eta_coeff: [η0, η1, η2] 资本增长方程系数
            - rho_x: 外生状态自回归系数
            - x_bar: 外生状态均值
            - sigma_x: 外生状态波动率
            - nx: x网格点数量
            - x_min, x_max: x的范围
            - nc: c网格点数量
            - c_min, c_max: c的范围
            - nv: 高斯-埃尔米特求积点数量
            - max_iter: 不动点迭代最大次数
            - tol: 收敛容差
        """
        print("--- SDFEigenSolver Initialization ---")
        self.params = params
        print(f"  Parameters received: {list(params.keys())}")
        
        # 偏好参数
        self.beta = params['beta']
        self.gamma = params['gamma']
        self.psi = params['psi']
        
        # 计算派生参数
        if abs(self.psi - 1.0) < 1e-9:
            raise ValueError("psi cannot be 1 (rho will be undefined)")
        self.rho = 1.0 / self.psi
        
        if abs(1.0 - self.rho) < 1e-9:
            raise ValueError("rho cannot be 1 (alpha calculation failed)")
        if abs(1.0 - self.gamma) < 1e-9:
            raise ValueError("gamma cannot be 1 (alpha calculation failed)")
        self.alpha = (1.0 - self.gamma) / (1.0 - self.rho)
        
        print(f"  Derived parameters: rho={self.rho:.4f}, alpha={self.alpha:.4f}")
        
        # 模型系数
        self.alpha_coeff = params['alpha_coeff']  # [α0, α1, α2, α3, α4, α5]
        self.eta_coeff = params['eta_coeff']      # [η0, η1, η2]
        
        # 外生过程参数
        self.rho_x = params['rho_x']
        self.x_bar = params['x_bar']
        self.sigma_x = params['sigma_x']
        
        # 网格设置
        self.nx = params.get('nx', 50)
        self.nc = params.get('nc', 50)
        self.x_grid = np.linspace(params.get('x_min', -3), params.get('x_max', 1), self.nx)
        self.c_grid = np.linspace(params.get('c_min', -2), params.get('c_max', 2), self.nc)
        self.n_states = self.nx * self.nc
        
        print(f"  State space: x_grid [{self.x_grid[0]:.2f}, {self.x_grid[-1]:.2f}] with {self.nx} points")
        print(f"               c_grid [{self.c_grid[0]:.2f}, {self.c_grid[-1]:.2f}] with {self.nc} points")
        print(f"               Total states: {self.n_states}")
        
        # 高斯-埃尔米特求积
        self.nv = params.get('nv', 10)
        self.quad_points, self.quad_weights = hermgauss(self.nv)
        # 标准化权重 (hermgauss返回的权重需要除以sqrt(pi))
        self.quad_weights = self.quad_weights / np.sqrt(np.pi)
        print(f"  Quadrature: {self.nv} Gauss-Hermite points")
        
        # 迭代参数
        self.max_iter = params.get('max_iter', 1000)
        self.tol = params.get('tol', 1e-6)
        
        # 存储结果
        self.K_T = None           # Perron-Frobenius算子矩阵
        self.eigenvalue_lambda = None  # 最大特征值 λ
        self.eigenvector_phi = None    # 对应特征向量 φ (即e(s))
        self.eta = None           # η = log(λ)
        self.xi = None            # ξ = δ - η/α
        self.g_hat = None         # 不动点解 g(s)
        self.f_hat = None         # 最终解 f(s)
        self.sdf_mean_grid = None # SDF条件均值
        self.sdf_std_grid = None  # SDF条件标准差
        self.path = path
        
        self.sdf_mean_c = None
        self.sdf_std_c = None
         
        self.c_grid_tensor = None
        self.sdf_mean_c_tensor = None
        self.sdf_std_c_tensor = None
    
    def kappa_function(self, x_t, c_t, x_next):
        """
        计算对数消费增长率 κ = log(C_{t+1}/C_t)
        
        根据模型设定：
        κ(s_t, x_{t+1}) = (α0 + η0) + (α1 + η1)x_t + (α2 + η2 - 1)c_t + α3*x_{t+1} + α4*x_{t+1}*x_t + α5*x_{t+1}*c_t
        
        参数:
        x_t: 当期外生状态
        c_t: 当期内生状态 (对数消费-资本比)
        x_next: 下期外生状态
        
        返回:
        kappa: 对数消费增长率
        """
        alpha = self.alpha_coeff
        eta = self.eta_coeff
        
        kappa = ((alpha[0] + eta[0]) + 
                (alpha[1] + eta[1]) * x_t + 
                (alpha[2] + eta[2] - 1) * c_t + 
                alpha[3] * x_next + 
                alpha[4] * x_next * x_t + 
                alpha[5] * x_next * c_t)
        
        return kappa
    
    def get_state_from_index(self, idx):
        """
        从线性索引获取状态 (x, c)
        
        参数:
        idx: 线性索引 (0 到 n_states-1)
        
        返回:
        (x, c): 状态元组
        """
        i = idx // self.nc  # x索引
        j = idx % self.nc   # c索引
        return self.x_grid[i], self.c_grid[j]
    
    def find_closest_state_index(self, x, c):
        """
        找到最接近给定状态(x, c)的网格点索引
        
        参数:
        x: 外生状态值
        c: 内生状态值
        
        返回:
        idx: 最接近的网格点线性索引
        """
        # 找到最接近的x网格点
        i = np.argmin(np.abs(self.x_grid - x))
        # 找到最接近的c网格点
        j = np.argmin(np.abs(self.c_grid - c))
        
        return i * self.nc + j
    
    def assign_sdf_mean_std(self, marco_df, hatcf_col):
        """
        对 marco_df[hatcf_col] 中的每一个 Hatcf 值，在 self.c_grid 上
        找最近邻，并写回两列 sdf_mean / sdf_std。（完全向量化）
        """
        # (N,)  一维 ndarray
        hatcf_array = marco_df[hatcf_col].to_numpy()

        # 广播：hatcf_array[..., None]  →  (N, 1)
        #        self.c_grid            →  (G,)
        distances   = np.abs(hatcf_array[:, None] - self.c_grid)      # (N, G)
        nearest_idx = distances.argmin(axis=1)                        # (N,)

        marco_df["sdf_mean"] = self.sdf_mean_c[nearest_idx]
        marco_df["sdf_std"]  = self.sdf_std_c[nearest_idx]
        return marco_df


    def assign_sdf_mean_std_tensor(self, cf_pred):
        """
        cf_pred : 任意形状 tensor，元素为 Hatcf。
                函数在尾维做广播，不改变 cf_pred 形状。
        返回：与 cf_pred 形状完全一致的 sdf_mean 及 sdf_std。
        """
        # (G,)  -> 保证 device / dtype 与 cf_pred 一致
        if self.c_grid_tensor is None:
            self.c_grid_tensor      = torch.tensor(self.c_grid,      device=cf_pred.device).type_as(cf_pred)
            self.sdf_mean_c_tensor  = torch.tensor(self.sdf_mean_c,  device=cf_pred.device).type_as(cf_pred)
            self.sdf_std_c_tensor   = torch.tensor(self.sdf_std_c,   device=cf_pred.device).type_as(cf_pred)

        # distances 形状 = cf_pred.shape + (G,)
        distances = (cf_pred[..., None] - self.c_grid_tensor).abs()
        idx       = distances.argmin(dim=-1)               # 与 cf_pred 同形状

        sdf_mean  = self.sdf_mean_c_tensor[idx]            # 同形状
        sdf_std   = self.sdf_std_c_tensor[idx]             # 同形状
        return sdf_mean, sdf_std
    
    def interpolate_on_grid(self, x, c, values):
        """
        在状态空间网格上进行双线性插值
        
        参数:
        x: 插值点的x坐标 (可以是标量或数组)
        c: 插值点的c坐标 (可以是标量或数组)
        values: 网格上的函数值 (形状为 n_states)
        
        返回:
        插值结果 (与x, c形状相同)
        """
        # 将values重塑为二维网格
        # values_2d = values.reshape(self.nx, self.nc) # 这个重塑可能不需要，因为griddata可以直接用一维values
        
        # 创建网格坐标
        X_mesh, C_mesh = np.meshgrid(self.x_grid, self.c_grid, indexing='ij')
        points = np.column_stack([X_mesh.ravel(), C_mesh.ravel()])
        
        # 确保x和c是numpy数组，以便后续处理
        x_arr = np.asarray(x)
        c_arr = np.asarray(c)
        
        # 目标插值点
        target_points = np.column_stack([x_arr.ravel(), c_arr.ravel()])
        
        # 使用griddata进行插值
        result = griddata(points, values, target_points, method='linear', fill_value=np.nan)
        
        # 检查是否有NaN值 (如果result是数组，则检查所有元素)
        # 如果x, c是标量，result也是标量。如果x, c是数组，result也是数组。
        if np.isscalar(result):
            if np.isnan(result):
                result = griddata(points, values, target_points, method='nearest')[0] # griddata返回数组，取第一个元素
        else: # result is an array
            nan_mask = np.isnan(result)
            if np.any(nan_mask):
                # 对NaN的部分使用最近邻插值
                nearest_results = griddata(points, values, target_points[nan_mask.ravel()], method='nearest')
                result[nan_mask] = nearest_results
        
        # 恢复原始形状 (如果输入是标量，ravel()和reshape()也能正常工作)
        return result.reshape(x_arr.shape)
    
    # 原有的 step1_solve_perron_frobenius 方法将被替换
    # def step1_solve_perron_frobenius(self):
    #     ...
    #     return self.eigenvalue_lambda, self.eigenvector_phi
    
    def step1_solve_perron_frobenius(self): 
        """
        第一步：在对数空间求解Perron-Frobenius问题 (更稳健)
        求解 h = log(φ) 和 η = log(λ)
        """
        print("\n--- Step 1 (Robust): Solving Log-Transformed Eigenproblem ---")
        
        # 初始化 h 为全零向量
        h_k = np.zeros(self.n_states)
        eta_k = 0.0 # 初始化 eta_k
        
        print(f"  Starting fixed point iteration for h(s) (max_iter={self.max_iter}, tol={self.tol})...")
        
        # 预计算插值点
        X_grid_mesh, C_grid_mesh = np.meshgrid(self.x_grid, self.c_grid, indexing='ij')
        points_for_griddata = np.column_stack([X_grid_mesh.ravel(), C_grid_mesh.ravel()])

        for iteration in range(self.max_iter):
            h_k_plus_1 = np.zeros(self.n_states)
            T_h_k = np.zeros(self.n_states) # 存储应用算子后的结果
            
            for i in range(self.n_states):
                x_i, c_i = self.get_state_from_index(i)
                
                # 向量化计算所有冲击下的下一期状态和kappa
                x_next_vec = (1 - self.rho_x) * self.x_bar + self.rho_x * x_i + self.sigma_x * self.quad_points
                c_next_vec = (self.alpha_coeff[0] +
                             self.alpha_coeff[1] * x_i +
                             self.alpha_coeff[2] * c_i +
                             self.alpha_coeff[3] * x_next_vec +
                             self.alpha_coeff[4] * x_next_vec * x_i +
                             self.alpha_coeff[5] * x_next_vec * c_i)
                
                kappa_vec = self.kappa_function(x_i, c_i, x_next_vec)
                
                # 插值得到 h_k 在下一期状态的值
                s_next_coords = np.column_stack((x_next_vec, c_next_vec))
                h_k_next_vec = griddata(points_for_griddata, h_k, s_next_coords, method='linear', fill_value=np.nan)
                
                # 处理插值失败的情况
                nan_mask = np.isnan(h_k_next_vec)
                if np.any(nan_mask):
                    h_k_next_vec[nan_mask] = griddata(points_for_griddata, h_k, s_next_coords[nan_mask], method='nearest')
    
                # 使用 Log-Sum-Exp 技巧计算期望
                z_vec = (1 - self.gamma) * kappa_vec + h_k_next_vec
                z_max = np.max(z_vec)
                log_expectation = z_max + np.log(np.sum(self.quad_weights * np.exp(z_vec - z_max)))
                
                T_h_k[i] = log_expectation
    
            # 更新 η 和 h
            # η 可以通过对 T(h_k) - h_k 的加权平均来估计，或者简单地通过归一化来消除
            # 一种简单的归一化方法是减去均值，确保 h 的均值为0 (或其它常数)
            # 或者，η_k 可以是 T_h_k 与 h_k 之间的某种平均差异
            # eta_k = np.mean(T_h_k - h_k) # 另一种估计 eta 的方式
            eta_k = np.mean(T_h_k) # 按照您代码中的方式，这里eta_k在循环外才赋值给self.eta
                                   # 如果希望eta_k在每次迭代中更新并用于h_k_plus_1，需要调整
            
            # 如果 η_k 用于迭代更新 h，则： h_k_plus_1 = T_h_k - eta_k (当前代码逻辑)
            # 如果 η_k 是迭代的最终产物，而 h_k 的迭代不直接减去 η_k，则需要另一种收敛判断
            # 假设您的意图是迭代求解 h，同时估计 η
            current_eta_estimate = np.mean(T_h_k - h_k) # 迭代内估计的eta
            h_k_plus_1 = T_h_k - current_eta_estimate # 使用迭代内估计的eta来更新h
            
            # 检查收敛 (基于h的变化)
            error = np.max(np.abs(h_k_plus_1 - h_k))
            if iteration % 10 == 0:
                print(f"    Iteration {iteration}: error = {error:.6e}, current_η_estimate = {current_eta_estimate:.6f}")
            
            if error < self.tol:
                print(f"  Log-eigenproblem converged after {iteration + 1} iterations.")
                eta_k = current_eta_estimate # 收敛后，将最后估计的eta赋给eta_k
                break
            
            h_k = h_k_plus_1
        else:
            print(f"  WARNING: Log-eigenproblem did not converge within {self.max_iter} iterations.")
            eta_k = np.mean(T_h_k - h_k) # 未收敛时也赋一个值
    
        # 存储结果
        self.eta = eta_k
        self.eigenvalue_lambda = np.exp(self.eta)
        
        # 还原 eigenvector φ
        # 减去最大值可以防止exp(h)溢出，这只是一个缩放，不影响方向
        # 使用收敛后的h_k (即h_k_plus_1)
        h_final = h_k - np.max(h_k) # 使用最后一次迭代的h_k
        phi_vec = np.exp(h_final)
        
        # L1归一化 (确保非负性，如果phi_vec可能为负，需要处理)
        # 如果h_final导致phi_vec有非常小的负数（由于浮点误差），取绝对值或clip
        phi_vec = np.abs(phi_vec) # 确保非负
        sum_phi = np.sum(phi_vec)
        if sum_phi == 0:
            print("Warning: Sum of phi_vec is zero, cannot normalize. Setting to uniform.")
            self.eigenvector_phi = np.ones(self.n_states) / self.n_states
        else:
            self.eigenvector_phi = phi_vec / sum_phi
        
        print(f"  Log eigenvalue η: {self.eta:.8f}")
        print(f"  Eigenvalue λ: {self.eigenvalue_lambda:.8f}")
        print(f"  Eigenvector φ stats: Min={np.min(self.eigenvector_phi):.4e}, Max={np.max(self.eigenvector_phi):.4e}, Sum={np.sum(self.eigenvector_phi):.4f}")
    
        return self.eigenvalue_lambda, self.eigenvector_phi

    def step2_solve_fixed_point(self):
        """
        第二步：迭代求解不动点g(s) (向量化优化版)
        
        求解 ĝ = Û(g) 的不动点，其中Û是风险调整测度下的算子
        使用向量化计算提高性能
        """
        print("\n--- Step 2: Solving Fixed Point g(s) (Vectorized) ---")
        
        # 计算调整后贴现因子ξ
        delta = -np.log(self.beta)
        self.xi = delta - self.eta / self.alpha
        print(f"  Adjusted discount factor ξ: {self.xi:.6f}")
        
        # 初始化g
        g_k = np.ones(self.n_states)
        
        # 预先计算插值所需的点集，避免在循环中重复计算
        X, C = np.meshgrid(self.x_grid, self.c_grid, indexing='ij')
        self.points = np.column_stack([X.ravel(), C.ravel()])
        
        print(f"  Starting fixed point iteration (max_iter={self.max_iter}, tol={self.tol})...")
        
        for iteration in range(self.max_iter):
            g_k_plus_1 = np.zeros(self.n_states)
            start_iter_time = time.time()
            
            # 对每个起始状态计算新的g值
            for i in range(self.n_states):
                x_i, c_i = self.get_state_from_index(i)
                phi_i = self.eigenvector_phi[i]
                
                # --- 向量化核心 ---
                # 1. 一次性计算所有nv个下一期状态
                x_next_vec = (1 - self.rho_x) * self.x_bar + self.rho_x * x_i + self.sigma_x * self.quad_points
                c_next_vec = (self.alpha_coeff[0] + 
                             self.alpha_coeff[1] * x_i + 
                             self.alpha_coeff[2] * c_i + 
                             self.alpha_coeff[3] * x_next_vec + 
                             self.alpha_coeff[4] * x_next_vec * x_i + 
                             self.alpha_coeff[5] * x_next_vec * c_i)
                
                # 2. 一次性插值
                s_next_coords = np.column_stack((x_next_vec, c_next_vec))
                g_k_next_vec = griddata(self.points, g_k, s_next_coords, method='linear', fill_value=np.nan)
                phi_next_vec = griddata(self.points, self.eigenvector_phi, s_next_coords, method='linear', fill_value=np.nan)
                
                # 处理NaN值，使用最近邻插值作为回退
                nan_mask_g = np.isnan(g_k_next_vec)
                if np.any(nan_mask_g):
                    g_k_next_vec[nan_mask_g] = griddata(self.points, g_k, s_next_coords[nan_mask_g], method='nearest')
                
                nan_mask_phi = np.isnan(phi_next_vec)
                if np.any(nan_mask_phi):
                    phi_next_vec[nan_mask_phi] = griddata(self.points, self.eigenvector_phi, s_next_coords[nan_mask_phi], method='nearest')
                
                # 3. 向量化计算期望值
                kappa_vec = self.kappa_function(x_i, c_i, x_next_vec)
                M_tilde_vec = (1.0 / self.eigenvalue_lambda) * (phi_next_vec / phi_i) * np.exp((1 - self.gamma) * kappa_vec)
                expected_val = np.sum(self.quad_weights * M_tilde_vec * (g_k_next_vec ** self.alpha))
                # --- 向量化结束 ---
                
                # 计算新的g值 (设ζ=0)
                g_k_plus_1[i] = np.exp(-self.xi / self.alpha) * (expected_val ** (1.0 / self.alpha))
            
            # 检查收敛性
            error = np.max(np.abs(g_k_plus_1 - g_k))
            iter_time = time.time() - start_iter_time
            
            if iteration % 10 == 0:  # 更频繁地打印进度
                print(f"    Iteration {iteration}: error = {error:.6e}, time = {iter_time:.2f}s")
            
            if error < self.tol:
                print(f"  Fixed point converged after {iteration + 1} iterations (error = {error:.6e})")
                break
            
            g_k = g_k_plus_1.copy()
        else:
            print(f"  WARNING: Fixed point did not converge within {self.max_iter} iterations (error = {error:.6e})")
        
        self.g_hat = g_k_plus_1
        print(f"  g_hat stats: Min={np.min(self.g_hat):.4f}, Max={np.max(self.g_hat):.4f}, Mean={np.mean(self.g_hat):.4f}")
        
        return self.g_hat
    
    def step3_recover_f(self):
        """
        第三步：还原最终解f(s)
        
        通过逆变换还原f: f_hat(s_i) = g_hat(s_i) * φ(s_i)^(1/α)
        """
        print("\n--- Step 3: Recovering Final Solution f(s) ---")
        
        if self.g_hat is None:
            raise ValueError("g_hat not computed. Run step2_solve_fixed_point first.")
        
        # 计算f = g * φ^(1/α)
        self.f_hat = self.g_hat * (self.eigenvector_phi ** (1.0 / self.alpha))
        
        print(f"  f_hat computed. Stats: Min={np.min(self.f_hat):.4f}, Max={np.max(self.f_hat):.4f}, Mean={np.mean(self.f_hat):.4f}")
        
        return self.f_hat
    
    def step4_compute_sdf(self):
        """
        第四步：计算SDF
        
        使用论文公式计算SDF：
        M_{t+1} = β * (C_{t+1}/C_t)^{-γ} * f(s_{t+1})^{(ρ-γ)/(1-ρ)} * [E_t[f(s_{t+1})^α]]^{-(ρ-γ)/(1-γ)}
        """
        print("\n--- Step 4: Computing SDF ---")
        
        if self.f_hat is None:
            raise ValueError("f_hat not computed. Run step3_recover_f first.")
        
        # 初始化SDF网格
        self.sdf_mean_grid = np.zeros(self.n_states)
        self.sdf_std_grid = np.zeros(self.n_states)
        
        print(f"  Computing SDF for {self.n_states} states...")
        
        for i in range(self.n_states):
            if i % (self.n_states // 10) == 0:
                print(f"    Processing state {i}/{self.n_states}...")
            
            x_i, c_i = self.get_state_from_index(i)
            
            # A. 计算期望项 E_t[f(s_{t+1})^α]
            expectation_f_alpha = 0.0
            
            for k in range(self.nv):
                v_k = self.quad_points[k]
                w_k = self.quad_weights[k]
                
                # 计算下期状态
                x_next_k = (1 - self.rho_x) * self.x_bar + self.rho_x * x_i + self.sigma_x * v_k
                c_next_k = (self.alpha_coeff[0] + 
                           self.alpha_coeff[1] * x_i + 
                           self.alpha_coeff[2] * c_i + 
                           self.alpha_coeff[3] * x_next_k + 
                           self.alpha_coeff[4] * x_next_k * x_i + 
                           self.alpha_coeff[5] * x_next_k * c_i)
                
                # 插值获取f值
                f_next_k = self.interpolate_on_grid(x_next_k, c_next_k, self.f_hat)
                
                # 累加期望
                expectation_f_alpha += w_k * (f_next_k ** self.alpha)
            
            # B. 对每个可能的冲击计算SDF值
            sdf_values = []
            
            for k in range(self.nv):
                v_k = self.quad_points[k]
                w_k = self.quad_weights[k]
                
                # 计算下期状态
                x_next_k = (1 - self.rho_x) * self.x_bar + self.rho_x * x_i + self.sigma_x * v_k
                c_next_k = (self.alpha_coeff[0] + 
                           self.alpha_coeff[1] * x_i + 
                           self.alpha_coeff[2] * c_i + 
                           self.alpha_coeff[3] * x_next_k + 
                           self.alpha_coeff[4] * x_next_k * x_i + 
                           self.alpha_coeff[5] * x_next_k * c_i)
                
                # 插值获取f值
                f_next_k = self.interpolate_on_grid(x_next_k, c_next_k, self.f_hat)
                
                # 计算消费增长
                kappa_k = self.kappa_function(x_i, c_i, x_next_k)
                consumption_growth = np.exp(kappa_k)
                
                # 计算SDF各项
                term1 = self.beta * (consumption_growth ** (-self.gamma))
                term2 = f_next_k ** ((self.rho - self.gamma) / (1 - self.rho))
                term3 = expectation_f_alpha ** (-(self.rho - self.gamma) / (1 - self.gamma))
                
                sdf_k = term1 * term2 * term3
                sdf_values.append(sdf_k)
            
            # C. 计算SDF的条件均值和标准差
            sdf_array = np.array(sdf_values)
            weights_array = np.array(self.quad_weights)
            
            self.sdf_mean_grid[i] = np.sum(sdf_array * weights_array)
            
            # 计算方差
            mean_val = self.sdf_mean_grid[i]
            variance = np.sum(((sdf_array - mean_val) ** 2) * weights_array)
            self.sdf_std_grid[i] = np.sqrt(variance)
        
        print(f"  SDF computation completed.")
        print(f"  SDF mean stats: Min={np.min(self.sdf_mean_grid):.4f}, Max={np.max(self.sdf_mean_grid):.4f}, Mean={np.mean(self.sdf_mean_grid):.4f}")
        print(f"  SDF std stats: Min={np.min(self.sdf_std_grid):.4f}, Max={np.max(self.sdf_std_grid):.4f}, Mean={np.mean(self.sdf_std_grid):.4f}")
        
        return self.sdf_mean_grid, self.sdf_std_grid
    
    def solve_complete(self):
        """
        完整求解流程
        
        按顺序执行四个步骤：
        1. 求解Perron-Frobenius问题
        2. 迭代求解不动点g(s)
        3. 还原最终解f(s)
        4. 计算SDF
        
        返回:
        dict: 包含所有结果的字典
        """
        print("\n=== Starting Complete SDF Eigen Solution ===")
        start_time = time.time()
        
        # 执行四个步骤
        self.step1_solve_perron_frobenius() 
        self.step2_solve_fixed_point()
        self.step3_recover_f()
        self.step4_compute_sdf()
        
        end_time = time.time()
        print(f"\n=== Solution Completed in {end_time - start_time:.2f} seconds ===")
        
        # 返回结果字典
        results = {
            'eigenvalue_lambda': self.eigenvalue_lambda,
            'eigenvector_phi': self.eigenvector_phi,
            'eta': self.eta,
            'xi': self.xi,
            'g_hat': self.g_hat,
            'f_hat': self.f_hat,
            'sdf_mean_grid': self.sdf_mean_grid,
            'sdf_std_grid': self.sdf_std_grid,
            'x_grid': self.x_grid,
            'c_grid': self.c_grid
        }
        
        return results
    
    def plot_results(self, save_plots=True):
        """
        绘制求解结果
        
        参数:
        save_plots: 是否保存图片到文件
        """
        if self.f_hat is None:
            print("No results to plot. Run solve_complete() first.")
            return
        
        # 将一维结果重塑为二维网格用于绘图
        phi_2d = self.eigenvector_phi.reshape(self.nx, self.nc)
        g_2d = self.g_hat.reshape(self.nx, self.nc)
        f_2d = self.f_hat.reshape(self.nx, self.nc)
        sdf_mean_2d = self.sdf_mean_grid.reshape(self.nx, self.nc)
        sdf_std_2d = self.sdf_std_grid.reshape(self.nx, self.nc)
        
        # 创建网格
        X, C = np.meshgrid(self.x_grid, self.c_grid, indexing='ij')
        
        # 绘制结果
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        
        # 特征向量φ
        im1 = axes[0, 0].contourf(X, C, phi_2d, levels=20, cmap='viridis')
        axes[0, 0].set_title(f'Eigenvector φ(s) (λ={self.eigenvalue_lambda:.4f})')
        axes[0, 0].set_xlabel('x')
        axes[0, 0].set_ylabel('c')
        plt.colorbar(im1, ax=axes[0, 0])
        
        # 不动点解g
        im2 = axes[0, 1].contourf(X, C, g_2d, levels=20, cmap='plasma')
        axes[0, 1].set_title('Fixed Point Solution g(s)')
        axes[0, 1].set_xlabel('x')
        axes[0, 1].set_ylabel('c')
        plt.colorbar(im2, ax=axes[0, 1])
        
        # 最终解f
        im3 = axes[0, 2].contourf(X, C, f_2d, levels=20, cmap='inferno')
        axes[0, 2].set_title('Final Solution f(s)')
        axes[0, 2].set_xlabel('x')
        axes[0, 2].set_ylabel('c')
        plt.colorbar(im3, ax=axes[0, 2])
        
        # SDF均值
        im4 = axes[1, 0].contourf(X, C, sdf_mean_2d, levels=20, cmap='coolwarm')
        axes[1, 0].set_title('SDF Mean E[M|s]')
        axes[1, 0].set_xlabel('x')
        axes[1, 0].set_ylabel('c')
        plt.colorbar(im4, ax=axes[1, 0])
        
        # SDF标准差
        im5 = axes[1, 1].contourf(X, C, sdf_std_2d, levels=20, cmap='hot')
        axes[1, 1].set_title('SDF Std σ[M|s]')
        axes[1, 1].set_xlabel('x')
        axes[1, 1].set_ylabel('c')
        plt.colorbar(im5, ax=axes[1, 1])
        
        # SDF夏普比率 (均值/标准差)
        sharpe_2d = sdf_mean_2d / (sdf_std_2d + 1e-8)  # 避免除零
        im6 = axes[1, 2].contourf(X, C, sharpe_2d, levels=20, cmap='RdYlBu')
        axes[1, 2].set_title('SDF Sharpe Ratio (Mean/Std)')
        axes[1, 2].set_xlabel('x')
        axes[1, 2].set_ylabel('c')
        plt.colorbar(im6, ax=axes[1, 2])
        
        plt.tight_layout()
        
        sigma2 = np.mean(sdf_std_2d**2, axis=1)
        var_mu = np.var(sdf_mean_2d, axis=1)
        sigma_c = np.sqrt(sigma2 + var_mu)
        mean_c = sdf_mean_2d.mean(axis=1)  
        
        self.sdf_mean_c = mean_c
        self.sdf_std_c = sigma_c
        

        
        if save_plots:
            if self.path is None:
                plt.savefig(f'sdf_eigen_results.png', dpi=300, bbox_inches='tight')
                print(f"  Results plot saved as 'sdf_eigen_results.png'")
            else :
                plt.savefig(f'{self.path}/sdf_eigen_results.png', dpi=300, bbox_inches='tight')
                print(f"  Results plot saved as '{self.path}/sdf_eigen_results.png'")
        
        plt.show()

    
    def lookup_sdf(self, x_current, c_current, x_next, c_next):
        """
        SDF查表函数：根据当前状态(x,c)和下期状态(x',c')计算SDF值 (向量化版本)
        
        参数:
            x_current: 当前外生状态变量 (标量)
            c_current: 当前消费状态变量 (标量)
            x_next: 下期外生状态变量 (标量)
            c_next: 下期消费状态变量 (标量)
            
        返回:
            sdf_value: 对应的随机贴现因子值 M(x,c,x',c')
        """
        if self.f_hat is None:
            raise ValueError("模型尚未求解。请先运行 solve_complete() 方法。")
        
        # 1. 插值获取当前状态的f值
        
        f_current = self.interpolate_on_grid(x_current, c_current, self.f_hat)
        
        # 2. 插值获取下期状态的f值

        f_next = self.interpolate_on_grid(x_next, c_next, self.f_hat)
        
        # 3. 计算消费增长率
        kappa = self.kappa_function(x_current, c_current, x_next) # kappa_function 通常是标量到标量
        consumption_growth = np.exp(kappa)
        
        # 4. 计算期望项 E_t[f(s_{t+1})^α] (在当前状态下) - 向量化计算
        # self.quad_points 和 self.quad_weights 已经是 numpy arrays
        v_k_all = self.quad_points # shape (nv,)
        w_k_all = self.quad_weights # shape (nv,)
        
        # 计算所有可能的下期状态 (向量化)
        # x_current, c_current 是标量
        # v_k_all 是 (nv,) 向量
        x_next_k_all = (1 - self.rho_x) * self.x_bar + self.rho_x * x_current + self.sigma_x * v_k_all # shape (nv,)
        
        c_next_k_all = (self.alpha_coeff[0] + 
                        self.alpha_coeff[1] * x_current + 
                        self.alpha_coeff[2] * c_current + 
                        self.alpha_coeff[3] * x_next_k_all + 
                        self.alpha_coeff[4] * x_next_k_all * x_current + 
                        self.alpha_coeff[5] * x_next_k_all * c_current) # shape (nv,)
        
        # 插值获取f值 (向量化)
        # self.interpolate_on_grid 支持数组输入 (N,) for x_query, (N,) for c_query
        # 它会返回一个 (N,) 的数组
        f_next_k_all = self.interpolate_on_grid(x_next_k_all, c_next_k_all, self.f_hat) # shape (nv,)
        
        # 累加期望 (向量化)
        expectation_f_alpha = np.sum(w_k_all * (f_next_k_all ** self.alpha))
        
        # 5. 计算SDF值
        # M_{t+1} = β * (C_{t+1}/C_t)^{-γ} * f(s_{t+1})^{(ρ-γ)/(1-ρ)} * [E_t[f(s_{t+1})^α]]^{-(ρ-γ)/(1-γ)}
        
        term1 = self.beta
        term2 = consumption_growth ** (-self.gamma)
        term3 = f_next ** ((self.rho - self.gamma) / (1 - self.rho)) # f_next 是标量
        term4 = expectation_f_alpha ** (-(self.rho - self.gamma) / (1 - self.gamma)) # expectation_f_alpha 是标量
        
        sdf_value = term1 * term2 * term3 * term4
        
        return sdf_value

    def create_sdf_lookup_table(self, x_points=None, c_points=None, save_table=True, filename=None):
        """
        创建SDF查找表，预计算网格点之间的SDF值
        
        参数:
            x_points: 外生状态网格点 (默认使用类的x_grid)
            c_points: 消费状态网格点 (默认使用类的c_grid)
            save_table: 是否保存查找表到文件
            filename: 保存文件名
            
        返回:
            lookup_table: 4维数组 [nx_current, nc_current, nx_next, nc_next]
        """
        if self.f_hat is None:
            raise ValueError("模型尚未求解。请先运行 solve_complete() 方法。")
        
        if x_points is None:
            x_points = self.x_grid
        if c_points is None:
            c_points = self.c_grid
            
        nx = len(x_points)
        nc = len(c_points)
        
        print(f"创建SDF查找表: {nx}x{nc}x{nx}x{nc} = {nx*nc*nx*nc:,} 个条目")
        
        # 初始化查找表
        lookup_table = np.zeros((nx, nc, nx, nc))
        
        # 计算所有组合的SDF值
        total_combinations = nx * nc * nx * nc
        count = 0
        
        for i, x_curr in enumerate(x_points):
            for j, c_curr in enumerate(c_points):
                for k, x_next in enumerate(x_points):
                    for l, c_next in enumerate(c_points):
                        lookup_table[i, j, k, l] = self.lookup_sdf(x_curr, c_curr, x_next, c_next)
                        count += 1
                        
                        if count % (total_combinations // 20) == 0:
                            progress = 100 * count / total_combinations
                            print(f"  进度: {progress:.1f}%")
        
        # 保存查找表
        filename = f'{self.path}/sdf_lookup_table.npz'
        if save_table:
            np.savez_compressed(filename, 
                                lookup_table=lookup_table,
                                x_points=x_points,
                                c_points=c_points)
            print(f"SDF查找表已保存到: {filename}")
        
        return lookup_table

    def interpolate_sdf_from_table(self, x_current, c_current, x_next, c_next, 
                                    lookup_table, x_points, c_points):
        """
        从预计算的查找表中插值获取SDF值
        
        参数:
            x_current, c_current: 当前状态
            x_next, c_next: 下期状态
            lookup_table: 预计算的SDF查找表
            x_points, c_points: 网格点
            
        返回:
            插值得到的SDF值
        """
        from scipy.interpolate import RegularGridInterpolator
        
        # 创建插值器
        interpolator = RegularGridInterpolator(
            (x_points, c_points, x_points, c_points),
            lookup_table,
            method='linear',
            bounds_error=False,
            fill_value=None
        )
        
        # 插值
        sdf_value = interpolator([x_current, c_current, x_next, c_next])[0]
        
        return sdf_value




def test_sdf_eigen_solver(params=None, path = None):
    """
    测试SDFEigenSolver类的功能
    """
    print("=== Testing SDFEigenSolver ===")
    
    # 设置测试参数
    if params is None:
        
        params = {
            # 偏好参数
            'beta': 0.994,
            'gamma': 4.0,
            'psi': 2.0,
            
            # 模型系数 (示例值)
            'alpha_coeff': [0.1, 0.1, 0.8, 0.05, 0.02, 0.01],  # [α0, α1, α2, α3, α4, α5]，分别对应 [1, x, c, x', x'x, x'c]
            'eta_coeff': [0.02, 0.05, 0.1],  # [η0, η1, η2]对应[1, x, c]
            
            # 外生过程参数
            'rho_x': 0.94,
            'x_bar': -1,
            'sigma_x': 0.02,
            
            # 网格参数
            'nx': 25,
            'nc': 25,
            'x_min': -3.66,
            'x_max': -3.54,
            'c_min': -4.26,
            'c_max': -3.55,
            
            # 数值参数
            'nv': 11,
            'max_iter': 400,
            'tol': 1e-4
        }
    
    # 创建求解器
    solver = SDFEigenSolver(params, path)
    
    # 执行完整求解
    results = solver.solve_complete()
    
    # 绘制结果
    solver.plot_results(save_plots=True)
    
    print("\n=== Test Completed Successfully ===")
    return solver, results


def test_sdf_lookup(solver, num_lookups=1000):
    """
    测试SDF查表函数 lookup_sdf 的功能和性能
    
    参数:
        solver: SDFEigenSolver 实例 (需要已成功运行 solve_complete())
        num_lookups: 执行查表操作的次数，用于计算平均时间
    """
    print("\n=== 测试SDF查表功能 (lookup_sdf) ===")
    
    if solver.f_hat is None:
        print("  错误: 模型尚未求解。请先运行 solver.solve_complete()。")
        return

    # 从网格中随机选择一些状态点进行测试
    # 为了简单起见，我们这里使用网格的中间点
    # 您可以根据需要修改为更复杂的随机抽样
    x_curr_test = solver.x_grid[solver.nx // 2]
    c_curr_test = solver.c_grid[solver.nc // 2]
    x_next_test = solver.x_grid[solver.nx // 2 + 1 if solver.nx > 1 else 0] # 避免索引越界
    c_next_test = solver.c_grid[solver.nc // 2 + 1 if solver.nc > 1 else 0]

    print(f"  测试状态点:")
    print(f"    x_current = {x_curr_test:.4f}, c_current = {c_curr_test:.4f}")
    print(f"    x_next    = {x_next_test:.4f}, c_next    = {c_next_test:.4f}")

    try:
        # 单次调用测试其正确性
        sdf_value_single = solver.lookup_sdf(x_curr_test, c_curr_test, x_next_test, c_next_test)
        print(f"  单次调用 lookup_sdf 结果: {sdf_value_single:.6e}")

        # 性能测试
        print(f"\n  开始性能测试 (执行 {num_lookups} 次查表)...")
        start_time = time.time()
        for _ in range(num_lookups):
            # 在循环内部生成不同的测试点，或者使用固定的点
            # 为简化，这里我们重复使用相同的点，主要测试函数调用开销和内部计算
            # 如果要测试不同输入下的平均性能，可以在这里随机生成 x_curr, c_curr 等
            _ = solver.lookup_sdf(x_curr_test, c_curr_test, x_next_test, c_next_test)
        end_time = time.time()
        
        total_time = end_time - start_time
        avg_time_per_lookup = total_time / num_lookups
        
        print(f"  完成 {num_lookups} 次查表总用时: {total_time:.4f} 秒")
        print(f"  平均每次查表用时: {avg_time_per_lookup * 1e6:.2f} 微秒 (μs)")
        
    except Exception as e:
        print(f"  测试 lookup_sdf 时发生错误: {e}")
        import traceback
        traceback.print_exc()

# ... (确保 test_sdf_eigen_solver 和主执行块在下面)

if __name__ == '__main__':
    # ... (您现有的 test_sdf_eigen_solver() 调用)
    params = { # 使用与 test_sdf_eigen_solver 中相同的或类似的参数
        'beta': 0.994,
        'gamma': 4.0,
        'psi': 2.0,
        'alpha_coeff': [0.1, 0.1, 0.8, 0.05, 0.02, 0.01],
        'eta_coeff': [0.02, 0.05, 0.1],
        'rho_x': 0.94,
        'x_bar': -1,
        'sigma_x': 0.02,
        'nx': 25, 'nc': 25,
        'x_min': -3.66, 'x_max': -3.54,
        'c_min': -4.26, 'c_max': -3.55,
        'nv': 11,
        'max_iter': 400, # 减少迭代次数以便更快看到查表测试
        'tol': 1e-4
    }
    solver_instance = SDFEigenSolver(params)
    results = solver_instance.solve_complete()
    solver_instance.plot_results(save_plots=True)

    # 在主求解流程完成后，调用查表测试
    if results: # 确保前面的求解成功
        test_sdf_lookup(solver_instance, num_lookups=10000) # 增加查表次数以获得更稳定的平均时间

    print("\n=== Test Completed Successfully ===")