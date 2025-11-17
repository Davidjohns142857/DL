import numpy as np
from scipy import sparse
from scipy.sparse.linalg import eigs
from scipy.stats import norm
from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator
import time
import matplotlib.pyplot as plt

class RecursiveUtilitySolver:
    def __init__(self, params):
        """
        使用蒙特卡洛和格点法初始化递归效用模型求解器
        
        参数:
        params: 包含以下键的字典
            - gamma: 风险厌恶系数
            - alpha: [alpha_0, alpha_1, alpha_2, alpha_3] 消费方程系数 (重命名为 alpha_coeff)
            - beta: [beta_0, beta_1, beta_2] 资本方程系数 (重命名为 beta_coeff)
            - rho_x: 外生状态自回归系数
            - x_bar: 外生状态均值
            - sigma_x: 外生状态波动率
            - delta: 主观贴现率因子 (例如 0.006)
            - sigma_eis: 跨期替代弹性 (例如 1.2)
            - nx: x网格点数量
            - x_min, x_max: x的范围
            - nc: c网格点数量 (用于模拟)
            - c_min, c_max: c的范围 (用于模拟)
            - num_simulations: 蒙特卡洛模拟的数量
            - time_periods: 每个模拟的时间长度
            - burn_in: 预热期
        """
        print("--- RecursiveUtilitySolver Initialization ---")
        self.params = params
        print(f"  Parameters received: {params}")
        
        # 模型参数 (旧 - 用于构建W)
        self.gamma = params['gamma']
        self.alpha_coeff = params['alpha'] # 重命名避免与递归参数冲突
        self.beta_coeff = params['beta'] # 重命名
        self.rho_x = params['rho_x']
        self.x_bar = params['x_bar']
        self.sigma_x = params['sigma_x']
        
        # 模型参数 (新 - 递归效用)
        self.delta = params['delta']
        self.sigma_eis = params['sigma_eis']
        if abs(1.0 - self.sigma_eis) < 1e-9:
             raise ValueError("sigma_eis cannot be 1 (rho will be undefined or infinite)")
        self.rho = 1.0 / self.sigma_eis
        if abs(1.0 - self.rho) < 1e-9:
             print("Warning: rho is close to 1, alpha calculation might be sensitive.")
             # Avoid division by zero if rho is exactly 1, though prevented by sigma_eis check
        if abs(1.0 - self.gamma) < 1e-9:
             raise ValueError("gamma cannot be 1 (alpha calculation failed)")
        self.alpha = (1.0 - self.gamma) / (1.0 - self.rho)
        print(f"  Recursive utility parameters: gamma={self.gamma}, delta={self.delta}, sigma_eis={self.sigma_eis} -> rho={self.rho:.4f}, alpha={self.alpha:.4f}")


        # 状态空间网格
        self.nx = params.get('nx', 100)
        self.x_grid = np.linspace(params.get('x_min', -4), params.get('x_max', 4), self.nx)
        print(f"  x grid range: [{self.x_grid[0]:.4f}, {self.x_grid[-1]:.4f}] with {self.nx} points")
        
        # 消费空间网格 (用于模拟)
        self.nc = params.get('nc', 50)
        self.c_grid = np.linspace(params.get('c_min', -2), params.get('c_max', 2), self.nc)
        print(f"  c grid range for simulation: [{self.c_grid[0]:.4f}, {self.c_grid[-1]:.4f}]")
        
        # 蒙特卡洛模拟参数 (仍需要计算W和e)
        self.num_simulations = params.get('num_simulations', 1000)
        self.time_periods = params.get('time_periods', 2000)
        self.burn_in = params.get('burn_in', 500)
        print(f"  Monte Carlo parameters: {self.num_simulations} simulations, {self.time_periods} periods, {self.burn_in} burn-in")
        
        # 存储中间和最终结果
        self.simulation_data = None
        self.P = None # 原始转移概率矩阵
        self.E_expc_given_x = None # 条件期望 E[exp((1-gamma)*(alpha3-1)*c)|x]
        self.W = None # Frobenius算子矩阵
        self.log_eigenvalue_eta = None # log(λ) = η
        self.eigenvector_e = None     # e(x)
        self.xi = None                # ξ = δ - η/α
        self.zeta = None              # ζ = (1 - exp(-ξ))^(1/(1-ρ))
        self.g_function = None        # g(x) from Step 1
        self.f_function = None        # f(x) from Step 2 = V^(1-ρ)
        self.R_EZ_term = None         # R_EZ(x) = (E[f(x')^alpha])^(1/(1-gamma))
        self.R_md_term = None         # R_md(x) = [(f(x)-zeta^(1-rho))/exp(-delta)]^(1/(1-rho))
        self.sdf_expectation_matrix = None # E[SDF|x, c]
        self.sdf_std = None
        self.sdf_realized_tensor = None    # Realized SDF M(x, c, x')

    def _calculate_transition_probs(self):
        """计算状态转移概率矩阵 P (rouwenhorst或基于正态cdf)"""
        print("  Calculating transition probability matrix P...")
        self.P = np.zeros((self.nx, self.nx))
        dx = self.x_grid[1] - self.x_grid[0]
        for i in range(self.nx):
            x_i = self.x_grid[i]
            x_next_mean = (1 - self.rho_x) * self.x_bar + self.rho_x * x_i
            x_next_std = self.sigma_x
            for j in range(self.nx):
                # 计算x_j代表的区间的边界
                lower_bound = self.x_grid[j] - dx / 2.0
                upper_bound = self.x_grid[j] + dx / 2.0
                # 对第一个和最后一个点进行调整
                if j == 0:
                    lower_bound = -np.inf
                if j == self.nx - 1:
                    upper_bound = np.inf

                # 计算落入区间的概率
                prob = norm.cdf(upper_bound, loc=x_next_mean, scale=x_next_std) - \
                       norm.cdf(lower_bound, loc=x_next_mean, scale=x_next_std)
                self.P[i, j] = max(prob, 0) # 确保非负

            # 归一化确保行和为1 (处理数值误差)
            row_sum = np.sum(self.P[i, :])
            if row_sum > 1e-9:
                 self.P[i, :] /= row_sum
            else:
                 # 如果概率总和接近0 (例如std极小且均值远离网格)，均匀分布或警告
                 print(f"Warning: Row {i} sum in P is close to zero ({row_sum}). Assigning uniform probability.")
                 self.P[i, :] = 1.0 / self.nx

        print(f"  P matrix constructed. Shape: {self.P.shape}")
        print(f"  P row sums: Min={np.min(np.sum(self.P, axis=1)):.4f}, Max={np.max(np.sum(self.P, axis=1)):.4f}")
        return self.P
    
    def run_simulations(self):
        """运行蒙特卡洛模拟以估计消费相关项"""
        print("--- Running Monte Carlo Simulations ---")
        start_time = time.perf_counter()
        total_rows = self.num_simulations * (self.time_periods - self.burn_in)
        # 存储格式: [simulation_id, period, x, c, x_next, c_next]
        self.simulation_data = np.zeros((total_rows, 6))
        
        row_idx = 0
        for sim in range(self.num_simulations):
            if sim > 0 and sim % (self.num_simulations // 10) == 0:
                 print(f"  Simulation {sim}/{self.num_simulations}...")
            # 初始化状态
            x = np.random.uniform(self.x_grid[0], self.x_grid[-1])
            c = np.random.uniform(self.c_grid[0], self.c_grid[-1])
            
            # 预热期
            for t in range(self.burn_in):
                x_next = (1 - self.rho_x) * self.x_bar + self.rho_x * x + self.sigma_x * np.random.randn()
                c_next = self.alpha_coeff[0] + self.alpha_coeff[1] * x + self.alpha_coeff[2] * x_next + self.alpha_coeff[3] * c
                x, c = x_next, c_next
            
            # 正式模拟
            for t in range(self.time_periods - self.burn_in):
                x_next = (1 - self.rho_x) * self.x_bar + self.rho_x * x + self.sigma_x * np.random.randn()
                c_next = self.alpha_coeff[0] + self.alpha_coeff[1] * x + self.alpha_coeff[2] * x_next + self.alpha_coeff[3] * c
                self.simulation_data[row_idx] = [sim, t, x, c, x_next, c_next]
                row_idx += 1
                x, c = x_next, c_next
        
        end_time = time.perf_counter()
        print(f"  Simulations completed. Time: {end_time - start_time:.4f}s")
        print(f"  Generated {total_rows} data points after burn-in.")
        
        # 基本统计信息
        x_data = self.simulation_data[:, 2]
        c_data = self.simulation_data[:, 3]
        print(f"  Simulated x range: [{np.min(x_data):.4f}, {np.max(x_data):.4f}], mean: {np.mean(x_data):.4f}")
        print(f"  Simulated c range: [{np.min(c_data):.4f}, {np.max(c_data):.4f}], mean: {np.mean(c_data):.4f}")
        
        return self.simulation_data
    
    def compute_conditional_expectations_and_W(self):
        """计算条件期望 E[exp((1-gamma)*(alpha3-1)*c)|x] 和构建算子矩阵 W"""
        print("--- Computing Conditional Expectations & Operator W ---")
        if self.simulation_data is None:
            print("  No simulation data available. Running simulations first...")
            self.run_simulations()
        
        x_data = self.simulation_data[:, 2]
        c_data = self.simulation_data[:, 3]

        # 1. 估计 E[exp((1-gamma)*(alpha3-1)*c)|x]
        print("  Estimating E[exp((1-gamma)*(alpha3-1)*c)|x]...")
        E_exp_term_given_x = np.zeros(self.nx)
        a3 = self.alpha_coeff[3]
        exponent_factor = (1.0 - self.gamma) * (a3 - 1.0)

        # 使用简单的局部平均估计 (同原方法)
        dx = self.x_grid[1] - self.x_grid[0]
        window = dx # 使用网格间距作为窗口宽度
        for i in range(self.nx):
            x_i = self.x_grid[i]
            mask = np.abs(x_data - x_i) <= window / 2.0
            if np.sum(mask) > 5: # 需要足够多的点
                E_exp_term_given_x[i] = np.mean(np.exp(exponent_factor * c_data[mask]))
            else:
                # 如果点不够，使用最近邻插值 (需要 scipy)
                # 简单的回退：使用整个数据的最近点值
                nearest_idx = np.argmin(np.abs(x_data - x_i))
                E_exp_term_given_x[i] = np.exp(exponent_factor * c_data[nearest_idx])
                # 或者使用线性插值？这需要先对所有 (x, exp_c) 排序并插值，更复杂
                # print(f"  Warning: Few points near x={x_i:.3f}. Using nearest neighbor value.")
                # 尝试从邻近格点插值
                if i > 0 and np.sum(mask) <= 5 and E_exp_term_given_x[i-1] > 0 :
                     E_exp_term_given_x[i] = E_exp_term_given_x[i-1] # 简单向前填充

        self.E_expc_given_x = np.log(E_exp_term_given_x)

        # 可视化
        plt.figure(figsize=(10, 6))
        plt.plot(self.x_grid, self.E_expc_given_x, 'r.-', linewidth=1, markersize=4, label='log(E[exp((1-γ)(α3-1)c)|x])')
        plt.xlabel('Exogenous State (x)')
        plt.ylabel('Conditional Expectation')
        plt.title('Conditional Expectation Term for W')
        plt.legend()
        plt.grid(True)
        plt.savefig('conditional_expectation.png')
        plt.close()
        print("  Conditional expectation estimation completed.")
        
        
        # 2. 构建算子矩阵 W = P * diag(kernel_part) * diag(E[exp(.)|x])
        # (这里实现方式略有不同，直接用循环计算 W_ij)
        print("  Constructing operator matrix W...")
        # 计算转移概率 P
        if self.P is None:
             self._calculate_transition_probs()
        
        W = np.zeros((self.nx, self.nx))
        for i in range(self.nx):
            x_i = self.x_grid[i]
            expc_i = self.E_expc_given_x[i] # log(E[exp(.)|xi])
            for j in range(self.nx):
                x_j = self.x_grid[j]
                # 计算指数核 kernel = exp[(1-gamma)*(alpha0+beta0 + (a1+b1)xi + (a2+b2)xj)]
                exponent = (1 - self.gamma) * (
                    self.alpha_coeff[0] + self.beta_coeff[0] +
                    (self.alpha_coeff[1] + self.beta_coeff[1]) * x_i +
                    (self.alpha_coeff[2] + self.beta_coeff[2]) * x_j 
                ) + expc_i
                kernel = np.exp(exponent)
                W[i, j] = self.P[i, j] * kernel # W_ij = P_ij * kernel_ij * E[exp(.)|xi]
                if W[i, j] > 1e3:
                    print(f"  W[i, j] = {W[i, j]:.4e} at i={i}, j={j}, P[i, j] = {self.P[i, j]:.4e}, kernel = {kernel:.4e}, expc_i = {expc_i:.4e}")
                
        print(f"  W matrix constructed. Shape: {W.shape}")
        # 检查 W 的性质
        print(f"  W stats: Min={np.min(W):.4e}, Max={np.max(W):.4e}, Mean={np.mean(W):.4e}")
        if np.any(W < -1e-9): # 允许非常小的负数（数值误差）
            print("  WARNING: W contains non-negligible negative elements.")
        self.W = W
        return self.W, self.E_expc_given_x
    
    def _solve_scipy_method(self, W):
        """使用SciPy的eigs求解特征值问题 W e = lambda e"""
        print("  Solving eigenvalue problem using SciPy eigs...")
        eta = np.nan
        e = np.full(W.shape[0], np.nan)
        try:
            # 将W转换为稀疏矩阵可能加速计算
            W_sparse = sparse.csr_matrix(W)
            print("  Converting W to sparse matrix for efficiency...")
            
            # 求解最大模的特征值 (Perron-Frobenius)
            eigenvalues, eigenvectors = eigs(W_sparse, k=1, which='LM', tol=1e-20, maxiter=W.shape[0]*20)

            # 提取结果
            lambda_max = np.real(eigenvalues[0])
            e_vec = np.real(eigenvectors[:, 0])

            # 检查特征值是否为正
            if lambda_max < 0:
                print(f"  WARNING: Largest magnitude eigenvalue is negative ({lambda_max:.4e}). Using its absolute value.")
                # lambda_max = abs(lambda_max)
                # 或者可能需要找最大实部特征值 (which='LR')，但这不一定是 PF 特征值
                print("  Trying to find largest real part eigenvalue (which='LR')...")
                eigenvalues_lr, eigenvectors_lr = eigs(W_sparse, k=1, which='LR', tol=1e-9, maxiter=W.shape[0]*20)
                if np.real(eigenvalues_lr[0]) > 0:
                     print("  Found positive real eigenvalue. Using it.")
                     lambda_max = np.real(eigenvalues_lr[0])
                     e_vec = np.real(eigenvectors_lr[:, 0])
                else:
                     print("  Largest real part eigenvalue is also non-positive. Sticking with absolute value of largest magnitude.")
                     lambda_max = abs(lambda_max)
                     # 特征向量符号可能需要调整

            # --- 正确的归一化和符号处理 ---
            norm_e = np.linalg.norm(e_vec)
            if norm_e < 1e-15:
                print("  WARNING: Eigenvector norm is close to zero. Setting to default.")
                e_vec = np.ones_like(e_vec) / np.sqrt(len(e_vec)) # Fallback
                is_positive = True
                is_negative = False
            else:
                e_vec = e_vec / norm_e # Normalize first
                is_positive = np.all(e_vec >= -1e-30) # Check non-negativity
                is_negative = np.all(e_vec <= 1e-30)  # Check non-positivity

                if is_negative: # If non-positive (and not all zero), flip sign
                    print("    Eigenvector is non-positive. Flipping sign.")
                    e_vec = -e_vec
                    is_positive = True # Now it should be non-negative
                    is_negative = False
                elif not is_positive:
                    print("    WARNING: Eigenvector has elements of mixed signs. Using as is (normalized).")
                    # In this case, PF theory assumptions might be violated, P_tilde row sums might not be 1.
                else:
                    print("    Eigenvector is non-negative.")
            # --------------------------------

            eta = np.log(lambda_max) if lambda_max > 1e-15 else -np.inf
            e = e_vec
            
            print(f"  SciPy eigs results:")
            print(f"    Lambda ( eigenvalue): {lambda_max:.8f}")
            print(f"    eta (log(Lambda)): {eta:.8f}")
            print(f"    Eigenvector stats (after normalization/sign flip): Min={np.min(e):.4f}, Max={np.max(e):.4f}, Norm={np.linalg.norm(e):.4f}")

            # --- Check Residual --- #
            if not np.any(np.isnan(e)) and W is not None:
                lambda_val_check = np.exp(eta)
                residual = np.max(np.abs(W @ e - lambda_val_check * e))
                print(f"    Eigenvalue residual |W e - lambda e|_inf: {residual:.4e}")
            # ---------------------- #
        
        except Exception as err:
            print(f"    ERROR during SciPy eigs calculation: {err}")
            # eta, e 保持 NaN

        # 存储 log(lambda) 和 e
        self.log_eigenvalue_eta = eta
        self.eigenvector_e = e

        # 绘制特征向量
        if not np.any(np.isnan(e)):
            plt.figure(figsize=(10, 6))
            plt.plot(self.x_grid, e, 'b.-', linewidth=1, markersize=4)
            plt.xlabel('Exogenous State (x)')
            plt.ylabel('Eigenvector e(x)')
            plt.title(f'Perron-Frobenius Eigenvector (η = {eta:.4f})')
            plt.grid(True)
            plt.savefig('eigenvector.png')
            plt.close()
        else:
            print("  Skipping eigenvector plot due to NaN values.")
        
        return eta, e

    def _solve_power_method(self, W, tol=1e-8, max_iter=10000):
        """使用幂法求解最大模特征值和对应特征向量"""
        print("  Solving eigenvalue problem using Power Method...")
        n = W.shape[0]
        # Start with a positive vector, e.g., ones or positive random
        e = np.random.rand(n) + 0.1 # Add small constant to avoid zero
        e = e / np.linalg.norm(e)

        lambda_old = 0
        lambda_max = np.nan
        final_error = np.inf

        print(f"    Running Power Method (tol={tol}, max_iter={max_iter})...")
        for k in range(max_iter):
            # Compute W @ e
            try:
                e_new = W @ e
            except Exception as err:
                print(f"    ERROR during W @ e multiplication: {err}")
                return np.nan, np.full(n, np.nan)

            # --- 检查 NaN/Inf --- #
            if np.any(np.isnan(e_new)) or np.any(np.isinf(e_new)):
                print(f"    ERROR: NaN or Inf detected in eigenvector estimate at iteration {k+1}. Stopping.")
                print(f"           Check W matrix for NaN/Inf, possibly caused by log(non-positive) in E_expc_given_x.")
                return np.nan, np.full(n, np.nan) # Return NaN to signal failure
            # --------------------

            # Estimate eigenvalue (using Rayleigh quotient for potentially better accuracy)
            e_new_norm = np.linalg.norm(e_new)
            if e_new_norm < 1e-15:
                print(f"    Iteration {k+1}: Eigenvector estimate close to zero. Stopping.")
                eta = -np.inf
                e = np.zeros(n)
                return eta, e

            # Normalize the new eigenvector estimate
            e_new = e_new / e_new_norm

            # Estimate lambda using the norm (consistent with normalization)
            lambda_max = e_new_norm

            # Check convergence
            # Use change in eigenvector and eigenvalue
            error_e = np.linalg.norm(e_new - e)
            error_lambda = np.abs(lambda_max - lambda_old)
            final_error = error_e # Report eigenvector error

            if k > 0 and k % 500 == 0:
                print(f"      Iter {k}, lambda={lambda_max:.6e}, err_e={error_e:.2e}, err_lam={error_lambda:.2e}")

            if error_e < tol and error_lambda < tol:
                print(f"    Power method converged after {k+1} iterations.")
                e = e_new
                break

            # Update for next iteration
            e = e_new
            lambda_old = lambda_max
        else:
            print(f"    WARNING: Power method did not converge within {max_iter} iterations. Max error_e = {error_e:.2e}")
            # Return the last computed values

        # --- Final processing --- # 
        # Check if lambda_max is positive (PF theory for positive matrix)
        # Power method finds eigenvalue with largest magnitude.
        # If W is positive/non-negative irreducible, this should be positive.
        if lambda_max < 0:
             print(f"    WARNING: Power method found a negative dominant eigenvalue ({lambda_max:.4e}). This might violate PF theory assumptions or indicate issues.")
             # We might need to use abs(lambda_max) and adjust eigenvector sign, but let's report first.

        # Ensure eigenvector is positive (if possible, consistent with normalization in _solve_scipy_method)
        if np.all(e <= 1e-9): # If non-positive
             print("    Eigenvector is non-positive. Flipping sign.")
             e = -e
        elif not np.all(e >= -1e-9):
             print("    WARNING: Eigenvector has mixed signs.")
        else:
             print("    Eigenvector is non-negative.")
             # Re-normalize just in case (numerical drift)
             norm_e_final = np.linalg.norm(e)
             if norm_e_final > 1e-15:
                 e = e / norm_e_final

        # Calculate eta
        eta = np.log(lambda_max) if lambda_max > 1e-15 else -np.inf

        print(f"  Power Method results:")
        print(f"    Iterations: {k+1 if k < max_iter else max_iter}")
        print(f"    Final error_e: {final_error:.2e}")
        print(f"    Lambda (eigenvalue): {lambda_max:.8f}")
        print(f"    eta (log(Lambda)): {eta:.8f}")
        print(f"    Eigenvector stats (after sign flip/norm): Min={np.min(e):.4f}, Max={np.max(e):.4f}, Norm={np.linalg.norm(e):.4f}")

        # --- Check Residual --- #
        if not np.any(np.isnan(e)) and W is not None:
            lambda_val_check = np.exp(eta)
            residual = np.max(np.abs(W @ e - lambda_val_check * e))
            print(f"    Eigenvalue residual |W e - lambda e|_inf: {residual:.4e}")
        # ---------------------- #

        return eta, e

    def solve_eigenvalue_problem(self, method='scipy'):
        """求解特征值问题 W e = λ e 并计算 xi, zeta"""
        print(f"--- Solving Eigenvalue Problem ({method} method) ---")
        if self.W is None:
            print("  Operator matrix W not computed. Computing it first...")
            self.compute_conditional_expectations_and_W()

        start_time = time.perf_counter()
        if method.lower() == 'power':
            eta, e = self._solve_power_method(self.W)
        elif method.lower() == 'scipy':
            eta, e = self._solve_scipy_method(self.W)
        else:
            raise ValueError(f"Unknown eigenvalue method: {method}. Choose 'scipy' or 'power'.")

        end_time = time.perf_counter()
        print(f"  Eigenvalue problem solved. Time: {end_time - start_time:.4f}s")

        # 计算衍生参数 xi, zeta
        if eta is not None and not np.isnan(eta):
             # 确保 alpha 不是零
             if abs(self.alpha) < 1e-9:
                 print("  Error: alpha is zero, cannot compute xi.")
                 self.xi = np.nan
                 self.zeta = np.nan
             else:
                 self.xi = self.delta - eta / self.alpha
                 print(f"  Calculated xi = delta - eta / alpha = {self.delta} - {eta:.4f} / {self.alpha:.4f} = {self.xi:.4f}")
                 # 计算 zeta = (1 - exp(-xi))^(1/(1-rho))
                 term_inside = 1.0 - np.exp(-self.xi)
                 if term_inside < 1e-10: # 如果 1 - exp(-xi) <= 0
                     print(f"  Warning: 1 - exp(-xi) is non-positive ({term_inside:.2e}). This might indicate issues. Setting zeta to NaN.")
                     self.zeta = np.nan
                 elif abs(1.0 - self.rho) < 1e-9:
                     print(f"  Warning: rho is 1. Cannot compute zeta with power 1/(1-rho). Setting zeta to NaN.")
                     self.zeta = np.nan
                 else:
                     try:
                         self.zeta = term_inside**(1.0 / (1.0 - self.rho))
                         print(f"  Calculated zeta = (1 - exp(-xi))^(1/(1-rho)) = {self.zeta:.4f}")
                     except ValueError:
                         print(f"  Error calculating zeta (likely negative base with fractional exponent). term_inside={term_inside:.2e}, exponent={1.0 / (1.0 - self.rho):.2e}. Setting zeta to NaN.")
                         self.zeta = np.nan

        else:
             print("  Cannot compute xi and zeta due to invalid eigenvalue (eta).")
             self.xi = np.nan
             self.zeta = np.nan

        self.log_eigenvalue_eta = eta
        self.eigenvector_e = e

        return self.log_eigenvalue_eta, self.eigenvector_e

    def compute_g_function(self, max_iter=10000, tol=1e-9):
        """
        根据 md Step 1 计算 g(x)
        通过迭代求解: g = (1-e^{-xi})*psi_0 + e^{-xi} * P_tilde * g
        其中 psi_0 = e(x)^{-1/alpha}
        P_tilde_{ij} = W_{ij} * (e_j / e_i) / lambda  (假设 W 包含了 kappa 项)
        """
        print("--- Computing g(x) function (Step 1) ---")
        if self.eigenvector_e is None or self.log_eigenvalue_eta is None or self.W is None:
            print("  Error: Eigenvalue/vector or W matrix not computed.")
            return None
        if self.xi is None or np.isnan(self.xi): # zeta 不是直接需要，但 xi 是
            print("  Error: xi was not computed successfully.")
            return None
        if abs(self.alpha) < 1e-9:
            print("  Error: alpha is zero. Cannot compute g(x).")
            return None

        # !!! 检查 xi 是否为正，这是 g(x) 定义收敛性的关键条件 !!!
        if self.xi <= 1e-9: # 允许非常接近零的情况，但理论上需要严格大于0
            print(f"  ERROR: xi = {self.xi:.4f} is non-positive.")
            print("         The definition of g(x) via the infinite sum requires xi > 0 for convergence.")
            print("         This indicates the parameter condition delta > eta/alpha is violated.")
            print("         Please check model parameters (delta, gamma, sigma_eis, and dynamics affecting eta).")
            self.g_function = np.full(self.nx, np.nan) # Mark as invalid
            return None

        eta = self.log_eigenvalue_eta
        lambda_val = np.exp(eta)
        e_vec = self.eigenvector_e
        W = self.W

        # --- 创建 e_vec_safe 用于后续计算 (特别是 P_tilde) ---
        # 检查来自 _solve_scipy_method 的 e_vec 是否严格为正 (允许小的数值误差)
        # 我们假设 _solve_scipy_method 已经尝试翻转符号使其为正
        # 根据用户要求，放宽正性检查标准 (例如使用 1e-30)
        positivity_threshold = 1e-30
        is_strictly_positive = np.all(e_vec > positivity_threshold)
        is_non_negative = np.all(e_vec >= -positivity_threshold)

        epsilon_safe = 1e-20 # 用于避免除零或log(0)的下限

        if is_strictly_positive:
            print("  Eigenvector e(x) is strictly positive. Using directly.")
            e_vec_safe = e_vec
        elif is_non_negative:
             print("  Warning: Eigenvector e(x) is non-negative but contains values close to zero. Using max(e, epsilon) for safety.")
             e_vec_safe = np.maximum(e_vec, epsilon_safe)
        else:
             # 如果 e_vec 仍然包含负值 (即混合符号), 不应使用 abs()
             # 使用原始 e_vec 并设置下限以避免除零, 但 P_tilde 行和可能不为 1
             print("  Warning: Eigenvector e(x) has mixed signs after normalization. Using max(e, epsilon) for safety, but P_tilde theory might not hold.")
             # 对于除法 e_j / e_i, 避免直接用负数, 但也避免 abs() 改变比率
             # 暂用 max(e_vec, epsilon), 这不是完美的, 但避免了 abs()
             # 更好的方法可能需要具体分析为何出现混合符号
             e_vec_safe = np.maximum(e_vec, epsilon_safe) # 临时的处理方式
             # 或者: 如果要严格避免负数除法，但允许负数本身
             # e_vec_safe_for_ratio = np.where(np.abs(e_vec) < epsilon_safe, np.sign(e_vec) * epsilon_safe, e_vec)

        # ---------------------------------------------------- #

        # 计算 psi_0 = e_vec_safe^{-1/alpha}
        try:
            # 需要处理 alpha 的符号以及 e_vec_safe 的值
            # 由于 e_vec_safe 保证 > 0 (>= epsilon_safe), 主要问题是 alpha
            psi_0 = e_vec_safe ** (-1.0 / self.alpha)
        except Exception as e:
            print(f"  Error computing psi_0 = e_safe^(-1/alpha): {e}")
            print(f"  alpha = {self.alpha}")
            print(f"  e_vec_safe min: {np.min(e_vec_safe)}, max: {np.max(e_vec_safe)}")
            return None
        print(f"  psi_0 stats: Min={np.min(psi_0):.4e}, Max={np.max(psi_0):.4e}, Mean={np.mean(psi_0):.4e}")


        # 构建风险调整算子 P_tilde_{ij} = W_{ij} * (e_j / e_i) / lambda
        # 使用 e_vec_safe 来计算比率 e_j / e_i
        print("  Constructing risk-adjusted operator P_tilde using e_vec_safe...")
        P_tilde = np.zeros_like(W)
        # 避免除零, 使用 e_vec_safe (已处理过零值)
        e_i_inv = 1.0 / e_vec_safe # 1 / e_i
        for i in range(self.nx):
            for j in range(self.nx):
                 P_tilde[i, j] = W[i, j] * e_vec_safe[j] * e_i_inv[i] / lambda_val
        # # 向量化尝试 (可能内存消耗大)
        # e_ratio_safe = e_vec_safe[:, np.newaxis] / e_vec_safe[np.newaxis, :] # e_ratio[j, i] = e_j / e_i
        # P_tilde = W * e_ratio_safe.T / lambda_val # (W[i,j] * e_j / e_i) / lambda

        # 检查 P_tilde 行和是否为 1 (理论上应该为1, 但可能因 e_vec 问题产生偏差)
        row_sums = np.sum(P_tilde, axis=1)
        print(f"  P_tilde row sums stats (before normalization): Min={np.min(row_sums):.4f}, Max={np.max(row_sums):.4f}, Mean={np.mean(row_sums):.4f}")
        if not np.allclose(row_sums, 1.0, atol=1e-5):
             print("  Warning: P_tilde row sums are not close to 1. This might indicate inconsistencies in W, lambda, or e.")
             # --- 注释掉强制归一化 --- #
             # print("  Forcing P_tilde rows to sum to 1...")
             # for i in range(self.nx):
             #     if abs(row_sums[i]) > 1e-9:
             #         P_tilde[i, :] /= row_sums[i]
             #     else:
             #         # 如果行和接近零，则均匀分配概率
             #         print(f"    Warning: Row {i} sum of P_tilde is near zero. Assigning uniform probability.")
             #         P_tilde[i, :] = 1.0 / self.nx # Fallback
             # print("  (P_tilde rows have been renormalized)")
             # -------------------------- #

        # 迭代求解 g = (1 - exp(-xi)) * psi_0 + exp(-xi) * P_tilde * g
        g_old = np.copy(psi_0) # 初始猜测
        exp_minus_xi = np.exp(-self.xi)
        one_minus_exp_minus_xi = 1.0 - exp_minus_xi

        print(f"  Iterating for g(x) with xi={self.xi:.4f}, exp(-xi)={exp_minus_xi:.4f}...")
        for k in range(max_iter):
            update = P_tilde @ g_old
            g_new = one_minus_exp_minus_xi * psi_0 + exp_minus_xi * update

            diff = np.max(np.abs(g_new - g_old))
            if diff < tol:
                print(f"  g(x) iteration converged after {k+1} iterations. Diff={diff:.2e}")
                self.g_function = g_new
                break

            # 检测 NaN 或 Inf
            if np.any(np.isnan(g_new)) or np.any(np.isinf(g_new)):
                print(f"  Error: NaN or Inf detected in g(x) at iteration {k+1}. Stopping.")
                self.g_function = np.full(self.nx, np.nan) # Mark as invalid
                return None

            g_old = g_new
            if k > 0 and k % 500 == 0:
                 print(f"    Iteration {k}, Diff={diff:.2e}, g range=[{np.min(g_new):.2e}, {np.max(g_new):.2e}]")
        else:
            print(f"  Warning: g(x) iteration did not converge within {max_iter} iterations. Max diff={diff:.2e}")
            self.g_function = g_new # 使用最后的结果

        if not np.any(np.isnan(self.g_function)):
            print(f"  g(x) stats: Min={np.min(self.g_function):.4e}, Max={np.max(self.g_function):.4e}, Mean={np.mean(self.g_function):.4e}")
            # 可视化 g(x)
            plt.figure(figsize=(10, 6))
            plt.plot(self.x_grid, self.g_function, 'g.-', linewidth=1, markersize=4)
            plt.xlabel('Exogenous State (x)')
            plt.ylabel('g(x)')
            plt.title('g(x) Function (from Step 1)')
            plt.grid(True)
            plt.savefig('g_function.png')
            plt.close()
        else:
            print("  g(x) contains NaN values. Skipping stats and plot.")


        return self.g_function


    def compute_f_function(self):
        """根据 md Step 2 计算 f(x) = g(x) * e(x)^(1/alpha)"""
        print("--- Computing f(x) function (Step 2) ---")
        if self.g_function is None or np.any(np.isnan(self.g_function)):
            print("  Error: g(x) is not computed or contains NaN.")
            return None
        if self.eigenvector_e is None or np.any(np.isnan(self.eigenvector_e)):
             print("  Error: Eigenvector e(x) is not computed or contains NaN.")
             return None
        if abs(self.alpha) < 1e-9:
             print("  Error: alpha is zero. Cannot compute f(x).")
             return None

        # --- 使用来自 __init__ 或 _solve_scipy_method 的 e_vec --- #
        # 关键：不再使用 abs()。直接使用 e_vec (可能包含负值)。
        # 这在数学上更接近理论，但如果 e_vec 有负值且 1/alpha 是分数，会产生复数/NaN。
        e_vec_raw = self.eigenvector_e
        # 仍然需要处理可能的零值以避免 log(0) 或除零，但不改变符号
        epsilon_f = 1e-30 # 非常小的下限以避免 0^(neg frac)
        # 使用 np.sign 保持符号, 但对接近 0 的值应用 epsilon
        e_vec_for_pow = np.where(np.abs(e_vec_raw) < epsilon_f,
                                 np.sign(e_vec_raw) * epsilon_f,
                                 e_vec_raw)
        # ------------------------------------------------------ #

        try:
            # 计算 e(x)^(1/alpha) - 可能产生复数!
            # 允许复数结果，后面检查
            e_pow_term = np.emath.power(e_vec_for_pow, (1.0 / self.alpha))
            # # 或者，如果确定需要实数结果，但允许NaN
            # e_pow_term = np.power(e_vec_for_pow, (1.0 / self.alpha))
        except Exception as e:
            print(f"  Error computing e(x)^(1/alpha) using emath.power: {e}")
            print(f"  alpha = {self.alpha}")
            print(f"  e_vec_for_pow min: {np.min(e_vec_for_pow)}, max: {np.max(e_vec_for_pow)}")
            self.f_function = np.full(self.nx, np.nan)
            return None

        # 检查是否产生了复数
        if np.any(np.iscomplex(e_pow_term)):
            print("  Warning: Calculating e(x)^(1/alpha) resulted in complex numbers.")
            print("           This is likely due to negative base e(x) with fractional exponent 1/alpha.")
            print("           Taking the real part, but this indicates theoretical inconsistency.")
            e_pow_term = np.real(e_pow_term)

        self.f_function = self.g_function * e_pow_term
        print(f"  f(x) = V^(1-rho) stats: Min={np.min(self.f_function):.4e}, Max={np.max(self.f_function):.4e}, Mean={np.mean(self.f_function):.4e}")

        # 可视化 f(x)
        plt.figure(figsize=(10, 6))
        plt.plot(self.x_grid, self.f_function, 'm.-', linewidth=1, markersize=4)
        plt.xlabel('Exogenous State (x)')
        plt.ylabel('f(x) = V^(1-rho)')
        plt.title('f(x) = V^(1-rho) Function (from Step 2)')
        plt.grid(True)
        plt.savefig('f_function.png')
        plt.close()

        return self.f_function


    def compute_R_md_term(self):
        """根据 md Step 3 计算 R_md = [ (f(x) - zeta^(1-rho)) / exp(-delta) ]^(1/(1-rho))"""
        print("--- Computing R_md term (from Bellman equation) ---")
        if self.f_function is None or np.any(np.isnan(self.f_function)):
            print("  Error: f(x) not computed or contains NaN.")
            self.R_md_term = np.full(self.nx, np.nan)
            return None
        if self.zeta is None or np.isnan(self.zeta):
            print("  Error: zeta is None or NaN.")
            self.R_md_term = np.full(self.nx, np.nan)
            return None
        if abs(1.0 - self.rho) < 1e-9:
            print("  Error: rho is 1. Cannot compute R_md term.")
            self.R_md_term = np.full(self.nx, np.nan)
            return None

        try:
            zeta_pow_1_rho = self.zeta ** (1.0 - self.rho)
        except ValueError:
             print(f"  Error computing zeta^(1-rho). zeta={self.zeta:.4e}, 1-rho={1.0-self.rho:.4e}. Setting R_md to NaN.")
             self.R_md_term = np.full(self.nx, np.nan)
             return None

        exp_minus_delta = np.exp(-self.delta)

        numerator = self.f_function - zeta_pow_1_rho
        # 检查分子是否显著为负
        if np.any(numerator < -1e-9): # 允许小的数值误差
             min_num = np.min(numerator)
             print(f"  Warning: f(x) - zeta^(1-rho) is negative for some x (min={min_num:.2e}). Theory suggests it should be non-negative. Clamping to zero.")
             numerator = np.maximum(numerator, 0)

        term_inside_power = numerator / exp_minus_delta
        exponent_term = 1.0 / (1.0 - self.rho)

        try:
            # 计算 R = term_inside_power ^ exponent_term
            # 需要处理 term_inside_power 为 0 或负数的情况，特别是当 exponent_term 不是整数时
            self.R_md_term = np.zeros_like(term_inside_power)
            valid_mask = term_inside_power > 1e-15 # 仅对正数计算幂
            self.R_md_term[valid_mask] = term_inside_power[valid_mask] ** exponent_term
            if np.any(~valid_mask):
                 print(f"  Note: Setting R_md term to 0 where f(x) - zeta^(1-rho) <= 0.")

        except Exception as e:
            print(f"  Error computing R_md term = term_inside^(1/(1-rho)): {e}")
            print(f"  term_inside min={np.min(term_inside_power):.2e}, max={np.max(term_inside_power):.2e}")
            print(f"  exponent = {exponent_term:.4f}")
            self.R_md_term = np.full(self.nx, np.nan)
            return None

        if not np.any(np.isnan(self.R_md_term)):
            print("  R_md = R(Y'*C'/C)"+f" stats: Min={np.min(self.R_md_term):.4e}, Max={np.max(self.R_md_term):.4e}, Mean={np.mean(self.R_md_term):.4e}")
            # 可视化 R term
            plt.figure(figsize=(10, 6))
            plt.plot(self.x_grid, self.R_md_term, 'c.-', linewidth=1, markersize=4)
            plt.xlabel('Exogenous State (x)')
            plt.ylabel('R_md term value')
            plt.title('R_md Term (from Bellman Eq)')
            plt.grid(True)
            plt.savefig('R_md_term.png')
            plt.close()
        else:
            print("  R_md term contains NaN values. Skipping stats and plot.")

        return self.R_md_term

    def compute_sdf_expectation_matrix(self):
        """
        计算 SDF 的条件期望矩阵 E[M_{t+1}|X_t=x, C_t=c]
        公式: E[M|x_i, c_j] = e^{-delta} (R_{md}(x_i))^{gamma-rho} E [ (C'/C)^{-gamma} (V'/C')^{rho-gamma} | x_i, c_j ]
        其中:
         C_{t+1}/C_t = exp(c_{t+1}-c_t) = exp(alpha0 + alpha1*x + alpha2*x' + (alpha3-1)*c)
         V_{t+1}/C_{t+1} = f(X_{t+1})^{1/(1-rho)}
         R_md(x_t) is computed in compute_R_md_term
         rho-gamma

        返回: E[M | x, c] (nx x nc 矩阵)
        """
        print("--- Computing SDF Expectation Matrix E[M|x,c] ---")
        if self.f_function is None or np.any(np.isnan(self.f_function)):
             print("  Error: f(x) not computed or contains NaN.")
             return None
        if self.R_md_term is None or np.any(np.isnan(self.R_md_term)):
            print("  Error: R_md term not computed or contains NaN.")
            return None
        if self.P is None:
             print("  Error: Transition matrix P not available.")
             return None
        if abs(1.0 - self.rho) < 1e-9:
             print("  Error: rho is 1. Cannot compute certain SDF terms.")
             return None

        f_vec = self.f_function
        R_md_vec = self.R_md_term
        P = self.P
        exp_neg_delta = np.exp(-self.delta)
        rho_val = self.rho
        gamma_val = self.gamma
        exponent_f_num = rho_val - gamma_val # rho - gamma
        exponent_V = 1.0 / (1.0 - self.rho)

        a0, a1, a2, a3 = self.alpha_coeff
        b0, b1, b2 = self.beta_coeff

        sdf_matrix = np.zeros((self.nx, self.nc))

        # Precompute f(xk)^((rho-gamma)/(1-rho)) - indexed by k (x')
        try:
            f_vec_safe = np.maximum(f_vec, 1e-20)
            exponent_f_term_on_f = exponent_f_num * exponent_V
            f_pow_term_k = f_vec_safe ** exponent_f_term_on_f
        except Exception as e:
            print(f"  Error pre-computing f terms for SDF: {e}")
            return None

        # Precompute R_md(xi)^(gamma-rho) - indexed by i (x)
        try:
            R_md_vec_safe = np.maximum(R_md_vec, 1e-20)
            R_pow_exponent_i = R_md_vec_safe ** (-exponent_f_num)
        except Exception as e:
            print(f"  Error pre-computing R_md terms: {e}")
            return None

        # Loop to calculate E[M | i, j]
        print(f"  Calculating expectation for {self.nx} x {self.nc} states...")
        for i in range(self.nx):
            x_i = self.x_grid[i]
            R_i_pow = R_pow_exponent_i[i]
            exp_term_const_i = -gamma_val * ((a0 + b0) + (a1 + b1) * x_i)

            # --- Calculate the Expectation Term --- #
            # Expectation is over k (x')
            # E_i [ exp(-gamma*(a2+b2)*xk) * f(xk)^((rho-gamma)/(1-rho)) ]
            inner_term_vec_k = np.exp(-gamma_val * (a2 + b2) * self.x_grid) * f_pow_term_k
            expected_inner_term_i = P[i, :] @ inner_term_vec_k
            # -------------------------------------- #

            for j in range(self.nc):
                c_j = self.c_grid[j]
                exp_term_cj = -gamma_val * (a3 - 1.0) * c_j

                # Combine terms: E[M|i,j] = exp(-delta) * R_i_pow * exp(exp_term_const_i + exp_term_cj) * expected_inner_term_i
                sdf_matrix[i, j] = exp_neg_delta * R_i_pow * np.exp(exp_term_const_i + exp_term_cj) * expected_inner_term_i


        self.sdf_expectation_matrix = sdf_matrix # Store the matrix
        # self.sdf_std = np.full((self.nx, self.nc), np.nan) # Std not computed here

        if not np.any(np.isnan(self.sdf_expectation_matrix)):
            print(f"  SDF Expectation Matrix E[M|x,c]: Min={np.min(self.sdf_expectation_matrix):.4e}, Max={np.max(self.sdf_expectation_matrix):.4e}, Mean={np.mean(self.sdf_expectation_matrix):.4e}")
            # 可视化 SDF 均值矩阵
            plt.figure(figsize=(10, 6))
            plt.pcolormesh(self.x_grid, self.c_grid, self.sdf_expectation_matrix.T, cmap='viridis', shading='gouraud')
            plt.colorbar(label='E[SDF | x, c]')
            plt.xlabel('Exogenous State (x)')
            plt.ylabel('Consumption State (c)')
            plt.title('SDF Expectation Matrix E[M|x, c]')
            plt.grid(True)
            plt.savefig('sdf_expectation_matrix.png')
            plt.close()
        else:
            print("  SDF Expectation Matrix contains NaN values. Skipping stats and plot.")

        return self.sdf_expectation_matrix

    def compute_sdf_realized_tensor(self):
        """
        计算实现的 (Realized) SDF 三维张量 M(x_i, c_j, x_k)
        公式: M(xi, cj, xk) = e^{-delta} * (C'/C)^{-gamma} * [ (V'/C') / R_md(xi) ]^(rho-gamma)
        其中 C'/C = exp(a0 + a1*xi + a2*xk + (a3-1)*cj)
            V'/C' = f(xk)^(1/(1-rho))
            R_md(xi) is computed in compute_R_md_term

        返回: M(x, c, x') (nx x nc x nx 张量)
        """
        print("--- Computing Realized SDF Tensor M(x, c, x') ---")
        if self.f_function is None or np.any(np.isnan(self.f_function)):
             print("  Error: f(x) not computed or contains NaN.")
             return None
        if self.R_md_term is None or np.any(np.isnan(self.R_md_term)):
           print("  Error: R_md term not computed or contains NaN.")
           return None
        if abs(1.0 - self.rho) < 1e-9:
             print("  Error: rho is 1. Cannot compute certain SDF terms.")
             return None

        f_vec = self.f_function
        R_md_vec = self.R_md_term
        exp_neg_delta = np.exp(-self.delta)
        rho_val = self.rho
        gamma_val = self.gamma
        exponent_f_num = rho_val - gamma_val # rho - gamma
        exponent_V = 1.0 / (1.0 - self.rho)

        a0, a1, a2, a3 = self.alpha_coeff
        b0, b1, b2 = self.beta_coeff

        sdf_tensor = np.zeros((self.nx, self.nc, self.nx))

        # 预计算 f(xk)^((rho-gamma)/(1-rho))
        try:
            f_vec_safe = np.maximum(f_vec, 1e-20)
            exponent_f_term_on_f = exponent_f_num * exponent_V
            f_pow_term_k = f_vec_safe ** exponent_f_term_on_f
        except Exception as e:
            print(f"  Error pre-computing f terms for SDF: {e}")
            return None

        # 预计算 R_md(xi)^(gamma-rho)
        try:
            R_md_vec_safe = np.maximum(R_md_vec, 1e-20)
            R_pow_exponent_i = R_md_vec_safe ** (-exponent_f_num)
        except Exception as e:
            print(f"  Error pre-computing R_md terms: {e}")
            return None

        # Loop to calculate M(i, j, k)
        print(f"  Calculating tensor elements for {self.nx} x {self.nc} x {self.nx} states...")
        for i in range(self.nx):
            x_i = self.x_grid[i]
            R_factor = R_pow_exponent_i[i]
            exp_term_xi = -gamma_val * ((a0 + b0) + (a1 + b1) * x_i)

            for j in range(self.nc):
                c_j = self.c_grid[j]
                exp_term_cj = -gamma_val * (a3 - 1.0) * c_j

                for k in range(self.nx):
                    x_k = self.x_grid[k]
                    exp_term_xk = -gamma_val * (a2 + b2) * x_k
                    f_factor = f_pow_term_k[k]

                    # 计算增长率指数部分
                    c_growth_exponent = exp_term_xi + exp_term_cj + exp_term_xk

                    # 组合所有项
                    sdf_tensor[i, j, k] = exp_neg_delta * np.exp(c_growth_exponent) * R_factor * f_factor

                    #if sdf_tensor[i, j, k] > 1e10 or sdf_tensor[i, j, k] < 1e-10:
                    #    print(f"exp_term_xi = {exp_term_xi:.4e}, exp_term_cj = {exp_term_cj:.4e}, exp_term_xk = {exp_term_xk:.4e}, R_factor = {R_factor:.4e}, f_factor = {f_factor:.4e}")


        self.sdf_realized_tensor = sdf_tensor

        if not np.any(np.isnan(self.sdf_realized_tensor)):
            print(f"  Realized SDF Tensor M(x,c,x'): Min={np.min(self.sdf_realized_tensor):.4e}, Max={np.max(self.sdf_realized_tensor):.4e}, Mean={np.mean(self.sdf_realized_tensor):.4e}")
            # 在这里不直接绘制 3D 张量，但可以根据需要进行后续处理和绘图
        else:
            print("  Realized SDF Tensor contains NaN values.")

        return self.sdf_realized_tensor

    def run_analysis(self):
        """运行完整的分析流程: W -> e,eta -> g -> f -> R -> E[SDF | x, c]"""
        print("\n--- Starting Full Analysis ---")
        # 1. 计算 W 和特征值/向量
        self.compute_conditional_expectations_and_W()
        self.solve_eigenvalue_problem()

        # 检查特征值问题是否成功
        if self.log_eigenvalue_eta is None or np.isnan(self.log_eigenvalue_eta) or \
           self.eigenvector_e is None or np.any(np.isnan(self.eigenvector_e)):
            print("Error: Failed to solve eigenvalue problem. Stopping analysis.")
            return

        # 2. 计算 g(x)
        self.compute_g_function()
        if self.g_function is None or np.any(np.isnan(self.g_function)):
             print("Error: Failed to compute g(x). Stopping analysis.")
             return

        # 3. 计算 f(x)
        self.compute_f_function()
        if self.f_function is None or np.any(np.isnan(self.f_function)):
             print("Error: Failed to compute f(x). Stopping analysis.")
             return

        # 4. 计算 R 项 (新方法)
        self.compute_R_md_term()
        if self.R_md_term is None or np.any(np.isnan(self.R_md_term)):
             print("Error: Failed to compute R term. Stopping analysis.")
             return

        # 5. 计算 SDF 期望矩阵 (新方法)
        self.compute_sdf_expectation_matrix()
        self.compute_sdf_realized_tensor()    # Computes the 3D tensor

        print("\n--- Analysis Completed ---")

def computer_solver(solver):
    print("\n--- Starting Full Analysis (with specified method) ---")
    # 1. 计算 W 和特征值/向量
    solver.compute_conditional_expectations_and_W()
    solver.solve_eigenvalue_problem(method='power') # <-- SPECIFY METHOD HERE

    # Check if eigenvalue problem failed
    if solver.log_eigenvalue_eta is None or np.isnan(solver.log_eigenvalue_eta) or \
       solver.eigenvector_e is None or np.any(np.isnan(solver.eigenvector_e)):
        print("Error: Failed to solve eigenvalue problem. Stopping analysis.")
    else:
        # 2. 计算 g(x)
        solver.compute_g_function()
        if solver.g_function is None or np.any(np.isnan(solver.g_function)):
             print("Error: Failed to compute g(x). Stopping analysis.")
        else:
            # 3. 计算 f(x)
            solver.compute_f_function()
            if solver.f_function is None or np.any(np.isnan(solver.f_function)):
                 print("Error: Failed to compute f(x). Stopping analysis.")
            else:
                # 4. 计算 R 项 (新方法)
                solver.compute_R_md_term()
                if solver.R_md_term is None or np.any(np.isnan(solver.R_md_term)):
                     print("Error: Failed to compute R term. Stopping analysis.")
                else:
                    # 5. 计算 SDF 期望矩阵 (新方法)
                    solver.compute_sdf_expectation_matrix()
                    solver.compute_sdf_realized_tensor()    # Computes the 3D tensor

if __name__ == "__main__":
    # 更新参数字典，包含递归效用参数
    params = {
        # 原有参数 (用于模拟和构建 W)
        'gamma': 10.0,
        'alpha': [-6.8216, 1.1815, -1.0845, -0.2251], # 示例: alpha_coeff for c dynamics
        'beta': [-5.0166, -3.6874, 2.2033],        # 示例: beta_coeff for K dynamics (if any)
        'rho_x': 0.95,                 # 外生状态持续性
        'x_bar': -3.56,                  # 外生状态长期均值
        'sigma_x': 0.026,               # 外生状态波动率
        'nx': 100,                      # x 网格点数 (减少以加速)
        'x_min': -3.9,                 # x 范围 (根据 x_bar 和 rho_x, sigma_x 调整)
        'x_max': -3.2,
        'nc': 100,                      # c 网格点数
        'c_min': -6,                 # c 范围 (需要覆盖模拟范围)
        'c_max': -5.6,
        'num_simulations': 2000,        # 模拟路径数 (减少以加速)
        'time_periods': 1000,          # 每条路径长度 (减少以加速)
        'burn_in': 500,                # 预热期 (减少以加速)

        # 新增递归效用参数
        'delta': 0.10,                # 主观贴现率因子 (对应 beta=exp(-delta) approx 0.994)
        'sigma_eis': 2,              # 跨期替代弹性 (不能为1)
    }

    # 检查参数有效性
    if abs(params['sigma_eis'] - 1.0) < 1e-9:
        raise ValueError("sigma_eis cannot be 1.0")
    if abs(params['gamma'] - 1.0) < 1e-9:
        raise ValueError("gamma cannot be 1.0")

    # 创建求解器实例并运行分析
    solver = RecursiveUtilitySolver(params)
    
    

    # --- Choose Eigenvalue Method --- #
    # solver.run_analysis() # Default uses scipy
    # OR specify power method explicitly if desired
    # Temporarily replace run_analysis steps to insert method choice

    print("\n--- Starting Full Analysis (with specified method) ---")
    # 1. 计算 W 和特征值/向量
    solver.compute_conditional_expectations_and_W()
    solver.solve_eigenvalue_problem(method='power') # <-- SPECIFY METHOD HERE

    # Check if eigenvalue problem failed
    if solver.log_eigenvalue_eta is None or np.isnan(solver.log_eigenvalue_eta) or \
       solver.eigenvector_e is None or np.any(np.isnan(solver.eigenvector_e)):
        print("Error: Failed to solve eigenvalue problem. Stopping analysis.")
    else:
        # 2. 计算 g(x)
        solver.compute_g_function()
        if solver.g_function is None or np.any(np.isnan(solver.g_function)):
             print("Error: Failed to compute g(x). Stopping analysis.")
        else:
            # 3. 计算 f(x)
            solver.compute_f_function()
            if solver.f_function is None or np.any(np.isnan(solver.f_function)):
                 print("Error: Failed to compute f(x). Stopping analysis.")
            else:
                # 4. 计算 R 项 (新方法)
                solver.compute_R_md_term()
                if solver.R_md_term is None or np.any(np.isnan(solver.R_md_term)):
                     print("Error: Failed to compute R term. Stopping analysis.")
                else:
                    # 5. 计算 SDF 期望矩阵 (新方法)
                    solver.compute_sdf_expectation_matrix()
                    solver.compute_sdf_realized_tensor()    # Computes the 3D tensor

    print("\n--- Analysis Completed ---")

    print("\nScript finished.")
