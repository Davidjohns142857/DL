import numpy as np
import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
from numba import njit
import matplotlib.pyplot as plt
from scipy import interpolate
import time

# 配置matplotlib使用英文标签
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Arial']

class SDFCalculator:
    def __init__(self, params):
        """
        初始化SDF计算器
        
        参数:
        params: 包含所有模型参数的字典
            eta0, eta1, eta2: 资本积累方程的参数
            alpha0, alpha1, alpha2: 消费增长方程的参数
            rho_x, sigma_x: 外生状态变量x的参数
            beta: 时间折现因子
            sigma: EZ效用函数中的参数
            kappa: 递归效用的参数
            gamma: 风险厌恶系数
        """
        # 从参数字典中提取所有参数
        self.eta0 = params.get('eta0')
        self.eta1 = params.get('eta1')
        self.eta2 = params.get('eta2')
        self.eta3 = params.get('eta3')
        self.sigma_k = params.get('sigma_k')
        self.mu_k = params.get('mu_k')
        self.alpha0 = params.get('alpha0')
        self.alpha1 = params.get('alpha1')
        self.alpha2 = params.get('alpha2')
        self.alpha3 = params.get('alpha3')
        self.sigma_c = params.get('sigma_c')
        self.mu_c = params.get('mu_c')
        self.rho_x = params.get('rho_x')
        self.sigma_x = params.get('sigma_x')
        self.x_bar = params.get('x_bar', 0)  # 默认为0
        self.beta = params.get('beta')
        self.sigma = params.get('sigma')
        self.kappa = params.get('kappa')
        self.gamma = params.get('gamma')
        
        # 网格设置
        self.nx = params.get('nx', 20)  # x网格点数
        self.nc = params.get('nc', 20)  # c网格点数
        self.nv = params.get('nv', 10)  # 随机冲击的离散点数
        
        # 设置状态空间网格
        self.setup_grids(params)
        
        # 初始化价值函数
        self.w = np.ones((self.nx, self.nc))  # 初始猜测值为1
        
    def setup_grids(self, params):
        """设置状态空间的网格"""
        # 设置x的网格
        x_min = params.get('x_min', -0.5)
        x_max = params.get('x_max', 0.5)
        self.x_grid = np.linspace(x_min, x_max, self.nx)
        
        # 设置c的网格
        c_min = params.get('c_min', -0.5)
        c_max = params.get('c_max', 0.5)
        self.c_grid = np.linspace(c_min, c_max, self.nc)
        
        # 设置高斯-埃尔米特求积点和权重
        v_points, v_weights = np.polynomial.hermite.hermgauss(self.nv)
        self.v_points = v_points * np.sqrt(2)  # 调整为标准正态分布
        self.v_weights = v_weights / np.sqrt(np.pi)  # 调整权重
    
    def next_period_states(self, x, c):
        """计算下一期的状态变量值"""
        # 当前网格上的所有x和c值的组合
        x_mesh, c_mesh = np.meshgrid(x, c, indexing='ij')
        
        
        # 计算下一期所有可能的x值
        x_next = np.zeros((self.nx, self.nc, self.nv))
        for i in range(self.nv):
            x_next[:, :, i] = (1 - self.rho_x) * self.x_bar + self.rho_x * x_mesh + self.sigma_x * self.v_points[i]

        # 计算下一期的K'/K (log值)
        log_k_ratio = np.zeros((self.nx, self.nc, self.nv))
        # 计算下一期的c值
        log_c_next = np.zeros((self.nx, self.nc, self.nv))
        for i in range(self.nv):
            log_c_next[:, :, i] = self.alpha0 + self.alpha1 * x_next[:, :, i] + self.alpha2 * x_mesh + self.eta3 * c_mesh
            
            log_k_ratio[:, :, i] = self.eta0 + self.eta1 * x_next[:, :, i]  + self.eta2 * x_mesh + self.eta3 * c_mesh
        
        
        return log_k_ratio, x_next, log_c_next
    
    def interpolate_value(self, x_next, c_next):
        """在网格外的点上插值计算价值函数"""
        # 创建插值函数
        interp_func = interpolate.RegularGridInterpolator(
            (self.x_grid, self.c_grid), 
            self.w, 
            bounds_error=False, 
            fill_value=None
        )
        
        # 将x_next和c_next重塑为适合插值的形式
        points = np.stack([x_next.flatten(), c_next.flatten()], axis=-1)
        
        # 进行插值
        w_next = interp_func(points).reshape(x_next.shape)
        
        return w_next
    
    def solve_value_function(self, max_iter=1000, tol=1e-6):
        """解价值函数的迭代算法"""
        error = float('inf')
        iter_count = 0
        
        start_time = time.time()
        
        while error > tol and iter_count < max_iter:
            w_old = self.w.copy()
            
            # 计算下一期的状态
            log_k_ratio, x_next, log_c_next = self.next_period_states(self.x_grid, self.c_grid)
            
            # 将对数值转换回水平值
            k_ratio = np.exp(log_k_ratio)
            c_next = np.exp(log_c_next)
            
            # 对超出网格范围的下一期状态变量进行修正
            x_next = np.clip(x_next, self.x_grid.min(), self.x_grid.max())
            c_next = np.clip(np.exp(log_c_next), np.exp(self.c_grid.min()), np.exp(self.c_grid.max()))
            log_c_next = np.log(c_next)
            
            # 在新的状态点上插值计算w'
            w_next = np.zeros((self.nx, self.nc, self.nv))
            for i in range(self.nv):
                w_next[:, :, i] = self.interpolate_value(x_next[:, :, i], log_c_next[:, :, i])
            
            # 计算期望值
            expected_term = np.zeros((self.nx, self.nc))
            for i in range(self.nv):
                # 计算期望中的项
                term = (k_ratio[:, :, i] ** (1 - self.gamma)) * \
                       (np.exp(log_c_next[:, :, i] - np.meshgrid(self.c_grid, self.x_grid, indexing='ij')[0]) ** (-self.kappa / self.sigma)) * \
                       (w_next[:, :, i] ** self.kappa)
                       
                expected_term += term * self.v_weights[i]
            
            # 更新价值函数w
            c_values = np.exp(np.meshgrid(self.c_grid, self.x_grid, indexing='ij')[0])
            self.w = c_values + self.beta * (expected_term ** (1 / self.kappa))
            
            # 计算误差
            error = np.max(np.abs(self.w - w_old) / (np.abs(w_old) + 1e-10))
            iter_count += 1
            
            if iter_count % 10 == 0:
                print(f"迭代 {iter_count}, 误差 = {error:.8f}")
                print("max w_next:", np.max(w_next))
                print("min w_next:", np.min(w_next))
                print("max expected_term:", np.max(expected_term))
                print("min expected_term:", np.min(expected_term))
                print("max log_c_next:", np.max(log_c_next))
                print("min log_c_next:", np.min(log_c_next))
        
        elapsed_time = time.time() - start_time
        print(f"求解完成。总迭代次数: {iter_count}, 最终误差: {error:.8f}")
        print(f"计算用时: {elapsed_time:.2f} 秒")
        
        return self.w
    
    def calculate_sdf(self):
        """计算随机贴现因子 M"""
        # 计算下一期的状态
        log_k_ratio, x_next, log_c_next = self.next_period_states(self.x_grid, self.c_grid)
        
        # 将对数值转换为水平值，并添加nv维度
        #k_growth = np.exp(log_k_ratio[:, :, np.newaxis] * np.ones((1, 1, self.nv)))
        k_growth = log_k_ratio
        
        # 计算消费增长率
        current_c = np.exp(np.meshgrid(self.c_grid, self.x_grid, indexing='ij')[0])
        current_c_expanded = np.expand_dims(current_c, axis=2) * np.ones((1, 1, self.nv))
        c_next_values = np.exp(log_c_next)
        c_growth = c_next_values / current_c_expanded
        
        # 在新的状态点上插值计算w'
        w_next = np.zeros((self.nx, self.nc, self.nv))
        for i in range(self.nv):
            w_next[:, :, i] = self.interpolate_value(x_next[:, :, i], log_c_next[:, :, i])
        
        # 计算 w-c
        w_minus_c = np.expand_dims(self.w - current_c, axis=2) * np.ones((1, 1, self.nv))
        
        # 计算SDF
        M = np.zeros((self.nx, self.nc, self.nv))
        for i in range(self.nv):
            M[:, :, i] = (self.beta ** self.kappa) * \
                         (k_growth[:, :, i] ** (-self.gamma)) * \
                         (c_growth[:, :, i] ** (-self.kappa / self.sigma)) * \
                         ((w_next[:, :, i] / w_minus_c[:, :, i]) ** (self.kappa - 1))
            M[:, :, i] = np.clip(M[:, :, i], 0.5, 10)
        
        return M
    
    def plot_value_function(self):
        """绘制价值函数"""
        plt.figure(figsize=(10, 8))
        X, C = np.meshgrid(self.x_grid, self.c_grid)
        
        ax = plt.axes(projection='3d')
        surf = ax.plot_surface(X, C, self.w.T, cmap='viridis')
        
        plt.colorbar(surf)
        ax.set_xlabel('Exogenous State x')
        ax.set_ylabel('Log Consumption log(c)')
        ax.set_zlabel('Value Function w')
        ax.set_title('Value Function under Recursive Utility')
        
        plt.tight_layout()
        plt.savefig('value_function.png')
        plt.close()
    
    def plot_sdf(self, M):
        """绘制SDF在不同状态下的分布"""
        # 使用权重计算每个状态点的加权平均SDF
        M_mean = np.zeros((self.nx, self.nc))
        for i in range(self.nv):
            M_mean += M[:, :, i] * self.v_weights[i]
        
        plt.figure(figsize=(10, 8))
        X, C = np.meshgrid(self.x_grid, self.c_grid)
        
        ax = plt.axes(projection='3d')
        surf = ax.plot_surface(X, C, M_mean.T, cmap='coolwarm')
        
        plt.colorbar(surf)
        ax.set_xlabel('Exogenous State x')
        ax.set_ylabel('Log Consumption log(c)')
        ax.set_zlabel('Average SDF (M)')
        ax.set_title('Stochastic Discount Factor under Recursive Utility')
        
        plt.tight_layout()
        plt.savefig('sdf_mean.png')
        plt.close()
        
        # 计算SDF的加权标准差
        M_squared_mean = np.zeros((self.nx, self.nc))
        for i in range(self.nv):
            M_squared_mean += (M[:, :, i] ** 2) * self.v_weights[i]
        
        M_std = np.sqrt(np.maximum(M_squared_mean - M_mean**2, 0))
        
        plt.figure(figsize=(10, 8))
        ax = plt.axes(projection='3d')
        surf = ax.plot_surface(X, C, M_std.T, cmap='plasma')
        
        plt.colorbar(surf)
        ax.set_xlabel('Exogenous State x')
        ax.set_ylabel('Log Consumption log(c)')
        ax.set_zlabel('SDF Std Dev')
        ax.set_title('Conditional Volatility of Stochastic Discount Factor')
        
        plt.tight_layout()
        plt.savefig('sdf_std.png')
        plt.close()
        
        # 保存SDF的数值结果
        np.save('sdf_values.npy', M)
        np.save('sdf_mean.npy', M_mean)
        np.save('sdf_std.npy', M_std)
        
        # 打印一些统计数据
        print(f"平均SDF: {np.mean(M_mean):.4f}")
        print(f"最大SDF: {np.max(M_mean):.4f}")
        print(f"最小SDF: {np.min(M_mean):.4f}")
        print(f"SDF标准差均值: {np.mean(M_std):.4f}")

# 示例用法
if __name__ == "__main__":
    # 设置参数
    params = {
        # 资本积累方程参数
        'eta0': 0.01,
        'eta1': 0.5,
        'eta2': 0.2,
        'eta3': 0.2,
        'mu_k': 0,
        'sigma_k' : 1,
        
        # 消费增长方程参数
        'alpha0': 0.005,
        'alpha1': 0.4,
        'alpha2': 0.3,
        'alpha3': 0.2,
        'mu_c': 0,
        'sigma_c' : 1,
        
        # 外生状态变量参数
        'rho_x': 0.95,
        'sigma_x': 0.012,
        'x_bar': -3.6,
        
        # 递归效用参数
        'beta': 0.994,
        'sigma': 2,
        'kappa': -18,  # 通常为负值
        'gamma': 10,
        
        # 网格参数
        'nx': 1000,
        'nc': 1000,
        'nv': 50,
        'x_min': -4,
        'x_max': 4,
        'c_min': -4,
        'c_max': 4
    }
    
    # 创建SDF计算器
    calculator = SDFCalculator(params)
    
    # 求解价值函数
    calculator.solve_value_function(max_iter=1000, tol=1e-5)
    
    # 绘制价值函数
    calculator.plot_value_function()
    
    # 计算SDF
    M = calculator.calculate_sdf()

    # 保存M
    np.save('M.npy', M)
    
    # 绘制SDF
    calculator.plot_sdf(M)
    
    print("计算完成。生成的图像已保存。") 