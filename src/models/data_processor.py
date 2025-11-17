#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
数据处理工具（精简版）:
1. 加载market数据
2. 线性拟合出alpha和beta参数
3. 拟合出c_policy的形式
4. 形成范围较为稳定的x,c网格
"""

import argparse
import numpy as np
import pandas as pd
import os
import sys
from statsmodels.tsa.ar_model import AutoReg
import statsmodels.api as sm
from sklearn.linear_model import LinearRegression

def load_market_data(file_path):
    """加载市场数据"""
    try:
        print(f"正在加载市场数据: {file_path}")
        data = pd.read_csv(file_path)
        print(f"成功加载数据，共 {len(data)} 条记录")
        return data
    except Exception as e:
        print(f"加载数据失败: {e}")
        return None

def estimate_alpha_parameters(data):
    """估计alpha参数，用于x的AR(1)过程
    x_{t+1} = (1-rho_x)*x_bar + rho_x*x_t + sigma_x*e_{t+1}
    """
    if 'x' not in data.columns:
        print("缺少必要的列: x")
        return None, None, None
    
    try:
        # 提取x列作为状态变量
        x = data['x'].values
        
        # 拟合AR(1)模型
        model = AutoReg(x, lags=1)
        result = model.fit()
        
        # 提取参数
        rho_x = result.params[1]  # AR系数
        constant = result.params[0]  # 常数项
        x_bar = constant / (1 - rho_x)  # 计算长期均值
        
        # 计算残差标准差作为sigma_x
        residuals = result.resid[1:]  # 跳过第一个NaN值
        sigma_x = np.std(residuals)
        
        print(f"估计的alpha参数:")
        print(f"rho_x = {rho_x:.4f}")
        print(f"x_bar = {x_bar:.4f}")
        print(f"sigma_x = {sigma_x:.4f}")
        
        return rho_x, x_bar, sigma_x
    except Exception as e:
        print(f"估计alpha参数失败: {e}")
        return None, None, None

def estimate_consumption_alpha_parameters(data):
    """估计消费函数的alpha参数 (回归c'对x,x',c)
    c_{t+1} = alpha_0 + alpha_1*x_t + alpha_2*x_{t+1} + alpha_3*c_t
    """
    required_columns = ['x', 'hatc']
    for col in required_columns:
        if col not in data.columns:
            print(f"缺少必要的列: {col}")
            return None
    
    try:
        # 获取状态变量x和消费c
        x = data['x'].values
        c = data['hatc'].values
        
        # 创建滞后和前向变量
        x_lag = x[:-1]       # x_t
        x_forward = x[1:]    # x_{t+1}
        c_lag = c[:-1]       # c_t
        c_forward = c[1:]    # c_{t+1}
        
        # 创建特征矩阵：截距, x_t, x_{t+1}, c_t
        X = np.column_stack([np.ones(len(x_lag)), x_lag, x_forward, c_lag])
        y = c_forward
        
        # 使用OLS回归
        model = sm.OLS(y, X)
        results = model.fit()
        
        # 提取系数
        alpha_0 = results.params[0]  # 截距
        alpha_1 = results.params[1]  # x_t系数
        alpha_2 = results.params[2]  # x_{t+1}系数
        alpha_3 = results.params[3]  # c_t系数
        
        print(f"\n估计的消费函数alpha参数:")
        print(f"alpha_0 = {alpha_0:.4f}")
        print(f"alpha_1 = {alpha_1:.4f}")
        print(f"alpha_2 = {alpha_2:.4f}")
        print(f"alpha_3 = {alpha_3:.4f}")
        print(f"R-squared = {results.rsquared:.4f}")
        
        return [alpha_0, alpha_1, alpha_2, alpha_3]
    except Exception as e:
        print(f"估计消费函数alpha参数失败: {e}")
        return None

def estimate_beta_parameters(data):
    """估计beta参数，用于资本积累方程
    k_{t+1} = beta_0 + beta_1*k_t + beta_2*c_t
    """
    if 'lnk' not in data.columns or 'hatc' not in data.columns:
        print("缺少必要的列: lnk 或 hatc")
        return None, None, None
    
    try:
        # 提取资本和消费数据
        k = data['lnk'].values
        x = data['x'].values
        
        # 创建滞后变量
        k_lag = k[:-1]       # k_t
        k_forward = k[1:]    # k_{t+1}
        
        x_lag = x[:-1]       # x_t
        x_forward = x[1:]    # x_{t+1}
        
        # 创建设计矩阵: [常数, k_t, c_t]
        X = np.column_stack([np.ones(len(k_lag)), x_lag, x_forward])
        y = k_forward - k_lag
        
        # 使用OLS回归
        model = sm.OLS(y, X)
        results = model.fit()
        
        # 提取系数
        beta_0 = results.params[0]  # 常数项
        beta_1 = results.params[1]  # k_t系数
        beta_2 = results.params[2]  # c_t系数
        
        print(f"\n估计的beta参数:")
        print(f"beta_0 = {beta_0:.4f}")
        print(f"beta_1 = {beta_1:.4f}")
        print(f"beta_2 = {beta_2:.4f}")
        
        return beta_0, beta_1, beta_2
    except Exception as e:
        print(f"估计beta参数失败: {e}")
        return None, None, None

def setup_stable_grids(data):
    """创建稳定的x和c网格"""
    
    try:
        # 提取x数据作为状态变量
        x = data['x'].values
        
        # 计算状态变量的范围
        x_min = np.min(x)
        x_max = np.max(x)
        x_mean = np.mean(x)
        x_std = np.std(x)
        
        # 扩大范围以确保稳定性
        x_min = min(x_min, x_mean - 3 * x_std)
        x_max = max(x_max, x_mean + 3 * x_std)
        
        # 创建网格
        nx = 100  # 网格点数
        x_grid = np.linspace(x_min, x_max, nx)
        
        # 创建消费网格 (如果数据中有消费)
        if 'hatc' in data.columns:
            c = data['hatc'].values
            c_min = np.min(c)
            c_max = np.max(c)
            c_mean = np.mean(c)
            c_std = np.std(c)
            
            # 扩大范围
            c_min = min(c_min, c_mean - 3 * c_std)
            c_max = max(c_max, c_mean + 3 * c_std)
            
            nc = 100  # 消费网格点数
            c_grid = np.linspace(c_min, c_max, nc)
        else:
            c_grid = None
        
        print(f"\n创建稳定网格:")
        print(f"x网格范围: [{x_min:.4f}, {x_max:.4f}], 点数: {nx}")
        if c_grid is not None:
            print(f"c网格范围: [{c_min:.4f}, {c_max:.4f}], 点数: {nc}")
        
        return x_grid, c_grid
    except Exception as e:
        print(f"设置稳定网格失败: {e}")
        return None, None

def main():
    # 创建参数解析器
    parser = argparse.ArgumentParser(description='市场数据处理')
    parser.add_argument('--data_file', type=str, default='SDF_eigen_pnas/initial_market_data.csv', help='市场数据CSV文件路径')
    args = parser.parse_args()
    
    # 加载数据
    data = load_market_data(args.data_file)
    if data is None:
        return
    data = data.loc[(data['x'] > -5.0) & (data['x'] < 2.0) & (data['hatc'] > -7.0) & (data['hatc'] < -6.0)] #这个筛选数据是控制后续计算和参数的关键所在
    # 估计参数
    rho_x, x_bar, sigma_x = estimate_alpha_parameters(data)
    beta_0, beta_1, beta_2 = estimate_beta_parameters(data)
    alpha_params = estimate_consumption_alpha_parameters(data)
  
    x_grid, c_grid = setup_stable_grids(data)
    
    # 输出参数汇总
    print("\n参数汇总:")
    print(f"状态变量AR(1)过程:")
    print(f"  rho_x = {rho_x}")
    print(f"  x_bar = {x_bar}")
    print(f"  sigma_x = {sigma_x}")
    
    print(f"资本积累方程:")
    print(f"  beta_0 = {beta_0}")
    print(f"  beta_1 = {beta_1}")
    print(f"  beta_2 = {beta_2}")
    
    if alpha_params:
        print(f"消费函数参数:")
        print(f"  alpha_0 = {alpha_params[0]}")
        print(f"  alpha_1 = {alpha_params[1]}")
        print(f"  alpha_2 = {alpha_params[2]}")
        print(f"  alpha_3 = {alpha_params[3]}")
    
    print("\n格点信息:")
    print(f"x格点: {len(x_grid)}个点, 范围[{x_grid[0]:.4f}, {x_grid[-1]:.4f}]")
    if c_grid is not None:
        print(f"c格点: {len(c_grid)}个点, 范围[{c_grid[0]:.4f}, {c_grid[-1]:.4f}]")

if __name__ == "__main__":
    main() 