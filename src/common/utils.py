import torch
import sys
import os
import torch.nn as nn
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
from configs.const import Config
import numpy as np
class StepFunction(nn.Module):
    def __init__(self):
        super(StepFunction, self).__init__()
        self.relu = nn.ReLU() 

    def forward(self, x):
        return 2 * torch.sigmoid(self.relu(10000 * x)) - 1
    
    
step = StepFunction()  
cst = Config()
def Cal_Phats(batch_inputs, combined_model, simulated_i = cst.simulated_i):
    
    batch_inputs = batch_inputs
    
    P0_vals = []
    PI_vals = []
    batch_size = batch_inputs.size(0)
    
    for i in simulated_i:
        # 替换 i 值
        i_expanded = i.expand(batch_size, 1)  # 确保维度匹配
        modified_inputs = torch.cat((batch_inputs[:, :3], i_expanded, batch_inputs[:, 4:]), dim=1)  # 替换 i 列
    
        # 计算 P0 和 PI
        P0, PI, _ = combined_model(modified_inputs)
    
        # 收集 P0 和 PI 的值
        P0_vals.append(P0)
        PI_vals.append(PI)
    
    # 将列表转换为张量
    P0_vals = torch.stack(P0_vals, dim=0)  # 模拟的 i 维度在第 0 维
    PI_vals = torch.stack(PI_vals, dim=0)
    
    # 取最大值并计算积分
    max_vals = torch.max(P0_vals, PI_vals)  # 取 P0 和 PI 的最大值
    integral = torch.mean(max_vals, dim=0)  # 对模拟 i 的结果取平均
    
    # 确保结果非负
    P = torch.max(torch.zeros_like(integral), integral)
    bar_z =  step(torch.relu(- integral)) # indicator function for investment decision 

    # print(P)
    return bar_z, integral, P    


def indicator(x):
    """
    Projecting a number to (-1, 1).
    
    Args:
        x (tensor): The number.
    
    Returns:
        tensor: 0 if x < 0 else 1.
    
    Example:
        >>> indicator(tensor([-1, 0, -4, 1, 3]))
        tensor([0, 0, 0, 1, 1])
    """
    return 2 * torch.sigmoid(10000 * torch.relu(x)) - 1 


def get_rows(inputs):
    # 获取 inputs 的行数
    num_rows = inputs.shape[0]
    
    # rows1: 选择 0, 3, 6, ... 行
    rows1 = list(range(0, num_rows, 3))
    
    # rows2: 选择 1, 4, 7, ... 行
    rows2 = list(range(1, num_rows, 3))
    
    # rows3: 选择 2, 5, 8, ... 行
    rows3 = list(range(2, num_rows, 3))
    
    #print(f"len(rows1): {len(rows1)}, len(rows2): {len(rows2)}, len(rows3): {len(rows3)}")
    
    # 这里可以有一个合理的断言检查，确认 rows1, rows2, rows3 的长度是否合理
    assert len(rows1) == len(rows2) == len(rows3) or abs(len(rows1) - len(rows2)) <= 1
    
    return rows1, rows2, rows3

def update_frobenius_param_dict_from_fcmodel(fc1_model, df, x_col='x', c_col='Hatcf', margin=0.1):
    # 更新资本积累参数
    # 更新消费增长参数
    base_params = cst.Frobenius_params
    """
    从 FC1_network 提取 alpha_coeff 和 eta_coeff，并更新 base_params 字典。

    - alpha_coeff 来自 b_coeffs 或 b_const
    - eta_coeff 来自 a_coeffs 或 a_const

    参数:
        fc1_model: FC1_network 实例
        base_params: dict，原始参数字典（不会原地修改）

    返回:
        updated_params: dict，更新后的参数
    """
    updated_params = base_params.copy()

    # alpha_coeff ← b_coeffs or b_const
    if fc1_model.use_const_b:
        b = fc1_model.b_const.cpu().numpy()
    else:
        b = fc1_model.b_coeffs.detach().cpu().numpy()
    updated_params['alpha_coeff'] = b.tolist()

    # eta_coeff ← a_coeffs or a_const
    if fc1_model.use_const_a:
        a = fc1_model.a_const.cpu().numpy().reshape(-1)
    else:
        a = fc1_model.a_coeffs.detach().cpu().numpy().reshape(-1)
    updated_params['eta_coeff'] = a.tolist()
    
    x_vals = df[x_col].values
    c_vals = df[c_col].values

    x_min, x_max = x_vals.min(), x_vals.max()
    c_min, c_max = c_vals.min(), c_vals.max()

    # 加 margin 缓冲
    x_range = x_max - x_min
    c_range = c_max - c_min

    updated_params['x_min'] = x_min - margin * x_range
    updated_params['x_max'] = x_max + margin * x_range
    updated_params['c_min'] = c_min - margin * c_range
    updated_params['c_max'] = c_max + margin * c_range
   

    return updated_params
    


def update_param_dict_from_fcmodel(model, x, c):
    # 更新资本积累参数
    param_dict = cst.sdf_cal_params
    param_dict['eta0'] = model.b_params[0].item()
    param_dict['eta1'] = model.b_params[1].item()
    param_dict['eta2'] = model.b_params[2].item()
    param_dict['eta3'] = model.b_params[3].item()
    param_dict['mu_k'] = model.mu_k.item()
    param_dict['sigma_k'] = torch.exp(model.log_sigma_k).item()

    # 更新消费增长参数
    param_dict['alpha0'] = model.a_params[0].item()
    param_dict['alpha1'] = model.a_params[1].item()
    param_dict['alpha2'] = model.a_params[2].item()
    param_dict['alpha3'] = model.a_params[3].item()
    param_dict['mu_c'] = model.mu_c.item()
    param_dict['sigma_c'] = torch.exp(model.log_sigma_c).item()
    
    # param_dict['x_min'] = x.min()
    # param_dict['x_max'] = x.max()
    # param_dict['c_min'] = c.min()
    # param_dict['c_max'] = c.max()
    
    return param_dict

def transforme_bp(x):
    coeff = 2 / np.pi 
    return coeff * np.arctan(np.abs(x))

class Standardize(nn.Module):
    def __init__(self, feature_dim):
        super().__init__()
        # 初始化 mean=0, std=1
        self.register_buffer('mean', torch.zeros(feature_dim).to(cst.DEVICE))
        self.register_buffer('std', torch.ones(feature_dim).to(cst.DEVICE))

    def forward(self, x):
        return (x - self.mean) / self.std

    @torch.no_grad()
    def update_params(self, mean, std):
        std = torch.tensor(std, dtype=torch.float32, device=cst.DEVICE)
        std[std == 0] = 1.0  # 避免除零
        self.mean.copy_(torch.tensor(mean, dtype=torch.float32, device=cst.DEVICE))
        self.std.copy_(std)