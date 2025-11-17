import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
import torch
from scipy.stats import gamma
import numpy as np
from configs.const import Config
import torch
cst = Config()
'''
companies states:
    b : 5, 
    z : 0, 
    eta : 1, 
    i : 2, 
    x : 6, 
    hatcf : 11, 
    lnkf : 12,
    ip : 3
    
z : 0, 
eta : 1, 
i : 2, 
ip : 3, 
K : 4, 
b : 5, 
x : 6, 
x_1 : 7, 
hatc_1 : 8, 
lnk_1 : 9, 

New part : entry_mark 10,
    
    
hatcf : 11, 
lnkf : 12, 
Q : 13, 
P0 : 14, 
PI : 15, 
bp0 : 16, 
bpI : 17, 
bar_i : 18, 

bar_z : 19, 
Phat : 20, 
P : 21, 
pi : 22, 
bp : 23, 
Q_prime : 24, 
cashflow : 25,
Y : 26,
PHI : 27,
I : 28，
bar_i_value, 29
bar_z_value, 30

'''

import numpy as np


def generate_scaled_gamma_scalar(shape=2.0, scale=1.0, quantile=0.999, seed=None, device=None, return_moments=False):
    if seed is not None:
        np.random.seed(seed)

    b = np.random.gamma(shape, scale)
    b_max = gamma.ppf(quantile, a=shape, scale=scale)
    b_scaled = b / (b_max + 1e-8)
    
    b_tensor = torch.tensor([b_scaled], dtype=torch.float32)
    if device:
        b_tensor = b_tensor.to(device)

    if return_moments:
        return b_tensor, b_scaled, b_scaled**2  # 一阶矩, 二阶矩
    return b_tensor
# 示例用法：



class Initialization:
    def __init__(self, K, z=None, i = None):
        # 在类的初始化中设置每个变量的初始值
        self.cst = Config()

        self.device = K.device

        self.i_threshold = self.cst.i_threshold
        
        self.K = K.to(self.device)
        self.z = z
        self.i = i
        self.ip = None

        self.result = torch.zeros(len(self.cst.ColumnsCom), device=self.device)


 
        
                

    # 每个初始化函数
    def init_z(self):
        # 例如 z 的初始值是一个随机数
        return torch.rand(1, device=self.device)


    def init_i(self):

        # 假设 i 是一个从 0 到 10 的随机浮点数
        return torch.rand(1, device=self.device) * self.i_threshold

    def init_ip(self):
        # 假设 ip 的初始值也是从 0 到 self.i_threshold 的随机浮点数
        return torch.rand(1, device=self.device) * self.i_threshold

    # 返回所有初始化的张量
    def get_initialization_tensor(self):


      # 将所有变量组合为一个 [14] 大小的张量
      # z, eta, i, ip, k, b, x, x_1, c_1, k_1, cf, kf, Q, P0, PI, bp0, bpI, bar_i, PI2, bar_z, Phat, P, pi, b, Q_prime, cashflow
      # , self.bp, self.bar_z, self.bar_i, self.Q, self.Qp, self.pi, self.cfQ, self.cfP

      if self.z is None:
        self.z = self.init_z()
      else :
        self.z = self.z.to(self.device)

      if self.i is None:
          self.i = self.init_i()
      else :
           self.i = self.i.to(self.device)
      
      self.ip = self.init_ip()


      self.result[self.cst.ColumnsCom.z.value] = self.z
      self.result[self.cst.ColumnsCom.i.value] = self.i
      self.result[self.cst.ColumnsCom.i_PRIME.value] = self.ip
      self.result[self.cst.ColumnsCom.K.value] = self.K
      self.result[self.cst.ColumnsCom.ENTRY_MARK.value] = torch.tensor([1], device=self.device)
      

      self.result[self.cst.ColumnsCom.b.value] = generate_scaled_gamma_scalar(shape=self.cst.GAMMA_Shape, scale=self.cst.GAMMA_Scale)

      return self.result
  
# simulation_init.py

# --------------------- 测试代码 ---------------------
if __name__ == "__main__":
    K = 100
    # 使用示例
    init = Initialization(K)
    init_tensor = init.get_initialization_tensor()
