#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Oct 21 20:56:08 2024

@author: ballinliu
"""

#This is the sdf loss
import torch
import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
# import network_v1
# import network_v1 as network
# import importlib
# importlib.reload(network_v1)
import numpy as np
from configs.const import Config
import torch.nn.functional as F
from src.common.utils import get_rows

cst = Config()
def huber(x, delta=1.0):
    ax = x.abs()
    return torch.where(ax <= delta, 0.5*x*x, delta*(ax - 0.5*delta))
def softplus_gate(x, delta):
    """
    x: Tensor
    delta: float, 平滑度参数
    """
    z = x / delta
    softplus_pos = F.softplus(z)
    softplus_neg = F.softplus(-z)
    gate = softplus_pos / (softplus_pos + softplus_neg)
    return gate
def moment_penalty(M, 
                   mu_lo, mu_hi, var_hi, 
                   delta=1e-3, eps=1e-6):
    """
    M:       tensor, shape [batch]
    mu_lo:   float, 下界
    mu_hi:   float, 上界
    var_hi:  float, 方差上界
    delta:   smoothing parameter for step
    eps:     numerical stabilizer for log
    returns: (L1, L2)  两项 penalty
    """
    # 1) 对数，均值与方差
    L = M 
    mu    = L.mean()             # E[L]
    
    var   = (L*L).mean() - mu*mu       # E[L^2]-mu^2

    # 2) 平滑阶跃
    step = lambda x: softplus_gate(x, delta)

    # 3) 一阶矩 penalty
    L_low  = step(mu_lo - torch.log(L.mean() + eps)) * 100 * (torch.log(L.mean() + eps) - mu_lo)**2
    L_high = step(torch.log(L.mean() + eps)   - mu_hi) * 100 * (torch.log(L.mean() + eps)   - mu_hi)**2
    L1 = L_low + L_high

    # 4) 二阶矩 penalty 
    L2 = step(torch.log(var + eps) - var_hi) * 100 * (torch.log(var + eps) - var_hi)**2

    return L1, L2

def SDFloss(outputs, c = None, k = None):
    # loss function for bond price and bond price sensitivity, 
    # see eq. (18)-(19) in note
    # Perform any necessary computations using the inputs, outputs, and neural networks
    # Here's a simple example:
    #loss = torch.mean(torch.abs(network1(inputs) - network2(outputs)))gic
        # loss = torch.mean(torch.abs(predictions - targets)) * self.param1 + self.param2
        #odd_indices = torch.arange(0, self.batch_size, 2)
        #even_indices = torch.arange(1, self.batch_size, 2)
        #Get the odd and even rows of the input
        #inputs_odd = inputs[odd_indices,]
        #inputs_even = inputs[even_indices,]
        #outputs_odd = outputs[odd_indices,]
        #outputs_even = outputs[even_indices,]
        #input_sample_size = inputs_odd.shape[1]
        #output_sample_size = outputs_odd.shape[1]

    ## inputs (ln K, ln(C/k),x), output is w(S), see eq. (17) in note
    #inputs, outputs, gamma, kappa, sigma = inputs_sdf, out_put_sdf, gamma, kappa, sigma
    gamma, kappa, sigma = cst.GAMMA, cst.KAPPA, cst.SIGMA
    
    w, M1, M2, kf, cf = outputs

    # x_index = columns_M.index('x')
    k1, k2, k3 = kf
    c1, c2, c3 = cf
    #w,_,_ = out1 #w(S)
    w_1, w_2, w_3 = w
    

    



    tmp = cst.BETA ** kappa
    exp_term1 = torch.exp((k2 - k1) * (1 - gamma) - kappa / sigma * (c2 - c1)) * tmp
    exp_term2 = torch.exp((k3 - k1) * (1 - gamma) - kappa / sigma * (c3 - c1)) * tmp
 

    base2 = w_2
    base3 = w_3
    # B, G, K, S = cst.BETA, cst.GAMMA, cst.KAPPA, cst.SIGMA

    # tmp = B ** K
    # # 计算 loss 和 loss2，使用 torch.pow 确保梯度正确传播
    # e1  = torch.exp((k2 - k1) * (1 - G) - K/S * (c2 - c1)) * tmp
    # e2  = torch.exp((k3 - k1) * (1 - G) - K/S * (c3 - c1)) * tmp

    # t1  = (w1 - torch.exp(c1)).clamp_min(1e-8)
    # r1  = e1 * (w2.clamp_min(1e-8) ** K) - (t1 ** K)
    # r2  = e2 * (w3.clamp_min(1e-8) ** K) - (t1 ** K)

    # L_euler = huber(r1, 1.0).mean() + huber(r2, 1.0).mean()


    loss = exp_term1 * torch.pow(base2, kappa) -  torch.pow((w_1 - torch.exp(c1)), kappa) 
    loss2 = exp_term2 * torch.pow(base3, kappa)- torch.pow((w_1 - torch.exp(c1)), kappa)

    # print("SDF Check exp term K :", torch.mean(torch.exp((inputs_2[:, k_index] - inputs_1[:, k_index]) * (1 - gamma))))
    # print("SDF Check exp term C :", torch.mean(torch.exp(- kappa / sigma * (inputs_2[:, c_index] - inputs_1[:, c_index]))))
    # print("SDF Check  term C :", torch.mean((- kappa / sigma * (inputs_2[:, c_index] - inputs_1[:, c_index]))))
    # diff = inputs_2[:, c_index] - inputs_1[:, c_index]

    # print("max:", diff.max().item())
    # print("min:", diff.min().item())
    # print("median:", diff.median().item())
    
    # print("SDF Check temp :", tmp)
    # print("SDF Check base term:", torch.mean(base3))

    # 给出你想要的界限，例如：
    mu_lo1, mu_hi1, var_hi1 = -0.025, 0, 0.25
    mu_lo2, mu_hi2, var_hi2 = -0.025, 0, 0.25

    # 计算两个 penalty
    L1_1, L2_1 = moment_penalty(M1, mu_lo1, mu_hi1, var_hi1)
    L1_2, L2_2 = moment_penalty(M2, mu_lo2, mu_hi2, var_hi2)
    raw_loss = loss * loss2
    # log 平滑避免极大值饱和，同时在0附近有梯度
    final_loss = torch.mean(torch.log1p(raw_loss.abs())) + L1_1 + L2_1 + L1_2 + L2_2


    return final_loss