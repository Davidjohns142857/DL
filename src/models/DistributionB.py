#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sat Jun  7 16:37:46 2025

@author: ballinliu
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
from configs.const import Config
cst = Config()
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal
import numpy as np
import matplotlib.pyplot as plt

class AffineCoupling(nn.Module):
    def __init__(self, context_dim, hidden_dim=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(context_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 2)
        )

    def forward(self, x, c):
        st = self.net(c)              # (batch, 2)
        s, t = st[:, :1], st[:, 1:]   # each (batch,1)
        s = torch.tanh(s)             # limit scale
        y = x * torch.exp(s) + t
        log_det = s.squeeze(-1)       # ∂y/∂x = exp(s)
        return y, log_det

    def inverse(self, y, c):
        st = self.net(c)
        s, t = st[:, :1], st[:, 1:]
        s = torch.tanh(s)
        x = (y - t) * torch.exp(-s)
        log_det = -s.squeeze(-1)
        return x, log_det

class NormalizingFlow(nn.Module):
    def __init__(self, context_dim, n_layers=3, hidden_dim=128):
        super().__init__()
        self.layers = nn.ModuleList([
            AffineCoupling(context_dim, hidden_dim)
            for _ in range(n_layers)
        ])
        self.base_dist = Normal(0.0, 2.0)

    def forward(self, z0, c):
        log_det_sum = 0.0
        z = z0
        for layer in self.layers:
            z, log_det = layer(z, c)
            log_det_sum = log_det_sum + log_det
        return z, log_det_sum

    def inverse(self, zk, c):
        log_det_sum = 0.0
        z = zk
        for layer in reversed(self.layers):
            z, log_det = layer.inverse(z, c)
            log_det_sum = log_det_sum + log_det
        return z, log_det_sum

    def log_prob(self, x, c):
        z0, log_det = self.inverse(x, c)
        base_logp = self.base_dist.log_prob(z0).squeeze(-1)
        return base_logp + log_det

    def sample(self, batch_size, c):
        z0 = self.base_dist.sample((batch_size, 1))
        x, _ = self.forward(z0, c)
        return x

class SigmoidBijector(nn.Module):
    """u <-> y = sigmoid(u) bijector."""
    def forward(self, u):
        y = torch.sigmoid(u)
        # log |dσ/du| = log(σ(u)*(1-σ(u)))
        log_det = (torch.log(y) + torch.log1p(-y)).squeeze(-1)
        return y, log_det

    def inverse(self, y):
        y = y.clamp(1e-6, 1-1e-6)
        u = torch.log(y) - torch.log1p(-y)
        log_det = -(torch.log(y) + torch.log1p(-y)).squeeze(-1)
        return u, log_det

class ConstrainedFlow(nn.Module):
    def __init__(self, context_dim, n_layers=3, hidden_dim=128):
        super().__init__()
        self.flow = NormalizingFlow(context_dim, n_layers, hidden_dim)
        self.bijector = SigmoidBijector()

    def forward(self, z0, c):
        u, log_det_flow = self.flow.forward(z0, c)
        y, log_det_sig = self.bijector.forward(u)
        return y, log_det_flow + log_det_sig

    def inverse(self, y, c):
        u, log_det_sig_inv = self.bijector.inverse(y)
        z0, log_det_flow_inv = self.flow.inverse(u, c)
        return z0, log_det_sig_inv + log_det_flow_inv

    def log_prob(self, y, c):
        z0, log_det = self.inverse(y, c)
        base_logp = self.flow.base_dist.log_prob(z0).squeeze(-1)
        return base_logp + log_det

    def sample(self, batch_size, c):
        z0 = self.flow.base_dist.sample((batch_size, 1))
        y, _ = self.forward(z0, c)
        return y


class FlowSampler(nn.Module):
    def __init__(self, batch_size=100, context_dim=120, hidden_dim=128, n_layers=10, path = None):
        super().__init__()
        self.batch_size = batch_size
        self.context_dim = context_dim
        self.hidden_dim = hidden_dim
        self.n_layers = n_layers
        self.flow = ConstrainedFlow(context_dim=context_dim, n_layers=10, hidden_dim=128)
        self.path = path

        # 随机生成 context
        c = torch.randn(batch_size, context_dim)*3

    def sample_distribution(self, context):
        
        x_samples = self.flow.sample(self.batch_size, context) # Shape [batch_size, 1]


        return x_samples
        
    
def plot_generated_distributions(x_samples, path, num_bins=100, title="Distributions (Histogram View)"):
    # 自动确定分布范围
    os.makedirs(f"{path}/b_distribution/",exist_ok = True)
    samples = x_samples.detach().cpu().numpy().flatten()

    plt.figure(figsize=(10, 5))
    plt.figure()
    plt.hist(samples, bins=num_bins, density=True)
    plt.xlabel('b Value')
    plt.ylabel('Density')
    plt.title(title)
    plt.savefig(f'{path}/b_distribution/b_distributon.png')
    # plt.show()



# 示例运行
if __name__ == "__main__":

    batch_size = 100
    sampler = FlowSampler(batch_size=batch_size)
    context = torch.randn(100, 120)

    with torch.no_grad():
        sample = sampler.sample_distribution(context)

    sample_df = pd.DataFrame(sample.detach().numpy())

    plot_generated_distributions(sample, 'test')