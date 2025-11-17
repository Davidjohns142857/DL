#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Train FC_network with simulated macro & firm data.
"""

import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
from src.log.resultvisual import plot_time_series
from src.loss.FCLoss import CustomMSELoss, MSELoss
from src.data.market import Market
from src.data.datagenerator import run_simulation
from configs.const import Config
from matplotlib.ticker import FuncFormatter
from src.models.utils import save_model
# === 全局配置 ===
cst = Config()
device = cst.DEVICE

class SMAPELoss(nn.Module):
    """
    Symmetric Mean Absolute Percentage Error
        SMAPE = 2 * |y_pred - y_true| / (|y_pred| + |y_true|)  (按元素)
                 取所有元素的平均
    """
    def __init__(self, eps: float = 1e-6, reduction: str = "mean"):
        """
        eps        : 避免分母为 0
        reduction  : "mean" | "sum" | "none"
        """
        super().__init__()
        self.eps = eps
        self.reduction = reduction

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        diff = torch.abs(pred - target)
        denom = torch.abs(pred) + torch.abs(target) + self.eps
        smape = 2.0 * diff / denom

        if self.reduction == "mean":
            return smape.mean()
        elif self.reduction == "sum":
            return smape.sum()
        else:               # "none"
            return smape

def train_fc_once(run_id, market_data_record, model_fc, num_epochs=100, lr=0.01):
    """单轮训练：生成模拟数据 + 拟合 (hatc, lnk)"""
    
    quantiles = np.linspace(0, 1, 100) 
    b_list = [f"b_q{int(q*100):02d}" for q in quantiles]
    z_list = [f"z_q{int(q*100):02d}" for q in quantiles]
    fc2_list = b_list + z_list + ['x', 'Hatcf', 'LnKF']

    # 统一选择所有需要的列，去除 NaN
    required_cols = fc2_list + ['Hatc', 'LnK']
    market_data_clean = market_data_record[required_cols].dropna()

    # 转换为 Tensor
    inputs_fc = torch.tensor(market_data_clean[fc2_list].values, device=device, dtype=torch.float32)
    real_fc = torch.tensor(market_data_clean[['Hatc', 'LnK']].values, device=device, dtype=torch.float32)


    # 优化器和损失函数
    optimizer = optim.Adam(model_fc.parameters(), lr=lr)
    criterion = SMAPELoss()
    # criterion = CustomMSELoss()

    for epoch in range(num_epochs):
        optimizer.zero_grad()
        cf_pred, kf_pred = model_fc(inputs_fc)
        loss_cf = criterion(cf_pred, real_fc[:, 0])
        loss_kf = criterion(kf_pred, real_fc[:, 1])
        loss = loss_cf + loss_kf
        loss.backward()
        optimizer.step()
        

        # if epoch % 1000 == 0:
        #     print(f"[Run {run_id}] Epoch {epoch}, Loss: {loss.item():.4f}")

    return loss_cf.item(), loss_kf.item()

def fc_predict(market_data_record, model_fc):
    """单轮训练：生成模拟数据 + 拟合 (hatc, lnk)"""
    quantiles = np.linspace(0, 1, 100) 
    b_list = [f"b_q{int(q*100):02d}" for q in quantiles]
    z_list = [f"z_q{int(q*100):02d}" for q in quantiles]
    fc2_list = b_list + z_list + ['x']

    inputs_fc = torch.tensor(market_data_record[fc2_list].values, device=device, dtype=torch.float32)

     # 推理阶段
    model_fc.eval()
    with torch.no_grad():
        cf_pred, kf_pred = model_fc(inputs_fc)
        cf_pred_np = cf_pred.cpu().numpy()
        kf_pred_np = kf_pred.cpu().numpy()

    pred_df = market_data_record.copy()
    pred_df['Hatc_cal'] = cf_pred_np
    pred_df['LnK_cal'] = kf_pred_np

    return pred_df


def plot_params(loss_list, path):
    os.makedirs(path, exist_ok=True)

    # 转换为 NumPy 数组
    loss_array = np.array(loss_list)  # shape: [n_iter, 2]
    loss_cf_array = loss_array[:, 0]
    loss_kf_array = loss_array[:, 1]

    # 创建子图（1行2列）
    fig, axs = plt.subplots(1, 2, figsize=(20, 6), dpi=100)
    formatter = FuncFormatter(lambda x, _: f'{x:.4g}')  # 4位有效数字

    # 第1图：$\hat{c}$ Loss
    axs[0].plot(np.log(loss_cf_array + 1e-8), label=r"$\mathcal{L}_{\hat{c}}$", color='tab:blue')
    axs[0].set_title("Loss Curve of $\hat{c}$")
    axs[0].set_xlabel("Iterations")
    axs[0].set_ylabel("Log MSE Loss")
    axs[0].legend(loc="upper right")
    axs[0].grid(True)
    axs[0].yaxis.set_major_formatter(formatter)

    # 第2图：$\ln k$ Loss
    axs[1].plot(np.log(loss_kf_array + 1e-8), label=r"$\mathcal{L}_{\ln k}$", color='tab:orange')
    axs[1].set_title("Loss Curve of $\ln k$")
    axs[1].set_xlabel("Iterations")
    axs[1].set_ylabel("Log MSE Loss")
    axs[1].legend(loc="upper right")
    axs[1].grid(True)
    axs[1].yaxis.set_major_formatter(formatter)

    # 保存图像
    plt.tight_layout()
    plt.savefig(f'{path}/params_evolution_FC.png')
    plt.close()


def train_fc2(model_fc,  path, num_runs=300, num_epochs=1, lr=0.01, market_data = None):
    """主入口"""

    loss_list = []
    

    for i in range(num_runs):

        losscf, losskf = train_fc_once(
            i,market_data, model_fc,
            num_epochs=num_epochs, lr=lr
        )

        loss_list.append([losscf, losskf])
        if i % 10 == 0:
            print(f"Run {i} done. Final loss c cal: {losscf:.4f}, Final loss k cal: {losskf:.4f}")
        
        model_tag = "FC2"
        if i %2 == 0:
            save_model(model_fc, f"{path}/{model_tag}", model_tag, f'{i}')
    market_data = fc_predict(market_data, model_fc)
    return market_data


# if __name__ == "__main__":
#     # main()