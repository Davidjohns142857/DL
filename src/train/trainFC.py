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


def train_fc_once(run_id, market_data_record, model_fc, num_epochs=10000, lr=0.01):
    """单轮训练：生成模拟数据 + 拟合 (hatc, lnk)"""
    
    inputs_fc = torch.tensor(market_data_record[['x', 'x_1', 'Hatc_1', 'LnK_1']].values, device=device, dtype=torch.float32)
    real_fc = torch.tensor(market_data_record[['Hatc', 'LnK']].values, device=device, dtype=torch.float32)

    # 优化器和损失函数
    optimizer = optim.Adam(model_fc.parameters(), lr=lr)
    criterion = nn.MSELoss()
    # criterion = CustomMSELoss()

    for epoch in range(num_epochs):
        optimizer.zero_grad()
        cf_pred, kf_pred = model_fc(inputs_fc)
        loss_cf = criterion(cf_pred, real_fc[:, 0])
        loss_kf = criterion(kf_pred, real_fc[:, 1])
        loss = loss_cf + loss_kf
        loss.backward()
        optimizer.step()
        

        if epoch % 1000 == 0:
            print(f"[Run {run_id}] Epoch {epoch}, Loss: {loss.item():.4f}")

    return loss_cf.item(), loss_kf.item()

def fc_predict(market_data_record, model_fc):
    """单轮训练：生成模拟数据 + 拟合 (hatc, lnk)"""

    inputs_fc = torch.tensor(market_data_record[['x', 'x_1', 'Hatc_1', 'LnK_1']].values, device=device, dtype=torch.float32)
    real_fc = torch.tensor(market_data_record[['Hatc', 'LnK']].values, device=device, dtype=torch.float32)
    
     # 推理阶段
    model_fc.eval()
    with torch.no_grad():
        cf_pred, kf_pred = model_fc(inputs_fc)
        cf_pred_np = cf_pred.cpu().numpy()
        kf_pred_np = kf_pred.cpu().numpy()

    pred_df = market_data_record.copy()
    pred_df['Hatcf'] = cf_pred_np
    pred_df['LnKF'] = kf_pred_np

    return pred_df


def plot_params(a_param_list, b_param_list,loss_list, path):
    os.makedirs(path, exist_ok = True)
    param_name = ['cst', r'$x_t$', r'$x_{t-1}$', r'$\hat{c}_{t-1}$', r'$\ln k_{t-1}$']
    a_param_array = np.array(a_param_list)
    b_param_array = np.array(b_param_list)

    # === 转换 loss list 为 array ===
    loss_array = np.array(loss_list)  # shape: [runs, 2]
    loss_cf_array = loss_array[:, 0]
    loss_kf_array = loss_array[:, 1]

    # === 创建子图：3 个横向排列 ===
    fig, axs = plt.subplots(2, 2, figsize=(20, 15), dpi = 100)
    formatter = FuncFormatter(lambda x, _: f'{x:.4g}')  # 4 位有效数字格式器

    # === 第 1 图：a_param（lnk）参数变化 ===
    if len(a_param_array.shape) == 3:
        a_param_array = np.mean(a_param_array, axis=1)  # shape 会是 (10, 1, 3)
        b_param_array = np.mean(b_param_array, axis=1)  # shape 会是 (10, 1, 4)

    for i in range(a_param_array.shape[1]):
        axs[0,0].plot(a_param_array[:, i], label=fr"{param_name[i]}")
    axs[0,0].set_title(r"Evolution of $\ln k$ Parameters")
    axs[0,0].set_xlabel("Iterations")
    axs[0,0].set_ylabel("Parameter Value")
    axs[0,0].legend(loc="upper right")
    axs[0,0].grid(True)


    # === 第 2 图：b_param（hat c）参数变化 ===
    
    for i in range(b_param_array.shape[1]):
        axs[0,1].plot(b_param_array[:, i], label=fr"{param_name[i]}")
    axs[0,1].set_title(r"Evolution of $\hat{c}$ Parameters")
    axs[0,1].set_xlabel("Iterations")
    axs[0,1].set_ylabel("Parameter Value")
    axs[0,1].legend(loc="upper right")
    axs[0,1].grid(True)


    # === 第 3 图：Loss 变化 ===
    axs[1,0].plot(np.log(loss_cf_array), label=r"$\mathcal{L}_{\hat{c}}$", color='tab:blue')
    axs[1,0].set_title("Loss Curve")
    axs[1,0].set_xlabel("Iterations")
    axs[1,0].set_ylabel("MSE Loss")
    axs[1,0].legend(loc="upper right")
    axs[1,0].grid(True)
    axs[1,0].yaxis.set_major_formatter(formatter)
    
     # === 第 4 图：Loss 变化 ===
    axs[1,1].plot(np.log(loss_kf_array), label=r"$\mathcal{L}_{\ln k}$", color='tab:orange')
    axs[1,1].set_title("Loss Curve")
    axs[1,1].set_xlabel("Iterations")
    axs[1,1].set_ylabel("MSE Loss")
    axs[1,1].legend(loc="upper right")
    axs[1,1].grid(True)
    axs[1,1].yaxis.set_major_formatter(formatter)


    # === 保存图像 ===
    os.makedirs(path, exist_ok = True)
    plt.tight_layout()
    plt.savefig(f'{path}/params_evolution_FC.png')
    plt.close()


def train_fc1(model_fc, model_shared, model_com, model_sdf, today, path, num_runs=20, num_epochs=10000, lr=0.01, market_data = None, pretrain = False):
    """主入口"""

    loss_list = []
    

    for i in range(num_runs):
        path_1 = path+f'/FC_{i}'
        if market_data is None:
            market_data, company_data, *_ = run_simulation(
        device, model_shared, model_com, model_fc, model_sdf, today, epoch_out=0, T=64,
    path = path_1)
        else :
            company_data = None
            
        if pretrain is False:
            plot_time_series(market_data, None, path_1 + "/time_series/")
            
        losscf, losskf = train_fc_once(
            i,market_data, model_fc,
            num_epochs=num_epochs, lr=lr
        )

        loss_list.append([losscf, losskf])
        print(f"Run {i} done. Final loss cf: {losscf:.4f}, Final loss kf: {losskf:.4f}")
        
    if pretrain is False:
        plot_time_series(market_data, company_data, path_1 + "/time_series/", model_sdf, predict = False)
    else :

        model_tag = "FC"
        save_model(model_fc, f"{path}/{model_tag}", model_tag, 'Pretrained')
    market_data = fc_predict(market_data, model_fc)
    return market_data, company_data


# if __name__ == "__main__":
#     # main()