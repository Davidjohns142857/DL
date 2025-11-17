#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Train FC_network with simulated macro & firm data.
"""

import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
import torch
import torch.nn.functional as F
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
import pandas as pd
from scipy.stats import skew, kurtosis
from sklearn.linear_model import RidgeCV
from sklearn.metrics import r2_score
from sklearn.preprocessing import StandardScaler
from src.loss.CustomLoss01_v0 import SDFloss
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import TensorDataset, DataLoader
# === 全局配置 ===
cst = Config()
device = cst.DEVICE
from tqdm import tqdm
import torch.nn.functional as F
from src.loss.min_norm_solvers import MinNormSolver

def preprocess_data(df, device = cst.DEVICE, feature_cols=['x','x_1','Hatcf_1','LnKF_1'], target_col='LnK'):

    # 提取特征和目标值并转换为float32
    X = df[feature_cols].values.astype(np.float32)
    y = df[target_col].values.astype(np.float32)
    
    # 特征标准化 (z-score)
    x_scaler = StandardScaler().fit(X)
    
    # 目标值标准化 (z-score)
    y_scaler = StandardScaler().fit(y.reshape(-1, 1))
    
    # 转换为PyTorch张量并移动到指定设备
    Xt = torch.from_numpy(X).to(device)
    yt = torch.from_numpy(y).to(device)
    
    return Xt, yt, x_scaler, y_scaler

# def train_model(model, Xt, yt, crit, x_scaler, y_scaler, model_name = 'Hatc'):

#     model.update_scaler(x_mean=x_scaler.mean_.astype(np.float32),
#                         x_std =x_scaler.scale_.astype(np.float32),
#                         y_mean=float(y_scaler.mean_[0]),
#                         y_std =float(y_scaler.scale_[0]))

#     # 将真实 y 也映射到标准化空间作损失
#     with torch.no_grad():
#         yz = (yt - model.y_mean) / model.y_std.clamp_min(1e-8)

#     # 1) Adam 预热
#     opt = torch.optim.Adam(model.parameters(), lr=1e-3)
#     for epoch in tqdm(range(2000)):
#         opt.zero_grad()
#         yhat_std = model(Xt)
#         loss = crit(yhat_std, yz)
        
#         loss.backward()
#         if epoch % 100 == 0:
#             print(f"{model_name} [Epoch {epoch}] Loss(std) : {loss.item():.6f}")
#         opt.step()

#     # 2) LBFGS 精修（全量 batch）
#     opt = torch.optim.LBFGS(model.parameters(), lr=0.8, max_iter=10, history_size=100)

#     def closure():
#         opt.zero_grad()
#         yhat_std = model(Xt)
#         loss = crit(yhat_std, yz)
#         loss.backward()
#         return loss

#     for i in range(200):
#         loss_i = opt.step(closure)
        
#         print(f"[{model_name} LBFGS iter {i}] loss(std)={loss_i.item():.6f}")
#         if loss_i.item() < 2e-3:
#             break

#     # 预测并反标准化
#     with torch.no_grad():
#         yhat_std = model(Xt)                                # 标准化空间
#         yhat = model.inverse_transform(yhat_std).squeeze(0) # 回到原尺度

#     return yhat, model

from copy import deepcopy

def train_model(model, Xt, yt, crit, x_scaler, y_scaler, model_name='Hatc',
                adam_lr=1e-3, adam_epochs=2000,
                lbfgs_lr=0.1, lbfgs_max_outer=200,
                lbfgs_max_iter=20, lbfgs_history=50,
                patience=10, grad_clip=10.0):
    """
    - crit: 用于“标准化空间”的损失（你的 yz 与 yhat_std 比较）
    - Xt, yt: 已经是 torch.Tensor（放在同一 device）
    """

    # --- 标准化参数同步 ---
    model.update_scaler(
        x_mean=x_scaler.mean_.astype(np.float32),
        x_std =x_scaler.scale_.astype(np.float32),
        y_mean=float(y_scaler.mean_[0]),
        y_std =float(y_scaler.scale_[0])
    )

    # 将真实 y 也映射到标准化空间作损失
    with torch.no_grad():
        yz = (yt - model.y_mean) / model.y_std.clamp_min(1e-8)

    # 一些健壮性检查（可保留）
    assert torch.isfinite(Xt).all() and torch.isfinite(yz).all(), "Xt/yz 含 NaN/Inf"
    assert Xt.dtype == torch.float32 and yz.dtype == torch.float32, "请使用 float32"

    # ============ 1) Adam 预热 ============
    model.train()
    opt_adam = torch.optim.Adam(model.parameters(), lr=adam_lr)
    for epoch in range(adam_epochs):
        opt_adam.zero_grad(set_to_none=True)
        yhat_std = model(Xt)
        loss = crit(yhat_std, yz)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"[Adam] loss 非有限值：{loss.item()}")

        loss.backward()
        if grad_clip is not None:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
        opt_adam.step()

        if epoch % 100 == 0:
            print(f"{model_name} [Epoch {epoch}] Loss(std): {loss.item():.6f}")

    # 额外的“降速”平滑几步，避免直接切 LBFGS 太猛
    for g in opt_adam.param_groups:
        g['lr'] = adam_lr * 0.1
    for _ in range(50):
        opt_adam.zero_grad(set_to_none=True)
        yhat_std = model(Xt)
        loss = crit(yhat_std, yz)
        loss.backward()
        if grad_clip is not None:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
        opt_adam.step()

    # ============ 2) LBFGS 精修（全量 batch + 确定性 closure） ============
    # 如有 BN/Dropout，可考虑在 LBFGS 阶段：model.eval()（固定 BN 统计与关闭 Dropout）
    # 若你需要训练 BN，可把数据/统计冻结或改用 LayerNorm。
    # 这里默认无 BN/Dropout 或其影响可忽略。
    opt = torch.optim.LBFGS(
        model.parameters(),
        lr=lbfgs_lr,                 # 初始线搜索步长，小得多更稳
        max_iter=lbfgs_max_iter,     # 每次 step 内部迭代次数
        history_size=lbfgs_history,
        line_search_fn='strong_wolfe'  # 更稳的线搜索
    )

    best_state = deepcopy(model.state_dict())
    best_loss = float('inf')
    no_improve = 0

    def closure():
        opt.zero_grad(set_to_none=True)
        yhat_std = model(Xt)
        loss = crit(yhat_std, yz)

        # 数值守护
        if not torch.isfinite(loss):
            # 返回一个“安全”的有限值，避免内部再次炸裂
            loss = torch.tensor(1e6, device=yz.device, dtype=yz.dtype)

        loss.backward()
        if grad_clip is not None:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
        return loss

    for i in range(lbfgs_max_outer):
        # 备份，便于回滚
        snapshot = deepcopy(model.state_dict())

        loss_i = opt.step(closure)  # 注意：LBFGS 会多次调用 closure
        loss_val = float(loss_i.item())

        # 非有限值 → 回滚并降 lr
        any_nonfinite_param = any([not torch.isfinite(p).all() for p in model.parameters()])
        if (not np.isfinite(loss_val)) or any_nonfinite_param:
            model.load_state_dict(snapshot)
            for g in opt.param_groups:
                g['lr'] = max(g['lr'] * 0.5, 1e-4)
            print(f"[{model_name} LBFGS iter {i}] non-finite detected → rollback; new lr={opt.param_groups[0]['lr']:.5f}")
            no_improve += 1
        else:
            print(f"[{model_name} LBFGS iter {i}] loss(std)={loss_val:.6f}")

            # 早停逻辑
            if loss_val + 1e-9 < best_loss:
                best_loss = loss_val
                best_state = deepcopy(model.state_dict())
                no_improve = 0
            else:
                no_improve += 1

        # 达到目标或无改进过久则停止
        if best_loss < 2e-3:
            print(f"[{model_name}] target reached: {best_loss:.6f}")
            break
        if no_improve >= patience:
            # 降 lr 再试一次，并重置 no_improve；如果已经很低就提前停止
            old_lr = opt.param_groups[0]['lr']
            new_lr = max(old_lr * 0.5, 1e-4)
            if new_lr == old_lr:
                print(f"[{model_name}] early stop (no improvement for {patience} iters). Best loss={best_loss:.6f}")
                break
            for g in opt.param_groups:
                g['lr'] = new_lr
            print(f"[{model_name}] no improvement ×{patience} → reduce lr {old_lr:.5f} → {new_lr:.5f}")
            no_improve = 0

    # 回到最优参数
    model.load_state_dict(best_state)

    # ============ 3) 预测并反标准化 ============
    model.eval()
    with torch.no_grad():
        yhat_std = model(Xt)
        yhat = model.inverse_transform(yhat_std).squeeze(0)

    return yhat, model


class R2Loss(nn.Module):
    """
    R² Loss: 1 - R²
    R² = 1 - SSE / SST
    SSE = sum((y - y_hat)^2)
    SST = sum((y - y_mean)^2)
    """
    def __init__(self, eps: float = 1e-8, reduction: str = "mean"):
        super().__init__()
        self.eps = eps
        self.reduction = reduction

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        # 平均值（按 batch 计算）
        target_mean = torch.mean(target, dim=0, keepdim=True)
        
        # SSE: 残差平方和
        sse = torch.sum((target - pred) ** 2, dim=0)
        # SST: 总平方和
        sst = torch.sum((target - target_mean) ** 2, dim=0) + self.eps
        
        # 计算 1-R²
        r2_loss = sse / sst

        # reduction
        if self.reduction == "mean":
            return r2_loss.mean()
        elif self.reduction == "sum":
            return r2_loss.sum()
        else:
            return r2_loss
class SMAPELoss(nn.Module):

    def __init__(self, eps: float = 1e-6, reduction: str = "mean"):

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


def get_data_loader(X, y, batch_size = 64, shuffle = True):

    dataset = TensorDataset(X, y)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)
    return dataloader

def train_fc_once(run_id, df, solver, inputs_sdf, num_epochs=100, lr=0.001, optimizer = None):
    
    Xt_c, yt_c, x_scaler_c, y_scaler_c = preprocess_data(df, target_col='Hatc')
    Xt_k, yt_k, x_scaler_k, y_scaler_k = preprocess_data(df, target_col='LnK')
    
    smape = SMAPELoss()
    r2loss = R2Loss()
    criterion = nn.MSELoss()
    for p in solver.FC1_C.parameters():
        p.requires_grad_(True)
    solver.FC1_C.train()                       # 关闭 dropout / BN 统计
    
    for p in solver.FC1_K.parameters():
        p.requires_grad_(True)
    solver.FC1_K.train()                       # 关闭 dropout / BN 统计
    
    if run_id == 0 :
        hatc_std = solver.FC1_C(Xt_c)                                # 标准化空间
        hatc_pred_last = solver.FC1_C.inverse_transform(hatc_std).squeeze(0) # 回到原尺度

        lnk_std = solver.FC1_K(Xt_k)                                # 标准化空间
        lnk_pred_last = solver.FC1_K.inverse_transform(lnk_std).squeeze(0) # 回到原尺度
        
        metric_hatc = r2loss(hatc_pred_last, yt_c)
        metric_lnk = r2loss(lnk_pred_last, yt_k)
        
    hatc_pred, solver.FC1_C = train_model(solver.FC1_C, Xt_c, yt_c, criterion, x_scaler_c, y_scaler_c, model_name = 'Hatc')
    lnk_pred, solver.FC1_K = train_model(solver.FC1_K, Xt_k, yt_k, criterion, x_scaler_k, y_scaler_k, model_name = 'LnK')
    

    
    # 1) 拆分参数
    fc1_params  = list(solver.FC1_C.parameters()) + list(solver.FC1_K.parameters()) 
    # sdf 只依赖于 solver 的其余参数
    all_params  = list(solver.parameters())
    fc1_ids     = {id(p) for p in fc1_params}
    sdf_params  = [p for p in all_params if id(p) not in fc1_ids]

    # phase3 会更新全网
    phase3_params = all_params


    # 通用 optimizer（这里我们用一个，后面根据分支手动设置 param_requires_grad）
    optimizer = optimizer
    optimizer_SDF = optim.Adam(sdf_params, lr=5e-4, weight_decay = 1e-3)
    optimizer_FC1_C = optim.Adam(solver.FC1_C.parameters(), lr=1e-3, weight_decay = 1e-3)
    optimizer_FC1_K = optim.Adam(solver.FC1_K.parameters(), lr=1e-3, weight_decay = 1e-3)
    r2_hatc, r2_lnk = None, None
    sdf_named_params = [(name, p) for name, p in solver.named_parameters()
                    if id(p) in {id(sp) for sp in sdf_params}]

    prev = {name: p.data.clone() for name, p in sdf_named_params if p.requires_grad}

    # Train SDF Part
    for p in solver.FC1_C.parameters():
        p.requires_grad_(False)
    solver.FC1_C.eval()                       # 关闭 dropout / BN 统计
    
    for p in solver.FC1_K.parameters():
        p.requires_grad_(False)
    solver.FC1_K.eval()                       # 关闭 dropout / BN 统计
    
    # group_size = 3
    # num_units = len(inputs_sdf) // group_size
    # feature_dim = inputs_sdf.shape[1]

    # data_tensor = inputs_sdf.view(num_units, group_size, feature_dim)  # (num_units, 3, feature_dim)
    # dataset = TensorDataset(data_tensor)
    # dataloader_sdf = DataLoader(dataset, batch_size= min(512, inputs_sdf.shape[0]), shuffle=True)
    
    # for epoch in range(num_epochs + 50):
    #     for (batch_X,) in dataloader_sdf:
    #         batch_size = batch_X.size(0)
    #         feature_dim = batch_X.size(2)
    #         batch_X_flat = batch_X.view(batch_size * 3, feature_dim)  # (batch_size*3, 
    #         optimizer_SDF.zero_grad()
    #         loss_sdf = SDFloss(solver(batch_X_flat))  
    #         loss_sdf.backward()
    #         optimizer_SDF.step()
    #     if run_id %2 == 0  and epoch % 10 == 0:
    #         print(f"Epoch {epoch} SDF - Loss : {loss_sdf.item()}")
            


    # 计算梯度范数的小函数
    def grad_norm(params):
        s = 0.0
        for p in params:
            if p.grad is not None:
                s += (p.grad.detach()**2).sum().item()
        return s**0.5

    # === 1) AdamW 预热（全量 batch） ===
    opt_adam = torch.optim.AdamW(sdf_params, lr=1e-3, weight_decay=1e-6)  # wd 很小或 0
    T1 = 2000  # 可按需调大
    for ep in range(T1):
        opt_adam.zero_grad(set_to_none=True)
        L = SDFloss(solver(inputs_sdf))        # 全量前向
        L.backward()
        g = grad_norm(sdf_params)
        opt_adam.step()
        if ep % 100 == 0:
            print(f"[SDF AdamW] ep={ep:04d}  loss={L.item():.6f}  ||g||={g:.3e}")

    # === 2) LBFGS 精修（全量 batch） ===
    opt_lbfgs = torch.optim.LBFGS(
        sdf_params, lr=0.8, max_iter=10, history_size=100, line_search_fn="strong_wolfe"
    )

    def closure():
        opt_lbfgs.zero_grad(set_to_none=True)
        L = SDFloss(solver(inputs_sdf))
        L.backward()
        return L

    for i in range(200):  # 视情况调
        Li = opt_lbfgs.step(closure)
        print(f"[SDF LBFGS] it={i:03d}  loss={Li.item():.6f}")
        if Li.item() < 2e-4:
            break

        


    # —— 5) 打印日志 —— #
    if (run_id % 50 == 0):
        print(f"[Run {run_id}]  "
            f"| cf={1 - r2loss(hatc_pred, yt_c).item():.4f} kf={1 - r2loss(lnk_pred, yt_k).item():.4f} sdf={Li.item():.4f}")
    if run_id == 0:
        print(f"[Metrics]  "
            f"| cf={1 - metric_hatc.item():.4f} kf={1 - metric_lnk.item():.4f} sdf={Li.item():.4f}")
        return 1 - metric_hatc.item(), 1 - metric_lnk.item(), Li.item()
    else :
        
        
        return 1 - r2loss(hatc_pred, yt_c).item(), 1 - r2loss(lnk_pred, yt_k).item(), Li.item()



    

def fc_predict(market_data_record, solver):
    """单轮训练：生成模拟数据 + 拟合 (hatc, lnk)"""

    # inputs_fc = torch.tensor(market_data_record[['x', 'x_1', 'Hatc_1', 'LnK_1']].values, device=device, dtype=torch.float32)

    # 推理阶段
    solver.eval()
    # with torch.no_grad():
    #     cf_pred = solver.FC1_C(inputs_fc)           # 前向传播
    #     kf_pred = solver.FC1_K(inputs_fc)           # 前向传播

    inputs_sdf = torch.tensor(market_data_record[[member.name for member in cst.SDFMODEL]].values, device=device, dtype=torch.float32)


    with torch.no_grad():
        w, m1, m2, kf, cf = solver(inputs_sdf)

    pred_df = market_data_record.copy()
    if  isinstance(w, int):
        pred_df['W'] = None
    else :
        w_1, w_2, w_3 = w
        pred_df.loc[::3, 'W'] = w_1.cpu().numpy()
        pred_df.loc[1::3, 'W'] = w_2.cpu().numpy()
        pred_df.loc[2::3, 'W'] = w_3.cpu().numpy()
        kf_1, kf_2, kf_3 = kf
        pred_df.loc[::3, 'LnKF_new'] = kf_1.cpu().numpy()
        pred_df.loc[1::3, 'LnKF_new'] = kf_2.cpu().numpy()
        pred_df.loc[2::3, 'LnKF_new'] = kf_3.cpu().numpy()
        cf_1, cf_2, cf_3 = cf 
        pred_df.loc[::3, 'Hatcf_new'] = cf_1.cpu().numpy()
        pred_df.loc[1::3, 'Hatcf_new'] = cf_2.cpu().numpy()
        pred_df.loc[2::3, 'Hatcf_new'] = cf_3.cpu().numpy()
    # m1_np = np.nan_to_num(m1.cpu().numpy(), nan=0.98)
    # m2_np = np.nan_to_num(m2.cpu().numpy(), nan=0.98)
    m1_np = m1.cpu().numpy()
    m2_np = m2.cpu().numpy()
    pred_df.loc[1::3, 'M1'] = m1_np
    pred_df.loc[2::3, 'M2'] = m2_np

    # pred_df['Hatcf_new'] = cf_pred.cpu().numpy()
    # pred_df['LnKF_new'] = kf_pred.cpu().numpy()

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


def train_fc1(path, solver, num_runs=1, num_epochs=100, lr=0.001, market_data = None, pretrain = False):

    loss_list = []
    solver.initial = False
    
    # 超参：当 loss 未下降时，lr *= decay_factor
    decay_factor = 0.5
    # 可选：当 loss 持续下降时，lr *= increase_factor（这里演示不放大）
    increase_factor = 1.0

    # 2) 在训练开始前，初始化 best_loss
    best_loss = float('inf')
    
    new_lr = lr
    optimizer = optim.Adam(solver.parameters(), lr=1e-2, weight_decay = 1e-3)
    
    # 学习率调度器：若3个epoch内指标不下降，lr *= 0.1
    scheduler = ReduceLROnPlateau(
        optimizer,
        mode='min',              # loss 越小越好
        factor=0.1,              # 学习率缩小为原来的10%
        patience=1,              # 容忍 3 个 epoch 不下降
        verbose=True,
        threshold=1e-4,      # 低于 1e-4 视为没改进
        threshold_mode='rel',
        min_lr=1e-6
    )
    

    
    # 选择需要的列
    cols_input = ['x', 'x_1', 'Hatcf_1', 'LnKF_1']
    cols_real = ['Hatc', 'LnK']
    criterion = nn.MSELoss() 

    # 拼接后统一 dropna，保持对齐
    market_data_clean =  market_data.dropna(subset = cols_input + cols_real)
    

    market_data_record_path = (
        market_data
        .groupby('path')
        .size()
        .reset_index(name='count')
    )   
    market_data_record_path = market_data_record_path[
    market_data_record_path['count'] == 3
    ]
    market_data_record_path = pd.merge(market_data_record_path, market_data, on =['path'], how = 'inner')

    market_data_clean.to_csv("Check_FC1.csv", index = False)
    market_data_record_path.to_csv("Check_SDF.csv", index = False)
    
    
    sdf_list = ['x', 'Hatc', 'LnK']
    
    scaler_sdf = StandardScaler()
    scaler_sdf.fit_transform(market_data_record_path[sdf_list])
    sdf_mean_tensor = torch.tensor(
    scaler_sdf.mean_, dtype=torch.float32, device=cst.DEVICE
    )
    sdf_std_tensor = torch.tensor(
        scaler_sdf.scale_, dtype=torch.float32, device=cst.DEVICE
    )
    solver.update_standardizer(sdf_mean_tensor, sdf_std_tensor)
    


    # 转 tensor 喂网络

    inputs_sdf = torch.tensor(market_data_record_path[[member.name for member in cst.SDFMODEL]].values, device=device, dtype=torch.float32)


    for i in range(num_runs):
        losscf, losskf, sdf_constraint = train_fc_once(
            i,market_data_clean, solver, inputs_sdf,  
            num_epochs=num_epochs, lr=lr, optimizer = optimizer
        )
        scheduler.step(sdf_constraint)

        loss_list.append([losscf, losskf, sdf_constraint])
        # if i %100 == 0:
        #     print(f"Run {i} done. Final loss cf: {losscf:.4f}, Final loss kf: {losskf:.4f}, Final sdf constraint: {sdf_constraint :.4f}")
        #     for param_group in optimizer.param_groups:
        #         print("Current LR:", param_group['lr'])
        
        if i % 2 == 0:
            save_model(solver, f"{path}/SDF", 'SDF', f'{i}')

        
    market_data = fc_predict(market_data, solver)

    model_tag = "SDF"
    loss_df = pd.DataFrame(loss_list, columns=['R2_cf', 'R2_kf','sdf_pen'])
    loss_df.to_csv(f"{path}/{model_tag}/Loss_FC1.csv", index = False)
    return  loss_df, market_data


# if __name__ == "__main__":
#     # main()