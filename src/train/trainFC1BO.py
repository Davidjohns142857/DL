
from __future__ import annotations

import os, json, numpy as np, pandas as pd, torch, optuna
import torch.nn as nn; import torch.nn.functional as F
from typing import Dict, List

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
import pandas as pd
# === 全局配置 ===
cst = Config()
device = cst.DEVICE


# ─────────────────────────── custom helpers ────────────────────────────────

def sdf_constraint_loss(mu, sigma, theta=0.1):
    cv = sigma / mu
    return (F.relu(theta-cv)**2 + F.relu(0.9-mu)**2 + F.relu(mu-0.999)**2)

def _idx_w(v, g):
    i1 = torch.searchsorted(g, v).clamp(1, g.size(0)-1)
    i0 = i1-1
    w1 = (v-g[i0]) / (g[i1]-g[i0])
    return i0,i1,w1

def interp4(x, c, x1, c1, G):
    i0x,i1x,wx   = _idx_w(x ,G['x'])
    i0c,i1c,wc   = _idx_w(c ,G['c'])
    i0x1,i1x1,wx1= _idx_w(x1,G['x1'])
    i0c1,i1c1,wc1= _idx_w(c1,G['c1'])
    m = torch.zeros_like(x)
    for ix,wx_ in ((i0x,1-wx),(i1x,wx)):
        for ic,wc_ in ((i0c,1-wc),(i1c,wc)):
            for ix1,wx1_ in ((i0x1,1-wx1),(i1x1,wx1)):
                for ic1,wc1_ in ((i0c1,1-wc1),(i1c1,wc1)):
                    m += wx_*wc_*wx1_*wc1_*G['sdf'][ix,ic,ix1,ic1]
    return m

def save_model(model, path, tag, step):
    os.makedirs(path, exist_ok=True)
    torch.save(model.state_dict(), f"{path}/{tag}_{step}.pt")

# dummy fc_predict that appends predictions
def fc_predict(df: pd.DataFrame, model: nn.Module):
    with torch.no_grad():
        inp = torch.tensor(df[['x','x_1','Hatc_1','LnK_1']].values,
                           dtype=torch.float32, device=next(model.parameters()).device)
        cf_pred,kf_pred = model(inp)
    df = df.copy()
    df['Hatc_pred'] = cf_pred.cpu().numpy()
    df['LnK_pred']  = kf_pred.cpu().numpy()
    return df

# ─────────────────────────── main API ─────────────────────────────────────

def train_fc_bayes(model: nn.Module,
                   df: pd.DataFrame,
                   x_grid: np.ndarray,
                   c_grid: np.ndarray,
                   sdf4d: np.ndarray,
                   *,
                   n_trials: int = 120,
                   save_dir: str = "./log",
                   model_tag: str = "FC1",
                   device: str = "cuda") -> nn.Module:
    os.makedirs(f"{save_dir}/{model_tag}", exist_ok=True)

    model = model.to(device).eval()
    pmap = dict(model.named_parameters())

    G = {
        'x' : torch.as_tensor(x_grid, device=device),
        'c' : torch.as_tensor(c_grid, device=device),
        'x1': torch.as_tensor(x_grid, device=device),
        'c1': torch.as_tensor(c_grid, device=device),
        'sdf': torch.as_tensor(sdf4d.transpose(0,1,2,3), device=device, dtype=torch.float32)
    }

    cols = ['x','x_1','Hatc_1','LnK_1','Hatc','LnK']
    d = df[cols].dropna()
    X   = torch.tensor(d[['x','x_1','Hatc_1','LnK_1']].values, dtype=torch.float32, device=device)
    y_c = torch.tensor(d['Hatc'].values, dtype=torch.float32, device=device)
    y_k = torch.tensor(d['LnK' ].values, dtype=torch.float32, device=device)

    mse = nn.MSELoss()
    bounds = { 'a_coeffs':(-1.,1.), 'b_coeffs':(-1.,1.) }
    loss_hist: List[List[float]] = []

    def objective(trial: optuna.trial.Trial):
        # sample scalars
        for n,(lo,hi) in bounds.items():
            pmap[n].data.fill_(trial.suggest_float(n, lo, hi))
        cf_pred,kf_pred = model(X)
        m_hat = interp4(X[:,1], X[:,2], X[:,0], cf_pred, G)
        mu,sig = m_hat.mean(), m_hat.std(unbiased=False)
        l_cf = mse(cf_pred, y_c)
        l_kf = mse(kf_pred, y_k)
        l_sdf = sdf_constraint_loss(mu, sig)
        loss = l_cf + l_kf + l_sdf

        # logging
        loss_hist.append([float(l_cf), float(l_kf), float(l_sdf)])
        if trial.number % 100 == 0:
            print(f"Run {trial.number}: cf={l_cf:.4f}, kf={l_kf:.4f}, sdf={l_sdf:.4f}")
        if trial.number % 2 == 0:
            save_model(model, f"{save_dir}/{model_tag}", model_tag, trial.number)
        return float(loss)

    sampler = optuna.samplers.TPESampler(multivariate=True, n_startup_trials=10)
    study = optuna.create_study(direction="minimize", sampler=sampler)
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

    # write loss history & predictions
    loss_df = pd.DataFrame(loss_hist, columns=['loss_cf','loss_kf','sdf_pen'])
    
    loss_df.to_csv(
        f"{save_dir}/{model_tag}/loss_history.csv", index=False)
    
    # df_pred = fc_predict(df, model)
    # df_pred.to_parquet(f"{save_dir}/{model_tag}/predicted.parquet")

    return model.eval(), loss_df
