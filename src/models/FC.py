import torch
import torch.nn as nn
import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
from configs.const import Config
from src.common.utils import get_rows, Standardize
cst = Config()

    
class FC1_network(nn.Module):
    def __init__(self, input_size, output_size, poly_degree=4, use_const_a=False, use_const_b=False):
        super(FC1_network, self).__init__()

        self.use_const_a = use_const_a
        self.use_const_b = use_const_b
        self.poly_degree = poly_degree

        if not use_const_a:
            self.a_coeffs = nn.Parameter(torch.randn(1, 3))  # [1, 3]

        if not use_const_b:
            self.b_coeffs = nn.Parameter(torch.randn(6))  # alpha_0 ~ alpha_5 共6个参数

        self.register_buffer("a_const", torch.tensor([[0.15, 0.02, 0.02]], dtype=torch.float32))
        self.register_buffer("b_const", torch.tensor([-0.06,    # alpha_0，长期均值目标 = -3
                                                        0.0,    # alpha_1
                                                        0.98,   # alpha_2
                                                        0.0,    # alpha_3
                                                        0.0,    # alpha_4
                                                        0.0     # alpha_5
                                                        ], dtype=torch.float32))

    def forward(self, x):
        device = x.device

        x1     = x[:, cst.FCMODEL.x.value]        # x_{t+1}
        x_1    = x[:, cst.FCMODEL.x_1.value]      # x_t
        hatc_1 = x[:, cst.FCMODEL.Hatc_1.value]   # c_t
        lnk_1  = x[:, cst.FCMODEL.LnK_1.value]    # lnK_t

        batch_size = x.size(0)

        if self.use_const_a:
            a_params = self.a_const.to(device).repeat(batch_size, 1)
        else:
            a_params = self.a_coeffs.to(device).repeat(batch_size, 1)  # [batch_size, 3]

        if self.use_const_b:
            b_params = self.b_const.to(device)
        else:
            b_params = self.b_coeffs.to(device)

        a1, a2, a3 = torch.chunk(a_params, 3, dim=1)
        k_f = a1 + a2 * x_1.unsqueeze(1) + a3 * hatc_1.unsqueeze(1) + lnk_1.unsqueeze(1)

        alpha0, alpha1, alpha2, alpha3, alpha4, alpha5 = b_params
        cf = (alpha0 +
              alpha1 * x_1 +
              alpha2 * hatc_1 +
              alpha3 * x1 +
              alpha4 * x1 * x_1 +
              alpha5 * x1 * hatc_1)
        return cf , k_f.squeeze(1) 


import torch.nn.functional as F

class FC1_network_nl(nn.Module):
    def __init__(self, input_size, output_size=1, poly_degree=4, use_const_a=False, use_const_b=False):
        super(FC1_network_nl, self).__init__()
        hidden_size = 32

        # k_f 分支网络
        self.kf_net = nn.Sequential(
            nn.Linear(4, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, 1)
        )

        # cf 分支网络
        self.cf_net = nn.Sequential(
            nn.Linear(3, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, 1)
        )

    def forward(self, x):
        device = x.device

        x1     = x[:, cst.FCMODEL.x.value].unsqueeze(1)        # x_{t+1}
        x_1    = x[:, cst.FCMODEL.x_1.value].unsqueeze(1)      # x_t
        hatc_1 = x[:, cst.FCMODEL.Hatc_1.value].unsqueeze(1)   # c_t
        lnk_1  = x[:, cst.FCMODEL.LnK_1.value].unsqueeze(1)    # lnK_t

        # 输入拼接
        kf_input = torch.cat([x_1, hatc_1, lnk_1, x1], dim=1)  # [batch, 4]
        cf_input = torch.cat([x1, x_1, hatc_1], dim=1)         # [batch, 3]

        k_f = self.kf_net(kf_input)  # [batch, 1]
        cf = self.cf_net(cf_input)   # [batch, 1]

        return cf.squeeze(1), k_f.squeeze(1)
class FC1_network_knl(nn.Module):
    def __init__(self, input_size, use_const_b=False, device="cpu"):
        super().__init__()
        self.use_const_b = use_const_b
        self.standardize = Standardize(input_size).to(device)

        if not use_const_b:
            self.b_coeffs = nn.Parameter(torch.randn(6, device=device))
        self.register_buffer(
            "b_const",
            torch.tensor([-0.06, 0.0, 0.98, 0.0, 0.0, 0.0], dtype=torch.float32, device=device)
        )

    def update_standardizer(self, mean, std):
        self.standardize.update_params(mean, std)

    def forward(self, x):
        x = self.standardize(x)
        x1     = x[:, cst.FCMODEL.x.value]
        x_1    = x[:, cst.FCMODEL.x_1.value]
        hatc_1 = x[:, cst.FCMODEL.Hatc_1.value]

        b_params = self.b_const if self.use_const_b else self.b_coeffs
        alpha0, alpha1, alpha2, alpha3, alpha4, alpha5 = b_params

        cf = (
            alpha0 +
            alpha1 * x_1 +
            alpha2 * hatc_1 +
            alpha3 * x1 +
            alpha4 * x1 * x_1 +
            alpha5 * x1 * hatc_1
        )


        return cf
    

class FC2_network(nn.Module):
    def __init__(self, input_size=6, hidden_size=64, output_size=1):
        super(FC2_network, self).__init__()

        # 用于预测 cf
        self.cf_net = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.GELU(),
            nn.Linear(hidden_size, hidden_size),
            nn.GELU(),
            nn.Linear(hidden_size, 1)
        )

        # 用于预测 kf
        self.kf_net = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, 1)
        )

    def forward(self, x):

        # 分别输出 cf 和 kf
        cf = self.cf_net(x)    # shape: [batch_size, 1]
        kf = self.kf_net(x)    # shape: [batch_size, 1]

        return cf.squeeze(1), kf.squeeze(1)
    
    
# Linear FC2
import numpy as np, pandas as pd, torch, torch.nn as nn
from scipy.stats import skew, kurtosis
from sklearn.linear_model import RidgeCV
from sklearn.metrics import r2_score
from sklearn.preprocessing import StandardScaler
from typing import Tuple

# ------------ 1. 利用 DataFrame 训练 Ridge 并返回系数 ------------
def fit_ridge_from_df(
    df: pd.DataFrame,
    ctx_cols=("x", "Hatcf", "LnKF"),
    target: str = "LnK",
    q_num: int = 100
) -> Tuple[RidgeCV, StandardScaler, float]:
    """
    返回 (fitted RidgeCV, fitted StandardScaler, train_R2)
    """
    # ---- 构造列名 ----
    q_num     = 100
    quantiles = np.linspace(0, 1, 100)
    b_cols    = [ f"b_q{int(q*100):02d}"  for q in quantiles ]   # 100 列
    z_cols    = [f"z_q{int(q*100):02d}" for q in quantiles ]   # 100 列

    needed = b_cols + z_cols + list(ctx_cols) + [target]
    df = df[needed].dropna()
    N = len(df)

    # ---- reshape & moments ----
    seq = df[b_cols + z_cols].values.reshape(N, q_num, 2)
    b, z = seq[:,:,0], seq[:,:,1]

    # 单变量 1-4 阶 + 联合矩
    feat = np.column_stack([
        b.mean(1), b.std(1),  skew(b,axis=1), kurtosis(b,axis=1,fisher=False),
        z.mean(1), z.std(1),  skew(z,axis=1), kurtosis(z,axis=1,fisher=False),
        ((b-b.mean(1)[:,None])*(z-z.mean(1)[:,None])).mean(1),
        (b*z).mean(1)
    ])
    ctx   = df[list(ctx_cols)].values
    X     = np.hstack([feat, ctx]).astype(np.float32)
    y     = df[target].values.astype(np.float32)

    scaler = StandardScaler().fit(X)
    X_std  = scaler.transform(X)

    ridge = RidgeCV(alphas=np.logspace(-3,3,13)).fit(X_std, y)
    r2    = r2_score(y, ridge.predict(X_std))


    print(f" α = {ridge.alpha_:.4g}  Target {target} train R² = {r2:.4f}")
    return ridge, scaler, r2


# ------------ 2. Torch 线性模型，复制系数 ------------
class MomentRidgeTorch(nn.Module):
    """
    用 sklearn Ridge 训练好的系数初始化；接口保持双头
    """
    def __init__(self, coef_cf, bias_cf, coef_kf, bias_kf):
        """
        coef_* : np.ndarray shape (feat_dim,)
        bias_* : float
        """
        super().__init__()
        feat_dim = coef_cf.size
        self.head = nn.Linear(feat_dim, 2, bias=True)

        with torch.no_grad():
            self.head.weight[0].copy_(torch.from_numpy(coef_cf))
            self.head.bias[0].fill_(bias_cf)
            self.head.weight[1].copy_(torch.from_numpy(coef_kf))
            self.head.bias[1].fill_(bias_kf)

    def forward(self, x):
        """
        x 已经按与训练时相同的 scaler 标准化，shape [batch, feat_dim]
        返回 cf_pred, kf_pred
        """
        out = self.head(x)
        return out[:,0], out[:,1]

class MLPNet(nn.Module):
    def __init__(self, input_size, hidden = 512):
        super().__init__()
        self.standardize = Standardize(input_size)
        self.net = nn.Sequential(
            nn.Linear(input_size, hidden),
            nn.ReLU(),
            # nn.Linear(hidden, hidden),
            # nn.Mish(),
            # nn.Linear(hidden, hidden),
            # nn.Mish(),
            # nn.Linear(hidden, hidden),
            # nn.Mish(),
            nn.Linear(hidden, 1)
        )
    def forward(self, x):
        x = self.standardize(x)
        out = self.net(x)
        return out.squeeze(1)
    
    def update_standardizer(self, mean, std):
        self.standardize.update_params(mean, std)
        
# class MLP_FC(nn.Module):
#     def __init__(self, d, h=1024):
#         super().__init__()
#         self.net = nn.Sequential(
#             nn.Linear(d, h), nn.GELU(),
#             nn.Linear(h, h), nn.GELU(),
#             nn.Linear(h, h), nn.GELU(),
#             nn.Linear(h, 1)
#         )
#         with torch.no_grad():
#             self.net[-1].bias.fill_(yt.mean().item())
#             self.net[-1].weight.mul_(1e-2)
    
#     def forward(self, x): 
#         return self.net(x).squeeze(1)

class MLP_FC(nn.Module):
    def __init__(self, d, h=1024, x_mean=None, x_std=None, y_mean=0.0, y_std=1.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d, h), nn.GELU(),
            nn.Linear(h, h), nn.GELU(),
            nn.Linear(h, h), nn.GELU(),
            nn.Linear(h, 1)
        )
        # 注册 scaler 参数为 buffer（随 state_dict 保存）
        if x_mean is None: x_mean = np.zeros(d, dtype=np.float32)
        if x_std  is None: x_std  = np.ones(d,  dtype=np.float32)
        self.register_buffer("x_mean", torch.as_tensor(x_mean, dtype=torch.float32))
        self.register_buffer("x_std",  torch.as_tensor(x_std,  dtype=torch.float32))
        self.register_buffer("y_mean", torch.as_tensor([y_mean], dtype=torch.float32))
        self.register_buffer("y_std",  torch.as_tensor([y_std],  dtype=torch.float32))

        with torch.no_grad():
            # 现在网络输出的是 y 的 z-score，因此初始化偏置为 0 更合理
            self.net[-1].bias.fill_(0.0)
            self.net[-1].weight.mul_(1e-2)

    def forward(self, x):
        x = (x - self.x_mean) / self.x_std.clamp_min(1e-8)
        y_std = self.net(x).squeeze(1)   # 标准化空间的预测
        return y_std
    @torch.no_grad()
    def update_scaler(self, x_mean, x_std, y_mean, y_std):
        # 把数值拷贝到现有 buffer 的 **同一设备** / dtype
        self.x_mean.copy_(torch.as_tensor(x_mean, dtype=self.x_mean.dtype, device=self.x_mean.device))
        self.x_std .copy_(torch.as_tensor(x_std,  dtype=self.x_std.dtype,  device=self.x_std.device))
        self.y_mean.copy_(torch.as_tensor([y_mean], dtype=self.y_mean.dtype, device=self.y_mean.device))
        self.y_std .copy_(torch.as_tensor([y_std],  dtype=self.y_std.dtype,  device=self.y_std.device))


    @torch.no_grad()
    def inverse_transform(self, y_std):
        # y = y_std * y_std_ + y_mean_
        return y_std * self.y_std + self.y_mean
