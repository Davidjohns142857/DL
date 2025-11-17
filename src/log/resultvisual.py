import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
from src.common.utils import Cal_Phats, transforme_bp
from src.data.utils  import compute_and_insert_sdf
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from matplotlib import cm
import torch
import pandas as pd
from configs.const import Config
from matplotlib.ticker import FuncFormatter
def format_func(x, _):
    return f"{x:.4g}"  # 保留 4 位有效数字
cst = Config()
# 设置 seaborn 风格（推荐用这个而不是 plt.style.use）
sns.set_theme(style="darkgrid")


def plot_time_series(market_data, company_data, output_dir, model_sdf = None, predict = True):
    os.makedirs(output_dir, exist_ok=True)
    fig, axes = plt.subplots(3, 3, figsize=(15, 16), dpi =100)
    
        # === 图 9：Market state M ===
    if model_sdf is not None and  market_data is not None:
        
        market_data_M = compute_and_insert_sdf(market_data, model_sdf )
        market_data_M = market_data_M.dropna(subset=['M1'])
        market_data_M.to_csv(os.path.join(output_dir, 'market.csv'), index = False)
        axes[0, 2].plot(market_data_M['t_mark'], market_data_M['M1'], 'k-', label=r'Market State $M_t$')
        
        axes[0, 2].legend()
    else:
        axes[0, 2].text(0.5, 0.5, 'No Market Data', ha='center', va='center', fontsize=12)
    axes[0, 2].set_title('Market State over Time')
    axes[0, 2].set_xlabel('Time')
    axes[0, 2].set_ylabel(r'Market State $M$')
    axes[0, 2].grid(True)

    # === 图 1：Active companies ===
    if market_data is not None:
        market_data = market_data[market_data['simulation_tag'] == 1]
        market_data.drop_duplicates(subset = ['t'], inplace = True)
        company_counts = market_data['active_number']
        axes[0, 0].plot(market_data['t_mark'], company_counts, 'b-', label='Number of Active Companies')
        axes[0, 0].legend()
    else:
        axes[0, 0].text(0.5, 0.5, 'No Market Data', ha='center', va='center', fontsize=12)
    axes[0, 0].set_title('Number of Active Companies over Time')
    axes[0, 0].set_xlabel('Time')
    axes[0, 0].set_ylabel('Number')
    axes[0, 0].grid(True)
    

    # === 图 2：Average leverage ===
    if company_data is not None:
        company_data = company_data[company_data['simulation_tag'] == 1]
        company_data.drop_duplicates(subset = ['t','firm_id'], inplace = True)
        avg_leverage = company_data.groupby('t_mark')['bp'].mean()
        axes[0, 1].plot(avg_leverage.index, avg_leverage.values, 'r-', label='Average Leverage Ratio (bp)')
        axes[0, 1].plot(avg_leverage.index, transforme_bp(avg_leverage.values) , 'b-', label='Average Leverage Ratio (bp transformed)')
        axes[0, 1].legend()
    else:
        axes[0, 1].text(0.5, 0.5, 'No Company Data', ha='center', va='center', fontsize=12)
    axes[0, 1].set_title('Average Leverage Ratio over Time')
    axes[0, 1].set_xlabel('Time')
    axes[0, 1].set_ylabel('Leverage Ratio')
    axes[0, 1].grid(True)

    # === 图 3：Average capital ===
    if company_data is not None:
        avg_capital = company_data.groupby('t_mark')['K'].mean()
        axes[1, 0].plot(avg_capital.index, avg_capital.values, 'g-', label='Average Capital')
        axes[1, 0].legend()
    else:
        axes[1, 0].text(0.5, 0.5, 'No Company Data', ha='center', va='center', fontsize=12)
    axes[1, 0].set_title('Average Capital over Time')
    axes[1, 0].set_xlabel('Time')
    axes[1, 0].set_ylabel('Capital')
    axes[1, 0].grid(True)

    # === 图 4：Market state x ===
    if market_data is not None:
        axes[1, 1].plot(market_data['t_mark'], market_data['x'], 'k-', label=r'Market State $x_t$')
        if company_data is not None:
            avg_zt = company_data.groupby('t_mark')['z'].mean()
            axes[1, 1].plot(avg_zt.index, avg_zt, 'r-', label=r'Market State $z_t$')
        axes[1, 1].legend()
    else:
        axes[1, 1].text(0.5, 0.5, 'No Market Data', ha='center', va='center', fontsize=12)
    axes[1, 1].set_title('Market State over Time')
    axes[1, 1].set_xlabel('Time')
    axes[1, 1].set_ylabel(r'Market State $x_t$ and $z_t$')
    axes[1, 1].grid(True)
    
    # === 图 5：Market state hatc ===
    if market_data is not None:
        axes[2, 0].plot(market_data['t_mark'], market_data['Hatc'], 'k-', label=r'Market State $\hat{c}_t$')
        if predict:
            axes[2, 0].plot(market_data['t_mark'], market_data['Hatcf'], 'k--', label=r'Market State $\hat{c}^f_t$')
        axes[2, 0].legend()
    else:
        axes[2, 0].text(0.5, 0.5, 'No Market Data', ha='center', va='center', fontsize=12)
    axes[2, 0].set_title('Market State over Time')
    axes[2, 0].set_xlabel('Time')
    axes[2, 0].set_ylabel(r'Market State $\hat{c}$')
    axes[2, 0].grid(True)
    
    
    # === 图 6：Market state lnk ===
    if market_data is not None:
        axes[2, 1].plot(market_data['t_mark'], market_data['LnK'], 'k-', label=r'Market State $\ln K_t$')
        if predict:
            axes[2, 1].plot(market_data['t_mark'], market_data['LnKF'], 'k--', label=r'Market State $\ln K^f_t$')
        axes[2, 1].legend()
    else:
        axes[2, 1].text(0.5, 0.5, 'No Market Data', ha='center', va='center', fontsize=12)
    axes[2, 1].set_title('Market State over Time')
    axes[2, 1].set_xlabel('Time')
    axes[2, 1].set_ylabel(r'Market State $\ln K$')
    axes[2, 1].grid(True)
    
    
    # === 图 7：Market state c ===
    if market_data is not None:
        axes[1, 2].plot(market_data['t_mark'], np.exp(market_data['Hatc'].values + market_data['LnK'].values) , 'k-', label=r'Market State $c_t$')
        axes[1, 2].legend()
    else:
        axes[1, 2].text(0.5, 0.5, 'No Market Data', ha='center', va='center', fontsize=12)
    axes[1, 2].set_title('Market State over Time')
    axes[1, 2].set_xlabel('Time')
    axes[1, 2].set_ylabel(r'Market State c')
    axes[1, 2].grid(True)
    
    
    # === 图 8：Market state delta K ===
    if market_data is not None:
        axes[2, 2].plot(market_data['t_mark'], market_data['LnK'].values - market_data['LnK_1'].values, 'k-', label=r'Market State $\Delta \ln K_t$')
        axes[2, 2].legend()
    else:
        axes[2, 2].text(0.5, 0.5, 'No Market Data', ha='center', va='center', fontsize=12)
    axes[2, 2].set_title('Market State over Time')
    axes[2, 2].set_xlabel('Time')
    axes[2, 2].set_ylabel(r'Market State $\delta \ln K$')
    axes[2, 2].grid(True)
    

    
    

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'time_series.png'))
    plt.close()

def plot_distributions(company_data, output_dir):
    os.makedirs(output_dir, exist_ok=True)

    # 只使用 simulation_tag == 1 的公司
    company_data = company_data[company_data['simulation_tag'] == 1]

    fig, axes = plt.subplots(2, 2, figsize=(15, 12))

    sns.histplot(data=company_data, x='K', ax=axes[0, 0], bins=30)
    axes[0, 0].set_title('Distribution of Capital')

    sns.histplot(data=company_data, x='b', ax=axes[0, 1], bins=30)
    axes[0, 1].set_title('Distribution of Leverage Ratio')

    sns.histplot(data=company_data, x='i', ax=axes[1, 0], bins=30)
    axes[1, 0].set_title('Distribution of Investment Rate')

    sns.histplot(data=company_data, x='z', ax=axes[1, 1], bins=30)
    axes[1, 1].set_title('Distribution of Productivity')

    for ax in axes.flat:
        ax.set_ylabel('Count')
        ax.grid(True)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'distributions.png'))
    plt.close()
    
def plot_loss_curve(loss_df, path):
    os.makedirs(path, exist_ok=True)

    plt.figure(figsize=(10, 5),dpi = 100)
    plt.plot(loss_df['epoch'], loss_df['loss'], label='Training Loss', marker='o')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.gca().yaxis.set_major_formatter(FuncFormatter(lambda x, _: f'{x:.4g}'))
    plt.title('Loss Curve over Epochs')
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    
    plt.savefig(os.path.join(path, 'loss_curve.png'))
    plt.close()
    
    
def max_b_where_positive(grid_b: np.ndarray, grid_P: np.ndarray) -> float:
    """返回 grid_P>0 时对应 grid_b 的最大值（scalar）。"""
    mask = grid_P > 0
    if not mask.any():
        return float('nan')   # 或者抛异常
    return float(grid_b[mask].max())

def visualize_model_outputs(model_shared, model_com, com_df,path, eta = 1):
    # === 提取常数特征 ===
    os.makedirs(path, exist_ok=True)

    constants = com_df.iloc[-1][[key.name for key in cst.SIMMODEL]].astype(float).values
    constants[cst.SIMMODEL.ETA.value] = eta 

    # === 构造 b-z 网格 ===
    grid_b, grid_z = np.meshgrid(
        np.linspace(0, 1,  100),
        np.linspace(com_df['z'].min(), com_df['z'].max(), 100)
    )
    
    num_points = grid_b.size
    constants_repeated = np.tile(constants, (num_points, 1))
    constants_repeated[:, cst.SIMMODEL.b.value] = grid_b.ravel()
    constants_repeated[:, cst.SIMMODEL.z.value] = grid_z.ravel()
    grid_inputs = torch.tensor(
        constants_repeated,
        dtype=torch.float32,
        device = cst.DEVICE
    )

    # === 模型预测 ===
    with torch.no_grad():
        Q_re, bp0_re, bpI_re = model_shared(grid_inputs)
        grid_Q = Q_re.detach().cpu().numpy().reshape(grid_b.shape)
        grid_bp0 = bp0_re.detach().cpu().numpy().reshape(grid_b.shape)
        grid_bp0 = transforme_bp(grid_bp0)
        grid_bpI = bpI_re.detach().cpu().numpy().reshape(grid_b.shape)
        grid_bpI = transforme_bp(grid_bpI)

        _, _, P_re = Cal_Phats(grid_inputs, model_com)
        grid_P = P_re.detach().cpu().numpy().reshape(grid_b.shape)  # 同样 reshape

        _, PI_re, _ = model_com(grid_inputs)
        grid_PI = PI_re.detach().cpu().numpy().reshape(grid_b.shape)

        P0_re, _, _ = model_com(grid_inputs)
        grid_P0 = P0_re.detach().cpu().numpy().reshape(grid_b.shape)
    
    # 展平为一维向量
    b_flat = grid_b.flatten()
    z_flat = grid_z.flatten()
    P_flat = grid_P.flatten()

    # 过滤出 P > 0 的索引
    valid_mask = P_flat > 0

    # 提取满足条件的 b, z
    valid_b = b_flat[valid_mask]
    valid_z = z_flat[valid_mask]

    # 拼成二维 array，shape: (N_valid, 2)
    bz_valid_array = np.stack([valid_b, valid_z], axis=1)


    # === 开始画图 ===
    plot_titles = ['P', 'Q', 'PI', 'P0', 'bp0', 'bpI']
    grids = [grid_P, grid_Q, grid_PI, grid_P0, grid_bp0, grid_bpI]

    # === 第一张图：3D 曲面图 ===
    fig1 = plt.figure(figsize=(20, 10), dpi=100)
    for i in range(len(grids)):
        ax = fig1.add_subplot(2, int(len(grids)/2), i + 1, projection='3d')
        surf = ax.plot_surface(grid_b, grid_z, grids[i], cmap=cm.viridis, edgecolor='k', alpha=0.8)
        ax.set_title(f"3D Plot of b, z, and {plot_titles[i]} with eta = {eta}", fontsize=14)
        ax.set_xlabel("b")
        ax.set_ylabel("z")
        ax.set_zlabel(plot_titles[i], labelpad = 10)
        

        fig1.colorbar(surf, ax=ax, shrink=0.5, aspect=10, pad=0.1)
    plt.tight_layout()
    plt.savefig(f"{path}/model_surface_eta_{eta}.png")
    plt.close()

    # === 第二张图：热力图 ===
    fig2 = plt.figure(figsize=(30, 10), dpi=100)
    for i in range(len(grids)):
        ax = fig2.add_subplot(2, int(len(grids)/2), i + 1)
        im = ax.imshow(
            grids[i],
            extent=[grid_b.min(), grid_b.max(), grid_z.min(), grid_z.max()],
            origin='lower',
            aspect='auto',
            cmap=cm.viridis
        )
        ax.set_title(f"Heatmap of b, z, and {plot_titles[i]} with eta = {eta}", fontsize=14)
        ax.set_xlabel("b")
        ax.set_ylabel("z")
        fig2.colorbar(im, ax=ax)
    plt.tight_layout()
    plt.savefig(f"{path}/model_heatmap_eta_{eta}.png")
    plt.close()
    
    return bz_valid_array
    

def visualize_policy_outputs(model, com_df,path,policy):
    # === 提取常数特征 ===
    os.makedirs(path, exist_ok=True)
    grids = []
    
    for eta in [0,1]:

        constants = com_df.iloc[-1][[key.name for key in cst.PolicyMODEL if key.name != 'i']].astype(float).values
        constants[cst.PolicyMODEL.ETA.value] = eta 

        # === 构造 b-z 网格 ===
        grid_b, grid_z = np.meshgrid(
            np.linspace(0, 1,  100),
            np.linspace(com_df['z'].min(), com_df['z'].max(), 100)
        )
        
        num_points = grid_b.size
        constants_repeated = np.tile(constants, (num_points, 1))
        constants_repeated[:, cst.PolicyMODEL.b.value] = grid_b.ravel()
        constants_repeated[:, cst.PolicyMODEL.z.value] = grid_z.ravel()
        grid_inputs = torch.tensor(
            constants_repeated,
            dtype=torch.float32,
            device = cst.DEVICE
        )

        # === 模型预测 ===
        with torch.no_grad():
            policy_pred = model(grid_inputs)  # (N, 1)
            grid_policy_pred = policy_pred.detach().cpu().numpy().reshape(grid_b.shape)
            grid_policy_pred = transforme_bp(grid_policy_pred)
        
        grids.append(grid_policy_pred)

    # === 开始画图 ===
    plot_titles = [policy,policy]
    

    # === 第一张图：3D 曲面图 ===
    fig1 = plt.figure(figsize=(20, 10), dpi=100)
    for i in range(len(grids)):
        ax = fig1.add_subplot(1, 2, i + 1, projection='3d')
        surf = ax.plot_surface(grid_b, grid_z, grids[i], cmap=cm.viridis, edgecolor='k', alpha=0.8)
        ax.set_title(f"3D Plot of b, z, and {plot_titles[i]} with eta = {eta}", fontsize=14)
        ax.set_xlabel("b")
        ax.set_ylabel("z")
        ax.set_zlabel(plot_titles[i], labelpad = 10)
        

        fig1.colorbar(surf, ax=ax, shrink=0.5, aspect=10, pad=0.1)
    plt.tight_layout()
    plt.savefig(f"{path}/{policy}_surface_eta.png")
    plt.close()

    # === 第二张图：热力图 ===
    fig2 = plt.figure(figsize=(30, 10), dpi=100)
    for i in range(len(grids)):
        ax = fig2.add_subplot(2, int(len(grids)/2), i + 1)
        im = ax.imshow(
            grids[i],
            extent=[grid_b.min(), grid_b.max(), grid_z.min(), grid_z.max()],
            origin='lower',
            aspect='auto',
            cmap=cm.viridis
        )
        ax.set_title(f"Heatmap of b, z, and {plot_titles[i]} with eta = {eta}", fontsize=14)
        ax.set_xlabel("b")
        ax.set_ylabel("z")
        fig2.colorbar(im, ax=ax)
    plt.tight_layout()
    plt.savefig(f"{path}/{policy}_heatmap_eta.png")
    plt.close()