import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
from src.models.__init__ import ModelInitializer
from src.data.datagenerator import run_simulation
import torch
import warnings
import copy
import matplotlib.pyplot as plt
from datetime import datetime 
from src.models.SDF import Table_SDF_Frobenius, Simple_SDF, Constant_SDF, Network1_SDF
from src.log.resultvisual import plot_time_series, plot_distributions,visualize_model_outputs, visualize_policy_outputs
warnings.filterwarnings("ignore")
import pandas as pd
import numpy as np
from src.common.utils import update_frobenius_param_dict_from_fcmodel
from src.models.sdf_calculator import SDFCalculator
from src.models.frobenius_solver import RecursiveUtilitySolver, computer_solver
from configs.const import Config
from src.train.tainModel import train_model, train_tainmodel_thorough
from src.train.trainFC2 import train_fc2
from src.train.trainFC1 import train_fc1
from src.train.trainSDF import train_sdf, sdf_predict
from src.train.pretrain import pretrain_model
import warnings
from scipy.stats import gamma
from src.models.FC import FC1_network, FC2_network,FC1_network_nl, FC1_network_knl, MomentRidgeTorch, fit_ridge_from_df, MLPNet, MLP_FC
from src.data.samplingprocess import FirmDataSampler
from src.data.utils import compute_and_insert_sdf
from src.loss.utils import get_loss
from src.models.sdf_eigen_solver import test_sdf_eigen_solver
warnings.filterwarnings("ignore")
today = datetime.today().strftime('%Y_%m_%d_%H_%M')
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
initializer = ModelInitializer("configs/model_configure4.json", device)
cst = Config()


models = initializer.models

schedulers = initializer.schedulers

models['FC1_model'] = FC1_network(1, 64, 1,use_const_a=False, use_const_b=False).to(cst.DEVICE)
def compare_model_params(model_before, model_after, atol=1e-6):
    for (name1, param1), (name2, param2) in zip(model_before.named_parameters(), model_after.named_parameters()):
        if name1 != name2:
            print(f"参数名称不一致: {name1} vs {name2}")
            return False
        if not torch.allclose(param1, param2, atol=atol):
            pass
        else:
            print(f"⚠️ 参数未更新: {name1}")
            return True
            
def load_pre(model, model_path):
    
    state_dict = torch.load(model_path, map_location='cuda' if torch.cuda.is_available() else 'cpu')
    model.load_state_dict(state_dict)
    return model

def trainingdata_summary(sample_df_temp, path, var_list = ['b', 'z', 'ETA', 'i','Hatcf', 'M1'], suffix = ''):
    # 设置时间点和路径
    t_val = 't'  # 或者换成数字时间点
    os.makedirs(path, exist_ok=True)
    sample_df_temp.loc[sample_df_temp['t'] != 't', 'b'] = None

    # 筛选 t == 't' 的数据
    df_t = sample_df_temp[sample_df_temp['t'] == t_val]

    # 要绘制的变量
    variables = var_list
    titles = [f'Distribution of {var}' for var in variables]

    # 设置画布
    fig, axs = plt.subplots(-int(-len(variables)/2), 2, figsize=(12, 8), dpi = 100)
    axs = axs.flatten()

    # 绘制直方图
    for i, var in enumerate(variables):
        if var == 'b':
            data = df_t[var]
        else :
            data = sample_df_temp[var]
        try:
            axs[i].hist(data, bins=100, edgecolor='black', alpha=0.7)
            axs[i].set_title(titles[i])
            axs[i].set_xlabel(var)
            axs[i].set_ylabel('Frequency')
            axs[i].grid(False)
        except:
            print(f"{var} Error..")

    plt.tight_layout()
    plt.savefig(f"{path}/variable_distributions{suffix}.png")
    plt.close()
    pass

def distribution_b_plot(simulate_df_temp, var, path, num = 10):
    fig, ax = plt.subplots(figsize=(10,6),dpi = 100)

    # 按 path 分组，依次绘制各组直方图
    for name, group in simulate_df_temp.groupby('path'):
        ax.hist(
            group[var],      # 要画直方图的列
            bins=50,             # 直方图柱子数量，可根据需要调整
            alpha=0.5,           # 透明度，方便叠加比较
            density=True        # 若需画概率密度，设为 True；否则去掉
        )

    ax.set_xlabel('Value')
    ax.set_ylabel('Density')
    ax.set_title('Distribution of b')
    ax.legend(title='path')
    plt.tight_layout()
    plt.savefig(f"{path}/variable_distributions_initial_b.png")
    plt.show()
    pass


from sklearn.metrics import r2_score

def plot_metrics(df, path):  # 注意这里添加了path参数，确保保存路径可用
    df1 = df[df.t != 't']
    # 定义要绘制的变量对
    variables = [
        {'var': 'Hatc', 'var_pre': 'Hatcf', 'title': 'Hatc Predictions vs True Values'},
        {'var': 'LnK', 'var_pre': 'LnKF', 'title': 'LnK Predictions vs True Values'}
    ]
    
    # 创建2个子图的画布
    fig, axes = plt.subplots(1, 2, figsize=(12, 6), dpi=100)
    epsilon = 1e-8
    
    for i, var_info in enumerate(variables):
        var = var_info['var']
        var_pre = var_info['var_pre']
        title = var_info['title']
        
        # 计算x和y值
        if var == "Hatc": 
            x = df1[var].values + df1['LnK'].values
            y = df1[var_pre].values + df1['LnKF'].values
        else :
            x = df1[var].values
            y = df1[var_pre].values
        
        # 计算评估指标
        r2 = r2_score(x, y)
        smape = np.mean(2.0 * np.abs(y - x) / (np.abs(x) + np.abs(y) + epsilon))
        
        # 绘制散点图
        axes[i].scatter(x, y, alpha=0.6, edgecolor='k')
        
        # 绘制理想预测线（对角线）
        min_val = min(x.min(), y.min())
        max_val = max(x.max(), y.max())
        axes[i].plot([min_val, max_val], [min_val, max_val], 'r--', label='Ideal line')
        
        # 设置标题和标签
        axes[i].set_xlabel('True Values')
        axes[i].set_ylabel('Predicted Values')
        axes[i].set_title(title)
        
        # 显示评估指标
        axes[i].legend(title=f"$R^2$ = {r2:.4f} \n SMAPE = {smape:.4f}")
        axes[i].grid(False)
    
    # 调整子图间距
    plt.tight_layout()
    
    # 保存图像
    plt.savefig(f"{path}/Metrics_Combined.png")
    plt.close()  # 关闭画布，释放资源


convergence_c = []
convergence_k = []
variables = [
{'var': 'Hatc', 'var_pre': 'Hatcf','convergence': convergence_c},
{'var': 'LnK', 'var_pre': 'LnKF', 'convergence': convergence_k}
]
from tqdm import tqdm
epsilon = 1e-8
path_ini = "Version2log/DEN_style_output_2025_08_13_11_45/"
for epso in tqdm(range(200)):
    path = f'{path_ini}eposide{epso}'
    try:
        market_data = pd.read_csv(f"{path}/simulating_marco.csv")
        market_data = market_data[market_data.t != 't']
        for i, var_info in enumerate(variables):
            var = var_info['var']
            var_pre = var_info['var_pre']
            convergence = var_info['convergence']
            
            # 计算x和y值
            if var == "Hatc": 
                x = market_data[var].values + market_data['LnK'].values
                y = market_data[var_pre].values + market_data['LnKF'].values
            else :
                x = market_data[var].values
                y = market_data[var_pre].values
            
            # 计算评估指标
            r2 = r2_score(x, y)
            smape = np.mean(2.0 * np.abs(y - x) / (np.abs(x) + np.abs(y) + epsilon))
            convergence.append(r2)
    except:
        break
    
df = pd.DataFrame()
df['Hatc'] = convergence_c
df['LnK'] = convergence_k
df.to_csv(f'{path_ini}convergence_metrics.csv', index=False)
        
        
