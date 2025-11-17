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
    result = dict()
    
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
        result[var] = r2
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
    return result

path_ini = "eposide13/"


model_path = f"{path_ini}Model/combined_model/combined_model_parameters_epoch_15.pth"
models['combined_model'] = load_pre(models['combined_model'], model_path)


model_path = f"{path_ini}Model/shared_model/shared_model_parameters_epoch_15.pth"
models['shared_model'] = load_pre( models['shared_model'], model_path)

model_path = f"{path_ini}FC1/FC1_parameters_epoch_998.pth"
models['FC1_model'] = load_pre(models['FC1_model'], model_path)

# model_path = f"{path_ini}FC2/FC2_parameters_epoch_18.pth"
# models['FC2_model'] = load_pre(models['FC2_model'], model_path)

# model_sdf = Simple_SDF(cst.BETA)
# model_sdf = models['SDF_model']
model_com = models['combined_model']
model_fc1 = models['FC1_model']
model_fc2 = models['FC2_model']
model_shared = models['shared_model']
model_fc1_c = FC1_network_knl(4)
model_fc1_k =  FC1_network_knl(4)
# MLPNet(4) FC1_network_knl(4)
models['SDF_model'].FC1_C = model_fc1_c.to(device)
models['SDF_model'].FC1_K = model_fc1_k.to(device)

model_path = f"Version2log/DEN_style_output_2025_08_05_17_29/eposide0/SDF/SDF_parameters_epoch_Pretrained.pth"
models['SDF_model'] = load_pre(models['SDF_model'], model_path)

# =============================================================================
# training
# =============================================================================
Convergence = []
FC2_convergence = []
def assert_no_nan(model):
    for name, param in model.named_parameters():
        if torch.isnan(param).any():
            raise ValueError(f"NaN detected in parameter {name}")


simulator = FirmDataSampler( n_samples=500000, group_size=200, simulate = True, path = f"Version2log/DEN_style_output_{today}/", max_b = None)

simulate_df = simulator.sample()

sampler = FirmDataSampler( n_samples=40000, group_size=2)

sample_df = sampler.sample()
for epso in range(200):
    # solver_tag = 1
    loss_fc = pd.DataFrame()
    optimizers = initializer._initialize_optimizers()
    
    path = f'Version2log/DEN_style_output_{today}/eposide{epso}'

    
    sample_df_temp = sampler.update_hatc_from_network(sample_df, models['SDF_model'])
    os.makedirs(path, exist_ok=True)

    sample_df_temp.to_csv(f"{path}/sampling.csv", index = False)
    

    # Train SDF
    if epso == 0:

        sample_df_temp = train_sdf(models['SDF_model'], optimizers['SDF'], path, num_runs=1, market_data = sample_df_temp)
    else:
        sample_df_temp = sdf_predict(sample_df_temp, models['SDF_model'])
    trainingdata_summary(sample_df_temp, path, var_list = ['deltaKF', 'deltaCF', 'deltaHatCF', 'M1'], suffix = '_macro_rational')

    sample_df_temp.to_csv(f"{path}/sampling_sdf.csv", index = False)

    model_shared_before = copy.deepcopy(models['shared_model'])
    
    if (epso) % 5 == 0:
        train_tainmodel_thorough(
            models,
            batch_or_df = sample_df_temp,  # 你原本送进 get_loss 的对象
            steps = 5000,          # 给足内步数；显存够就全量
            base_lr = 1e-3, wd = 1e-6,
            plateau_patience = 600, plateau_tol = 1e-4,
            lbfgs_refine = True, lbfgs_iters = 100, path = path,
        )

        # train_model(sample_df_temp, models, optimizers, schedulers, path, 20, 5000)
    
    bz_valid_array_1 = visualize_model_outputs(models['shared_model'], models['combined_model'], sample_df_temp, path + '/Model', eta = 1)
    bz_valid_array_0 = visualize_model_outputs(models['shared_model'], models['combined_model'], sample_df_temp, path + '/Model', eta = 0)
    
    visualize_policy_outputs( models['Barz_model'], sample_df_temp,path + '/Model','Bar_z')
    visualize_policy_outputs( models['Bari_model'], sample_df_temp,path + '/Model','Bar_i')
    # Data using for 2nd-Stage training of SDF&FC1 should be modified, 1, write a function for sampling part, when I use it I can get extra new entrants 

    simulate_df_temp = simulator.update_hatc_from_network(simulate_df,  models['SDF_model'])
    os.makedirs(path, exist_ok=True)
    # simulate_df_temp.to_csv(f"{path}/simulating_0.csv", index = False)

    simulate_df_temp, marco_df_temp, _ = simulator.update_firm_state_from_network(simulate_df_temp, models, device=cst.DEVICE)
    distribution_b_plot(simulate_df_temp[simulate_df_temp.t == 't'], 'b', path, num = 10)
    
    # df.to_csv(f"{path}/simulating_uncleaned.csv", index = False)
    simulate_df_temp.to_csv(f"{path}/simulating.csv", index = False)

    trainingdata_summary(simulate_df_temp, path, var_list = ['b', 'bp'], suffix = '_leverage')
    
    

    # marco_df_FC2 = train_fc2(model_fc2,  path, market_data = marco_df_temp)
    
    # FC2 Start
    
    
    # 3.1 训练 Hatc / LnK 两套 Ridge
    # ridge_kf, scaler, r2_kf = fit_ridge_from_df(marco_df_temp, target="LnK")       # kf
    # ridge_cf, _,   r2_cf = fit_ridge_from_df(marco_df_temp, target="Hatc")         # cf
    
    # FC2_convergence.append([r2_cf, r2_kf])
    # df_conv = pd.DataFrame(FC2_convergence, columns=["R2_Hatc", "R2_LnK"])
    # df_conv.to_csv(f"{path}/FC2_convergence.csv", index = False)

    # # 3.2 组合系数到 Torch 模型
    # model_fc2 = MomentRidgeTorch(
    #     coef_cf=ridge_cf.coef_.astype(np.float32),
    #     bias_cf=ridge_cf.intercept_.astype(np.float32),
    #     coef_kf=ridge_kf.coef_.astype(np.float32),
    #     bias_kf=ridge_kf.intercept_.astype(np.float32)
    # )
    

    # model_fc2.eval()
    
    # model_fc2.to(device)



    ###############################################
    # trainingdata_summary(marco_df_temp, path, var_list = ['deltaK', 'deltaC'], suffix = '_macro_realized')
    

    # 执行训练
    # if solver_tag == 1 :
    #     print("solver == 1")
    #     marco_df_temp = solver.assign_sdf_mean_std(marco_df_temp, 'Hatcf')
    
    #     x_grid = np.linspace(marco_df_temp['x'].min(), marco_df_temp['x'].max(), solver.nx)
    #     c_grid = np.linspace(marco_df_temp['Hatc'].min(), marco_df_temp['Hatc'].max(), solver.nc)
        
    #     sdf_table = solver.create_sdf_lookup_table(x_points=x_grid, c_points=c_grid)
    #     print("get the sdf table shape: ", sdf_table.shape)
    # ###########################
    marco_df_temp.to_csv(f"{path}/simulating_marco.csv", index = False)
    convergence_result = plot_metrics(marco_df_temp, path)
    # models['SDF_model'].FC1 = FC1_network_knl(6).to(cst.DEVICE)
    if epso == 0:
        model_fc1_c = MLP_FC(4)
        model_fc1_k = MLP_FC(4)
        # MLPNet(4) FC1_network_knl(4)
        models['SDF_model'].FC1_C = model_fc1_c.to(device)
        models['SDF_model'].FC1_K = model_fc1_k.to(device)
    loss_df_FC1, market_data = train_fc1(path, models['SDF_model'], market_data=marco_df_temp)
    market_data.to_csv(f"{path}/After_FC1_Training.csv", index = False)


    
    Convergence.append(convergence_result)
    con_df = pd.DataFrame(Convergence)  # 正确方式
    con_df.to_csv(f"{path}/simulating_convergence.csv", index = False)
    loss_fc = pd.concat([loss_fc,loss_df_FC1], ignore_index = True)
    loss_fc.to_csv(f"{path}/loss_Fc1.csv", index = False)

    
    # get loss distribution
    # *************** #
    sampler = FirmDataSampler( n_samples=40000, group_size=2, check_loss = True)

    sample_df_loss = sampler.sample()

    sample_df_temp_loss = sampler.update_hatc_from_network(sample_df_loss, models['SDF_model'])

    # params = update_frobenius_param_dict_from_fcmodel(model_fc1, sample_df_temp)
    # solver, _ = test_sdf_eigen_solver(params, path)

    # model_sdf = Table_SDF_Frobenius(solver)


    sample_df_temp_loss.to_csv(f"{path}/sampling_loss_dist.csv", index = False)


    # sample_df_temp = train_sdf(model_sdf, optimizers['SDF'], path, market_data = sample_df_temp)
    sample_df_temp_loss = sdf_predict(sample_df_temp_loss, models['SDF_model'])


    sample_df_temp_loss.to_csv(f"{path}/sampling_sdf_loss_dist.csv", index = False)

    company_data_record = sample_df_temp_loss.copy()

    all_columns = [col.name for col in cst.ColumnsCom]

    # 将缺失列补上并填 0
    for col in all_columns:
        if col not in company_data_record.columns:
            company_data_record[col] = 0

    # 可选：确保列顺序一致
    value_name_list = ['PI','P0','Q','bp0','bpI']
    value_loss_name_dict = {'PI':None,'P0':None,'Q':None,'bp0':None,'bpI':None}
    policy_name_list = ['bp0','bpI']

    loss_log = []
    gradient_info_all = []

    loss_distribution = company_data_record[
                ['path', 'x','b','z','ETA','M1','M2','i']
            ]



    # print('Check: >>>>>> \n',sub_company.dtypes)

    data_tensor = torch.tensor(company_data_record.loc[:, [key.name for key in cst.ColumnsCom]].values, dtype=torch.float32).to(cst.DEVICE)

    M1 = torch.tensor(company_data_record.iloc[1::3]['M1'].values, dtype=torch.float32).to(cst.DEVICE)
    M2 = torch.tensor(company_data_record.iloc[2::3]['M2'].values, dtype=torch.float32).to(cst.DEVICE)

    tag = 1 
    out_put_sdf = tag, M1, M2

    loss_com, loss_tensor = get_loss(
        data_tensor,
        models,
        out_put_sdf,
        train=True
    )

    lossQ, lossP0, lossPI, lossBarz, lossBari, L_Q, L_Q1, L_Q_b0, L_Q_b1, L_p_0 ,L_FOC_p_0, L_p_I, L_FOC_p_I = loss_com

    loss_Q_tensor, loss_P0_tensor, loss_PI_tensor, loss_FOC_P0_tensor, loss_FOC_PI_tensor,P,bar_i, P0, PI = loss_tensor

    loss_distribution.loc[(loss_distribution[['M1','M2']].isna().all(axis=1)), 'loss_Q'] = loss_Q_tensor.cpu().numpy().tolist()
    loss_distribution.loc[(loss_distribution[['M1','M2']].isna().all(axis=1)), 'loss_P0'] = loss_P0_tensor.cpu().numpy().tolist()
    loss_distribution.loc[(loss_distribution[['M1','M2']].isna().all(axis=1)), 'loss_PI'] = loss_PI_tensor.cpu().numpy().tolist()
    loss_distribution.loc[(loss_distribution[['M1','M2']].isna().all(axis=1)), 'loss_FOC_P0'] = loss_FOC_P0_tensor.cpu().numpy().tolist()
    loss_distribution.loc[(loss_distribution[['M1','M2']].isna().all(axis=1)), 'loss_FOC_PI'] = loss_FOC_PI_tensor.cpu().numpy().tolist()
    loss_distribution[ 'P'] = P.cpu().numpy().tolist()
    loss_distribution[ 'bar_i'] = bar_i.cpu().numpy().tolist()
    loss_distribution[ 'PI'] = PI.cpu().numpy().tolist()
    loss_distribution[ 'P0'] = P0.cpu().numpy().tolist()
    loss_distribution.to_csv(f"{path}/loss_distribution.csv", index=False)
    

        



