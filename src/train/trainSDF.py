import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
from src.log.resultvisual import plot_time_series
from src.loss.CustomLoss01_v0 import SDFloss
from src.data.market import Market
from src.data.datagenerator import run_simulation
from configs.const import Config
from matplotlib.ticker import FuncFormatter
from src.models.utils import save_model
from sklearn.preprocessing import StandardScaler
from torch.utils.data import TensorDataset, DataLoader
# === 全局配置 ===
cst = Config()
device = cst.DEVICE

def train_sdf_once(run_id, inputs_sdf, model_sdf, optimizer, num_epochs=100, lr=0.0001):
    """单轮训练：生成模拟数据 + 拟合 (hatc, lnk)"""
    
    loss_sdf_list = []
    group_size = 3
    num_units = len(inputs_sdf) // group_size
    feature_dim = inputs_sdf.shape[1]
    optimizer = optim.Adam(model_sdf.parameters(), lr=1e-3, weight_decay = 1e-3)

    data_tensor = inputs_sdf.view(num_units, group_size, feature_dim)  # (num_units, 3, feature_dim)
    dataset = TensorDataset(data_tensor)
    dataloader_sdf = DataLoader(dataset, batch_size = min(512, num_units), shuffle=True)
    
    for epoch in range(num_epochs):
        loss_sdf_batch = []
        for (batch_X,) in dataloader_sdf:
            batch_size = batch_X.size(0)
            feature_dim = batch_X.size(2)
            batch_X_flat = batch_X.view(batch_size * 3, feature_dim)

            optimizer.zero_grad()
            loss_sdf = SDFloss(model_sdf(batch_X_flat))


            # if torch.isnan(loss_sdf).any():
            #     print(f"NaN encountered at epoch {epoch}, stopping training.")
            #     break

            loss_sdf.backward()

            # # 👇 插入：监控每个参数的梯度 L2 范数
            # if loss_sdf.item() > 10:
            #     for name, param in model_sdf.named_parameters():
            #         if param.grad is not None:
            #             grad_norm = param.grad.data.norm(2).item()
            #             print(f"Epoch {epoch} | Param: {name:<40} | Grad L2 norm: {grad_norm:.6f}")
            #         else:
            #             print(f"Epoch {epoch} | Param: {name:<40} | Grad is None")

            optimizer.step()
            loss_sdf_batch.append(loss_sdf.item())
        
                    
        
        loss_sdf_list.append(sum(loss_sdf_batch)/ (len(loss_sdf_batch)+1))
        
        print(f"Epoch {epoch}, SDF Loss: {sum(loss_sdf_batch)/ (len(loss_sdf_batch)+1): .4f}")
    
    
    if loss_sdf_list[-1] > 10:
        optimizer = optim.Adam(model_sdf.parameters(), lr=1e-2, weight_decay = 1e-3)
        for epoch in range(200):
            loss_sdf_batch = []
            for (batch_X,) in dataloader_sdf:
                batch_size = batch_X.size(0)
                feature_dim = batch_X.size(2)
                batch_X_flat = batch_X.view(batch_size * 3, feature_dim)

                optimizer.zero_grad()
                loss_sdf = SDFloss(model_sdf(batch_X_flat))


                # if torch.isnan(loss_sdf).any():
                #     print(f"NaN encountered at epoch {epoch}, stopping training.")
                #     break

                loss_sdf.backward()

                # # 👇 插入：监控每个参数的梯度 L2 范数
                # for name, param in model_sdf.named_parameters():
                #     if param.grad is not None:
                #         grad_norm = param.grad.data.norm(2).item()
                #         print(f"Epoch {epoch} | Param: {name:<40} | Grad L2 norm: {grad_norm:.6f}")
                #     else:
                #         print(f"Epoch {epoch} | Param: {name:<40} | Grad is None")

                optimizer.step()
                loss_sdf_batch.append(loss_sdf.item())
            loss_sdf_list.append(sum(loss_sdf_batch)/ (len(loss_sdf_batch)+1))
            print(f"Extra Epoch {epoch}, SDF Loss: {sum(loss_sdf_batch)/ (len(loss_sdf_batch)+1): .4f}")
            if loss_sdf_list[-1] < 1:
                break

    return loss_sdf_list

def sdf_predict(market_data_record, model_sdf):


    inputs_sdf = torch.tensor(market_data_record[[member.name for member in cst.SDFMODEL]].values, device=device, dtype=torch.float32)

     # 推理阶段
    model_sdf.eval()
    with torch.no_grad():
        w, m1, m2, *_ = model_sdf(inputs_sdf)

    pred_df = market_data_record.copy()
    if  isinstance(w, int):
        pred_df['W'] = None
    else :
        w_1, w_2, w_3 = w
        pred_df.loc[::3, 'W'] = w_1.cpu().numpy()
        pred_df.loc[1::3, 'W'] = w_2.cpu().numpy()
        pred_df.loc[2::3, 'W'] = w_3.cpu().numpy()
    m1_np = np.nan_to_num(m1.cpu().numpy(), nan=0.98)
    m2_np = np.nan_to_num(m2.cpu().numpy(), nan=0.98)

    pred_df.loc[1::3, 'M1'] = m1_np
    pred_df.loc[2::3, 'M2'] = m2_np

    return pred_df



def plot_loss(loss_list, path):
    os.makedirs(path, exist_ok=True)

    # === 转换为 NumPy 数组 ===
    loss_array = np.array(loss_list)  # shape: [n_iter]

    # === 创建单个子图 ===
    fig, ax = plt.subplots(1, 1, figsize=(16, 6), dpi=100)
    formatter = FuncFormatter(lambda x, _: f'{x:.4g}')  # 4 位有效数字格式器

    # === 画 Loss 曲线 ===
    ax.plot(loss_array, label=r"$\mathcal{L}_{SDF}$", color='tab:blue')
    ax.set_title("Loss of $SDF$")
    ax.set_xlabel("Iterations")
    ax.set_ylabel("Loss")
    ax.legend(loc="upper right")
    ax.grid(False)
    ax.yaxis.set_major_formatter(formatter)

    # === 保存图像 ===
    plt.tight_layout()
    plt.savefig(f'{path}/loss_curve_SDF.png')
    plt.close()


def train_sdf( model_sdf, optimizer, path, num_runs=2, num_epochs=100, lr=0.001, market_data = None):
    """主入口"""

    loss_list = []
    if market_data is None:
        print("None Market Data...")
        return 0

    
    sdf_list = ['x', 'Hatcf', 'LnKF']
    
    scaler_sdf = StandardScaler()
    scaler_sdf.fit_transform(market_data[sdf_list])
    sdf_mean_tensor = torch.tensor(
    scaler_sdf.mean_, dtype=torch.float32, device=cst.DEVICE
    )
    sdf_std_tensor = torch.tensor(
        scaler_sdf.scale_, dtype=torch.float32, device=cst.DEVICE
    )
    # model_sdf.update_standardizer(sdf_mean_tensor, sdf_std_tensor)
    


    inputs_sdf = torch.tensor(market_data[[member.name for member in cst.SDFMODEL]].values, device=device, dtype=torch.float32)
    

    for i in range(num_runs):

            
        loss_sdf = train_sdf_once(
            i,inputs_sdf, model_sdf,optimizer,
            num_epochs=num_epochs, lr=lr
        )

        loss_list.extend(loss_sdf)
        print(f"Run {i} done. Final loss sdf: {sum(loss_sdf)/(len(loss_sdf)):.4f}")

    model_tag = "SDF"
    
    plot_loss(loss_list, f"{path}/{model_tag}")
    save_model(model_sdf, f"{path}/{model_tag}", model_tag, 'Pretrained')
    market_data = sdf_predict(market_data, model_sdf)
    return market_data

