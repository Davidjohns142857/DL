import torch
import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
import src.loss.CustomLossQ_v4 as clQ
import src.loss.CustomLossP0_v3 as clP0
import src.loss.CustomLossPI_v3 as clPI
from src.loss.PolicyLoss import BarzLoss, BariLoss
from configs.const import Config
from src.common.utils import Cal_Phats  
import torch.nn as nn
cst = Config()
def get_loss(data_tensor, models, out_put_sdf,  train = True):
    '''
    data_tensor : tensor(z, eta, i, ip, k, b, x, x_1, c_1, k_1), size(num*3, 10)
    companies states:
        b : 5,
        z : 0,
        eta : 1,
        i : 2,
        x : 6,
        hatcf : 11,
        lnkf : 12,
        ip : 3

    '''
# =============================================================================
#   FC part
# =============================================================================
    shared_model, combined_model, model_sdf =  models['shared_model'], models['combined_model'], models['SDF_model']
    

# =============================================================================
#   SDF part
# =============================================================================

    # model_sdf.eval()
    # with torch.no_grad():
    #     sdf_var = Config.sdf_model_input_var()
    #     out_put_sdf  = model_sdf(data_tensor[:,sdf_var])
    #     print()
    #     # _, M1, M2 = out_put_sdf
    #     # print(f"M1 - min: {M1.min().item():.4f}, "
    #     #     f"max: {M1.max().item():.4f}, "
    #     #     f"mean: {M1.mean().item():.4f}, "
    #     #     f"std: {M1.std().item():.4f}")


# =============================================================================
#   combined network part
# =============================================================================
    sim_var = Config.sim_model_input_var()
    
    batch_inputs_1 = data_tensor[::3, sim_var]  # 选取每个三元组的第一个

    # 前向传播，得到策略输出
    _, bp0_1, bpI_1 = shared_model(batch_inputs_1)
    *_, bar_i_1 = combined_model(batch_inputs_1)

    # 使用clone构建新的data_tensor用于梯度追踪
    batch_inputs = data_tensor[:, sim_var].clone()

    # 更新 b 列（列索引为 SIMMODEL.b.value == 0）
    updated_b = bpI_1 * bar_i_1 + bp0_1 * (1 - bar_i_1)


    # 安全地赋值，避免中断计算图
    batch_inputs[1::3, cst.SIMMODEL.b.value] = updated_b.detach().squeeze(1) * batch_inputs[1::3, cst.SIMMODEL.ETA.value] + batch_inputs[::3, cst.SIMMODEL.b.value] * (1 - batch_inputs[1::3, cst.SIMMODEL.ETA.value])
    batch_inputs[2::3, cst.SIMMODEL.b.value] = updated_b.detach().squeeze(1) * batch_inputs[2::3, cst.SIMMODEL.ETA.value] + batch_inputs[::3, cst.SIMMODEL.b.value] * (1 - batch_inputs[2::3, cst.SIMMODEL.ETA.value])
    
    batch_inputs_policy = batch_inputs[:, Config.policy_model_input_var()].clone()


    P0, PI, bar_i = combined_model(batch_inputs)

    
    Phats = Cal_Phats(batch_inputs, combined_model)
    bar_z, Phat, P = Phats
    
    

    Q, bp0, bpI = shared_model(batch_inputs)

    K = data_tensor[:,cst.ColumnsCom.K.value]
    


    





# =============================================================================
#   loss part
# =============================================================================
    if train:
        Phats = bar_z.squeeze(1), Phat, P.squeeze(1)
        outputs_1 = Q, P0, PI, Phats, bp0, bpI, bar_i

        lossQ , L_Q, L_Q1, L_Q_b0, L_Q_b1, loss_Q_tensor = clQ.custom_lossQ(batch_inputs, outputs_1, K, shared_model, combined_model, out_put_sdf, cst.DELTA,cst.PHI) # inputs,i_prime,  outputs, model, out_put_sdf, delta,phi

        adj_weight = 1

        lossP0, L_p_0 ,L_FOC_p_0, loss_P0_tensor, loss_FOC_P0_tensor  = clP0.custom_lossp0(batch_inputs, adj_weight, outputs_1,shared_model, combined_model, out_put_sdf,  cst.TAU,cst.DELTA,cst.G,cst.KAPPA_B,cst.KAPPA_E) # inputs, adj_weight , outputs,model, out_put_sdf, tau,delta,g,kappab,kappae)

        lossPI , L_p_I, L_FOC_p_I, loss_PI_tensor, loss_FOC_PI_tensor  = clPI.custom_losspi(batch_inputs, outputs_1, out_put_sdf, shared_model, combined_model, cst.TAU,cst.DELTA,cst.G,cst.KAPPA_B,cst.KAPPA_E) # inputs,i_prime,  outputs, out_put_sdf, model, tau,delta,g,kappab,kappae inputs, i_prime, adj_weight , outputs,shared_model,model_phat, out_put_sdf, tau,delta,g,kappab,kappae
        i_index = cst.SIMMODEL.i.value

        # 假设 batch_inputs 是一个形状为 [batch_size, 7] 的张量
        # 取除了 i 以外的列
        
        # lossBarz = BarzLoss(models['Barz_model'], batch_inputs_policy ,data_tensor[:,[cst.ColumnsCom.z.value]], bar_z.detach())
        # lossBari = BariLoss(models['Bari_model'], batch_inputs_policy ,data_tensor[:,[cst.ColumnsCom.i.value]], bar_i.detach())
        
        lossBarz = None
        lossBari = None

        loss_com = lossQ , lossP0, lossPI, lossBarz, lossBari, L_Q, L_Q1, L_Q_b0, L_Q_b1, L_p_0 ,L_FOC_p_0, L_p_I, L_FOC_p_I
        
        loss_tensor = loss_Q_tensor.detach(), loss_P0_tensor.detach(), loss_PI_tensor.detach(),loss_FOC_P0_tensor.detach(), loss_FOC_PI_tensor.detach(),  P.squeeze(1).detach(), bar_i.squeeze(1).detach(),P0.squeeze(1).detach(), PI.squeeze(1).detach()


    else :
        loss_com = None
        loss_tensor = None
    
    return loss_com, loss_tensor



def get_pretrained_loss(sub_company, sub_PQ_data, shared_model, combined_model, train=True):
    """
    输入:
        sub_company: 包含 ColumnsCom 和目标值（P0, PI, P, Q, bp0, bpI）
        sub_market: 保留输入，暂不使用
        模型: shared_model, combined_model, fc_model, model_sdf
        train: 默认为 True

    输出:
        loss_total: 所有部分 MSE loss 加总
        loss_dict: 各部分 loss 组成的字典
    """

    # === 数据准备 ===

    data_tensor = torch.tensor(sub_company[[key.name for key in cst.ColumnsCom]].values,
                               dtype=torch.float32).to(cst.DEVICE)

    # === Combined 模型输出 ===
    sim_var = Config.sim_model_input_var()
    batch_inputs = data_tensor[:, sim_var]

    PQ_input = torch.tensor(sub_PQ_data[[key.name for key in cst.SIMMODEL]].values,
                               dtype=torch.float32).to(cst.DEVICE)
    P0_pred, PI_pred, bar_i_pred = combined_model(batch_inputs)

    # === Phats 输出 ===
    Phats = Cal_Phats(batch_inputs, combined_model)
    bar_z, Phat, P_pred = Phats

    # === Shared 模型输出 ===
    _, bp0_pred, bpI_pred = shared_model(batch_inputs)
    
    Q_pred, *_ = shared_model(PQ_input)

    # === 目标变量 ===
    to_device = lambda col: torch.tensor(sub_company[col].values, dtype=torch.float32).to(cst.DEVICE)

    to_devicePQ = lambda col: torch.tensor(sub_PQ_data[col].values, dtype=torch.float32).to(cst.DEVICE)
    target_P0 = to_device('P0')
    target_PI = to_device('PI')
    target_P  = to_device('P')
    target_Q  = to_devicePQ('Q')
    target_bp0 = to_device('bp0')
    target_bpI = to_device('bpI')

    # === Loss 计算 ===
    mse = nn.MSELoss()

    loss_P0 = mse(P0_pred.squeeze(), target_P0)
    loss_PI = mse(PI_pred.squeeze(), target_PI)
    loss_P  = mse(P_pred.squeeze(),  target_P)
    loss_Q  = mse(Q_pred.squeeze(),  target_Q)
    loss_bp0 = mse(bp0_pred.squeeze(), target_bp0)
    loss_bpI = mse(bpI_pred.squeeze(), target_bpI)

    loss_total = loss_P0 + loss_PI + loss_P + loss_Q + loss_bp0 + loss_bpI

    # === 结构化输出 ===
    loss_dict = {
        'loss_P0': loss_P0.item(),
        'loss_PI': loss_PI.item(),
        'loss_P': loss_P.item(),
        'loss_Q': loss_Q.item(),
        'loss_bp0': loss_bp0.item(),
        'loss_bpI': loss_bpI.item(),
        'loss_total': loss_total.item()
    }


    return loss_total, loss_dict
