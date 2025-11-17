import torch
import random
import numpy as np
import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
from configs.const import Config
from src.common.utils import Cal_Phats
import uuid


cst = Config()

def set_random_seed(seed):
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def generate_unique_company_id():

    
    return str(uuid.uuid4())


def pi_func(b, z, k, x):
    result = (torch.exp(x + z) - cst.DELTA) * k - b * k + (- cst.TAU) * torch.relu(torch.exp(x + z) - cst.DELTA - b) * k

    return result



def CF_P_func(pi, eta, Q_prime, Q, i, bar_i, k):

    x = torch.where(
        i * bar_i.squeeze(1) > 0,
        pi - i * k + eta * ((1 - cst.KAPPA_B) * cst.G * Q_prime.squeeze(1) - Q.squeeze(1)) * k,
        pi + eta * ((1 - cst.KAPPA_B) * Q_prime.squeeze(1) - Q.squeeze(1)) * k
    )


    return (1 + cst.KAPPA_E * cst.CHI(x)) * x


def CF_Q_func(b, z, bar_z, k, x):
    return torch.where(
        b > 0,
        b * (1 - bar_z) * k + cst.PHI * (1 - cst.DELTA + torch.exp(x + z) * bar_z) * k,
        torch.zeros_like(b) * (1 - bar_z) * k + cst.PHI * (1 - cst.DELTA + torch.exp(x + z) * bar_z) * k
    )
    


def get_state_function(data_tensor, market_data, shared_model, combined_model, fc_model, model_sdf, train = True, eval = False):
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
    # data_tensor, market_data, combined_model, fc_model, model_sdf = data_tensor, market_tensor, model_com, model_fc, model_sdf
# =============================================================================
#   FC part
# =============================================================================
    with torch.no_grad():
        # print(data_tensor[:,[6,7,8,9]])
        cf, kf = fc_model(data_tensor[:,Config.company_market_var()])

        mcf, mkf = fc_model(market_data[:,Config.market_company_var()])
    

    data_tensor[:,[cst.ColumnsCom.Hatcf.value]] = cf.unsqueeze(1)
    data_tensor[:,[cst.ColumnsCom.LnKF.value]] = kf.unsqueeze(1)
    
    market_data[:,[cst.MarketColumns.Hatcf.value]] = mcf.unsqueeze(1)
    market_data[:,[cst.MarketColumns.LnKF.value]] = mkf.unsqueeze(1)




# =============================================================================
#   combined network part
# =============================================================================
# TODO: Add a tensor to mark entry [1, 0, 0] or [0, 0, 0]

    batch_inputs = data_tensor[:,Config.sim_model_input_var()]

    # model_phat.eval()
    P0, PI, bar_i = combined_model(batch_inputs)
    
    Phats = Cal_Phats(batch_inputs, combined_model)
    bar_z, Phat, P = Phats
    
    '''
    add some noise to bp at traning step 
    '''
    if eval:

        Q, bp0, bpI = shared_model(batch_inputs)
        
    else:
        Q, bp0_ori, bpI_ori = shared_model(batch_inputs)
        # 定义 0.03 概率取 1 的二值张量
        prob_tensor_bp0 = torch.bernoulli(torch.full(bp0_ori.size(), 0.1, device=cst.DEVICE))  # 二值张量
        prob_tensor_bpI = torch.bernoulli(torch.full(bpI_ori.size(), 0.1, device=cst.DEVICE))  # 二值张量

        # 生成随机噪声
        random_noise = torch.randn(bp0_ori.size(), device=cst.DEVICE) * prob_tensor_bp0 * 3 # 对应元素相乘
        bp0 = bp0_ori + torch.abs(random_noise)

        random_noise_I = torch.randn(bpI_ori.size(), device=cst.DEVICE) * prob_tensor_bpI * 3  # 对应元素相乘
        bpI = bpI_ori + torch.abs(random_noise)
    
    bp = bpI * bar_i + bp0 * (1 - bar_i)


    # with torch.no_grad():
    #     Phats = model_phat(combined_tensor[:,[5,0,1,6,11,12]].clone())
        

    # z_bar_1,_,_ =
    # tag = z_bar_1.detach().numpy()
    pi = pi_func(data_tensor[:,cst.ColumnsCom.b.value], data_tensor[:,cst.ColumnsCom.z.value], data_tensor[:,cst.ColumnsCom.K.value], data_tensor[:,cst.ColumnsCom.x.value])


    
    
    

    Q_prime = shared_model.networkQ(torch.cat((bp,data_tensor[:,cst.Q_model_input_var],cf.unsqueeze(1)),dim = 1))

    entry_mark = data_tensor[:,[cst.ColumnsCom.ENTRY_MARK.value]]
    K = data_tensor[:,[cst.ColumnsCom.K.value]]

    Y = torch.exp(data_tensor[:,[cst.ColumnsCom.z.value]] + data_tensor[:,[cst.ColumnsCom.x.value]]) * K

    PHI = (1-cst.PHI)*(1+torch.exp(data_tensor[:,[cst.ColumnsCom.z.value]] + data_tensor[:,[cst.ColumnsCom.x.value]])) * K * bar_z

    I = (1 - bar_z) * bar_i * (1-entry_mark) * K * data_tensor[:,[cst.ColumnsCom.i.value]]  - (1-entry_mark) * bar_z * K + (1-entry_mark) * cst.DELTA * K + entry_mark * K * data_tensor[:,[cst.ColumnsCom.i.value]]

    processed_data = torch.cat((Q, P0, PI, bp0, bpI, bar_i, bar_z, Phat, P,pi.unsqueeze(1),bp,Q_prime, K, Y, PHI, I), dim=1)
    
    data_tensor[:,cst.com_update_var] = processed_data



    return data_tensor, market_data


def identify_bankrupt_companies(processed_data):
    
    bankrupt_indices = (processed_data[:,cst.ColumnsCom.BAR_z.value] > 0.008).nonzero(as_tuple=True)[0].tolist()
    return bankrupt_indices


def compute_and_insert_sdf(df, sdf_model):
    df = df.copy()
    M1_list = []
    M2_list = []

    for _, group in df.groupby('path'):
        group = group.sort_values(by='t')  # 保证是 t-1, t, t+1 的顺序
        if len(group) != 3:
            # 跳过异常情况
            M1_list.extend([np.nan] * len(group))
            M2_list.extend([np.nan] * len(group))
            continue

        # === 构造输入 ===
        x_tensor = torch.tensor(group[[e.name for e in Config.SDFMODEL]].values, dtype=torch.float32)

        # === 调用模型 ===
        _, M1, M2 = sdf_model(x_tensor)

        # === 构建新列：按你要求分别保存 M1 到第2行、M2 到第3行 ===
        m1_group = [np.nan, M1.item(), np.nan]
        m2_group = [np.nan, np.nan, M2.item()]
        M1_list.extend(m1_group)
        M2_list.extend(m2_group)

    # 写入 DataFrame
    df['M1'] = M1_list
    df['M2'] = M2_list
    return df