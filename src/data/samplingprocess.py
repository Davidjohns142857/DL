import numpy as np
import pandas as pd

import torch
import os
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "./.")))
from configs.const import Config
cst = Config()
from src.models.FC import FC1_network
from src.common.utils import Cal_Phats  
from src.data.utils import generate_unique_company_id
from src.models.DistributionB import FlowSampler
def sample_bz_from_positive_P(bz_array, n_samples):
    if len(bz_array) :
        idx = np.random.choice(len(bz_array), size=n_samples, replace=True)
        return bz_array[idx]
    else :
        return None
def get_hatc_bar(alpha_coeff = None):
    if alpha_coeff is None:
        alpha_coeff = cst.Frobenius_params['alpha_coeff']
    hatc_bar = (alpha_coeff[0] + (alpha_coeff[1] + alpha_coeff[3])* cst.XBAR + alpha_coeff[4] * cst.XBAR**2 )/(1 - alpha_coeff[2] - alpha_coeff[5] * cst.XBAR  )
    return hatc_bar

def compute_deltas(df, c = "C", k = 'K'):
    results = []
    for path_id, group in df.groupby("path"):
        group = group.set_index("t")
        if 't' not in group.index:
            # 没有 t，无法计算 delta，全部填 NaN
            for time_label in group.index:
                results.append({
                    'path': path_id,
                    't': time_label,
                    f'delta{k}': None,
                    'delta{c}': None
                })
            continue

        base_K = group.loc['t', k]
        base_C = group.loc['t', c]

        for time_label in ['t', 't+1', "t+1'"]:
            if time_label in group.index:
                if time_label == 't':
                    deltaK = deltaC = None
                else:
                    deltaK = np.log(group.loc[time_label, k] / base_K)
                    deltaC = np.log(group.loc[time_label, c] / base_C)
                results.append({
                    'path': path_id,
                    't': time_label,
                    f'delta{k}': deltaK,
                    f'delta{c}': deltaC
                })

    delta_df = pd.DataFrame(results)
    merged_df = df.merge(delta_df, on=['path', 't'], how='left')
    return merged_df

class FirmDataSampler:
    def __init__(self, n_samples=100, group_size=10, simulate = False, path = None, check_loss = False, max_b = None):
        self.n_samples = n_samples
        self.group_size = group_size
        self.simulate = simulate
        self.path = path
        self.initial_hatc =  - 2.56
        self.check_loss = check_loss
        self.max_b = None
        self.bz_valid_array_1 = max_b
        self.NewNum = 30
        
    def _initialize_K_from_lnkf(self, lnkf_marco, group_size):
        n_macro = len(lnkf_marco)
        n_samples = n_macro * group_size

        # 1. 每组的总资本量
        K_totals = np.exp(lnkf_marco)  # shape: [n_macro]

        # 2. 为每组生成 group_size 个正权重，并归一化为权重和为1
        random_weights = np.random.rand(n_macro, group_size)
        normalized_weights = random_weights / random_weights.sum(axis=1, keepdims=True)

        # 3. 每组 K_i = weight_i * K_total
        K_groups = normalized_weights * K_totals[:, np.newaxis]  # shape: [n_macro, group_size]

        # 4. 展平为最终的 K 向量
        K_all = K_groups.flatten()  # shape: [n_samples]

        return K_all

    def _sample_initial_state(self):
        """
        采样初始 t 时点的状态，宏观变量 x 为 group_size 个公司共享
        """
        n_macro = self.n_samples // self.group_size
        b = np.random.randint(0, 1001, size=self.n_samples) / 1000.0  # ∈ [0, 1]
        # 2. 设置 4% 的数据为 0
        num_extreme = int(self.n_samples * 0.05)
        indices = np.random.permutation(self.n_samples)

        # 前 4% → 设为 0，后 4% → 设为 1
        b[indices[:num_extreme]] = 0.0
        b[indices[num_extreme:2*num_extreme]] = 1.0
        
            

        z = np.random.normal(cst.ZBAR, (cst.SIGMA_Z)**2/(1-(cst.RHO_Z)**2), self.n_samples)
        ETA = np.random.binomial(1, 0.1, self.n_samples)
        i = np.random.uniform(0, cst.i_threshold, self.n_samples)

        # 宏观变量：仅采样 n_macro 个
        x_macro = np.random.normal(cst.XBAR, (cst.SIGMA_X)**2/(1-(cst.RHO_X)**2), n_macro)
        if self.check_loss :
            
            # 每个维度 50 个点
            n_bins_b = 100
            n_bins_z = 100

            # 生成 [0,1] 上的等间隔点
            b_edges = np.linspace(0, 1, n_bins_b + 1)
            z_edges = np.linspace(-3, 3, n_bins_z + 1)

            # 用 bin 中心点代替
            b_centers = (b_edges[:-1] + b_edges[1:]) / 2
            z_centers = (z_edges[:-1] + z_edges[1:]) / 2

            # 笛卡尔积
            B, Z = np.meshgrid(b_centers, z_centers, indexing='ij')

            # 展平成一维数组
            b = B.ravel()
            z = Z.ravel()
            b = np.repeat(b, self.n_samples // 10000)
            z = np.repeat(z, self.n_samples / 10000)
            x_macro = np.full(n_macro, cst.XBAR)

        
        lnkf_marco =  4 + np.random.normal(0, 0.05, n_macro)
        hatcf_marco =  self.initial_hatc  + np.random.normal(0, 0.0005, n_macro)
        path_marco = np.arange(1, n_macro + 1)
        
        lnkf =  np.repeat(lnkf_marco, self.group_size)
        hatcf = np.repeat(hatcf_marco, self.group_size)
        x = np.repeat(x_macro, self.group_size)
        if self.simulate == True:
            bz_array = None
            ETA = np.random.binomial(1, cst.ZETA, self.n_samples)
            b_list = []
            z_list = []
            for p in range(n_macro):
                z_array = np.random.normal(cst.ZBAR, (cst.SIGMA_Z)**2/(1-(cst.RHO_Z)**2), self.group_size)
                context =  np.concatenate([x[p*self.group_size:(p+1)*self.group_size, None], z_array.reshape(-1, 1)], axis=1)  # (100,2)
                context_tensor = torch.from_numpy(context).float()
                model = FlowSampler(batch_size=self.group_size,  context_dim=context_tensor.shape[1],)
                bsample = model.sample_distribution(context_tensor)
                b_array = bsample.detach().cpu().numpy().flatten()
                # if self.bz_valid_array_1 is not None:
                #     bz_array = sample_bz_from_positive_P(self.bz_valid_array_1, 30)
                # if bz_array is not None:
                #     b_array[: len(bz_array)] = bz_array[:,0]
                #     z_array[: len(bz_array)] = bz_array[:,1]
                b_list.append(b_array)
                z_list.append(z_array)
                
                
                pass
            b = np.concatenate(b_list, axis=0)
            z = np.concatenate(z_list, axis=0)
            



        path = np.repeat(path_marco, self.group_size)
        
        # print('Check b >>>>>> \n', bsamples[0])
        
       
        K_all= self._initialize_K_from_lnkf(lnkf_marco, self.group_size)
        
        
        
        

        return b, z, ETA, i, x, hatcf, lnkf, path, K_all

    def _evolve_state_once(self, b,z , eta, i, x):
        """公司状态从 t 演化到 t+1 的一次更新，x 是 group-wise 的"""
        n_macro = self.n_samples // self.group_size

        # 演化宏观变量：先在 group-level 演化
        x_group = x[::self.group_size]
        rho_x = cst.RHO_X
        sigma_x = cst.SIGMA_X
        x_bar = cst.XBAR
        eps_x = np.random.normal(0, 1, size=n_macro)
        x_group_next = (1 - rho_x) * x_bar + rho_x * x_group + sigma_x * eps_x
        x_next = np.repeat(x_group_next, self.group_size)

        # 其他变量逐公司独立演化
        rho_z = cst.RHO_Z
        sigma_z = cst.SIGMA_Z
        z_bar = cst.ZBAR
        eps_z = np.random.normal(0, 1, size=self.n_samples)
        z_next = (1 - rho_z) * z_bar + rho_z * z + sigma_z * eps_z

        b_next = np.zeros(self.n_samples)
        eta_next = np.random.binomial(1, cst.ZETA, size=self.n_samples)
        i_next = np.random.uniform(0, cst.i_threshold, self.n_samples)

        return  b_next,z_next, eta_next, i_next, x_next
    
    def update_hatc_from_network(self, df, solver, device=cst.DEVICE):
        """
        给定采样后的 DataFrame 和一个神经网络，用网络输出更新每行的 \hat{c}
        要求 network(input_tensor) -> hatc_pred
        """
        # 按照模型所需顺序准备输入变量（例如: x, z, b）
        # x1, x_1, hatc_1, lnk_1
        fc_c, fc_k = solver.FC1_C, solver.FC1_K
        input_cols = ['x', 'Hatcf', 'LnKF']
        
        input_1 = df.loc[::3, ['x', 'Hatcf', 'LnKF']]
        
        input1 = df.loc[1::3, ['x']]
        input2 = df.loc[2::3, ['x']]
        
        input_df1 = pd.concat([input1.reset_index(drop=True), input_1.reset_index(drop=True)], axis=1)
        input_data1 = torch.tensor(input_df1.values, dtype=torch.float32).to(device)
        
        input_df2 = pd.concat([input2.reset_index(drop=True), input_1.reset_index(drop=True)], axis=1)
        input_data2 = torch.tensor(input_df2.values, dtype=torch.float32).to(device)

        # 网络前向预测
        fc_c.eval()
        with torch.no_grad():
            if solver.initial :
                hatc_pred1 = fc_c(input_data1)
                hatc_pred2 = fc_c(input_data2)
                
                kf_pred1 = fc_k(input_data1)
                kf_pred2 = fc_k(input_data2)
            else :
                hatc_pred1 = fc_c(input_data1)
                hatc_pred1 = fc_c.inverse_transform(hatc_pred1).squeeze(0) # 回到原尺度
                hatc_pred2 = fc_c(input_data2)
                hatc_pred2 = fc_c.inverse_transform(hatc_pred2).squeeze(0) # 回到原尺度
                
                kf_pred1 = fc_k(input_data1)
                kf_pred1 = fc_k.inverse_transform(kf_pred1).squeeze(0) # 回到原尺度
                kf_pred2 = fc_k(input_data2)
                kf_pred2 = fc_k.inverse_transform(kf_pred2).squeeze(0) # 回到原尺度

        # 转 numpy
        hatc_pred1 = hatc_pred1.cpu().numpy()
        kf_pred1 = kf_pred1.cpu().numpy()
        hatc_pred2 = hatc_pred2.cpu().numpy()
        kf_pred2 = kf_pred2.cpu().numpy()

        # 写入新的一列或覆盖旧的 Hatcf 列
        df.loc[1::3,'Hatcf'] = hatc_pred1
        df.loc[2::3,'Hatcf'] = hatc_pred2
        df.loc[1::3,'LnKF'] = kf_pred1
        df.loc[2::3,'LnKF'] = kf_pred2
        
        df['CF'] = np.exp(df.Hatcf.values + df.LnKF.values)
        df['KF'] = np.exp(df.LnKF.values)
        
        df.loc[1::3, 'deltaKF'] = np.log(df.loc[1::3, 'KF'].values /df.loc[0::3, 'KF'].values)
        df.loc[2::3, 'deltaKF'] = np.log(df.loc[2::3, 'KF'].values / df.loc[0::3, 'KF'].values)
        
        df.loc[1::3, 'deltaCF'] = np.log(df.loc[1::3, 'CF'].values / df.loc[0::3, 'CF'].values)
        df.loc[2::3, 'deltaCF'] = np.log(df.loc[2::3, 'CF'].values / df.loc[0::3, 'CF'].values)
        
        
        df.loc[1::3, 'deltaHatCF'] = np.log(df.loc[1::3, 'Hatcf'].values / df.loc[0::3, 'Hatcf'].values)
        df.loc[2::3, 'deltaHatCF'] = np.log(df.loc[2::3, 'Hatcf'].values / df.loc[0::3, 'Hatcf'].values)
        
        
        
        

        
        
        self.initial_hatc = (df.loc[1::3, 'Hatcf'].mean() + df.loc[2::3, 'Hatcf'].mean()) / 2
        
        df_temp = df.drop_duplicates(subset = ['t', 'path']).reset_index()
        
        if self.simulate :
            data = []
            new = 0
            for p_i in df_temp.path.values:
                # 提前提取路径和时间条件
                cond_t     = (df_temp.path == p_i) & (df_temp.t == "t")
                cond_tp1   = (df_temp.path == p_i) & (df_temp.t == "t+1")
                cond_tp1p  = (df_temp.path == p_i) & (df_temp.t == "t+1'")

                # 提取数据（注意部分值是 Series，有些取 .values[0]）
                x_t        = df_temp.loc[cond_t, 'x'].values[0]
                hatcf_t    = df_temp.loc[cond_t, 'Hatcf'].values[0]
                lnkf_t     = df_temp.loc[cond_t, 'LnKF'].values[0]
                kf_t       = df_temp.loc[cond_t, 'KF'].values[0] / self.group_size

                x_tp1      = df_temp.loc[cond_tp1, 'x'].values[0]
                hatcf_tp1  = df_temp.loc[cond_tp1, 'Hatcf'].values[0]
                lnkf_tp1   = df_temp.loc[cond_tp1, 'LnKF'].values[0]
                kf_tp1     = df_temp.loc[cond_tp1, 'KF'].values[0] / self.group_size

                x_tp1p     = df_temp.loc[cond_tp1p, 'x'].values[0]
                hatcf_tp1p = df_temp.loc[cond_tp1p, 'Hatcf'].values[0]
                lnkf_tp1p  = df_temp.loc[cond_tp1p, 'LnKF'].values[0]
                kf_tp1p    = df_temp.loc[cond_tp1p, 'KF'].values[0] / self.group_size

                
                for _ in range(self.NewNum):
                    new_z = np.random.normal(cst.ZBAR, (cst.SIGMA_Z)**2/(1-(cst.RHO_Z)**2))
                    # new_z = 2
                    pi_new =  (np.exp(x_tp1 + new_z) - cst.DELTA) - 0 + np.maximum(np.exp(x_tp1 + new_z) - cst.DELTA - 0, 0)
                    e = np.random.uniform(0, cst.i_threshold)
                    entry_k = 1 + pi_new - e 
                    # print(f"pi:{pi_new}, e:{e}")
                    

                    if entry_k > 0:
                        
                        # 公司 ID
                        company_id = generate_unique_company_id()

                        # 写入 data 列表
                        data.append([0, new_z, 0, e, x_t,     hatcf_t,    lnkf_t,    't',    p_i, kf_t,    company_id, 1, 0])
                        data.append([0, new_z, 0, e, x_tp1,   hatcf_tp1,  lnkf_tp1,  't+1',  p_i, kf_tp1,  company_id, 1, 1])
                        data.append([0, new_z, 0, e, x_tp1p,  hatcf_tp1p, lnkf_tp1p, "t+1'", p_i, kf_tp1p, company_id, 1, 0])
                        pass
                    else:
                        pass
                    
                for _ in range(self.NewNum):
                    new_z = np.random.normal(cst.ZBAR, (cst.SIGMA_Z)**2/(1-(cst.RHO_Z)**2))
                    # new_z = 2
                    pi_new =  (np.exp(x_tp1p + new_z) - cst.DELTA) - 0 + np.maximum(np.exp(x_tp1p + new_z) - cst.DELTA - 0, 0) 
                    
                    e = np.random.uniform(0, cst.i_threshold)
                    
                    entry_k = 1 + pi_new - e
                    

                    if entry_k > 0:
                        # print([0, new_z, 0, e,  x_tp1_1[i], None, None,'t+1\'',path[i], lnkf[i], company_id])
                        new += 1
                        company_id = generate_unique_company_id()
                        # 写入 data 列表
                        data.append([0, new_z, 0, e, x_t,     hatcf_t,    lnkf_t,    't',    p_i, kf_t,    company_id, 1, 0])
                        data.append([0, new_z, 0, e, x_tp1,   hatcf_tp1,  lnkf_tp1,  't+1',  p_i, kf_tp1,  company_id, 1, 0])
                        data.append([0, new_z, 0, e, x_tp1p,  hatcf_tp1p, lnkf_tp1p, "t+1'", p_i, kf_tp1p, company_id, 1, 1])
                        pass
                    else:
                        pass
            columns=[col.name for col in cst.SIMMODEL]
            columns_1 = columns + ['t','path','K','ID','Entry', 'Drop']
            new_df = pd.DataFrame(data, columns=columns_1)
            
            df = pd.concat([df, new_df], ignore_index = True)

                
                        
        return df

    def update_firm_state_from_network(self, df, models, device=cst.DEVICE):
        """
        给定采样后的 DataFrame 和一个神经网络，用网络输出更新每行的 \hat{c}
        要求 network(input_tensor) -> hatc_pred
        """
        # 按照模型所需顺序准备输入变量（例如: x, z, b）
        # x1, x_1, hatc_1, lnk_1
        columns = [key.name for key in cst.SIMMODEL]

                
        shared_model, combined_model, model_barz, model_bari =  models['shared_model'], models['combined_model'], models['Barz_model'], models['Bari_model']
        model_barz.eval()
        model_bari.eval()
        shared_model.eval()
        combined_model.eval()
    
     
        data_tensor = torch.tensor(df.loc[:, [key.name for key in cst.SIMMODEL]].values, dtype=torch.float32).to(cst.DEVICE)

        batch_inputs_1 = data_tensor[::3, :]
        i_index = cst.SIMMODEL.i.value

        # 假设 batch_inputs 是一个形状为 [batch_size, 7] 的张量
        # 取除了 i 以外的列
        all_indices = list(range(len(cst.SIMMODEL)))
        all_indices.remove(i_index)

        

        # 前向传播，得到策略输出
        with torch.no_grad():
            _, bp0_1, bpI_1 = shared_model(batch_inputs_1)
            *_, bar_i_1 = combined_model(batch_inputs_1)

            # 使用clone构建新的data_tensor用于梯度追踪
            batch_inputs = data_tensor.clone()

            # 更新 b 列（列索引为 SIMMODEL.b.value == 0）
            updated_b = bpI_1 * bar_i_1 + bp0_1 * (1 - bar_i_1)


            # 安全地赋值，避免中断计算图
            batch_inputs[1::3, cst.SIMMODEL.b.value] = updated_b.squeeze(1) * batch_inputs[1::3, cst.SIMMODEL.ETA.value] + batch_inputs[::3, cst.SIMMODEL.b.value] * (1 - batch_inputs[1::3, cst.SIMMODEL.ETA.value])
            batch_inputs[2::3, cst.SIMMODEL.b.value] = updated_b.squeeze(1) * batch_inputs[2::3, cst.SIMMODEL.ETA.value] + batch_inputs[::3, cst.SIMMODEL.b.value] * (1 - batch_inputs[2::3, cst.SIMMODEL.ETA.value])
            
            batch_inputs_except_i = batch_inputs[:, Config.policy_model_input_var()]


            P0, PI, bar_i = combined_model(batch_inputs)

            
            Phats = Cal_Phats(batch_inputs, combined_model)
            bar_z, Phat, P = Phats

            Q, bp0, bpI = shared_model(batch_inputs)
            
            bar_z_value = model_barz(batch_inputs_except_i.detach())
            bar_i_value = model_bari(batch_inputs_except_i.detach())
        
        df['Q'] = Q.detach().cpu().numpy()
        df['bp0'] = bp0.detach().cpu().numpy()
        df['bpI'] = bpI.detach().cpu().numpy()
        
        df['P0'] = P0.detach().cpu().numpy()
        df['PI'] = PI.detach().cpu().numpy()
        df['Bar_i'] = bar_i.detach().cpu().numpy()
        
        df['P'] = P.detach().cpu().numpy()
        df['Phat'] = Phat.detach().cpu().numpy()
        df['Bar_z'] = bar_z.detach().cpu().numpy()
        
        df['Bar_z_value'] = bar_z_value.detach().cpu().numpy()
        df['Bar_i_value'] = bar_i_value.detach().cpu().numpy()
        
        
        df['b'] = batch_inputs[:, cst.SIMMODEL.b.value].detach().cpu().numpy()
        
        df['bp'] = df['b'] 
        
        df.loc[0::3, 'bp'] = None
        
        df1 = df[df.Drop.notnull()].reset_index(drop = True)
        df2 = df[df.Drop.isnull()].reset_index(drop = True)
        sel1 = df1.iloc[::3]  # 基于位置选
        K_next = sel1['Bar_i'] * cst.G * sel1['K'] + (1 - sel1['Bar_i']) * sel1['K']
        
        df1.loc[1::3, 'K'] = K_next.values
        df1.loc[2::3, 'K'] = K_next.values
        
        se2 = df2.iloc[::3]  # 基于位置选
        K_next = se2['Bar_i'] * cst.G * se2['K'] + (1 - se2['Bar_i']) * se2['K']
        df2.loc[1::3, 'K'] = K_next.values
        df2.loc[2::3, 'K'] = K_next.values
        
        df = pd.concat([df1,df2], ignore_index = True)
        
        df = df[df.Drop != 0].reset_index()
        
        
        
 
        



        # 3. 从原 df 中删除这些行
        
        
        z = df['z']
        x = df['x']
        K = df['K']
        bar_z = df['Bar_z']
        
        
        
        bar_i = df['Bar_i']
        entry_mark = 0
        i = df['i']

        # === 计算 Y ===
        df['Y'] = np.exp(z + x) * K
        
        # np.exp(z + x) - (np.exp(z + x)) * bar_z - (bar_i * i + cst.DELTA)

        # === 计算 PHI ===
        df['PHI'] = (1 - cst.PHI) * (1 + np.exp(z + x)) * K * bar_z

        # === 计算 I ===
        df['I'] =  bar_i *  K * i - bar_z * K + cst.DELTA * K
        
        df['C'] = df['Y'] - df['I'] - df['PHI']
        
        # 2. 用 merge 找出对应 path 和 公司在 t+1 的行
        flagged = df[(df['t'] == 't') & (df['Bar_z'] > 0.5)][['path', 'ID']]
        flagged['Bankrupt'] = 1
        
        to_drop = pd.merge(flagged, df, on = ['path', 'ID'], how ='right')
        
        df_cleaned = to_drop[(to_drop.Bankrupt.isnull()) | ((to_drop.Bankrupt == 1) & (to_drop.t =="t") ) ]
        
        marco_cal = df_cleaned.groupby(['path','t'])[['K','C']].sum().reset_index()
        marco_simu = df_cleaned.groupby(['path','t'])[['x', 'Hatcf', 'LnKF']].mean().reset_index()
        marco = pd.merge(marco_cal, marco_simu, on = ['path','t'])
        marco['LnK'] = np.log(marco['K'].values)
        marco['C'] = marco['C'].clip(lower=0)
        marco['Hatc'] = np.log((marco['C'].values)/marco['K'].values + 1e-5)
        

        marco = marco.sort_values(by=['path', 't'])

        # 标记 t 行，用于后续 merge
        marco_t = marco[marco['t'] == 't'].copy()
        marco_t = marco_t.rename(columns={
            'x': 'x_1', 'LnK': 'LnK_1', 'Hatc': 'Hatc_1', 'Hatcf': 'Hatcf_1', 'LnKF' : 'LnKF_1'
        })

        # 只保留必要列用于 merge
        lag_cols = ['path', 'x_1', 'LnK_1', 'Hatc_1', 'Hatcf_1','LnKF_1']

        # 将 t 行的信息 merge 到 t+1 和 t+1' 上
        marco = marco.merge(marco_t[lag_cols], on='path', how='left')
        marco.loc[marco.t == 't', ['x_1', 'LnK_1', 'Hatc_1', 'Hatcf_1','LnKF_1']] = None
        # 设定分位点列表（0%, 1%, ..., 99%）
        quantiles = np.linspace(0, 1, 100)

        # 对每个 group 计算 b 的分位点，结果为多层索引
        quantile_df = df_cleaned.groupby(['path', 't'])['b'].quantile(quantiles).unstack(level=-1)
        quantile_df.columns = [f"b_q{int(q*100):02d}" for q in quantiles]
        quantile_df = quantile_df.reset_index()
        
        # 对每个 group 计算 z 的分位点，结果为多层索引
        quantile_df_z = df_cleaned.groupby(['path', 't'])['z'].quantile(quantiles).unstack(level=-1)
        quantile_df_z.columns = [f"z_q{int(q*100):02d}" for q in quantiles]
        quantile_df_z = quantile_df_z.reset_index()
        
        
        marco = pd.merge(marco, quantile_df, on = ['path','t'])
        marco = pd.merge(marco, quantile_df_z, on = ['path','t'])
        
        final_marco = compute_deltas(marco)
        
        
        
        


        return df_cleaned, final_marco, df
    
    def sample(self):
        """生成一个三行为一组的采样样本 DataFrame"""
        b_t,z_t, eta_t, i_t, x_t, hatcf, lnkf, path, K_all= self._sample_initial_state()
        b_tp1_1, z_tp1_1, eta_tp1_1, i_tp1_1, x_tp1_1 = self._evolve_state_once(b_t, z_t, eta_t, i_t, x_t)
        b_tp1_2, z_tp1_2, eta_tp1_2, i_tp1_2, x_tp1_2 = self._evolve_state_once(b_t, z_t, eta_t, i_t, x_t)

        data = []
        path_tag = 1
        for i in range(self.n_samples):
            
            id = generate_unique_company_id()
            data.append([b_t[i],z_t[i], eta_t[i], i_t[i],  x_t[i], hatcf[i], lnkf[i], 't', path[i],K_all[i], id, 0])         # t
            data.append([b_tp1_1[i], z_tp1_1[i], eta_tp1_1[i], i_tp1_1[i],  x_tp1_1[i], None, None,'t+1',path[i], 0, id, 0])  # t+1'
            data.append([b_tp1_2[i], z_tp1_2[i], eta_tp1_2[i], i_tp1_2[i],  x_tp1_2[i], None, None,'t+1\'',path[i], 0, id, 0])  # t+1''
            
            
            
            # def add new entrants, 
            
        columns=[col.name for col in cst.SIMMODEL]
        columns_1 = columns + ['t','path','K','ID','Entry']
        df = pd.DataFrame(data, columns=columns_1)
        return df


if __name__ == "__main__": 

    sampler = FirmDataSampler( n_samples=10000, group_size=100)
    sample_df = sampler.sample()

    FC1_network = FC1_network(1, 128, 3)

    sample_df = sampler.update_hatc_from_network(sample_df, FC1_network)
    sample_df.to_csv("sampling.csv", index = False)