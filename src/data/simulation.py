import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
import pandas as pd
from tqdm import tqdm
import torch
from src.data.market import Market
from src.data.company import Company
from configs.const import Config
import random
import numpy as np
from src.data.utils import pi_func, generate_unique_company_id, get_state_function
cst = Config()

def check_market_status(copied_companies, copied_market):
    # check growth of hatc
    hatc = copied_market.data_extra_record[:, cst.MarketColumns.Hatc.value]
    if torch.abs((hatc[2]-hatc[0])/hatc[0]) > cst.MAXHATCGrowth or torch.abs((hatc[2]-hatc[0])/hatc[0]) < cst.MINHATCGrowth or torch.abs((hatc[1]-hatc[0])/hatc[0]) > cst.MAXHATCGrowth or torch.abs((hatc[1]-hatc[0])/hatc[0]) < cst.MINHATCGrowth:
        print(f"Market growth rate {torch.abs((hatc[2]-hatc[0])/hatc[0]):.3f} {torch.abs((hatc[1]-hatc[0])/hatc[0]):.3f} is too high or too low")
        return 1
        
    # check alive companies
    if len(copied_companies) > cst.MAXCOMPANYNUM : 
        print("Company number is too high")
        return 3
    
    # check no bankrupt periods
    if copied_market.nobankruptcy > cst.MAXNOBANKRUPTCY:
        print("No bankrupt periods is too high")
        copied_market.nobankruptcy = 0
        return 4
    
    if  len(copied_companies) < cst.MINCOMPANYNUM:
        print("Company number is too low")
        return 2
    return 0
    pass

def restore_market_state(copied_companies, copied_market, market_restore_status):
    del_list = []
    if market_restore_status <= 2:
        for company_id, company in copied_companies.items():
            if len(company.data_history) >= 6:
                company.data_history = company.data_history[-6:-3]
                if np.random.rand() > 0.5:
                    company.data_history[:, cst.ColumnsCom.bp0.value] = 0
                    company.data_history[:, cst.ColumnsCom.bpI.value] = 0
                    company.data_history[:, cst.ColumnsCom.bp.value] = 0
                    company.data_history[:, cst.ColumnsCom.b.value] = 0
            else:
                del_list.append(company_id)
        copied_market.market_data_history = copied_market.market_data_history[-6:-3]
        for company_id in del_list:
            del copied_companies[company_id]  # 从活跃公司列表中移除
        return copied_companies, copied_market
    elif market_restore_status > 2:
        for company_id, company in copied_companies.items():
            if len(company.data_history) >= 6:
                company.data_history = company.data_history[-6:-3]
                if np.random.rand() > 0.5:
                    company.data_history[:, cst.ColumnsCom.bp0.value] = 10
                    company.data_history[:, cst.ColumnsCom.bpI.value] = 10
                    company.data_history[:, cst.ColumnsCom.bp.value] = 10
                    company.data_history[:, cst.ColumnsCom.b.value] = 1
            else:
                del_list.append(company_id)

        copied_market.market_data_history = copied_market.market_data_history[-6:-3]
        for company_id in del_list:
            del copied_companies[company_id]  # 从活跃公司列表中移除
        return copied_companies, copied_market

# TODO: 人为设定，公司死光就从上一期重新开始
def simulate_state(market, active_companies, model_shared, model_com, model_fc, model_sdf, path, T=70, seed = 42):
    os.makedirs(path, exist_ok=True)
    print("Make dirs:", path)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    copied_companies = active_companies
    last_row_update = market.market_data_history[-1].detach().requires_grad_().clone()
    copied_market = Market()
    copied_market.market_data_history = last_row_update.unsqueeze(0)
    copied_market.data_extra_record = None

    company_data_record = pd.DataFrame()
    market_data_record = pd.DataFrame()
    stop_t = 0

    restore_tag = 0

    

    for t in tqdm(range(T)):


        # 2. Get current market data
        market_data = copied_market.get_current_data()  # [tensor(x, x_1, c_1, k_1), ]
        data_tensor = None
        
        # 3. Add new entrants to the market
 
        k_bar = torch.exp(market_data[0,cst.MarketColumns.LnK.value]) / torch.tensor(len(copied_companies), device=market_data.device, requires_grad=False)
        num_new_companies = cst.NEWENTRANTS
        
        new_com_list = []


        for _ in range(num_new_companies):
            new_z = torch.rand(1, device=cst.DEVICE)
            pi_new = pi_func(0, new_z, k_bar, market_data[-1,cst.MarketColumns.x.value])
            e = torch.rand(1, device=cst.DEVICE) * cst.i_threshold
            entry_k = k_bar + pi_new - e * k_bar

            if entry_k > 0:
                company_id = generate_unique_company_id()

                new_company = Company(company_id, entry_time=t, entry_k=entry_k, entry_z=new_z, entry_i=e)
                current_data = new_company.get_current_data()

                new_company.record_data(current_data)
                new_company.entry_time = t-1
                copied_companies[company_id] = new_company
                new_com_list.append(company_id)
            else:
                pass

        # 4. Collect data of all active companies
        company_ids = []
        last_act = len(copied_companies)

        for company_id, company in copied_companies.items():
            current_data = company.get_current_data()  # size [tensor(z, eta, i, ip, k, b),]
            com_cols = Config.company_market_var()
            mar_cols = Config.market_company_var()

            if company_id in new_com_list:
                entry_mark = torch.tensor([1,0,0], device=cst.DEVICE)
                
                current_data[:, cst.ColumnsCom.ENTRY_MARK.value] = entry_mark
                current_data[:, com_cols] = market_data[:, mar_cols]
            else:
                entry_mark = torch.tensor([0,0,0], device=cst.DEVICE)
                current_data[:, cst.ColumnsCom.ENTRY_MARK.value] = entry_mark
                current_data[:, com_cols] = market_data[:, mar_cols]

            if data_tensor is None:
                data_tensor = current_data
            else:
                data_tensor = torch.cat([data_tensor, current_data], dim=0)

            company_ids.extend([company_id])

        market_tensor = market_data.clone()


        # 5. Get next state
        # try:
        processed_data, market_processed_data = get_state_function(data_tensor, market_tensor, model_shared, model_com, model_fc, model_sdf, train=False)  # size [num_companies, 6]
        # except Exception as e:
        #     print(f"DEN Error type: {type(e).__name__}")
        #     print(f"DEN Error message: {e}")

        #     market_data_record.to_csv(f'{path}/initial_market_data.csv', index=False)
        #     company_data_record.to_csv(f'{path}/initial_company_data.csv', index=False)
        #     print("Active companies number: ", len(copied_companies))
        #     print("DataTensor: ", data_tensor)
        #     print("MarketTensor: ", market_tensor)

        # 6. Update state data to companies class and delete bankrupt companies
        rows_per_company = 3
        bankrupt_number_0 = 0
        bankrupt_number_1 = 0
        bankrupt_number_2 = 0
        

        for idx, company_id in enumerate(company_ids):
            company = copied_companies[company_id]

            start_idx = idx * rows_per_company
            end_idx = start_idx + rows_per_company

            company_data = processed_data[start_idx:end_idx]

            tempo = company_data.cpu().detach().numpy()
            column_firms_keys = [e.name for e in Config.ColumnsCom]
            tempo_df = pd.DataFrame(tempo, columns=column_firms_keys)
            tempo_df['simulation_tag'] = [1, 2, 1]

            tempo_df['firm_id'] = [company_id] * 3
            tempo_df['t'] = [t-1, t, t]
            tempo_df['t_mark'] = [t, t, t]
            company_data_record = pd.concat([company_data_record, tempo_df], ignore_index=True)

            company.record_data(company_data)

            if company_data[-1, cst.ColumnsCom.BAR_z.value] > 0.008:
                bankrupt_number_2 += 1

            if company_data[1, cst.ColumnsCom.BAR_z.value] > 0.008:
                bankrupt_number_1 += 1
            if company_data[0, cst.ColumnsCom.BAR_z.value] > 0.008:
                bankrupt_number_0 += 1
        if bankrupt_number_1 == 0 and bankrupt_number_2 == 0:
            copied_market.nobankruptcy += 1
        # Check if there are no active companies and reset if so
 
        # 7. Update state data to market class
        real_market_data = copied_market.calculate_market_data(market_processed_data, processed_data)
        

        copied_market.record_market_data(real_market_data)
        
        # list [tensor(x, x_1, c_1, k_1, cf, kf, c, k),]

        market_tempo = real_market_data.cpu().detach().numpy()

        # print("check market data:", market_tempo)
        column_market_keys = [e.name for e in Config.MarketColumns]
        market_tempo_df = pd.DataFrame(market_tempo, columns=column_market_keys)
        market_tempo_df['simulation_tag'] = [1, 2, 1]
        market_tempo_df['t'] = [t-1, t, t]
        market_tempo_df['bankrupt_number'] = [bankrupt_number_0, bankrupt_number_1, bankrupt_number_2]
        market_tempo_df['active_number'] = [last_act, len(copied_companies), len(copied_companies)]
        if t % 10 == 0:
            print("Active Number :",  len(copied_companies))
        market_tempo_df['t_mark'] = [t, t, t]
        market_tempo_df['restore_mark'] = [0, 0, 0]
        market_tempo_df['restore_tag'] = [0, 0, 0]

        # if t > 50:
        #     market_restore_status = check_market_status(copied_companies, copied_market)
        #     if market_restore_status != 0:
        #         restore_tag += 1
        #         print(f"Time {t}, Restore Status {market_restore_status}, Restarting simulation...")
        #         copied_companies, copied_market = restore_market_state(copied_companies, copied_market, market_restore_status)
        
        #         market_tempo_df['restore_tag'] = [restore_tag, restore_tag, restore_tag]
        #         market_tempo_df['restore_mark'] = [market_restore_status, market_restore_status, market_restore_status]
        market_data_record = pd.concat([market_data_record, market_tempo_df], ignore_index=True)
        
        for new_com_id in new_com_list:
            del copied_companies[new_com_id]
        


    market_data_record.to_csv(f'{path}/initial_market_data.csv', index=False)
    company_data_record.to_csv(f'{path}/initial_company_data.csv', index=False)

    return market_data_record, company_data_record, copied_market, copied_companies, stop_t
