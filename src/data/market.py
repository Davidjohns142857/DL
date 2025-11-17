import torch
import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
from configs.const import Config
cst = Config()
class Market:
    """
    A class to simulate the overall market environment, track market data, and update its state based on individual company data.

    The Market class tracks aggregated market data over multiple periods by processing data from individual companies.
    It updates the market state based on stochastic processes, records the market’s data history, and computes key variables
    such as consumption and capital at the market level.

    Attributes:
        market_data_history (list): A list that stores the market's aggregated data for each period in the shape [data_extra_record_t]{1:T}.
        data_extra_record (list): A list to store additional processed data for the current period in the shape [3, var_num], where `3` represents three periods: [t, t+1, t+2] respectively..


    Methods:
        calculate_market_data(market_data, company_data):
            Aggregates individual company data to compute market-level data for each period.
            Returns the updated market data tensors.

        update_state(state_t_1):
            Updates the market state for the next period based on the previous state and stochastic factors, including
            variables like consumption and capital.

        record_market_data(market_data):
            Appends the provided market data to the market's historical data.

        get_current_data():
            Retrieves the current state of the market. If historical data exists, updates the state based on the most recent data.
    """
    def __init__(self):
        self.market_data_history = None  # Initialize with None (will be a tensor later)
        self.data_extra_record = None  # Initialize with None (will be a tensor later)
        self.nobankruptcy = 0


    def calculate_market_data(self, market_data, company_data):

        reshaped_tensor = company_data.view(int(company_data.size(0) / 3), 3, company_data.size(1)).permute(1, 0, 2)

        # Instead of using a list, initialize an empty tensor for market_data_update
        market_data_update = None

        # processed_data : tensor(z, eta, i, ip, k, b, x, x_1, c_1, k_1, cf, kf, Q, P0, PI, bp0, bpI, bar_i, PI2, bar_z, Phat, P, pi, bp, Q_prime, cashflow), size(num*3, 26)
        for i in range(3):
            lnk = torch.log(torch.sum(reshaped_tensor[i][:, [cst.ColumnsCom.K.value]], dim=0) + 1e-4)
            C = torch.sum(reshaped_tensor[i][:, [cst.ColumnsCom.Y.value]] - reshaped_tensor[i][:, [cst.ColumnsCom.PHI.value]] - reshaped_tensor[i][:, [cst.ColumnsCom.I.value]], dim=0)
            C = torch.clamp(C, min=1e-4)
            b_m1 = torch.mean(reshaped_tensor[i][:, [cst.ColumnsCom.b.value]], dim=0)
            b_m2 = torch.mean(reshaped_tensor[i][:, [cst.ColumnsCom.b.value]] ** 2, dim=0)
            if (C < 0).any():
                print("C 包含负值")
            if (C == 0).any():
                print("C 包含零")
            hatc = torch.log(C) - lnk
            
            market_data[i, cst.MarketColumns.Hatc.value] = hatc
            market_data[i, cst.MarketColumns.LnK.value] = lnk
            
            market_data[i, cst.MarketColumns.b_m1.value] = b_m1
            market_data[i, cst.MarketColumns.b_m2.value] = b_m2

            new_data = market_data[i, :].unsqueeze(0)
            if market_data_update is None:
                market_data_update = new_data
            else :
                market_data_update = torch.cat((market_data_update, new_data), dim=0)

        return market_data_update # list [tensor(x, x_1, c_1, k_1, cf, kf, c, k),]

    def update_state(self, state_t_1):

        x_t_1 = state_t_1[0,cst.MarketColumns.x.value]
        c_t_1 = state_t_1[0,cst.MarketColumns.Hatc.value]
        k_t_1 = state_t_1[0,cst.MarketColumns.LnK.value]

# =============================================================================
#         update random part
# =============================================================================
        x_t = (1 - cst.RHO_X) * cst.XBAR + cst.RHO_X * x_t_1 + cst.SIGMA_X * torch.randn(1)[0]
        
        state_t = torch.zeros_like(state_t_1, device=cst.DEVICE)
        
        state_t[0,cst.MarketColumns.x.value] = x_t
        state_t[0,cst.MarketColumns.x_1.value] = x_t_1
        state_t[0,cst.MarketColumns.Hatc_1.value] = c_t_1
        state_t[0,cst.MarketColumns.LnK_1.value] = k_t_1
        return state_t


    def record_market_data(self, market_data):
        if self.market_data_history is None:

            self.market_data_history = market_data.unsqueeze(0)  # Add a new dimension for time axis
        else:
            self.market_data_history = torch.cat((self.market_data_history, market_data), dim=0)


    def get_current_data(self):

        if self.market_data_history is not None:

            last_data = self.market_data_history[0].unsqueeze(0).clone()


            self.data_extra_record = None
            self.data_extra_record = last_data.clone() 


            data = self.update_state(last_data)



            self.data_extra_record = torch.cat((self.data_extra_record, data), dim=0)

            data1 = self.update_state(last_data)
            self.data_extra_record = torch.cat((self.data_extra_record, data1), dim=0)

        return self.data_extra_record
