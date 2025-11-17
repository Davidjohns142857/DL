import torch
import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
from configs.const import Config
from src.data.__init__ import Initialization
class Company:
    """
    A class to simulate the behavior and state of a company in a market environment.

    The Company class tracks a company's unique identifier, entry time, and initial capital. It maintains a history of the company's state data over multiple periods and provides methods to update the company's state based on market dynamics, including random factors and capital adjustments.

    Attributes:
        company_id (str): A unique identifier for the company.
        entry_time (int): The time the company entered the market.
        entry_k (tensor float): The initial capital of the company.
        bankrupt_time (None or int): The time the company went bankrupt, or None if the company is still active.
        data_history (list): A list that stores the company's state data over each period in the shape [data_extra_record_t]{1:T}
        data_extra_record (list): A list to store the company's state data for the current period in the shape [3, var_num], where `3` represents three periods: [t, t+1, t+2] respectively.

    Methods:
        initialize_company_data():
            Initializes the company's data by generating a tensor representing its initial state.

        record_data(data_tensor):
            Appends the provided data tensor to the company's history.

        update_state(state_t_1):
            Updates the company's state for the next period based on the previous state, random factors, and capital adjustments.

        get_current_data():
            Retrieves the current state of the company. If the company has a history, updates the state based on the most recent data; otherwise, initializes the data.
    """
    def __init__(self, company_id, entry_time, entry_k, entry_z = None, entry_i = None):
        self.company_id = company_id          # Unique identifier for the company
        self.entry_time = entry_time          # The time the company entered the market
        self.entry_k = entry_k                # The original capital of the company
        self.entry_z = entry_z                # The original shock of the company
        self.entry_i = entry_i                # The original shock of the company
        self.bankrupt_time = None             # The time the company went bankrupt (None if not bankrupt)
        self.data_history = None              # Initialize with None (will be a tensor later)
        self.data_extra_record = None         # Initialize with None (will be a tensor later)
        self.cst = Config()
        self.Initialization = Initialization
        self.FirstStepVar = [self.cst.ColumnsCom.z.value, self.cst.ColumnsCom.ETA.value, self.cst.ColumnsCom.i.value, self.cst.ColumnsCom.i_PRIME.value, self.cst.ColumnsCom.K.value, self.cst.ColumnsCom.b.value]
    def initialize_company_data(self):
        # Define a function to initialize new company data
        

        init = self.Initialization(K = self.entry_k,  z = self.entry_z, i = self.entry_i)


        data = init.get_initialization_tensor()

        return data

    def record_data(self, data_tensor):
        # Use torch.cat to append new data to data_history
        if self.data_history is None:

            # Initialize data_history with the first data_tensor
            self.data_history = data_tensor  # Add a new dimension for time axis
        else:
            # Concatenate along the first dimension (time axis)
            self.data_history = torch.cat((self.data_history, data_tensor), dim=0)

    def update_state(self, state_t_1):
        # update random part and capital

        z_t_1 = state_t_1[0,self.cst.ColumnsCom.z.value]
        K_t_1 = state_t_1[0,self.cst.ColumnsCom.K.value]
        bp_t_1 = state_t_1[0,self.cst.ColumnsCom.bp.value]
        bar_i_t_1 = state_t_1[0,self.cst.ColumnsCom.BAR_i.value]
        # processed_data : tensor(z, eta, i, ip, K, b, x, x_1, hatc_1, lnk_1, hatcf, lnkf, Q, P0, PI, bp0, bpI, bar_i, PI2, bar_z, Phat, P, pi, bp, Q_prime, cashflow), size(num*3, 26)

# =============================================================================
#         update random part
# =============================================================================

        z_t = (1 - self.cst.RHO_Z) * self.cst.ZBAR + self.cst.RHO_Z * z_t_1 + self.cst.SIGMA_Z * torch.randn(1, device = self.cst.DEVICE)[0]

        probabilities = torch.tensor([self.cst.ZETA, 1 - self.cst.ZETA], device =  self.cst.DEVICE)
        eta_number = torch.multinomial(probabilities, 1)
        eta_number.to( self.cst.DEVICE)
        choices = torch.tensor([1, 0], device =  self.cst.DEVICE)
        eta_t = choices[eta_number][0]

        ip_t = torch.rand(1, device =  self.cst.DEVICE)[0] * self.cst.i_threshold
        i_t = torch.rand(1)[0] * self.cst.i_threshold

# =============================================================================
#         update capital
# =============================================================================

        k_t = torch.where(bar_i_t_1 < 0.005, K_t_1, self.cst.G * K_t_1)
        state_t = torch.zeros_like(state_t_1, device=self.cst.DEVICE)
        values_dict = {
                            self.cst.ColumnsCom.z: z_t,
                            self.cst.ColumnsCom.ETA: eta_t,
                            self.cst.ColumnsCom.i: i_t,
                            self.cst.ColumnsCom.i_PRIME: ip_t,
                            self.cst.ColumnsCom.K: k_t,
                            self.cst.ColumnsCom.b: bp_t_1
                        }


        for key, value in values_dict.items():
            state_t[0, key.value] = value.to(self.cst.DEVICE)
            
        
        return state_t

    def get_current_data(self, entry = 0):
        if self.data_history is not None:

            last_data = self.data_history[0,:].unsqueeze(0)

            # Create an empty tensor for data_extra_record if not already initialized
            self.data_extra_record = None
            self.data_extra_record = last_data


            # Update state and add to extra record
            data = self.update_state(last_data)

            self.data_extra_record = torch.cat((self.data_extra_record, data), dim=0)

            data1 = self.update_state(last_data)
            self.data_extra_record = torch.cat((self.data_extra_record, data1), dim=0)

            return self.data_extra_record # Return the updated data (full size instead of  6-dim [3,6])

        else:
            if entry == 1:
                return None
            else:
                data = self.initialize_company_data()
                return data.unsqueeze(0)

