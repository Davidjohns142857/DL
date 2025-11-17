# simulation_run.py
import torch
import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
from configs.const import Config
from src.data.simulation import simulate_state
from src.data.utils import generate_unique_company_id
from src.data.company import Company
from src.data.market import Market
cst = Config()

def initial_simulation(all_companies, active_companies, num_companies, market, market_tensor):
    '''
    num_companies : number of companies
    company_tensor : all info of company # [tensor(z, eta, i, ip, k, b, x, x_1, c_1, k_1, cf, kf, Q, P0, PI, bp0, bpI, bar_i, PI2, bar_z, Phat, P, pi, b, Q_prime, cashflow),]
    market_tensor : all info of market [tensor(x, x_1, c_1, k_1, cf, kf, c, k),]

    '''

    # Generate a set of random numbers to represent the initial companies in the market and their proportion of the total market capital.

    random_tensor = torch.rand(num_companies, device=cst.DEVICE) + 1
    random_tensor /= random_tensor.sum()
    
    

    for i in range(num_companies):
        company_id = generate_unique_company_id()
        ek = random_tensor[i]*torch.exp(market_tensor[-1])

        new_company = Company(company_id, entry_time = 0 , entry_k = ek ) # K: K not lnK
        current_data = new_company.get_current_data()

        new_company.record_data(current_data)
        new_company.entry_time = -1

        active_companies[company_id] = new_company

    market.record_market_data(market_tensor)
    return active_companies, market

def initialize_simulation(device, num_companies=cst.INITIALCOMNUM):
    """Initialize simulation environment with market and active companies."""
    all_companies = {}
    active_companies = {}
    market = Market()
    
    # Market initialization
    market_tensor_length = len(cst.MarketColumns.__members__)
    market_tensor_ini = torch.zeros(market_tensor_length, device=device)
    indices = [0, 1, 4, 5, 6, 7]
    values = torch.tensor([-3.6, -3.5, -0.8, 5, -0.8, 5], device=device)
    market_tensor_ini[indices] = values

    active_companies_last, market_last = initial_simulation(
        all_companies, active_companies, num_companies, market, market_tensor_ini
    ) 
    
    # Clone last market state
    last_row_update = market_last.market_data_history[-1].detach().requires_grad_().clone()
    market = Market()
    market.market_data_history = last_row_update.unsqueeze(0)
    market.data_extra_record = None
    
    active_companies = {}
    for company_id, company in active_companies_last.items():
        last_row_com_update = company.data_history[-1].detach().requires_grad_().clone()
        company.data_history = last_row_com_update.unsqueeze(0).detach()
        company.data_extra_record = None
        active_companies[company_id] = company
    
    return market, active_companies
def run_simulation(device, model_shared, model_com, model_fc, model_sdf, today, epoch_out=0, T=64, market = None, active_companies = None, path = "check"):
    """Run a single epoch of the simulation."""
    
    if market is None and active_companies is None:
        market, active_companies = initialize_simulation(device)
    path = f'DEN_style_output_{today}/{epoch_out}/' if path == "check" else path
    print(f"Epoch {epoch_out} (T = 0) Active Company number: ", len(active_companies))
    
    market_data_record, company_data_record, market_last, active_companies_last, stop_t = simulate_state(
        market, active_companies, model_shared, model_com, model_fc, model_sdf,
        path, T
    )
    
    print(f"Last stop t:", stop_t)
    
    return market_data_record, company_data_record, market_last, active_companies_last, stop_t, path
