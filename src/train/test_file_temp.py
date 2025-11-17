import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
from src.models.__init__ import ModelInitializer
from src.data.datagenerator import run_simulation
import torch
import warnings
from datetime import datetime 
from src.models.SDF import Table_SDF_Frobenius, Simple_SDF
from src.log.resultvisual import plot_time_series, plot_distributions,visualize_model_outputs
warnings.filterwarnings("ignore")
import pandas as pd
import numpy as np
from src.common.utils import update_frobenius_param_dict_from_fcmodel
from src.models.sdf_calculator import SDFCalculator
from src.models.frobenius_solver import RecursiveUtilitySolver, computer_solver
from configs.const import Config
from src.train.tainModel import train_model
from src.train.trainFC2 import train_fc2
from src.train.trainFC1 import train_fc1
from src.train.trainSDF import train_sdf
from src.train.pretrain import pretrain_model
import warnings
from scipy.stats import gamma
from src.models.FC import FC1_network, FC2_network
from src.data.samplingprocess import FirmDataSampler
warnings.filterwarnings("ignore")
today = datetime.today().strftime('%Y_%m_%d_%H_%M')
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
initializer = ModelInitializer("configs/model_configure4.json", device)
cst = Config()


models = initializer.models
optimizers = initializer.optimizers
schedulers = initializer.schedulers

model_sdf = models['SDF_model']
model_com = models['combined_model']
model_fc1 = models['FC1_model']
model_fc2 = models['FC2_model']
model_shared = models['shared_model']

path = 'Version2log/temp_check'
sample_df_temp = pd.read_csv(f"Version2log/DEN_style_output_2025_06_04_11_00/eposide0/sampling.csv")


# 加载保存的参数
model_path = "Version2log/DEN_style_output_2025_06_04_11_00/eposide0/SDF/SDF_parameters_epoch_Pretrained.pth"
state_dict = torch.load(model_path, map_location='cuda' if torch.cuda.is_available() else 'cpu')

# 将参数加载进模型
model_sdf.load_state_dict(state_dict)

sample_df_temp = train_sdf(model_sdf, optimizers['SDF'], path, market_data = sample_df_temp)



# DL_Stage5/Version2log/DEN_style_output_2025_06_04_11_00/eposide0/SDF/SDF_parameters_epoch_Pretrained.pth
# head -n 1000 Version2log/DEN_style_output_2025_06_03_20_55/eposide19/simulating.csv > Version2log/DEN_style_output_2025_06_03_20_55/eposide19/temp_preview.csv