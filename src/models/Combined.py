import torch
import torch.nn as nn
import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
from src.common.utils import StepFunction
from configs.const import Config
cst = Config()

class Network3_P0(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super(Network3_P0, self).__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, output_size)
        self.relu = nn.ReLU()
        self.sigmoid = nn.Sigmoid()
        self.tanh = nn.Tanh()
        self.mish = nn.Mish()

    
    def forward(self, x):

        out = self.relu(self.fc1(x))
        out = self.fc2(out)
        out = self.relu(out)
        out = cst.PBOUNDARY - out

        return out

    
class Network4_PI(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super(Network4_PI, self).__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, output_size)
        self.relu = nn.ReLU()
        self.sigmoid = nn.Sigmoid()
        self.tanh = nn.Tanh()
        self.elu = nn.ELU()

    
    def forward(self, x):

        out = self.relu(self.fc1(x))
        out = self.fc2(out)
        out = self.relu(out)
        out = cst.PBOUNDARY - out

        return out

# Combined model
class CombinedModel(nn.Module):
    def __init__(self,  input_sizeP0, input_sizePI,hidden_sizeP0 ,hidden_sizePI, output_size):
        super(CombinedModel, self).__init__()
        self.step= StepFunction()

        self.networkP0 = Network3_P0(input_sizeP0,hidden_sizeP0, output_size)
        self.networkPI = Network4_PI(input_sizePI, hidden_sizePI, output_size)
        self.relu = nn.ReLU()
    

    def forward(self, inputs):
        #x1=inputsM
        
        b_index = cst.SIMMODEL.b.value
        z_index = cst.SIMMODEL.z.value
        eta_index = cst.SIMMODEL.ETA.value
        i_index = cst.SIMMODEL.i.value
        x_index = cst.SIMMODEL.x.value
        c_index = cst.SIMMODEL.Hatcf.value
        k_index = cst.SIMMODEL.LnKF.value
        

        x2=inputs[:,[b_index,z_index,eta_index,x_index,c_index]].clone() # Q P0 bp 
        x3=inputs.clone() # PI (b,z,eta,i,x,c,k) bpI


        P0 = self.networkP0(x2) #(b,z,eta,x,c) P0 5
        PI = self.networkPI(x3) #(b,z,eta,i,x,c,k) PI 7

        bar_i = self.step(self.relu(PI-P0)) # indicator function for investment decision
        
        return P0, PI, bar_i