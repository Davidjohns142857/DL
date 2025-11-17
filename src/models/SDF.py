import torch
import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
from src.common.utils import get_rows, Standardize
from configs.const import Config
from src.models.AdditionBlock import ResidualBlock
import torch.nn as nn
import torch.nn.functional as F
cst = Config()
def smooth_clamp_inf(y: torch.Tensor,
                     L: float = 0.8,
                     U: float = 1.5,
                     k: float = 20.0) -> torch.Tensor:
    y = y.to(torch.get_default_dtype())
    α = torch.sigmoid(k * (y - L))
    β = torch.sigmoid(k * (U - y))
    return (1 - α) * β * L + α * β * y + α * (1 - β) * U

class Constant_SDF:
    def __init__(self):
        self.beta = cst.BETA
        self.gamma = cst.GAMMA
    def eval(self):
        self.training = False
    def __call__(self, x):
        return self.forward(x)
    def forward(self,x):
        row1, row2, row3 = get_rows(x)
        # x =  batch_inputsM
        # x = inputsM
        # out = tagout
        k_index = cst.SDFMODEL.LnKF.value
        c_index = cst.SDFMODEL.Hatcf.value
        x1 = x[row1]  # (ln K', ln(C'/K'), x') 
        x2 = x[row2]  # (ln K', ln(C'/K'), x')  
        x3 = x[row3]  # (ln K'', ln(C''/K''), x'')  
  
        c1 = x1[:, c_index]  
        c2 = x2[:, c_index]  
        c3 = x3[:, c_index]  

        

        k2 = x2[:, k_index]  
        k3 = x3[:, k_index]  

        
        # M1 = torch.log(torch.exp(k2 + c2)) - torch.log(torch.exp(k1 + c1))
        # M2 = torch.log(torch.exp(k3 + c3)) - torch.log(torch.exp(k1 + c1))
        
        M1 = self.beta * torch.exp(c2-c1) * torch.exp(c1 - c2)
        M2 = self.beta * torch.exp(c3-c1) * torch.exp(c1 - c3)
        
        
        tag = 1
        return tag, M1,M2
    
class Simple_SDF:
    def __init__(self, beta):
        self.beta = cst.BETA
        self.gamma = cst.GAMMA
    def eval(self):
        self.training = False
    def __call__(self, x):
        return self.forward(x)
    def forward(self,x):
        row1, row2, row3 = get_rows(x)
        # x =  batch_inputsM
        # x = inputsM
        # out = tagout
        k_index = cst.SDFMODEL.LnKF.value
        c_index = cst.SDFMODEL.Hatcf.value
        x1 = x[row1]  # (ln K', ln(C'/K'), x') 
        x2 = x[row2]  # (ln K', ln(C'/K'), x')  
        x3 = x[row3]  # (ln K'', ln(C''/K''), x'')  
  
        c1 = x1[:, c_index]  
        c2 = x2[:, c_index]  
        c3 = x3[:, c_index]  

        

        k2 = x2[:, k_index]  
        k3 = x3[:, k_index]  

        
        # M1 = torch.log(torch.exp(k2 + c2)) - torch.log(torch.exp(k1 + c1))
        # M2 = torch.log(torch.exp(k3 + c3)) - torch.log(torch.exp(k1 + c1))
        
        M1 = self.beta * torch.exp(c2-c1) ** ( - self.gamma)
        M2 = self.beta * torch.exp(c3-c1) ** ( - self.gamma)
        
        
        tag = 1
        return tag, M1,M2
    
class Network1_SDF(nn.Module):
    def __init__(self, input_size, hidden_size, output_size, FC1_K = None, FC1_C = None,num_blocks=2, initial = True):
        super().__init__()
        self.output_layer = nn.Linear(hidden_size, output_size)
        self.beta = cst.BETA
        self.gamma = cst.GAMMA
        self.kappa = cst.KAPPA
        self.sigma = cst.SIGMA
        self.mish = nn.Mish()
        self.relu = nn.ReLU()
        self.linear = nn.Linear(input_size, hidden_size)
        self.standardize = Standardize(input_size)
        self.initial = initial
        self.softplus = nn.Softplus()

        self.FC1_K = FC1_K
        self.FC1_C = FC1_C


    def forward(self, x):
        # x1     = x[:, cst.FCMODEL.x.value]        # x_{t+1}
        # x_1    = x[:, cst.FCMODEL.x_1.value]      # x_t
        # hatc_1 = x[:, cst.FCMODEL.Hatc_1.value]   # c_t
        # lnk_1  = x[:, cst.FCMODEL.LnK_1.value]    # lnK_t
        cf1, kf1 = x[::3, cst.SDFMODEL.Hatcf.value], x[::3, cst.SDFMODEL.LnKF.value]
        if self.FC1_C is None:
            xck_1 = x[::3, [cst.SDFMODEL.x.value, cst.SDFMODEL.Hatcf.value, cst.SDFMODEL.LnKF.value]]
            cf2, kf2 = x[::3, cst.SDFMODEL.Hatcf.value], x[::3, cst.SDFMODEL.LnKF.value]
            cf3, kf3 = x[::3, cst.SDFMODEL.Hatcf.value], x[::3, cst.SDFMODEL.LnKF.value]
        else :
            xck_1 = x[::3, [cst.SDFMODEL.x.value, cst.SDFMODEL.Hatcf.value, cst.SDFMODEL.LnKF.value]]
            x_fc2 = torch.cat((x[1::3, [cst.SDFMODEL.x.value]], xck_1), dim=1)  # now [batch, input_size+2]
            x_fc3 = torch.cat((x[2::3, [cst.SDFMODEL.x.value]], xck_1), dim=1)  # now [batch, input_size+2]
            
            if self.initial :
                cf2 = self.FC1_C(x_fc2)
            
                cf3 = self.FC1_C(x_fc3)

                kf2 = self.FC1_K(x_fc2)
                
                kf3 = self.FC1_K(x_fc3)
            
            else :
                cf2_std = self.FC1_C(x_fc2)
                cf2 = self.FC1_C.inverse_transform(cf2_std).squeeze(0) 
            
                cf3_std = self.FC1_C(x_fc3)
                cf3 = self.FC1_C.inverse_transform(cf3_std).squeeze(0) 
                
                kf2_std = self.FC1_K(x_fc2)
                kf2 = self.FC1_K.inverse_transform(kf2_std).squeeze(0) 
                
                kf3_std = self.FC1_K(x_fc3)
                kf3 = self.FC1_K.inverse_transform(kf3_std).squeeze(0) 
            
            
        x_mod2 = torch.cat((x[1::3, [cst.SDFMODEL.x.value]], cf2.unsqueeze(1), kf2.unsqueeze(1)), dim=1)  # now [batch, input_size+2]
        x_mod3 = torch.cat((x[2::3, [cst.SDFMODEL.x.value]], cf3.unsqueeze(1), kf3.unsqueeze(1)), dim=1) 

        # x1 = self.norm1(xck_1)  # 初始的 Batch Normalization
        xck_1 = self.standardize(xck_1)
        out1 = self.linear(xck_1)
        out1 = self.mish(out1)
        out1 = self.output_layer(out1)
        out1 = self.softplus(out1)
        # out = self.linear(x)
        exp_x1 = torch.exp(cf1)
        out1 = exp_x1 + out1.squeeze(1) + 1e-3
        
        
        # x2 = self.norm1(x_mod2)  # 初始的 Batch Normalization
        x_mod2 = self.standardize(x_mod2)
        out2 = self.linear(x_mod2)
        out2 = self.mish(out2)
        out2 = self.output_layer(out2)
        out2 = self.softplus(out2)
        exp_x2 = torch.exp(cf2)
        out2 = exp_x2 + out2.squeeze(1) + 1e-3
        
        
        
        # x3 = self.norm1(x_mod3)  # 初始的 Batch Normalization
        x_mod3 = self.standardize(x_mod3)
        out3 = self.linear(x_mod3)
        out3 = self.mish(out3)
        out3 = self.output_layer(out3)
        out3 = self.softplus(out3)
        exp_x3 = torch.exp(cf3)
        out3 = exp_x3 + out3.squeeze(1) + 1e-3
        
        out = out1, out2, out3
        
        kf = kf1, kf2, kf3
        cf = cf1, cf2, cf3
        
    
        M1, M2 = self.get_M(cf, kf, out, self.beta, self.gamma, self.kappa, self.sigma)
        

        return out, M1, M2, kf, cf
    
        
    def update_standardizer(self, mean, std):
        self.standardize.update_params(mean, std)
  
    # Function to get the M(S,S') and M(S,S'')  
    def get_M(self, cf, kf, out, beta, gamma, kappa, sigma):  
        #out = self.fc2(self.relu(self.fc1(x)))  # Ensure you use the correct forward pass  
        # x =  batch_inputsM
        # x = inputsM
        # out = tagout

        out1, out2, out3 = out
  
        k1, k2, k3 = kf
        c1, c2, c3 = cf
        w1 = out1
        w2 = out2
        w3 = out3
        eps = 1e-3
        # tmp = torch.pow(torch.tensor(beta), torch.tensor(kappa))
        denom = (w1 - torch.exp(c1)).clamp_min(eps)
        ratio2 = (w2 / denom).clamp_min(eps)
        ratio3 = (w3 / denom).clamp_min(eps)

        tmp = beta ** kappa
        M1  = torch.exp((k2 - k1)*(-gamma) - kappa/sigma*(c2 - c1)) * torch.pow(ratio2, kappa - 1) * tmp
        M2  = torch.exp((k3 - k1)*(-gamma) - kappa/sigma*(c3 - c1)) * torch.pow(ratio3, kappa - 1) * tmp

        # M1 = torch.clamp(M1, max=1.5, min = 0.5)
        # M2 = torch.clamp(M2, max=1.5, min = 0.5)
        # M1 = smooth_clamp_inf(M1, L=0.5, U=1.5, k=20.0)
        # M2 = smooth_clamp_inf(M2, L=0.5, U=1.5, k=20.0)
        return M1, M2

import numpy as np

class Table_SDF_Frobenius:
    def __init__(self, calculator):
        """
        sdf_array: shape 为 [nx, nc, nv] 的 NumPy 数组，对应每个 (x, c, v) 三维点的 SDF 值
        calculator: 一个提供 lookup_sdf_grid 函数、x_grid, c_grid, v_weights 等的对象
        """
        self.calculator = calculator
        self.training = False  # 模拟 eval 模式
    
    def eval(self):
        self.training = False
    
    def __call__(self, x):
        return self.forward(x)
    
    def forward(self, x):
        row1, row2, row3 = get_rows(x)
        x1 = x[row1]
        x2 = x[row2]
        x3 = x[row3]

        hatc_1 = x1[:, cst.SDFMODEL.Hatcf.value]
        hatc_2 = x2[:, cst.SDFMODEL.Hatcf.value]
        hatc_3 = x3[:, cst.SDFMODEL.Hatcf.value]
        
        x_state_2 = x2[:, cst.SDFMODEL.x.value]
        x_state_1 = x1[:, cst.SDFMODEL.x.value]
        x_state_3 = x3[:, cst.SDFMODEL.x.value]

        M1 = self.lookup_sdf_tensor(x_state_1, hatc_1, x_state_2, hatc_2)
        M2 = self.lookup_sdf_tensor(x_state_1, hatc_1, x_state_3, hatc_3)

        tag = 1
        return tag, M1.to(cst.DEVICE), M2.to(cst.DEVICE)

    def lookup_sdf_tensor(self, x_state_1, hatc_1, x_state_2, hatc_2):

        x_t = x_state_1.cpu().numpy()
        x_tp1 = x_state_2.cpu().numpy()
        c_t = hatc_1.cpu().numpy()
        c_tp1 = hatc_2.cpu().numpy()
        
        results = []
        for i in range(len(x_t)):
            results.append(self.calculator.lookup_sdf(x_t[i], c_t[i], x_tp1[i], c_tp1[i]))
        sdf_tensor = torch.tensor(results, dtype=torch.float32).to(cst.DEVICE)
        return sdf_tensor
