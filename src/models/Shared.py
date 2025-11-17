import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
import torch
import torch.nn as nn
from src.common.utils import StepFunction
from configs.const import Config
from src.models.AdditionBlock import ResidualBlock, TanhTo01
cst = Config()



class Network2_Q(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super(Network2_Q, self).__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, output_size)
        self.relu = nn.ReLU()
        self.phi  = cst.PHI
        self.delta = cst.DELTA
        self.sigmoid = nn.Sigmoid()
        self.step= StepFunction()
        self.mish = nn.Mish()
    
    def forward(self, x):
        out = self.relu(self.fc1(x))
        out = self.fc2(out)
        out = self.mish(out)
        out = self.relu(out)
        # out = self.relu(out)

        # print(out_adjusted.size()) # torch.Size([90, 90])
        return out


 
class Network6_bp(nn.Module):
    def __init__(self, input_size, hidden_size, output_size, num_blocks=2):
        super(Network6_bp, self).__init__()
        self.norm1 = nn.InstanceNorm1d(input_size)
        self.bn1 = nn.BatchNorm1d(input_size)
        self.residual_blocks = nn.Sequential(
            *[ResidualBlock(input_size if i == 0 else hidden_size, hidden_size, hidden_size) for i in range(num_blocks)]
        )
        self.output_layer = nn.Linear(hidden_size, output_size)
        self.relu = nn.ReLU()
        self.TanhTo01 = TanhTo01()
        self.coeff = 2 / torch.pi  

    def forward(self, x):
    
        x = self.norm1(x)
        out = self.residual_blocks(x)
        out = self.output_layer(out)
        # out = self.TanhTo01(out)
        out = self.coeff * torch.atan(torch.abs(out))
        return out


class Network7_bpI(nn.Module):
    def __init__(self, input_size, hidden_size, output_size, num_blocks=2):
        super(Network7_bpI, self).__init__()
        self.bn1 = nn.BatchNorm1d(input_size)
        self.norm1 = nn.InstanceNorm1d(input_size)
        self.residual_blocks = nn.Sequential(
            *[ResidualBlock(input_size if i == 0 else hidden_size, hidden_size, hidden_size) for i in range(num_blocks)]
        )
        self.output_layer = nn.Linear(hidden_size, output_size)
        self.relu = nn.ReLU()
        self.TanhTo01 = TanhTo01()
        self.coeff = 2 / torch.pi 

    def forward(self, x):
        
        x = self.norm1(x)
        out = self.residual_blocks(x)
        out = self.output_layer(out)
        out = self.coeff * torch.atan(torch.abs(out))
        # out = self.TanhTo01(out)
        return out


class SharedModel(nn.Module):
    def __init__(self,  input_sizeQ,input_sizebp0, input_sizebpI, hidden_sizeQ,hidden_sizebp0, hidden_sizebpI, output_size):
        super(SharedModel, self).__init__()
        self.step= StepFunction()
        #self.network1 = Network1_SDF(input_size1, hidden_size1, output_size2)
        # 5 7 8
        self.networkQ = Network2_Q(input_sizeQ, hidden_sizeQ, output_size)
        self.networkbp0 = Network6_bp(input_sizebp0, hidden_sizebp0, output_size)
        self.networkbpI = Network7_bpI(input_sizebpI, hidden_sizebpI, output_size)
        # self.network8 = self.step(self.network4-self.network3)
        self.relu = nn.ReLU()
    

    def forward(self, inputs):
        b_index = cst.SIMMODEL.b.value
        z_index = cst.SIMMODEL.z.value
        eta_index = cst.SIMMODEL.ETA.value
        i_index = cst.SIMMODEL.i.value
        x_index = cst.SIMMODEL.x.value
        c_index = cst.SIMMODEL.Hatcf.value
        k_index = cst.SIMMODEL.LnKF.value
        

        x2=inputs[:,[b_index,z_index,eta_index,x_index,c_index]].clone() # Q P0 bp 
        x6=inputs.clone() # bpI


        Q = self.networkQ(x2) #(b,z,eta,x,c) Q 5
        bp0 = self.networkbp0(x2) #bp(b,z,x,c) eta=1 (b,z,eta,x,c) bp0 5
        bpI = self.networkbpI(x6) #bpI(b,z,i,x,c) eta=1 (b,z,eta,i,x,c,k) bpI 7

        x3 = inputs[:, [b_index, z_index, eta_index, x_index, c_index]].clone().detach()
        x3.requires_grad_(True)  # 启用梯度追踪

        Q_check = self.networkQ(x3)


        

        if Q_check.requires_grad:
            # 显式求 Q 对 b 的梯度（逐元素）
            grad_outputs = torch.ones_like(Q_check)  # 因为 Q 是标量或 batch 中每个样本的输出
            grad_b = torch.autograd.grad(
                outputs=Q_check,
                inputs=x3,
                grad_outputs=grad_outputs,
                retain_graph=True,
                create_graph=True
            )[0][:, b_index]  # 第 0 列是 b 的位置
            mask =  (grad_b < 0).unsqueeze(1) 
            
            bp0 = torch.where(mask, x2[:, [b_index]], bp0)
            bpI = torch.where(mask, x6[:, [b_index]], bpI)
            
        


        return Q, bp0, bpI
    