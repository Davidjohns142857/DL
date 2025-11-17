import torch
import torch.nn as nn
import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
from configs.const import Config
from src.models.AdditionBlock import ResidualBlock

cst = Config()

class Network_Barz(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super(Network_Barz, self).__init__()
        self.norm = nn.InstanceNorm1d(input_size)
        self.bn = nn.BatchNorm1d(input_size)
        self.residual_blocks = nn.Sequential(
            ResidualBlock(input_size, hidden_size, hidden_size),
            ResidualBlock(hidden_size, hidden_size, hidden_size)
        )
        self.output_layer = nn.Linear(hidden_size, output_size)
        self.mish = nn.Mish()

    def forward(self, x):
        x[:, cst.PolicyMODEL.z.value] = x[:, cst.PolicyMODEL.z.value] * 0
        x = self.norm(x)
        out = self.residual_blocks(x)
        out = self.output_layer(out)
        out = self.mish(out)
        return out

class Network_Bari(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super(Network_Bari, self).__init__()
        self.norm = nn.InstanceNorm1d(input_size)
        self.residual_blocks = nn.Sequential(
            ResidualBlock(input_size, hidden_size, hidden_size),
            ResidualBlock(hidden_size, hidden_size, hidden_size)
        )
        self.output_layer = nn.Linear(hidden_size, output_size)
        self.relu = nn.ReLU()
        self.i_threshold = cst.i_threshold  # Max threshold for i

    def forward(self, x):
        x = x.clone()
        x = self.norm(x)
        out = self.residual_blocks(x)
        out = self.output_layer(out)
        
        # 将输出通过 Sigmoid 映射到 (0, 1)，再映射到 (0, i_threshold)
        out = self.relu(out) * self.i_threshold
        
        return out