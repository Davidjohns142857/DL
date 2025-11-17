import torch
import torch.nn as nn
import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
from configs.const import Config
const = Config()

 
class ResidualBlock(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super(ResidualBlock, self).__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.norm1 = nn.InstanceNorm1d(hidden_size)
        self.bn1 = nn.BatchNorm1d(hidden_size)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(hidden_size, output_size)
        self.norm2 = nn.InstanceNorm1d(output_size)
        self.bn2 = nn.BatchNorm1d(output_size)
        self.elu = nn.ELU()

        # 如果输入和输出的维度不同，调整形状
        self.shortcut = nn.Sequential()
        if input_size != output_size:
            self.shortcut = nn.Sequential(
                nn.Linear(input_size, output_size),
                nn.InstanceNorm1d(output_size)
            )

    def forward(self, x):
        # 主路径
        out = self.fc1(x)
        out = self.norm1(out)
        out = self.relu(out)
        out = self.fc2(out)
        out = self.norm2(out)

        # 残差连接
        out += self.shortcut(x)
        out = self.elu(out)
        return out
    
    
class TanhTo01(nn.Module):
    def forward(self, x):
        return 0.5 * (torch.tanh(x) + 1)