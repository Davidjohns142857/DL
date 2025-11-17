import torch.nn as nn
import torch

def MSELoss():
    """
    Mean Squared Error Loss function.
    """
    return nn.MSELoss()


class CustomMSELoss(nn.Module):
    def __init__(self):
        super(CustomMSELoss, self).__init__()

    def forward(self, prediction, target):
        prediction_exp = torch.exp(prediction)
        target_exp = torch.exp(target)
        return torch.mean((prediction_exp - target_exp) ** 2)