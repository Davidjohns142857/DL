import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
import torch
from configs.const import Config
from src.common.utils import StepFunction
from torch.optim.lr_scheduler import ReduceLROnPlateau
cst = Config()
step  = StepFunction()



def has_model_updated(model_params, model_prev_params):

    for current_param, prev_param in zip(model_params, model_prev_params):
        if not torch.equal(current_param, prev_param):
            return True
    return False

def save_model(model, path, model_name, epoch):
    """Save the model state_dict."""
    os.makedirs(path, exist_ok=True)
    file_path = os.path.join(path, f"{model_name}_parameters_epoch_{epoch}.pth")
    torch.save(model.state_dict(), file_path)

def scale_grad(model):
    for param in model.parameters():
        if param.grad is not None:
            grad_mean = param.grad.abs().mean()
            if grad_mean < 1e-4:
                scale_factor = 1.0 / (grad_mean + 1e-6)  # 自适应放大系数
                param.grad.data *= scale_factor
    return model


def initialize_schedulers(optimizers):
    """Initialize learning rate schedulers."""
    schedulers = {
        name: ReduceLROnPlateau(optimizer, mode='min', factor=0.1, patience=10, verbose=True)
        for name, optimizer in optimizers.items()
    }
    return schedulers

def freeze_model(model):
    for param in model.parameters():
        param.requires_grad = False

def unfreeze_model(model):
    for param in model.parameters():
        param.requires_grad = True
