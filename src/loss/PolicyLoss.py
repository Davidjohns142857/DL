import torch
import torch.nn as nn
import torch.nn.functional as F

bce_loss = nn.BCELoss()
sigmoid = nn.Sigmoid()

def BarzLoss(model_barz, inputs, z_real, dead_indicator):
    # inputs shape: (N, d)  -> features like (b, eta, x, c)
    # z_real shape: (N, 1)
    # dead_indicator shape: (N, 1) ∈ {0,1}
    z_bar_pred = model_barz(inputs.detach())  # (N, 1)
    logits = z_bar_pred - z_real  # want z_bar > z if dead

    probs = sigmoid(logits)
    loss = bce_loss(probs, dead_indicator)
    return loss


def BariLoss(model_bari, state_inputs, i_val, invest_label):
    """
    model_bari: neural net to predict i_bar from state s
    state_inputs: shape (N, d) input (b, z, eta, x, hatc, lnK)
    i_val: shape (N,) actual investment values
    invest_label: shape (N,) 0 or 1 (from P^I > P^0)

    Returns: scalar loss
    """
    i_bar_pred = model_bari(state_inputs.detach())  # (N,)
    margin = i_val - i_bar_pred                       # (N,)
    invest_prob = torch.sigmoid(margin)               # (N,)
    loss = F.binary_cross_entropy(invest_prob, invest_label.float())
    return loss