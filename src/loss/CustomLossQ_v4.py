import torch
import torch.nn as nn
import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
from configs.const import Config
from src.common.utils import StepFunction,Cal_Phats, get_rows
cst = Config()

# Fischer - Burmeister (FB) function in PyTorch
min_FB = lambda a , b : a + b - torch . sqrt ( a **2 + b **2)
step = StepFunction()  

def custom_lossQ(inputs,  outputs, K, model, combined_model, out_put_sdf, delta,phi):

    """
    Computes a custom loss function for bond prices.
    
    Args:
        inputs (torch.Tensor): The input features for the model, including b, z, eta, x, and other financial variables.
        i_prime (torch.Tensor): A tensor representing a prime interest rate or similar variable, used in bond price calculation.
        outputs (tuple): A tuple of output tensors from the model that represent various financial outputs and predictions.
        model (torch.nn.Module): The neural network model used for computing bond prices and related predictions.
        out_put_sdf (tuple): The output from the SDF (Stochastic Discount Factor) network, including additional parameters for the loss calculation.
        delta (float): A discount factor applied in cash flow calculations.
        phi (float): A model parameter used in bond price calculations and the Bellman residual.
    
    Returns:
        tuple: A tuple containing:
            - loss (torch.Tensor): The overall computed loss.
            - L_Q (float): The computed loss component for first part of ΞQ(Θ).
            - L_Q1 (float): The loss component computing by min_FB.
            - L_Q_b0 (float): The loss component when bond price is below a certain threshold (b <= 0).
            - L_Q_b1 (float): The loss component when bond price is above a certain threshold (b >= 1).
    
    Example:
        >>> inputs = torch.randn(10, 100)
        >>> i_prime = torch.randn(10, 1)
        >>> outputs = (torch.randn(10, 1), torch.randn(10, 1), ...)
        >>> model = MyModel()
        >>> loss, L_Q, L_Q1, L_Q_b0, L_Q_b1 = custom_loss02(inputs, i_prime, outputs, model, sdf_output, 0.1, 0.5)
        >>> print(loss, L_Q, L_Q1, L_Q_b0, L_Q_b1)
        inputs,i_prime,  outputs, K, model, out_put_sdf, delta,phi = batch_inputs,batch_i_prime, outputs, K.squeeze(1), combined_model, out_put_sdf, delta,phi
    """

    
    b_index = cst.SIMMODEL.b.value
    z_index = cst.SIMMODEL.z.value
    eta_index = cst.SIMMODEL.ETA.value
    i_index = cst.SIMMODEL.i.value
    x_index = cst.SIMMODEL.x.value
    c_index = cst.SIMMODEL.Hatcf.value
    k_index = cst.SIMMODEL.LnKF.value

   
    out2, _, _, out5, bp0, bpI, bar_i = outputs
    row1, row2, row3 = get_rows(inputs)
    
    b=inputs[:,b_index]
    
    # b.sum().backward(retain_graph = True)
    # for name, param in model.named_parameters():
    #     if param.grad is not None:
    #         print(f"Gradient detected for parameter: {name}, mean value: {param.grad.mean().item():.6f}")
    #     else:
    #         print(f"No gradient for parameter: {name}")
    z=inputs[:,z_index]
    
    x=inputs[:,x_index]
    
    k = torch.log(K)
    
    
    b1 = b[::3]
    
    z2 = z[1::3]
    z3 = z[2::3]  
    
    x2 = x[1::3]
    x3 = x[2::3]
    
    bar_i1 = bar_i[::3]
    bar_i2 = bar_i[1::3]
    bar_i3 = bar_i[2::3]
   
    '''
    Change: Abandon the original use of model_sdf to compute M1 and M2, and instead treat these parts as inputs to the loss function. (2024/10/13)
    
    '''
    
    
    _, M1, M2 = out_put_sdf #Network1_SDF(inputsM, gamma,kappa,sigma)
    
    
    bar_z,_,P=out5
    
    Q = out2.clone()
    
    
    Q1=out2[row1].squeeze(1)# or call the Network2_Q(b,z,eta,x,c)
    
    
    inputs1 = inputs[:,[b_index,z_index,eta_index,x_index,c_index]]
    inputs11 = inputs1[row1].clone()
    inputs12 = inputs1[row2].clone()
    inputs13 = inputs1[row3].clone()
    
    modified_inputs12 = inputs11[:, 0]/(bar_i1.squeeze(1) * (cst.G - 1) + 1)
    modified_inputs13 = inputs11[:, 0]/(bar_i1.squeeze(1) * (cst.G - 1) + 1)
    
    inputsp2 = torch.cat((modified_inputs12.unsqueeze(1), inputs12[:,1:]), dim=1)
    inputsp3 = torch.cat((modified_inputs13.unsqueeze(1), inputs13[:,1:]), dim=1)

    
    Qsp2 = model.networkQ(inputsp2) # get the bond price (b',z,eta,x,c)
    Qsp3 = model.networkQ(inputsp3) # get the bond price (b',z,eta,x,c)
    
    
    inputs2 = inputs[:,[z_index,eta_index,i_index, x_index,c_index,k_index]].clone()
    bar_z_input2 = torch.cat((inputs11[:, 0].unsqueeze(1),inputs2[row2,:]), dim=1)  # Phat b_1 s S 
    bar_z_input3 = torch.cat((inputs11[:, 0].unsqueeze(1),inputs2[row3,:]), dim=1)  # Phat


    z_bar_sp2,_,_ = Cal_Phats(bar_z_input2, combined_model)
    z_bar_sp3,_,_ = Cal_Phats(bar_z_input3, combined_model)
    z_bar_sp2 = z_bar_sp2.squeeze(1)
    z_bar_sp3 = z_bar_sp3.squeeze(1)
    # tag = z_bar_sp3.detach().numpy() model.network5
    '''
    Change: b1 should have some change. 2024/12/01
    '''
    sigmoid = nn.Sigmoid()
    # modified_b1 = (2 / torch.pi) * torch.atan(torch.abs(b1))

    loss=M1*((b1+Qsp2.squeeze(1)*(bar_i1.squeeze(1) * (cst.G - 1) + 1))*(1-z_bar_sp2)+phi*(1-delta+torch.exp(x2+z2))*(bar_i1.squeeze(1) * (cst.G - 1) + 1)*z_bar_sp2)-Q1

    
    loss2=M2*((b1+Qsp3.squeeze(1)*(bar_i1.squeeze(1) * (cst.G - 1) + 1))*(1-z_bar_sp3)+phi*(1-delta+torch.exp(x3+z3))*(bar_i1.squeeze(1) * (cst.G - 1) + 1)*z_bar_sp3)-Q1
    
    
    loss3 = (Q.squeeze(1)-phi*(1-delta+torch.exp(x+z)))*bar_z

    


    mask = b <= 0 + 1e-1
    
    loss4 = torch.zeros_like(Q)
    
    
    out2_masked_b0 = Q[mask]

    if out2_masked_b0.numel() > 0 :
       calculated_values = out2_masked_b0
       loss4[mask] = calculated_values


    mask = b >= 1 - 1e-1
    loss5 = torch.zeros_like(Q)
    
    x_masked = x[mask]
    z_masked = z[mask]
    
    calculated_values = Q[mask].squeeze(1) - phi * (1 - delta + torch.exp(x_masked + z_masked))
    loss5[mask] = calculated_values.unsqueeze(1)
    
    adj_weight2 = 100
    main_q = 0.5*(loss**2 + loss2**2)
    loss_total = torch.mean(main_q, 0) \
            + torch.mean(loss3*loss3, 0) \
            + torch.mean(loss4.squeeze(1)**2) \
            + torch.mean(loss5.squeeze(1)**2)

# =============================================================================
#    ΞQ(Θ)
# =============================================================================

    # loss_total =  100 * torch.mean(torch.abs(loss*loss2),0)+ 100 * torch.mean(loss3*loss3, 0) + 100 * torch.mean(loss4.squeeze(1)*loss4.squeeze(1)) + 100 * torch.mean( loss5.squeeze(1)*loss5.squeeze(1))
    
    
    L_Q = torch.mean(torch.abs(loss*loss2),0).item()
    L_Q1 = torch.mean(loss3*loss3, 0).item()
    L_Q_b0 = torch.mean(loss4.squeeze(1)*loss4.squeeze(1)).item()
    L_Q_b1 = torch.mean(loss5.squeeze(1)*loss5.squeeze(1)).item()
    
    # print("-" * 26)
    # print(f"{'Metric':<15} {'Value':>10}")
    # print("-" * 26)
    # print(f"{'L_Q':<15} {L_Q:>10.6f}")
    # print(f"{'L_Q1':<15} {L_Q1:>10.6f}")
    # print(f"{'L_Q_b0':<15} {L_Q_b0:>10.6f}")
    # print(f"{'L_Q_b1':<15} {L_Q_b1:>10.6f}")
    # print("-" * 26)

    return loss_total, L_Q, L_Q1, L_Q_b0, L_Q_b1, torch.abs(loss)