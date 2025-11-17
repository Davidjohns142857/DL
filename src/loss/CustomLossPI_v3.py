#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sat Nov 23 12:45:19 2024

@author: ballinliu
"""

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sat Nov 23 11:03:05 2024

@author: ballinliu
"""
import torch.nn as nn
import torch
import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
from configs.const import Config

from src.common.utils import StepFunction, Cal_Phats,indicator,get_rows

cst = Config()
step = StepFunction()  

def custom_losspi(inputs, outputs, out_put_sdf,shared_model,combined_model, tau,delta,g,kappab,kappae):
    """
   Computes the custom loss for model for stock price (except FOC condition) using various input tensors and network outputs.

   Args:
       inputs (torch.Tensor): A tensor representing the input features for the model, including factors like b, z, eta, x, and c.
       adj_weight (float): A scalar adjustment weight for scaling the loss calculation.
       outputs (tuple): A tuple containing output tensors from the model representing various states.
       model (torch.nn.Module): The neural network model used for calculating companies' states and policy functions.
       out_put_sdf (tuple): The output of the stochastic discount factor (SDF) network, containing additional parameters for the loss calculation.
       tau (float): A scalar representing a model parameter, used in production calculation.
       delta (float): A scalar representing the discount factor in the model.
       g (float): A scalar factor representing growth in the model.
       kappab (float): A scalar representing the bond financing cost parameter.
       kappae (float): A scalar representing the equity financing cost parameter.

   Returns:
       tuple: A tuple containing:
           - loss (torch.Tensor): The overall loss computed from the various financial metrics.
           - L_p_0 (float): The loss for Ξ0(θ).
           - L_p_I (float): The loss for ΞI(θ).
           - L_p_2 (float): The loss for Ξ2(θP).

   Example:
       >>> inputs = torch.randn(10, 100)
       >>> outputs = (torch.randn(10, 1), torch.randn(10, 1), ...)
       >>> model = MyModel()
       >>> loss, L_p_0, L_p_I, L_p_2 = custom_loss03(inputs, 1.0, outputs, model, sdf_output, 0.5, 0.1, 0.9, 0.8, 0.2)
       >>> print(loss, L_p_0, L_p_I, L_p_2)
       inputs, adj_weight , outputs,model, out_put_sdf, tau,delta,g,kappab,kappae = batch_inputs, adj_weight, outputs,combined_model, out_put_sdf,  tau,delta,g,kappab,kappae
   """


    out2, _, out4, out5, _, out7, _ = outputs


    b_index = cst.SIMMODEL.b.value
    z_index = cst.SIMMODEL.z.value
    eta_index = cst.SIMMODEL.ETA.value
    i_index = cst.SIMMODEL.i.value
    x_index = cst.SIMMODEL.x.value
    c_index = cst.SIMMODEL.Hatcf.value
    k_index = cst.SIMMODEL.LnKF.value
    

    b=inputs[:,b_index]
    z=inputs[:,z_index]
    eta=inputs[:,eta_index]
    i = inputs[:,i_index]
    x=inputs[:,x_index]
    


    row1,row2,row3=get_rows(inputs)
    
    eta1=eta[row1]

    PI=out4.squeeze(1) # the price PI

    PI1=PI[row1] # the price PI(b,z,eta,i,x,c)

    zbar,_,P  =out5 # the 1st output of the network5_Phat, the indicator function for z below threshold zbar

    P2=P[row2]
    P3=P[row3]
    

    Q=out2.squeeze(1)      #    Network2_Q(inputs1) # get the bond price Q(b,z,eta,x,c)

    Q1=Q[row1]# get the bond price Q(b,z,eta,x,c)
    
    '''
    Change: if profit < 0, there is no tax
    '''
    # prod=(1-tau)*(torch.exp(x+z)-delta) -(1-tau)*b #pi
    # modified_b = (4 / torch.pi) * torch.atan(torch.abs(b))
    prod=(torch.exp(x + z) - delta) - b + (- tau) * torch.relu(torch.exp(x + z) - delta - b)

    prod1=prod[row1]


    inputs1=inputs[:,[b_index,z_index,eta_index,x_index,c_index]] #inputs1 (b,z,eta,x,c)
    inputs11=inputs1[row1]
    
    
    bpI1=out7[row1] 
    inputspI=inputs11.clone()
    inputspI = torch.cat((bpI1, inputspI[:, 1:]), dim=1)
    QpI=shared_model.networkQ(inputspI) # get the bond price (b',z,eta,x,c)
    
    # function(27)
    CFip=prod1-i[row1]+((1-kappab)*g*QpI.squeeze(1)-Q1)*eta[row1]
    CFip=CFip+kappae*indicator(-CFip)*CFip # the cash flow i with b'
    
    '''
    Change: Abandon the original use of model_sdf to compute M1 and M2, and instead treat these parts as inputs to the loss function. (2024/10/13)
    
    '''

    _,M1,M2=out_put_sdf


    
    
    zbar2=zbar[1::3]# 1_{z<=\bar z(b',eta',x',c' )} the Network5_Phat
    zbar3=zbar[2::3]# 1_{z<=\bar z(b'',eta'',x'',c'' )} the Network5_Phat 
    # =============================================================================
    #  Ξ0(θ) & ΞI(θ)
    # =============================================================================

        
    dynamic_weight_PI = 1

        

    # Applying the Bellman-residual minimization of Marliar
    
    inputs2 = inputs[:,[z_index,eta_index,i_index, x_index,c_index,k_index]].clone()
    
    

    bar_z_input2I = torch.cat((bpI1,inputs2[row2,:]), dim=1)  # Phat b_1 s S 
    bar_z_input3I = torch.cat((bpI1,inputs2[row3,:]), dim=1)  # Phat


    z_bar2I,_,P2I = Cal_Phats(bar_z_input2I, combined_model)
    z_bar3I,_,P3I = Cal_Phats(bar_z_input3I, combined_model)
    z_bar2I = z_bar2I.squeeze(1)
    z_bar3I = z_bar3I.squeeze(1)
    lossI_tmp=PI1-CFip-g*M1*P2*(1-z_bar2I)
    lossI_tmp2=PI1-CFip-g*M2*P3*(1-z_bar3I)
    # loss2=lossI_tmp*lossI_tmp2
    
    # check bankrupt part
    # check_loss = g*M1*P2*g*M2*P3 - (PI1-CFip)*(g*M1*P2 + g*M2*P3)

    # =============================================================================
    # Ξ2(θp)
    # =============================================================================
    '''
    Change : put this part outside, make it supervised (2024/11/05)
    '''
    
    # PII=out4.squeeze(1) #PII1=Network4_PI(inputs1)
    
    # fp1=torch.max(P0,PII)-Phat.squeeze(1) # f^P(s,S,i)
    # fp2=torch.max(P0,PII2.squeeze(1))-Phat.squeeze(1) # f^P(s,S,i)
    
    # adj_weight = 100
    # loss_fp=fp1*fp2*adj_weight
    
    '''
    Add : if b > 1, bar_z should be 1 (2024/11/02)
    '''
    # mark b > 1 
    mask = b > 1
    
    # (zbar - 1)^2
    penalty = torch.mean(((PI) ** 2)[mask]) if ((PI) ** 2)[mask].numel() > 0 else torch.tensor(0.0)
    res_pi = 0.5*(lossI_tmp**2 + lossI_tmp2**2)
    loss   = torch.mean(res_pi, 0) + penalty

    L_p_I  = torch.mean(torch.abs(torch.stack([lossI_tmp, lossI_tmp2], dim=0)), 0)



    # loss=torch.mean(torch.abs(loss1*dynamic_weight_P0),0)+ torch.mean(torch.abs(loss2*dynamic_weight_PI),0)+torch.mean(torch.abs(loss_fp),0) + penalty
    # loss=  torch.mean((loss2*dynamic_weight_PI),0)+ penalty

    # L_p_I = torch.mean(torch.abs(loss2),0)
    # L_p_2 = torch.mean(torch.abs(loss_fp),0)
    # return loss, L_p_0.item(), L_p_I.item(), L_p_2.item()
    
    # =============================================================================
    # FOC conditions PI
    # =============================================================================
    inputs11=inputs1[row1]
    # case for investment

    grad_outputs = torch.ones_like(QpI)
    QpI_grad=torch.autograd.grad(QpI,bpI1,grad_outputs=grad_outputs, create_graph=True, retain_graph=True)#*dlogistic(bp2) 


    P2_gradI=torch.autograd.grad(P2I,bpI1,grad_outputs=grad_outputs, create_graph=True, retain_graph=True)#*dlogistic(b3)
    

    P3_gradI=torch.autograd.grad(P3I,bpI1,grad_outputs=grad_outputs, create_graph=True, retain_graph=True)#*dlogistic(b3)

   
    CFIp=prod1-i[row1]+((1-kappab)*g*QpI.squeeze(1)-Q1)*eta1
    CFIp=CFIp+kappae*indicator(-CFIp)*CFIp # the cash flow i with b'

    QpI_grad = QpI_grad[0]


    CFIp_grad=(1+kappae*indicator(-CFIp))*QpI_grad.squeeze(1)*eta1*(1-kappab)
    P2_gradI = P2_gradI[0]
    

    loss_tmp=CFIp_grad+M1*P2_gradI.squeeze(1)*(1-z_bar2I)*eta1

    P3_gradI = P3_gradI[0]

    loss_tmp2=CFIp_grad+M2*g*P3_gradI.squeeze(1)*(1-z_bar3I)*eta1

    loss4=loss_tmp*loss_tmp2*indicator(QpI_grad.squeeze(1))*eta1
    
    L_FOC_p_I= torch.mean(loss4, 0 ).item()
        
    total_loss = loss + torch.mean(loss4, 0 )
    return total_loss, L_p_I, L_FOC_p_I, torch.abs(lossI_tmp), torch.abs(loss_tmp)