#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sat Nov 23 11:03:05 2024

@author: ballinliu
"""
import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
import torch
from configs.const import Config
import torch.nn as nn
from src.common.utils import StepFunction, indicator, get_rows, Cal_Phats

cst = Config()

step = StepFunction()  


def custom_lossp0(inputs, adj_weight, outputs,shared_model,combined_model, out_put_sdf, tau,delta,g,kappab,kappae):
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


    out2, out3, out4, out5, out6, out7, out8 = outputs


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



    P0=out3.squeeze(1) # the price P0

    P01=P0[row1] # the price P0(b,z,eta,x,c)


    *_,P  =out5 # the 1st output of the network5_Phat, the indicator function for z below threshold zbar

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

    bp01 = out6[row1] 
    inputs1=inputs[:,[b_index,z_index,eta_index,x_index,c_index]] #inputs1 (b,z,eta,x,c)
    inputs11=inputs1[row1]
    inputsp=inputs11.clone()
    inputsp = torch.cat((bp01, inputsp[:, 1:]), dim=1)
    Qp=shared_model.networkQ(inputsp) # get the bond price (b',z,eta,x,c)
    
    # function(26)
    CF0p=prod1+((1-kappab)*Qp.squeeze(1)-Q1)*eta[row1]
    CF0p=CF0p+kappae*indicator(-CF0p)*CF0p # the cash flow 0 with b'


    
    '''
    Change: Abandon the original use of model_sdf to compute M1 and M2, and instead treat these parts as inputs to the loss function. (2024/10/13)
    
    '''

    _,M1,M2=out_put_sdf


    

    # =============================================================================
    #  Ξ0(θ)
    # =============================================================================
    dynamic_weight_P0 = 1
    if (P0 < 0).any():  
        dynamic_weight_P0 = 1
        

    # Applying the Bellman-residual minimization of Marliar
    
    inputs2 = inputs[:,[z_index,eta_index,x_index,i_index, c_index,k_index]].clone()
    bar_z_input20 = torch.cat((bp01,inputs2[row2,:]), dim=1)  # Phat b_1 s S 
    bar_z_input30 = torch.cat((bp01,inputs2[row3,:]), dim=1)  # Phat

    z_bar20,_,P20 = Cal_Phats(bar_z_input20, combined_model)
    z_bar30,_,P30 = Cal_Phats(bar_z_input30, combined_model)
    z_bar20 = z_bar20.squeeze(1)
    z_bar30 = z_bar30.squeeze(1)
    loss0_tmp=P01-CF0p-M1*P2*(1-z_bar20)
    loss0_tmp2=P01-CF0p-M2*P3*(1-z_bar30)
    # loss1=loss0_tmp*loss0_tmp2
    res_p0 = 0.5*(loss0_tmp**2 + loss0_tmp2**2)
    loss   = torch.mean(res_p0, 0)  # 或 SmoothL1：F.smooth_l1_loss(loss0_tmp, 0)+...

    L_p_0  = torch.mean(torch.abs(torch.stack([loss0_tmp, loss0_tmp2], dim=0)), 0)
    # check_loss = M1*P2*M2*P3 - (P01-CF0p)*(M1*P2 + M2*P3)
    


    # loss=torch.mean(torch.abs(loss1*dynamic_weight_P0),0)+ torch.mean(torch.abs(loss2*dynamic_weight_PI),0)+torch.mean(torch.abs(loss_fp),0) + penalty
    # loss=torch.mean((loss1*dynamic_weight_P0),0)
    
    # L_p_0 = torch.mean(torch.abs(loss1),0)
    # L_p_2 = torch.mean(torch.abs(loss_fp),0)
    # return loss, L_p_0.item(), L_p_I.item(), L_p_2.item()
    
    # =============================================================================
    # FOC conditions P0
    # =============================================================================

    grad_outputs_Q = torch.ones_like(Qp)
    

    Qp0_grad=torch.autograd.grad(Qp,bp01,grad_outputs=grad_outputs_Q, create_graph=True, retain_graph=True)
    Qp0_grad = Qp0_grad[0]
   
    # compute the gradient of P with respect to bp 

    grad_outputs_P20 = torch.ones_like(P20)

    P2_grad0=torch.autograd.grad(P20,bp01,grad_outputs=grad_outputs_P20, create_graph=True, retain_graph=True)#*dlogistic(b2)
    P2_grad0 = P2_grad0[0]
   
    grad_outputs_P30 = torch.ones_like(P30)
    P3_grad0=torch.autograd.grad(P30,bp01,grad_outputs=grad_outputs_P30, create_graph=True, retain_graph=True)#*dlogistic(b3)
    #compute the gradient of P with respect to b3
    #grad_outputs = torch.ones_like(P3)
    P3_grad0 = P3_grad0[0]
    

    # FOC Xi10 = loss3

    CF0p=prod1+((1-kappab)*Qp.squeeze(1)-Q1)*eta[row1]
    CF0p=CF0p+kappae*indicator(-CF0p)*CF0p # the cash flow 0 with b'



    CF0p_grad=(1+kappae*indicator(-CF0p))*Qp0_grad.squeeze(1)*eta[row1]*(1-kappab)
    

    loss_tmp=CF0p_grad+M1*P2_grad0.squeeze(1)*(1-z_bar20)*eta1


    loss_tmp2=CF0p_grad+M2*P3_grad0.squeeze(1)*(1-z_bar30)*eta1

    loss3=loss_tmp*loss_tmp2*indicator(Qp0_grad.squeeze(1))*eta1 # the indicator function for the gradient of Qp and Qpp are applied to the loss3 due to debt overhang
    
    L_FOC_p_0= torch.mean(loss3, 0 ).item()

        
    total_loss = loss + torch.mean(loss3, 0 )     
    return total_loss, L_p_0 ,L_FOC_p_0, torch.abs(loss0_tmp) , torch.abs(loss_tmp)