import torch
import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
import pandas as pd
from src.loss.utils import get_pretrained_loss
from src.models.utils import save_model
from src.loss.min_norm_solvers import MinNormSolver, gradient_normalizers
from torch.nn.utils import clip_grad_norm_
from collections import defaultdict
from configs.const import Config
from src.log.resultvisual import plot_loss_curve, visualize_model_outputs
cst = Config()
import os
import torch
import pandas as pd
import numpy as np

def pretrain_model(company_data_record,market_data_record,PQ_data, models, optimizers, schedulers, path, num_epochs, batch_size):
    path  = path + '/PretrainedModel'
    os.makedirs(path, exist_ok=True)
    model_name_list = ['PI','P0','Q','bp0','bpI']

    loss_log = []

    max_t = company_data_record['t'].max()

    for epoch in range(num_epochs):
        running_loss = 0.0

        for t_start in range(0, max_t + 1, batch_size):
            t_end = t_start + batch_size

            sub_company = company_data_record[
                (company_data_record['t'] >= t_start) &
                (company_data_record['t'] < t_end)
            ]
            sub_market = market_data_record[
                (market_data_record['t'] >= t_start) &
                (market_data_record['t'] < t_end)
            ]
            if len(sub_company) == 0:
                continue
            

            for nm in model_name_list:
                optimizers[nm].zero_grad()
                
            sub_PQdata = PQ_data[
                (PQ_data['t'] >= t_start) &
                (PQ_data['t'] < t_end)
                ]
            

            total_loss, loss_dict = get_pretrained_loss(sub_company, sub_PQdata, models['shared_model'], models['combined_model'], train=True)

            total_loss.backward()

            for nm in model_name_list:
                optimizers[nm].step()

            running_loss += total_loss.item()

        epoch_loss = running_loss / (max_t // batch_size + 1)
        loss_log.append({'epoch': epoch, 'loss': epoch_loss})
        print(f"[Epoch {epoch+1}/{num_epochs}] Loss: {epoch_loss:.4f}")

        for name, sched in schedulers.items():
            if name in model_name_list:
                sched.step(epoch_loss)
            else :
                pass
        
        if epoch % 5 == 0:

            for model_tag, model in [('shared_model', models['shared_model']), ('combined_model', models['combined_model'])]:
                save_model(model, f"{path}/{model_tag}", model_tag, epoch)

    

    # 保存 loss 和梯度信息
    loss_df = pd.DataFrame(loss_log)
    loss_df.to_csv(f"{path}/loss_log.csv", index=False)
    loss_df['loss'] = np.log(loss_df['loss'].values)
    plot_loss_curve(loss_df, f"{path}/fig")
    visualize_model_outputs(models['shared_model'], models['combined_model'], company_data_record, path, eta = 1)
    visualize_model_outputs(models['shared_model'], models['combined_model'], company_data_record, path, eta = 0)
    

    

    return loss_df