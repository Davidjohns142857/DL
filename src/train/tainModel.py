import torch
import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
import pandas as pd
from src.loss.utils import get_loss
from src.models.utils import save_model
from src.loss.min_norm_solvers import MinNormSolver, gradient_normalizers
from torch.nn.utils import clip_grad_norm_
from collections import defaultdict
from configs.const import Config
from src.log.resultvisual import plot_loss_curve, visualize_model_outputs, visualize_policy_outputs
cst = Config()
import os
import torch
import pandas as pd
from tqdm import tqdm

from typing import Optional, Sequence, Callable
import torch

def episode_guard(
    get_loss_fn: Callable,
    data_tensor: torch.Tensor,
    models: dict,
    out_put_sdf,
    last_good_total: Optional[float],
    optimizers: Sequence[torch.optim.Optimizer] = (),
    blowup_ratio: float = 100.0,
    cooldown_factor: float = 0.5,
    lr_floor: float = 1e-5,
    on_tripwire: Optional[Callable[[], None]] = None,
):
    """
    在进入 AdamW/LBFGS 之前调用。
    返回 (proceed: bool, new_last_good_total: float)。

    - 如果当前基础损失(base_total = Q+P0+PI) >> 上一稳定值，则：
      * 自动把传入的优化器学习率乘以 cooldown_factor（例如 0.5）
      * 调用 on_tripwire()（可选：例如把 alpha_Q 降权）
      * 返回 (False, last_good_total) —— 跳过本轮 PV 训练

    - 否则返回 (True, base_total) —— 正常进入训练
    """
    with torch.no_grad():
        loss_com, _ = get_loss_fn(data_tensor, models, out_put_sdf, train=False)
        base_total = float((loss_com[0] + loss_com[1] + loss_com[2]).detach().cpu())

    if (last_good_total is not None) and (base_total > blowup_ratio * last_good_total):
        print(f"[episode_guard] base_total 爆炸: {base_total:.3g} "
              f"> {blowup_ratio}× 上一稳定 {last_good_total:.3g} → 跳过本轮 PV，降学习率")
        for opt in optimizers:
            for g in opt.param_groups:
                g['lr'] = max(g['lr'] * cooldown_factor, lr_floor)
        if on_tripwire is not None:
            try:
                on_tripwire()
            except Exception as _:
                pass
        return False, last_good_total

    return True, base_total

# ===== tainModel.py 顶部：插入 =====
def auto_cooldown(
    optimizer: torch.optim.Optimizer,
    grad_norm: float,
    clip_max: float = 5.0,
    trigger_ratio: float = 0.8,
    factor: float = 0.5,
    lr_floor: float = 1e-5,
    verbose: bool = True,
):
    """
    在一次 backward + clip_grad_norm_ 之后、opt.step() 之前调用。
    若 grad_norm 接近剪裁上限(>= trigger_ratio*clip_max)，自动把学习率乘以 factor。

    用法：
    gn = torch.nn.utils.clip_grad_norm_(params, max_norm=clip_max)
    auto_cooldown(opt, float(gn), clip_max=clip_max)
    """
    if grad_norm >= trigger_ratio * clip_max:
        for g in optimizer.param_groups:
            old = g['lr']
            g['lr'] = max(old * factor, lr_floor)
        if verbose:
            print(f"[cooldown] grad_norm={grad_norm:.3g} 接近剪裁上限({clip_max}) → lr 降为 {g['lr']:.3g}")

# ==== 放在 tainModel.py 顶部（imports 后）====
import copy
import torch.nn as nn
from torch.nn.utils import clip_grad_norm_

def _unwrap_module(m: nn.Module) -> nn.Module:
    # 兼容 DataParallel/DDP
    return m.module if hasattr(m, "module") else m

def backup_models(models: dict, freeze_keys=()):
    """
    返回一个 {name: state_dict} 快照，只备份需要训练的模块。
    """
    fk = set(freeze_keys) if freeze_keys else set()
    snap = {}
    for k, v in models.items():
        if k in fk:
            continue
        if isinstance(v, nn.Module):
            snap[k] = copy.deepcopy(_unwrap_module(v).state_dict())
    return snap

def restore_models(models: dict, snapshot: dict, freeze_keys=()):
    """
    把 snapshot 里的权重恢复到 models 上（仅对存在的模块恢复）。
    """
    fk = set(freeze_keys) if freeze_keys else set()
    for k, sd in snapshot.items():
        if k in fk:
            continue
        if k in models and isinstance(models[k], nn.Module):
            _unwrap_module(models[k]).load_state_dict(sd)

def collect_train_params(models: dict, freeze_keys=()):
    """
    收集需要训练的参数列表，用于优化器/梯度裁剪。
    """
    fk = set(freeze_keys) if freeze_keys else set()
    params = []
    for k, v in models.items():
        if k in fk:
            continue
        if isinstance(v, nn.Module):
            for p in _unwrap_module(v).parameters():
                if p.requires_grad:
                    params.append(p)
    return params

def train_model(company_data, models, optimizers, schedulers, path, num_epochs, batch_size):
    path  = path + '/Model'
    os.makedirs(path, exist_ok=True)
    torch.autograd.set_detect_anomaly(True)
    company_data_record = company_data.copy()
    
    all_columns = [col.name for col in cst.ColumnsCom]

    # 将缺失列补上并填 0
    for col in all_columns:
        if col not in company_data_record.columns:
            company_data_record[col] = 0

    # 可选：确保列顺序一致
    value_name_list = ['PI','P0','Q','bp0','bpI']
    value_loss_name_dict = {'PI':None,'P0':None,'Q':None,'bp0':None,'bpI':None}
    policy_name_list = ['bp0','bpI']

    loss_log = []
    gradient_info_all = []

    max_t = company_data_record['path'].max()
    # max_b_1 = visualize_model_outputs(models['shared_model'], models['combined_model'], company_data_record, path, eta = 1)
    # max_b_0 = visualize_model_outputs(models['shared_model'], models['combined_model'], company_data_record, path, eta = 0)
    
    # visualize_policy_outputs( models['Barz_model'], company_data_record,path,'Bar_z')
    # visualize_policy_outputs( models['Bari_model'], company_data_record,path,'Bar_i')
    
    lr_record = pd.DataFrame(columns=['epoch'] + value_name_list)
    proceed, new_last = episode_guard(
    get_loss_fn=get_loss,                  # 你现有的 get_loss
    data_tensor=data_tensor,
    models=models,
    out_put_sdf=out_put_sdf,
    last_good_total=getattr(self, "_pv_last_good_total", None),   # 没有 self 就用局部变量
    optimizers=[],                         # 这里还没创建 AdamW，填空或传入上一轮的 PV 优化器
    blowup_ratio=100.0,
    cooldown_factor=0.5,
    lr_floor=1e-5,
    on_tripwire=None                       # 可选：比如降低 alpha_Q 的回调
    )
    if not proceed:
        # 直接跳过本轮 PV（可以 return / continue 下一 episode / 先去微调 FC1/SDF）
        return  # 或者 continue

    # 通过体检，记录本轮基线（用来跟下一轮比）
    setattr(self, "_pv_last_good_total", new_last)

    
    for epoch in tqdm(range(num_epochs), desc = "Traing Model: "):

        running_loss = 0.0
        running_lossBarz = 0.0
        running_lossBari = 0.0
        if epoch % 2 == 0:
            # for param in models['shared_model'].parameters():
            #     param.requires_grad = False
            # for param in models['shared_model'].networkQ.parameters():
            #     param.requires_grad = True
            model_name_list = value_name_list
            pass
        
        if epoch % 2 == 1:
            # for param in models['shared_model'].parameters():
            #     param.requires_grad = True
            # for param in models['shared_model'].networkQ.parameters():
            #     param.requires_grad = False
            model_name_list = value_name_list
            pass
        
        


        for t_start in range(0, max_t + 1, batch_size):
            t_end = t_start + batch_size

            sub_company = company_data_record[
                (company_data_record['path'] >= t_start) &
                (company_data_record['path'] < t_end)
            ]

            if len(sub_company) == 0:
                continue
            
            # print('Check: >>>>>> \n',sub_company.dtypes)

            data_tensor = torch.tensor(sub_company.loc[:, [key.name for key in cst.ColumnsCom]].values, dtype=torch.float32).to(cst.DEVICE)
            
            M1 = torch.tensor(sub_company.iloc[1::3]['M1'].values, dtype=torch.float32).to(cst.DEVICE)
            M2 = torch.tensor(sub_company.iloc[2::3]['M2'].values, dtype=torch.float32).to(cst.DEVICE)
            
            tag = 1 
            out_put_sdf = tag, M1, M2


            for nm in model_name_list:
                optimizers[nm].zero_grad()

            loss_com, loss_tensor = get_loss(
                data_tensor,
                models,
                out_put_sdf,
                train=True
            )
            
            lossQ, lossP0, lossPI, lossBarz, lossBari, L_Q, L_Q1, L_Q_b0, L_Q_b1, L_p_0 ,L_FOC_p_0, L_p_I, L_FOC_p_I = loss_com
            




            total_loss = lossQ + lossP0 + lossPI
            # print("total_loss: ",total_loss)
            total_loss.backward()

            # 记录梯度信息
            for model_tag, model in [('shared', models['shared_model']), ('combined', models['combined_model'])]:
                for name, param in model.named_parameters():
                    if param.grad is not None:
                        gradient_info_all.append({
                            'epoch': epoch,
                            'Model': model_tag,
                            'name': name,
                            'grad_mean': param.grad.abs().mean().item(),
                            'grad_std': param.grad.std().item(),
                            'grad_min': param.grad.min().item(),
                            'grad_max': param.grad.max().item(),
                            'weight_mean': param.abs().mean().item(),
                            'weight_std': param.std().item(),
                            'weight_min': param.min().item(),
                            'weight_max': param.max().item()
                        })

            for nm in model_name_list:
                optimizers[nm].step()
            
            # Barz & Bari Training
            
            lossBarz.backward()
            optimizers['Barz'].step()
            
            lossBari.backward()
            optimizers['Bari'].step()

            running_loss += total_loss.item()
            running_lossBarz += lossBarz.item()
            running_lossBari += lossBari.item()

        epoch_loss = running_loss / (max_t // batch_size + 1)
        epoch_lossBarz = running_lossBarz / (max_t // batch_size + 1)
        epoch_lossBari = running_lossBari / (max_t // batch_size + 1)
        loss_log.append({
                        'epoch': epoch,
                        'loss': epoch_loss,
                        'lossBarz': epoch_lossBarz,
                        'lossBari': epoch_lossBari,
                        'Loss Q': lossQ.item(),
                        'Loss P0': lossP0.item(),
                        'Loss PI': lossPI.item(),
                        'L_Q': L_Q,
                        'L_Q1': L_Q1,
                        'L_Q_b0': L_Q_b0,
                        'L_Q_b1': L_Q_b1,
                        'L_p_0': L_p_0.item(),
                        'L_FOC_p_0': L_FOC_p_0,
                        'L_p_I': L_p_I.item(),
                        'L_FOC_p_I': L_FOC_p_I
                    })
        print(f"[Epoch {epoch+1}/{num_epochs}] Loss: {epoch_loss:.4f}")
        
        value_loss_name_dict['PI'] = lossPI.item()
        value_loss_name_dict['P0'] = lossP0.item()
        value_loss_name_dict['Q'] = lossQ.item()
        value_loss_name_dict['bpI'] = lossQ.item()
        value_loss_name_dict['bp0'] = lossQ.item()

        for name, sched in schedulers.items():
            if name in model_name_list:
                sched.step(value_loss_name_dict[name])
            else :
                pass
        
        if epoch % 5 == 0:

            for model_tag, model in [('shared_model', models['shared_model']), ('combined_model', models['combined_model']), ('barz_model', models['Barz_model'] ) ,('bari_model', models['Bari_model'] )]:
                save_model(model, f"{path}/{model_tag}", model_tag, epoch)
        lr_info = {'epoch': epoch}
        for nm in model_name_list:
            for param_group in optimizers[nm].param_groups:
                lr_info[nm] = param_group['lr']  # 每个optimizer可能有多个param_group，通常只有一个
        lr_record = pd.concat([lr_record, pd.DataFrame([lr_info])], ignore_index=True)


    

    # 保存 loss 和梯度信息
    loss_df = pd.DataFrame(loss_log)
    grad_df = pd.DataFrame(gradient_info_all)
    plot_loss_curve(loss_df, f"{path}/fig")
    

    

    loss_df.to_csv(f"{path}/loss_log.csv", index=False)
    grad_df.to_csv(f"{path}/gradient_log.csv", index=False)
    lr_record.to_csv(f"{path}/learning_rates.csv", index=False)


    return loss_df, grad_df

import math, torch
from torch.nn.utils import clip_grad_norm_

@torch.no_grad()
def _finite_stats(name, t):
    t = torch.as_tensor(t)
    ok = torch.isfinite(t).all().item()
    t = torch.nan_to_num(t, nan=0.0, posinf=1e6, neginf=-1e6)
    return f"{name}: ok={ok}, min={float(t.min()):.4g}, max={float(t.max()):.4g}, mean={float(t.mean()):.4g}"

def _grad_norm(params):
    s = 0.0
    for p in params:
        if p.grad is not None:
            s += (p.grad.detach()**2).sum().item()
    return s**0.5

def train_tainmodel_thorough(models, batch_or_df,  # 你原来喂给 get_loss 的对象
                             steps=5000, warmup_ratio=0.05,
                             base_lr=1e-3, wd=1e-6,
                             clip_norm=5.0,
                             lbfgs_refine=True,
                             lbfgs_iters=100,
                             plateau_patience=300,
                             plateau_tol=1e-4,
                             verbose_every=100,
                             path=None):
    """
    只训练 tainModel 内需要更新的参数；FC/SDF 等其它模块一律冻结。
    在一个调用周期里，稳定地把 loss 压到最低（best state），最后用 LBFGS 精修。
    """
    path  = path + '/Model'
        
    all_columns = [col.name for col in cst.ColumnsCom]

    # 将缺失列补上并填 0
    for col in all_columns:
        if col not in batch_or_df.columns:
            batch_or_df[col] = 0
    
    data_tensor = torch.tensor(batch_or_df.loc[:, [key.name for key in cst.ColumnsCom]].values, dtype=torch.float32).to(cst.DEVICE)

    M1 = torch.tensor(batch_or_df.iloc[1::3]['M1'].values, dtype=torch.float32).to(cst.DEVICE)
    M2 = torch.tensor(batch_or_df.iloc[2::3]['M2'].values, dtype=torch.float32).to(cst.DEVICE)

    tag = 1 
    out_put_sdf = tag, M1, M2


    # —— 1) 冻结非 tainModel 参数（按你的字典键名改下）——
    freeze_keys = ['SDF_model']  # 其它外部模块
    for k in freeze_keys:
        if k in models:
            for p in models[k].parameters(): p.requires_grad_(False)
            models[k].eval()

    # 只训练 tainModel 里需要更新的模块
    train_params = []
    train_modules = []
    for k, m in models.items():
        if k not in freeze_keys:
            m.train()
            train_modules.append(m)
            for p in m.parameters():
                if p.requires_grad:
                    train_params.append(p)

    assert len(train_params) > 0, "没有需要训练的参数：确认 models 里 tainModel 的模块名是否正确。"

    # —— 2) 优化器 + Warmup+Cosine 调度 —— 
    opt = torch.optim.AdamW(train_params, lr=base_lr, weight_decay=wd)
    T = steps
    warmup = max(1, int(warmup_ratio * T))
    def lr_lambda(step):
        if step < warmup:
            return step / warmup
        t = (step - warmup) / max(1, T - warmup)
        return 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * t))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    best = float('inf'); best_state = None; stall = 0

    # —— 3) 主循环：全量 batch（或你原先 get_loss 的大批） —— 
    for step in range(1, steps + 1):
        opt.zero_grad(set_to_none=True)

        # 你的综合损失：get_loss 返回各项，自己相加/加权
        # 例：lossQ, lossP0, lossPI, *_ = get_loss(models, batch_or_df, train=True)
        # loss_com, loss_tensor = get_loss(
        # data_tensor,
        # models,
        # out_put_sdf,
        # train=True
        # )
        loss_com, _ = get_loss(
            data_tensor,
            models,
            out_put_sdf,
            train=True
            )
        # 请按你实际的返回顺序拆；这里举例：
        lossQ, lossP0, lossPI = loss_com[0], loss_com[1], loss_com[2]
        total_loss = lossQ + lossP0 + lossPI

        if not torch.isfinite(total_loss):
            print("[warn] total_loss 非有限：", _finite_stats("lossQ", lossQ), _finite_stats("lossP0", lossP0), _finite_stats("lossPI", lossPI))
            # 降学习率并跳过该步；不要调用 sched.step()
            opt.zero_grad(set_to_none=True)
            for g in opt.param_groups:
                g['lr'] = max(g['lr'] * 0.5, 1e-5)
            continue



        total_loss.backward()
        # 数值/爆梯保险
        if clip_norm is not None:
            clip_grad_norm_(train_params, clip_norm)

        # gnorm = _grad_norm(train_params)
        clip_max = 5.0
        gnorm = torch.nn.utils.clip_grad_norm_(train_params, max_norm=clip_max)

        auto_cooldown(opt, float(gnorm), clip_max=clip_max)
        opt.step()
        sched.step()

        if step % verbose_every == 0:
            print(f"[tainModel AdamW] step={step:05d}  total={total_loss.item():.6f}  "
                  f"Q={lossQ.item():.6f} P0={lossP0.item():.6f} PI={lossPI.item():.6f}  ||g||={gnorm:.3e}  lr={sched.get_last_lr()[0]:.3g}")

        # Plateau 监控（相对改进）
        if total_loss.item() < best - plateau_tol * max(1.0, best):
            best = total_loss.item()
            stall = 0
            # 记一次 best state（只存 tainModel 的模块）
            best_state = {k: m.state_dict() for k, m in models.items() if k not in freeze_keys}
        else:
            stall += 1
            # 长时间没有明显改进 → 人为降学习率（再给一次机会）
            if stall == plateau_patience // 2:
                for g in opt.param_groups:
                    g['lr'] *= 0.5
                if step % verbose_every != 0:
                    print(f"[tainModel] plateau half patience reached → lr halved to {opt.param_groups[0]['lr']:.3g}")
            # 完全到耐心上限 → 退出 AdamW 阶段
            if stall >= plateau_patience:
                print(f"[tainModel] plateau patience reached at step {step}, break to refine")
                break
    for model_tag, model in [('shared_model', models['shared_model']), ('combined_model', models['combined_model']), ('barz_model', models['Barz_model'] ) ,('bari_model', models['Bari_model'] )]:
        save_model(model, f"{path}/{model_tag}", model_tag, 0)


    # —— 4) 还原到 best state —— 
    if best_state is not None:
        for k, m in models.items():
            if k not in freeze_keys and k in best_state:
                m.load_state_dict(best_state[k])

    # —— 5) （可选）LBFGS 精修（全量 batch & 平滑目标上很有效） —— 
    # freeze_keys 如果可能为 None，先规范成集合


    if lbfgs_refine:
        # 小步 + 强 Wolfe
        freeze_keys = set(freeze_keys) if 'freeze_keys' in locals() and freeze_keys is not None else set()

        # 备份参与训练的模块权重
        state_backup = backup_models(models, freeze_keys=freeze_keys)

        # 收集需要训练的参数（供 LBFGS / 裁剪用）
        train_params = collect_train_params(models, freeze_keys=freeze_keys)
        # 更小的初始步长与更长的单步迭代更稳
        lbfgs = torch.optim.LBFGS(
            train_params,
            lr=0.05,              # 你也可以从 0.1 起试
            max_iter=20,
            history_size=50,
            line_search_fn="strong_wolfe"
        )

        def closure():
            lbfgs.zero_grad(set_to_none=True)
            lc, _ = get_loss(data_tensor, models, out_put_sdf, train=True)
            L = lc[0] + lc[1] + lc[2]
            if not torch.isfinite(L):
                # 交给外层处理（回滚+降 lr）
                raise FloatingPointError("LBFGS: non-finite loss")
            L.backward()
            clip_grad_norm_(train_params, max_norm=5.0)
            return L

        last = None
        for i in range(lbfgs_iters):
            try:
                last = lbfgs.step(closure)
                if not torch.isfinite(last):
                    raise FloatingPointError("LBFGS: step returned non-finite")
                if i % 5 == 0:
                    print(f"[tainModel LBFGS] it={i:03d} loss={last.item():.6f}")
            except FloatingPointError:
                # —— 回滚并降低初始步长 —— #
                restore_models(models, state_backup, freeze_keys=freeze_keys)
                for g in lbfgs.param_groups:
                    g['lr'] = max(g['lr'] * 0.5, 1e-4)
                print(f"[tainModel LBFGS] it={i:03d} non-finite → rollback & lr↓")
                break

        if last is not None:
            print(f"[tainModel LBFGS] final loss={last.item():.6f}")


    


    # # —— 6) 返回最终 loss（便于日志/调度） —— 
    # # 再算一次
    # with torch.no_grad():
    #     final_tuple, _ = get_loss(
    #                     data_tensor,
    #                     models,
    #                     out_put_sdf,
    #                     train=True
    #                     )
    #     fQ, fP0, fPI = final_tuple[0], final_tuple[1], final_tuple[2]
    #     final_total = (fQ + fP0 + fPI).item()
    
    # # —— 7) 解冻非 tainModel 参数（按你的字典键名改下）——
    # freeze_keys = ['SDF_model']  # 其它外部模块
    for k in freeze_keys:
        if k in models:
            for p in models[k].parameters(): p.requires_grad_(True)
            models[k].train()
    
    for model_tag, model in [('shared_model', models['shared_model']), ('combined_model', models['combined_model']), ('barz_model', models['Barz_model'] ) ,('bari_model', models['Bari_model'] )]:
        save_model(model, f"{path}/{model_tag}", model_tag, 1)

    return True
