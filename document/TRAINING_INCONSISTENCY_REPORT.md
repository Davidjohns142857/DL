# 训练脚本不一致性报告

**日期**: 2025-11-03
**状态**: 🔴 发现严重问题

---

## 🚨 关键发现

### 1. **Policy Loss未被训练**（严重问题）

#### 问题描述

**原始训练脚本** (`train/tainModel.py` lines 273-279):
```python
# Barz & Bari Training
lossBarz.backward()
optimizers['Barz'].step()

lossBari.backward()
optimizers['Bari'].step()
```

**损失函数返回值** (`loss/utils.py` lines 113-117):
```python
# lossBarz = BarzLoss(models['Barz_model'], batch_inputs_policy, ...)
# lossBari = BariLoss(models['Bari_model'], batch_inputs_policy, ...)

lossBarz = None  # ❌ 被注释掉，返回None
lossBari = None  # ❌ 被注释掉，返回None
```

**DEQN训练脚本** (`train/train_deqn.py` lines 252-256):
```python
lossQ, lossP0, lossPI, lossBarz, lossBari, ... = loss_com

# 总损失（暂不包括Policy损失）
total_loss = lossQ + lossP0 + lossPI
# ❌ 没有训练lossBarz和lossBari
```

**损失函数返回值** (`loss/utils_v2.py` lines 170-172):
```python
# Policy损失（暂时设为None）
lossBarz = None
lossBari = None
```

#### 问题影响

1. **原始训练脚本** (`tainModel.py`):
   - 试图对 `None.backward()` 调用 → **会报错！**
   - 如果lossBarz和lossBari是None，调用backward()会抛出AttributeError

2. **DEQN训练脚本** (`train_deqn.py`):
   - 解包了lossBarz和lossBari但从不使用它们
   - Policy网络（Barz_model, Bari_model）**完全没有被训练**

3. **后果**:
   - Policy网络（bar_z决策、bar_i决策）的参数永远不会更新
   - 只是使用初始化的随机权重
   - 影响投资和退出决策的质量

---

### 2. **缺失的优化器**

**DEQN示例代码** (`train_deqn.py` lines 391-396):
```python
optimizers = {
    'Q': torch.optim.AdamW(models['shared_model'].parameters(), lr=1e-4),
    'P0': torch.optim.AdamW(models['combined_model'].parameters(), lr=1e-4),
    'PI': torch.optim.AdamW(models['combined_model'].parameters(), lr=1e-4),
    'SDF': torch.optim.AdamW(models['SDF_model'].parameters(), lr=1e-5)
}
```

**缺失**:
- ❌ 没有 `optimizers['Barz']`
- ❌ 没有 `optimizers['Bari']`

即使我们修复了Policy loss计算，也没有优化器来训练这些模型！

---

### 3. **学习率调度器行为差异**

#### 原始训练脚本 (`tainModel.py` lines 307-317):
```python
value_loss_name_dict['PI'] = lossPI.item()
value_loss_name_dict['P0'] = lossP0.item()
value_loss_name_dict['Q'] = lossQ.item()
value_loss_name_dict['bpI'] = lossQ.item()  # 使用lossQ
value_loss_name_dict['bp0'] = lossQ.item()  # 使用lossQ

for name, sched in schedulers.items():
    if name in model_name_list:
        sched.step(value_loss_name_dict[name])  # 每个scheduler用对应的loss
```

#### DEQN训练脚本 (`train_deqn.py` lines 322-328):
```python
for sched in schedulers.values():
    if sched is not None:
        if hasattr(sched, 'step'):
            if isinstance(sched, torch.optim.lr_scheduler.ReduceLROnPlateau):
                sched.step(epoch_loss)  # 所有scheduler用同一个总loss
```

#### 区别

| 方面 | 原始脚本 | DEQN脚本 |
|------|---------|---------|
| P0 scheduler | 用 lossP0 | 用 epoch_loss (总损失) |
| PI scheduler | 用 lossPI | 用 epoch_loss (总损失) |
| Q scheduler | 用 lossQ | 用 epoch_loss (总损失) |

**影响**:
- DEQN版本中，所有模型的学习率调整基于**总损失**，不够精细
- 原始版本可以针对每个组件的表现单独调整学习率

---

### 4. **SDF数据处理**（符合预期）

#### 原始训练脚本 (lines 225-229):
```python
M1 = torch.tensor(sub_company.iloc[1::3]['M1'].values, ...).to(cst.DEVICE)
M2 = torch.tensor(sub_company.iloc[2::3]['M2'].values, ...).to(cst.DEVICE)

tag = 1
out_put_sdf = tag, M1, M2
```

#### DEQN训练脚本 (line 245):
```python
out_put_sdf=(1, None, None),  # DEQN不使用out_put_sdf的M1/M2
```

**这是正确的差异**:
- AiO方法：使用预采样的M1, M2（2个随机未来状态）
- DEQN方法：动态计算700个未来状态的完整期望，不需要M1/M2

---

### 5. **Episode Guard代码问题**

#### 原始训练脚本 (lines 166-183):
```python
proceed, new_last = episode_guard(
    get_loss_fn=get_loss,
    data_tensor=data_tensor,  # ❌ 此时data_tensor还未定义！
    models=models,
    out_put_sdf=out_put_sdf,  # ❌ 此时out_put_sdf还未定义！
    last_good_total=getattr(self, "_pv_last_good_total", None),  # ❌ 没有self
    optimizers=[],
    ...
)
```

**问题**:
1. `data_tensor`在第223行才定义，但第168行就使用了
2. `out_put_sdf`在第229行才定义，但第170行就使用了
3. 使用`self._pv_last_good_total`但这是一个函数，没有self
4. 这段代码根本**无法运行**！

#### DEQN训练脚本 (lines 224-234):
```python
# Episode guard（可选）
if use_episode_guard and epoch == 0 and t_start == 0:
    proceed, new_last = episode_guard_deqn(
        data_tensor, models, joint_calc, sdf_model,
        last_good_total, optimizers,
        blowup_ratio=100.0, cooldown_factor=0.5
    )
    if not proceed:
        print("  Episode guard触发，跳过本轮训练")
        continue
    last_good_total = new_last
```

**正确**:
- 在data_tensor定义之后才调用
- 在训练循环内部调用
- 只在第一个epoch的第一个batch调用
- 使用局部变量last_good_total，不依赖self

---

## 📋 问题优先级

### 🔴 高优先级（必须修复）

1. **Policy Loss完全未实现**
   - 需要实现BarzLoss和BariLoss
   - 或者移除相关代码（如果不需要policy网络）

2. **缺失Barz/Bari优化器**
   - train_deqn.py需要添加这两个优化器
   - 或者确认是否真的需要训练policy网络

3. **原始脚本的Episode Guard代码错误**
   - 无法运行，需要修复或删除

### 🟡 中优先级（建议修复）

4. **学习率调度器行为不一致**
   - DEQN版本应该模仿原始版本，使用各自的loss
   - 更精细的学习率控制

### 🟢 低优先级（不影响功能）

5. **梯度记录频率不同**
   - 原始：每个batch记录
   - DEQN：每10个batch记录
   - 这只影响日志详细程度

---

## ✅ 修复建议

### 方案A：实现完整的Policy Loss训练

1. **解除utils.py和utils_v2.py中的Policy Loss注释**:
```python
# 在loss/utils_v2.py中
from src.loss.PolicyLoss import BarzLoss, BariLoss

# 在get_loss_v2()中替换lines 170-172
lossBarz = BarzLoss(models['Barz_model'], batch_inputs_policy,
                    data_tensor[:, [cst.ColumnsCom.z.value]], bar_z.detach())
lossBari = BariLoss(models['Bari_model'], batch_inputs_policy,
                    data_tensor[:, [cst.ColumnsCom.i.value]], bar_i.detach())
```

2. **在train_deqn.py中添加Policy训练代码**:
```python
# Line 274后添加
if lossBarz is not None:
    optimizers['Barz'].zero_grad()
    lossBarz.backward()
    optimizers['Barz'].step()

if lossBari is not None:
    optimizers['Bari'].zero_grad()
    lossBari.backward()
    optimizers['Bari'].step()
```

3. **添加优化器**:
```python
optimizers = {
    'Q': torch.optim.AdamW(models['shared_model'].parameters(), lr=1e-4),
    'P0': torch.optim.AdamW(models['combined_model'].parameters(), lr=1e-4),
    'PI': torch.optim.AdamW(models['combined_model'].parameters(), lr=1e-4),
    'SDF': torch.optim.AdamW(models['SDF_model'].parameters(), lr=1e-5),
    'Barz': torch.optim.AdamW(models['Barz_model'].parameters(), lr=1e-4),  # NEW
    'Bari': torch.optim.AdamW(models['Bari_model'].parameters(), lr=1e-4)   # NEW
}
```

### 方案B：移除Policy Loss相关代码（如果不需要）

如果Policy网络不是核心功能，可以：
1. 从loss_com返回值中移除lossBarz和lossBari
2. 从train_deqn.py中移除对它们的解包
3. 更新文档说明不训练policy网络

---

## 🔍 需要确认的问题

1. **Policy网络是否真的需要？**
   - Barz_model和Bari_model的作用是什么？
   - 如果bar_z和bar_i已经由combined_model产生，为什么还需要单独的policy网络？

2. **原始训练脚本是否真的可以运行？**
   - Episode guard代码看起来有严重bug
   - 需要确认实际使用的版本

3. **学习率调度策略**
   - 应该使用总损失还是各自损失？
   - 哪种方式训练效果更好？

---

## 📚 受影响的文件

### 需要修改的文件

1. `src/loss/utils_v2.py`
   - 实现lossBarz和lossBari的计算

2. `src/train/train_deqn.py`
   - 添加Policy网络训练代码
   - 添加Barz/Bari优化器
   - （可选）改进学习率调度器

3. `src/train/tainModel.py`
   - 修复Episode Guard代码
   - 或者删除无法运行的代码

---

## 🎯 下一步行动

**建议顺序**:
1. ✅ 确认indicator函数修复（已完成）
2. 🔴 **询问用户**：是否需要训练Policy网络？
3. 根据回答选择方案A或方案B
4. 修复train_deqn.py
5. 对比CustomLossP0/PI的AiO和DEQN版本（下一个todo）

---

**报告人**: Claude Code
**审核状态**: ⚠️ 待用户确认Policy网络需求
**严重程度**: 🔴 高（影响模型训练完整性）
