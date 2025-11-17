# P0/PI损失函数对比报告 (AiO vs DEQN)

**日期**: 2025-11-03
**状态**: ⚠️ 发现数学差异

---

## 📊 总体对比

### CustomLossP0对比

#### AiO版本 (v3) - Monte Carlo采样
```python
# CustomLossP0_v3.py lines 145-149
loss0_tmp  = P01 - CF0p - M1*P2*(1-z_bar20)
loss0_tmp2 = P01 - CF0p - M2*P3*(1-z_bar30)
res_p0 = 0.5*(loss0_tmp**2 + loss0_tmp2**2)
loss   = torch.mean(res_p0, 0)
```

**数学形式**:
```
Loss_AiO = E_batch[ 0.5 * ((P0 - CF0 - M1*P2*(1-zbar2))² +
                            (P0 - CF0 - M2*P3*(1-zbar3))²) ]
```

#### DEQN版本 (v4) - 精确期望
```python
# CustomLossP0_v4.py lines 256-262
expected_continuation = torch.sum(joint_probs * M_all * P_all * (1 - zbar_all), dim=1)
euler_residual = P0_current - CF0_current - expected_continuation
main_loss = euler_residual ** 2
loss_total = torch.mean(main_loss) + foc_loss_scalar
```

**数学形式**:
```
expected_cont = ∑_{j=1}^{700} π_j * M_j * P_j * (1-zbar_j)
euler_residual = P0 - CF0 - expected_cont
Loss_DEQN = E_batch[ euler_residual² ] + FOC_loss
```

---

### CustomLossPI对比

#### AiO版本 (v3)
```python
# CustomLossPI_v3.py lines 170-171, 200-201
lossI_tmp  = PI1 - CFip - g*M1*P2*(1-z_bar2I)
lossI_tmp2 = PI1 - CFip - g*M2*P3*(1-z_bar3I)
res_pi = 0.5*(lossI_tmp**2 + lossI_tmp2**2)
loss   = torch.mean(res_pi, 0) + penalty
```

**数学形式**:
```
Loss_AiO = E_batch[ 0.5 * ((PI - CFI - g*M1*P2*(1-zbar2))² +
                            (PI - CFI - g*M2*P3*(1-zbar3))²) ] + penalty
```

#### DEQN版本 (v4)
```python
# CustomLossPI_v4.py line 276
expected_continuation = torch.sum(joint_probs * M_all * P_all * capital_adj * (1 - zbar_all), dim=1)
euler_residual = PI_current - CFI_current - expected_continuation
main_loss = euler_residual ** 2
loss_total = torch.mean(main_loss) + foc_loss_scalar
```

**数学形式**:
```
expected_cont = ∑_{j=1}^{700} π_j * M_j * P_j * capital_adj_j * (1-zbar_j)
euler_residual = PI - CFI - expected_cont
Loss_DEQN = E_batch[ euler_residual² ] + FOC_loss
```

---

## ⚠️ 关键数学差异

### 1. 期望计算顺序不同

**AiO方法**:
```
Loss = E_batch[ 0.5 * (residual1² + residual2²) ]
     = E_batch[ E_samples[residual²] ]
```
这是在最小化**残差的方差**（每个样本点的squared error）

**DEQN方法**:
```
Loss = E_batch[ (E_states[residual])² ]
```
这是在最小化**期望残差的平方**

### 2. 数学等价性分析

对于随机变量X，一般来说：
```
E[X²] ≠ (E[X])²
E[X²] = (E[X])² + Var(X)
```

因此：
- **AiO**: 近似最小化 `E_S'[(residual(S'))²]` → 考虑了残差的方差
- **DEQN**: 精确最小化 `(E_S'[residual(S')])²` → 只关注期望残差

### 3. 理论意义

**Bellman方程**要求：
```
P0(S) = CF0(S) + E_S'[ M(S,S') * P(S') * (1-zbar(S')) | S ]
```

即：**期望残差应该为零**

从这个角度看：
- **DEQN方法更符合理论**：直接最小化期望残差的平方
- **AiO方法**：通过Monte Carlo近似，但优化目标略有不同

---

## 🔍 实际影响分析

### 1. 收敛目标

假设真实的Bellman方程完美满足（即期望残差=0）：
- **DEQN**: Loss = 0²  = 0 ✓
- **AiO**:  Loss = E[(residual)²] = Var(residual) + 0²
  - 如果2个样本完美代表分布，Loss → 0 ✓
  - 但由于只采样2个点，存在采样误差

### 2. 数值稳定性

**DEQN优势**:
- 使用所有700个状态的精确期望
- 消除了Monte Carlo采样的随机性
- 梯度更稳定（确定性）

**AiO优势**:
- 计算成本低（只计算2个未来状态）
- 对异常状态（极端M或P值）不那么敏感
- 每个mini-batch有不同的随机性（类似数据增强）

### 3. 训练行为差异

| 方面 | AiO | DEQN |
|------|-----|------|
| 梯度方差 | 高（随机采样） | 低（确定性） |
| 计算成本 | O(2) per sample | O(700) per sample |
| 优化目标 | E[residual²] | (E[residual])² |
| 收敛速度 | 可能较慢（有噪声） | 可能较快（梯度准确） |
| 泛化能力 | 可能更好（随机性正则化） | 依赖于700个状态的覆盖度 |

---

## ✅ 核心逻辑一致性检查

尽管有数学差异，两个版本在**核心逻辑**上保持一致：

### 相同的现金流计算

#### P0现金流
```python
# v3 (line 99)
prod = (torch.exp(x + z) - delta) - b + (-tau) * torch.relu(torch.exp(x + z) - delta - b)
CF0p = prod + ((1 - kappab) * Qp - Q) * eta

# v4 (lines 46-72 in compute_p_continuation_vectorized)
prod_current = (torch.exp(x_current + z_current) - delta) - b_current + \
               (-tau) * torch.relu(torch.exp(x_current + z_current) - delta - b_current)
CF0p = prod_current + ((1 - kappab) * Qp_current - Q_current) * eta_current
```
✅ **完全一致**

#### PI现金流
```python
# v3 (line 127-137)
cfi_eta1 = prod1 - i1 + \
    (((1-kappab)*Qsp2.squeeze(1) - Q1) * (bar_i1.squeeze(1) * (g - 1) + 1)) * eta1
cfi_eta0 = prod1 - i1 + \
    (((1-kappab)*Qsp3.squeeze(1) - Q1) * (bar_i1.squeeze(1) * (g - 1) + 1)) * (1-eta1)
CFip = cfi_eta1 + cfi_eta0

# v4 (lines 90-135 in compute_pi_continuation_vectorized)
# 分别计算eta=1和eta=0的情况，逻辑相同
```
✅ **逻辑一致**（考虑到indicator修复后bar_i现在是[0,1]）

### 相同的capital adjustment

```python
# v3 (line 132)
capital_adj = bar_i1.squeeze(1) * (g - 1) + 1

# v4 (line 121)
capital_adjustment = bar_i_current * (cst.G - 1) + 1
```
✅ **完全一致**（修复indicator后）

### 相同的continuation value结构

**P0**:
- Both: `P(S') * (1 - zbar(S'))`

**PI**:
- v3: `g * M * P(S') * (1 - zbar(S'))`
- v4: `M * P(S') * capital_adj * (1 - zbar(S'))`
- 其中 `capital_adj = bar_i * (G-1) + 1`

⚠️ **注意**: v3直接使用`g`，v4使用`capital_adj`
- 如果bar_i=1（投资），capital_adj = g ✓
- 如果bar_i=0（不投资），capital_adj = 1
- v3没有明显的bar_i依赖？需要进一步检查

---

## 🚨 发现的潜在问题

### 问题1: PI中capital adjustment的使用差异

**v3版本**:
```python
# Line 170-171
lossI_tmp = PI1 - CFip - g*M1*P2*(1-z_bar2I)
lossI_tmp2 = PI1 - CFip - g*M2*P3*(1-z_bar3I)
```

使用固定的`g`作为增长因子。

**v4版本**:
```python
# Line 276 (简化)
expected_cont = sum( π_j * M_j * P_j * capital_adj_j * (1-zbar_j) )
# 其中 capital_adj_j 依赖于未来状态的bar_i
```

**差异分析**:
- v3: 假设所有continuation value都按固定比例g增长
- v4: continuation value的增长取决于未来状态是否投资（bar_i）

这是一个**重大差异**！需要确认：
1. v3是否应该使用dynamic capital_adj？
2. 还是v4不应该使用capital_adj，而是固定g？

### 问题2: 检查v3是否正确处理capital adjustment

让我查看v3中计算P2, P3时是否考虑了capital adjustment...

从CustomLossPI_v3.py可以看到，P2和P3是直接从combined_model输出的：
```python
# Line 150-160
P2=P[row2]  # 直接使用P，没有额外的capital adjustment
P3=P[row3]
```

而CFip的计算中包含了capital adjustment：
```python
# Line 132-137
cfi_eta1 = prod1 - i1 + (((1-kappab)*Qsp2.squeeze(1) - Q1) * (bar_i1.squeeze(1) * (g - 1) + 1)) * eta1
```

所以v3的逻辑是：
- 现金流CF考虑capital adjustment（因为这影响债务b'）
- 但continuation value E[M*P']使用固定的g乘子

这可能是**不一致的**！

---

## 📋 需要确认的问题

### 🔴 高优先级

1. **PI中的capital adjustment**:
   - v3使用固定`g`乘子
   - v4使用动态`capital_adj = bar_i*(g-1)+1`
   - 哪个是正确的？

2. **数学形式的差异是否可接受**:
   - AiO: E[residual²]
   - DEQN: (E[residual])²
   - 这是设计选择还是需要统一？

### 🟡 中优先级

3. **indicator修复的影响**:
   - 现在bar_i ∈ [0, 1]，之前是[-1, 1]
   - capital_adj = bar_i * (g-1) + 1 现在范围是[1, g]
   - 之前范围可能是[2-g, g]（如果g=1.14，是[0.86, 1.14]）
   - 这改变了模型行为！

4. **FOC损失的添加**:
   - DEQN版本包含FOC损失（二阶梯度）
   - AiO版本没有FOC损失
   - 这使得两个方法不可直接比较

---

## ✅ 修复建议

### 方案A: 统一数学形式（推荐）

让DEQN使用与AiO相同的数学形式：
```python
# 在_custom_lossp0_DEQN中
# 当前 (line 262):
main_loss = euler_residual ** 2

# 修改为:
# 1. 计算每个未来状态的残差平方
residuals_all = P0_current.unsqueeze(1) - CF0_current.unsqueeze(1) - M_all * P_all * (1 - zbar_all)
# 2. 加权平均（类似AiO的采样平均）
main_loss = torch.sum(joint_probs * (residuals_all ** 2), dim=1)
```

这样：
```
Loss_AiO  = E_batch[ E_samples[residual²] ]
Loss_DEQN = E_batch[ E_states[residual²] ]
```
数学形式完全一致，只是期望计算方式不同。

### 方案B: 修正PI中的capital adjustment

**确认正确的理论**:

Bellman方程：
```
PI(S) = CFI(S) + E_S'[ M(S,S') * PI(S') * growth_factor | S ]
```

其中growth_factor是什么？
- 如果是企业价值增长：应该取决于S'的投资决策
- 如果是dividend stream的增长：可能是固定的g

**建议**:
1. 查阅原始论文，确认理论形式
2. 如果growth_factor应该是动态的，修改v3使用capital_adj
3. 如果应该是固定g，修改v4使用g而非capital_adj

### 方案C: 移除FOC损失或为AiO添加FOC

为了可比性，两个版本应该有相同的损失组件：
- 要么DEQN不使用FOC（训练时设flag）
- 要么为AiO实现FOC损失

---

## 🎯 下一步行动

**建议顺序**:
1. ✅ Indicator修复已完成
2. ✅ 训练脚本不一致性已识别
3. 🔴 **确认PI中capital adjustment的正确使用**
4. 🔴 **统一P0/PI的数学形式**（方案A）
5. 🟡 评估是否需要统一FOC损失

---

**报告人**: Claude Code
**审核状态**: ⚠️ 发现数学差异，需要用户确认修复方案
**严重程度**: 🟡 中（影响训练对比性，但不影响单独使用）
