# SLURM集群训练指南

## 文件上传

将整个src文件夹上传到服务器：

```bash
# 从本地上传到服务器
scp -r /Users/yangshangqing/Desktop/src username@server:/home/fit/zhuyingz/WORK/YangShangqing/DL/
```

或使用rsync（推荐，可以断点续传）：

```bash
rsync -avz -e ssh /Users/yangshangqing/Desktop/src/ username@server:/home/fit/zhuyingz/WORK/YangShangqing/DL/src/
```

## 提交任务

SSH登录到服务器后，进入项目目录：

```bash
ssh username@server
cd /home/fit/zhuyingz/WORK/YangShangqing/DL/src
```

### 1. 主训练任务（训练Q, P0, PI等所有网络）

```bash
sbatch run_training.sbatch
```

### 2. 单独训练FC网络（如果需要先训练FC1和FC2）

```bash
sbatch run_fc_training.sbatch
```

### 3. 单独训练SDF网络

```bash
sbatch run_sdf_training.sbatch
```

## 查看任务状态

```bash
# 查看你的所有任务
squeue -u $USER

# 查看特定任务的详细信息
scontrol show job <job_id>

# 取消任务
scancel <job_id>
```

## 查看日志

训练过程中的输出会保存在：
- 标准输出：`output.<job_id>`
- 标准错误：`error.<job_id>`

实时查看日志：

```bash
# 查看标准输出
tail -f output.<job_id>

# 查看错误日志
tail -f error.<job_id>
```

## 训练结果

训练的模型会保存在：
```
checkpoints/run_<timestamp>/Model/
```

包含的文件：
- `shared_model_epoch_*.pth` - SharedModel检查点
- `combined_model_epoch_*.pth` - CombinedModel检查点
- `barz_model_epoch_*.pth` - Barz策略网络
- `bari_model_epoch_*.pth` - Bari策略网络
- `loss_log.csv` - 损失函数记录
- `gradient_log.csv` - 梯度记录
- `learning_rates.csv` - 学习率变化

## 注意事项

1. **GPU资源**：当前配置申请2个GPU（`--gres=gpu:2`），如果需要更多或更少，修改sbatch文件中的这一行

2. **时间限制**：主训练任务限制2天（`--time=2-00:00:00`），根据实际需求调整

3. **内存和CPU**：如果出现内存不足，可以在sbatch文件中添加：
   ```bash
   #SBATCH --mem=64G
   ```

4. **环境依赖**：确保conda环境`DL_HL`中安装了所有必需的包：
   - PyTorch (with CUDA support)
   - pandas
   - numpy
   - tqdm

   如果缺少包，在服务器上激活环境后安装：
   ```bash
   conda activate DL_HL
   pip install torch pandas numpy tqdm
   ```

5. **路径问题**：所有Python导入都使用相对路径，确保从`src/`目录运行

## 调试建议

如果任务失败，检查：

1. 查看error日志文件
2. 确认路径是否正确：`/home/fit/zhuyingz/WORK/YangShangqing/DL/src`
3. 确认conda环境是否正确激活
4. 检查GPU是否可用（查看日志中的`nvidia-smi`输出）
5. 验证配置文件是否存在：`configs/model_configure4.json`和`configs/const.py`

## 修改训练参数

如果需要修改训练参数（epochs、batch size等），编辑对应的训练脚本：
- 主训练：`train/tainModel.py`
- FC训练：`train/trainFC1.py`和`train/trainFC2.py`
- SDF训练：`train/trainSDF.py`

或修改配置文件：
- 模型结构和优化器：`configs/model_configure4.json`
- 经济参数：`configs/const.py`
