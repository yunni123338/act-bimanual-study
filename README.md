# ACT 双臂机器人仿真实验

基于 ACT、MuJoCo 和 WSL2 的两项实验。方块交接比较已有权重与执行方式，双臂插入研究新增示范的采样位置如何影响微调。共记录 850 个策略评估回合。

| 任务 | 设计 | 结果 |
|---|---|---|
| 方块交接 | 3 个检查点 × 2 种推理方式 × 50 个位置 | 第 1500 轮开启时间聚合后为 48/50，原方案为 43/50 |
| 方块交接独立复评 | 2 个方案 × 100 个新位置 | 右手释放后左手连续接稳半秒，当前方案 98/100，原方案 97/100 |
| 双臂插入 | 50 个诊断回合，加上 3 个模型各在两组 50 个新位置上测试 | 随机位置三组均成功 10/50。困难位置基线、随机补示范 A、困难区域补示范 B 分别成功 6、7、6 次 |

插入微调从同一份基线权重开始，两组各补 20 条通过回放验证的成功示范。困难位置上触发双件离桌奖励的回合数从 24 增至 37 和 39。该阶段的改善未带来明确的最终插入率提升。实验只使用一个训练种子。

## 查看实验

- [方块交接录像](media/epoch1500-demo.mp4) 与 [100 个新位置的配对数据](results/transfer/holdout100/paired.csv)
- [插入位置 1：微调后改善](media/replay_1.mp4) 与 [位置 5：微调后退步](media/replay_5.mp4)。左侧为基线，右侧为 B。
- [方块交接评估报告](results/transfer/评估报告.md) 与 [插入实验阶段数据](results/insertion/研究结果.md)

## 在 Linux 或 WSL2 复现

本仓库提供实验代码。模拟器、模型实现与专家策略来自 [tonyzhaozh/act](https://github.com/tonyzhaozh/act)。在带 CUDA 的环境中按上游 README 安装依赖，检出实验所用提交。生成回放还需系统提供 ffmpeg。

```bash
git clone https://github.com/tonyzhaozh/act.git ~/act
git -C ~/act checkout 742c753c0d4a5d87076c8f69e5628c79a8cc5488
export ACT_REPO=~/act
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl MPLBACKEND=Agg OMP_NUM_THREADS=2
```

从本仓库根目录运行插入实验。脚本自动采集并验证 50 条基线示范、训练轻量 ACT、采集两组额外示范并进行配对评估。训练使用 120×160 顶视图、50 步动作块，每 10 步重新预测。训练数据、模型和新结果保存在 runs/insertion。重放读取同次运行生成的模型与测试位置。

```bash
python scripts/insertion.py
python scripts/replay.py
```

方块交接需要先按上游流程准备 sim_transfer_cube_scripted 的 50 条示范，使用 seed 0、batch size 2、chunk size 100、hidden dim 512、feedforward 3200、KL 权重 10、学习率 1e-5 训练 2000 轮。将 ACT_CKPT_DIR 指向包含 policy_best.ckpt、policy_last.ckpt、policy_epoch_1500_seed_0.ckpt 和 dataset_stats.pkl 的目录，依次运行：

```bash
export ACT_CKPT_DIR=/path/to/transfer_cube_act_b2
python scripts/transfer_sweep.py
python scripts/transfer_holdout.py
```

方块实验会在 runs/transfer 保存位置和评分。仓库的 results 目录保存本次实测记录。训练权重与原始示范在本地生成，不纳入 Git 历史。
