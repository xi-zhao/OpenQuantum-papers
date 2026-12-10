# 数值策略训练与留出评测

NumPy PPO-Clip 使用按步数拟合的价值基线。每轮随机排列 24 个训练目标，各策略共享固定布局动作集或测量动作集。训练使用采样，参数策略评测使用最大概率动作，随机对照均匀采样。评测关闭塑形。

合成在直线上选取源、波片组、探测器的排列，波片组可选 H、Q、HQ、QH，并从 0–90° 调角。层析策略可提交或从四组分析器设置中选取下一个计数基，最多三次，所有策略共用 Jones 校准的最小二乘读出。

物理得分取自验证器。不可达光路缺失的保真度计为零。

| 任务 | 留出域 | 策略 | 种子数 | 通过率 | 净回报 | 物理得分 | 保真度 | 无效动作率 |
|---|---|---|---:|---:|---:|---:|---:|---:|
| design | unseen | random_masked | 32 | 9.38% | 0.093372 | 0.093750 | 0.493207 | 0.0% |
| design | unseen | policy_untrained | 32 | 0.00% | 0.000000 | 0.000000 | 0.000000 | 0.0% |
| design | unseen | policy_ppo_sparse | 32 | 81.25% | 0.809656 | 0.812500 | 0.990147 | 0.0% |
| design | unseen | policy_ppo_shaped | 32 | 100.00% | 0.996500 | 1.000000 | 0.996984 | 0.0% |
| design | topology | random_masked | 32 | 0.00% | 0.000000 | 0.000000 | 0.228928 | 0.0% |
| design | topology | policy_untrained | 32 | 0.00% | 0.000000 | 0.000000 | 0.000000 | 0.0% |
| design | topology | policy_ppo_sparse | 32 | 0.00% | 0.000000 | 0.000000 | 0.743347 | 0.0% |
| design | topology | policy_ppo_shaped | 32 | 0.00% | 0.000000 | 0.000000 | 0.745225 | 0.0% |
| tomography | unseen | random_masked | 32 | 25.00% | 0.742866 | 0.847334 | 0.847334 | 0.0% |
| tomography | unseen | policy_untrained | 32 | 0.00% | 0.619141 | 0.728394 | 0.728397 | 0.0% |
| tomography | unseen | policy_ppo_trained | 32 | 100.00% | 0.972294 | 0.999500 | 0.999496 | 0.0% |

## 实验条件与消融

每臂 24 轮，每轮 24 条轨迹，合成折扣 0.95，层析折扣 1.0，PPO 裁剪 0.2。塑形臂的势能权重为 0.2。训练曲线记录每次更新前的采样轨迹。所有臂使用共同的训练种子和初始化。

训练器开发阶段检查过一批预实验样本，最终测试另取连续 32 个种子。统计单位是配对的目标种子，单次训练初始化。下表给出同域测试的净回报配对符号检验（双侧、未校正）。

| 任务 | 训练策略 | 对照 | 胜 / 负 / 平 | p |
|---|---|---|---:|---:|
| design | policy_ppo_sparse | random_masked | 26 / 3 / 3 | 1.52e-05 |
| design | policy_ppo_sparse | policy_untrained | 26 / 0 / 6 | 2.98e-08 |
| design | policy_ppo_shaped | random_masked | 30 / 0 / 2 | 1.86e-09 |
| design | policy_ppo_shaped | policy_untrained | 32 / 0 / 0 | 4.66e-10 |
| tomography | policy_ppo_trained | random_masked | 31 / 1 / 0 | 1.54e-08 |
| tomography | policy_ppo_trained | policy_untrained | 32 / 0 / 0 | 4.66e-10 |

同域新目标上，塑形相对稀疏奖励的通过率差为 +18.75 个百分点。

未见双波片域上，塑形相对稀疏奖励的通过率差为 +0.00 个百分点。

复现命令为 `.venv/bin/python -m liangguang.agents.rl_trainer`。JSON 保留参数、训练曲线、分种子结果及配对检验。
