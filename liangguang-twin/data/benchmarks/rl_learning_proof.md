# 五次 PPO 初始化的留出评测

目标态和层析每臂每次训练使用 28 × 24 条轨迹，评测关闭塑形。表中为五次初始化的均值 ± 样本标准差，目标态各域与层析各用 32 个冻结种子。JSON 含逐次训练参数、曲线、逐目标结果与初始化均值的双侧 95% Student t 区间。

设计策略共享六种元件排列、单 HWP 或固定 22° QWP 后接 HWP，以及 0–90° 的两度角度网格。所有臂共享 Jones 前向校准特征，PPO 学习选项权重。混合臂采用与塑形臂相同奖励，双拓扑各占一半训练预算。角度留出检验固定校准先验下的迁移。层析策略最多选择三次测量，共享最小二乘读出。

新增三族每臂训练 28 × 6 条轨迹，每族 32 个独立留出目标。六个角度分区各保留 Jones 校准残差最小的一组角度和透射率，策略学习排列与分区选择。
- distribution：共享 HWP、互补透射 PPBS 与两端口排列，以及 H/V/D 输入的 Born 概率校准。
- povm：共享 HWP、互补透射 PPBS 与两端口排列，以及实对称二效应的 Pauli 系数校准。
- transfer：共享单轨 HWP、等偏振衰减 PPBS 与单端口排列，以及绝对 Jones 矩阵校准。

| 任务 | 留出域 | 策略 | 通过率 | 物理得分 | 净回报 |
|---|---|---|---:|---:|---:|
| design | same_angle_single_plate | random_masked | 0.056 ± 0.026 | 0.056 ± 0.026 | 0.056 ± 0.026 |
| design | same_angle_single_plate | policy_untrained | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| design | same_angle_single_plate | policy_ppo_sparse | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.996 ± 0.000 |
| design | same_angle_single_plate | policy_ppo_shaped | 0.825 ± 0.391 | 0.825 ± 0.391 | 0.822 ± 0.390 |
| design | same_angle_single_plate | policy_ppo_mixed_topology | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.996 ± 0.000 |
| design | shifted_angle_single_plate | random_masked | 0.013 ± 0.017 | 0.013 ± 0.017 | 0.012 ± 0.017 |
| design | shifted_angle_single_plate | policy_untrained | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| design | shifted_angle_single_plate | policy_ppo_sparse | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.996 ± 0.000 |
| design | shifted_angle_single_plate | policy_ppo_shaped | 0.800 ± 0.447 | 0.800 ± 0.447 | 0.797 ± 0.446 |
| design | shifted_angle_single_plate | policy_ppo_mixed_topology | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.996 ± 0.000 |
| design | same_angle_double_plate | random_masked | 0.019 ± 0.017 | 0.019 ± 0.017 | 0.019 ± 0.017 |
| design | same_angle_double_plate | policy_untrained | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| design | same_angle_double_plate | policy_ppo_sparse | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| design | same_angle_double_plate | policy_ppo_shaped | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| design | same_angle_double_plate | policy_ppo_mixed_topology | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.995 ± 0.000 |
| design | shifted_angle_double_plate | random_masked | 0.006 ± 0.014 | 0.006 ± 0.014 | 0.006 ± 0.014 |
| design | shifted_angle_double_plate | policy_untrained | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| design | shifted_angle_double_plate | policy_ppo_sparse | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| design | shifted_angle_double_plate | policy_ppo_shaped | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| design | shifted_angle_double_plate | policy_ppo_mixed_topology | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.995 ± 0.000 |
| tomography | unseen | random_masked | 0.281 ± 0.080 | 0.869 ± 0.023 | 0.766 ± 0.028 |
| tomography | unseen | policy_untrained | 0.125 ± 0.038 | 0.826 ± 0.006 | 0.698 ± 0.008 |
| tomography | unseen | policy_ppo_trained | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.972 ± 0.000 |
| distribution | unseen | random_masked | 0.037 ± 0.041 | 0.037 ± 0.041 | 0.037 ± 0.040 |
| distribution | unseen | policy_untrained | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| distribution | unseen | policy_ppo_trained | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.993 ± 0.000 |
| povm | unseen | random_masked | 0.050 ± 0.028 | 0.050 ± 0.028 | 0.050 ± 0.028 |
| povm | unseen | policy_untrained | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| povm | unseen | policy_ppo_trained | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.993 ± 0.000 |
| transfer | unseen | random_masked | 0.044 ± 0.036 | 0.044 ± 0.036 | 0.044 ± 0.035 |
| transfer | unseen | policy_untrained | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| transfer | unseen | policy_ppo_trained | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.994 ± 0.000 |

- distribution 相对 random_masked 的配对通过率差 0.963，95% t 区间 [0.912, 1.013]，单侧配对符号检验 p=0.03125。
- distribution 相对 policy_untrained 的配对通过率差 1.000，95% t 区间 [1.000, 1.000]，单侧配对符号检验 p=0.03125。
- povm 相对 random_masked 的配对通过率差 0.950，95% t 区间 [0.915, 0.985]，单侧配对符号检验 p=0.03125。
- povm 相对 policy_untrained 的配对通过率差 1.000，95% t 区间 [1.000, 1.000]，单侧配对符号检验 p=0.03125。
- transfer 相对 random_masked 的配对通过率差 0.956，95% t 区间 [0.912, 1.000]，单侧配对符号检验 p=0.03125。
- transfer 相对 policy_untrained 的配对通过率差 1.000，95% t 区间 [1.000, 1.000]，单侧配对符号检验 p=0.03125。

预算和椭圆率特征尺度经过开发域预实验选择，最终留出使用独立种子。

四个合成域各有 32 个通过物理验证的构造。四族自定义任务的正构造与临界负例实测指标见 JSON。

## L3 主动层析逐初始化结果

| 策略 | 101 | 202 | 303 | 404 | 505 | 均值的 95% t 区间 |
|---|---:|---:|---:|---:|---:|---:|
| random_masked | 31.25% | 40.62% | 21.88% | 25.00% | 21.88% | 18.23%–38.02% |
| policy_untrained | 15.62% | 6.25% | 12.50% | 15.62% | 12.50% | 7.75%–17.25% |
| policy_ppo_trained | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00%–100.00% |

区间描述固定测试集上不同训练初始化的均值。光路未连接而验证器缺失保真度时按零计。

- same_angle_double_plate：混合训练相对同奖励单拓扑训练，通过率差 +1.000，保真度差 +0.1453，通过率的单侧配对符号检验 p=0.03125。
- shifted_angle_double_plate：混合训练相对同奖励单拓扑训练，通过率差 +1.000，保真度差 +0.2043，通过率的单侧配对符号检验 p=0.03125。
配对单位为初始化。各域共用训练参数和目标种子，探索性检验未作多重比较校正。

| 自定义目标 | 物理旋钮 | 正构造 | 临界内通过值 | 临界外拒绝值 |
|---|---|---:|---:|---:|
| target_state | angle_deg | 22.500000 | 26.564941 | 26.565323 |
| target_transfer | angle_deg | 0.000000 | 1.004028 | 1.004410 |
| target_distribution | t_h | 0.750000 | 0.779999 | 0.780002 |
| target_povm | t_h | 0.750000 | 0.779999 | 0.780002 |
