# 公开论文目标盲测

六项主考题与一项连续腔附题均在本项目 PPO 训练集外。目标是论文启发的公开可观测量。数字容差、移台距离、有效储库和校准参数属于本平台。结构策略共享光路族、器件模型和物理搜索先验。公开论文与已有 L5 合同可被预先了解，外部模型的预训练覆盖未知。空板基线直接交卷。

种子 42, 101。误差均值仅含有读数的提交，空板记为缺测。

| 论文与体系 | 物理目标 | 策略 | 通过率 | 双蓝图 | 误差指标 | 均值 | 平均秒 |
|---|---|---|---:|---:|---|---:|---:|
| [Bian et al., PRL 114, 203602 (2015)](https://doi.org/10.1103/PhysRevLett.114.203602) · 单光子 | 四个四面体效应、固定端序、同一效率标定。最大概率误差 < 0.02。 | random_blind | 0.0% | 0.0% | max_prob_err | — | 0.000 |
| [Bian et al., PRL 114, 203602 (2015)](https://doi.org/10.1103/PhysRevLett.114.203602) · 单光子 | 四个四面体效应、固定端序、同一效率标定。最大概率误差 < 0.02。 | structured_blind | 100.0% | 100.0% | max_prob_err | 5.3774e-09 | 0.046 |
| [Xue et al., PRL 114, 140502 (2015)](https://doi.org/10.1103/PhysRevLett.114.140502) · 单光子 | 拟合公开的 H/R 逐步分布及末态偏振，中心复苏概率 > 0.90。 | random_blind | 0.0% | 0.0% | intermediate_distribution_error | — | 0.001 |
| [Xue et al., PRL 114, 140502 (2015)](https://doi.org/10.1103/PhysRevLett.114.140502) · 单光子 | 拟合公开的 H/R 逐步分布及末态偏振，中心复苏概率 > 0.90。 | structured_blind | 100.0% | 100.0% | intermediate_distribution_error | 2.2204e-16 | 0.076 |
| [Xiao et al., Nature Physics 16, 761 (2020)](https://doi.org/10.1038/s41567-020-0836-6) · 单光子 | 至少四层，左边界积累，去损耗对照质心漂移 < 0.25 格。 | random_blind | 0.0% | 0.0% | control_drift | — | 0.000 |
| [Xiao et al., Nature Physics 16, 761 (2020)](https://doi.org/10.1038/s41567-020-0836-6) · 单光子 | 至少四层，左边界积累，去损耗对照质心漂移 < 0.25 格。 | structured_blind | 100.0% | 100.0% | control_drift | 1.2449e-08 | 0.111 |
| [Hong, Ou & Mandel, PRL 59, 2044 (1987)](https://doi.org/10.1103/PhysRevLett.59.2044) · 双光子 HOM | 等光程零符合，移动单臂镜 1 mm 后符合概率回到 0.50 ± 0.02。 | random_blind | 0.0% | 0.0% | coincidence_probability | — | 0.000 |
| [Hong, Ou & Mandel, PRL 59, 2044 (1987)](https://doi.org/10.1103/PhysRevLett.59.2044) · 双光子 HOM | 等光程零符合，移动单臂镜 1 mm 后符合概率回到 0.50 ± 0.02。 | structured_blind | 100.0% | 100.0% | coincidence_probability | 0 | 0.312 |
| [Cardano et al., Science Advances 1, e1500087 (2015)](https://doi.org/10.1126/sciadv.1500087) · 光子 OAM | 三级 q-plate，ℓ = −3、−1、1、3 的目标概率为 1/8、1/8、5/8、1/8，TVD ≤ 0.03。 | random_blind | 0.0% | 0.0% | tvd | — | 0.000 |
| [Cardano et al., Science Advances 1, e1500087 (2015)](https://doi.org/10.1126/sciadv.1500087) · 光子 OAM | 三级 q-plate，ℓ = −3、−1、1、3 的目标概率为 1/8、1/8、5/8、1/8，TVD ≤ 0.03。 | structured_blind | 100.0% | 100.0% | tvd | 2.0817e-17 | 0.018 |
| [Gao et al., PRL (2026)](https://doi.org/10.1103/gwj5-2932) · 开放系统 | HV 与 I/4 各经同一共享浴，正向收敛到 Ψ−、反向到 Φ+。最小保真度 > 0.92，要求 CPTP。 | random_blind | 0.0% | 0.0% | max_steady_trace_distance | — | 0.000 |
| [Gao et al., PRL (2026)](https://doi.org/10.1103/gwj5-2932) · 开放系统 | HV 与 I/4 各经同一共享浴，正向收敛到 Ψ−、反向到 Φ+。最小保真度 > 0.92，要求 CPTP。 | structured_blind | 100.0% | 100.0% | max_steady_trace_distance | 2.048e-09 | 0.027 |
| [Pérot & Fabry, Bulletin astronomique 16 (1899)](https://doi.org/10.3406/bastr.1899.11401) · 连续腔 | 在 810 nm 共振，按指定自由光谱范围和反共振透射率合成对称无损腔。 | random_blind | 0.0% | 0.0% | max_power_error | — | 0.001 |
| [Pérot & Fabry, Bulletin astronomique 16 (1899)](https://doi.org/10.3406/bastr.1899.11401) · 连续腔 | 在 810 nm 共振，按指定自由光谱范围和反共振透射率合成对称无损腔。 | structured_blind | 100.0% | 0.0% | max_power_error | 4.3051e-11 | 0.002 |
