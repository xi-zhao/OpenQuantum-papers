# 双赛道离线盲演练

offline_assumed_inventory_synthetic_drift_rehearsal

台面适配、真实优势与新物理均待合作台实测。

每次曝光 0.024 秒，以 1200 个已知入射试次为通量参考。每个候选只用标定计数拟合重建器，搜索和封存预测各用独立批次，最终 MSE 来自留出批次。

理想四面体四端口线性反演的最坏 MSE 为 0.00750。两条赛道均按有限搜索预算选择对照，停止门槛和理论界见 JSON。

按 Huang 等的混态参数 p = 0.15、0.75 重算理想正交相位读出的全事件 CFI，分别为 0.49、0.25，纯态极限为 1。[Huang 等，式 2 和式 14](https://arxiv.org/html/2607.23978v1)

JSON SHA-256 `06243e8fb5970c5e4b4f6185c378ceff14bbe2b83b29bf56ffffab5584290091`

## track1_drift_4port_polarimetry · seed 42

停止原因 `no_resolvable_advantage`。原子候选 32 个。

| 已知对照 | 留出 MSE |
|---|---:|
| tetrahedron | 0.187341 |
| binary_analyzer | 1.00338 |
| bd_walk | 0.756489 |
| three_basis_switch | 0.119645 |

冻结候选的留出 MSE 为 1.00951。

干预差值预测区间 [-0.12397029580269564, 0.22645581965604283]，留出值 -0.0379052。
带符号预言检验未通过。

复跑命令 `.venv/bin/python -m liangguang.discovery.tracks --track track1_drift_4port_polarimetry --seeds 42 --max-evals 32`。

## track2a_correlated_drift_phase_sensing · seed 42

停止原因 `no_resolvable_advantage`。原子候选 32 个。

| 已知对照 | 留出 MSE |
|---|---:|
| lossless_readout | 0.0156357 |

冻结候选的留出 MSE 为 0.0216238。

干预差值预测区间 [-0.010365515937208266, -0.0005867698311139338]，留出值 -0.0055233。
带符号预言检验通过。

| ρ | Δ | 中性衰减 MSE | 完整收集 MSE |
|---:|---:|---:|---:|
| 0.0 | -0.00250479 | 0.0282663 | 0.0297816 |
| 0.25 | -0.0047056 | 0.0244649 | 0.0240945 |
| 0.5 | -0.0051225 | 0.016784 | 0.0171983 |
| 0.75 | -0.00719754 | 0.0111508 | 0.0110055 |
| 0.95 | -0.00808608 | 0.00512889 | 0.00475112 |

no_crossover_detected

复跑命令 `.venv/bin/python -m liangguang.discovery.tracks --track track2a_correlated_drift_phase_sensing --seeds 42 --max-evals 32`。

## track1_drift_4port_polarimetry · seed 101

停止原因 `no_resolvable_advantage`。原子候选 32 个。

| 已知对照 | 留出 MSE |
|---|---:|
| tetrahedron | 0.168998 |
| binary_analyzer | 1.00367 |
| bd_walk | 0.760991 |
| three_basis_switch | 0.0746171 |

冻结候选的留出 MSE 为 0.993711。

干预差值预测区间 [-0.06654542493672223, 0.16839685446989416]，留出值 0.0506316。
带符号预言检验通过。

复跑命令 `.venv/bin/python -m liangguang.discovery.tracks --track track1_drift_4port_polarimetry --seeds 101 --max-evals 32`。

## track2a_correlated_drift_phase_sensing · seed 101

停止原因 `no_resolvable_advantage`。原子候选 32 个。

| 已知对照 | 留出 MSE |
|---|---:|
| lossless_readout | 0.0170884 |

冻结候选的留出 MSE 为 0.0209686。

干预差值预测区间 [-0.00997352440340036, -0.0026324417378212317]，留出值 -0.00546272。
带符号预言检验通过。

| ρ | Δ | 中性衰减 MSE | 完整收集 MSE |
|---:|---:|---:|---:|
| 0.0 | -0.00510714 | 0.0312186 | 0.0328126 |
| 0.25 | -0.00416561 | 0.0249921 | 0.0235968 |
| 0.5 | -0.00376951 | 0.0174181 | 0.0161398 |
| 0.75 | -0.00629846 | 0.0106021 | 0.00916095 |
| 0.95 | -0.00797287 | 0.00499358 | 0.00289085 |

no_crossover_detected

复跑命令 `.venv/bin/python -m liangguang.discovery.tracks --track track2a_correlated_drift_phase_sensing --seeds 101 --max-evals 32`。
