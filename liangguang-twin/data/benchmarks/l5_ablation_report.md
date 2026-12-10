# L5 等预算盲测

每次从空板开始，只提交一次。种子 [42, 101, 202]，每次最多 80 步、12000 次前向评估。
隐藏划分指纹 `3c3a5e4036814936`。一次 Jones 模型求值或一次台面模拟各记一次，终局独立复核单列。
复跑同一隐藏划分需保留本机 data/.private/frontier.key，或沿用评估时设置的 LIANGGUANG_HOLDOUT_KEY。
离散搜索以 11.25° 和透射率 0.125 为初始间隔，三轮各细化四倍。三列通过率均以该行全部种子为分母。

通过样本回放与原验证哈希一致，共 29 个。

| Task | Solver | n | Physics (Wilson 95%) | Manufacturable | Build-ready | Calls | Steps | Seconds | Failures |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| l5_bian_sic_povm | raw_grid_blind | 3 | 0% (0.0%–56.1%) | 0% | 0% | 80.0 | 80.0 | 6.968 | {'topology_mismatch': 2, 'opl_mismatch': 0, 'layout_infeasible': 1, 'shortcut_violation': 0, 'budget_exceeded': 0, 'physics_mismatch': 0} |
| l5_bian_sic_povm | graph_layout_blind | 3 | 33% (6.1%–79.2%) | 33% | 33% | 1080.0 | 2.0 | 0.042 | {'topology_mismatch': 0, 'opl_mismatch': 0, 'layout_infeasible': 0, 'shortcut_violation': 0, 'budget_exceeded': 0, 'physics_mismatch': 2} |
| l5_bian_sic_povm | graph_bilevel_blind | 3 | 100% (43.9%–100.0%) | 100% | 100% | 192.3 | 2.0 | 0.023 | {'topology_mismatch': 0, 'opl_mismatch': 0, 'layout_infeasible': 0, 'shortcut_violation': 0, 'budget_exceeded': 0, 'physics_mismatch': 0} |
| l5_gao_yang_lee_mzi | raw_grid_blind | 3 | 0% (0.0%–56.1%) | 0% | 0% | 80.0 | 80.0 | 4.303 | {'topology_mismatch': 1, 'opl_mismatch': 0, 'layout_infeasible': 2, 'shortcut_violation': 0, 'budget_exceeded': 0, 'physics_mismatch': 0} |
| l5_gao_yang_lee_mzi | graph_layout_blind | 3 | 0% (0.0%–56.1%) | 0% | 0% | 5348.0 | 2.0 | 0.213 | {'topology_mismatch': 0, 'opl_mismatch': 0, 'layout_infeasible': 0, 'shortcut_violation': 0, 'budget_exceeded': 0, 'physics_mismatch': 3} |
| l5_gao_yang_lee_mzi | graph_bilevel_blind | 3 | 100% (43.9%–100.0%) | 100% | 100% | 472.7 | 2.0 | 0.116 | {'topology_mismatch': 0, 'opl_mismatch': 0, 'layout_infeasible': 0, 'shortcut_violation': 0, 'budget_exceeded': 0, 'physics_mismatch': 0} |
| l5_xue_revival_qw | raw_grid_blind | 3 | 0% (0.0%–56.1%) | 0% | 0% | 80.0 | 80.0 | 6.761 | {'topology_mismatch': 1, 'opl_mismatch': 0, 'layout_infeasible': 2, 'shortcut_violation': 0, 'budget_exceeded': 0, 'physics_mismatch': 0} |
| l5_xue_revival_qw | graph_layout_blind | 3 | 33% (6.1%–79.2%) | 33% | 33% | 596.0 | 2.0 | 0.070 | {'topology_mismatch': 2, 'opl_mismatch': 0, 'layout_infeasible': 0, 'shortcut_violation': 0, 'budget_exceeded': 0, 'physics_mismatch': 0} |
| l5_xue_revival_qw | graph_bilevel_blind | 3 | 100% (43.9%–100.0%) | 100% | 100% | 203.0 | 2.0 | 0.046 | {'topology_mismatch': 0, 'opl_mismatch': 0, 'layout_infeasible': 0, 'shortcut_violation': 0, 'budget_exceeded': 0, 'physics_mismatch': 0} |
| l5_xiao_nhse_walk | raw_grid_blind | 3 | 0% (0.0%–56.1%) | 0% | 0% | 80.0 | 80.0 | 6.763 | {'topology_mismatch': 1, 'opl_mismatch': 0, 'layout_infeasible': 2, 'shortcut_violation': 0, 'budget_exceeded': 0, 'physics_mismatch': 0} |
| l5_xiao_nhse_walk | graph_layout_blind | 3 | 100% (43.9%–100.0%) | 100% | 100% | 668.0 | 2.0 | 0.106 | {'topology_mismatch': 0, 'opl_mismatch': 0, 'layout_infeasible': 0, 'shortcut_violation': 0, 'budget_exceeded': 0, 'physics_mismatch': 0} |
| l5_xiao_nhse_walk | graph_bilevel_blind | 3 | 100% (43.9%–100.0%) | 100% | 100% | 202.3 | 2.0 | 0.068 | {'topology_mismatch': 0, 'opl_mismatch': 0, 'layout_infeasible': 0, 'shortcut_violation': 0, 'budget_exceeded': 0, 'physics_mismatch': 0} |
| l5_zhu_quantum_switch | raw_grid_blind | 3 | 0% (0.0%–56.1%) | 0% | 0% | 80.0 | 80.0 | 6.665 | {'topology_mismatch': 0, 'opl_mismatch': 0, 'layout_infeasible': 0, 'shortcut_violation': 3, 'budget_exceeded': 0, 'physics_mismatch': 0} |
| l5_zhu_quantum_switch | graph_layout_blind | 3 | 100% (43.9%–100.0%) | 100% | 100% | 8.0 | 2.0 | 0.254 | {'topology_mismatch': 0, 'opl_mismatch': 0, 'layout_infeasible': 0, 'shortcut_violation': 0, 'budget_exceeded': 0, 'physics_mismatch': 0} |
| l5_zhu_quantum_switch | graph_bilevel_blind | 3 | 100% (43.9%–100.0%) | 100% | 100% | 8.0 | 2.0 | 0.266 | {'topology_mismatch': 0, 'opl_mismatch': 0, 'layout_infeasible': 0, 'shortcut_violation': 0, 'budget_exceeded': 0, 'physics_mismatch': 0} |
| l5_gao_chiral_dissipation | raw_grid_blind | 3 | 0% (0.0%–56.1%) | 0% | 0% | 80.0 | 80.0 | 1.038 | {'topology_mismatch': 0, 'opl_mismatch': 0, 'layout_infeasible': 0, 'shortcut_violation': 3, 'budget_exceeded': 0, 'physics_mismatch': 0} |
| l5_gao_chiral_dissipation | graph_layout_blind | 3 | 100% (43.9%–100.0%) | 100% | 100% | 157.0 | 2.0 | 0.024 | {'topology_mismatch': 0, 'opl_mismatch': 0, 'layout_infeasible': 0, 'shortcut_violation': 0, 'budget_exceeded': 0, 'physics_mismatch': 0} |
| l5_gao_chiral_dissipation | graph_bilevel_blind | 3 | 100% (43.9%–100.0%) | 100% | 100% | 30.0 | 2.0 | 0.017 | {'topology_mismatch': 0, 'opl_mismatch': 0, 'layout_infeasible': 0, 'shortcut_violation': 0, 'budget_exceeded': 0, 'physics_mismatch': 0} |
