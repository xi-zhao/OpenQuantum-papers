# L5 等预算盲测

每次从空板开始，只提交一次。种子 [42, 101]，每次最多 80 步、12000 次前向评估。
隐藏划分指纹 `3c3a5e4036814936`。一次 Jones 模型求值或一次台面模拟各记一次，终局独立复核单列。
复跑同一隐藏划分需保留本机 data/.private/frontier.key，或沿用评估时设置的 LIANGGUANG_HOLDOUT_KEY。
离散搜索以 11.25° 和透射率 0.125 为初始间隔，三轮各细化四倍。三列通过率均以该行全部种子为分母。

| Task | Solver | n | Physics (Wilson 95%) | Manufacturable | Build-ready | Calls | Steps | Seconds | Failures |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| l5_bian_sic_povm | raw_grid_blind | 2 | 0% (0.0%–65.8%) | 0% | 0% | 80.0 | 80.0 | 9.212 | {'topology_mismatch': 2, 'opl_mismatch': 0, 'layout_infeasible': 0, 'shortcut_violation': 0, 'budget_exceeded': 0, 'physics_mismatch': 0} |
| l5_bian_sic_povm | graph_layout_blind | 2 | 50% (9.5%–90.5%) | 50% | 50% | 1080.0 | 2.0 | 0.040 | {'topology_mismatch': 0, 'opl_mismatch': 0, 'layout_infeasible': 0, 'shortcut_violation': 0, 'budget_exceeded': 0, 'physics_mismatch': 1} |
| l5_bian_sic_povm | graph_bilevel_blind | 2 | 100% (34.2%–100.0%) | 100% | 100% | 194.0 | 2.0 | 0.022 | {'topology_mismatch': 0, 'opl_mismatch': 0, 'layout_infeasible': 0, 'shortcut_violation': 0, 'budget_exceeded': 0, 'physics_mismatch': 0} |
| l5_gao_yang_lee_mzi | raw_grid_blind | 2 | 0% (0.0%–65.8%) | 0% | 0% | 80.0 | 80.0 | 5.068 | {'topology_mismatch': 1, 'opl_mismatch': 0, 'layout_infeasible': 1, 'shortcut_violation': 0, 'budget_exceeded': 0, 'physics_mismatch': 0} |
| l5_gao_yang_lee_mzi | graph_layout_blind | 2 | 0% (0.0%–65.8%) | 0% | 0% | 5348.0 | 2.0 | 0.206 | {'topology_mismatch': 0, 'opl_mismatch': 0, 'layout_infeasible': 0, 'shortcut_violation': 0, 'budget_exceeded': 0, 'physics_mismatch': 2} |
| l5_gao_yang_lee_mzi | graph_bilevel_blind | 2 | 100% (34.2%–100.0%) | 100% | 100% | 482.5 | 2.0 | 0.110 | {'topology_mismatch': 0, 'opl_mismatch': 0, 'layout_infeasible': 0, 'shortcut_violation': 0, 'budget_exceeded': 0, 'physics_mismatch': 0} |
