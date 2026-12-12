# 量光孪生 · LiangGuang Twin v4.0.1

量光孪生提供一个自由空间量子光学实验台。研究者在 Web Studio 拖放器件，Agent 通过 Python、Gymnasium、REST 或 MCP 在同一物理模型中搭建、测量并提交光路。环境记录轨迹，由数值验证器计算奖励。

## 实验与评测范围

- **13 类基础器件**覆盖 PPKTP 源、分色镜、滤光片、BD、HWP、QWP、PBS、BS、反射镜、透镜、光纤耦合器、SMF 和 APD。沙箱支持 16×9、24×9、28×9、32×12、36×14 五种面包板。逻辑图、毫米孔位图与光学元件 BOM 可以一并导出。
- **27 个注册任务**包含 15 个 L1–L4 任务（校准 5、逆向设计 5、预算测量 3、综合流程 2）、6 个 L5 空板盲测任务和 6 个多自由度校准任务。此外，`CustomDesignTask` 可按种子生成目标态、POVM、分布、传输矩阵、双光子 HOM 与 OAM 行走六族设计题。
- **74 项物理验证**包含 24 项跨求解器与精细物理检查（覆盖 QuTiP 5.3、Perceval SLOS、LightPipes LG Gouy 相位、BK7 道威棱镜 Fresnel TIR、主动前馈因果时序与非高斯光子减法/加法猫态 Wigner 负性）、40 项文献目标检查，以及 10 项 Level-3 公开实测与 Sim-to-Real 标定（含薛鹏组官方 Source Data 与 Dada 2011 / Lu 2018 / Eberle 2013 / Neergaard-Nielsen 2006 四篇 arXiv 一手实测留出标定）。实验台提供 24 项论文模板及 11 项多自由度/混合实验模板。
- **56 个 MCP 工具**支持建台、编辑、计数、符合测量、扫描、提交、图编译、导出、主动前馈、非高斯猫态、多自由度公开实测标定，以及多自由度候选拓扑筛选与连续参数优化。
- **冻结基准**提供 L5 六题 × 三种策略的 18 行对照、四族设计与 L3 层析的五初始化 NumPy PPO 证据，以及六道公开论文盲测和连续腔附题。其结论限于报告给出的种子、动作集、求解预算与训练初始化。盲测验收器保留独立的探针流，冻结 PPO 实验在本次调用内固定探针，便于跨机器复核。蓝图给出仿真布局和装调参考，实际搭建仍需核对元件规格、安装间隙与现场标定。系统辨识结果随输入计数和噪声模型变化。

实验组可从器件与端口约定、毫米蓝图打印和标定 CSV 开始。[实验组协作指南](docs/LAB_COLLABORATION_GUIDE.md)

## v4.0.1 核心新能力与实验准备状态

v4.0.1 在 v4.0.0 四条主线基础上完成了全量对抗审查漏洞收口：

1. **主动经典前馈与非高斯 CV-DV 混合光子学**：支持隐形传态、四光子纠缠交换与 4 比特线性簇态 MBQC 的因果延迟前馈（光纤缓冲 vs 电学延迟、切换效率与误触发率），以及基于 QuTiP Fock 空间的光子减法/加法薛定谔猫态（二维 Wigner 负性热图、精确 50% 损耗阈值与 PNRD/阈值 APD 对比）。
2. **精细物理、商业料号接线表与 Studio 3D 立体实验台**：新增经 LightPipes.Forvard 验证的 LG 模 Gouy 相位、银镜/BK7 道威棱镜 Fresnel TIR 偏振相移、23 类器件商业参考料号与光纤/RF/TTL/前馈接线表，以及主实验台一键可拖拽旋转的「3D 立体视图」。
3. **四自由度 arXiv 公开实测数据留出标定**：内置 Dada 2011（OAM CGLMP d=2..14）、Lu 2018（频率箱 QFP）、Eberle 2013（1550 nm CV EPR 零参数留出）与 Neergaard-Nielsen 2006（光子减法猫态）四套一手实测数据与 `POST /api/calibration/multidof`。
4. **多自由度候选拓扑筛选与连续优化引擎 (`liangguang invent`)**：覆盖 6 大多自由度目标家族，在每族预设候选拓扑上执行库存剪枝、等预算随机对照、多自由度连续参数优化、指定负对照检验、蒙特卡洛公差测试与四阶段蓝图/执行单打包，并在 Studio 提供工作台一键载入主实验台。

Studio「搭建自检」、`dual_blueprint()` 和实验执行单共用四项状态。先看 `export_ok` 是否允许生成参考图，再看 `installable` 是否满足设计安装条件。十一套多自由度/混合预设都提供分段检查点、读出目标与模型预测。实测栏留空。

| 字段 | 通过条件 |
|---|---|
| `topology_verified` | 光图有效，端口完备性残差小于 10⁻⁶，数值截断概率不超过 10⁻⁶。连续变量台使用高斯物理性检查。 |
| `mechanical_clearance_verified` | 台幅足够、支座无碰撞、水平净宽和竖直净高均通过。 |
| `interface_and_calibration_ready` | M6 目录设计可用。含光纤、RF 或 OPO 接口占位的方案须另核料号、接线与标定。 |
| `lab_bench_verified` | 当前恒为 false。只有真实计数导入并核验后才有实台证据。 |

`installable` 要求前三项通过、`numerical_converged` 为真且没有组态等错误。三维布局按 (x,y,z) 追踪全部分支，BOM 和毫米侧视图逐束列出高度。三维行走预设采用 250 μm 设计束腰和 0.75 mm 最小净空半径，实际高斯半径更大时按大值核算。例图覆盖 100、104、108 mm 三层和九路 APD。

本版统一了整体升降光路时的相干长度处理、共模双光子的交换振幅和 APD 门控、抖动、死时间计数。Perceval 遇到未实现的源或器件会明确报错。QFP 用双输入传递矩阵核算门性能，发现任务另查拓扑与响应等价性，并以独立重装和配对区间检验增益。三项空台基准的合成测试没有确认新发现。详见[实验组协作指南](docs/LAB_COLLABORATION_GUIDE.md)。

## Studio 全自由度实验台

在「前沿光学与标定」选择「全自由度实验台 (8-DOF)」。能力矩阵覆盖偏振、空间路径、OAM、径向模、时间箱、频率箱、光子数与连续变量。超纠缠预设联合编码偏振与时间箱。选择任一预设的「载入主实验台」后，可切换 Z 平面、编辑单个器件并查看探测谱。

23 类器件包含上列 13 类基础件，以及 QPLATE、SLM、DOVE、OAM_SORTER、DELAY_LINE、EOM、PULSE_SHAPER、WDM、SQUEEZER 和 HOMODYNE。独立分析区可扫描压缩量、损耗和本振相位，比较单模边缘态与双模 EPR 关联，或切换 TMSV 和 WCS 观察数分辨概率与阈值点击率。

| 台面 | 预设 ID | 对应 RLVR 任务 |
|---|---|---|
| 三维光路中的二维量子行走 | `dof_3d_2d_walk` | `md_3d_spatial_walk` |
| 自旋轨道转换与道威棱镜奇偶分选 | `dof_oam_parity_sorter` | `md_oam_parity_and_spin_orbit` |
| 三维轨道角动量纠缠与 CGLMP 投影 | `dof_oam_entanglement_cglmp` | 自由探索 |
| Franson 时间箱纠缠干涉 | `dof_franson_time_bin` | `md_franson_chsh` |
| 六步时间复用量子行走 | `dof_time_multiplexed_walk` | 自由探索 |
| 频率箱 Hadamard 门 | `dof_qfp_freq_hadamard` | `md_qfp_freq_hadamard` |
| 偏振与时间箱超纠缠 Bell 态分析 | `dof_hyperentangled_bsm` | `md_hyperentangled_bsm` |
| 双模压缩 EPR 与零拍测量 | `dof_cv_epr_squeezed` | `md_cv_epr_squeezed_metrology` |

「任务题库」列出 27 题，可筛选 6 个多自由度挑战。「Agent 探索」提供第四个世界 `multidof_discovery`，「AI 发明」支持 6 大多自由度家族预设候选拓扑筛选与连续参数优化。本地物理验证套件通过 **74/74** 项，可运行 `liangguang validate --out-dir ./validation` 查阅各项参考、指标与容差。

## 光子数与零拍读出

在 PPKTP 的 `params` 中设置 `source_kind="wcs", mu=0.3`、`source_kind="tmsv", r=0.4` 或 `source_kind="fock", fock_photons=2`。TMSV 的 `p=tanh(r)²` 也可直接指定。`pulse_rate_hz` 表示每秒制备次数。APD 的 `photon_number_probs` 给出经过光路损耗和量子效率后的每脉冲分布，`multidof["photon_number"]["pnrd_vs_threshold"]` 记录截断尾概率和阈值点击概率。四模偏振 SPDC 的 `chsh` 使用可见度换算，`threshold_chsh` 使用四个标准角度的阈值符合直接计算。

离散引擎在 `multidof.provenance` 中记录输入光子数、可区分性假设、计数分母及数值截断概率。共用输出的两光子默认执行玻色交换，可通过源参数 `distinguishable_arms=true` 保留臂标签。截断概率超过 10⁻⁶ 时须提高截止或传播步数，未收敛的频率台面无法导出。

`multidof.readout_semantics` 区分光学占据与点击。APD 的 `exact_prob` 是理想选箱下的平均光子占据。同端双光子可使它超过 1。普通符合的 `exact_prob` 是每对的理想概率，合束 TMSV 则为含 QE 的每脉冲联合阈值点击概率。阈值点击率按 1 − P(0) 换算，PNRD 累加检出光子。真符合率考虑双端死时间，符合计数还包括偶然匹配。同端的双占据记录用于光子数分析，单台阈值 APD 只能给出一次点击。

时间门以 `time_gate_bin` 为中心。`gate_width_ps` 是全宽，默认取 1000 ps 与箱间距的较小值。`time_jitter_ps` 为高斯半高全宽，默认 350 ps。每端对所有时隙积分，邻箱可能漏入。差时直方图单独按双端抖动方差之和卷积。设两端抖动为零可检验理想门。箱间距优先读取 `graph_metadata.time_bin_width_ps`，其次按一致的延迟线规格推断，冲突时采用 1000 ps 参考时钟。

高斯求解使用 ℏ = 2，模式按 (x₁, p₁, x₂, p₂, …) 排列，真空方差为 1 SNU。压缩角指定短轴方向，位移为复振幅 α，每个零拍探测器按本振相位和量子效率采样。电子噪声功率以相对于真空方差的 dB 值输入，同次模拟中的各通道保留联合采样相关性。`multidof["cv"]` 包含协方差矩阵、单标准差 Wigner 椭圆与 EPR 诊断。理想相位匹配 MZI 的解析参考和实际纯态分束器输出的差分相位 QFI 分别保存在 `ideal_mzi_reference` 和 `differential_phase_qfi`。

在 Studio 的「多自由度前沿实验 (v3.1)」中选择台面，或运行 `liangguang run-sheet --preset dof_franson_time_bin --out ./franson`。Franson 操作单含全时隙直方图和四组双端中央时隙设置；CGLMP 操作单列出两臂全部 36 个投影。

## 多自由度 Agent 入口

运行 `liangguang tasks --tier MULTIDOF` 可查看六项挑战。`LiangGuangEnv.reset(task_id=...)` 返回可编辑的器件和参数，`PhysicsExpertAgent` 可通过同一动作接口求解。Franson 验收使用双端中央时间窗，并逐端口检查两个边峰。Bell 态分析按四种输入中最低的判别准确率计分，压缩台可通过实际本振象限的 Duan–Simon 判据，或通过分束器输出的差分相位 QFI 与总输入光子数 SQL 之比。

`GET /api/dof/capabilities` 为每个自由度提供可直接提交至 `POST /api/physics/multidof` 的请求。任务目录接受 `include_multidof=true` 和 `include_frontier=true`。独立的高斯与光子数分析分别用 `/api/physics/cv-gaussian`、`/api/physics/photon-number`。MCP 提供相同的目录和物理分析入口。运行 `liangguang dof-demo --preset dof_qfp_freq_hadamard --out ./qfp` 可同时查看门保真度、子空间成功率并生成蓝图和操作单。

`ScientificExplorationEnv("multidof_discovery")` 和 `GymnasiumExplorationEnv(arena_id="multidof_discovery")` 提供六种台面。Agent 可按紧凑观测的 `available_actions` 测量、干预和登记假说，也可通过 `propose_bench` 提交带模板标识的台面。封存后在六次独立重装上检验干预效应。探索目录使用 `include_multidof=true` 列出第四个场景。

### 从单个光源开始探索

在第四场景中用 `reset(options={"blank_task": "dual_plane"})` 从单个 PPKTP 开始。也可在首次试测前提交 `propose_bench`，参数为 `{"blank_task": "spin_oam"}` 或 `{"blank_task": "frequency_router"}`。空台只接受逐件安装和调参，最多 16 件器件，按安装顺序标记 APD 0 和 1。开放端使用 `[x,y,z,方向,允许模式]`。例如下面的 Gym 动作把 H、V 输入分到相同 xy 的两层。

```python
from liangguang.env.exploration import GymnasiumExplorationEnv

env = GymnasiumExplorationEnv(arena_id="multidof_discovery")
obs, info = env.reset(seed=42, options={"blank_task": "dual_plane"})
for move in ["append_0_V_BD", "append_0_APD", "append_0_APD",
             "measure_pilot", "seal_and_submit_claim"]:
    index = env.action_names.index(move)
    assert obs["action_mask"][index]
    obs, reward, done, truncated, info = env.step(index)
print(info["record"]["verdict_card"])
```

运行 `python -m liangguang.discovery.multidof_discovery` 得到 20 个固定实例的合成基准。增量搜索在给定的单器件操作中枚举八种组合。每种方法每实例消耗 8 次先导评估和 6 次独立重装，每次 1,000 个入射光子。在线封存把已用先导次数计入预算，连同六组对照合计 98,000 个光子。小库存穷举仅覆盖预定义的八种配置，分别为三组 |ℓ| 分流选择、三个有序频率器件的全部子集、BD 的轴向与位移符号和偏振选择。求解率按六次重装全部达标统计。前向次数按求解器调用统计，双频箱输入由同一传递矩阵并行传播。

自旋与 OAM 任务逐一探测 H、V 与 ℓ=−2…2，空间任务要求 H、V 分别到 z=0、1。两者均要求每个输入的已收集光子正确率超过 90%，绝对正确率至少 48%。频率任务将两个逻辑输出的点击率乘以分光平衡因子和过程保真度，要求得分至少 0.36、保真度至少 0.99、子空间成功率至少 0.66，每列相对不平衡小于 0.25。相位由仿真器的相干传递矩阵提供，实际测量还需相敏探针。

`CALIBRATED_INTERVENTION_ONLY` 表示登记的干预复测通过，`ROUTING_SOLVED_ONLY` 表示空台功能达标。两者发现分均为零。只有通过功能、拓扑与响应非等价审查，且在独立重装上对各基线的配对差值双侧 95% 区间下限均为正，才可判为 `CONFIRMED_DISCOVERY`。此裁决限于仿真库存、搜索空间和读出协议。

## 从光路到操作单

```sh
liangguang run-sheet --preset he2026_hardy_kcbs --out ./hardy-kcbs
```

在 Studio 选择这项模板，可全览五个模块、聚焦支路、按物号查看 M6 锚孔，再切换 A1/A2 与五个兼容上下文。执行包内的论文排布图、毫米安装图、BOM、JSON/Markdown/A4 HTML 操作单与 A4 拼接页共用同一 SHA-256。物理编译或组态验收失败时 CLI 返回非零退出码和冲突详情。

该模板按 Fig. 3 的支路与 BD1–BD11 实现 Table 1 Point 3。库存 PPKTP 替代论文的双 BBO 源，两臂各加 3 nm 滤片。BD 采用同向走离并平移制备段的参考轨。每组记录八个单计数和十二个符合对，报告真符合、偶然符合与期望计数，供现场逐项填写。仿真内的目录器件参数、标称安装尺寸和实测栏可在操作单核对。[原论文 Fig. 3 与 Table 1](https://arxiv.org/pdf/2612.00049v1#page=9)

## 任意角度光路与光学腔

运行 `liangguang ray2d --preset fabry_perot --phase-detune-deg 30 --svg-out fp.svg` 可获取探测器读数与 1:1 毫米蓝图。另两个预设为 `triangular_sagnac` 和 `bowtie_ring`。Studio「前沿光学与标定」可调整光路并查看相位扫描。REST 入口为 `POST /api/physics/continuous-ray`，MCP 工具为 `simulate_continuous_2d_ray`。传入 `{"preset":"bowtie_ring","params":{"perimeter_mm":240}}`，或用 `bench` 传入自定义台面。自定义扫描改变列表中首个光学元件的公共散射相位。

源的 `emit_deg` 与器件的 `normal_deg` 均从 +x 向 +y 计角，SVG 中 +y 向下。每个 APD 按落点和方向区分空间模式，再以偏振内积、载波相位和高斯时间重叠计算同模式光包的功率。可分别指定元件的 `carrier_delay_mm` 与 `group_delay_mm`。默认采用连续波，指定 `coherence_length_um` 或 IF 的 `bandwidth_nm` 可建模有限相干包络。跟踪器在闭合标量反馈环上求和全部后续往返，其余路径按深度和强度截断，并报告截断光束功率。

腔长决定自由光谱范围。两个腔预设在 810 nm 将公共散射相位调到最近共振，`phase_detune_deg` 以此为零点。三角 Sagnac 的两块半波片分别固定在 0° 和设定角 θ。两向通过波片的次序相反，外加方向性相位差 φ 后，T 端口功率为 [1 + cos(4θ) cos(φ)]/2。

## 自由搭建台面的三种求解器

Perceval 对应 Fock 多光子网络，LightPipes 传播 OAM 矢量场，QuTiP 演化共享储库 Lindblad 方程。三者均可读取自由搭建的台面。

运行 `liangguang bench-physics --mode multiphoton` 可演练 HOM，也可将模式改为 `oam` 或 `lindblad`。增加 `--bench bench.json` 可读取自己的 `BenchState`。REST 使用 POST，路径前缀为 `/api/sessions/{session_id}/`。MCP 使用同名 Python 求解器工具并传入 `session_id`。精确读数遵守盲测会话限制。

| 模式 | REST 会话路径后缀 | MCP 工具 | 台面输入与测量 |
|---|---|---|---|
| multiphoton | `simulate-multiphoton` | `simulate_multiphoton_bench` | PPKTP 可用 `fock_photons=[1,1]` 从 signal 和 idler 各发射一个同偏振光子。双臂镜面和滤光片决定到达合束器的高斯时间重叠。按 APD ID 顺序输出占据数和绝对概率。 |
| oam | `simulate-oam-bench` | `simulate_oam_bench` | 单束路径上的 QWP/HWP 提供硬币操作。波片上的 `oam_q_plate_q`、`oam_delta_deg` 指定自旋轨道耦合，`spp_charge` 指定螺旋相位绕数。返回理想量子行走的 OAM 边缘分布，以及分别传播 H、V 场后得到的强度和两个相位图。 |
| lindblad | `simulate-open-system` | `simulate_open_system_bench` | 两条 PPKTP 臂各通向一个 APD。两臂同阶段的 PBS 通过同一 `reservoir_id` 和 `reservoir_rate` 声明有效共享储库。波片上的 `drive_axis`、`drive_angle_rad` 指定局域脉冲。可选输入 `direction` 为 CW 或 CCW，`initial_rho` 可取 HV、mixed 或密度矩阵。 |

多光子模型支持 2–4 光子和最多 12 个空间模式。带 `fock_photons` 的多个源可分别注入实际布线的空间入口。单源的 `input_modes` 也可指定源出口及分束器开放入口的占据索引。双光子模型区分 Bell 源和显式制备的 Fock 对。符合谷的 `coincidence_probability` 按两个光子都被收到的事件归一化，`unconditional_coincidence_probability` 保留光学与探测损耗。三、四光子分布使用不可分辨 Fock 输入。

OAM 场以 810 nm 传播。相邻器件的孔位距离决定传播长度，节点的 `prop_z_mm` 可覆盖出射段长度，`clear_aperture_mm` 给出该平面的孔径直径。强度图保留孔径截断后的绝对功率。自定义 `oam_walk` 任务可传 `oam_distribution`，用整数的十进制字符串作为键。默认三步硬币角为 0°、0°、45°，在 ℓ = −3、−1、1、3 上得到 1/8、1/8、5/8、1/8。数值 Gym 延用既有观测形状，OAM 张量的前 88 位按电荷分箱，索引 88 和 89 分别记录最低电荷除以 128 与箱宽除以 3，完整目标见 reset 返回的 info。

共享储库实现有效的双比特奇偶校验耗散。两个跳算符分别为 √γ X₁(I+Z₁Z₂)/2 和 √γ Z₁(I+X₁X₂)/2。每段由连续 `cycle_index` 和正的 `duration` 排序，频率和速率使用同一时间单位。示例依次执行单臂 Y 脉冲、共享耗散和双臂 X 脉冲，反转时沿同一张表逆序执行。默认经过四个周期读出，同时返回周期映射的不动点、耗散段 Liouvillian 谱隙、Floquet 谱隙与 Choi 审计。双臂布局图表示有效耦合的安装位置，共享浴的微观硬件实现与标定属于实验输入。

## 多初始化 PPO 与留出目标

v2.2.0 回归集包含 414 项测试，其中 12 项覆盖多组态协议、论文排布、分页计量、数据接口与事务导出。Gymnasium 官方检查覆盖两种 JSON 模式、MultiDiscrete 和 Box 数值模式。L5 六题各取三个冻结种子，双层图搜索在 18/18 次达到双蓝图验收。原始网格与图布局对照可在同一报告中查阅。

目标态与层析的 PPO 每次训练 28 轮，每轮 24 条轨迹。表中为 5 个独立初始化在相同 32 个冻结目标上的通过率（%，均值 ± 样本标准差）。单波片使用 HWP，双波片先放固定 22° QWP 再放 HWP，表头角度均指后者的目标角度。128 个目标均经光路构造和终端验证。

| 策略 | 单波片 3–20° | 单波片 25–40° | 双波片 3–20° | 双波片 25–40° |
|---|---:|---:|---:|---:|
| 掩码随机 | 5.6 ± 2.6 | 1.2 ± 1.7 | 1.9 ± 1.7 | 0.6 ± 1.4 |
| 训练前 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 |
| 单拓扑 · 稀疏 PPO | 100.0 ± 0.0 | 100.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 |
| 单拓扑 · 塑形 PPO | 82.5 ± 39.1 | 80.0 ± 44.7 | 0.0 ± 0.0 | 0.0 ± 0.0 |
| 混合拓扑 · 塑形 PPO | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 |

所有策略共享六种轨道排列、两种波片组合及 Jones 前向校准特征。混合训练把相同预算平分给两种拓扑。域外角度结果依赖这个校准先验；双波片结果衡量训练覆盖后的未见目标泛化。仅单波片训练的两臂在两组双波片目标上均为 0%。相对单拓扑塑形，混合训练在两个双波片域的平均保真度分别提高 0.1453 和 0.2043。五个配对初始化均改善，单侧符号检验 p=0.03125，双侧 p=0.0625，各域检验未作多重比较校正。

L3 主动层析每次最多采三组计数，所有臂共用最小二乘读出。随机、训练前、稀疏 PPO 的通过率分别为 28.1 ± 8.0%、12.5 ± 3.8%、100 ± 0%。评测统一关闭塑形，全部动作合法。逐初始化参数、逐目标记录及 95% t 区间随包发布。[完整结果](data/benchmarks/rl_learning_proof.md)

新增三族从空板开始，每次初始化训练 28 轮、每轮 6 条轨迹。五次初始化共用 32 个冻结留出目标，每族使用独立的种子段。相同策略在评测期间读取数值目标张量，关闭奖励塑形。下表给出跨初始化均值，± 表示样本标准差。

| 合成目标 | 掩码随机通过率 | 训练前通过率 | PPO 通过率 | PPO 平均净回报 |
|---|---:|---:|---:|---:|
| 双端口条件分布 | 3.75 ± 4.07% | 0% | 100 ± 0% | 0.9933 |
| 双端口部分投影 POVM | 5.00 ± 2.80% | 0% | 100 ± 0% | 0.9933 |
| 单臂被动转移矩阵 | 4.38 ± 3.56% | 0% | 100 ± 0% | 0.9943 |

三种策略共享六种排列和 Jones 前向校准。在六个角度分区内分别搜索波片角和 PPBS 透射率，策略学习元件次序与分区权重。分布与 POVM 覆盖经 HWP 旋转的一对互补实效应，转移矩阵覆盖单 HWP 接等偏振衰减。三族的物理得分是验收器的二值输出。它们的实测误差分别为总变差距离、最大概率误差和转移误差。共用 JSON 格式中的保真度字段对这三族以 0 占位，Studio 显示为缺测。五个初始化上的配对改善均为正，单侧符号检验 p=0.03125，未作多重比较校正。JSON 记录逐目标误差、两对照的配对差和 95% t 区间。[训练与留出结果](data/benchmarks/rl_learning_proof.md)

## 公开论文留出考卷

`liangguang paper-bench --solvers random_blind,structured_blind --seeds 42,101` 运行六项主考题，随后执行 Pérot–Fabry 连续腔附题。主考题依次验收四面体 SIC 效应、量子行走复苏、非厄米边界积累、双光子 HOM 延迟对照、三级 OAM 概率分布，以及同一共享浴对 HV 和混态的双向 Bell 态制备。附题按自由光谱范围与 Airy 透射谱验收。六项主考题在两个种子上均有可输出双蓝图的解，空板基线 0/12。连续腔物理验收 2/2，目前只输出毫米光路图。[论文、验收指标与逐题结果](data/benchmarks/paper_generalization_report.md)

这份考卷检验本项目 PPO 训练集外的公开物理目标。结构盲解可使用通用图搜索、参数化布局与器件前向模型。外部模型只收到公开契约、台面和过程观测，预训练时是否接触过这些论文未知。运行 `liangguang paper-bench --agents llm --llm-model MODEL --llm-base-url URL --llm-timeout-s 30` 可接入 OpenAI 兼容服务。回环测试覆盖模型生成动作、空板编辑和终端判分。

评测中心显示当前成绩。REST 使用 `GET /api/benchmarks/paper-generalization` 与 `POST /api/benchmarks/paper-generalization/run`，每个服务进程同时接受一个任务，每次最多 84 个回合。MCP 使用 `list_paper_generalization_tasks` 与 `get_paper_generalization_report`。CLI 与 REST 默认将新运行写入 `data/benchmarks/runs/`，读取时优先使用新结果，其次读取包内冻结资源。

自定义分布诊断检验是否存在归一化量子比特 POVM；对偏振依赖损耗后再归一化的计数，需另行建模。REST 采样与建台响应均含 `feasibility`，建台传 `strict_feasibility=true` 会对不满足该模型的分布返回 422。数值观测保留所有目标坐标，使用 float32 表示，原始双精度值可从 JSON 观测读取。

数值 Gym 的 `custom_goal_tensor` 采用 Python 半开切片。`[0:4]` 是态、POVM、分布、传输的 one-hot 编码，索引 4、5 分别为干涉标志和目标端口数除以 8（态目标允许任意端口数，记为 0）。`[6:9]` 为 Z、X、Y 顺序的 Stokes 分量，`[9:33]` 为 6 个效应各自的 I、X、Y、Z 系数，`[33:81]` 为 H、V、D、A、R、L 六行八列的概率，`[81:89]` 按行存储 Jones 矩阵的实部、虚部。`[89:95]` 存储各族验收阈值，顺序见 `CUSTOM_LIMITS`，随后是 `min_throughput`。`custom_goal_mask` 的前 6 位标记有效输入，随后 8 位标记有效端口，最后两位按低位在前编码家族索引。

命令行评测可通过 `liangguang eval --agents llm --llm-model MODEL --llm-base-url URL --llm-timeout-s 10 --llm-max-parse-retries 1` 接入兼容服务。解析重试耗尽或 HTTP 超时会提交当前实验台，诊断随轨迹与评测报告返回。GRPO 组用 `has_group_variance` 标记奖励是否有变化，DPO 的跨种子后备配对默认每任务最多 64 对。

## v2.0 自主发现内核与双赛道离线盲演练

内核在假设实物库存上用原子操作生成光路，按拓扑、理想测量算符和漂移响应裁剪等价候选。候选和强基线分别完成调参，再用独立批次检验留出 MSE 与预先封存的带符号机理预言。绝对光子账本保留未探测事件，三维传播跟踪各端口的耦合与损耗。

种子 42、101 各运行一次四端口抗漂移偏振重建（Track 1）和相关漂移相位估计（Track 2A），每次预算 32。四次均以 `no_resolvable_advantage` 停止。Track 2A 两个种子的带符号预言均通过，五个相关系数上均未检测到优势交叉。结论限于假设库存、合成漂移与这些预算。实体台适配、实际优势和新物理均待合作台实测。[冻结报告](data/benchmarks/v2_discovery_rehearsal.md)

```sh
liangguang discover --track all --seeds 42,101 --max-evals 32
liangguang discover --track track2a_correlated_drift_phase_sensing --seeds 42 --max-evals 4 --out /tmp/phase-rehearsal
```

默认输出位于 `$LIANGGUANG_DATA_DIR/benchmarks/runs/`，未设置环境变量时使用 `data/benchmarks/runs/`。每次写入 JSON、Markdown，并打印停止原因与文件 SHA-256。Studio「评测中心 → 自主发现」展示最近一次运行，空卷自动使用发行版冻结报告。

| 任务 | REST | MCP |
|---|---|---|
| 查阅赛道契约、强基线与实台门禁 | `GET /api/discovery/tracks` | `list_discovery_tracks` |
| 查阅演练 | `GET /api/discovery/rehearsal`，可加 `?summary=true` | `get_discovery_rehearsal_report` |
| 运行演练 | `POST /api/discovery/rehearsal/run`，每进程一个任务，每次最多 4 个种子，每个赛道和种子最多 32 次评估 | 使用 CLI 或 REST |
| 审计台面 | `POST /api/discovery/audit-inventory`，提交 `bench` 或自由台 `session_id` | `audit_bench_discovery_readiness` |

审计返回库存违规项、逐端口光子账本、3D 耦合和新颖性分类。绝对计数可提供 `incident_trials` 或 `flux_reference`，缺省时账本标记为名义光源预测。活跃盲测会话期间仅开放公开发现契约。[合作台标定与批次约定](docs/LAB_COLLABORATION_GUIDE.md)

## 让 Agent 进入探索环境

`GET /api/exploration/arenas` 返回三座合成实验台、强基线、预算和动作参数。`POST /api/exploration/sessions` 接受 `arena_id`、`seed`、`max_steps`、`photon_budget`。把 `{"action_type":"measure_pilot","params":{"trials":1200}}` 等 JSON 动作发给会话的 `/step`。对新会话调用 `/run-demo` 可运行完整示范，旁观者同时读取会话即可看到已完成的步骤。每个步骤保存中文说明、可加载的台面、预算、指标与干预差值。连续腔的毫米坐标和法线保存在 `bench_snapshot.graph_metadata.continuous_bench`。

在 Studio 顶栏打开 **Agent 探索**。冻结回放提供三个世界的完整实验记录，实时示范使用新会话执行参考策略，在线围观每两秒刷新 `GET /api/exploration/sessions`。选择任一步，即可核对当时的 M6 光路、剩余试次、候选与强基线 MSE、最近干预、已登记预言与六关证伪结果。封存后可查配对改善与摘要。点击 **载入主实验台编辑 / 导出蓝图**，Studio 将该步快照交给 `POST /api/sessions/from-bench` 创建 sandbox，重新计算光束与 APD，供实验员调节、扫描与导出 1:1 孔位图。连续腔快照保留原始毫米坐标，主台面展示其 M6 投影。

命令行运行同一参考策略并逐步打印摘要。JSON 输出可另存到运行目录。

```bash
liangguang explore --list
liangguang explore --arena arena_drift_polarimetry --seed 42 --out data/benchmarks/runs/polar-42.json
```

Python 入口为 `liangguang.env.exploration.ScientificExplorationEnv` 和 `GymnasiumExplorationEnv`。MCP 的 `list_exploration_arenas`、`start_exploration_session`、`exploration_step`、`get_exploration_notebook` 使用同一协议。若 stdio MCP 与 Studio 分属两个进程，在 MCP 进程中设置 `LIANGGUANG_EXPLORATION_API_URL=http://127.0.0.1:8000`（按实际服务端口调整），二者即可围观同一个会话。

Agent 可在创建、读取会话和执行步骤时加 `?compact=true`。偏振与相位世界的初始紧凑 JSON 约 2.4 KB，开放台约 2.7 KB（UTF-8，种子 42）。`open_sockets` 给出可接续的光学端口，`tunable_components` 给出可调旋钮。MCP 默认启用紧凑视图，调用 `get_exploration_notebook(session_id, compact=False)` 可取完整库存、采样计数及历史。紧凑观测的 `available_actions` 将动作名映射到当前可直接提交的参数。下面的客户端从光源接上一只探测器并完成首次采样。

```python
from liangguang.env.exploration import ScientificExplorationEnv

lab = ScientificExplorationEnv()
obs = lab.observe(compact=True)
socket = obs["current_bench_summary"]["open_sockets"][0]["socket"]
step = lab.step({"action_type": "propose_bench", "params": {
    "operation": "append_optic", "params": {"socket": socket, "kind": "APD"}
}})
params = step["compact_observation"]["available_actions"]["measure_pilot"]
reading = lab.step({"action_type": "measure_pilot", "params": params})
```

在 MCP 中，相同步骤可写成 `exploration_step(session_id, action_type="measure_pilot", params=params)`。参数校验失败会返回错误码、修复说明和可提交的 `valid_example`。封存会结束本轮实验。紧凑 MCP 的 `exploration_step` 提供 5 个顶层参数。Gym 策略在 34 个离散动作中探索，通过 `env.action_names` 查看离散动作编号，通过 `env.state_features` 查看 24 维向量各项含义。使用 `env.action_space.sample(mask=obs["action_mask"])` 可从当前合法动作中采样。

所有结果均标记为 `synthetic_hidden_bench`。在线种子固定先导随机流，每次重置另取私有确认随机流。封存后，裁判对每条强基线计算配对单侧 95% Student-t 下限，要求各项都超过预注册的 2% 优势门槛，并检验带符号机理与零模型。冻结示范使用独立的公开回放随机流。运行 `python -m liangguang.env.exploration` 可将三条轨迹重新生成到标准输出，`GET /api/exploration/traces/latest` 可读取封存版本。

## 安装与启动

安装发行 wheel 需要 Python 3.11 或更高版本。GUI 与冻结基准已随 wheel 分发。

```sh
python -m pip install ./liangguang_twin-4.0.1-py3-none-any.whl
liangguang serve
```

Studio 地址为 `http://127.0.0.1:8000`，API 文档在 `/docs`。从源码开发需要 uv、Node.js 22 和 npm。在 `liangguang-twin` 目录运行

```sh
(cd frontend && npm ci && npm run build)
uv venv
uv pip install -e '.[dev]'
.venv/bin/liangguang serve
uv build
```

v2.2.0 通过 Uvicorn 回环 HTTP 在空工作目录和独立数据卷中验收解包 wheel。实体光学台搭建与 Docker 容器运行尚待独立实测。Docker Compose 默认将端口映射到本机回环。首次构建后，挂载空的 `./data` 也能查看前端和冻结报告。Compose 中的 OpenAI 兼容凭据可按需配置，本地物理模拟无需凭据。

```sh
docker compose up --build
```

## 常用命令

```sh
liangguang tasks --include-frontier
liangguang tasks --tier L5
liangguang validate
liangguang eval --agents heuristic,expert --seeds 42,101 --workers 4
liangguang frontier-eval --all --seeds 42,101
liangguang train-rl --out data/benchmarks/runs
liangguang custom-sample --family target_state --seed 42 --holdout-topology
liangguang dual-blueprint --preset mzi --out data/blueprints
liangguang export --fmt sft --out data/exports/sft.jsonl
liangguang mcp
```

`liangguang-mcp` 也可作为 MCP stdio 启动命令。数据集导出另支持 raw、dpo 和 grpo。Web 服务的可写数据目录默认是工作目录下的 `data/`，可用 `LIANGGUANG_DATA_DIR` 更改。新评测写到 `benchmarks/runs/` 或 `benchmarks/quick/`。Studio 优先读取完整新报告，缺少运行结果时回退到发行包内的基准。

`LIANGGUANG_FRONTEND_DIST` 与 `LIANGGUANG_BUNDLED_BENCHMARKS_DIR` 可分别指定静态页面和只读基准目录。`LIANGGUANG_BLUEPRINT_DIR` 指定 MCP 可导出蓝图的根目录，默认是 `data/blueprints`。用 `DELETE /api/sessions/{session_id}` 或 MCP 的 `close_session` 结束对应会话，即可释放其盲测限制。REST 服务最多保留 128 个会话，一小时无操作的会话在下次会话访问时过期。

## 薛鹏组 2020 与 2022 年官方 Source Data 标定

运行 `liangguang calibrate-published` 或在 Studio 的「前沿光学与标定 → System-ID 标定」运行实测标定。四个工作簿的逐行数值、缺失项、来源和 SHA-256 存在 `data/published_source_data/`。用 `python tools/import_published_source_data.py <原始工作簿目录>` 可重建。REST 的 `GET /api/calibration/published-source-data` 列出来源，`POST /api/calibration/published-source-data/run` 和 MCP 工具 `run_published_source_data_calibration` 返回拟合与逐点结果。

Xiao 等图 3 的畴壁位于 −1 与 0 之间。左右两侧的 (θ₁, θ₂) 分别为 (0.5625π, π) 与 (0.0667π, 0)，初态为 −1 处的 H 或 V，γ 取 0 或 0.2746。台面按论文式 (1) 编排 HWP、BD 与 PPBS，探测强度乘以 exp(2γt)。训练只用第 1–5 步已报告的原始强度，拟合两个共享硬币角偏置和有损组的 γ 偏置。TVD 按共同实测格点归一化，每个面板和步数组合等权。第 7 步采用完整的 15 格点表。只有该步给出误差棒，χ² 按正误差棒逐点计算，无格点协方差可用。[论文图注](https://www.nature.com/articles/s41567-020-0836-6/figures/3)

在 8 组留出分布中，3 组的 TVD 下降，5 组上升。平均 TVD 从 0.086081 降至 0.083787，第 7 步的对角 χ²/dof 从 350.52 升至 680.12。S3-6 检查官方理论列的逐点偏差、实测分布形状及拟合收敛。误差棒尺度上的残差仍然显著。

Lin 等的 `evaluate_xue2022_tai_source_data()` 给出 7 个空间分布面板的实测与误差棒，并以式 (1) 计算无序强度为零的图 2c、2d 的逐点误差。白点为 V→V，黑点为 H→H 与 V→V 之和。[论文图注](https://www.nature.com/articles/s41467-022-30938-9/figures/2)

许可见 [LICENSE](LICENSE)。
