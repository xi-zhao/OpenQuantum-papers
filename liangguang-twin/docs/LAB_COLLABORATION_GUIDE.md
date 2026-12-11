# 光学实验组协作指南

量光孪生可接入实验计数，目前尚未接入合作台实测原始数据。随附 CSV 来自三步 BD 量子行走仿真，在已知器件偏差上叠加泊松计数噪声。公开实验对照、文献误差包络和这份合成计数分别记录来源。合作台的预测误差需要用该台独立采集的留出组态测量。

## 搭台前核对器件

平台采用水平、垂直基底 H、V。沿图上箭头读入射方向，俯视图向右为东、向下为南。对于从输入 A 入射的分束器，t 为直通，r 为反射。第二输入共享这两个物理出口。每个组件 ID 指向台面上的一个具体位置，标定表使用相同 ID。

| 器件 | 端口与装调核对 |
|---|---|
| PPKTP | signal 沿设定方向发射。纠缠源另接 idler，先核对双臂方向与初始偏振。 |
| DM 分色镜 | 入射至 out，检查 810 nm 信号透射与泵浦抑制。 |
| IF 滤光片 | 入射至 out，按实际中心波长和带宽登记。 |
| BD 位移器 | o 为直通道，e 为平行走离通道。核对走离方向及对应偏振。 |
| HWP 半波片 | 入射至 out。快轴沿 H 为 0°，输入 H 时 22.5° 产生 D，45° 产生 V。 |
| QWP 四分之一波片 | 入射至 out。沿用 HWP 零点约定，0° 时 V 相对 H 增加 π/2 相位。 |
| PBS 偏振分束器 | 输入 A 的 H 直通 t、V 反射 r，以 H/V 两次注入确认消光比。 |
| BS 非偏振分束器 | 两输入共享 t、r，按实际分光比记录，核对反射方向。 |
| MIRROR 反射镜 | 入射至折转的 out，根据图上斜面方向定位。 |
| LENS 透镜 | 入射至 out，登记焦距与传播距离。 |
| FC 光纤耦合器 | 空间光输入，out 接光纤，沿光轴和横向调模场重叠。 |
| SMF 单模光纤 | 输入至 out，记录传输损耗及偏振变化。 |
| APD 探测器 | 终端输入，CSV 每列对应一个 APD ID，保留原始计数和积分时间。 |

Jones 向量按 (H,V) 排列。非零光强 S₀ 下，归一化的 (s₁,s₂,s₃) 对应 (Z,X,Y)，即 H−V、D−A、R−L 的归一化强度差。软件定义 D=(H+V)/√2、R=(H+iV)/√2。用已知输入态核对仪器的圆偏振符号和旋钮方向，再登记快轴读数。

## v3.0.0 全自由度实验

器材库共 23 件。基础台面的 13 件见上表，扩展区按四组放置。QPLATE、SLM、DOVE、OAM_SORTER 用于空间模式转换与分选，DELAY_LINE、EOM 设置时间箱与调制，PULSE_SHAPER、WDM 设置频率箱相位、衰减与输出端口，SQUEEZER 与 HOMODYNE 配置压缩源、本振相位和探测效率。

「前沿光学与标定 → 全自由度实验台 (8-DOF)」可分别检查偏振、空间路径、OAM、径向、时间、频率、光子数与连续变量。载入预设后，在主台面的 Z 选择器定位离面器件。BD 的 V 走离改变 e 光束所在层，器件检视中的 Z 为整数层号。点击 APD 可读该端口的频谱或模态分布，时间差直方图显示每发射对在三个中央时差箱的符合概率。QFP 的保真度和成功率分别描述门质量与计算子空间内的留存。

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

「任务题库」中的多自由度筛选列出表中六题。「Agent 探索」中的 `multidof_discovery` 可实时演练六种模板。仿真验收运行 `liangguang validate --out-dir ./validation`，v3.0.0 共通过 63/63 项。现场测量应另记 APD 时间门、探测效率与标定误差。零拍方差以真空方差 1 SNU 为基准，双模 EPR 请同时记录两路 LO 相位。

## 多组态交付与打印

24 项论文模板中，`he2026_hardy_kcbs` 提供 Fig. 3 的 11 块 BD、8 台 APD 与十组采集计划。在 Studio 中选「一屏全览」，点击模块标题聚焦，滚轮缩放，中键或 Alt 拖动平移。元件检视列出编译所得 M6 孔位、实际束轴和支架净宽。活跃组态的绝对快轴角与符合读数同步显示。

```sh
liangguang run-sheet --preset he2026_hardy_kcbs --out ./hardy-kcbs
```

1. 用 `schematic.svg` 核对上下两条恢复支路、固定与可调波片、探测器接线。按 `bom.json` 准备实物，共享 BD 对应一行。
2. 台幅默认为 1500 × 900 mm。可用 `--board-width-mm` 和 `--board-height-mm` 传入现场尺寸。以 A4 横向、100% 实际大小打印 `tiled_pages`。先用尺核对页脚 100 mm 线段，再按页码对齐相邻页重复的十字标记。整幅毫米图另附侧视高度和料表。
3. `run_sheet.html` 可直接打印。逐段核对束高、走离、端口、相干性与符合计数，在实测栏填写积分窗内的原始数。第一个 Δ 从基准算起，此后相对上一组。每组角度均为绝对设置值。DB6 的理想投影为零，浮点计算保留干涉相消余量，偶然符合按两端总单计数率和符合窗计算。
4. 核对版本哈希。可通过会话的 `GET run-sheet?format=json|md|html` 下载操作单，`POST select-setting` 传入 `{"setting_id":"A2-C3"}` 切换。分页 ZIP 由 `GET dual-blueprint?tiled=zip` 下载。这三个路径均以 `/api/sessions/{session_id}/` 开头。

### 自定义协议

在 `BenchState.graph_metadata.protocol` 或 `OpticalGraph.protocol` 写入 `schema_version: 1`。模块通过 `members` 关联节点；`hardware_roles` 以稳定物号关联 `fixed` 或 `adjustable`。`node_annotations` 中的 `tunable_params: ["angle_deg"]` 声明可调参数，`settings[].overrides` 逐组给出 0–180° 绝对角。`readouts` 可声明臂、符合对、结果分组和观测目标；线性观测量的每一项给出组态、符合对集合和权重，分母为该组全部真符合率之和。`checkpoints` 逐段记录注入态、操作、观测、目标、容差及依据。缺少组态时输出基准快照。完整声明见内置模板和协议模型。[协议模型](../liangguang/core/protocol.py) · [模板](../liangguang/physics/he2026.py)

## 打印与装调

在已安装项目的源码目录运行以下命令。激活项目虚拟环境后也可直接使用 `liangguang`。

```sh
.venv/bin/liangguang dual-blueprint --preset quantum_walk_3step --theme print --out /tmp/lg-optics
```

1. 打开输出的 `*_schematic.svg` 对照信号流。将 `*_physical_mm.svg` 设为实际尺寸 100% 打印，大幅面可等比例分块拼接。关闭适应纸张、缩小大页等缩放选项。
2. 用尺分别沿两个方向测相邻孔中心距 25 mm，并用跨四孔距的 100 mm 复核累计误差。把打印图与实际 M6 螺孔中心叠合，检查边缘孔位和拼接线。
3. 逐项对照 `*_bom.json`、器件 ID、底座占地、走离方向及光轴高度。按源、光路、分析器、探测器的顺序核对入射与出射端口。
4. 逐臂通光，记录遮挡、暗计数和波片零点。合束时核对双臂光程与条纹可见度，最后按固定 APD 顺序采集每个组态。

## 用同一份 CSV 标定

```sh
.venv/bin/liangguang calibrate --preset quantum_walk_3step --csv-file docs/examples/sample_lab_calibration.csv
```

Studio 的「高级光学」标定页也可上传或粘贴 CSV。API 使用 `POST /api/calibration/system-id`，请求体的 `preset_id` 选取光路，`csv_text` 传完整 CSV 文本。自建光路可在 API 提供 `bench`。

本例用 12 组训练、3 组留出，27 个自由参数，正则权重 0.35。每行代表一次采集。第一行写列名，下方给出与随附文件兼容的列子集。

```csv
setting_id,split,coin_1.angle_deg,apd_0,apd_1,apd_2,apd_3,integration_time_s
batch_A_01,train,22.5,18432,97695,17606,20724,5
batch_B_01,holdout,12,25419,73491,19011,33228,5
```

- 所有 APD 列均须填写有限非负计数，每行总计数大于零，曝光单位为秒且必须大于零。可选器件列写作 `器件ID.参数名`，单元格留空表示沿用名义设置。
- 采集前划定训练批次和独立留出批次，在 `split` 写入 `train` 或 `holdout`。实验条件允许时交错安排组态，保留采集批次与时间记录。旧格式省略整列时，系统沿用原有划分方式，至少八行时取末两行作留出。
- 例如将第二行的 `apd_1` 改为 `-1`、`NaN`，或将 `integration_time_s` 改为 `0`，服务会指出数据行和列名。删除 `apd_3` 或写错器件 ID 会收到表头第 1 行错误。
- 以 `converged` 核对优化器状态。TVD 是各归一化通道概率绝对差之和的一半。训练自由度为独立观测数减自由拟合参数数目，留出组态使用已拟合参数。自由度不足时约化 χ² 为空。固定参数和无法从观测辨识的参数均无拟合标准误，有值时为本拟合及其正则化条件下的局部标准误。
- 交付合作方数据时请一并提供预设或台面布局、器件和通道 ID、波片快轴参考、采集批次、计数与曝光时间。保留原始文件，以独立留出 TVD 记录本次台面的标定效果。

## v2.0 自主发现真台盲测上台门禁清单

冻结演练使用假设库存与合成漂移。合作台进入确认批次前，请按同一套器件、端口和批次 ID 交付以下五项输入。

1. **实物清点。** 每个库存批号填写 `item_id`、`component_type`、`quantity`、`fixed_params`、`tunable_bounds`、`shared_element_allowed`。用 `physical_id` 标注多光路共用的同一实物。以 `provenance` 区分实测 `measured`、厂家规格 `spec` 与情景假设 `assumed`，在 `source_note` 中注明原始记录、规格书版本或假设依据。序列号、有效孔径等未核实字段列入 `unknown_fields`。
2. **逐端口绝对标定。** 建议每条记录包含 `batch_id, timestamp, component_id, input_port, output_port, wavelength_nm, transmission, coupling_efficiency, detector_qe`。透过率、耦合与 QE 均为相对各自输入参考面的无量纲比例，附参考面定义、原始计数与估计不确定度。记录所有端口、未收集通道和光阱。
3. **通量与曝光。** 每次曝光保留各 APD 原始计数、积分时间和输入态标签。将曝光秒数写入台面的 `integration_time_s`。已知入射试次可传 `{"incident_trials":1200}`。参考探测器测量可传 `{"flux_reference":{"reference_counts":960,"reference_efficiency":0.8,"exposure_s":0.024}}`，对应输入参考面 50000 Hz。已标定输入通量可直接传 `{"flux_reference":{"incident_flux_hz":50000}}`。三者任选其一，并保留零点击试次。
4. **探测器背景与死时间。** 按 APD ID 记录遮光曝光、暗计数率 `dark_count_hz`、死时间 `dead_time_ns`、工作点与标定时间，另测开泵漏光。保留空窗与饱和记录，使计数率校正可以独立复算。
5. **先导与确认重装批次。** 先导批次估算漂移、相关系数、批间方差和所需统计功效。开启确认数据前冻结候选、强基线、通量预算、干预方向、MSE 定义、停止准则和分析版本。随后独立重装，以全新批次交错采集候选与对照，记录绝对时间戳、重装 ID、曝光顺序及入射试次。先导批次只用于设计与定标，确认批次独立判分，两批数据绝不复用。

### Phase 2 四端口偏振盲测的交付与揭盲

从空目录建立模板，填写 `inventory.json`、`port_calibration.csv`、`detector_background.csv` 和 `pilot_batches.csv`。第五个文件 `confirmation_batches.csv` 在封存时仅有表头。逐列填写说明随模板写入 `README_INTAKE.txt`。

```python
from liangguang.phase2 import (
    init_phase2_pack, run_phase2_pilot, create_sealed_preregistration,
    adjudicate_phase2_confirmation,
)

pack = init_phase2_pack("lab-intake")
# 填写实台库存、端口、背景与独立先导重装记录后执行
pilot = run_phase2_pilot(pack)
if pilot["pilot_gate_passed"]:
    seal = create_sealed_preregistration(pack)
    print(seal["seal_sha256"])  # 在采数前将此摘要交独立保管人
# 按 acquisition_schedule.csv 填满确认表后，从保管人取回封存摘要
# report = adjudicate_phase2_confirmation(pack, trusted_digest=prior_digest)
```

每个先导重装在相同试次与曝光预算下测量候选和强对照。使用 H、V、D、A、R、L 六个已知偏振输入，保留每次曝光的四路计数。候选和基线各自在本次先导实际覆盖的设计中，按留一重装的最坏输入态 MSE 取最小值。默认设计为四端口 SIC 与二叉分析器。可在 `setting_json` 中登记 `design_id`、完整 `bench_json` 和实际漂移设置。对每个设计分别保持独立漂移与共模漂移的设置固定。两种漂移使用同一扰动边际分布。

先导模型用训练重装拟合每个 APD 相对已知偏振和入射试次的线性响应，包含端口效率、暗计数、漏光和非延长型死时间。留出 MAPE 的分母下限为一个计数。各重装分别计分，以训练重装间配对改善率的标准差作功效规划。默认单侧检验的零假设为平均改善不超过 10%，规划备择为 20%。非中心 t 检验确定主终点达到 80% 功效的最小整数重装数。自定义门槛时，规划备择取门槛的两倍，最高为 100%。主终点同时满足预注册 α 和单侧 95% 下限，规划使用两者中更严格的显著性水平。实测改善恰在 10% 时，通过确认门槛的概率由显著性水平决定。

执行排班表时，每次独立重装包含四臂各六个输入和一次独立通量检查，共 25 次曝光。保持入射试次和曝光时间在封存预算的 1% 内，通量检查填写参考探测器计数和效率。确认报告同时给出原始确认 CSV 摘要、各重装的 MSE、配对改善率、相对预注册门槛的单侧 p 值，以及删除任一 APD 后的效果下界。机理检验使用预注册方向，报告另列出与先导预测区间的一致性。采集人员可见排班臂标，分析程序在封存后按固定规则揭盲。包内摘要可复算文件完整性，独立保管的摘要可核验原始承诺。

运行 `generate_phase2_dry_run_pack("rehearsal")` 可在独立空目录演练全流程。合成包及裁决报告始终带有 `synthetic_dry_run` 和 `dry_run_only=true`。合作台的物理优势需要以真实采集的独立确认重装判定。
