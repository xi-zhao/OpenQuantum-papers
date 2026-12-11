# 量光孪生 · LiangGuang Twin v1.0

量光孪生提供一个自由空间量子光学实验台。研究者在 Web Studio 拖放器件，Agent 通过 Python、Gymnasium、REST 或 MCP 在同一物理模型中搭建、测量并提交光路。环境记录轨迹，由数值验证器计算奖励。

## 实验与评测范围

- **13 类器件**覆盖 PPKTP 源、分色镜、滤光片、BD、HWP、QWP、PBS、BS、反射镜、透镜、光纤耦合器、SMF 和 APD。沙箱支持 16×9、24×9、28×9、32×12、36×14 五种面包板。逻辑图、毫米孔位图与光学元件 BOM 可以一并导出。
- **21 个注册任务**包含 15 个 L1–L4 任务（校准 5、逆向设计 5、预算测量 3、综合流程 2）和 6 个 L5 空板盲测任务。此外，`CustomDesignTask` 可按种子生成目标态、POVM、分布、传输矩阵、双光子 HOM 与 OAM 行走六族设计题。
- **55 项物理验证**包含 13 项跨求解器与物理检查、36 项文献目标检查、3 项公开实测标量对照、1 项官方 Source Data 逐格点对照、1 项文献包络参考和 1 项合成标定留出。实验台另有 23 个薛鹏组论文模板。文献检查验证选定的可观测量，范围取决于各检查使用的参数、参考曲线和容差。
- **30 多个 MCP 工具**支持建台、编辑、计数、符合测量、扫描、提交、图编译、导出和高级物理模拟。高级模块覆盖 HOM、玻色采样、OAM 行走与 CGLMP、量子开关电池、因果 Bell、上下文性权衡。
- **冻结基准**提供 L5 六题 × 三种策略的 18 行对照，以及 NumPy PPO 在设计和层析两个任务域的训练与留出结果。其结论限于报告给出的种子、动作集、求解预算与训练初始化。留出验证依赖私有划分密钥。蓝图给出仿真布局和装调参考，实际搭建仍需核对元件规格、安装间隙与现场标定。系统辨识结果随输入计数和噪声模型变化。

实验组可从器件与端口约定、毫米蓝图打印和标定 CSV 开始。[实验组协作指南](docs/LAB_COLLABORATION_GUIDE.md)

## 任意角度光路与光学腔

运行 `liangguang ray2d --preset fabry_perot --phase-detune-deg 30 --svg-out fp.svg` 可获取探测器读数与 1:1 毫米蓝图。另两个预设为 `triangular_sagnac` 和 `bowtie_ring`。Studio「前沿光学与标定」可调整光路并查看相位扫描。REST 入口为 `POST /api/physics/continuous-ray`，MCP 工具为 `simulate_continuous_2d_ray`。传入 `{"preset":"bowtie_ring","params":{"perimeter_mm":240}}`，或用 `bench` 传入自定义台面。自定义扫描改变列表中首个光学元件的公共散射相位。

源的 `emit_deg` 与器件的 `normal_deg` 均从 +x 向 +y 计角，SVG 中 +y 向下。每个 APD 按落点和方向区分空间模式，再以偏振内积、载波相位和高斯时间重叠计算同模式光包的功率。可分别指定元件的 `carrier_delay_mm` 与 `group_delay_mm`。默认采用连续波，指定 `coherence_length_um` 或 IF 的 `bandwidth_nm` 可建模有限相干包络。跟踪器在闭合标量反馈环上求和全部后续往返，其余路径按深度和强度截断，并报告截断光束功率。

腔长决定自由光谱范围。两个腔预设在 810 nm 将公共散射相位调到最近共振，`phase_detune_deg` 以此为零点。三角 Sagnac 的两块半波片分别固定在 0° 和设定角 θ。两向通过波片的次序相反，外加方向性相位差 φ 后，T 端口功率为 [1 + cos(4θ) cos(φ)]/2。

## 自由搭建台面的三种求解器

运行 `liangguang bench-physics --mode multiphoton` 可演练 HOM，也可将模式改为 `oam` 或 `lindblad`。增加 `--bench bench.json` 可读取自己的 `BenchState`。REST 使用 POST，路径前缀为 `/api/sessions/{session_id}/`。MCP 使用同名 Python 求解器工具并传入 `session_id`。精确读数遵守盲测会话限制。

| 模式 | REST 会话路径后缀 | MCP 工具 | 台面输入与测量 |
|---|---|---|---|
| multiphoton | `simulate-multiphoton` | `simulate_multiphoton_bench` | PPKTP 可用 `fock_photons=[1,1]` 从 signal 和 idler 各发射一个同偏振光子。双臂镜面和滤光片决定到达合束器的高斯时间重叠。按 APD ID 顺序输出占据数和绝对概率。 |
| oam | `simulate-oam-bench` | `simulate_oam_bench` | 单束路径上的 QWP/HWP 提供硬币操作。波片上的 `oam_q_plate_q`、`oam_delta_deg` 指定自旋轨道耦合，`spp_charge` 指定螺旋相位绕数。返回理想量子行走的 OAM 边缘分布，以及分别传播 H、V 场后得到的强度和两个相位图。 |
| lindblad | `simulate-open-system` | `simulate_open_system_bench` | 两条 PPKTP 臂各通向一个 APD。两臂同阶段的 PBS 通过同一 `reservoir_id` 和 `reservoir_rate` 声明有效共享储库。波片上的 `drive_axis`、`drive_angle_rad` 指定局域脉冲。可选输入 `direction` 为 CW 或 CCW，`initial_rho` 可取 HV、mixed 或密度矩阵。 |

多光子模型支持 2–4 光子和最多 12 个空间模式。带 `fock_photons` 的多个源可分别注入实际布线的空间入口。单源的 `input_modes` 也可指定源出口及分束器开放入口的占据索引。双光子模型区分 Bell 源和显式制备的 Fock 对。符合谷的 `coincidence_probability` 按两个光子都被收到的事件归一化，`unconditional_coincidence_probability` 保留光学与探测损耗。三、四光子分布使用不可分辨 Fock 输入。

OAM 场以 810 nm 传播。相邻器件的孔位距离决定传播长度，节点的 `prop_z_mm` 可覆盖出射段长度，`clear_aperture_mm` 给出该平面的孔径直径。强度图保留孔径截断后的绝对功率。自定义 `oam_walk` 任务可传 `oam_distribution`，用整数的十进制字符串作为键。默认三步硬币角为 0°、0°、45°，在 ℓ = −3、−1、1、3 上得到 1/8、1/8、5/8、1/8。数值 Gym 延用既有观测形状，OAM 张量的前 88 位按电荷分箱，索引 88 和 89 分别记录最低电荷除以 128 与箱宽除以 3，完整目标见 reset 返回的 info。

共享储库实现有效的双比特奇偶校验耗散。两个跳算符分别为 √γ X₁(I+Z₁Z₂)/2 和 √γ Z₁(I+X₁X₂)/2。每段由连续 `cycle_index` 和正的 `duration` 排序，频率和速率使用同一时间单位。示例依次执行单臂 Y 脉冲、共享耗散和双臂 X 脉冲，反转时沿同一张表逆序执行。默认经过四个周期读出，同时返回周期映射的不动点、耗散段 Liouvillian 谱隙、Floquet 谱隙与 Choi 审计。双臂布局图表示有效耦合的安装位置，共享浴的微观硬件实现与标定属于实验输入。

## M3 验收与学习基线

M3 基线记录了 197 项回归测试。Gymnasium 官方检查覆盖两个 JSON 模式、MultiDiscrete 和 Box 数值模式。该版物理验证为 53/53。L5 六题各取三个冻结种子，双层图搜索在 18/18 次达到可建造验收；同一报告还保留原始网格和图布局两条对照。

PPO 每次训练 28 轮，每轮 24 条轨迹。表中为 5 个独立初始化在相同 32 个冻结目标上的通过率（%，均值 ± 样本标准差）。单波片使用 HWP，双波片先放固定 22° QWP 再放 HWP，表头角度均指后者的目标角度。128 个目标均经光路构造和终端验证。

| 策略 | 单波片 3–20° | 单波片 25–40° | 双波片 3–20° | 双波片 25–40° |
|---|---:|---:|---:|---:|
| 掩码随机 | 5.6 ± 2.6 | 1.2 ± 1.7 | 1.9 ± 1.7 | 0.6 ± 1.4 |
| 训练前 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 |
| 单拓扑 · 稀疏 PPO | 100.0 ± 0.0 | 100.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 |
| 单拓扑 · 塑形 PPO | 82.5 ± 39.1 | 80.0 ± 44.7 | 0.0 ± 0.0 | 0.0 ± 0.0 |
| 混合拓扑 · 塑形 PPO | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 |

所有策略共享六种轨道排列、两种波片组合及 Jones 前向校准特征。混合训练把相同预算平分给两种拓扑。域外角度结果依赖这个校准先验；双波片结果衡量训练覆盖后的未见目标泛化。仅单波片训练的两臂在两组双波片目标上均为 0%。相对单拓扑塑形，混合训练在两个双波片域的平均保真度分别提高 0.1453 和 0.2043。五个配对初始化均改善，单侧符号检验 p=0.03125，双侧 p=0.0625，各域检验未作多重比较校正。

L3 主动层析每次最多采三组计数，所有臂共用最小二乘读出。随机、训练前、稀疏 PPO 的通过率分别为 28.1 ± 8.0%、12.5 ± 3.8%、100 ± 0%。评测统一关闭塑形，全部动作合法。逐初始化参数、逐目标记录及 95% t 区间随包发布。[完整结果](data/benchmarks/rl_learning_proof.md)

自定义分布诊断检验是否存在归一化量子比特 POVM；对偏振依赖损耗后再归一化的计数，需另行建模。REST 采样与建台响应均含 `feasibility`，建台传 `strict_feasibility=true` 会对不满足该模型的分布返回 422。数值观测保留所有目标坐标，使用 float32 表示，原始双精度值可从 JSON 观测读取。

数值 Gym 的 `custom_goal_tensor` 采用 Python 半开切片。`[0:4]` 是态、POVM、分布、传输的 one-hot 编码，索引 4、5 分别为干涉标志和目标端口数除以 8（态目标允许任意端口数，记为 0）。`[6:9]` 为 Z、X、Y 顺序的 Stokes 分量，`[9:33]` 为 6 个效应各自的 I、X、Y、Z 系数，`[33:81]` 为 H、V、D、A、R、L 六行八列的概率，`[81:89]` 按行存储 Jones 矩阵的实部、虚部。`[89:95]` 存储各族验收阈值，顺序见 `CUSTOM_LIMITS`，随后是 `min_throughput`。`custom_goal_mask` 的前 6 位标记有效输入，随后 8 位标记有效端口，最后两位按低位在前编码家族索引。

命令行评测可通过 `liangguang eval --agents llm --llm-model MODEL --llm-base-url URL --llm-timeout-s 10 --llm-max-parse-retries 1` 接入兼容服务。解析重试耗尽或 HTTP 超时会提交当前实验台，诊断随轨迹与评测报告返回。GRPO 组用 `has_group_variance` 标记奖励是否有变化，DPO 的跨种子后备配对默认每任务最多 64 对。

## 安装与启动

安装发行 wheel 需要 Python 3.11 或更高版本。GUI 与冻结基准已随 wheel 分发。

```sh
python -m pip install ./liangguang_twin-1.0.0-py3-none-any.whl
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

Docker Compose 默认将端口映射到本机回环。首次构建后，挂载空的 `./data` 也能查看前端和冻结报告。Compose 中的 OpenAI 兼容凭据可按需配置，本地物理模拟无需凭据。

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

## 公开论文 Source Data 标定

运行 `liangguang calibrate-published` 或在 Studio 的「前沿光学与标定 → System-ID 标定」运行实测标定。四个工作簿的逐行数值、缺失项、来源和 SHA-256 存在 `data/published_source_data/`。用 `python tools/import_published_source_data.py <原始工作簿目录>` 可重建。REST 的 `GET /api/calibration/published-source-data` 列出来源，`POST /api/calibration/published-source-data/run` 和 MCP 工具 `run_published_source_data_calibration` 返回拟合与逐点结果。

Xiao 等图 3 的畴壁位于 −1 与 0 之间。左右两侧的 (θ₁, θ₂) 分别为 (0.5625π, π) 与 (0.0667π, 0)，初态为 −1 处的 H 或 V，γ 取 0 或 0.2746。台面按论文式 (1) 编排 HWP、BD 与 PPBS，探测强度乘以 exp(2γt)。训练只用第 1–5 步已报告的原始强度，拟合两个共享硬币角偏置和有损组的 γ 偏置。TVD 按共同实测格点归一化，每个面板和步数组合等权。第 7 步采用完整的 15 格点表。只有该步给出误差棒，χ² 按正误差棒逐点计算，无格点协方差可用。[论文图注](https://www.nature.com/articles/s41567-020-0836-6/figures/3)

在 8 组留出分布中，3 组的 TVD 下降，5 组上升。平均 TVD 从 0.086081 降至 0.083787，第 7 步的对角 χ²/dof 从 350.52 升至 680.12。S3-6 检查官方理论列的逐点偏差、实测分布形状及拟合收敛。误差棒尺度上的残差仍然显著。

Lin 等的 `evaluate_xue2022_tai_source_data()` 给出 7 个空间分布面板的实测与误差棒，并以式 (1) 计算无序强度为零的图 2c、2d 的逐点误差。白点为 V→V，黑点为 H→H 与 V→V 之和。[论文图注](https://www.nature.com/articles/s41467-022-30938-9/figures/2)

许可见 [LICENSE](LICENSE)。
