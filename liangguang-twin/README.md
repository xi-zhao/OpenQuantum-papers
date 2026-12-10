# 量光孪生 · LiangGuang Twin v1.0

量光孪生提供一个自由空间量子光学实验台。研究者在 Web Studio 拖放器件，Agent 通过 Python、Gymnasium、REST 或 MCP 在同一物理模型中搭建、测量并提交光路。环境记录轨迹，由数值验证器计算奖励。

## 实验与评测范围

- **13 类器件**覆盖 PPKTP 源、分色镜、滤光片、BD、HWP、QWP、PBS、BS、反射镜、透镜、光纤耦合器、SMF 和 APD。沙箱支持 16×9、24×9、28×9、32×12、36×14 五种面包板。逻辑图、毫米孔位图与光学元件 BOM 可以一并导出。
- **21 个注册任务**包含 15 个 L1–L4 任务（校准 5、逆向设计 5、预算测量 3、综合流程 2）和 6 个 L5 空板盲测任务。此外，`CustomDesignTask` 可按种子生成目标态、POVM、分布、传输矩阵四族设计题。
- **52 项物理验证**包含 11 项跨求解器与物理检查、36 项文献目标检查、3 项公开实测对照、1 项文献包络参考和 1 项合成标定留出。实验台另有 23 个薛鹏组论文模板。文献检查验证选定的可观测量，范围取决于各检查使用的参数、参考曲线和容差。
- **30 多个 MCP 工具**支持建台、编辑、计数、符合测量、扫描、提交、图编译、导出和高级物理模拟。高级模块覆盖 HOM、玻色采样、OAM 行走与 CGLMP、量子开关电池、因果 Bell、上下文性权衡。
- **冻结基准**提供 L5 六题 × 三种策略的 18 行对照，以及 NumPy PPO 在设计和层析两个任务域的训练与留出结果。其结论限于报告给出的种子、动作集、求解预算与训练初始化。留出验证依赖私有划分密钥。蓝图给出仿真布局和装调参考，实际搭建仍需核对元件规格、安装间隙与现场标定。系统辨识结果随输入计数和噪声模型变化。

实验组可从器件与端口约定、毫米蓝图打印和标定 CSV 开始。[实验组协作指南](docs/LAB_COLLABORATION_GUIDE.md)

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

许可见 [LICENSE](LICENSE)。
