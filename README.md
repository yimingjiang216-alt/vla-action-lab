# vla-action-lab — VLA 动作块表征对照与 π0.5 闭环机械臂操作实验

> **在线交互式图解（Archify 构建）**：[**一页式实验拆解 (Explainer)**](https://yimingjiang216-alt.github.io/vla-action-lab/) · [**交互式系统架构图 (Architecture Viewer)**](https://yimingjiang216-alt.github.io/vla-action-lab/architecture.html)

本仓库把视觉-语言-动作模型（VLA）中**「动作怎么表示、怎么解码成物理控制指令」**拆成上下两半做对照与验证：

1. **[`tokenizer_bench/`](tokenizer_bench/)（离线动作表征与重建对照）**：在真实 TUM RGB-D 位姿序列（`freiburg1/xyz` 与 `freiburg1/desk`）上，正面对比 **逐维均匀分档（RT-2 / OpenVLA）**、**单层码本**、**多级残差向量量化（RVQ）**、**FAST 频域余弦变换分词（DCT）** 以及 **条件流匹配（$\pi_0$ OT-CFM）+ 四阶链式残差动作精炼（Wall-OSS 1.0 风格）** 的词元预算、轨迹精度、尾部误差与夹爪二值跳变振铃效应。
2. **[`pi05_libero/`](pi05_libero/)（在线 $\pi_{0.5}$ 闭环机械臂控制）**：在 Kaggle 免费 Tesla T4（16GB）上，用开源 $\pi_{0.5}$（PaliGemma-3B + 300M Flow Matching 动作专家）闭环驱动 LIBERO 基准中的 Franka Panda 7-DoF 机械臂，跑通 `libero_spatial`、`libero_object`、`libero_goal` 三个套件的桌面操作任务并记录预处理/反归一化对齐排障全过程。

---

## 第一部分：动作块表征对照实验（`tokenizer_bench/`）

把一段动作块（$H=10$ 或 $16$ 个时间步）编码后再还原，核心矛盾只有三个：**每块消耗多少自回归 token**、**连续位姿的重建误差（均值 ADE 与尾部 p95/max）**、以及**当连续 6D 位姿与二值夹爪开合（0/1 阶跃）混在一起时会发生什么**。

![7-DoF 操作动作表征对照与频域 Gibbs 振铃分析](figures/vla_7dof_benchmark.png)

### 1.1 实验一：7-DoF 混合量纲操作动作块（6D 位姿 + 1D 二值夹爪阶跃）

数据取自真实 TUM `freiburg1/desk` 的 6-DoF 相机位姿（平移 `dx, dy, dz` + 欧拉角 `droll, dpitch, dyaw`，相对窗口起点归零），配对标准桌面抓取中的二值夹爪开合阶跃信号（`0 → 1` 闭合或 `1 → 0` 释放），窗口长度 $H=16$ 步（对应 20Hz 下 0.8s 动作块，共 $16 \times 7 = 112$ 维）。前 70%（1613 个窗口）用于拟合码本、分档范围与训练流匹配网络，丢弃中间 33 个重叠边界窗口后，在后 30%（658 个留出窗口）上打分（结果保存在 [`tokenizer_bench/results/manip_7dof_desk.json`](tokenizer_bench/results/manip_7dof_desk.json)）：

| 动作表征方案 | 每块 Token 数 | 比特数 (bits) | 留出 3D ADE (mm) | 终点误差 FDE (mm) | 姿态 MAE (°) | 夹爪误翻转率 (%) | 夹爪阶跃振铃峰值 | 轨迹急动度 Jerk (mm) |
|---|---|---|---|---|---|---|---|---|
| **Uniform Bins (16 档, coord)** | 112 | 448.0 | 12.11 | 15.36 | 1.48 | 0.00% | 0.012 | 39.22 |
| **Uniform Bins (32 档, coord)** | 112 | 560.0 | 5.74 | 8.92 | 0.72 | 0.00% | 0.000 | 22.05 |
| **Uniform Bins (256 档, coord, OpenVLA)** | 112 | 896.0 | **1.12** | **4.02** | **0.09** | 0.00% | 0.000 | 3.22 |
| **Delta Uniform Bins (64 档)** | 112 | 672.0 | 2.18 | 4.09 | 0.31 | 0.00% | 0.000 | **1.50** |
| **Single-Level 码本 ($K=256$)** | 1 | 8.0 | 44.82 | 88.80 | 5.84 | 1.23% | 0.071 | 2.85 |
| **RVQ 多级残差量化 (2 级, $K=256$)** | 2 | 16.0 | 32.38 | 64.68 | 4.35 | 0.80% | 0.073 | 2.87 |
| **RVQ 多级残差量化 (4 级, $K=256$)** | 4 | 32.0 | 20.60 | 43.22 | 2.89 | 0.16% | 0.070 | 2.94 |
| **FAST-DCT 频域分词 ($M=4$, 7维联合)** | 28 | 224.0 | 3.03 | 6.00 | 0.38 | 0.00% | **0.386 (严重振铃)** | 2.99 |
| **FAST-DCT 频域分词 ($M=4$, 夹爪解耦)** | **26** | **208.0** | **3.03** | **6.00** | **0.38** | **0.00%** | **0.000 (消除振铃)** | **2.99** |
| **Flow Matching ($\pi_0$ OT-CFM, 10步 Euler)** | **0 (连续)** | 0.0 | 10.89 | 10.18 | 1.32 | 0.00% | 0.014 | 20.65 |
| **Flow Matching + 4阶残差动作精炼 (Refiner)** | **0 (连续)** | 0.0 | **9.27** | **9.72** | **1.11** | **0.00%** | **0.000** | **13.36** |

### 1.2 实验二：3-DoF 导航与三维轨迹分词基准（7 组跨频率对照）

在 `TUM freiburg1/xyz`（3000 帧动捕真值）与合成平滑 SE(2) 轨迹上，对比单层码本（$K=256/1024/4096$）、4 级 RVQ、逐维均匀分档（8–256 档，`coord` 与 `waypoint` 双口径）与差分编码（完整表格由 `report.py` 从 [`tokenizer_bench/results/*.json`](tokenizer_bench/results/) 字节级复算生成至 [`tokenizer_bench/RESULTS.md`](tokenizer_bench/RESULTS.md)）：

| 配置 | 窗口 (s) | 频率 (Hz) | 位移中位数 (m) | 留出 ADE cm (`RVQ 1 tok` / `RVQ 3 tok` / `逐维 8 档` / `逐维 32 档`) | 追平 RVQ 3 tok 所需逐维分档 |
|---|---|---|---|---|---|
| **真实 SE(2)** | 1.0 | 10 | 0.132 | 1.90 / **1.22** / 2.60 / 1.10 | 32 档（30 tok / 150 bits） |
| **真实 三维 XYZ** | 1.0 | 10 | 0.252 | 2.96 / **2.08** / 3.18 / 1.16 | 16 档（30 tok / 120 bits） |
| **真实 SE(2) 高频** | 0.2 | 50 | 0.038 | 0.33 / **0.11** / 0.60 / 0.24 | 128 档（30 tok / 210 bits） |
| **真实 三维 超高频** | 0.1 | 100 | 0.030 | 0.19 / **0.08** / 0.37 / 0.13 | 64 档（30 tok / 180 bits） |
| **合成 SE(2)（相对航向）** | - | - | 1.914 | 18.47 / **3.11** / 27.01 / 6.78 | 128 档（30 tok / 210 bits） |

### 1.3 核心实验观察

1. **频域分词（FAST-DCT）在连续轨迹上高压缩，但在二值夹爪通道上会触发吉布斯振铃（Gibbs Phenomenon）**：
   保留前 $M=4$ 个余弦基函数把 16 步轨迹压缩 $4\times$ 后，6D 连续位姿的留出 ADE 仅 **3.03 mm**（优于 32 档逐维分档的 5.74 mm，且 token 数从 112 降到 28）。但二值夹爪的 `0 → 1` 阶跃在低通截断后会出现高达 **0.386 的正负过冲振铃**（见上图右）。将 6D 位姿走频域 DCT（24 tokens）、夹爪阶跃单独用游程翻转位置编码（2 tokens，共 26 tokens），振铃直接归零。
2. **向量量化（RVQ）对动作块维度极敏感**：
   在 30 维（10步×3维）轨迹上，4 级 RVQ 仅用 4 个 token 就能压到 1.11 cm；但扩到 112 维（16步×7维）且含夹爪跳变时，256 码字在 1613 条样本上的覆盖密度骤降，4 级 RVQ 留出 ADE 升至 20.60 mm，并出现 0.16% 的夹爪误翻转。
3. **连续流匹配（Flow Matching）叠加四阶链式残差动作精炼（Chained Residual Refiner）显著压低末端误差与急动度**：
   对齐 $\pi_0$ 的 10 步 Euler ODE 流匹配无需自回归生成 token（0 token 预算）；在此基础上引入 4 阶链式残差精炼模块（对齐自变量 `Wall-OSS 1.0` 的 Residual Action Refiner 设计），留出集 3D ADE 从 **10.89 mm 降至 9.27 mm（降低 14.9%）**，轨迹急动度 Jerk 从 **20.65 mm 降至 13.36 mm（降低 35.3%）**，且消除了夹爪阈值附近的残差毛刺。
4. **单层大码本的留出误差被样本量卡死，不能只看拟合集**：
   真实 1 秒窗口上单层 $K=256 / 1024 / 4096$ 的拟合集 ADE 是 `0.46 / 0.11 / 0.00 cm`，但留出集却是 `1.90 / 1.88 / 1.87 cm`——当码字数接近或超过训练窗口数（2031 条）时，量化器退化为训练集最近邻查表。

---

## 第二部分：开源 $\pi_{0.5}$ 驱动 LIBERO 机械臂闭环仿真（`pi05_libero/`）

在 Kaggle 免费 Tesla T4（16GB）单卡上，把开源 $\pi_{0.5}$ 模型（PaliGemma-3B 视觉语言主干 + 300M Flow Matching 动作专家）接入 `robosuite + MuJoCo` 物理引擎，以 20Hz 控制频率闭环驱动 Franka Panda 机械臂完成三个套件的代表性任务。

| 评测套件 | 任务指令 | 结果 | 完赛步数（上限 280） | 单集耗时 | 闭环运行录像（AgentView） |
|---|---|---|---|---|---|
| **`libero_spatial #0`** | `pick up the black bowl between the plate and the ramekin and place it on the plate` | **成功 (3/3)** | **85 步** | 35.1s | ![spatial](figures/pi05_libero_spatial_0.gif) |
| **`libero_object #0`** | `pick up the alphabet soup and place it in the basket` | **成功** | **148 步** | 33.1s | ![object](figures/pi05_libero_object_0.gif) |
| **`libero_goal #0`** | `open the middle drawer of the cabinet` | **成功** | **134 步** | 39.2s | ![goal](figures/pi05_libero_goal_0.gif) |

> 高清 MP4 原始录像与 JSON 指标存放在 [`pi05_libero/results/`](pi05_libero/results/)。

### 2.1 一轮 20Hz 闭环决策的数据链与工程排障

```text
① 取观测 (robosuite / MuJoCo 2ms 物理步 -> 20Hz 观测)
   ├─ 图像: agentview (256×256) + wrist 腕部相机 (256×256) [注: MuJoCo OpenGL 帧缓冲上下颠倒，需 180° 翻转对齐训练分布]
   └─ 状态: 8 维本体感知 = [eef_pos(3), quat2axisangle(eef_quat)(3), gripper_qpos(2)]

② 状态离散化进文本 Prompt（π0.5 关键机制：本体状态不走连续 MLP，走文本 Token）
   ├─ 排障修复 1（状态补零对齐）：LeRobot 0.6.1 默认不再把 8 维状态补零到 32 维，而权重在 0.4.1 训练时先 pad 到 32 维再做 256 档分位数离散化；
   │  若不补零，Prompt 缺少 24 个中间档位 token ("128")，注意力位置编码错位。通过 monkeypatch 恢复 32 维补零后轨迹恢复正常。
   └─ 拼装为 "Task: <指令>, State: <32 个整数档位>;" 送入 Gemma 256k 分词器。

③ PaliGemma-3B 编码 + 300M 动作专家 10 步 Flow Matching 积分
   ├─ 输出形状 (30, 7) 动作块，截取前 10 步进入执行队列（每 10 步触发一次模型前向）。
   └─ 排障修复 2（分位数反归一化）：模型原始输出位于归一化空间，必须经 dataset_stats 的 q01/q99 分位数反变换才对应 OSC 控制器的真实位姿增量。
```

---

## 三、目录结构与一键复现

```text
vla-action-lab/
├── tokenizer_bench/                # 第一部分：动作块表征与重建基准
│   ├── run.py                      # 3-DoF SE(2)/XYZ 分词实验（含 --selftest 自检）
│   ├── run_7dof_manipulation.py    # 7-DoF 操作动作块（Uniform/RVQ/FAST-DCT/FlowMatching+Refiner）对照
│   ├── report.py                   # 从 results/*.json 字节级重生成 Markdown 报表
│   ├── RESULTS.md                  # 7 组配置全量对比表
│   └── results/                    # 提交的全部可复现实验 JSON（含 manip_7dof_desk.json）
├── pi05_libero/                    # 第二部分：π0.5 闭环驱动 LIBERO 仿真
│   ├── pi05_libero_sim.ipynb       # Kaggle Tesla T4 完整运行 Notebook
│   ├── build_stage2.py             # 实验脚本构建器
│   └── results/                    # 3 段闭环 MP4 录像与 pi05_libero_results.json
├── figures/                        # 实验结果图表与闭环演示 GIF
└── docs/                           # Archify 生成的在线交互式网页（GitHub Pages）
```

### 本地复现命令

```bash
# 1. 运行分词器结构性质自检（无需外部数据集，验证 RVQ 单调性、单层等价性与分档误差上界）
python tokenizer_bench/run.py --selftest

# 2. 复现 7-DoF 操作轨迹（6D 位姿 + 二值夹爪）6 类动作表征对照实验与图表
python tokenizer_bench/run_7dof_manipulation.py

# 3. 从已提交的 JSON 字节级重生成 7 配置汇总表 RESULTS.md
python tokenizer_bench/report.py --dir tokenizer_bench/results --out tokenizer_bench/RESULTS.md
```

---

## 四、局限说明

1. **离线重建与在线闭环尚未在同一套微调权重下打通**：第一部分测试动作表征的重建误差与频域振铃，第二部分直接调用开源预训练的 $\pi_{0.5}$ Flow Matching 权重跑闭环；没有在 LIBERO 上分别从头微调出 RVQ 版和 FAST 版策略来做闭环成功率对比（受限于单卡 T4 算力）。
2. **LIBERO 闭环样本量**：三个套件各跑通第 0 号任务（其中 `libero_spatial #0` 连续 3 次全过），用于验证单进程 fp16 推理与状态补零修复的闭环有效性，不能代替全量 130 个任务的统计成功率。

## 五、方法与参考出处

| 模块 / 算法 | 论文与开源实现出处 |
|---|---|
| **$\pi_0$ / $\pi_{0.5}$ Flow Matching VLA** | Physical Intelligence, *$\pi_0$: A Vision-Language-Action Flow Model for General Robot Control* (`arXiv:2410.24164`) & *$\pi_{0.5}$: a VLA with Open-World Generalization* (`arXiv:2504.16054`) |
| **FAST 频域动作分词 (DCT)** | Pertsch et al. (Physical Intelligence), *FAST: Efficient Action Tokenization for Vision-Language-Action Models* (`arXiv:2501.09747`) |
| **残差动作精炼 (Residual Action Refiner)** | X Square Robot (自变量机器人), *Wall-OSS 1.0 Lite RoboDojo* Chained Residual Action Refiner 架构 |
| **逐维 256 档均匀离散化** | Brohan et al., *RT-2* (`arXiv:2307.15818`) & Kim et al., *OpenVLA* (`arXiv:2406.09246`) |
| **LIBERO 具身操作基准** | Liu et al., *LIBERO: Benchmarking Knowledge Transfer for Lifelong Robot Learning* (NeurIPS 2023, `arXiv:2306.03310`) |
