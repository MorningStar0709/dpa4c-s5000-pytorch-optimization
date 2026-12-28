# 在 PyTorch/torch_musa 内优化 MTT S5000 上的 DPA4C：v9af 实现代码与技术报告

[![Code DOI](https://img.shields.io/badge/code%20DOI-10.5281%2Fzenodo.25712439-blue)](https://doi.org/10.5281/zenodo.25712439) [![Report DOI](https://img.shields.io/badge/report%20DOI-10.5281%2Fzenodo.25711200-blue)](https://doi.org/10.5281/zenodo.25711200)

[English](README.md) | 简体中文  
**作者：** Yixiang Zhang（张翼翔）  
**许可证：** Python 脚本、shell 脚本、`Makefile`、Dockerfile 构建脚本以及机器生成的训练配置/计划产物采用 MIT License；报告正文、LaTeX/TikZ 源码、图、整理后的数据以及文档/元数据采用 CC BY 4.0。许可证全文见 [LICENSE-MIT](LICENSE-MIT) 与 [LICENSE-CC-BY-4.0](LICENSE-CC-BY-4.0)；互不重叠的逐文件归属表见 [LICENSE](LICENSE)。

本仓库同时包含面向 Moore Threads MTT S5000 GPU 的 **DPA4C v9af 实现代码（提交 attempt `173827`）** 与配套的**技术报告**（`report.pdf`、LaTeX 源码、图、整理后的 CSV 与数字审计台账），而不是只有报告源码的归档。训练 bundle 载荷（`train/run_train.sh`、`train/opt/run_train_opt.sh`、`train/f6/`、配方、bucket plan、计划数组与 AutotuneCache 调优种子）、推理脚本 `infer/predict.sh`、自洽的兜底镜像层（`image/`）、溯源台账（`provenance/`）以及可在 CPU 上运行的单元测试（`tests/`）都是本仓的一等内容。

## Overview

本工作研究在标准 **PyTorch 2.9 / `torch_musa`** 训练栈内对 Moore Threads MTT S5000 GPU 上的 DPA4C 做**框架层**优化：不手写 MUSA C++ 设备核（`.mu` 文件），也不重写整个引擎。集成栈中唯一的自研核函数是 `EnergyLoss` 融合使用的**两个 Triton FP64 核**（自定义 `autograd.Function` 内的前向与反向核），属于 Python/Triton 算子层组件。

训练栈建立在官方锁定基线镜像及其内置官方 F6 整机图训练交付 overlay（`/opt/dpa4-delivery/f6/overlay.tar.gz`）之上，再叠加我们在 `train/f6/` 下的自研注入、算子与编译器配置模块。官方 F6 overlay 模块（`production_runtime.py`、`production_builder.py`、`capture_lease.py` 等）来自**官方镜像交付，不在本仓**。推理基本沿用官方路径：MD/LAMMPS 推理使用官方 starter `md.sh` 且逐字节未改（本仓不二次分发）；`infer/predict.sh` 只增加了可选的 `DP_TRITON_INFER` 开关（默认 `0`，关闭）与可选 stderr 遥测段。因此我们的加速来自**训练**（`S_train=8.4757`），而非推理（`S_infer=0.9964`）。

报告的范围边界保持不变：L1–L8 杠杆都在 PyTorch/`torch_musa` 图捕获、Inductor 配置、静态池驻留、Triton 算子融合与 Python 编排层内工作。报告把**算子图天花板（operator–graph ceiling）**形式化为当前软硬件栈上标准算子/捕获栈的**工程软天花板**，而**不是**硬件物理极限。

### Headline official results and boundary

| 指标 / 榜单 | v9af（`attempt 173827`） | 对照 / 说明 |
|---|---|---|
| `S_total` | `2.9060` | 几何综合值 $\sqrt{S_{\mathrm{train}} S_{\mathrm{infer}}}$（官方回执舍入值 `2.9060`） |
| `S_train` | `8.4757` | A01 `8.0144`、A08 `9.6935`、G06 `7.8374`（G06 较 v9ad 的 `6.6600` 提升 `+17.68%`，来自 L8 种子 + X1） |
| `S_infer` | `0.9964` | 接近平价；全部 9 个推理格位于 `0.9721`–`1.0097` |
| 应用分（application score） | `95.2102` | A01 `95.5339` / A08 `90.0967` / G06 `100.0000` 的精确均值（门槛 $\geq 93 / 86 / 98$） |
| 公开 A 榜排名 | 总榜 `95/142`、应用榜 `40/142` | `eligible=true`；共 142 个合规 A 榜条目；35.2% 的条目 `S_total <3×` |
| 修订版隐藏 B 榜（50 卡） | 不在 19 个合规终榜名额之内 | 官方终榜报告（2026-12-24）：组织方取消两个跨账号复用提交账号资格后剩 19 个合规条目；v9af 不在其中 |
| B 榜头部条目（背景对照） | 第 1 名 `164.31`、第 2 名 `158.30` | 第 1 名 `train 732.64 / infer 36.85`；第 2 名 `train 695.71 / infer 36.02`（50 卡几何均值，与 A 榜口径不可逐项相减） |

为什么我们的 `S_total=2.9060` 与头部自研核引擎（B 榜 `164.31` / `158.30`）相差约两个数量级？报告第 8 节将本栈与赛后公开的仓库 `lhhhappy/dpa4c-mtt-s5000` 对比，commit 为 `541300ba2c5e0a70440645a3cd112e92dfea7ee0`（MIT 许可证，2026-12-24 发布）。报告静态清点了该仓库：**30 个 `.mu` 文件共 20,972 行 MUSA C++**，外加 **35 个 `.py` 文件共 12,799 行 Python**（运行时经 `libmtrtc` 编译）。该引擎绕开 muBLAS 与算子图假设，在核内执行 FP16 WMMA（FP32 主权重/动量），每 500–1000 步才重进一次 Python 重放多步图，并预计算几何量。其 A 榜提交达到 `S_total=162.4367`（A 榜第 1/142，`S_train=706.1315`、`S_infer=37.3665`、应用分 `95.4931`——应用分仅比我们高 `0.28` 分），B 榜排名第 2（`158.30`）。本仓不 vendored 该仓库的任何 `.mu` 源码。完整推导与启动次数桥接见 [report.pdf](report.pdf)（[Report DOI `10.5281/zenodo.25711200`](https://doi.org/10.5281/zenodo.25711200)）与 `report/sections/08-beyond-operator-graph.tex`。

## Repository layout

| 路径 | 内容 |
|---|---|
| `train/` | v9af 训练载荷：`run_train.sh` 入口、`opt/run_train_opt.sh` F6 包装器、`recipes/`（7 个 JSON 配方），以及 `f6/`（16 个 Python 模块：14 个自研加 2 个官方 overlay 适配，含 3 个 bucket plan JSON、`f6-plans/` 与 `autotune_seed/`）。官方 pristine `train/opt/run_train_base.sh` **不分发**。 |
| `infer/` | `infer/predict.sh`（`dpa4-predict-stream/1.0` 流式推理入口，含可选遥测与默认 `DP_TRITON_INFER=0`）。官方 starter `infer/md.sh` **不分发**（与官方 starter 逐字节相同）。 |
| `image/` | `image/Dockerfile`（基于官方 `t4-r4` 基线、镜像 bundle `train/` 相对布局落盘到 `/opt/dpa-opt/train/` 并附带 `/opt/dpa-opt/LICENSE-MIT` 的纯 `COPY` 兜底层）与 `image/README.md`（实际提交镜像 `opt:v8` 身份、overlay 来源考证、精确兜底路径公式与历史载荷档案）。 |
| `provenance/` | `provenance/PROVENANCE.md`（attempt/镜像/starter 溯源与 686 个文件的 SHA-256 核验表）和 `provenance/submission-173827.manifest.sha256`（历史提交包 manifest，仅供溯源参考）。 |
| `report/` | 报告 LaTeX 源码（`main.tex`、`preamble.tex`、`references.bib`、`sections/01`–`10`、`appendix.tex`）。 |
| `report.pdf` | 编译后的报告 PDF（纳入 git 跟踪；在 Zenodo 上也随每个记录单独上传）。 |
| `diagrams/our_stack.tex` | 原生 TikZ 架构图源码。 |
| `figures/` | 三张 6.3 英寸矢量 PDF 图、300 dpi PNG，以及 `figures/scripts/` 下的 Python 绘图脚本。 |
| `data/` | 28 张整理后的 CSV 表及 `data/provenance.md`（单位、样本量、不确定度类型、证据等级与来源实验）。 |
| `number_audit.md` | 可读的数字对账规则、图表映射与机器可核对的 JSON manifest。 |
| `scripts/` | `audit_numbers.py`、`check_public_safety.py`、`check_image_redlines.py`、`build_code_package.py`（代码 Software ZIP）与 `build_zenodo_package.py`（报告源码 zip）。 |
| `tests/` | 标准库 `unittest` 测试，以及 `tests/stubs/` 下自写的最小 stub。不 vendored 任何官方源文件。 |
| `metadata/` | `zenodo-metadata.json`（报告记录元数据）、`software-zenodo-metadata.json`（代码 Software 草稿元数据）与 `metadata/README.md`。 |
| `Makefile`、`requirements.txt` | 构建/测试/审计/打包目标，以及 `matplotlib>=3.7` 依赖（`scripts/audit_numbers.py` 与 `tests/test_audit_numbers.py` 会加载绘图脚本，因此运行它们和重新生成图都需要）。 |
| `LICENSE`、`LICENSE-MIT`、`LICENSE-CC-BY-4.0`、`NOTICE.md`、`.gitignore`、`.dockerignore` | 双许可声明与许可证正文、来源归属声明，以及本地官方文件的忽略规则。 |

## Levers and module map

报告第 4 节（`report/sections/04-levers.tex`）的最终采纳结论：**L1 pool+X7**（L2 与 L1 重叠、不叠加），L3 家族的**仅 A08 守卫快路径**（`h1b_fast_guard`，A08 默认开，A01/G06 保留官方 guard），全任务 **L6** 损失融合，A01/G06 的 **L7** Inductor tiling，以及 G06 的 **L8** 离线调优种子；**L4**、**L5** 与 L3 早期 pre-stamp `slim_guard` 变体未作为独立臂采纳。在 v9af 上，包装器除了 A01 之外，还对 **G06** 正式配方默认开启 X1 坐标下降编译器调优（与 G06 AutotuneCache 种子一起），把官方 G06 训练比值从 `6.6600`（v9ad）提高到 `7.8374`（`+17.68%`，见报告表 1）。

### Report levers and final adoption

| 杠杆 | 机制 | v9af 中的状态 |
|---|---|---|
| 官方 F6 整机 overlay（外部底座） | 官方分桶图捕获（`CaptureLease` 重放、编译后的 lower 图、冷准入），来自官方 `t4-r4` 基线镜像内 `/opt/dpa4-delivery/f6/overlay.tar.gz` | **官方镜像依赖，本仓不分发**；由包装器只读解包到 `/dev/shm/f6` |
| L1（静态池驻留家族） | 常驻 `InputPool` 保存逐帧静态邻居图（`edge_index`/`edge_vec`/`edge_mask`）与标签；原生采样器照常推进；按采样到的帧 ID 组装定形 batch | **采纳**（A01/G06 默认 `DPA_B1_POOL=1`，经 `b1_inject.py` + `h1b_a01_ops.py` + `h1b_frameid.py`） |
| X7（split-K 权重梯度规约） | 仅在图捕获期间，把目标 radial-embedding 权重梯度 GEMM（`(M,N)` 属于 `{(16,48),(24,8)}`、`K>=1024` 且可被 `S` 整除）改为 `S` 段 `bmm` 加求和；默认 `S=32` | **在 A01/G06 采纳**（默认 `X7_SPLIT_S=32`；`0` 关闭回到 v9i 等价基线；A08 形状不触发） |
| L2（预加载重叠 / 连续帧窗预热） | 在冷启动/预热阶段按原生连续帧窗口预热 `graph_preload_cache`，不触碰采样器状态 | **与 L1 能力重叠、不与 L1 叠加**（`preload_graphs.py` b4 适配版保留在载荷与 F6 拷贝清单中） |
| L3（守卫快路径） | 进程内逐字段内联比对 stamp（device、storage、offset、指针、shape、stride、dtype、不可变 version）；结构异常回退官方 guard | **仅 A08 采纳 `h1b_fast_guard`**（默认 `H1B_FAST_GUARD=1`，仅由 A08 `h1b_inject.py` 安装）；未采纳 `slim_guard`；A01/G06 用官方 guard |
| L4（独立图内 compose 实验臂） | 历史 L4 实验臂：把 `gather_body`/`compose_batch_into` 放进重捕获 F6 图 | **未作为报告独立 L4 臂采纳**（关于 H1b 代码接线与报告 L1/L4 标签的关系见下方说明） |
| L5（推理图捕获） | 推理捕获/shim 栈（`infer/capture/`、`b12_layer`） | **未集成**；v9ad 已删除，v9af `infer/md.sh` 与官方 starter 逐字节相同 |
| L6（`EnergyLoss` 融合） | 自定义 `autograd.Function` 内的两个 Triton FP64 核，在受支持的矩形 `mse` 能量+力损失下替换约 45 次前向与 18 次反向 eager 启动 | **A01、A08、G06 全部采纳**（默认 `DPA_LOSS_FUSION=1`；不支持的配置 fail-closed 回退原损失实现） |
| L7（Inductor tiling 配置） | 在 `torch.compile`、`compile_fx` 与 `Scheduler.__init__` 三处重施加 `max_fusion_size=64`、`triton.max_tiles=2`、`prefer_nd_tiling`、`tile_reductions`、`persistent_reductions=True` | **在 A01、G06 采纳，A08 关闭**（默认 `DPA_INDUCTOR_TILING_TASKS=A01,G06`） |
| L8 / X1（离线坐标下降调优与缓存种子） | 离线 CD 产出启动几何 `.best_config` 缓存，运行时 `AutotuneCache` 命中后跳过在线重调优；X1 在预算允许时为冷编译开启 Inductor `coordinate_descent_tuning` | **采纳 L8 G06 种子（615 个 `.best_config` 文件）**；**X1 对 A01 与 G06 正式配方默认开**（`numb_steps>=2000`），**对 A08 默认关**（冷调优会超出 1800 s 超时） |

关于代码与报告 L1/L4 标签的说明：报告第 4 节文字与示意图在讲 L1 池驻留时画的是图外 compose 形态，第 6 节独立 L4 臂讲的是更早期未对齐采样器的图内实验。本仓交付的 v9af `train/f6/b1_inject.py` 与 `run_train_opt.sh` 注入块默认值（`DPA_B1_POOL=1`）采用的是之后 v9g+ 的 **H1b 图内 gather/compose** 接线：原生 `FrameIdSampler` 给出帧 ID，池 gather 与定形组合在重新做冷准入的捕获桶图内执行，原生 Adam eager/foreach 在图外执行；`DPA_B1_POOL=0` 关闭 B1 注入回到仅 F6 链。本 README 如实按代码实际接线说明，并同时指向代码 docstring 与报告对应章节供读者核对完整背景。

### File-level module map

下表覆盖全部 16 个 `train/f6/*.py` 文件以及包装器、入口和数据型载荷目录（其中 14 个 `.py` 为自研，`population_samples.py` 与 `preload_graphs.py` 为官方同名 overlay 模块的 `f6-adapt` 适配版，见 `NOTICE.md`）。官方 overlay 核心模块属于官方镜像 F6 交付（`/opt/dpa4-delivery/f6/overlay.tar.gz`），其磁盘字节从不被修改。精确的存在性检查范围（BL3）：解包并拷贝载荷到 `/dev/shm/f6` 后，包装器的 `for _m in ...; do` 循环（`run_train_opt.sh` 第 157–166 行）只检查 **29 个模块 `.py` 文件**是否存在，完整清单为：`production_runtime`, `production_builder`, `g1_bucket`, `capture_lease`, `cold_admission`, `preload_overlay`, `t1_overlay`, `joint_compaction`, `edge_certificate`, `f6_inject`, `population_samples`, `preload_graphs`, `formal_telemetry`, `h1b_inject`, `h1b_frameid`, `capacity_patch`, `h1b_frameid_a08`, `b1_inject`, `h1b_a01_ops`, `x7_splitk`, `x1_at`, `h1b_fast_guard`, `inductor_tiling`, `autotune_seed_install`, `tail_padding`, `input_pool`, `sampler_state`, `map_plan`, `checked_plan`。不在该 29 项循环清单内的官方模块包括 `graph_preload_cache`（由 `preload_graphs.py` 运行时从镜像路径 import）、`fast_guard`（官方 overlay 守卫模块；我们自己的 `h1b_fast_guard` **在**循环内）和 `metadata_census`（由 `f6_inject.py` 在 `try/except` 中 import）；`loss_fusion` 同样会被 `cp` 拷入 `/dev/shm/f6`，但由 `f6_inject` hook 导入而不在 `for _m` 清单里。

| 文件 / 目录 | 在 v9af 中的职责（依据源码 docstring 与代码核实） |
|---|---|
| `train/run_train.sh` | 官方 starter 训练入口加前置精度红线守卫（`TF32` 覆盖、`DP_ACT_INFER`）与委派前导：在 `DPA_TRAIN_F6` 真正未设置时默认 `1`，并 `exec` bundle 内 `train/opt/run_train_opt.sh`。不走委派时，用配方与 `pretrained-dev.pt` 的 `model_params` 生成 `input.json`，运行 `deepmd.main` 训练并 fail-closed 冻结出 `frozen.pt2`。 |
| `train/opt/run_train_opt.sh` | F6 bundle 包装器：定位并用 SHA-256 钉死官方 pristine `run_train_base.sh`（`0ac0cef...`），执行精度与开关门禁（校验/用法错误退出码 `2`，组合/精度拒绝退出码 `3`），把官方 `overlay.tar.gz` 解包到 `/dev/shm/f6`，再叠加我们的 `train/f6/` 模块与 plan，检查必需模块齐全，在临时派生基脚本中注入 F6 env 与安装块后 `exec` 运行。 |
| `train/f6/f6_inject.py` | 派生基脚本上的 F6 G-arm 安装包装器（作用于 `/dev/shm/f6`）：复刻官方 `child_combo` variant-A + `child_g2` G-arm 安装顺序，关闭 metadata census 记录器，并追加 env 门控的损失融合 hook（`DPA_LOSS_FUSION=1`）包装 `Trainer.run` 统计指标。 |
| `train/f6/f6_plan_gen.py` | 离线 plan 生成记录器（原生运行、不改数值）：把每个训练步精确的 lower 边界 ABI `(n, E)` 与 reader 抽帧记录到 `F6_PLAN_OUT` 指定的 JSON（受 `G2_CASE` 与 `F6_PLAN_OUT` 控制）。 |
| `train/f6/population_samples.py` | 官方 `population_samples.py` 的 f6-adapt 适配版：仅从不可变 reader 总体做冷启动代表帧选择，支持 `batch_size>1` 的逗号分隔帧列表；`batch_size=1` 行为与官方模块一致。由包装器拷贝顺序覆盖 `/dev/shm/f6` 中的同名官方模块。 |
| `train/f6/preload_graphs.py` | 官方 `preload_graphs.py` 的 f6-adapt 适配版：从 reader 总体预计算原生 GPU 预加载图（`batch_size>1` 按连续帧窗口预热）；从不调用 `get_batch`、shuffle、前反向或优化器，保护采样器状态。同样覆盖 `/dev/shm/f6` 中的同名模块。 |
| `train/f6/h1b_inject.py` | A08 H1b 注入（捕获 gather 端到端消除 `get_data`）：prefill 枚举全部 562 个 A08 帧，用 `FrameIdSampler` 捕获 `(sid,setid,fid)`，在图内执行池 gather + 官方桶 lower/loss/backward 并重跑 D6 冷准入，打 Adam foreach patch，对 `H1B_ADAM`/`H1B_POOL`/`H1B_CAP_PLAN`/`H1B_P0`/`H1B_P1`/`DPA_DISP_RNG_KEEP`/`H1B_FAST_GUARD` 做 fail-closed 校验，并安装 A08 `h1b_fast_guard`。 |
| `train/f6/h1b_frameid_a08.py` | A08 单帧（`batch_size==1`、单 set）宿主侧 `FrameIdSampler`：上下文门控的 `_get_subdata`/`_load_set` hook，捕获权威 `idx` 与 `set_count`，不实例化/上传帧；遇到错误 shape、`pair_margin`、非空 modifier、`batch_size != 1`、sid/当前 set 不匹配或 hook 漏调/重调时 fail-closed。A08 下由包装器绑定为 `sys.modules["h1b_frameid"]`。 |
| `train/f6/h1b_frameid.py` | 供 A01/G06 使用的对齐 N 帧 `FrameIdSampler`（支持 `b1` 与 `b4`）：闭包绑定 `sid`，支持 index-shuffle 与 physical-shuffle 两类 reader（通过记录的置换与内容哈希恢复原始帧号）；对 shape/set/边距/reader 变体异常 fail-closed。 |
| `train/f6/b1_inject.py` | A01/G06 全帧池 + H1b 注入（默认 `DPA_B1_POOL=1`）：prefill 建稠密邻居图与标签常驻池，每步原生采样器只推进帧 ID，图内 gather/compose（含 v9v 的 A01 `nf=1` 预合成与 G06 `b4` `compose_fast`），冷重准入并做原生 prepared-args 逐位探针，以及 `DPA_DISP_RNG_KEEP` RNG 保持 hook（对齐 `disp_freq=1000`）。对 `B1_ADAM`、`H1B_POOL`/`STAGE1_POOL`、`H1B_CAP_PLAN`（A01/G06 必须为 0）fail-closed 校验。 |
| `train/f6/h1b_a01_ops.py` | 纯 torch/numpy 的逐帧 prefill 字段助手与 N 帧定形组合算子（模块 import 时不依赖 overlay）：构建定宽邻居行，按官方 `checked_frame` 语义拼出有序 N 帧边、padding、目标/源排列与 `row_ptr`；用 N+4 个 int64 的控制张量 ABI（`[pad, e_0..e_{N-1}, E_total, c0d, c0s]`）承载运行时长度。 |
| `train/f6/capacity_patch.py` | A08 计划驱动的边容量补丁（`H1B_CAP_PLAN=1`）：读取 `A08-bucket-plan.json`（128 粒度容量），核对官方 `production_builder.py`/`production_runtime.py` 的 SHA-256 钉值与唯一锚点，仅在内存中把 1024 取整改为按 plan 容量检查（`capacity_for`/`strict_capacity_for`），并验证磁盘文件 `sha256_before == sha256_after`。任何漂移均 fail-closed。 |
| `train/f6/h1b_fast_guard.py` | `CaptureLease.guard()` 的语义等价快路径（`H1B_FAST_GUARD=1`）：内联 lease/maps/token stamp 与参数/缓冲/梯度/slot 比对；遇到结构异常（键重排、多/缺键、token 对象改变、梯度存在性变化）原样委派官方原 guard，不改变接受/拒绝结果；真正违规时撤销 lease。仅在 A08 `h1b_inject` 调用 `install()` 时安装。 |
| `train/f6/x7_splitk.py` | X7 split-K 运行时补丁（`X7_SPLIT_S`，包装器默认 `32`）：包装 Inductor `extern_kernels.mm`/`addmm` 与图捕获上下文 `__enter__`/`__exit__`，仅在捕获期间且仅对 `(M,N)` 属于 `{(16,48),(24,8)}`、二维 `float32`、`K>=1024` 且 `K%S==0` 的目标 GEMM 执行 split-K `bmm` 求和。捕获外或 `S=0`（关闭）时全部走原核函数。 |
| `train/f6/x1_at.py` | X1 编译器级坐标下降调优开关（`DPA_X1_AT`，测试可用 `X1_AT_NO_AUTO_INSTALL=1` 禁止自动安装）：幂等设置 `torch._inductor.config.coordinate_descent_tuning=True`，并在 `compile_fx` 与 `Scheduler.__init__` 两个入口重施加。 |
| `train/f6/loss_fusion.py` | L6 融合 `EnergyLoss`：`_FusedEnergyForceMSE`（`torch.autograd.Function`）内的 Triton FP64 `_loss_fwd_kernel` 与 `_loss_bwd_kernel`，保留外部 0 维 `pref_e`/`pref_f` slot 与显示指标；`_prepare` 执行严格 fail-closed 适用性检查，遇到不支持的 flag、dtype、shape、ragged `n_node`、`frame_mask` 等返回回退原因并计入 `STATS['fallback']`。 |
| `train/f6/inductor_tiling.py` | L7 Inductor tiling 配置：在 `torch.compile`、`compile_fx`、`Scheduler.__init__` 三处应用 `TILING_CONFIG`（`max_fusion_size=64`、`max_tiles=2`、`prefer_nd_tiling`、`tile_reductions`、`persistent_reductions`），进程级生效。仅当包装器导出 `DPA_INDUCTOR_TILING=1` 时才被 import。 |
| `train/f6/autotune_seed_install.py` | G06 离线调优种子安装器（`DPA_AUTOTUNE_SEED`，默认 `"1"`）：仅在 G06 上、编译发生前，把随仓的 `autotune_seed/**/*.best_config` 复制到生产缓存根 `/tmp/dpa-fast-cache-0`，让 torch 原生 `AutotuneCache` 命中并跳过在线调优。`DPA_AUTOTUNE_SEED=0` 是字节透明 no-op。 |
| `train/recipes/`（7 个 JSON） | 生效配方：`A01.json`（bs=1、48k 步、V4 lr/力权设置、`disp_freq=1000`），`A08.json`（bs=1、30k 步、`disp_freq=1000`），`G06.json`（bs=4、12k 步 HOF12K、`disp_freq=1000`），另有历史 `A01_V1.json`–`A01_V4.json` 变体（经递归 JSON diff 核实，`A01_V4.json` 与生效 `A01.json` **唯一不同的键是 `training.disp_freq`**：`100` vs `1000`；两文件的 `start_pref_f` 均为 `100.0`）。运行时由 `run_train.sh` 剥离非 DeepMD 元数据键（`schema_version`、`task`、`notes`、`description`）。 |
| `train/f6/*-bucket-plan.json`（3 个文件） | 按官方方法为我们的 HOF 配方重新生成的 F6 bucket plan（`A01` b1 K4、`G06` b4 K4、`A08` K9 plan，其中 `e_capacity` 为 128 粒度供 `capacity_patch.py` 使用）。由包装器拷入 `/dev/shm/f6`。 |
| `train/f6/f6-plans/` | 机器生成的 plan 观测数据：3 个顶层 `*-observations.json` 文件，加上 3 个子目录（`A01-payloads/`、`A08-payloads/`、`G06-payloads/`）中的 19 个逐 payload 签名 `.json` 文件与 19 个对应的 `.npz` 计划数组；由包装器拷入 `/dev/shm/f6-plans`。只含计划张量/几何索引与输入/标签标记，不含模型权重。 |
| `train/f6/autotune_seed/` | 615 个 `.best_config` 纯标量 Triton 调优文件（XBLOCK/YBLOCK/R0_BLOCK/`num_warps`/`num_stages` 及缓存簿记哈希，`found_by_coordesc=True`，总计约 132 KB），外加 `manifest.json`（逐文件大小、SHA-256、镜像、配方与重生成溯源说明）。 |

## Running on MTT S5000 (official environment)

训练需要官方比赛环境（Bohrium Pod 或等价官方评测镜像）与 Moore Threads S5000 GPU。没有 Bohrium/官方镜像权限的外部读者**无法**在本地工作站上复现 S5000 GPU 训练；但他们可以完整运行下一节的全部 CPU 离线检查。

### Step 1: official image and F6 overlay check

- 官方锁定基线镜像：`registry.dp.tech/dptech/dp/native/prod-4666715/4591218/dpa4-s5000-baseline:t4-r4-20261208`。
- 提交所用容器镜像（`image.ref`）：`registry.dp.tech/dptech/dp/native/prod-4864231/4784063/dpa4-s5000-opt:v8`，OCI digest `sha256:96a03ba14906b211b3366a69ce5606be56d217dda7c8af7e8d7408fd5e9e49b7`。v9af 的训练载荷没有重建镜像：实际生效的包装器与载荷由 bundle 的 `train/` 目录提供（见 `image/README.md`）。
- 官方 F6 交付包 `/opt/dpa4-delivery/f6/overlay.tar.gz` **本来就内置在官方 `t4-r4-20261208` 基线镜像中**（已在直接以该基线启动的 Pod 上核实；SHA-256 `8ecbaf9b5be9a1ff0f1b02c68a51f5e0ec5c90849b21b532129c7d55195842ca`）。在容器内确认它存在：

```bash
test -f /opt/dpa4-delivery/f6/overlay.tar.gz && ls -l /opt/dpa4-delivery/f6/overlay.tar.gz
sha256sum /opt/dpa4-delivery/f6/overlay.tar.gz
# Expected SHA-256: 8ecbaf9b5be9a1ff0f1b02c68a51f5e0ec5c90849b21b532129c7d55195842ca
```

### Step 2: official pristine run_train_base.sh placement

`train/opt/run_train_opt.sh` 从不修改 `/opt` 下的官方文件。它会对**官方 pristine `run_train_base.sh`**（`ga-20261211-r3` starter `run_train.sh` 副本，SHA-256 `0ac0cefbe442f1dba475756d74a614f14b19be4dc301776bef4b1594753b474c`）生成一份临时派生副本，在派生**前后**各核验一次 SHA-256 并检查锚点字符串，任何不一致都以**退出码 `2`** 拒绝。

由于该文件属于官方 starter 材料，本仓**不二次分发**。请从你持有的官方 `ga-20261211-r3` starter 包中取得它并核对：

```bash
# Set this to your local official starter copy (outside this repo or inside train/opt/):
OFFICIAL_BASE=/path/to/official/run_train_base.sh
sha256sum "$OFFICIAL_BASE"
# Expected: 0ac0cefbe442f1dba475756d74a614f14b19be4dc301776bef4b1594753b474c
```

有两种受支持的就位方式，其优先级严格按 `run_train_opt.sh` 第 38–49 行代码执行：

- **方式 A — 使用 `DPA_TRAIN_BASE_SCRIPT` 环境变量（不拷入 `train/opt/`）**，在 `bash train/run_train.sh ...` 中可用的条件是 **`train/opt/run_train_base.sh` 不存在**（直接调用 `bash train/opt/run_train_opt.sh ...` 时也生效）。原因：`run_train.sh` 委派时会设置 `DPA_OPT_DELEGATED=1` 和 `DPA_OPT_TRAIN_DIR=<bundle>/train/opt`；`run_train_opt.sh` 第 38 行判断 `DPA_OPT_DELEGATED == 1 && -f "${_OPT_TRAIN_DIR}/run_train_base.sh"`，当该文件不存在时条件为假，进入 `else` 分支读取 `DPA_TRAIN_BASE_SCRIPT`（第 43–48 行）。反之，若 `train/opt/run_train_base.sh` 已存在且你经由 `run_train.sh` 运行，`_OPT_TRAIN_DIR` 下的同名文件优先于 `DPA_TRAIN_BASE_SCRIPT`。若 `DPA_TRAIN_BASE_SCRIPT` 非空但指向不存在的文件，会 fail-closed 退出 `2`，不会静默换用其他脚本。

  ```bash
  export DPA_TRAIN_BASE_SCRIPT="$OFFICIAL_BASE"
  ```

- **方式 B — 直接拷到包装器旁 `train/opt/run_train_base.sh`**：`train/opt/run_train_base.sh` 已写入 `.gitignore` 和 `.dockerignore`，git 和 `image/Dockerfile` 构建都不会收入它。执行 `bash train/run_train.sh ...` 时 `_OPT_TRAIN_DIR` 为 `train/opt` 且 `DPA_OPT_DELEGATED=1`，第 38 行会选中 `train/opt/run_train_base.sh` 并核对其 SHA-256。两种方式进入的是同一个包装器派生路径。注意：放入官方原件后若运行 `check_public_safety.py`，它会按红线拒绝官方文件字节出现在目录中——本地跑训练与发布前扫描请分开进行（见下文说明）。

  ```bash
  cp "$OFFICIAL_BASE" train/opt/run_train_base.sh
  # Optional local sanity check of placement:
  sha256sum train/opt/run_train_base.sh
  ```

### Step 3: official md.sh placement and inference entrypoints

v9af 的 MD/LAMMPS 分子动力学推理脚本 `infer/md.sh` 与官方 starter `asset/starter/md.sh` **逐字节相同**（SHA-256 `caa84ac84bd93c9f7dc4c22120ae31b60f85a4f06040a47c10e205d61de22219`）。早期 v9p 加进 `md.sh` 的捕获 shim 已在 v9ad 移除（L5 推理捕获未集成）。请从你的官方赛题包拷贝（它已被 git 与 docker 忽略；同理，本地放入官方 `md.sh` 后若要跑发布前公共安全扫描，应先移到仓外或在干净检出上扫描，因为扫描器按设计拒绝官方原件字节入库）：

```bash
cp /path/to/official/asset/starter/md.sh infer/md.sh
sha256sum infer/md.sh
# Expected: caa84ac84bd93c9f7dc4c22120ae31b60f85a4f06040a47c10e205d61de22219
```

`infer/predict.sh`（随仓分发，与 v9af 提交逐字节一致）实现流式 `dpa4-predict-stream/1.0` 入口（`bash infer/predict.sh --serve --model <MODEL_PT>`）。与官方 starter `predict.sh`（SHA-256 `989f9849853c11e4fe7765f6d1b2602633e7220beb7a9e65716c5b7d722e3c69`）相比，它只多了两段共 36 行：shell 中导出 `DP_TRITON_INFER="${DP_TRITON_INFER:-0}"` 与 `DPA_INFER_REPO_ROOT`，以及向 stderr 打印 `PREDICT_TELEMETRY` 的 Python 段。该遥测段尝试 `from tools.dpa.infer_opt import collect_predict_telemetry`（并检查 `<repo>/tools/dpa/infer_opt` 目录）——由于本仓刻意不包含 `tools/` 目录，该 import 会抛出 `ImportError`，被 `try/except Exception` 捕获后**自动落入内置 fallback 字典**（包含设备/backend 与环境变量值）。stdout 的 JSON 协议完全不变，默认 `DP_TRITON_INFER=0` 保持官方 eager 推理路径。

### Step 4: training command and recipes

在仓库/bundle 根目录运行，参数为 `--task`、`--recipe`、`--data`、`--output`（`run_train.sh` 还支持可选 `--pretrained-model <MODEL_PT>` 或环境变量 `DPA_PRETRAINED_MODEL`；都未给时依次查找 `<DATA_DIR>/pretrained-dev.pt`、`<DATA_DIR>/models/pretrained-dev.pt`、`<dirname DATA_DIR>/pretrained-dev.pt` 与 `/dev/shm/dpa-data/models/pretrained-dev.pt`）。`<DATA_DIR>` 需在 `train/` 或 `validation/`（或 `data/train`、`data/validation`）下包含带 `type.raw` 的 DeepMD 体系目录。输出目录请放在 **git 树之外**（例如 `/tmp/...`），避免训练产物触发本仓公共安全路径检查：

```bash
TASK=A01   # one of A01, A08, G06
DATA_DIR=/tmp/dpa-official-data/$TASK
OUT_DIR=/tmp/dpa-v9af-out/$TASK

bash train/run_train.sh --task "$TASK" --recipe "train/recipes/${TASK}.json" --data "$DATA_DIR" --output "$OUT_DIR"
```

`$OUT_DIR` 下的产物包括：`input.json`（运行时物化的 DeepMD 配置，含从 checkpoint 提取的 118 元素 `model_params` 与绑定后的数据集路径）、`train.log`、`model.ckpt.pt`（由派生脚本中的 v9j 加固段归一化为常规非符号链接文件并核对 SHA-256）以及 `frozen.pt2`（freeze 错误绝不用 `|| true` 吞掉）。

### Environment switches and fail-closed behavior

下表只列本仓随附 v9af 代码实际读取的环境开关。shell 包装器退出码约定：`2` = 用法错误、基脚本缺失或 SHA 漂移、overlay/模块缺失、开关值非法；`3` = 精度红线或未验证组合拒绝；其余退出码由基脚本经 `exec` 原样传出。

| 变量 | v9af 默认值（经由 `train/run_train.sh`） | 合法取值与 fail-closed 行为 |
|---|---|---|
| `DPA_TRAIN_F6` | `1`（`run_train.sh` 仅在真正未设置时设为 `1`；若直接调用包装器，包装器内 `_F6` 默认 `0`） | `1` 走 F6 链；`0` 或空串 `""` 进入官方 pristine 基脚本分支（`exec bash "$BASE_SCRIPT"`，包装器第 89–95 行），**前提是**基脚本 SHA/锚点通过且下方分支前红线均为干净状态；其他 `DPA_TRAIN_F6` 值退出 `2` |
| `DPA_TRAIN_BASE_SCRIPT` | 未设置 | 官方 pristine 基脚本路径；在 `_OPT_TRAIN_DIR/run_train_base.sh` 未被选中时生效（见步骤 2）。文件必须存在且 SHA-256 等于 `0ac0cef...`，否则退出 `2` |
| `DPA_OPT_TRAIN_DIR` / `DPA_OPT_DELEGATED` | `DPA_OPT_TRAIN_DIR` 未设（优先 bundle `<train>/opt`）；`DPA_OPT_DELEGATED` 未设（委派时由 `run_train.sh` 设为 `1`） | `DPA_OPT_TRAIN_DIR` 覆盖包装器查找目录；预先设置 `DPA_OPT_DELEGATED=1` 会跳过包装器委派、直接走基脚本逻辑 |
| `DPA_PRETRAINED_MODEL` | 未设置（自动在 `--data` 与 `/dev/shm/dpa-data/models/` 下查找） | 预训练 `.pt` 模型路径；命令行 `--pretrained-model` 优先级高于它 |
| `H1B_FAST_GUARD` | `1`（未设置或空串时包装器导出 `1`） | 仅允许 `0` 或 `1`，否则退出 `2`。`1` **只在 A08 安装** fast guard（由 `h1b_inject.py` 调用 `install()`）；A01/G06 保留官方 `CaptureLease.guard` |
| `X7_SPLIT_S` | `32` | 非负整数字符串（`0` 关闭 split-K，GEMM 保持原路径）；非数字值（`abc`、`-1`、`1.5`）退出 `2` |
| `DPA_X1_AT` | `A01` 与 `G06` 为 `1`，`A08` 为 `0`（派生 env 段） | `0` 或 `1`（空串经 shell `${DPA_X1_AT:-...}` 回退任务默认），否则退出 `2`。当有效 `training.numb_steps < 2000`（冒烟配方）时无条件强制改为 `0`；`numb_steps` 缺失、非整数、布尔值、负数或配方不可读均退出 `2` |
| `DPA_LOSS_FUSION` | A01、A08、G06 均为 `1` | `0` 或 `1`，否则在派生 env 段退出 `2`。即使为 `1`，不支持的损失/张量配置也按步回退到原 `LossSlots.call`（计入 `STATS['fallback']`） |
| `DPA_INDUCTOR_TILING` | `auto`（配合 `DPA_INDUCTOR_TILING_TASKS` 默认 `A01,G06`，即 A01、G06 为 `1`，A08 为 `0`） | `auto`、`0` 或 `1`，否则在派生 env 段退出 `2`。`DPA_INDUCTOR_TILING_TASKS` 用于定制 `auto` 模式的逗号任务列表，**但第 276 行是 `export DPA_INDUCTOR_TILING_TASKS="${DPA_INDUCTOR_TILING_TASKS:-A01,G06}"`，因此未设置或显式设为空串 `""` 都会被 `:-` 重新赋成 `A01,G06`**（旧第 278 行注释里“空串关闭全部”的说法已过时）。可靠的全局关闭开关是 `export DPA_INDUCTOR_TILING=0`（`1` 则全局强制开启），不要用 `DPA_INDUCTOR_TILING_TASKS=""` |
| `DPA_AUTOTUNE_SEED` | `1`（Python 注入块中 `os.environ.get("DPA_AUTOTUNE_SEED", "1") == "1"`） | 只有字符串 `"1"` 在 `G2_CASE == "G06"` 时启用；任何其他值均关闭（no-op）。组合回滚 `DPA_X1_AT=0` + `DPA_AUTOTUNE_SEED=0` 恢复到与 v9ad 等价的 G06 行为 |
| `DPA_B1_POOL` | A01/G06 注入块默认 `1` | A01/G06 允许 `0` 或 `1`；`0` 跳过 `b1_inject`（仅 F6 链），其他值退出 `2`（Python `SystemExit(2)`）。A08 不读取 `DPA_B1_POOL` |
| `DPA_DISP_RNG_KEEP` | `1`（`b1_inject.py` 与 `h1b_inject.py` 均默认 `1`，空串也按 `1` 处理） | `0` 或 `1`，否则 `SystemExit(2)`。为 `1` 时在 `disp_freq=1000` 下对非 1000 倍数的第 100 步倍数做一次原生验证抽样（不 forward、不写 lcurve），使抽帧序列与 100 步节奏对齐 |
| `H1B_ADAM` / `B1_ADAM` / `H1B_POOL` | A08：`H1B_ADAM=foreach`（包装器默认）、`H1B_POOL=1`；A01/G06：`B1_ADAM=native`、`H1B_POOL`（兼容旧名 `STAGE1_POOL`）默认 `1` | `H1B_ADAM`/`B1_ADAM` 必须为 `native`、`foreach` 或 `fused`；`H1B_POOL` 必须为 `0` 或 `1`；非法值在模块头部退出 `2` |
| `H1B_CAP_PLAN` / `H1B_P0` / `H1B_P1` | 包装器仅对 A08 设 `H1B_CAP_PLAN=1`、`H1B_P0=1`、`H1B_P1=1`；A01/G06 下 `H1B_CAP_PLAN` 须未设或为 `0` | A08 若继承到 `H1B_CAP_PLAN=0` 拒绝并退出 `2`（128 粒度计划要求）；A01/G06 上 `H1B_CAP_PLAN=1` 拒绝并退出 `2`（A08 专用）。`H1B_P0`/`H1B_P1` 必须为 `0` 或 `1` |
| 精度/组合红线 | 全部未设置或为 `0` | **在 `run_train.sh` 委派前（第 35–45 行）与 `run_train_opt.sh`（第 64–74 行）前置预检的只有 5 个变量**：`TORCH_ALLOW_TF32_MUBLAS_OVERRIDE`、`TF32_OVERRIDE_ENABLE`、`NVIDIA_TF32_OVERRIDE`、`TORCH_USE_MUSA_DOUBLE_CAST`、`DP_ACT_INFER`（`run_train.sh` 预检**不含**下面两个组合变量）。任一变量非空且 `!=0` 均以**退出码 `3`** 拒绝（`DP_ACT_INFER=1` 有 torch_musa #150 旧 RNG 风险）。**`DPA_TRAIN_SYNC_ELIM` 与 `DPA_TRAIN_FIXED_BUILD` 只在 `run_train_opt.sh`（第 81–87 行，位于 `DPA_TRAIN_F6` 分支之前）检查**：值非空且 `!=0` 时**即使 `DPA_TRAIN_F6=0` 也以退出码 `3` 拒绝**（因此 `DPA_TRAIN_F6=0` 走 pristine base 的前提是这两个变量未设或为 `0`、精度红线干净且基脚本 SHA 匹配）。旧 `train_opt`/`train_opt_exp` 模块未随仓分发 |
| `DPA_LOSS_COUNT`（内部诊断） | 未设置（关闭） | **请保持未设置**：可选诊断模块 `loss_launch_count` 从不属于 v9af 候选载荷，本仓也不分发 |

## CPU-only verification and tests

CPU 离线检查按依赖关系严格分为**两层**（两者都请加 `-B` / `PYTHONDONTWRITEBYTECODE=1` 以免产生 `.pyc`）：

- **Tier A — 报告数字审计及其测试（需要 `matplotlib>=3.7`）**：`scripts/audit_numbers.py` 会 import `figures/scripts/fig1`–`fig3` 脚本（约第 364–366 行），而这些脚本顶层 `import matplotlib`。因此在完整 `git clone`（或报告源码包）里运行 `scripts/audit_numbers.py`、`tests/test_audit_numbers.py`、全量 `python3 -B -m unittest discover -s tests -t .`（`make test`）或 `make audit` **都需要先安装 `matplotlib>=3.7`**（执行 `python3 -m pip install -r requirements.txt`）。在没有 `matplotlib` 的环境里直接跑 `audit_numbers.py` 会报 `ModuleNotFoundError: No module named 'matplotlib'`（退出码 `2`）——`matplotlib` 并非只在重新生成图时才需要。
- **Tier B — 纯标准库代码/shell/安全测试子集（不需要 `matplotlib`、`torch`、`numpy` 或任何第三方包）**：下面第二条命令显式列出的 11 个测试模块（即除 `tests.test_audit_numbers` 外的全部测试模块）只使用 Python 标准库和 `tests/stubs/` 下的自写 stub。已在干净 `python3 -m venv --without-pip`（不继承系统 site-packages）环境中实测退出码 `0`。

### Offline verification commands

在完整 `git clone`（或报告源码包）上运行完整验证层（先安装 `requirements.txt`）：

```bash
python3 -m pip install -r requirements.txt

python3 -B scripts/audit_numbers.py
python3 -B scripts/check_public_safety.py
python3 -B -m unittest discover -s tests -t .
python3 -B scripts/check_image_redlines.py image/Dockerfile
```

只运行纯标准库代码/shell/安全测试子集（无 `matplotlib` 也可跑；若在代码 zip 根目录内，用 `python3 -B -m unittest discover -s tests -t .` 即可）：

```bash
python3 -B -m unittest tests.test_v9j_x7_splitk tests.test_v9l_x1_at tests.test_wrapper_and_switches tests.test_h1b_inject_and_capacity tests.test_h1b_fast_guard tests.test_h1b_frameid_a08 tests.test_compiler_and_loss_fusion tests.test_public_safety_extended tests.test_image_redlines tests.test_build_code_package tests.test_provenance_and_metadata
```

预期结果与不同目录树的区别（测试数均由真实运行测得）：

- `scripts/audit_numbers.py`（**需要 `matplotlib>=3.7`**，并需要 `data/`、`report/`）：在完整 git 检出（装好 `requirements.txt`）或报告源码包内退出码 `0`，输出 `total checks: 967`。**不能**在单独的代码 Software zip 内运行，因为代码 zip 不含 `data/`。
- `scripts/check_public_safety.py`（纯标准库）：在完整检出和解包后的代码 zip 内均退出码 `0`，输出 `PUBLIC SAFETY PASS: 0 issues ...`。它执行内部路径/token/明文 secret/CJK 规则（仅 `README.zh.md` 允许 CJK）、官方 `run_train_base.sh`（`0ac0cef...`）与 `md.sh`（`caa84ac...`）SHA-256 黑名单、禁用目录/二进制后缀与 `.npz` 路径/大小规则（钉死精确 SHA 的上游豁免见 `provenance/PROVENANCE.md` 第 4 节）。
- 全量 `unittest discover`（`python3 -B -m unittest discover -s tests -t .` 或 `make test`；完整检出上**需要 `matplotlib>=3.7`**）：在装好 `requirements.txt` 的完整 `git clone` 上运行 **118 个测试**（10 个报告审计测试 + 108 个代码测试），**0 failure、0 error、0 skip**。在解包后的代码 Software zip 根目录（`DPA4C_S5000_v9af_Code/`，请用 `unzip` 或按 `external_attr` chmod 解包以保留 `.sh` 可执行位）里，同一命令和 `make test` 都是**纯标准库**（因为不含 `test_audit_numbers.py`），直接运行得到 **108 个测试**且 **0 failure、0 error、0 skip**。
- 上面的纯标准库子集命令（不含 `test_audit_numbers`）：在 Python 3.10+ 上即使没有 `matplotlib` 也运行 **108 个测试**，**0 failure、0 error、0 skip**（在解包后的代码 zip 根目录按显式模块名运行同样成立）。
- `make audit` 与 `make safety` / `make check-image`：`Makefile` 中 `make audit` 用 `$(wildcard image/Dockerfile)` 判断是否加入 `check-image` 依赖——**仅当 `image/Dockerfile` 存在时**才先跑镜像检查，再跑 `safety` 与 `audit_numbers.py`。因此装好 `matplotlib>=3.7` 后，`make audit` 在**完整仓**和**解包后的报告源码 zip**（有 `data/`/`report/`、无 `image/`）中都能退出码 `0`。单独 `make test`（在代码 zip 内）、`make safety` 和 `make check-image`（代码 zip 自带 `image/Dockerfile`）在代码 zip 内也能独立运行并通过。

### Test coverage and intentionally excluded tests

| 测试文件 | 验证的真实行为（除 `test_audit_numbers` 外的 11 个模块均为纯标准库） |
|---|---|
| `tests/test_audit_numbers.py`（10 个测试，原样保留；仅完整仓/报告源码包，需要 `matplotlib>=3.7`） | 全量数字审计与公共安全通过；临时副本正例；CSV 数值、`.tex` 字面量、内部路径、CJK 篡改反例；哈希 token 规则；GitHub noreply 邮箱放行；`metadata/README.md` 4 个文本块与 `zenodo-metadata.json` 字段逐字相等 |
| `tests/test_v9j_x7_splitk.py` | 包装器拷贝/检查/导入 `x7_splitk`；派生脚本中 X7 导入顺序在 F6/B1 之后；冻结前把 checkpoint 符号链接规范化为常规文件（断链 fail-closed）；通过包装器校验段拒绝非整数 `X7_SPLIT_S`；用 stub torch 模块测试 X7 模块开/关与仅图捕获内目标形状改写 |
| `tests/test_v9l_x1_at.py` | 包装器 X1 接线；按任务默认（A01/G06 开、A08 关）与 `DPA_X1_AT` 覆盖语义（含空串回退默认与非法值拒绝）；`numb_steps` 2000 步门槛（40/1999 关、2000/48000 开、短配方覆盖显式 `1`、非法 JSON/`numb_steps` 退出 2）；条件 import 块；`x1_at.py` 在 stub Inductor 模块上对 `compile_fx`/`Scheduler` 的配置重施加 |
| `tests/test_wrapper_and_switches.py` | 在真实 `run_train_opt.sh` 上验证基脚本缺失/SHA 错误退出 `2`；精度红线（退出 `3`）、`DPA_TRAIN_F6`、sync-elim/fixed-build（退出 `3`）、`H1B_FAST_GUARD` 校验段；派生损失融合与 tiling env 逻辑；`run_train.sh` 用法/参数错误、即使预设 `DPA_OPT_DELEGATED=1` 也生效的前置红线，以及对着隔离临时 bundle 回显脚本验证委派路由 |
| `tests/test_h1b_inject_and_capacity.py` | 各任务派生注入 import（A08 H1b vs A01/G06 B1）、包装器模块拷贝/检查清单、拒绝 A08 继承 `H1B_CAP_PLAN=0`；`h1b_inject.py` 头部 env 门（`H1B_ADAM`、`H1B_POOL`、A08 专用 `H1B_CAP_PLAN`、`H1B_P0/P1`、`DPA_DISP_RNG_KEEP`、`H1B_FAST_GUARD`）；`b1_inject.py` 头部 env 拒绝；`capacity_patch.py` plan 加载、128 粒度容量检查、`strict_capacity_for`、非法/歧义/空容量 fail-closed、官方 SHA/锚点/文件变更拒绝，以及在测试自写的玩具源码桩上验证补丁后 `_build`/`Controller.step` 的真实行为 |
| `tests/test_h1b_fast_guard.py` + `tests/stubs/` | `h1b_fast_guard.py` `install()` env 门与幂等性；未变状态在冷/热缓存下通过且零回退；storage/指针/offset/shape/stride/dtype/version/模式/线程/流/代际/`p.grad` 身份变更触发异常并撤销 lease；结构异常与 token 对象替换回退原 guard/原 maps guard 且不抛错、不撤销 |
| `tests/test_h1b_frameid_a08.py` | `h1b_frameid_a08.py` `FrameIdSampler` 构造校验拒绝（混合体系、非空 modifier、`pair_margin`、batch size 非 1、多 set、缺 hook、空体系）、install/uninstall 与非激活态透传、`next_frame` 正常路径与帧命名，以及重复捕获/缺标记/`pick_idx` 不匹配/非法 `idx`/`set_count`/set 名/总体越界的 fail-closed 分支 |
| `tests/test_compiler_and_loss_fusion.py` | `inductor_tiling.py` 关闭/开启配置应用与三个 Inductor 入口重施加；`loss_fusion.py` `_block` 2 的幂夹取、`_view` 语义，以及 `_prepare` 正常路径和全部 fail-closed 回退原因字符串（`mae`、`loss_func`、`huber`、`relative_f`、`flags`、`terms`、`extra_terms`、`ragged`、`frame_mask`、`no_mask`、`labels`、`mask`、`dtype`、`shape`）；全部 615 个文件的 `autotune_seed` `manifest.json` 大小/SHA-256 核验与 `install()` 门控（写盘全部 mock） |
| `tests/test_public_safety_extended.py`、`tests/test_image_redlines.py`、`tests/test_build_code_package.py` | 新增公共安全红线的正反例与精确 SHA 豁免约束；`image/Dockerfile` 红线正例和 15 个以上反例 Dockerfile；代码 zip 字节级确定性、`SHA256SUMS`（不列自身，用外部 `sha256sum -c SHA256SUMS` 核验）、内容与权限/禁用项检查，按 `external_attr` chmod 纯标准库解包后在代码 zip 内真实运行全量 `unittest discover`（嵌套内层仅让自指包装用例跳过一次；用户直接运行 0 skip） |
| `tests/test_provenance_and_metadata.py` | 溯源 SHA-256 表与磁盘上全部 686 个文件逐一核对，并核对历史 manifest 哈希；`LICENSE` Group A/Group B 对每个仓库文件（含 `LICENSE` 与 `README.zh.md`）构成互不重叠的精确二分；中英文 README 的表格/标题/bash 块/徽章一致性与链接检查；报告/软件元数据字段与互链；`NOTICE.md` 内容检查 |

以下开发期测试**有意不收入**公开仓，原因如下：

- **依赖 vendored 官方源码（`tests/vendor/official/`）的等价性测试**：原版 `test_h1b_fast_guard.py` 中的 11 个变异等价 runner 从 `tests/vendor/official` 导入官方 `capture_lease.py`、`execution_contract.py`、`frozen_maps.py` 与 `map_plan.py`，逐项比较异常类型、异常消息和关闭状态。公开仓禁止二次分发官方交付模块，因此本仓**绝不包含 `tests/vendor/`**。这类对照等价测试应当在装有 `/opt/dpa4-delivery/f6/overlay.tar.gz` 的官方比赛容器内（解包到 `/dev/shm/f6` 后）运行——我们不声称它们能离线在本仓运行。本仓公开的 `tests/test_h1b_fast_guard.py` 改为用**自写最小假对象**测试 `fast_guard` 的真实分支。
- **需要 `deepmd` + torch + 官方 `InputPool`/`checked_frame` 的原生组合逐位等价测试**：原版 `test_h1b_nframe_compose.py` 中的 `TestB4Regression`、`TestSyntheticStress`、`TestComposeFastParity`、`TestPrecomposeNf1`、`TestRealFrames` 与多 lane 池测试依赖 DeepMD 真实的 `build_neighbor_graph`（`deepmd.dpmodel.utils.neighbor_graph`）、torch 张量核、真实 `InputPool`/`checked_frame` overlay 类以及冻结参考模块字节。这些数值等价性不能用假数学库冒充 stub 来“证明”——伪造数值等价断言就是假测试。请在官方 S5000 镜像环境中运行它们；公开仓通过 `capacity_patch`/`h1b_a01_ops` 的源码/接线断言与 shell 门测试覆盖不依赖真实数值核的部分。
- **硬依赖第三方包或已废弃 `train_opt` 路线的测试**：`test_fused_conventions.py`（硬 import `torch` 并在设备上测试 Triton 核布局约定）、`test_fixed_build*.py`/`test_static_build.py`/`test_recipe.py`（测试已废弃的 `train_opt` fixed-build/static-build 路径，而 v9af `run_train_opt.sh` 明确拒绝这些路径与 F6 组合），以及 `test_presubmit_gate.py`（内部提交门禁脚本，本就不公开分发）均不收入。公开测试绝不靠运行时 `skip` 来回避缺 `torch`/`numpy` 的环境：它们根本不 import 这些包。

此外，`predict.sh` 的参数解析与 `train/` 字节哈希也由包装器与溯源测试覆盖；`predict.sh` 内嵌的推理主循环会 import `torch`、`deepmd.infer.DeepPot`、`ase` 与 `numpy`，只能在官方推理环境中执行。

## Building release packages

两个独立的确定性打包脚本分别服务两个 Zenodo 记录：

```bash
# 1. Code Software ZIP (code, self-contained tests, metadata, scripts, docs, provenance; no data/ or report/ LaTeX):
python3 -B scripts/build_code_package.py --out /tmp/dpa-code-release/DPA4C_S5000_v9af_Code.zip

# Unpack preserving Unix exec bits (unzip restores ZipInfo.external_attr modes), verify SHA256SUMS, and run self-contained tests:
unzip -q -o /tmp/dpa-code-release/DPA4C_S5000_v9af_Code.zip -d /tmp/dpa-code-release/extract
(cd /tmp/dpa-code-release/extract/DPA4C_S5000_v9af_Code && sha256sum -c SHA256SUMS && python3 -B -m unittest discover -s tests -t .)

# 2. Report record artifacts (report PDF copy + report LaTeX/figure/data source ZIP) into dist/ (gitignored):
python3 -B scripts/build_zenodo_package.py --out dist/report-zenodo
```

- `scripts/build_code_package.py` 构建确定性 ZIP（固定 mtime `2026-12-28`、成员排序、显式 Unix 权限位、`ZIP_DEFLATED` level 9）：相同输入连续构建两次 SHA-256 完全相同。所有成员位于 `DPA4C_S5000_v9af_Code/` 下。包含 `train/`（不含 `run_train_base.sh`）、`infer/`（`predict.sh`）、`image/`、`tests/`（仅 `.py`，不含 `tests/test_audit_numbers.py`，无 `.pyc`）、`scripts/*.py`、`provenance/`、`metadata/`（Zenodo 元数据 JSON 与 `metadata/README.md`）、`README.md`、`README.zh.md`、`LICENSE*`、`NOTICE.md` 与 `Makefile`，并在 ZIP 内置 `SHA256SUMS` 清单（写盘后脚本自动复核）。`SHA256SUMS` 位于 `DPA4C_S5000_v9af_Code/` 下，用相对该目录的路径列出其余全部成员（从不列自身），因此在目录内直接运行 `sha256sum -c SHA256SUMS` 即可。只要任一候选文件未过 `check_public_safety` 规则，构建即中止；同时它仍要求源仓库中存在 `tests/test_audit_numbers.py` 作为打包输入前置检查。它排除 `.git*`、`data/`、`report/` LaTeX 源、`report.pdf`、`number_audit.md`、`application/` 与 `tools/`。在单独解包的代码 zip 根目录内，`make test`（或 `python3 -B -m unittest discover -s tests -t .`）、`make safety` 和 `make check-image` 都能正常运行并通过；`make audit`（以及 `scripts/audit_numbers.py`）依赖报告 `data/`，需在完整 git 检出或报告源码包内运行。
- `scripts/build_zenodo_package.py` 保留原有职责，服务**报告记录**：在输出目录写出 `Zhang_DPA4C_S5000_PyTorch_Report.pdf`（根 `report.pdf` 副本）与 `DPA4C_S5000_PyTorch_Source.zip`（统一顶层目录 `DPA4C_S5000_PyTorch_Source/`，内含报告 LaTeX/bib、TikZ 图、图与绘图脚本、`data/` CSV 与溯源、`metadata/`、报告脚本、`tests/__init__.py` + `tests/test_audit_numbers.py`（使报告源码包内的测试不依赖 `train/` 也能自洽运行）、`number_audit.md`、`Makefile`、`requirements.txt`、`README*` 与许可证文件）。
- `Makefile` 目标：`make test`（完整仓：需要 `matplotlib>=3.7` 的全量单测；代码 zip 内：纯标准库自带单测）、`make safety`（公共安全）、`make check-image`（Dockerfile 红线）、`make audit`（safety + 有 `image/Dockerfile` 时的镜像检查 + 967 项数字检查；需要 `matplotlib>=3.7` 与 `data/`）、`make package-code`（生成 `dist/DPA4C_S5000_v9af_Code.zip`）、`make package-report`（生成 `dist/report-zenodo/`）。完整报告目标 `make figures`、`make report`（需要带 `latexmk`、`biber`、`lmodern`、`biblatex`、`siunitx`、`tikz`、`booktabs`、`tabularx` 的 TeX Live）与 `make clean` 同样保留。

## Links, DOIs, and citation

| 资源 | 标识符 / URL |
|---|---|
| 公开 GitHub 仓库 | `https://github.com/MorningStar0709/dpa4c-s5000-pytorch-optimization` |
| 代码 Software 概念 DOI（Zenodo Software 记录，涵盖所有版本） | `10.5281/zenodo.25712439`（`https://doi.org/10.5281/zenodo.25712439`） |
| 代码 Software 版本 DOI（预留的草稿版本 DOI，发布后即生效） | `10.5281/zenodo.25712440`（`https://doi.org/10.5281/zenodo.25712440`） |
| 报告版本 DOI（钉死报告发布版 `25711200`） | `10.5281/zenodo.25711200`（`https://doi.org/10.5281/zenodo.25711200`） |
| 报告概念 DOI（Zenodo 报告记录，涵盖所有版本） | `10.5281/zenodo.25711199`（`https://doi.org/10.5281/zenodo.25711199`） |
| 本仓编译好的报告 PDF | [`report.pdf`](report.pdf) |
| 本仓 LaTeX 报告源码 | [`report/main.tex`](report/main.tex)（章节在 `report/sections/`） |
| 外部上游对照仓库（仅引用，未 vendored） | `https://github.com/lhhhappy/dpa4c-mtt-s5000`，commit `541300ba2c5e0a70440645a3cd112e92dfea7ee0`（MIT） |
| 溯源与逐文件 SHA-256 台账 | [`provenance/PROVENANCE.md`](provenance/PROVENANCE.md) |

推荐引用格式：

- 代码（软件）：Zhang, Yixiang. *DPA4C on MTT S5000 PyTorch Optimization: v9af Implementation Code (Attempt 173827)*（版本 `v9af`，2026-12-28）。Zenodo。概念 DOI `10.5281/zenodo.25712439`；版本 DOI `10.5281/zenodo.25712440`（发布后生效）。GitHub：`https://github.com/MorningStar0709/dpa4c-s5000-pytorch-optimization`。
- 技术报告：Zhang, Yixiang. *Optimizing DPA4C on MTT S5000 within PyTorch/torch_musa: Measured Levers, Host-Device Decomposition, and the Operator-Graph Ceiling*（2026）。Zenodo 报告版本 DOI `10.5281/zenodo.25711200`（概念 DOI `10.5281/zenodo.25711199`）。

## Code, report, and data availability

三个分发渠道承载同一工作的互补部分，并通过 DOI 与 URL 互相链接：

| 渠道 | 内容 |
|---|---|
| GitHub 仓库（`MorningStar0709/dpa4c-s5000-pytorch-optimization`） | 完整源码树：v9af 实现代码（`train/`、`infer/predict.sh`、`image/`）、测试与脚本、溯源与许可声明，以及 `report.pdf`、`report/` LaTeX、`figures/`、`diagrams/`、`data/`（28 个 CSV + `provenance.md`）和 `number_audit.md` |
| Zenodo 代码 Software 记录（概念 DOI `10.5281/zenodo.25712439`；发布后版本 DOI `10.5281/zenodo.25712440`） | 两个独立上传文件：由 `scripts/build_code_package.py` 构建的代码 Software ZIP（代码 + 可自测的代码测试 + `metadata/` + 脚本 + 文档 + 溯源 + `SHA256SUMS`；不含 `data/`、`report/` LaTeX 或 `test_audit_numbers.py`，解包后全量测试发现开箱全绿）**以及**作为第二个独立文件的编译报告 PDF |
| Zenodo 报告记录（版本 DOI `10.5281/zenodo.25711200`；概念 DOI `10.5281/zenodo.25711199`） | 两个上传文件：`Zhang_DPA4C_S5000_PyTorch_Report.pdf` 与由 `scripts/build_zenodo_package.py` 构建的报告源码包 `DPA4C_S5000_PyTorch_Source.zip`（LaTeX/TikZ、图与绘图脚本、28 个整理后的 CSV、`number_audit.md`、报告脚本与报告测试、许可证） |

沿用原配套发布仓的报告归档说明：

- `report.pdf` 与 `figures/*.pdf` 有意提交进 git，让读者和 `scripts/audit_numbers.py` 无需先跑 LaTeX 就能检查确切的编译产物。绘图脚本不依赖 LaTeX `width=` 缩放：每个 PDF 的 MediaBox 本身已是 `6.3` 英寸宽，数字审计脚本会直接核验 MediaBox 尺寸。
- 两个层级的可复现性严格分开。**离线重绘图与数字对账**可在任何无 GPU、无网络的 CPU 机器上运行：`figures/scripts/make_all_figures.py`（需要 `requirements.txt` 中的 `matplotlib>=3.7`，可用 `python3 -m pip install -r requirements.txt` 安装）只读 `data/`，重画全部三张图，不内嵌任何实验测量数组；`scripts/audit_numbers.py` 执行上述 967 项检查（因加载绘图脚本，也需要 `matplotlib>=3.7`）。**GPU 测量重跑**则需要官方 MTT S5000 环境并遵循官方协议（训练窗口 `(6000, 12000]`、成对 AB/BA 轮次、预注册的四层推理门与官方标定常数）；本仓的 CPU 脚本无法重测 GPU 数字。
- `data/` 中的证据等级逐行标注在 `data/provenance.md`，从不混淆：**primary**（一手）数值来自保留的运行 JSON 或保留的一手实验/归档报告；**secondary compilation**（二手汇编，表中标 `Sec.`、图 2 中标 `*`）数值按项目调优手册归档记录引用，其原始单轮运行 worktree 目录后来已被清理。隐含步时（starter 常数除以官方比值）明确标为比值推导估计值，而非实测墙钟时间。
- 仅引用、不在本仓二次分发的官方材料：官方 `run_train_base.sh`、官方 `asset/starter/md.sh`、官方基线镜像内 `/opt/dpa4-delivery/f6/overlay.tar.gz` 中的官方 F6 overlay 模块、官方比赛任务说明/计时配置/终榜报告 PDF 与 JPG 文件（在 `report/references.bib` 与 `data/source_hashes.csv` 中按标题与 SHA-256 引用），以及模型权重（`pretrained-dev.pt`）、`application/` 训练 checkpoint 与轨迹、第三方 `.mu` 核源码。

## Licensing

准绳规则（对本仓库与代码 Software ZIP 具有权威效力；见 `LICENSE` 与 `NOTICE.md`）：Python 脚本、shell 脚本、`Makefile`、ignore 文件、`requirements` 依赖清单、Dockerfile 构建脚本以及机器生成的训练配置/计划产物（配方、bucket plan、plan 观测、`.best_config` 调优缓存与 `f6-plans` `.npz` 数组）采用 **MIT License**；报告正文、LaTeX/TikZ 源码、图、整理后的报告数据以及文档/元数据文本采用 **CC BY 4.0**。每一个文件——包括 `LICENSE`、`LICENSE-MIT`、`LICENSE-CC-BY-4.0` 与 `README.zh.md`——都严格归入 `LICENSE` 中一个组，由 `tests/test_provenance_and_metadata.py` 自动核验。`train/run_train.sh` 与 `infer/predict.sh` 中源自官方 starter 模板的原始部分，以及 `train/f6/population_samples.py` 与 `train/f6/preload_graphs.py` 中源自官方 overlay 的原始部分，仍归比赛组织方/相应权利人权利约束（见 `NOTICE.md`）；其余 14 个 `train/f6/*.py` 模块与 `run_train_opt.sh` 为自研。

| 许可证 | 覆盖文件 | 全文 |
|---|---|---|
| **MIT License**（Group A） | Python 脚本（`scripts/`、`figures/scripts/`、`tests/` 含 `tests/stubs/`）、shell 脚本（`train/run_train.sh`、`train/opt/run_train_opt.sh`、`infer/predict.sh`）、`Makefile`、`.gitignore`、`.dockerignore`、`requirements.txt`、`image/Dockerfile`，以及 `train/recipes/` 与 `train/f6/` 下全部代码和机器生成的配置/计划文件（`.json`、`.npz`、`.best_config`、`manifest.json`） | [`LICENSE-MIT`](LICENSE-MIT) |
| **CC BY 4.0**（Group B） | `README.md`、`README.zh.md`、`NOTICE.md`、`LICENSE`（双许可声明文件自身）、`image/README.md`、`provenance/` 记录、`metadata/`、`report/` LaTeX 与参考文献、`report.pdf`、`diagrams/`、6 个 `figures/*.pdf` 与 `figures/*.png` 图文件、`data/` CSV 与 `data/provenance.md`、`number_audit.md`，以及 `LICENSE-CC-BY-4.0` | [`LICENSE-CC-BY-4.0`](LICENSE-CC-BY-4.0) |

## Acknowledgments

作者衷心感谢 Mia（基于月之暗面 Kimi 模型、在 OpenCode/OpenChamber 环境中运行的 AI 软件工程智能体）在底层工程调研、报告撰写与代码发布中的持续技术协作。Mia 的贡献包括性能瓶颈诊断、代码与测量审计、数据提取与数字对账、绘图流水线构建以及 LaTeX 起草。全部测量数据、论断与解释均由人类作者亲自复核与验证，作者对本文与代码的内容和结论承担全部责任。我们也感谢 DPA 比赛组织方提供的官方 starter 脚本、基线镜像与 F6 交付 overlay（运行时栈建立在它们之上），并感谢 `lhhhappy/dpa4c-mtt-s5000` 的上游作者在赛后公开分享其引擎。
