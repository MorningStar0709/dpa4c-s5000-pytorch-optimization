# 在 PyTorch/torch_musa 内优化 MTT S5000 上的 DPA4C：v9af 代码与技术报告

[![Code DOI](https://img.shields.io/badge/code%20DOI-10.5281%2Fzenodo.25712439-blue)](https://doi.org/10.5281/zenodo.25712439) [![Report DOI](https://img.shields.io/badge/report%20DOI-10.5281%2Fzenodo.25711200-blue)](https://doi.org/10.5281/zenodo.25711200) [![CI](https://github.com/MorningStar0709/dpa4c-s5000-pytorch-optimization/actions/workflows/ci.yml/badge.svg)](https://github.com/MorningStar0709/dpa4c-s5000-pytorch-optimization/actions/workflows/ci.yml)

[English](README.md) | 简体中文  
许可证：代码与构建载荷采用 MIT，报告/数据/文档采用 CC BY 4.0；详见 [LICENSE](LICENSE)、[LICENSE-MIT](LICENSE-MIT)、[LICENSE-CC-BY-4.0](LICENSE-CC-BY-4.0) 与 [NOTICE.md](NOTICE.md)。

## 这是什么

这是 DPA4C Nano 在 Moore Threads MTT S5000、标准 **PyTorch 2.9 / `torch_musa`** 训练栈内的**案例研究与官方提交实现**（attempt `173827`，v9af），不是通用模型训练加速库。优化限定在框架与算子层：不手写 `.mu` 设备核、不重写引擎；训练栈建立在官方锁定基线镜像 `t4-r4-20261208` 及镜像内置的官方 F6 整机图训练 overlay 之上。

官方 A 榜成绩：`S_train = 8.4757`、`S_infer = 0.9964`（接近平价，推理沿用官方路径）、`S_total = 2.9060`、应用分 `95.2102`、总榜 `95/142`。机制、完整 ablation、负结果与算子图工程软天花板都写在技术报告里，本 README 只做短门面与指路。

## 基线与协议要点

- **基线：** 官方锁定基线镜像 `registry.dp.tech/dptech/dp/native/prod-4666715/4591218/dpa4-s5000-baseline:t4-r4-20261208`（内置官方 F6 overlay `/opt/dpa4-delivery/f6/overlay.tar.gz`，SHA-256 `8ecbaf9b…`）；Run2/Run3 使用官方只读基线脚本，而不是 `run_train.sh`。
- **两侧同一配方：** Run2/Run3 在基线镜像上运行选手提交的同一份 recipe，因此官方 `S_train = 8.4757` 衡量的是该 recipe 下选手训练栈相对基线镜像跑同 recipe 的**栈与配方合效应**。单杠杆隔离效应见下方代表行、[report.pdf](report.pdf) §4 与 `data/lever_effects.csv`。
- **配对与窗口：** Run1/Run4 候选、Run2/Run3 基线，AB/BA 双向配对；标准配方 6000 步 warmup 后取 `(6000, 12000]` 窗口墙钟。编译与图捕获计入全长硬时间门，但不计入计时窗口。
- **精度：** 同一份未改结构的 DPA4C Nano 模型（6 Å 截断、118 元素 type map），全参数前向反向，TF32 关闭且 double-cast 关闭；官方计时与精度硬门同时生效（误差指标为 RMSE，Run1 跑满 N 步用于隐藏集模型测试），`ratio <= 1.01` 是项目内部保真判据。
- **标定常数与方差：** starter 标定常数为 A01/A08/G06 分别 43.709 / 39.215 / 40.24 ms（`data/official_scores.csv`），实测基线锚点有差异（A08 `-10.59%`、G06 `-8.07%`；`data/baseline_anchor_drift.csv`）；协议与轮次方差细节见 [report.pdf](report.pdf) §2–§3。

## 代表性 ablation（primary 行）

| row_id | 对比（baseline → opt） | 任务 / batch / 统计口径 | base_ms | opt_ms | Speedup | 3-seed SD | 门禁 / 采纳 |
|---|---|---|---|---|---|---|---|
| `L1X7_G06_stack_vs_f6` | F6-only → pool + X7 S=32 | G06 / b4 / window mean of 60 blocks | 24.5728 | 6.6550 | 3.692 | 0.0220 | PASS; yes (combined stack) |
| `X7_A01_over_pool_b1` | pool without X7 → pool + X7 S=32 | A01 / b1 / window mean of 60 blocks | 8.7911 | 6.4206 | 1.369 | 0.0029 | PASS; yes |
| `L6_A01_r1` | v9z base (X1 ON) → + loss fusion | A01 / prod / window mean (6 x 1000-step blocks) | 4.8450 | 4.6033 | 1.052 | — | PASS; yes |
| `L6_A08` | v9z base → + loss fusion | A08 / b1 / window mean (6 x 1000-step blocks) | 3.7733 | 3.5350 | 1.067 | — | PASS; yes |
| `L6_G06` | v9z base (r1 Pod A) → + loss fusion | G06 / b4 / window mean (6 x 1000-step blocks) | 6.2150 | 5.8983 | 1.054 | — | PASS; yes |
| `L7_inc_A08` | + loss → + both loss and tiling | A08 / b1 / window mean (6 x 1000-step blocks) | 3.5350 | 3.5083 | 1.008 | — | FAIL (<1.03 increment); no (A08 tiling OFF) |

各行对照基线、batch 与统计口径不同，**不可相乘**推出官方 `S_train`。`base_ms`/`opt_ms` 保留 4 位小数，`Speedup` 保留 3 位小数；3-seed SD 为 `per_seed_1..3` 的样本标准差（`n-1`），未测时标 `—`。完整矩阵（含 `secondary_compilation` 行、launch 计数与 cold compile 数据）见 `data/lever_effects.csv`、`data/payload_matrix.csv` 与 [report.pdf](report.pdf) §4。

## 快速开始

### 在官方 S5000 环境运行

1. 确认官方 `t4-r4-20261208` 镜像及内置 F6 overlay：`sha256sum /opt/dpa4-delivery/f6/overlay.tar.gz`（期望 `8ecbaf9b5be9a1ff0f1b02c68a51f5e0ec5c90849b21b532129c7d55195842ca`）。
2. 放好官方原版 `run_train_base.sh`（SHA-256 `0ac0cefbe442f1dba475756d74a614f14b19be4dc301776bef4b1594753b474c`）：设 `export DPA_TRAIN_BASE_SCRIPT=/path/to/run_train_base.sh`，或拷到 `train/opt/run_train_base.sh`（已 gitignore；本仓不二次分发）。
3. 放好官方 starter `md.sh` 到 `infer/md.sh`（SHA-256 `caa84ac84bd93c9f7dc4c22120ae31b60f85a4f06040a47c10e205d61de22219`；本仓不二次分发）。
4. 在仓库/bundle 根目录运行训练，输出目录放到 git 树之外：

```bash
bash train/run_train.sh --task A01 --recipe train/recipes/A01.json --data /path/to/A01 --output /tmp/dpa-out/A01
```

常用开关：`DPA_TRAIN_F6`、`DPA_TRAIN_BASE_SCRIPT`、`DPA_X1_AT`、`X7_SPLIT_S`、`DPA_LOSS_FUSION`、`DPA_INDUCTOR_TILING`、`H1B_FAST_GUARD`、`DPA_AUTOTUNE_SEED`、`DPA_B1_POOL`（非法取值退出 `2`，精度红线退出 `3`）。完整开关与 fail-closed 规则见 `train/opt/run_train_opt.sh`、`train/run_train.sh` 与 [report.pdf](report.pdf) §2。

### 任意机器可跑的 CPU 检查

```bash
# 纯标准库 Tier B 门禁（不需要 matplotlib/torch；CI 先跑这一层）：
python3 -B -m unittest tests.test_v9j_x7_splitk tests.test_v9l_x1_at tests.test_wrapper_and_switches tests.test_h1b_inject_and_capacity tests.test_h1b_fast_guard tests.test_h1b_frameid_a08 tests.test_compiler_and_loss_fusion tests.test_public_safety_extended tests.test_image_redlines tests.test_build_code_package tests.test_provenance_and_metadata
python3 -B scripts/check_public_safety.py
python3 -B scripts/check_image_redlines.py image/Dockerfile

# 全量验证（需要 requirements.txt 里的 matplotlib>=3.7）：
python3 -m pip install -r requirements.txt
PYTHONDONTWRITEBYTECODE=1 python3 -B -m unittest discover -s tests -t .
python3 -B scripts/audit_numbers.py
```

实测测试数：无 torch/CUDA/triton 时 Tier B 跑 **124 个测试**，0 failure、0 error、**1 skip**（GPU 示例测试）；完整检出跑 **134 个测试**（10 个报告审计 + 124 个代码测试），无 GPU 栈时 1 skip，有 torch+CUDA+triton 时 0 skip；解包后的代码 ZIP 内跑 **124 个纯标准库测试**（不含 `test_audit_numbers.py`）。`scripts/audit_numbers.py` 执行 967 项检查，需要 `data/` 与 `matplotlib>=3.7`。GitHub Actions CI（`.github/workflows/ci.yml`）先跑纯标准库门禁，再安装 `requirements.txt` 与 CPU 版 torch，跑全量测试、数字审计和 CPU 参考示例。

## 可独立运行的最小示例

[`examples/loss_fusion_minimal.py`](examples/loss_fusion_minimal.py) 通过 `importlib` 只读加载真实的 `train/f6/loss_fusion.py`，将融合 Triton FP64 损失的 `loss`、`dL/dE`、`dL/dF` 与纯 PyTorch FP64 eager 参考实现逐项比对，并检查 `STATS['fused']`/`STATS['fallback']` 计数增量与两个 fail-closed 回退配置：

```bash
python3 -B examples/loss_fusion_minimal.py                 # GPU 融合测试；无 torch+CUDA+triton 时退出 2
python3 -B examples/loss_fusion_minimal.py --cpu-reference # 纯 CPU 参考公式自检；不 import triton
```

本机 NVIDIA CUDA GPU（RTX 5090 Laptop，torch 2.14.1+cu130，triton 3.8.0）实测通过；NVIDIA 上只验证**数值正确性**，S5000 性能数字看技术报告。`--cpu-reference` 只依赖 CPU 版 torch，并明确声明未执行 Triton 核。

## 仓库地图

| 路径 | 内容 |
|---|---|
| `train/` | v9af 训练载荷：`run_train.sh`、`opt/run_train_opt.sh` F6 包装器（29 模块存在性检查）、`f6/` 注入与算子模块、配方、bucket plan、计划数组与 AutotuneCache 种子；官方 `run_train_base.sh` 不分发。 |
| `infer/` | `predict.sh` 流式推理入口（官方 `md.sh` 不分发，与官方 starter 逐字节相同）。 |
| `examples/` | `loss_fusion_minimal.py` 最小可运行融合核示例。 |
| `image/` | `Dockerfile` 纯 COPY 兜底层与 `image/README.md`。 |
| `scripts/` | `audit_numbers.py`、`check_public_safety.py`、`check_image_redlines.py`、`build_code_package.py`、`build_zenodo_package.py`。 |
| `tests/` | 标准库 `unittest` 套件与自写 stub；CI 工作流在 `.github/workflows/ci.yml`。 |
| `data/` | 28 张整理后的 CSV（官方成绩、杠杆效应、payload 矩阵、基线漂移等）与 `data/provenance.md`。 |
| `report/`、`report.pdf` | 报告 LaTeX 源码（`report/sections/01`–`10`）与编译后的技术报告：协议 §2、成绩 §3、杠杆 §4、主机–设备 §5、负结果 §6、硬件 §7、上游对照 §8。 |
| `provenance/`、`metadata/` | SHA-256 台账与 Zenodo 元数据 JSON。 |
| `LICENSE*`、`NOTICE.md`、`Makefile`、`requirements.txt` | 双许可声明与正文、来源声明、测试/审计/打包目标，以及离线依赖 `matplotlib>=3.7`。 |

## 链接与标识符

| 资源 | 标识符 / URL |
|---|---|
| 公开 GitHub 仓库 | [github.com/MorningStar0709/dpa4c-s5000-pytorch-optimization](https://github.com/MorningStar0709/dpa4c-s5000-pytorch-optimization) |
| 代码 DOI（始终指向最新发布版本） | [10.5281/zenodo.25712439](https://doi.org/10.5281/zenodo.25712439) |
| 报告 DOI | [10.5281/zenodo.25711200](https://doi.org/10.5281/zenodo.25711200) |
| 上游对照仓库（未 vendored） | [github.com/lhhhappy/dpa4c-mtt-s5000](https://github.com/lhhhappy/dpa4c-mtt-s5000)，commit [541300ba](https://github.com/lhhhappy/dpa4c-mtt-s5000/tree/541300ba2c5e0a70440645a3cd112e92dfea7ee0)（MIT） |

引用建议：代码 *DPA4C on MTT S5000 PyTorch Optimization: v9af Implementation Code (Attempt 173827)*（2026-12-29），Zenodo，版本 DOI [10.5281/zenodo.25740647](https://doi.org/10.5281/zenodo.25740647)；报告 *Optimizing DPA4C on MTT S5000 within PyTorch/torch_musa: Measured Levers, Host-Device Decomposition, and the Operator-Graph Ceiling*（2026），报告版本 DOI [10.5281/zenodo.25711200](https://doi.org/10.5281/zenodo.25711200)。
