# 在 PyTorch/torch_musa 内优化 MTT S5000 上的 DPA4C：实测杠杆、主机—设备分解与算子图天花板

[English](README.md) | 简体中文

**作者：** Yixiang Zhang  
**许可：** Python 脚本、Makefile 与 requirements 文件适用 MIT 许可；报告文字、LaTeX/TikZ 源码、图、整理后的数据与文档适用 CC BY 4.0。全文见 [LICENSE-MIT](LICENSE-MIT) 与 [LICENSE-CC-BY-4.0](LICENSE-CC-BY-4.0)；完整文件映射见 [LICENSE](LICENSE) 与下文[许可](#许可)。

## 概述

本仓库配套同名技术报告。它研究在标准 **PyTorch / `torch_musa`** 训练栈内对 Moore Threads MTT S5000 GPU 上的 DPA4C 做**框架层**优化，并用实测的 launch、计时、精度与带宽证据解释由此得到的**算子图天花板**。

报告中明确声明的范围边界：

- 杠杆 L1–L8（覆盖训练与推理，其中 L5 是评估后未集成的推理图捕获杠杆）都工作在 PyTorch / `torch_musa` 图捕获、AOTInductor、Inductor 配置、静态池驻留与 Python 编排之内。**没有手写 `.mu` 或 MUSA C++ 核**，也没有整机引擎重写。集成栈中仅有的自定义核是 `EnergyLoss` 融合（L6）在 `autograd.Function` 内使用的**两个 Triton FP64 核**；它们属于 Python/Triton 算子层组件，不是手写 MUSA C++ 核。
- **算子图天花板**是该硬件/软件栈上标准算子与图捕获栈的**工程软天花板**，不是物理硬件极限，也不是「Python 撞上硬墙」。第 8 节把它与一个外部公开参考实现（`https://github.com/lhhhappy/dpa4c-mtt-s5000`，commit `541300ba2c5e0a70440645a3cd112e92dfea7ee0`，MIT 许可）对照，后者绕开了 muBLAS 与算子图驻留假设。本仓不再分发任何第三方 `.mu` 源码。

最终采纳的杠杆：L1 pool+X7 组合（L2 与 L1 重叠，不叠加）、L3 家族中**仅 A08 生效**的 guard 快路径（`h1b_fast_guard`，A08 默认开启；A01 与 G06 保持官方 guard）、L6 loss 融合（全任务）、L7 Inductor tiling（A01/G06）、L8 离线调优种子（G06）。L4、L5 与 L3 早期的 pre-stamp `slim_guard` 变体未被采纳。

### 官方结果要点

- 最终合格 A 榜提交 `173827`（`v9af`）：`S_total = 2.9060`、`S_train = 8.4757`、`S_infer = 0.9964`，应用分 `95.2102`（A01/A08/G06 分别为 `95.5339 / 90.0967 / 100.0`）；A 榜排名 `95/142`，应用分排名 `40/142`。
- 修订后的官方 50 卡隐藏 B 榜（主办方终版报告，2026-12-24）：两个账号因跨账号提交复用被主办方取消资格后，剩 **19 个合规条目**（官方报告未点名，本报告也不推断姓名）。第一、第二名合规条目分别为 `164.31`（`train 732.64 / infer 36.85`）与 `158.30`（`train 695.71 / infer 36.02`）。

## 仓库结构

| 路径 | 内容 |
|---|---|
| `report/` | LaTeX 报告（`main.tex`、`preamble.tex`、`sections/01`–`10`、`appendix.tex`、已核验的 `references.bib`） |
| `report.pdf` | 编译后的报告 PDF（纳入版本控制；`make report` 从 `report/main.tex` 重新生成） |
| `diagrams/our_stack.tex` | 原生 TikZ 架构图（`Diagram 1`，纯文字标签，无公式） |
| `figures/` | 三张 6.3 英寸矢量 PDF 图（`fig1_host_device_capture.pdf`、`fig2_lever_effects.pdf`、`fig3_hardware_anchors.pdf`）、300 dpi PNG，以及 `figures/scripts/` 下的 Python 脚本 |
| `data/` | 28 张整理后的 CSV 表，外加 `data/provenance.md`，逐字段说明单位、样本量 `n`、不确定度/区间类型、证据等级与来源实验/报告 |
| `number_audit.md` | 可读的数字对账策略、图表映射与机器可核对的 JSON manifest |
| `scripts/` | `audit_numbers.py`（数字对账）、`check_public_safety.py`（公共安全扫描器：内部路径、token、免费邮箱地址与汉字，唯一允许含汉字的文件是 `README.zh.md`）、`build_zenodo_package.py`（Zenodo 上传包构建器） |
| `tests/` | 标准库 `unittest` 正例与临时目录变异的反例 |
| `metadata/` | `zenodo-metadata.json`（Zenodo deposit API 格式）、`metadata/README.md`（该 JSON 的字段镜像：其四个 text 块由单元测试断言与对应 JSON 字段逐字一致） |
| `Makefile`、`requirements.txt` | 复现命令与 Python 绘图依赖（`matplotlib`） |
| `README.md`、`README.zh.md` | 英文版与中文版本说明（内容与数字一致） |

## 快速开始

建议使用 Python 3.10+。重新生成图只需要 `matplotlib`；审计、安全扫描、打包与测试脚本只用 Python 标准库。构建报告 PDF 需要 TeX Live，并装有 `latexmk`、`biber`、`lmodern`、`biblatex`、`siunitx`、`tikz`、`booktabs` 与 `tabularx`。

```bash
# 可选：安装绘图依赖以便重新生成图
python3 -m pip install -r requirements.txt

# 1. 从 data/*.csv 重新生成三张矢量 PDF 图与 300 dpi PNG
make figures

# 2. 运行数字对账与公共安全检查
make audit
# 等价于：
#   python3 scripts/audit_numbers.py
#   python3 scripts/check_public_safety.py

# 3. 运行单元测试（正例，以及 CSV、LaTeX 与安全扫描的篡改反例）
make test

# 4. 干净地构建报告 PDF 并复制到仓库根目录的 report.pdf
make clean && make report

# 5. 构建 Zenodo 上传包（PDF + 源码 ZIP）
python3 scripts/build_zenodo_package.py --out dist/zenodo
```

`report.pdf` 与 `figures/*.pdf` 是有意提交进版本控制的，这样读者与数字审计无需先跑 LaTeX 就能检查确切的编译产物。图脚本不做 LaTeX `width=` 缩放：每张 PDF 的 MediaBox 已是 `6.3` 英寸宽，`scripts/audit_numbers.py` 会直接核对 MediaBox 尺寸。

## 可复现性边界：离线校验与 GPU 重测

本仓库全程严格区分两个层次的可复现性：

1. **离线重绘与数字对账（在任何 CPU 机器上即可运行，不需要 GPU 或网络）。**
   - `figures/scripts/make_all_figures.py` 只读 `data/` 并重绘全部三张图。它不内嵌任何实验测量数组。
   - `scripts/audit_numbers.py` 核验三层：(a) 图的加载函数返回的结果与独立读取 CSV 的结果完全一致；(b) `number_audit.md` manifest 中的每个字面值都等于其由 CSV 推导并格式化的值，且以数字 token 边界出现在指定的 `.tex` 文件中；(c) 跨文件与代数恒等式成立（几何平均与平方根得分在半 ULP 舍入界内、排行榜分箱/中位数/排名由 142 行重算、launch 计数桥接、payload 比值与附录表行、L8 三明治比值、`2*M*K*N/t` GEMM 速率、完整 SHA-256 摘要，以及 provenance 覆盖）。
2. **GPU 测量重跑（需要官方 MTT S5000 环境）。**
   - `data/` 中的 GPU 数字是在锁定的官方竞赛容器镜像内、按官方协议（训练窗口 `(6000, 12000]`、成对 AB/BA 轮次、预先登记的四层推理门禁与官方标定常数）在 Moore Threads MTT S5000 卡上测得的。它们无法由本仓的 CPU 脚本重测。
   - 每行都标注证据等级且从不混用：**primary** 值来自保留的运行 JSON 或保留的 primary 实验/归档报告；**secondary compilation** 值（表中标 `Sec.`、图 2 中标 `*`）取自项目 tuning handbook 的归档，因为原始的逐次运行 worktree 目录后来被清理。每个 CSV 的确切等级见 `data/provenance.md`。

## 代码与数据可得性

本工作的全部 LaTeX 与 TikZ 源码、图生成脚本、整理后的 CSV 数据集、provenance 文档与审计/测试脚本，均随 **the accompanying source archive of this Zenodo record**（`DPA4C_S5000_PyTorch_Source.zip`）提供，也在本仓库中提供。编译后的报告 PDF 随同放在同一条 Zenodo 记录中（`Zhang_DPA4C_S5000_PyTorch_Report.pdf`）。

引用的外部材料（此处不再分发）：

- 公开上游参考引擎 `dpa4c-mtt-s5000`：`https://github.com/lhhhappy/dpa4c-mtt-s5000`（commit `541300ba2c5e0a70440645a3cd112e92dfea7ee0`，MIT 许可）。
- 主办方发布的官方竞赛任务说明、计时配置与终版报告（在 `report/references.bib` 与 `data/source_hashes.csv` 中以标题与 SHA-256 摘要引用；官方 PDF 与 JPG 文件不随包分发）。

## 许可

规范表述（与 `LICENSE`、`report/main.tex` 及 `metadata/zenodo-metadata.json` 的 description 逐字一致）：Python 脚本、Makefile 与 requirements 文件适用 MIT 许可；报告文字、LaTeX/TikZ 源码、图、整理后的数据与文档适用 CC BY 4.0。

| 许可 | 覆盖文件 | 全文 |
|---|---|---|
| **MIT License** | Python 脚本（`figures/scripts/*.py`、`scripts/*.py`、`tests/*.py`）、构建/配置文件（`Makefile`、`.gitignore`）与依赖清单（`requirements.txt`、`figures/scripts/requirements.txt`） | [`LICENSE-MIT`](LICENSE-MIT) |
| **CC BY 4.0** | 报告正文/表格与 LaTeX 源码（`report/**/*.tex`）、参考文献数据（`report/references.bib`）、TikZ 排版源码（`diagrams/our_stack.tex`）、编译后的报告 PDF、图（`figures/*.pdf`、`figures/*.png`）、整理后的 CSV 数据（`data/*.csv`）、元数据（`metadata/zenodo-metadata.json`）与文档（`README.md`、`README.zh.md`、`metadata/README.md`、`data/provenance.md`、`number_audit.md`） | [`LICENSE-CC-BY-4.0`](LICENSE-CC-BY-4.0) |

## 致谢

作者衷心感谢 Mia（基于 Kimi 模型、运行在 OpenCode/OpenChamber 环境中的 AI 软件工程代理）在底层工程调查与本报告准备过程中的持续技术协作。Mia 的贡献包括性能瓶颈诊断、代码与测量审计、数据抽取与数字对账、图流水线搭建与 LaTeX 起草。人类作者审阅并核验了全部测量、主张与解释，并对本报告的内容与结论承担全部责任。
