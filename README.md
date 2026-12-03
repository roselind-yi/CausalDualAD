# CausalDualAD

> **Dual-path time-series anomaly detection with reconstruction and multi-scale prototype matching.**

基于深度学习的时间序列异常检测系统，保留**时序重构**与**原型匹配**双路径作为可对照模块。当前本科毕设主线聚焦 UCR 代表子集的可复现实验与产品化演示；多变量数据和因果不变性仅保留为历史/补充诊断，不再作为当前主实验扩展。

**本科毕设项目** · 指导老师：郭贤杰（南京邮电大学计算机学院）
建议毕设题目：《基于时序重构与原型匹配的时间序列异常检测系统设计与实现》（待导师确认）

---

## 仓库版本与实验定位说明

> 本仓库同时保留项目**两个阶段**的代码与记录。两版定位不同、实验口径不同，因此会看到「新脚本 + 旧结果」「同名模块已被覆盖 + 旧文档仍在」并存的情况，**属预期设计，不是冲突**。

| 阶段 | 时间 | 定位与口径 | 主要对应内容 |
|---|---|---|---|
| **阶段一**（历史） | 2026-10 之前 | 多变量 TSAD + **因果不变性**主线：SMAP / MSL / SMD 多变量实验、因果图与跨域迁移探索 | `docs/目标体系与路线图.md`、`docs/项目现状报告.md`、`src/ucr_pipeline/run_crossdomain.py`、`results/` 下早期指标 json / npy |
| **阶段二**（当前） | 2026-10-14 起 | 本科毕设主线：收窄至 **UCR 代表子集单变量**的可复现实验与产品化演示；因果不变性仅保留为历史/补充诊断，不再扩展 | `docs/本科毕设项目总体设计与完成规划_20261014.md`、`docs/工作现状总览.md`、`src/ucr_pipeline/` 现役模块、`results/` 新实验目录 |

**阅读约定**

1. `src/ucr_pipeline/` 下同名模块（`model.py` / `trainer.py` / `evaluation.py` / `ablation.py` / `run_ucr.py` / `run_mv.py` / `baseline_simad.py`）已由**阶段二版本覆盖**，接口、默认参数与评估口径以当前文件为准。阶段一实现可从基线提交 `29229fd` 取回，例如：
   ```bash
   git show 29229fd:src/ucr_pipeline/model.py
   git diff 29229fd -- src/ucr_pipeline/    # 查看阶段一 → 阶段二的全部改动
   ```
2. `docs/`、`results/` 中阶段一遗留文件**保留未删**，仅用于追溯当时的探索结论；其结论不延续到阶段二，**不可与阶段二结果混用比较**。
3. 阶段二的结论边界、有效证据与下一步，一律以 [docs/工作现状总览.md](docs/工作现状总览.md) 为准。
4. `archive/` 归档目录（含 `scope-reset-20261014` 等旧快照）**仅在本地保留、未纳入本仓库**，仓库内不会出现该路径。

---

## 文档

| 文件 | 内容 |
|---|---|
| [docs/本科毕设项目总体设计与完成规划_20261014.md](docs/本科毕设项目总体设计与完成规划_20261014.md) | **当前唯一设计与执行依据**：新定位、模型、实验、现有证据、问题、完成计划与验收标准 |
| [docs/工作现状总览.md](docs/工作现状总览.md) | **从这里开始**：当前决策、有效结果、证据边界和下一步 |
| [docs/干净环境复验记录_20261014.md](docs/干净环境复验记录_20261014.md) | 全新 Python 环境的安装、测试、模型回放和工作台启动证据 |
| [docs/可借用技术与文献定位.md](docs/可借用技术与文献定位.md) | 文献地图、创新空隙论证、借用清单、表述红线 |
| [docs/工程发现记录.md](docs/工程发现记录.md) | ⚠️ **写论文前必读** —— 代码缺陷、数据陷阱、方法发现 |
| [docs/TSAD研究现状调研_2026-10.md](docs/TSAD研究现状调研_2026-10.md) | 领域研究现状 + 20 篇核心论文 + 可行性判断 |
| [docs/DATASET.md](docs/DATASET.md) | 数据集目录结构与获取方式 |
| `archive/scope-reset-20261014/`（本地归档，未入库） | 已退出主线的历史文档、旧脚本和探索性结果，见上方版本说明第 4 条 |

---

## 环境

```bash
conda activate MDAD          # Python 3.11 + torch 2.9.0 (CPU)
```

本机无独显，完整实验建议使用 GPU 环境（学校服务器或 Colab）。

---

## 快速开始

```bash
# 冒烟测试（合成数据，无需真实数据）
python -m src.ucr_pipeline.run_ucr --smoke-test    # 单变量
python -m src.ucr_pipeline.run_mv  --smoke-test    # 多变量

# 单变量（UCR）
python -m src.ucr_pipeline.run_ucr --ucr-path ./data --dataset-ids 1 2 3 4 5

# 多变量（SMAP / MSL / SMD）
python -m src.ucr_pipeline.run_mv --data-root ./data --datasets SMAP MSL SMD \
    --epochs 10 --save-dir results/mv

# 调试（CPU 友好）
python -m src.ucr_pipeline.run_mv --datasets SMAP \
    --max-points 8000 --start-offset 3000 --window-size 64 --batch-size 128 --epochs 5

# 消融：窗口池化对比（验证 max 池化的必要性）
python -m src.ucr_pipeline.run_mv --datasets SMAP --pool mean --assign-mode center  # 旧行为
python -m src.ucr_pipeline.run_mv --datasets SMAP --pool max  --assign-mode full   # 新默认
```

---

## 模型结构

```
输入 (B, W, C)
  ↓
时频双域预处理：FFT 沿时间维 → (B, freq_bins, C) → 取前 k 个频率分量
                → 展平 (B, k*C) → MLP → (B, W, 64)
  ↓ 拼接 → (B, W, C+64)
多尺度卷积（kernel 3/5/7）→ (B, W, hidden=128)
  ↓
Transformer 编码器（4 头 3 层）
  ├→ 重构路径：通道独立、权重共享 → (B, W, C) → max 聚合 → (B, W)
  ├→ 原型路径：作用于重构误差 → (B, W) → max 聚合
  └→ 不确定性估计 → 自适应权重
       ↓
   融合异常分数 (B, W)
```

**max 聚合语义**：任一通道异常 → 该时间点异常。

**三个正交配置维度**（消融实验必须正交，详见 [工程发现记录](docs/工程发现记录.md)）：

| 维度 | 参数 | 取值 | 默认 |
|---|---|---|---|
| 通道聚合 | `--aggregate` | max / mean / topk_mean | max |
| 窗口池化 | `--pool` | max / mean / topk_mean | **max** |
| 分数分配 | `--assign-mode` | full / center | full |

> ⚠️ 2026-10-13 修复：此前 `pool` 固定为 `mean`，导致稀疏异常被稀释
> （64 点窗口里 5 个异常点 → 分数稀释到 0.078 倍），SMAP AUROC 因此从 0.80 掉到 0.48。
> **池化必须是 max，否则 VUS-PR 与跨数据集比较都不可信。**

---

## 项目结构

```
CausalDualAD/
├── src/ucr_pipeline/          # 唯一活跃代码
│   ├── run_ucr.py             #   单变量入口（UCR）
│   ├── run_mv.py              #   多变量入口（SMAP/MSL/SMD）
│   ├── model.py               #   双路径模型（支持任意通道数）
│   ├── trainer.py             #   训练器（统一设备管理 + 批量推理）
│   ├── data.py                #   数据加载（通道化预处理 + 多变量加载器）
│   ├── evaluation.py          #   评估指标（AUROC + VUS-ROC/PR + Top-k + F1）
│   ├── config.py              #   配置管理
│   ├── prepare_data.py        #   数据下载/转换/验证
│   ├── ablation.py            #   消融实验框架（7 种配置）
│   └── baseline_simad.py      #   SimAD 基线对比
├── docs/                      # 文档（现状报告、调研、数据集说明、论文草稿）
├── data/                      # 数据集本地目录（gitignore，不入库）
├── results/                   # 实验结果（指标 JSON 入库，权重不入库）
├── archive/                   # 旧快照归档（仅本地保留，不入库）
└── requirements.txt
```

---

## 当前状态

**毕设进行中的工作版本，实验数据正在复现与校准中，暂不可作为结论引用。**

| 模块 | 状态 |
|---|---|
| 代码重构 | ✅ 单一入口、FFT/cdist 向量化、设备统一、通道化 |
| 评估指标 | ✅ 多区间 Top-k + 点级 AUROC/AP + oracle-threshold F1（未冒充 VUS） |
| 消融实验 | ✅ 两项必要消融完成三 seed，并通过 checkpoint 回放 |
| 基线对比 | ✅ 对齐窗口评分的独立均值重构基线完成 |
| 多变量管线 | ✅ SMAP 25 通道 / MSL 55 通道 / SMD 38 通道可跑 |
| 受控干预评估 | ✅ offset/noise 三强度，主模型三 seed |
| 固定额外片段 | ✅ 两个连续片段，保留单类别与失败结果 |
| 干净环境复验 | ✅ Python 3.10 全新 venv，27 项测试、回放与 HTTP 检查通过 |
| 强基线复现 | ⏸️ 非本科当前必需，是否增加由导师确认 |
| 论文/PPT/正式说明 | ⏸️ 等待学校模板后制作 |

当前结论和下一步以 [工作现状总览](docs/工作现状总览.md) 为准。

---

## 核心修复记录

| 问题 | 旧代码 | 修复后 |
|---|---|---|
| FFT 计算 | 双重 Python for 循环 | `torch.fft.rfft` 向量化 |
| 原型匹配 | 逐时间步 `pairwise_distance` | `torch.cdist` 一次性算完 |
| 设备管理 | forward 内强制 CPU | 统一 device 传递 |
| 入口混乱 | 7 个 main、6 个 model 变体 | 单一入口 |
| import 路径 | flat import 依赖 CWD | 包内相对导入 |
| 硬编码权重 | UCR_5 专用 0.2/0.8 | 参数化，默认自适应 |
| 数据路径 | 硬编码绝对路径 | 命令行参数 |
| 评估指标 | Top-k 宽容 + F1 用标签作弊 | 标准 Top-k + oracle threshold + AUROC |
| 滑窗创建 | for 循环逐窗构造 | `stride_tricks` 零拷贝 |
| 变量维度 | 全链路写死单变量 | 通道化，`n_features` 参数化 |

---

## 评估指标

| 指标 | 说明 |
|---|---|
| AUROC | 排序能力（0.5=随机，<0.5=比随机差） |
| VUS-ROC / VUS-PR | 当前未实现，不能用点级 AUROC/AP 冒充 |
| Top-1/3/5 | 最高分点是否落在异常区间 |
| F1 / P / R | oracle threshold 搜索（阈值用标签选取，**仅用于模型间对比，不作为绝对性能上报**） |

---

## 依赖

- Python 3.8+
- PyTorch 2.0+
- NumPy、SciPy、scikit-learn
