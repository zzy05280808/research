# 多桶 + 空间图实验：从零跑通教程

本文说明如何在**项目根目录**（含 `new_data/`、`multibin/`、`tise_module.py` 的目录）依次生成元数据、边表并训练 **TISE + LSTM + GAT** 多桶模型。更完整的技术清单见 [`MULTIBIN_SPATIAL_IMPLEMENTATION.md`](./MULTIBIN_SPATIAL_IMPLEMENTATION.md)。

---

## 1. 环境与依赖

- **Python**：建议 3.9+（与现有 `venv_mac` 一致即可）。
- **依赖**：`torch`、`pandas`、`numpy`、`scikit-learn`、`matplotlib`（建图脚本画图时用）。

若使用项目自带虚拟环境：

```bash
cd "/path/to/项目文件"
source venv_mac/bin/activate   # Windows 用 venv_mac\Scripts\activate
```

未装依赖时（示例）：

```bash
pip install torch pandas numpy scikit-learn matplotlib
```

---

## 2. 数据前提

- 全量历史表路径默认为：  
  `new_data/bin-sensors-ubidots-historical.csv`  
- 文件为 **分号 `;` 分隔**，且至少包含：`Time`、`Description`、`Full Level`、`Battery`；若有 `Change in Volume`、`Geolocation`、`Location Area` 会更好（与单桶 `tise_lstm.py` 特征对齐）。

---

## 3. 三步跑通（必做顺序）

**始终在项目根目录执行**（保证相对路径正确）。

### 步骤 A：生成桶元数据 `bin_meta.csv`

```bash
python build_bin_metadata.py
```

- **默认输入**：`new_data/bin-sensors-ubidots-historical.csv`  
- **默认输出**：`multibin/bin_meta.csv`  
- 内含每桶记录数、时间跨度、经纬度、`data_group`（`high` / `mid` / `low`）等。

常用可选参数：

| 参数 | 含义 |
|------|------|
| `--input` | 指定主 CSV 路径 |
| `--output` | 指定输出 `bin_meta.csv` |
| `--high-min` | `high` 阈值（默认 3000 条） |
| `--mid-min` | `mid` 下限（默认 500 条） |

### 步骤 B：生成空间边表 `edges.csv`

```bash
python build_spatial_graph.py
```

- **默认输入**：`multibin/bin_meta.csv`  
- **默认输出**：`multibin/edges.csv`  
- **默认图**：KNN（`k=5`）+ 距离上限 50 km + 边权 `exp(-d/sigma)`。

常用可选参数：

| 参数 | 含义 |
|------|------|
| `--k` | 每个节点的近邻数 |
| `--max-dist-m` | 超过该距离（米）不连边 |
| `--no-max-dist` | 取消距离上限 |
| `--sigma-m` | 权重核尺度 σ（米） |
| `--no-plot` | 不生成地图图 |
| `--plot` | 指定 PNG 路径（默认 `multibin/graph_visualization.png`） |

服务器或无显示环境若遇 matplotlib 缓存目录警告，可设置：

```bash
export MPLCONFIGDIR=/tmp/mpl-cache
```

### 步骤 C：训练与评测（模块方式运行）

```bash
PYTHONUNBUFFERED=1 python -m multibin.train
```

- **必须**使用 `python -m multibin.train`（从项目根运行），这样 `multibin` 包与根目录的 `tise_module.py` 才能被正确导入。
- `PYTHONUNBUFFERED=1` 让日志实时打印（否则可能长时间看不到输出）。

**默认行为简述**：

- Phase 1：在 `data_group == high` 的桶上训练（预训练）。
- Phase 2：在 `low` 桶上微调（可通过 `--skip-phase2` 跳过）。
- 最后在 **各桶 test 时间段** 上汇总预测，输出**按组宏平均** MAE/RMSE 等。

常用参数：

| 参数 | 默认值 | 含义 |
|------|--------|------|
| `--csv` | `new_data/bin-sensors-ubidots-historical.csv` | 主数据 |
| `--meta` | `multibin/bin_meta.csv` | 桶表 |
| `--edges` | `multibin/edges.csv` | 边表 |
| `--look-back` | 24 | 滑动窗口长度 |
| `--batch-size` | 64 | 批大小 |
| `--epochs-p1` | 80 | Phase1 最大 epoch |
| `--epochs-p2` | 40 | Phase2 最大 epoch |
| `--lr-p1` / `--lr-p2` | 5e-4 / 1e-4 | 两阶段学习率 |
| `--patience` | 15 | Early stopping |
| `--phase1-groups` | `high` | 逗号分隔，如 `high,mid` |
| `--phase2-groups` | `low` | Phase2 数据组 |
| `--no-gat` | — | 消融：不用图卷积 |
| `--no-tise` | — | 消融：不用 TISE |
| `--phase2-freeze-backbone` | — | Phase2 冻结时序骨干 |
| `--skip-phase2` | — | 只做 Phase1 + 评测 |
| `--ckpt` | `multibin/checkpoint.pt` | 检查点路径 |
| `--results` | `multibin/results_multibin.csv` | 结果前缀（会生成多个 CSV） |

**快速冒烟测试**（验证能跑通，非正式精度）：

```bash
PYTHONUNBUFFERED=1 python -m multibin.train --epochs-p1 2 --skip-phase2 --batch-size 128 --patience 2
```

---

## 4. 产出文件说明

| 路径 | 说明 |
|------|------|
| `multibin/bin_meta.csv` | 每桶统计与分层标签 |
| `multibin/edges.csv` | 有向边（`src_id`, `dst_id`, `weight`） |
| `multibin/graph_visualization.png` | 可选，地图 + 边 |
| `multibin/checkpoint.pt` | 模型与归一化等训练状态 |
| `multibin/results_multibin_per_bin.csv` | 每桶测试 MAE/RMSE |
| `multibin/results_multibin_by_group.csv` | 按 `high/mid/low` 宏平均 |
| `multibin/results_multibin_global.csv` | 按桶样本数加权的全局指标 |

---

## 5. 常见问题

1. **`No bins for scaler fit in groups {'high'}`**  
   - 确认 `bin_meta.csv` 与当前 `--csv` 是**同一套数据**切出来的；并已重新运行 `build_bin_metadata.py`。  
   - 确认 CSV 里 `Description` 与 `bin_meta` 里 `description_raw` 能对应（脚本已对字符串做 `strip`）。

2. **训练似乎卡住、终端无输出**  
   - 使用 `PYTHONUNBUFFERED=1`；首 epoch 在 CPU 上可能较慢，属正常现象。

3. **单桶脚本**  
   - `tise_lstm.py` / `tise_transformer.py` 仍在根目录，直接 `python tise_lstm.py` 即可；共享模块为 `tise_module.py`。

4. **设备**  
   - `multibin/train.py` 会自动尝试 CUDA → MPS → CPU；无需单独配置即可在 CPU 跑通。

---

## 6. 与论文计划文档的关系

- 实施总纲：[`MULTIBIN_SPATIAL_IMPLEMENTATION.md`](./MULTIBIN_SPATIAL_IMPLEMENTATION.md)  
- 论文进度与路线索引：[`PAPER_PLAN.md`](./PAPER_PLAN.md)  

---

*文档版本：与当前仓库 `build_bin_metadata.py`、`build_spatial_graph.py`、`multibin/train.py` 行为一致。*
