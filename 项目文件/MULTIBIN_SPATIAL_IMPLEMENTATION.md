# 多桶 + 不均衡 + 空间先验 — 实施总纲

> 基于 Eurobodalla IoT 垃圾桶数据（67 桶、~24 万条记录）与既有 TISE 工作，将论文从技术路线对齐为：**跨桶联合建模、数据长尾、地理图先验**。  
> 本文档列出**需要做的全部改动**（数据、图、模型、训练、评测、论文、基线），便于逐项勾选。

---

## 1. 目标与成功标准

### 1.1 研究目标

- **多桶**：利用全部（或选定子集）`Description` 桶，共享时序骨干 + 空间消息传递。
- **不均衡**：显式处理「富桶 vs 贫桶」；主结果需包含 **分层指标** 与 **预训练 + 微调** 对比。
- **空间先验**：由经纬度构建图 \(G=(V,E)\)，GAT/GCN/SAGE 等聚合邻居表征。

### 1.2 审稿人层面的「完成定义」

- [ ] 提供 **bin 级元数据表**（记录数、CV、区域、经纬度、分层标签）。
- [ ] 提供 **边表** 与 **至少一种** 建图策略的敏感性说明（\(K\) 或阈值）。
- [ ] **时间切分** 无泄漏；**贫桶** 有单独实验（微调 vs 从头训）。
- [ ] **消融**：无图 / 无 TISE / 无预训练 等。
- [ ] 论文中 **不单报一个全局 MAE**；必须 **按 `high/mid/low` 分组** 报告。

---

## 2. 数据层改动

### 2.1 统一数据源

| 改动项 | 说明 | 产出文件（建议） |
|--------|------|------------------|
| 以全量 CSV 为唯一入口 | `new_data/bin-sensors-ubidots-historical.csv`（分号分隔），与 `split_by_description` 逻辑一致 | 脚本内可读配置 |
| 时间统一 UTC | 与现有 `preprocess_single_bin.py` 一致 | — |
| 字段保留 | `Time`, `Description`, `Full Level`, `Battery`, `Geolocation`, `Change in Volume`, `Location Area`, `Distance`（按需） | `DATA_COLUMNS.md` 可选 |
| 清洗规则文档化 | `Full Level` clip 到 `[0, 950]` 或剔除负值；缺失地理信息桶的处理策略（剔除 / 仅时序） | 写入论文 §Dataset |

### 2.2 每桶派生特征（与现有单桶脚本对齐，便于对比）

在每个桶内按时间排序后计算：

- `fillrate = clip(Full Level, 0, 950) / 950`
- `time_diff`（秒）= `Time.diff()`
- `prev_fillrate`, `prev_battery`（及现有 `Hour`, `DayOfWeek` 等）

**改动**：从「单文件 `AckWBB1_Pos_2_processed.csv`」扩展为 **批量处理 67 桶** 或 **训练时按 Description 动态切片**。

### 2.3 桶级元数据表 `bin_meta.csv`（必做）

对每个 `Description` 写一行，建议字段：

| 字段 | 含义 |
|------|------|
| `bin_id` | 整数 ID 或规范化字符串 |
| `description_raw` | 原始名称 |
| `n_records` | 记录数 |
| `time_start`, `time_end` | 首尾时间 |
| `duration_days` | 跨度（天） |
| `lat`, `lon` | 从 `Geolocation` 解析；缺失则 NaN |
| `location_area` | `Location Area` |
| `cv_interval` | 采样间隔变异系数 std/mean |
| `pct_interval_gt_1h` | 间隔 >1h 占比（可选） |
| `data_group` | `high` / `mid` / `low`（阈值见下） |

**分层阈值（可写入附录并做敏感性）**：

- `high`: `n_records >= 3000`（可调 2000–5000）
- `mid`: `500 <= n_records < 3000`
- `low`: `n_records < 500`

**实现**：新建脚本 `build_bin_metadata.py`（或并入 `data_deep_analysis.py` 输出）。

### 2.4 边表 `edges.csv`（必做）

| 字段 | 含义 |
|------|------|
| `src_id`, `dst_id` | `bin_id` |
| `weight` | 可选，如 \(\exp(-d/\sigma)\) |

**建图策略（至少实现一种，论文主文固定一种）**：

1. **KNN**：每个节点连最近 \(K\) 个邻居（\(K \in \{3,5\}\)）。
2. **距离阈值**：\(d_{ij} < d_0\)（如 500 m / 1 km）。
3. **混合**：KNN + 删除 \(d_{ij} > D_{\max}\) 的边。

**可选**：同 `location_area` 加边或增大权重（消融对照）。

**实现**：新建 `build_spatial_graph.py`（输入 `bin_meta.csv`，输出 `edges.csv` + 可选 `graph_visualization.png`）。

---

## 3. 模型与代码结构改动

### 3.1 推荐目录结构（新建或整理）

```
项目文件/
├── multibin/
│   ├── __init__.py
│   ├── bin_metadata.py      # 读/写 bin_meta, 分层
│   ├── graph.py           # Haversine, KNN/阈值, edge_index, edge_weight
│   ├── dataset.py         # 多桶滑动窗口 Dataset / DataLoader
│   ├── model_tise_gat.py  # TISE + RNN/LSTM + GAT（或独立 tise 模块 import）
│   ├── train.py           # Phase1 / Phase2, early stopping
│   └── evaluate.py        # 分层指标、宏平均
├── build_bin_metadata.py
├── build_spatial_graph.py
└── MULTIBIN_SPATIAL_IMPLEMENTATION.md  # 本文档
```

### 3.2 模型拼装（最小可发表版）

1. **共享模块**：`TISE` + `DecayGating`（可从 `tise_lstm.py` 抽取为 `tise_module.py` 避免重复）。
2. **时序骨干**：`LSTM` 或 `GRU`（小数据优先 LSTM）。
3. **空间层**：1–2 层 **GAT** 或 **GraphSAGE**（`torch_geometric` 或自写 message passing）。
4. **前向逻辑（路线 B，不规则窗口）**：
   - 每个样本：`(bin_id, window_features[L,F], window_delta_t[L])`。
   - 得到该桶窗口表征 `h_i` 后，与 **全图节点当前隐状态** 做一层图卷积（或对 batch 内子图聚合）。
   - **实现细节二选一（需在文档/代码注释固定）**：
     - **整图模式**：每步对 67 个节点各有一个 hidden，前向成本高但图小可行；
     - **样本模式**：仅对 batch 中出现的桶 + 其一跳邻居做子图（需 `NeighborLoader` 或手动子图）。

### 3.3 与现有文件的衔接改动

| 现有文件 | 改动 |
|----------|------|
| `tise_lstm.py` | 将 `TISE`, `DecayGating` 抽到 `tise_module.py`；`tise_lstm.py` 改为 import（保持单桶脚本可复现旧实验） |
| `tise_transformer.py` | 同上 import；多桶阶段可暂不强制统一 Transformer |
| `data_deep_analysis.py` | 增加导出 `bin_meta.csv` / 与 `build_bin_metadata.py` 合并，避免重复逻辑 |
| `split_by_description.py` | 保留；多桶训练可直接读大 CSV 或 split 目录，二选一写清 |
| `PAPER_PLAN.md` | 增加指向本文档的一节「当前主技术路线」 |

---

## 4. 训练策略改动

### 4.1 数据划分（每个桶内部）

- **时间顺序**：`train / val / test` = 70% / 15% / 15%（或 80/10/10），**按时间切**，禁止随机打乱时间点。
- **全局测试桶**（可选更难）：留出一部分 **整桶** 仅出现在 test（真正 cold bin），需足够富桶才可行。

### 4.2 两阶段训练（主实验）

| 阶段 | 数据 | 目的 |
|------|------|------|
| **Phase 1** | `data_group == high`（及可选 `mid`） | 学习通用时序 + 图表示 |
| **Phase 2** | `data_group == low` | 微调：小 LR 或冻结 backbone 只训头 + 最后一层 GNN |

**检查项**：

- [ ] Phase 2 不使用 test 时间段做 early stopping 调参。
- [ ] 记录两阶段各自 best checkpoint。

### 4.3 冷启动模拟（强烈建议）

- 从 `high` 桶随机抽若干桶，**仅用前 M 条记录**（M ∈ {50, 100, 200}）微调，余下做 test。
- 曲线：**误差 vs M**；对比 **有图 vs 无图**。

### 4.4 Batch 与采样

- [ ] **按桶分层采样**：避免一个 batch 全来自同一巨桶。
- [ ] 或使用 **WeightedRandomSampler** 使 `low` 桶窗口以一定概率出现（防止被淹没）。

---

## 5. 评测与基线改动

### 5.1 指标

- **全局**：加权 MAE/RMSE（按样本数）+ **宏平均**（每桶算再平均）。
- **分层**：`high` / `mid` / `low` 三组分别宏平均 MAE、RMSE（主表）。
- **可选**：`R²`、MAPE（注意接近 0 的 fillrate 时 MAPE 不稳定）。

### 5.2 必做基线

| 基线 | 说明 |
|------|------|
| Naive persistence | 每桶 test 上 `pred = prev_fillrate` |
| 单桶 LSTM / GBR | 每桶独立模型（或共享权重无图） |
| 多桶共享、**无图** | 与全文方法参数量尽量可比 |
| 多桶 + 图、**无 TISE** | `Δt` 仅作标量特征或不用 TISE |
| 全文方法 | TISE + LSTM + GAT + Phase1/2 |

### 5.3 消融实验表（论文 Table）

- 无 TISE  
- 无图  
- 无 Phase1（low 桶从头训）  
- 不同 \(K\) 或 \(d_0\)（附录）

### 5.4 可视化

- [ ] 地图：节点 + 边（与 `data_analysis_overview` 风格一致）。
- [ ] 选 **一对最近邻桶**（如 <20 m）的预测曲线对比「有图 / 无图」。

---

## 6. 论文结构改动（与实施对应）

| 章节 | 内容 |
|------|------|
| Introduction | 市政 IoT 多桶、上报不规则、长尾数据、需空间借用信息 |
| Related Work | 智慧环卫预测 + 图神经网络 + 不规则时序（GRU-D / Time2Vec / mTAN） |
| Problem | 多节点不规则序列 + 图 \(G\)；符号定义 |
| Method | TISE + 共享 LSTM + GAT；两阶段训练；图构建 |
| Dataset | 全表统计（67 桶、CV、分层、清空事件可选）；伦理与来源 |
| Experiments | 主表（分层）+ 冷启动 + 消融 + 建图敏感性 |
| Conclusion | 局限：区域外推、图人工性、更优路由联合可 future work |

---

## 7. 依赖与环境

- [ ] `torch`（已有 `venv_mac`）
- [ ] **PyTorch Geometric**：`pip install torch-geometric`（版本与 `torch` 对齐）  
  若安装困难，可 **手写一层 GAT**（67 节点全图矩阵乘亦可）。
- [ ] `pandas`, `numpy`, `scikit-learn`, `matplotlib`（已有）

---

## 8. 任务可选升级（与多桶正交，可第二阶段再做）

以下**不阻塞**多桶+图的第一版，但可显著提升故事：

- [ ] **多步预测**（6h/12h/24h 视界）：弱化 naive baseline。
- [ ] **清空/骤降事件分类**：与运营更贴近。
- [ ] **人造丢点鲁棒性**：验证 TISE 在稀疏观测下的优势。

---

## 9. 主检查清单（复制到 Issue / 进度表）

### 数据与图

- [ ] `bin_meta.csv` 生成并人工抽查 3 个桶  
- [ ] `edges.csv` 生成；检查孤立节点数量  
- [ ] 地图可视化导出  

### 代码

- [ ] 抽取 `tise_module.py`，单桶脚本仍可通过  
- [ ] `multibin/dataset.py` 多桶窗口 + `bin_id`  
- [ ] `multibin/model_tise_gat.py` 前向可跑通一个小 batch  
- [ ] `multibin/train.py` Phase1 + Phase2  
- [ ] `multibin/evaluate.py` 分层宏平均  

### 实验

- [ ] 主表：分层 MAE/RMSE  
- [ ] 冷启动曲线（至少 2 个 M）  
- [ ] 消融 3 项以上  
- [ ] 保存 `results_multibin.csv` 与最佳 `checkpoint.pt`  

### 论文素材

- [ ] Dataset 统计表（来自 `bin_meta`）  
- [ ] 图 1 地图；图 2 冷启动；表 1 主结果；表 2 消融  

---

## 10. 风险与对策

| 风险 | 对策 |
|------|------|
| 图过密 / 过稀 | 从 K=3 试起；报告 \(K\) 敏感性 |
| 全图训练慢 | 67 节点可接受；否则用子图 batch |
| 贫桶仍过拟合 | 强正则、少 epoch、只训头 |
| 提升不明显 | 强调 **low 组 + 冷启动**；不单报全局 |

---

## 11. 文档与仓库维护

- [ ] 在 `README` 或 `PAPER_PLAN.md` 顶部链接本文档  
- [ ] 记录随机种子、`bin_meta` 阈值、建图超参（便于 reproducibility）  

---

**文档版本**：与当前仓库分析结论一致（`data_deep_analysis.py`、`all_bins_statistics.csv` 等）。后续若改分层阈值或建图策略，请同步更新 §2.3、§2.4 与 §9。
