# IST-FusionNet 论文项目计划

> **当前主技术路线（多桶 + 长尾 + 空间图）**：见同目录 [`MULTIBIN_SPATIAL_IMPLEMENTATION.md`](./MULTIBIN_SPATIAL_IMPLEMENTATION.md)（数据 `bin_meta.csv` / `edges.csv`、`multibin/` 训练与分层评测）。

> 目标期刊: Frontiers of Computer Science (CCF-B, SCI)
> 每日可用时间: ~1小时
> 预计总周期: 14-16周

---

## 第一阶段：文献调研 (第1-3周, 共约21小时)

### 第1周：时序预测基础文献 (7小时)

**目标**: 掌握IoT时序预测领域的核心方法与最新进展

| 日 | 任务 | 具体内容 | 产出 |
|---|------|---------|------|
| Day1 | 综述检索 | 在Google Scholar搜索: "waste bin fill level prediction IoT" "smart waste management deep learning"，下载近3年(2023-2026)的10篇相关论文 | 论文PDF文件夹 |
| Day2 | 精读论文×2 | 重点读方法和实验部分，记录：用了什么模型、什么数据集、什么指标、MAE/RMSE多少 | 阅读笔记 |
| Day3 | 精读论文×2 | 同上 | 阅读笔记 |
| Day4 | 精读论文×2 | 同上 | 阅读笔记 |
| Day5 | 时序预测经典方法文献 | 检索并下载: LSTM(Hochreiter 1997), GRU, Transformer(Vaswani 2017), N-BEATS, Informer, Autoformer, PatchTST | 经典论文合集 |
| Day6 | 精读Informer + PatchTST | 这两篇是近年SOTA，理解其核心机制 | 方法对比笔记 |
| Day7 | 整理第一周笔记 | 制作对比表格: 方法/数据集/指标/优缺点 | comparison_table.xlsx |

**关键检索词**:
- Google Scholar: "waste bin fill level prediction" "IoT time series forecasting"
- "smart waste collection prediction deep learning"
- "garbage bin sensor forecasting"

**必读论文清单**:
1. Anh et al. "Forecasting waste generation using IoT sensors and ML" (2023/2024)
2. 任何关于 Ubidots/smart bin 的实证研究
3. PatchTST (Nie et al., ICLR 2023)
4. Informer (Zhou et al., AAAI 2021)
5. TimesNet (Wu et al., ICLR 2023)

### 第2周：不规则时序 + 时空学习文献 (7小时)

| 日 | 任务 | 具体内容 | 产出 |
|---|------|---------|------|
| Day1 | 不规则时序文献检索 | 搜索: "irregular time series" "asynchronous time series" "irregular sampling deep learning" | 8-10篇论文 |
| Day2 | 精读 GRU-D | Che et al. "Recurrent Neural Networks for Multivariate Time Series with Missing Data" (Scientific Reports 2018) — 不规则时序处理经典 | 笔记 |
| Day3 | 精读 mTAN / Neural ODE | Multi-Time Attention Network; Neural ODE for irregular TS | 笔记 |
| Day4 | 精读 Time2Vec | Kazemi et al. "Time2Vec: Learning a Vector Representation of Time" — 你的TISE模块的灵感来源 | 笔记 |
| Day5 | 时空图网络文献检索 | 搜索: "spatial temporal graph network" "STGCN" "urban computing GNN" | 6-8篇论文 |
| Day6 | 精读 STGCN + DCRNN | 时空图卷积网络(交通预测经典) + 扩散卷积RNN | 笔记 |
| Day7 | 精读 GAT | Graph Attention Networks (Veličković et al.) — 你的SCG模块基础 | 笔记 |

**必读论文清单**:
6. GRU-D (Che et al., Scientific Reports 2018)
7. mTAN (Shukla & Marlin, ICLR 2021)
8. Time2Vec (Kazemi et al., 2019)
9. Neural ODE (Chen et al., NeurIPS 2018)
10. STGCN (Yu et al., IJCAI 2018)
11. DCRNN (Li et al., ICLR 2018)
12. GAT (Veličković et al., ICLR 2018)

### 第3周：Meta-Learning + Related Work撰写 (7小时)

| 日 | 任务 | 具体内容 | 产出 |
|---|------|---------|------|
| Day1 | Meta-Learning文献 | 精读MAML (Finn et al., ICML 2017)，搜索 "few-shot time series" | 笔记 |
| Day2 | 补充文献 | 搜索FCS近2年发表的时序预测/IoT/智慧城市论文，了解期刊偏好风格 | 期刊风格笔记 |
| Day3 | 写Related Work 2.1 | "Time Series Forecasting for IoT Applications" 约600词 | LaTeX初稿 |
| Day4 | 写Related Work 2.2 | "Irregular Time Series Modeling" 约500词 | LaTeX初稿 |
| Day5 | 写Related Work 2.3 | "Spatial-Temporal Learning in Urban Computing" 约500词 | LaTeX初稿 |
| Day6 | 写Introduction初稿 | 背景+动机+贡献点 约800词 | LaTeX初稿 |
| Day7 | 审阅修改 | 检查引用、逻辑衔接、语言流畅度 | 修改稿 |

**文献管理建议**: 使用Zotero管理，按三个主题分文件夹

---

## 第二阶段：方法设计与实现 (第4-8周, 共约35小时)

### 第4周：数据准备 + 空间图构建 (7小时)

| 日 | 任务 | 具体内容 | 产出 |
|---|------|---------|------|
| Day1 | 统一数据预处理 | 将67个桶的数据统一格式化，提取经纬度，统计各桶数据量 | unified_dataset.py |
| Day2 | 构建空间邻接图 | 基于经纬度计算桶间距离矩阵，用KNN(K=5)或距离阈值建图 | spatial_graph.py |
| Day3 | 空间图可视化 | 在地图上画出桶的位置和连接关系 | spatial_graph.png |
| Day4 | 不规则采样分析 | 扩展现有analyze脚本，统计所有67个桶的采样间隔分布 | sampling_analysis_all.py |
| Day5 | 数据集划分策略 | 设计训练/验证/测试集划分(按时间70/15/15)，挑选数据充足的桶(>2000条) | data_split.py |
| Day6 | 选择实验桶子集 | 按区域选15-20个数据充足的桶作为主实验对象 | selected_bins.json |
| Day7 | 写Problem Formulation | 数学符号定义 + 问题形式化 | LaTeX 第3节 |

### 第5周：TISE模块实现 (7小时)

| 日 | 任务 | 具体内容 | 产出 |
|---|------|---------|------|
| Day1 | 搭建PyTorch项目骨架 | 创建models/, data/, utils/, configs/目录结构 | 项目框架 |
| Day2 | 实现TimeAwareEncoding | 周期编码 + 衰减编码，参考Time2Vec | models/tise.py |
| Day3 | 实现数据加载器 | 支持不规则采样的DataLoader，返回(features, time_deltas, targets) | data/dataset.py |
| Day4 | 单元测试TISE | 用单个桶的数据测试TISE输出维度、梯度是否正常 | tests/ |
| Day5 | 实现Temporal Encoder | LSTM/GRU + Attention，输入包含TISE编码 | models/temporal.py |
| Day6 | 串联TISE + Temporal Encoder | 端到端测试单桶预测 | 运行日志 |
| Day7 | 调参初步实验 | hidden_dim, look_back, learning_rate等超参数初探 | 实验记录 |

### 第6周：SCG模块实现 (7小时)

| 日 | 任务 | 具体内容 | 产出 |
|---|------|---------|------|
| Day1 | 安装PyG(PyTorch Geometric) | pip install torch-geometric，测试基本图操作 | 环境就绪 |
| Day2 | 实现图构建 | 从距离矩阵生成edge_index和edge_weight | models/graph_builder.py |
| Day3 | 实现GAT层 | 图注意力聚合邻居桶信息 | models/scg.py |
| Day4 | 融合时序+空间特征 | 设计concat/gate/attention三种融合策略 | models/fusion.py |
| Day5 | 串联完整模型 | TISE → Temporal → SCG → Prediction Head | models/ist_fusion_net.py |
| Day6 | 多桶联合训练测试 | 选3-5个临近桶做联合训练的冒烟测试 | 运行日志 |
| Day7 | Debug + 修复 | 解决维度不匹配、内存溢出等问题 | 稳定版代码 |

### 第7周：迁移学习模块 + 完整Pipeline (7小时)

| 日 | 任务 | 具体内容 | 产出 |
|---|------|---------|------|
| Day1 | 实现Meta-Learning训练循环 | 在数据丰富桶上pre-train，小样本桶上fine-tune | train_meta.py |
| Day2 | 实现标准训练循环 | 完整的train/eval/test pipeline | train.py |
| Day3 | 实现评估脚本 | MAE, RMSE, MAPE, R² 计算 + 可视化 | evaluate.py |
| Day4 | 实现Baseline: ARIMA | statsmodels实现，记录结果 | baselines/arima.py |
| Day5 | 实现Baseline: XGBoost | 与现有GBR类似但用XGBoost | baselines/xgboost_baseline.py |
| Day6 | 实现Baseline: Transformer | 标准Transformer encoder | baselines/transformer.py |
| Day7 | 实现Baseline: GRU-D | 不规则时序经典baseline | baselines/grud.py |

### 第8周：代码完善 + Methodology撰写 (7小时)

| 日 | 任务 | 具体内容 | 产出 |
|---|------|---------|------|
| Day1 | 代码Review + 重构 | 检查所有模型代码的正确性 | 清洁代码 |
| Day2 | 画模型架构图 | 用draw.io/PPT画IST-FusionNet整体框架图 | architecture.png |
| Day3 | 写Methodology 4.1-4.2 | Overall Architecture + TISE模块 | LaTeX |
| Day4 | 写Methodology 4.3 | Temporal Feature Extraction | LaTeX |
| Day5 | 写Methodology 4.4 | Spatial Correlation Graph Module | LaTeX |
| Day6 | 写Methodology 4.5 | Loss Function + Training Strategy | LaTeX |
| Day7 | 推导公式 + 检查 | 确保所有公式编号、符号一致 | 修改稿 |

---

## 第三阶段：实验 (第9-11周, 共约21小时)

### 第9周：主实验 (7小时)

| 日 | 任务 | 具体内容 | 产出 |
|---|------|---------|------|
| Day1 | 运行所有Baseline | ARIMA, XGBoost, GBR, LSTM, Transformer, GRU-D | baseline_results.csv |
| Day2 | 运行IST-FusionNet(无SCG) | 仅TISE + Temporal的单桶版本 | single_results.csv |
| Day3 | 运行IST-FusionNet(完整) | TISE + Temporal + SCG 多桶联合版本 | full_results.csv |
| Day4 | 多步预测实验 | 预测 1/3/6/12 步的性能对比 | multistep_results.csv |
| Day5 | 汇总结果制表 | 制作Main Result Table (所有方法×所有指标) | Table 1 |
| Day6 | 画预测可视化图 | 选3个代表性桶画 真实值 vs 预测值 曲线 | prediction_plots/ |
| Day7 | 结果分析初步 | 分析哪些场景IST-FusionNet优势明显 | 分析笔记 |

### 第10周：消融实验 + 迁移实验 (7小时)

| 日 | 任务 | 具体内容 | 产出 |
|---|------|---------|------|
| Day1 | 消融1: 去掉TISE | 用标准positional encoding替代TISE | ablation_no_tise.csv |
| Day2 | 消融2: 去掉SCG | 单桶独立预测，不用空间图 | ablation_no_scg.csv |
| Day3 | 消融3: 去掉衰减编码 | 仅保留周期编码 | ablation_no_decay.csv |
| Day4 | 迁移学习实验 | 在数据<500条的桶上对比: 从头训练 vs Meta-Learn迁移 | transfer_results.csv |
| Day5 | 汇总消融结果 | 制作Ablation Table | Table 2, Table 3 |
| Day6 | 图构建策略对比 | KNN(K=3,5,10) vs 距离阈值(500m,1km) vs 自适应 | graph_ablation.csv |
| Day7 | 超参数敏感性分析 | look_back, hidden_dim, GAT heads的影响 | sensitivity.png |

### 第11周：补充实验 + Case Study (7小时)

| 日 | 任务 | 具体内容 | 产出 |
|---|------|---------|------|
| Day1 | 不同采样间隔下的鲁棒性 | 人工抽稀数据(模拟更稀疏采样)测试鲁棒性 | robustness.csv |
| Day2 | 计算效率对比 | 各方法训练时间 + 推理时间 + 参数量 | efficiency_table |
| Day3 | Case Study: 节假日场景 | 展示旅游旺季/淡季的预测效果差异 | case_study.png |
| Day4 | Case Study: 异常检测 | 展示清空事件前后的预测表现 | case_study_2.png |
| Day5 | UI部署截图 | 更新Streamlit UI，截图展示实际应用效果 | deployment.png |
| Day6 | 统计显著性检验 | 对关键对比做paired t-test或Wilcoxon检验 | significance.csv |
| Day7 | 整理所有实验结果 | 检查数据一致性，确保结果可复现 | 最终results/ |

---

## 第四阶段：论文撰写与投稿 (第12-16周, 共约28小时)

### 第12周：实验部分撰写 (7小时)

| 日 | 任务 | 具体内容 | 产出 |
|---|------|---------|------|
| Day1 | 写5.1 Dataset | 数据集描述、统计信息、预处理流程 | LaTeX |
| Day2 | 写5.2 Baselines + 5.3 Metrics | 实验设置、超参数、评估指标 | LaTeX |
| Day3 | 写5.4 Main Results | 主结果分析（配Table 1） | LaTeX |
| Day4 | 写5.5 Ablation Study | 消融实验分析（配Table 2, 3） | LaTeX |
| Day5 | 写5.6 Case Study | 案例分析 + 部署展示 | LaTeX |
| Day6 | 排版图表 | 调整所有Figure和Table的格式、字体、分辨率 | 高质量图表 |
| Day7 | 审阅实验部分 | 检查数据是否与代码输出一致 | 校对稿 |

### 第13周：Introduction/Conclusion + 全文整合 (7小时)

| 日 | 任务 | 具体内容 | 产出 |
|---|------|---------|------|
| Day1 | 重写Introduction | 根据实验结果调整motivation和contribution描述 | LaTeX |
| Day2 | 写Abstract | 250词以内，结构: 背景→问题→方法→结果→结论 | LaTeX |
| Day3 | 写Conclusion | 总结 + Future Work | LaTeX |
| Day4 | 全文通读第1遍 | 检查逻辑链: Intro→Related→Method→Exp是否自洽 | 批注 |
| Day5 | 修改逻辑问题 | 修补论证漏洞、补充过渡句 | 修改稿 |
| Day6 | 格式检查 | 按FCS模板调整: 字体、页边距、引用格式(GB/T或IEEE) | 格式稿 |
| Day7 | References整理 | 用Zotero导出BibTeX，检查引用完整性 | references.bib |

### 第14周：语言润色 (7小时)

| 日 | 任务 | 具体内容 | 产出 |
|---|------|---------|------|
| Day1 | 润色Section 1-2 | 修改语法、用词精确性、句式多样性 | 润色稿 |
| Day2 | 润色Section 3-4 | 重点检查技术描述是否清晰准确 | 润色稿 |
| Day3 | 润色Section 5-6 | 重点检查实验分析的表述 | 润色稿 |
| Day4 | 润色Abstract + Title | 反复打磨，确保简洁有力 | 润色稿 |
| Day5 | 全文通读第2遍 | 以审稿人视角阅读，找出薄弱环节 | 批注 |
| Day6 | 最后修改 | 修补发现的问题 | 终稿 |
| Day7 | Checklist检查 | 页数、图表编号、引用格式、公式编号 | 检查表 |

### 第15周：预投稿准备 (5小时)

| 日 | 任务 | 具体内容 | 产出 |
|---|------|---------|------|
| Day1 | 准备Cover Letter | 致编辑信: 论文摘要、创新点、适合FCS的原因 | cover_letter.pdf |
| Day2 | 准备Highlights | 3-5条研究亮点(FCS可能要求) | highlights.txt |
| Day3 | 代码整理开源 | 清理代码+README，上传GitHub | GitHub repo |
| Day4 | 最终PDF检查 | 编译最终版，检查图片清晰度、超链接 | final.pdf |
| Day5 | 提交 | 在FCS官网(Springer)提交 | 投稿确认 |

---

## 关键里程碑

| 周次 | 里程碑 | 检查标准 |
|------|--------|---------|
| 第3周末 | 文献调研完成 | Related Work + Introduction初稿完成 |
| 第6周末 | 核心模型实现 | IST-FusionNet可以跑通单次训练 |
| 第8周末 | 全部代码完成 | 所有模型+Baseline可运行 |
| 第11周末 | 全部实验完成 | 所有Table和Figure数据就绪 |
| 第14周末 | 论文定稿 | 全文完成润色 |
| 第15周末 | 投稿完成 | 系统确认提交 |

---

## 文献检索快速入口

### 搜索引擎
- Google Scholar: https://scholar.google.com
- Semantic Scholar: https://www.semanticscholar.org
- DBLP (计算机): https://dblp.org
- Connected Papers (找相关论文): https://www.connectedpapers.com

### 检索关键词组合

**主题1: 垃圾桶预测**
- "waste bin fill level prediction"
- "smart waste management IoT prediction"
- "garbage bin sensor forecasting machine learning"
- "waste collection optimization prediction"

**主题2: 不规则时序**
- "irregular time series forecasting"
- "asynchronous temporal data"
- "irregularly sampled time series neural network"
- "time-aware representation learning"

**主题3: 时空预测**
- "spatial temporal graph neural network forecasting"
- "urban IoT spatial correlation prediction"
- "multi-sensor spatial temporal learning"

**主题4: 少样本迁移**
- "few-shot time series forecasting"
- "meta-learning temporal prediction"
- "transfer learning IoT sensor"

### FCS期刊近期论文参考
- 在Springer官网搜索FCS最近2年(2024-2026)发表的时序/IoT/深度学习论文
- 注意FCS的引用格式和模板要求: https://www.springer.com/journal/11704

---

## 风险与备选方案

| 风险 | 应对方案 |
|------|---------|
| 创新点1(TISE)效果不明显 | 加强时间衰减函数设计，或改用Continuous-time attention |
| 空间图效果不明显 | 尝试自适应图学习(而非固定距离图) |
| 67个桶数据不够构建有效图 | 聚焦Batemans Bay Central区域(约20个桶，数据最密集) |
| 某个Baseline跑不通 | 至少保证6个Baseline，可放弃1-2个 |
| 整体效果提升不大 | 强调在不规则采样场景下的鲁棒性优势(而非绝对精度) |
| 时间不够 | 优先保证: TISE创新点 > 主实验 > 消融实验 > 迁移学习 |

---

## 每日执行建议

1. **开始前5分钟**: 回顾昨天进度，明确今天具体任务
2. **核心45分钟**: 专注执行当天任务
3. **最后10分钟**: 记录进度、遇到的问题、明天的注意事项
4. **记录工具**: 建议用Notion或简单的markdown文件记录每日进度
