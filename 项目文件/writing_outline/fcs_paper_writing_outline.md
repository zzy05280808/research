# FCS 投稿论文写作提纲

## 论文主线

本文建议始终围绕以下四个核心问题展开：

- `multi-bin`
- `irregular sampling`
- `long-tail imbalance`
- `spatial prior`

一句话概括全文逻辑：

`We study multi-bin fill-level forecasting under irregular sampling and long-tail data imbalance, and address it with time-aware encoding, shared temporal modeling, spatial graph priors, and stratified evaluation.`

---

## 题目方向

可优先考虑以下两个题目方向：

1. `Time-Aware Irregular Encoding and Spatial Graph Priors for Multi-Bin Fill-Level Forecasting in Smart Waste IoT`
2. `Multi-Bin Fill-Level Forecasting for Smart Waste IoT with Irregular Sampling and Long-Tail Data Distribution`

---

## 1 Introduction

### 本节目标

把审稿人带入问题场景，说明任务的重要性、技术难点、现有方法的不足，以及本文的主要贡献。

### 建议内容

1. 介绍智慧垃圾管理和智能垃圾桶预测的应用背景。
2. 指出真实部署中的三个难点：
   - 采样时间不规则
   - 不同桶的数据量差异显著
   - 桶之间存在潜在空间相关性
3. 说明现有工作的问题：
   - 单桶预测较多
   - 常假设规则采样
   - 很少关注 low-resource bins
   - 常只报告整体指标
4. 简述本文方法：
   - TISE
   - decay gating
   - shared LSTM
   - geographic GAT
   - two-stage training
5. 给出 3 到 4 条贡献点。

### 本节要回答的问题

- 为什么垃圾桶填充率预测值得研究？
- 为什么不能直接套普通时间序列预测方法？
- 你的方法新在哪里？

### 建议引用

- smart waste management 综述
- smart bin forecasting 论文
- irregular time series 代表作
- graph learning / urban sensing 代表作

---

## 2 Related Work

### 本节目标

不是简单堆砌论文，而是有组织地铺垫出你的问题定义和方法设计。

### 建议结构

#### 2.1 Smart waste management and bin fill-level forecasting

建议写：

- 智慧垃圾管理系统综述
- 智能垃圾桶监测、预测、调度相关工作
- 垃圾桶 fill-level forecasting 直接相关研究

本小节结尾应落到：

`已有工作更多关注系统部署、状态监测或路线优化，针对多桶异步预测与长尾问题的系统建模仍较少。`

#### 2.2 Learning from irregularly sampled time series

建议写：

- GRU-D
- Time2Vec
- mTAN
- Latent ODE
- Neural CDE

本小节结尾应落到：

`时间间隔不能仅作为普通辅助特征，需要专门建模其衰减效应和时间模式。`

#### 2.3 Spatial-temporal graph learning in urban sensing

建议写：

- GAT
- DCRNN
- STGCN
- urban computing 中的 STGNN

本小节结尾应落到：

`图模型适合建模城市节点间关系，但现有多数工作默认节点观测同步，与本文垃圾桶场景存在差异。`

#### 2.4 General forecasting models and positioning of this work

建议写：

- Informer
- Autoformer
- PatchTST
- TimesNet

本小节结尾应落到：

`这些通用 forecasting 模型在标准 benchmark 上强，但并未直接解决 irregular sampling、long-tail bins 与 spatial prior 的组合问题。`

### 本节要回答的问题

- 你的方法分别借鉴了哪些研究方向？
- 为什么现有任一方向单独都不足以解决你的问题？

---

## 3 Problem Formulation and Dataset

### 本节目标

把任务定义、数据来源、长尾结构、空间图构建和评估协议讲清楚，为实验设计打下基础。

### 建议结构

#### 3.1 Problem definition

建议定义：

- 桶集合 `B`
- 每个桶的时间序列
- 输入窗口长度 `L`
- 目标 `y_{b,t}` 为 fill rate
- 时间间隔 `Δt`
- 图结构 `G=(V,E)`

#### 3.2 Data source and preprocessing

建议写：

- 数据来源：Eurobodalla Ubidots historical
- 原始字段说明
- `Full Level -> fillrate`
- 时间排序
- 缺失值与异常值处理
- 输入特征构造：
  - `prev_fillrate`
  - `prev_battery`
  - `Hour`
  - `DayOfWeek`
  - `Change in Volume`

#### 3.3 Long-tail bin distribution

这一节是整篇文章的关键部分之一。

建议写：

- 各桶记录数差异很大，构成长尾分布
- `high / mid / low` 的划分规则
- 各组桶数和记录规模范围
- 为什么 low-resource bins 更难预测

#### 3.4 Spatial graph construction

建议写：

- 经纬度解析
- Haversine distance
- KNN 或距离阈值建图
- 边权重定义
- 缺失地理信息节点的处理方式

#### 3.5 Evaluation protocol

建议写：

- 时间顺序切分
- `train/val/test`
- 无时间泄漏
- 评估指标：MAE, RMSE
- per-bin metrics
- macro average
- `high / mid / low` 分层评测
- weighted metrics 作为补充

### 本节要回答的问题

- 任务在数学上如何定义？
- 为什么说数据呈 long-tail distribution？
- 为什么你的评估方式更合理？

### 建议图表

- 表 1：数据集统计表
- 图 1：按记录数降序排列的柱状图，证明长尾分布
- 图 2：垃圾桶空间分布与图连接关系

---

## 4 Methodology

### 本节目标

把模型设计拆开写清楚，让每个模块解决的问题都显式可见。

### 建议结构

#### 4.1 Framework overview

建议先总体介绍：

- 输入窗口特征
- 时间间隔 `Δt`
- TISE
- decay gating
- shared LSTM
- geographic GAT
- prediction head

#### 4.2 Time-aware irregular sampling encoding

重点讲 TISE 的三部分：

- periodic encoding
- decay encoding
- linear encoding

需要强调：

- `Δt` 不是普通特征
- 需要同时建模周期性与衰减性

#### 4.3 Decay-gated feature modulation

建议单独成节，重点写：

- 如何从 decay 生成 gate
- 如何调制输入特征
- 物理意义：间隔越长，旧观测越不可靠

#### 4.4 Shared temporal backbone

建议写：

- LSTM 如何编码桶内时间动态
- 为什么选择共享参数
- 为什么 shared backbone 有助于 data-poor bins

#### 4.5 Geographic graph attention module

建议写：

- 节点表示的形成
- GAT 如何做邻居信息聚合
- 为什么地理相近桶可能共享 usage pattern

#### 4.6 Two-stage training strategy

建议写：

- Phase 1: 在 high-resource bins 上预训练
- Phase 2: 在 low-resource bins 上微调
- 为什么它适合 long-tail 场景

### 本节要回答的问题

- 每个模块分别解决什么问题？
- 为什么你的组合设计适合真实 smart waste IoT 数据？
- 为什么 two-stage training 对 long-tail bins 有意义？

### 建议图表

- 图 3：整体框架图
- 图 4：TISE 模块结构图
- 可选：two-stage training 的训练流程示意图

---

## 5 Experiments

### 本节目标

证明模型有效，并进一步说明它在哪些维度有效、哪些模块起关键作用、对 low-resource bins 是否真的有帮助。

### 建议结构

#### 5.1 Experimental settings

建议写：

- 实验环境
- look-back
- batch size
- optimizer
- learning rate
- early stopping
- device
- random seed

#### 5.2 Baselines

建议包括：

- Naive persistence
- 单桶 GBR
- 单桶 LSTM
- 多桶共享但无图
- 多桶但无 TISE
- 完整模型

#### 5.3 Main results

主结果必须按 `high / mid / low` 分组报告。

建议分析：

- overall 表现
- 各组表现差异
- 哪一组受益最大

#### 5.4 Ablation study

建议至少做：

- without TISE
- without GAT
- without Phase 1 pretraining
- 可选：不同 graph construction 设置

#### 5.5 Analysis on low-resource bins

建议单独成节，分析：

- low bins 为什么更难
- two-stage 是否有效
- graph prior 是否帮助 sparse bins

#### 5.6 Case study and visualization

建议写：

- 代表性桶预测曲线
- 邻近桶案例
- 长尾分布图
- 空间图可视化

### 本节要回答的问题

- 你的模型是否优于 baseline？
- 哪个模块最关键？
- 是否真的改善了 low-resource bins？
- 在哪些场景下效果更明显？

### 建议图表

- 表 2：主结果表
- 表 3：消融实验表
- 图 5：典型桶预测曲线
- 图 6：空间邻接案例对比图
- 图 7：low-resource bins 专项分析图

---

## 6 Conclusion

### 本节目标

简洁总结全文，给出可信的局限和未来工作方向。

### 建议内容

1. 重申任务：
   - multi-bin
   - irregular sampling
   - long-tail imbalance
2. 总结方法：
   - TISE
   - shared LSTM
   - geographic GAT
   - two-stage training
3. 总结实验发现：
   - stratified evaluation 的必要性
   - 对 low-resource bins 的改善
4. 诚实写局限：
   - 图来自地理距离而非真实路线
   - 低资源桶仍有较大方差
   - 多步预测和运营联动仍待扩展
5. Future work：
   - multi-horizon forecasting
   - emptying event prediction
   - route optimization coupling

---

## 建议图表清单

- 图 1：每个桶记录数降序柱状图
- 图 2：垃圾桶空间分布与邻接图
- 图 3：整体模型框架图
- 图 4：TISE 模块图
- 图 5：代表性桶预测曲线
- 图 6：有图/无图的邻近桶案例

- 表 1：数据集统计与分层情况
- 表 2：主实验结果
- 表 3：消融实验
- 表 4：low-resource bins 分析

---

## 建议写作顺序

为了提高推进效率，建议按以下顺序写：

1. 第 3 节 Problem Formulation and Dataset
2. 第 4 节 Methodology
3. 第 5 节 Experiments
4. 第 2 节 Related Work
5. 第 1 节 Introduction
6. 第 6 节 Conclusion
7. 最后写 Abstract

原因是：

- 你现在最确定的是数据、方法和实验
- 先把“硬内容”写实，前后文更容易统一

---

## 写作提醒

- 不要把文章写成“单桶系统部署论文”。
- 不要退回到“GBR 单桶预测”的旧叙事。
- 主线必须始终是：

`multi-bin + irregular sampling + long-tail imbalance + spatial prior`

- 主结果不要只报一个 overall MAE。
- 必须强调：
  - stratified evaluation
  - low-resource bins
  - two-stage training
  - graph-based information sharing

