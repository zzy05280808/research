# TISE: Time-aware Irregular Sampling Encoding — 详细设计文档

## 1. 核心问题：为什么需要 TISE？

你的垃圾桶传感器数据存在一个被现有模型忽略的关键特性——**采样间隔高度不规则**。

从你的 `analyze_sampling_frequency.py` 分析结果可以看到:
- 采样间隔从几分钟到数十分钟甚至更长不等
- 不同时段（白天/夜晚）采样密度差异大
- 不同桶之间采样频率也不同

**现有模型的处理方式及其问题**:

| 模型 | 处理方式 | 问题 |
|------|---------|------|
| 你的GBR | `time_diff` 作为普通特征输入 | 模型无法区分"5分钟前的观测"和"5小时前的观测"对预测的可信度差异 |
| 你的LSTM | 将 `time_diff` 与其他特征一起放入滑动窗口 | LSTM隐状态对所有时间步等权处理，时间间隔信息被稀释 |
| 标准Transformer | 使用固定的positional encoding | positional encoding假设等间隔序列，无法编码真实时间间隔 |

**TISE要解决的两个问题**:
1. 如何让模型"知道"两次观测之间隔了多久，并据此调整对历史信息的信任程度？
2. 如何捕获时间间隔中隐含的周期性模式（如每天的高峰期规律）？

---

## 2. 从 Time2Vec 出发：理解基础

### 2.1 Time2Vec 的原始公式

**论文**: Kazemi et al., "Time2Vec: Learning a Vector Representation of Time", arXiv:1907.05321, 2019

Time2Vec 将标量时间 τ 映射为 (k+1) 维向量:

```
t2v(τ)[i] = ω_i · τ + φ_i,              if i = 0     (线性分量)
t2v(τ)[i] = sin(ω_i · τ + φ_i),         if 1 ≤ i ≤ k (周期分量)
```

其中:
- ω_i: 可学习的频率参数
- φ_i: 可学习的相位偏移参数
- i=0 的线性项捕获**非周期趋势** (如"总体上填充率随时间增加")
- i≥1 的正弦项捕获**周期模式** (如"每7天一个周期")

**Time2Vec 的局限性**:
- 它编码的是**绝对时间点** τ（如"2025年8月16日5点"）
- 它**无法编码观测之间的间隔** Δt（如"距上次观测过了30分钟"）
- 它**没有不确定性衰减**的概念（不管间隔多久，编码权重都一样）

### 2.2 GRU-D 的衰减思想

**论文**: Che et al., "Recurrent Neural Networks for Multivariate Time Series with Missing Values", Scientific Reports, 2018 (引用 1700+)

GRU-D 的核心洞察: 当时间间隔 Δt 增大时，历史观测值的可信度应该**指数衰减**。

GRU-D 定义了两个衰减机制:

```
γ_x = exp(-max(0, W_γ · δ + b_γ))      # 输入衰减率
γ_h = exp(-max(0, W_γ · δ + b_γ))      # 隐状态衰减率

x̂(t) = γ_x ⊙ x(t_last) + (1 - γ_x) ⊙ x̃   # 衰减后的输入
ĥ(t) = γ_h ⊙ h(t_last)                       # 衰减后的隐状态
```

其中:
- δ 是距上次观测的时间间隔
- x̃ 是经验均值（衰减到均值回归）
- γ 接近 1 表示间隔短、信息新鲜；γ 接近 0 表示间隔长、信息不可靠

**GRU-D的局限性**:
- 衰减是**单调的**，无法捕获时间间隔中的周期性模式
- 仅作为RNN的输入修正，不是通用的时间编码

---

## 3. TISE 的完整设计

### 3.1 设计思想

TISE = Time2Vec的周期编码 + GRU-D的衰减机制 + 门控融合

**关键区别**: Time2Vec 编码**绝对时间** τ, 而 TISE 编码**时间间隔** Δt = t_i - t_{i-1}

这个区别至关重要——在不规则采样的IoT场景中，"距上次观测过了多久" 比 "现在是几点" 提供更多信息。

### 3.2 数学公式

给定时间序列中第 i 个观测, 定义时间间隔 Δt_i = t_i - t_{i-1}

TISE 编码 e_i ∈ ℝ^d 由三个分量组成:

#### 分量 A: 周期编码 (Periodic Encoding)

```
e_i^per[j] = sin(ω_j · Δt_i + φ_j),   j = 1, ..., d_p
```

- 继承 Time2Vec 的思想, 但作用于**时间间隔** Δt 而非绝对时间
- 捕获间隔的周期性规律, 例如:
  - ω_j ≈ 2π/60 → 捕获"分钟级"周期 (传感器典型报告周期)
  - ω_j ≈ 2π/1440 → 捕获"天级"周期 (日间vs夜间采样密度差异)
- ω_j, φ_j 均为可学习参数

**文献支撑**: Time2Vec [Kazemi et al., 2019]; 
Transformer中的sinusoidal positional encoding [Vaswani et al., 2017]

#### 分量 B: 衰减编码 (Decay Encoding)

```
e_i^dec[j] = exp(-α_j · Δt_i),   j = 1, ..., d_d
```

其中 α_j > 0 是可学习的衰减速率 (通过 softplus 保证正值: α_j = log(1 + exp(α̃_j)))

- 直觉: Δt 越大 → 衰减越多 → 历史信息越不可靠
- 多个不同的 α_j 可以捕获**多尺度衰减**:
  - 小的 α_j (~0.001): 慢衰减, 适合长期趋势
  - 大的 α_j (~0.1): 快衰减, 适合短期变化
- 值域为 (0, 1], 天然可以作为"置信度权重"

**文献支撑**: GRU-D [Che et al., 2018]; 
Neural Hawkes Process [Mei & Eisner, NeurIPS 2017]; 
ODE-RNN [Rubanova et al., NeurIPS 2019]

#### 分量 C: 线性编码 (Linear Encoding)

```
e_i^lin = W_l · Δt_i + b_l,   W_l ∈ ℝ^{d_l}, b_l ∈ ℝ^{d_l}
```

- 捕获非周期的线性趋势
- 对应 Time2Vec 中 i=0 的项

#### 融合: 拼接 + 投影

```
e_i^raw = [e_i^per ∥ e_i^dec ∥ e_i^lin]   ∈ ℝ^{d_p + d_d + d_l}

e_i = LayerNorm(W_proj · e_i^raw + b_proj)   ∈ ℝ^d
```

通过线性投影将三个分量融合为统一的 d 维编码。

### 3.3 将 TISE 与输入特征融合 (关键创新)

这是 TISE 区别于 Time2Vec 最重要的地方。不是简单地把时间编码拼接到特征后面，而是用衰减编码来**门控调制**输入特征:

```
# Step 1: 从衰减编码生成门控向量
g_i = σ(W_g · e_i^dec + b_g)   ∈ ℝ^f     (σ = sigmoid, f = 特征维度)

# Step 2: 门控调制输入特征
x̃_i = g_i ⊙ x_i + (1 - g_i) ⊙ x̄         (⊙ = 元素乘, x̄ = 训练集特征均值)

# Step 3: 最终输入 = 调制后的特征 + 时间编码
z_i = [x̃_i ∥ e_i]   ∈ ℝ^{f + d}
```

**物理含义解读**:
- 当 Δt 很小 (刚刚观测过) → 衰减编码 ≈ 1 → 门控 g ≈ 1 → x̃ ≈ x (信任原始特征)
- 当 Δt 很大 (很久没观测) → 衰减编码 ≈ 0 → 门控 g ≈ 0 → x̃ ≈ x̄ (退化到均值)

这个机制的含义是: **如果距上次观测间隔很长, 那上次的"prev_fillrate"等特征已经过时了，不如用全局平均值更安全。**

**文献支撑**: 
这个门控机制直接受 GRU-D 启发, GRU-D 对输入做了类似的衰减:
> x̂(t) = γ_x ⊙ x(t_last) + (1 - γ_x) ⊙ x̃
> — Che et al., 2018, Eq. (5)

mTAN [Shukla & Marlin, ICLR 2021] 也采用了连续时间注意力的思想来对不同时间点的观测进行加权。

---

## 4. 与你现有代码的对应关系

以你的 GBR.py 中的特征为例:

```
features = ['prev_fillrate', 'prev_battery', 'time_diff', 'Hour', 'DayOfWeek', 'Change in Volume']
```

| 现有特征 | TISE中的角色 |
|---------|-------------|
| prev_fillrate | 输入特征 x_i 之一, 会被衰减门控调制 |
| prev_battery | 输入特征 x_i 之一, 会被衰减门控调制 |
| time_diff | **不再作为普通特征**, 而是作为 Δt 送入TISE生成编码 |
| Hour | 可保留为辅助特征, 也可被TISE的周期编码部分学习替代 |
| DayOfWeek | 可保留为辅助特征, 也可被TISE的周期编码部分学习替代 |
| Change in Volume | 输入特征 x_i 之一, 会被衰减门控调制 |

**变化总结**: time_diff 从一个"特征"升级为驱动整个TISE编码模块的核心输入, 其信息被分解为周期、衰减、线性三个独立可学习的表征通道。

---

## 5. 与现有方法的区别对比 (可直接用于论文Related Work / Method对比)

| 方法 | 时间表示 | 是否捕获周期性 | 是否建模不确定性衰减 | 是否门控调制输入 | 是否可学习 |
|------|---------|--------------|--------------------|--------------|----|
| 原始特征 (你的GBR) | time_diff 标量 | ✗ | ✗ | ✗ | ✗ |
| Positional Encoding (Transformer) | sin/cos(pos) | ✓ | ✗ | ✗ | ✗ (频率固定) |
| Time2Vec [Kazemi 2019] | sin(ωτ+φ) + 线性 | ✓ | ✗ | ✗ | ✓ |
| GRU-D [Che 2018] | exp(-αΔt) | ✗ | ✓ | ✓ (衰减到均值) | 部分 |
| Neural ODE [Rubanova 2019] | 微分方程连续演化 | 隐式 | 隐式 | ✗ | ✓ |
| Neural CDE [Kidger 2020] | 控制微分方程 | 隐式 | 隐式 | ✗ | ✓ |
| mTAN [Shukla 2021] | 连续时间注意力 | ✓ | 隐式 | 通过attention | ✓ |
| **TISE (Ours)** | **周期 + 衰减 + 线性** | **✓** | **✓ (显式)** | **✓ (门控)** | **✓** |

**TISE vs Time2Vec**: Time2Vec只做了周期+线性编码, 没有衰减机制, 也没有用编码去调制输入特征。TISE加入了衰减分量和门控融合, 使其专门适用于不规则采样场景。

**TISE vs GRU-D**: GRU-D只做了衰减, 没有捕获时间间隔的周期性模式, 且衰减率是全局共享的单一参数。TISE有多尺度衰减（多个不同 α）和周期编码, 信息更丰富。

**TISE vs Neural ODE/CDE**: ODE/CDE虽然优雅但计算成本高（需要ODE solver）, 且不可解释。TISE是闭式计算（sin + exp）, 计算效率高, 各分量有明确物理含义。

---

## 6. 完整文献支撑列表

### 直接支撑 TISE 设计的文献 (必引)

1. **Time2Vec** — 周期编码的基础
   > Kazemi, S.M., Goel, R., et al. "Time2Vec: Learning a Vector Representation of Time." arXiv:1907.05321, 2019.
   > - 提出可学习的正弦时间表示
   > - TISE 的周期编码分量直接继承此设计

2. **GRU-D** — 衰减机制 + 门控输入的基础
   > Che, Z., Purushotham, S., Cho, K., Sontag, D., Liu, Y. "Recurrent Neural Networks for Multivariate Time Series with Missing Values." Scientific Reports, 8(6085), 2018.
   > - 提出对输入和隐状态施加指数衰减
   > - TISE 的衰减编码和门控融合受此启发

3. **Neural Hawkes Process** — 连续时间衰减的理论基础
   > Mei, H., Eisner, J. "The Neural Hawkes Process: A Neurally Self-Modulating Multivariate Point Process." NeurIPS, 2017.
   > - 提出连续时间LSTM, 隐状态在事件之间指数衰减
   > - 为"指数衰减建模时间间隔"提供理论合理性

4. **mTAN** — 连续时间注意力的参考
   > Shukla, S.N., Marlin, B.M. "Multi-Time Attention Networks for Irregularly Sampled Time Series." ICLR, 2021.
   > - 学习连续时间嵌入并用注意力机制对不同时间点加权
   > - 验证了"时间感知编码"在不规则时序上的有效性

### 间接支撑文献 (可选引用)

5. **ODE-RNN** — 连续时间建模的替代方案
   > Rubanova, Y., Chen, R.T.Q., Duvenaud, D. "Latent Ordinary Differential Equations for Irregularly-Sampled Time Series." NeurIPS, 2019.
   > - 用ODE演化隐状态, 优雅但计算成本高
   > - 可在Related Work中作为对比

6. **Neural CDE** — 更先进的连续时间方法
   > Kidger, P., Morrill, J., Foster, J., Lyons, T. "Neural Controlled Differential Equations for Irregular Time Series." NeurIPS (Spotlight), 2020.
   > - 解决了Neural ODE无法融入新观测的问题
   > - 可在Related Work中作为对比

7. **Transformer Positional Encoding** — 周期编码的源头
   > Vaswani, A., et al. "Attention Is All You Need." NeurIPS, 2017.
   > - 提出固定频率的sin/cos位置编码
   > - Time2Vec和TISE都是对此的可学习推广

8. **Informer** — 长序列时序预测
   > Zhou, H., et al. "Informer: Beyond Efficient Transformer for Long Sequence Time-Series Forecasting." AAAI, 2021.
   > - 高效处理长时序的注意力机制
   > - 可作为Temporal Encoder的backbone选择

---

## 7. 论文中该怎么写 (段落模板)

### 在 Methodology 中的写法示例:

> **4.2 Time-aware Irregular Sampling Encoding (TISE)**
>
> In real-world IoT deployments, sensors report data at irregular intervals 
> due to communication constraints, energy-saving strategies, or adaptive 
> sampling policies. Standard time series models either ignore these intervals 
> entirely or treat them as ordinary input features, failing to capture the 
> fundamental insight that **observation reliability degrades with longer gaps**.
>
> Inspired by Time2Vec [Kazemi et al., 2019] and GRU-D [Che et al., 2018], 
> we propose TISE, a time encoding module that decomposes the inter-observation 
> interval Δt into three complementary representations:
>
> (1) **Periodic encoding** captures cyclical patterns inherent in sampling 
> intervals (e.g., denser sampling during peak hours):
> [插入公式 e^per]
>
> (2) **Decay encoding** models the intuition that information from the 
> previous observation becomes progressively less reliable as the time gap 
> increases, following an exponential decay [Mei & Eisner, 2017]:
> [插入公式 e^dec]
>
> (3) **Linear encoding** captures non-periodic monotonic trends:
> [插入公式 e^lin]
>
> Unlike Time2Vec, which encodes absolute timestamps, TISE operates on 
> inter-observation intervals and further uses the decay encoding to 
> **modulate input features through a gating mechanism** (Eq. X), 
> reminiscent of the input decay in GRU-D. When the time gap is small, 
> the gate value approaches 1 and the model trusts the raw sensor readings; 
> when the gap is large, the gate decays toward 0 and the model falls back 
> to population-level averages, reflecting increased uncertainty.

---

## 8. PyTorch 参考实现

以下是TISE模块的参考实现, 你可以据此在项目中编码:

```python
import torch
import torch.nn as nn
import math

class TISE(nn.Module):
    """Time-aware Irregular Sampling Encoding"""
    
    def __init__(self, d_periodic=16, d_decay=8, d_linear=8, d_model=32):
        super().__init__()
        self.d_periodic = d_periodic
        self.d_decay = d_decay
        self.d_linear = d_linear
        
        # Periodic encoding: learnable frequency and phase
        self.omega = nn.Parameter(torch.randn(d_periodic))
        self.phi = nn.Parameter(torch.randn(d_periodic))
        
        # Decay encoding: learnable decay rates (pre-softplus)
        self.alpha_raw = nn.Parameter(torch.randn(d_decay))
        
        # Linear encoding
        self.linear_w = nn.Parameter(torch.randn(d_linear))
        self.linear_b = nn.Parameter(torch.zeros(d_linear))
        
        # Projection to d_model
        self.proj = nn.Linear(d_periodic + d_decay + d_linear, d_model)
        self.layer_norm = nn.LayerNorm(d_model)
    
    def forward(self, delta_t):
        """
        Args:
            delta_t: (batch, seq_len) time intervals in seconds
        Returns:
            encoding: (batch, seq_len, d_model) time encoding
            decay:    (batch, seq_len, d_decay) raw decay values for gating
        """
        dt = delta_t.unsqueeze(-1)  # (B, L, 1)
        
        # Periodic: sin(omega * dt + phi)
        periodic = torch.sin(self.omega * dt + self.phi)  # (B, L, d_p)
        
        # Decay: exp(-softplus(alpha) * dt)
        alpha = nn.functional.softplus(self.alpha_raw)  # ensure positive
        decay = torch.exp(-alpha * dt)  # (B, L, d_d)
        
        # Linear
        linear = self.linear_w * dt + self.linear_b  # (B, L, d_l)
        
        # Fuse
        raw = torch.cat([periodic, decay, linear], dim=-1)
        encoding = self.layer_norm(self.proj(raw))
        
        return encoding, decay


class DecayGating(nn.Module):
    """Use decay encoding to gate input features"""
    
    def __init__(self, d_decay, d_features):
        super().__init__()
        self.gate_proj = nn.Linear(d_decay, d_features)
    
    def forward(self, x, decay, x_mean):
        """
        Args:
            x:      (batch, seq_len, d_features) raw input features
            decay:  (batch, seq_len, d_decay)    decay encoding from TISE
            x_mean: (d_features,)                population mean of features
        Returns:
            x_gated: (batch, seq_len, d_features) gated features
        """
        gate = torch.sigmoid(self.gate_proj(decay))  # (B, L, F)
        x_gated = gate * x + (1 - gate) * x_mean
        return x_gated
```

---

## 9. 消融实验设计 (验证TISE各分量的贡献)

| 实验编号 | 配置 | 验证目标 |
|---------|------|---------|
| Full | TISE (periodic + decay + linear) + gating | 完整模型 |
| A1 | 去掉 periodic encoding | 验证周期编码的必要性 |
| A2 | 去掉 decay encoding + gating | 验证衰减机制的必要性 |
| A3 | 去掉 gating (只拼接, 不调制) | 验证门控融合 vs 简单拼接 |
| A4 | 替换为 Time2Vec (只有periodic + linear) | 验证TISE相对Time2Vec的提升 |
| A5 | 替换为 GRU-D 的衰减 (只有decay + gating) | 验证TISE相对GRU-D的提升 |
| A6 | 替换为 标准positional encoding | 验证可学习编码 vs 固定编码 |
